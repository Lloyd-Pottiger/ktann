//! Searchable split state machine contract tests.
//!
//! Every committed split phase must stay searchable and preserve exact
//! membership; moves atomically update target/source state and Record
//! Location; work per transaction is bounded; completion uses exact zero
//! counts; crashes and conflicts at every transition are covered.

use std::collections::BTreeMap;

use bytes::Bytes;
use ktann::api::{ErrorKind, Index, IndexConfig, PartitionKey, Value, VerifyOptions};
use ktann::maintenance::routing::route_leaf;
use ktann::maintenance::split::{self, Advance};
use ktann::maintenance::training::train_split_centroids;
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::values::{
    ChildEntry, DrainHeader, IndexManifest, LeafEntry, PartitionHeader, PartitionState,
    PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation, ValueCodec,
    VectorRecord,
};
use ktann::storage::{MutationBuilder, WriteLogicalTxn, membership, topology, tree_manifest};

use crate::support::builders::{create_committed_tree, pk, read_txn, tree_key, write_txn};
use crate::support::topology_probe::{
    TreeKeys, all_partitions, assert_exact_membership, assert_fault_kind, assert_searchable,
    backend, backend_with_clear, centroid_of, config, drain_header_of, drain_synopsis_of,
    drive_split_to_completion, edge_of, header_of, leaf_entry_of, location_of, make_runtime,
    put_entries, reachable_leaves, record, retry, rid, scan_child_entries, scan_leaf_entries,
    seed_records, stage_drained_branch, state_of, synopsis_of,
};
use crate::support::{CommitFault, MemoryBackend, read_manifest};

/// Opens a manual-maintenance Runtime and creates one index with `cfg`.
async fn open_index(
    backend: &MemoryBackend,
    cfg: IndexConfig,
) -> (
    Runtime<MemoryBackend>,
    Index<MemoryBackend>,
    IndexManifest,
    TreeKey,
) {
    let runtime = make_runtime(backend.clone());
    let index = runtime.create_index("index", cfg).await.expect("create");
    let manifest = read_manifest(backend, index.logical_index_id()).await;
    (runtime, index, manifest, tree_key(1))
}

/// Inserts `(rid(n), x)` pairs into bucket 1 and keeps the caller's model in step.
async fn insert_records(
    index: &Index<MemoryBackend>,
    records: &mut Vec<(Bytes, f32)>,
    items: &[(u8, f32)],
) {
    for &(n, x) in items {
        index.insert(record(&rid(n), x, 1)).await.expect("insert");
        records.push((rid(n), x));
    }
}

/// Atomically trains and exposes a split target pair on `source`.
async fn expose_split_targets(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    source: PartitionKey,
) {
    let outcome = split::expose_targets(backend, manifest, key, source, &retry())
        .await
        .expect("expose");
    assert!(matches!(outcome, split::TargetExposure::Exposed { .. }));
}

/// Drives `split::advance` to completion and asserts the terminal outcome.
async fn complete_split_via_advance(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) {
    let outcomes = drive_split_to_completion(backend, manifest, key, partition).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
}

/// Drains one split source to exact zero, one bounded batch at a time,
/// returning the total moved entries.
async fn drain_to_zero(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    source: PartitionKey,
) -> usize {
    let mut moved_total = 0_usize;
    loop {
        match split::drain_batch(backend, manifest, key, source, &retry())
            .await
            .expect("drain")
        {
            split::DrainStep::Drained { moved, remaining } => {
                moved_total += moved;
                if remaining == 0 {
                    return moved_total;
                }
            }
            other => panic!("unexpected drain outcome {other:?}"),
        }
    }
}

/// Reads one update-protected raw leaf drain candidate inside the caller's transaction.
async fn read_raw_drain_candidate<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    key: &TreeKey,
    leaf: PartitionKey,
    id: Bytes,
    target: PartitionKey,
) -> topology::RawLeafDrainEntry {
    let raw_leaf_entry =
        topology::read_raw_leaf_drain_candidates(txn, key, leaf, std::slice::from_ref(&id))
            .await
            .expect("read raw candidate")
            .pop()
            .flatten()
            .expect("candidate exists");
    let routing = topology::read_routing_vector(txn, &id)
        .await
        .expect("routing vector");
    topology::RawLeafDrainEntry {
        record_id: id,
        raw_leaf_entry,
        target,
        routing,
    }
}

/// Locks `source`'s `DrainingSplit` Header and both targets' `DrainHeader`s in
/// `txn` and delegates to [`topology::relocate_raw_leaf_entries`].
async fn relocate_split_leaf<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    key: &TreeKey,
    source: PartitionKey,
    moves: Vec<topology::RawLeafDrainEntry>,
) -> ktann::api::Result<usize> {
    let index = manifest.logical_index_id();
    let source_header = topology::header_for_update(txn, index, key, source)
        .await?
        .expect("source header");
    let PartitionTransition::DrainingSplit { left, right } = source_header.transition() else {
        panic!("expected DrainingSplit source, got {source_header:?}");
    };
    let mut vals = txn
        .batch_get_for_update(
            [left, right]
                .map(|partition| LogicalKey::DrainHeader {
                    index,
                    tree_key: key.clone(),
                    partition,
                })
                .into(),
        )
        .await?
        .into_iter();
    let Some(PersistentValue::DrainHeader(left_dh)) = vals.next().expect("left slot") else {
        panic!("expected left drain header");
    };
    let Some(PersistentValue::DrainHeader(right_dh)) = vals.next().expect("right slot") else {
        panic!("expected right drain header");
    };
    topology::relocate_raw_leaf_entries(
        txn,
        key,
        source,
        source_header,
        topology::LockedLeafTargets::Split([(left, left_dh), (right, right_dh)]),
        moves,
    )
    .await
    .map(|(moved, _)| moved)
}

/// Locks `source` and target internal Headers in `txn` and delegates to
/// [`topology::relocate_child_entries`].
async fn relocate_children<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    key: &TreeKey,
    source: PartitionKey,
    moves: Vec<(PartitionKey, ChildEntry, PartitionKey)>,
) -> ktann::api::Result<usize> {
    let index = manifest.logical_index_id();
    let source_header = topology::header_for_update(txn, index, key, source)
        .await?
        .expect("source header");
    let targets = match source_header.transition() {
        PartitionTransition::DrainingSplit { left, right } => {
            let mut vals = txn
                .batch_get_for_update(
                    [left, right]
                        .map(|partition| LogicalKey::Header {
                            index,
                            tree_key: key.clone(),
                            partition,
                        })
                        .into(),
                )
                .await?
                .into_iter();
            let Some(PersistentValue::PartitionHeader(left_h)) = vals.next().expect("left slot")
            else {
                panic!("expected left header");
            };
            let Some(PersistentValue::PartitionHeader(right_h)) = vals.next().expect("right slot")
            else {
                panic!("expected right header");
            };
            topology::LockedChildTargets::Split([(left, left_h), (right, right_h)])
        }
        PartitionTransition::Merging => {
            let mut distinct: Vec<PartitionKey> = moves.iter().map(|&(_, _, t)| t).collect();
            distinct.sort_unstable();
            distinct.dedup();
            let keys: Vec<LogicalKey> = distinct
                .iter()
                .map(|&partition| LogicalKey::Header {
                    index,
                    tree_key: key.clone(),
                    partition,
                })
                .collect();
            let mut locked: BTreeMap<PartitionKey, PartitionHeader> = BTreeMap::new();
            for (target, value) in distinct
                .into_iter()
                .zip(txn.batch_get_for_update(keys).await?)
            {
                let Some(PersistentValue::PartitionHeader(header)) = value else {
                    panic!("expected target header for {target:?}");
                };
                locked.insert(target, header);
            }
            topology::LockedChildTargets::Merge(locked)
        }
        other => panic!("unexpected internal relocation source transition {other:?}"),
    };
    topology::relocate_child_entries(txn, key, source, source_header, targets, moves)
        .await
        .map(|(moved, _)| moved)
}

/// Stages one foreground record insert through the unified prepared membership API.
async fn insert_one_record<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    deferred: &mut MutationBuilder<'_>,
    id: &Bytes,
    record: &VectorRecord,
    target: &RecordLocation,
    entry: &LeafEntry,
) -> ktann::api::Result<()> {
    let codec = ValueCodec::for_index(manifest);
    let encoded_record = Bytes::from(codec.encode(&PersistentValue::VectorRecord(record.clone()))?);
    let encoded_entry = Bytes::from(codec.encode(&PersistentValue::LeafEntry(entry.clone()))?);
    let mut leaves = membership::LeafAccumulator::new();
    membership::insert_prepared_record(
        txn,
        &mut membership::WriteSinks {
            deferred: &mut *deferred,
            leaves: &mut leaves,
        },
        membership::PreparedWrite {
            id,
            encoded_record: &encoded_record,
            encoded_payload: None,
            encoded_entry: &encoded_entry,
            synopsis_fields: entry.fields(),
        },
        target,
    )
    .await?;
    leaves.flush_actionable(txn, deferred).map(|_| ())
}

/// Asserts full offline verification completes with zero issues.
async fn assert_verify_clean(index: &Index<MemoryBackend>) {
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
}

/// Builds a committed over-maximum leaf root with six records and returns its
/// manifest; the caller drives the split with explicit transactions.
async fn seed_over_max_root(backend: &MemoryBackend) -> (IndexManifest, TreeKey) {
    let (runtime, index, manifest, key) = open_index(backend, config(1, 4)).await;
    seed_records(&index, 1, 6).await;
    runtime.shutdown().await.expect("shutdown");
    (manifest, key)
}

/// Installs a drained non-root split fixture: root PK 1 at level 2 with leaf
/// children PK 2 (the drained source) and PK 3, and exposed targets PK 4 and
/// PK 5. Returns after committing the fixture.
async fn seed_completable_non_root_split(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) {
    create_committed_tree(backend, manifest, key).await;

    let k = TreeKeys::new(manifest, key);
    let mut txn = write_txn(backend, manifest).await;
    stage_drained_branch(
        &mut txn,
        manifest,
        key,
        PartitionTransition::DrainingSplit {
            left: pk(4),
            right: pk(5),
        },
    )
    .await;
    let index = manifest.logical_index_id();
    for target in [pk(4), pk(5)] {
        put_entries(
            &mut txn,
            [
                k.header(
                    target,
                    1,
                    3,
                    1,
                    PartitionTransition::ReceivingSplit { source: pk(2) },
                ),
                k.centroid(target, 1.0),
                (
                    LogicalKey::Synopsis {
                        index,
                        tree_key: key.clone(),
                        partition: target,
                    },
                    PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
                ),
                (
                    LogicalKey::DrainHeader {
                        index,
                        tree_key: key.clone(),
                        partition: target,
                    },
                    PersistentValue::DrainHeader(DrainHeader::empty(pk(2))),
                ),
                (
                    LogicalKey::DrainSynopsis {
                        index,
                        tree_key: key.clone(),
                        partition: target,
                    },
                    PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
                ),
            ],
        )
        .await;
    }
    txn.commit().await.expect("commit fixture");
}

// ---------------------------------------------------------------------------
// Lifecycle: completion under both backend capability branches.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completion_uses_range_clear_when_the_backend_supports_it() {
    for backend in [backend(), backend_with_clear()] {
        let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
        let mut records = seed_records(&index, 1, 6).await;

        complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
        let left_leaf = pk(2);
        insert_records(&index, &mut records, &[(10, 0.25), (11, 0.75), (12, 1.25)]).await;
        complete_split_via_advance(&backend, &manifest, &key, left_leaf).await;

        // Both point deletes and transactional range clear remove the source
        // edge and full source prefix, decrement the parent count, and promote
        // both targets to Ready.
        assert_eq!(
            edge_of(&backend, &manifest, &key, pk(1), left_leaf).await,
            None
        );
        assert_eq!(
            header_of(&backend, &manifest, &key, pk(1))
                .await
                .expect("root header")
                .entry_count(),
            3
        );
        assert_eq!(header_of(&backend, &manifest, &key, left_leaf).await, None);
        assert_eq!(state_of(&backend, &manifest, &key, left_leaf).await, None);
        assert_eq!(
            centroid_of(&backend, &manifest, &key, left_leaf).await,
            None
        );
        assert_eq!(
            synopsis_of(&backend, &manifest, &key, left_leaf).await,
            None
        );
        assert!(
            scan_leaf_entries(&backend, &manifest, &key, left_leaf)
                .await
                .is_empty()
        );
        for target in [pk(4), pk(5)] {
            assert_eq!(
                header_of(&backend, &manifest, &key, target)
                    .await
                    .expect("target header")
                    .state(),
                PartitionState::Ready
            );
        }
        assert_searchable(&backend, &manifest, &key, &records).await;

        runtime.shutdown().await.expect("shutdown");
    }
}

// ---------------------------------------------------------------------------
// Lifecycle: internal (Child Entry) splits, root and non-root.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn root_internal_split_moves_child_entries_and_rises_one_level() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;

    // Depth two, then split both leaves so the root holds four children and
    // one more leaf split pushes it over the maximum.
    complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    let (left_leaf, right_leaf) = (pk(2), pk(3));
    insert_records(&index, &mut records, &[(10, 0.25), (11, 0.75), (12, 1.25)]).await;
    complete_split_via_advance(&backend, &manifest, &key, left_leaf).await;
    insert_records(&index, &mut records, &[(13, 3.25), (14, 3.75), (15, 4.25)]).await;
    complete_split_via_advance(&backend, &manifest, &key, right_leaf).await;
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("root header")
            .entry_count(),
        4
    );
    assert_searchable(&backend, &manifest, &key, &records).await;

    insert_records(&index, &mut records, &[(16, 1.5), (17, 1.625)]).await;
    let over = reachable_leaves(&backend, &manifest, &key)
        .await
        .into_iter()
        .find(|(_, header)| header.entry_count() > 4)
        .map(|(partition, _)| partition)
        .expect("a leaf above the maximum");
    complete_split_via_advance(&backend, &manifest, &key, over).await;
    let root_header = header_of(&backend, &manifest, &key, pk(1))
        .await
        .expect("root header");
    assert_eq!(root_header.entry_count(), 5);
    assert_eq!(root_header.level(), 2);

    expose_split_targets(&backend, &manifest, &key, pk(1)).await;
    let target = match state_of(&backend, &manifest, &key, pk(1)).await {
        Some(PartitionTransition::DrainingSplit { left, .. }) => left,
        state => panic!("expected draining split, got {state:?}"),
    };
    let (child_pk, child_entry) =
        scan_child_entries(&backend, &manifest, &key, pk(1)).await[0].clone();
    {
        let mut attempt = write_txn(&backend, &manifest).await;
        let moves = vec![
            (child_pk, child_entry.clone(), target),
            (child_pk, child_entry, target),
        ];
        assert_eq!(
            relocate_children(&mut attempt, &manifest, &key, pk(1), moves)
                .await
                .expect_err("duplicate child in batch")
                .kind(),
            ErrorKind::Corruption
        );
        drop(attempt);
    }

    // The root is an internal partition above the maximum: its split moves
    // Child Entries — no Record Location or Synopsis work — and converts
    // Partition Key 1 in place to level 3.
    complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    let root_header = header_of(&backend, &manifest, &key, pk(1))
        .await
        .expect("root header");
    assert_eq!(root_header.level(), 3);
    assert_eq!(root_header.entry_count(), 2);
    assert_eq!(root_header.state(), PartitionState::Ready);
    assert_searchable(&backend, &manifest, &key, &records).await;

    // The two level-2 targets are Ready and partition the former children.
    let children = scan_child_entries(&backend, &manifest, &key, pk(1)).await;
    assert_eq!(children.len(), 2);
    let mut child_count = 0_usize;
    for (child, _edge) in children {
        let header = header_of(&backend, &manifest, &key, child)
            .await
            .expect("target header");
        assert_eq!(header.state(), PartitionState::Ready);
        assert_eq!(header.level(), 2);
        child_count += header.entry_count() as usize;
    }
    assert_eq!(
        child_count, 5,
        "the five former root children moved exactly"
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_root_internal_split_moves_child_entries() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;

    // A depth-3 fixture with exact counts: root PK 1 at level 3 over two
    // level-2 internals; the left internal PK 2 holds five Child Entries —
    // above the maximum of four — and is the split subject. Internal split
    // training reads Child Entry centroids only, so no Vector Records exist.
    {
        let k = TreeKeys::new(&manifest, &key);
        let mut txn = write_txn(&backend, &manifest).await;
        tree_manifest::create_tree(&mut txn, &key, &vec![0.0; manifest.config().dimension()])
            .await
            .expect("create tree");
        // Reserve the fixture's Partition Keys so the split allocates fresh
        // never-reused targets.
        let reservation = tree_manifest::reserve_partition_keys(&mut txn, &key, 17)
            .await
            .expect("reserve fixture keys");
        assert_eq!(reservation.last(), pk(18));

        let mut puts = vec![
            k.ready_header(pk(1), 3, 2),
            k.edge(pk(1), pk(2), 2.0),
            k.edge(pk(1), pk(3), 20.0),
            k.ready_header(pk(2), 2, 5),
            k.ready_header(pk(3), 2, 2),
            k.edge(pk(3), pk(15), 19.0),
            k.edge(pk(3), pk(16), 21.0),
        ];
        for (child, centroid) in [
            (pk(10), 0.0),
            (pk(11), 1.0),
            (pk(12), 2.0),
            (pk(13), 3.0),
            (pk(14), 4.0),
        ] {
            puts.push(k.edge(pk(2), child, centroid));
        }
        for leaf in [pk(10), pk(11), pk(12), pk(13), pk(14), pk(15), pk(16)] {
            puts.push(k.ready_header(leaf, 1, 0));
        }
        put_entries(&mut txn, puts).await;
        txn.commit().await.expect("commit fixture");
    }

    // Atomic 2-state exposure reserves the never-reused pair after the
    // fixture's range, trains from the five Child Entry centroids, and installs
    // both `ReceivingSplit` targets with transient centroids and exact parent_hint.
    let exposed = split::expose_targets(&backend, &manifest, &key, pk(2), &retry())
        .await
        .expect("expose");
    let split::TargetExposure::Exposed { left, right } = exposed else {
        panic!("split must expose, got {exposed:?}");
    };
    assert_eq!((left, right), (pk(19), pk(20)));
    assert_eq!(
        centroid_of(&backend, &manifest, &key, left)
            .await
            .expect("left transient centroid")
            .components(),
        &[0.5]
    );
    assert_eq!(
        centroid_of(&backend, &manifest, &key, right)
            .await
            .expect("right transient centroid")
            .components(),
        &[3.0]
    );
    // Both targets were installed into the source's parent with their
    // centroids and exact parent_hint, growing the root's exact count to four.
    for (target, expected_centroid) in [(left, &[0.5][..]), (right, &[3.0][..])] {
        let edge = edge_of(&backend, &manifest, &key, pk(1), target)
            .await
            .expect("target edge");
        assert_eq!(edge.centroid(), expected_centroid);
        assert_eq!(
            header_of(&backend, &manifest, &key, target)
                .await
                .expect("target header")
                .parent_hint(),
            Some(pk(1))
        );
    }
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("root header")
            .entry_count(),
        4
    );

    // Drain: Child Entries move to the nearer persisted centroid with no
    // Record Location, Vector Record, or Synopsis work.
    drain_to_zero(&backend, &manifest, &key, pk(2)).await;
    let left_children: Vec<PartitionKey> = scan_child_entries(&backend, &manifest, &key, left)
        .await
        .into_iter()
        .map(|(child, _)| child)
        .collect();
    let right_children: Vec<PartitionKey> = scan_child_entries(&backend, &manifest, &key, right)
        .await
        .into_iter()
        .map(|(child, _)| child)
        .collect();
    assert_eq!(left_children, vec![pk(10), pk(11)]);
    assert_eq!(right_children, vec![pk(12), pk(13), pk(14)]);

    let completed = split::complete_split(&backend, &manifest, &key, pk(2), &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completed,
        topology::FinalizeOutcome::Finalized { .. }
    ));
    assert_eq!(header_of(&backend, &manifest, &key, pk(2)).await, None);
    assert_eq!(edge_of(&backend, &manifest, &key, pk(1), pk(2)).await, None);
    // Transient `LogicalKey::Centroid` is deleted on promotion to `Ready`.
    assert_eq!(centroid_of(&backend, &manifest, &key, left).await, None);
    assert_eq!(centroid_of(&backend, &manifest, &key, right).await, None);
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("root header")
            .entry_count(),
        3
    );

    // Every level-1 partition remains reachable and routing descends through
    // the new targets.
    let leaves = reachable_leaves(&backend, &manifest, &key).await;
    assert_eq!(
        leaves.keys().copied().collect::<Vec<_>>(),
        vec![pk(10), pk(11), pk(12), pk(13), pk(14), pk(15), pk(16)]
    );
    let route = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[0.75])
        .await
        .expect("route")
        .expect("tree exists");
    assert_eq!(route.leaf(), pk(11));
    assert_eq!(route.parent(), Some(left));

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Rediscovery: advance alone converges a cold split, including shrunken sources.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_rediscovers_and_converges_a_cold_split() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;

    // No worker has run: a quiet Ready root leaf converges in a single atomic
    // transaction (`Advance::Completed { parent: None }`).
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
    assert_eq!(outcomes.len(), 1);
    assert!(matches!(
        outcomes[0],
        Advance::Completed { parent: None, .. }
    ));

    // A settled partition is Idle, and a never-created or removed partition
    // has nothing to maintain.
    assert_eq!(
        split::advance(&backend, &manifest, &key, pk(1), &retry())
            .await
            .expect("settled"),
        Advance::Idle
    );
    assert_eq!(
        split::advance(&backend, &manifest, &key, pk(99), &retry())
            .await
            .expect("unknown partition is idle"),
        Advance::Idle
    );

    // A ReceivingSplit target is never split-eligible while its source drains:
    // run a second split and stop midway, then probe the target.
    insert_records(
        &index,
        &mut records,
        &[(10, 0.25), (11, 0.75), (12, 1.25), (13, 1.5), (14, 0.5)],
    )
    .await;
    let over = reachable_leaves(&backend, &manifest, &key)
        .await
        .into_iter()
        .find(|(_, header)| header.entry_count() > 4)
        .map(|(partition, _)| partition)
        .expect("a leaf above the maximum");
    expose_split_targets(&backend, &manifest, &key, over).await;
    let PartitionTransition::DrainingSplit { left, .. } = state_of(&backend, &manifest, &key, over)
        .await
        .expect("source state")
    else {
        panic!("exposure leaves the source DrainingSplit");
    };
    assert_eq!(
        split::advance(&backend, &manifest, &key, left, &retry())
            .await
            .expect("target advance"),
        Advance::Idle
    );
    complete_split_via_advance(&backend, &manifest, &key, over).await;
    assert_searchable(&backend, &manifest, &key, &records).await;

    // A competing or recovering worker that re-drives any step on the removed
    // non-root source observes a graceful no-op, never a spurious Corruption.
    assert_eq!(header_of(&backend, &manifest, &key, over).await, None);
    assert_eq!(state_of(&backend, &manifest, &key, over).await, None);
    assert_eq!(
        split::expose_targets(&backend, &manifest, &key, over, &retry())
            .await
            .expect("expose"),
        split::TargetExposure::SourceAdvanced
    );
    assert_eq!(
        split::drain_batch(&backend, &manifest, &key, over, &retry())
            .await
            .expect("drain"),
        split::DrainStep::SourceAdvanced
    );
    assert_eq!(
        split::complete_split(&backend, &manifest, &key, over, &retry())
            .await
            .expect("complete"),
        topology::FinalizeOutcome::AlreadyCompleted
    );
    assert_eq!(
        split::advance(&backend, &manifest, &key, over, &retry())
            .await
            .expect("advance"),
        Advance::Idle
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_converges_a_draining_split_emptied_by_concurrent_deletes() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let records = seed_records(&index, 1, 6).await;

    // Expose while over max, then delete every entry before any drain batch runs.
    assert_eq!(
        split::expose_targets(&backend, &manifest, &key, pk(1), &retry())
            .await
            .expect("expose"),
        split::TargetExposure::Exposed {
            left: pk(2),
            right: pk(3)
        }
    );
    for (id, _) in &records {
        assert!(index.delete(id.clone()).await.expect("delete"));
    }
    assert_searchable(&backend, &manifest, &key, &[]).await;

    // The now-empty DrainingSplit source completes directly through the
    // ordinary zero-count completion.
    complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    assert_searchable(&backend, &manifest, &key, &[]).await;
    assert_verify_clean(&index).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Crash and unknown-outcome recovery at every transition.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exposure_recovers_from_every_commit_outcome() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownNotApplied,
        CommitFault::UnknownApplied,
    ] {
        let backend = backend();
        let (manifest, key) = seed_over_max_root(&backend).await;
        let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
            .await
            .expect("train");

        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let exposed = topology::split_or_expose(
            &mut txn,
            &key,
            pk(1),
            None,
            [trained.left(), trained.right()],
            None,
        )
        .await
        .expect("expose op");
        assert!(matches!(
            exposed,
            topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                left,
                right,
                ..
            }) if left == pk(2) && right == pk(3)
        ));
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);

        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::split_or_expose(
            &mut retry_txn,
            &key,
            pk(1),
            None,
            [trained.left(), trained.right()],
            None,
        )
        .await
        .expect("redriven expose");
        match fault {
            CommitFault::UnknownApplied => {
                // The committed exposure is adopted: no second key reservation
                // is made and persisted centroids stand untouched.
                assert_eq!(
                    redriven,
                    topology::SplitStart::Exposure(topology::ExposeOutcome::AlreadyExposed {
                        left: pk(2),
                        right: pk(3)
                    })
                );
                for target in [pk(2), pk(3)] {
                    assert_eq!(
                        state_of(&backend, &manifest, &key, target).await,
                        Some(PartitionTransition::ReceivingSplit { source: pk(1) })
                    );
                }
                assert_eq!(
                    state_of(&backend, &manifest, &key, pk(1)).await,
                    Some(PartitionTransition::DrainingSplit {
                        left: pk(2),
                        right: pk(3),
                    })
                );
            }
            _ => assert!(matches!(
                redriven,
                topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                    left,
                    right,
                    ..
                }) if left == pk(2) && right == pk(3)
            )),
        }
        retry_txn.commit().await.expect("retry commits");

        // The published centroids are the trained routing model, however many
        // attempts it took.
        assert_eq!(
            centroid_of(&backend, &manifest, &key, pk(2)).await.as_ref(),
            Some(trained.left())
        );
        assert_eq!(
            centroid_of(&backend, &manifest, &key, pk(3)).await.as_ref(),
            Some(trained.right())
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_recovers_from_every_commit_outcome() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownNotApplied,
        CommitFault::UnknownApplied,
    ] {
        let backend = backend();
        let (manifest, key) = seed_over_max_root(&backend).await;
        expose_split_targets(&backend, &manifest, &key, pk(1)).await;

        // Drain everything, then finalize under the injected fault.
        drain_to_zero(&backend, &manifest, &key, pk(1)).await;
        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        topology::finalize_split(&mut txn, &key, pk(1), topology::SourceRemoval::PointDeletes)
            .await
            .expect("finalize op");
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);

        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::finalize_split(
            &mut retry_txn,
            &key,
            pk(1),
            topology::SourceRemoval::PointDeletes,
        )
        .await
        .expect("redriven finalize");
        match fault {
            // The committed finalize converted the root; it is no longer
            // Draining, which is the documented rediscovery signal.
            CommitFault::UnknownApplied => {
                assert_eq!(redriven, topology::FinalizeOutcome::NotDraining)
            }
            _ => assert!(matches!(
                redriven,
                topology::FinalizeOutcome::Finalized { .. }
            )),
        }
        retry_txn.commit().await.expect("retry commits");

        let root_header = header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("root header");
        assert_eq!(root_header.level(), 2);
        assert_eq!(root_header.state(), PartitionState::Ready);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_recovers_from_unknown_outcomes_without_losing_membership() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let records = seed_records(&index, 1, 6).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    // The first batch's commit reports an unknown outcome after applying.
    backend
        .push_fault(CommitFault::UnknownApplied)
        .expect("push fault");
    let error = split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect_err("unknown outcome");
    assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
    // Never retried blindly; rediscovery skips the already-moved prefix.
    assert_searchable(&backend, &manifest, &key, &records).await;
    loop {
        match split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
            .await
            .expect("redriven drain")
        {
            split::DrainStep::Drained { remaining: 0, .. } => break,
            split::DrainStep::Drained { .. } => {
                assert_searchable(&backend, &manifest, &key, &records).await;
            }
            other => panic!("unexpected drain outcome {other:?}"),
        }
    }
    let completed = split::complete_split(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completed,
        topology::FinalizeOutcome::Finalized { .. }
    ));
    assert_searchable(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Conflicts abort bounded steps and retry from fresh snapshots.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_source_write_aborts_exposure() {
    let backend = backend();
    let (manifest, key) = seed_over_max_root(&backend).await;

    // Exposure update-protects and rewrites the source Header, so an insert
    // into the Ready source conflicts with it; the whole-step retry absorbs
    // the abort (ADR 0014).
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
        .await
        .expect("train");
    let runtime = make_runtime(backend.clone());
    let index = runtime.open_index("index").await.expect("open");
    let mut attempt = write_txn(&backend, &manifest).await;
    let exposed = topology::split_or_expose(
        &mut attempt,
        &key,
        pk(1),
        None,
        [trained.left(), trained.right()],
        None,
    )
    .await
    .expect("expose op");
    assert!(matches!(
        exposed,
        topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
            left,
            right,
            ..
        }) if left == pk(2) && right == pk(3)
    ));
    index
        .insert(record(&rid(20), 2.5, 1))
        .await
        .expect("insert");
    let error = attempt
        .commit()
        .await
        .expect_err("exposure conflicts with a concurrent source write");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // The retried exposure commits from a fresh snapshot; the concurrent
    // insert stayed in the source until draining.
    let redriven = split::expose_targets(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect("redriven expose");
    assert_eq!(
        redriven,
        split::TargetExposure::Exposed {
            left: pk(2),
            right: pk(3)
        }
    );
    assert_eq!(
        location_of(&backend, &manifest, &rid(20))
            .await
            .expect("location")
            .leaf(),
        pk(1)
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_exposure_aborts_the_losing_attempt() {
    let backend = backend();
    let (manifest, key) = seed_over_max_root(&backend).await;
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
        .await
        .expect("train");

    // A concurrent worker exposing the same split conflicts on the
    // update-protected source Header.
    let mut attempt = write_txn(&backend, &manifest).await;
    let exposed = topology::split_or_expose(
        &mut attempt,
        &key,
        pk(1),
        None,
        [trained.left(), trained.right()],
        None,
    )
    .await
    .expect("expose op");
    assert!(matches!(
        exposed,
        topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
            left,
            right,
            ..
        }) if left == pk(2) && right == pk(3)
    ));
    split::expose_targets(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect("concurrent expose");
    let error = attempt
        .commit()
        .await
        .expect_err("the losing exposure conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // A re-driven exposure observes the committed DrainingSplit state and
    // adopts it without writing anything.
    let key_count = backend.db_key_count();
    let mut txn = write_txn(&backend, &manifest).await;
    let redriven = topology::split_or_expose(
        &mut txn,
        &key,
        pk(1),
        None,
        [trained.left(), trained.right()],
        None,
    )
    .await
    .expect("redriven expose");
    assert_eq!(
        redriven,
        topology::SplitStart::Exposure(topology::ExposeOutcome::AlreadyExposed {
            left: pk(2),
            right: pk(3)
        })
    );
    txn.commit().await.expect("redrive writes nothing");
    assert_eq!(backend.db_key_count(), key_count, "no writes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stale_worker_cannot_recreate_a_target_after_completion() {
    let backend = backend();
    let (manifest, key) = seed_over_max_root(&backend).await;
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
        .await
        .expect("train");
    complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    let key_count = backend.db_key_count();

    // The split is complete: the root Header is now Ready at level 2 with 2
    // entries (<= max), so the stale exposure attempt abandons without writing.
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome = topology::split_or_expose(
        &mut txn,
        &key,
        pk(1),
        Some((pk(2), pk(3))),
        [trained.left(), trained.right()],
        None,
    )
    .await
    .expect("stale expose");
    assert_eq!(
        outcome,
        topology::SplitStart::Exposure(topology::ExposeOutcome::NotEligible)
    );
    txn.commit().await.expect("nothing written");
    assert_eq!(backend.db_key_count(), key_count, "no orphan writes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_drain_move_conflicts_with_a_foreground_delete() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    // The drain's update-protected entry read conflicts with a concurrent
    // delete of the same record; the batch retries and skips the moved entry.
    let mut attempt = write_txn(&backend, &manifest).await;
    let candidate = read_raw_drain_candidate(&mut attempt, &key, pk(1), rid(3), pk(3)).await;
    assert!(index.delete(rid(3)).await.expect("delete"));
    records.retain(|(id, _)| *id != rid(3));
    relocate_split_leaf(&mut attempt, &manifest, &key, pk(1), vec![candidate])
        .await
        .expect("relocate op");
    let error = attempt.commit().await.expect_err("delete conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // The retried batch skips the vanished entry; membership stays exact.
    drain_to_zero(&backend, &manifest, &key, pk(1)).await;
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Fail-closed corruption and boundary paths.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_fails_closed_on_a_missing_or_duplicate_incoming_edge() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let k = TreeKeys::new(&manifest, &key);
    seed_completable_non_root_split(&backend, &manifest, &key).await;

    // Missing edge: remove the source's only incoming Child Entry.
    let mut txn = write_txn(&backend, &manifest).await;
    txn.delete(k.edge_key(pk(1), pk(2)))
        .await
        .expect("delete edge");
    txn.commit().await.expect("commit");
    let mut txn = write_txn(&backend, &manifest).await;
    let error =
        topology::finalize_split(&mut txn, &key, pk(2), topology::SourceRemoval::PointDeletes)
            .await
            .expect_err("missing incoming edge");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    // Duplicate edge: a second reachable level-2 partition also references
    // the source. The fixture rises one level so the parent level holds two
    // bodies: root PK 1 at level 3 over internals PK 6 and PK 7, with the
    // source's real edge in PK 6 and a duplicate in PK 7.
    seed_completable_non_root_split(&backend, &manifest, &key).await;
    let mut txn = write_txn(&backend, &manifest).await;
    put_entries(
        &mut txn,
        [
            k.ready_header(pk(1), 3, 2),
            k.ready_header(pk(6), 2, 2),
            k.ready_header(pk(7), 2, 1),
            k.edge(pk(1), pk(6), 0.0),
            k.edge(pk(1), pk(7), 10.0),
            k.edge(pk(6), pk(2), 0.0),
            k.edge(pk(6), pk(3), 10.0),
            // The duplicate incoming reference.
            k.edge(pk(7), pk(2), 0.5),
        ],
    )
    .await;
    // The source's original level-2 parent edges are replaced by the depth-3 shape.
    txn.delete(k.edge_key(pk(1), pk(2)))
        .await
        .expect("delete level-2 edge");
    txn.delete(k.edge_key(pk(1), pk(3)))
        .await
        .expect("delete level-2 sibling edge");
    txn.commit().await.expect("commit duplicate");
    let mut txn = write_txn(&backend, &manifest).await;
    let error =
        topology::finalize_split(&mut txn, &key, pk(2), topology::SourceRemoval::PointDeletes)
            .await
            .expect_err("duplicate incoming edge");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_requires_exact_zero_count_and_draining_state() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let k = TreeKeys::new(&manifest, &key);
    seed_completable_non_root_split(&backend, &manifest, &key).await;

    // A nonzero exact count refuses completion without an entry rescan.
    let mut txn = write_txn(&backend, &manifest).await;
    put_entries(
        &mut txn,
        [k.header(
            pk(2),
            1,
            1,
            3,
            PartitionTransition::DrainingSplit {
                left: pk(4),
                right: pk(5),
            },
        )],
    )
    .await;
    txn.commit().await.expect("commit");
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome =
        topology::finalize_split(&mut txn, &key, pk(2), topology::SourceRemoval::PointDeletes)
            .await
            .expect("finalize");
    assert_eq!(outcome, topology::FinalizeOutcome::NotDrained);
    txn.rollback().await;

    // A non-Draining source has nothing to complete.
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome =
        topology::finalize_split(&mut txn, &key, pk(3), topology::SourceRemoval::PointDeletes)
            .await
            .expect("finalize a Ready partition");
    assert_eq!(outcome, topology::FinalizeOutcome::NotDraining);
    txn.rollback().await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_fails_closed_on_an_inconsistent_entry() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let records = seed_records(&index, 1, 6).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    // Corrupt one Record Location through the raw seam.
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(
            keys::location_key(manifest.logical_index_id(), &rid(2)).expect("location key"),
        ),
        Bytes::from_static(b"invalid"),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");

    let error = split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect_err("malformed location");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    // The corrupted source stays put for offline diagnosis; every other record
    // keeps exact membership.
    let leaves = reachable_leaves(&backend, &manifest, &key).await;
    for (id, _) in records.iter().filter(|(id, _)| *id != rid(2)) {
        let location = location_of(&backend, &manifest, id)
            .await
            .expect("location");
        assert!(leaves.contains_key(&location.leaf()));
    }

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn steps_on_a_dropped_index_report_the_lifecycle_error() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
    runtime.drop_index("index").await.expect("drop");

    // The read phase validates the persisted Manifest like every other
    // entry point, instead of reporting the missing topology keys as
    // Corruption.
    let error = split::advance(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect_err("a dropped index rejects maintenance");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
    let error = split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect_err("a dropped index rejects draining");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_moves_bounded_batches_and_refreshes_target_authority() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let records = seed_records(&index, 1, 10).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    // Newly exposed targets start empty with a zero epoch, exact parent_hint,
    // and transient centroids while ReceivingSplit.
    let mut exposed_centroids = BTreeMap::new();
    for target in [pk(2), pk(3)] {
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(header.entry_count(), 0);
        assert_eq!(header.cache_epoch(), 0);
        assert_eq!(header.parent_hint(), Some(pk(1)));
        let centroid = centroid_of(&backend, &manifest, &key, target)
            .await
            .expect("transient target centroid while ReceivingSplit");
        exposed_centroids.insert(target, centroid);
    }

    // Snapshot the source entries to prove verbatim RaBitQ copies after drain.
    let before: BTreeMap<Bytes, LeafEntry> = scan_leaf_entries(&backend, &manifest, &key, pk(1))
        .await
        .into_iter()
        .collect();

    // The leaf drain batch limit is `2 * max_leaf_partition_entries` (8),
    // so 10 entries drain across two bounded batches.
    for (expected_moved, expected_remaining) in [(8, 2), (2, 0)] {
        assert_eq!(
            split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
                .await
                .expect("drain batch"),
            split::DrainStep::Drained {
                moved: expected_moved,
                remaining: expected_remaining,
            }
        );
    }

    // During ReceivingSplit, drained entries update the DrainHeader and
    // DrainSynopsis sidecars while leaving the primary Header and Synopsis
    // untouched (avoiding conflicts with concurrent foreground writes).
    let mut expected_synopses = BTreeMap::new();
    let mut expected_counts = BTreeMap::new();
    for target in [pk(2), pk(3)] {
        let entries = scan_leaf_entries(&backend, &manifest, &key, target).await;
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(header.entry_count(), 0);
        assert_eq!(header.cache_epoch(), 0);
        let drain_header = drain_header_of(&backend, &manifest, &key, target)
            .await
            .expect("target drain header");
        assert_eq!(drain_header.source(), pk(1));
        assert_eq!(drain_header.entry_count() as usize, entries.len());
        assert_eq!(
            drain_header.cache_epoch(),
            u64::from(drain_header.entry_count()),
            "one drain epoch bump per moved entry"
        );
        let mut expected = PartitionSynopsis::empty(&manifest);
        for (_, entry) in &entries {
            expected.expand(&manifest, entry.fields()).expect("expand");
        }
        assert_eq!(
            synopsis_of(&backend, &manifest, &key, target).await,
            Some(PartitionSynopsis::empty(&manifest)),
            "primary synopsis stays untouched by drain"
        );
        assert_eq!(
            drain_synopsis_of(&backend, &manifest, &key, target).await,
            Some(expected.clone()),
            "drain synopsis is exactly the moved entries' expansion"
        );
        expected_counts.insert(target, entries.len());
        expected_synopses.insert(target, expected);
    }

    let completion = split::complete_split(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completion,
        topology::FinalizeOutcome::Finalized { .. }
    ));

    // Root conversion deletes the obsolete leaf root Synopsis, installs target
    // Child Entries matching persisted centroids, folds DrainHeader/DrainSynopsis
    // into primary authority, bumps the epoch past the combined epoch, and
    // deletes DrainHeader, DrainSynopsis, and transient Centroid keys.
    assert_eq!(synopsis_of(&backend, &manifest, &key, pk(1)).await, None);
    for target in [pk(2), pk(3)] {
        let count = expected_counts[&target];
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("promoted header");
        assert_eq!(header.state(), PartitionState::Ready);
        assert_eq!(header.entry_count() as usize, count);
        assert_eq!(header.cache_epoch(), count as u64 + 1);
        assert_eq!(
            synopsis_of(&backend, &manifest, &key, target).await,
            Some(expected_synopses[&target].clone())
        );
        assert_eq!(
            drain_header_of(&backend, &manifest, &key, target).await,
            None
        );
        assert_eq!(
            drain_synopsis_of(&backend, &manifest, &key, target).await,
            None
        );
        assert_eq!(
            centroid_of(&backend, &manifest, &key, target).await,
            None,
            "transient LogicalKey::Centroid must be deleted on finalize"
        );
        let edge = edge_of(&backend, &manifest, &key, pk(1), target)
            .await
            .expect("target edge");
        assert_eq!(edge.centroid(), exposed_centroids[&target].components());
    }

    // Every drained entry moved to its nearer target (Partition Key tie-break)
    // with its absolute RaBitQ Leaf Entry bytes copied verbatim.
    let left_centroid = exposed_centroids[&pk(2)].components()[0];
    let right_centroid = exposed_centroids[&pk(3)].components()[0];
    for (id, x) in &records {
        let location = location_of(&backend, &manifest, id)
            .await
            .expect("location");
        let expected = if (x - right_centroid).abs() < (x - left_centroid).abs() {
            pk(3)
        } else {
            pk(2)
        };
        assert_eq!(location.leaf(), expected, "nearer target for x = {x}");
        let entry = leaf_entry_of(&backend, &manifest, &key, location.leaf(), id)
            .await
            .expect("entry");
        // Fields move verbatim; the code is re-encoded for the target's
        // center (checked by `assert_searchable` and verify).
        assert_eq!(entry.fields(), before[id].fields(), "fields moved verbatim");
    }
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_fails_closed_when_the_count_disagrees_with_the_entries() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;

    // A DrainingSplit leaf root whose exact count claims one entry while the
    // entry range is empty: within one snapshot the two must agree. The
    // drain read phase fails before any target key is read, so the fixture
    // needs only the source Header.
    create_committed_tree(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, &key);
    let mut txn = write_txn(&backend, &manifest).await;
    put_entries(
        &mut txn,
        [k.header(
            pk(1),
            1,
            1,
            0,
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
            },
        )],
    )
    .await;
    txn.commit().await.expect("commit fixture");

    let error = split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect_err("a positive count with an empty entry range is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_root_finalize_recovers_from_an_unknown_commit_outcome() {
    for (backend, removal) in [
        (backend(), topology::SourceRemoval::PointDeletes),
        (
            backend_with_clear(),
            topology::SourceRemoval::TransactionalClear,
        ),
    ] {
        let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
        seed_completable_non_root_split(&backend, &manifest, &key).await;

        // Finalize under an injected applied-but-unknown commit outcome.
        backend
            .push_fault(CommitFault::UnknownApplied)
            .expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let completed = topology::finalize_split(&mut txn, &key, pk(2), removal)
            .await
            .expect("finalize op");
        assert!(matches!(
            completed,
            topology::FinalizeOutcome::Finalized { .. }
        ));
        let error = txn.commit().await.expect_err("injected fault");
        assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);

        // Re-driving observes the removed source and reports completion
        // instead of failing or repeating the topology switch.
        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::finalize_split(&mut retry_txn, &key, pk(2), removal)
            .await
            .expect("redriven finalize");
        assert_eq!(redriven, topology::FinalizeOutcome::AlreadyCompleted);
        retry_txn.commit().await.expect("retry commits");

        // The switched topology stands: both targets are Ready, their transient
        // Centroid keys were deleted, and the source is gone.
        for target in [pk(4), pk(5)] {
            let header = header_of(&backend, &manifest, &key, target)
                .await
                .expect("target header");
            assert_eq!(header.state(), PartitionState::Ready);
            assert_eq!(centroid_of(&backend, &manifest, &key, target).await, None);
        }
        assert!(header_of(&backend, &manifest, &key, pk(2)).await.is_none());
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exposure_validates_the_source_before_reporting_targets() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
    create_committed_tree(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, &key);

    // Malformed Header bytes fail closed as Corruption.
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(manifest.logical_index_id(), &key, pk(1))),
        Bytes::from_static(b"corrupt-header"),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");
    let policy = retry();
    let expose = || split::expose_targets(&backend, &manifest, &key, pk(1), &policy);
    assert_eq!(
        expose().await.expect_err("corrupt header").kind(),
        ErrorKind::Corruption
    );

    // A missing source Header means the source was retired -> SourceAdvanced.
    let mut txn = write_txn(&backend, &manifest).await;
    txn.delete(k.header_key(pk(1)))
        .await
        .expect("delete header");
    txn.commit().await.expect("commit");
    assert_eq!(
        expose().await.expect("missing header"),
        split::TargetExposure::SourceAdvanced
    );
    runtime.shutdown().await.expect("shutdown");
}

/// Relocation rejects duplicate records within the same drain batch.
/// (Orphan pre-existing target entries are audited offline by `Index::verify`
/// per ADR 0019 rather than read on hot drain paths.)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn leaf_relocation_rejects_duplicate_batch_entries() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let records = seed_records(&index, 1, 6).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    let mut txn = write_txn(&backend, &manifest).await;
    let ids = [rid(3), rid(3)];
    let slots = topology::read_raw_leaf_drain_candidates(&mut txn, &key, pk(1), &ids)
        .await
        .expect("read raw candidates");
    let mut moves = Vec::new();
    for (record_id, raw) in ids.into_iter().zip(slots) {
        let routing = topology::read_routing_vector(&mut txn, &record_id)
            .await
            .expect("routing vector");
        moves.push(topology::RawLeafDrainEntry {
            record_id,
            raw_leaf_entry: raw.expect("entry exists"),
            target: pk(3),
            routing,
        });
    }
    let error = relocate_split_leaf(&mut txn, &manifest, &key, pk(1), moves)
        .await
        .expect_err("duplicate batch record");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    drop(txn);
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

/// Source entry and Record Location remain protected until the drain commits,
/// conflicting with any concurrent mutation relocating the same record.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn leaf_relocation_conflicts_with_a_concurrent_location_update() {
    let backend = backend();
    let (manifest, key) = seed_over_max_root(&backend).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    let mut attempt = write_txn(&backend, &manifest).await;
    let candidate = read_raw_drain_candidate(&mut attempt, &key, pk(1), rid(3), pk(3)).await;
    relocate_split_leaf(&mut attempt, &manifest, &key, pk(1), vec![candidate])
        .await
        .expect("relocate");
    let mut concurrent = write_txn(&backend, &manifest).await;
    concurrent
        .put(
            LogicalKey::Location {
                index: manifest.logical_index_id(),
                id: rid(3),
            },
            PersistentValue::RecordLocation(RecordLocation::new(key, pk(3))),
        )
        .await
        .expect("update location");
    concurrent.commit().await.expect("commit concurrent move");
    assert_eq!(
        attempt
            .commit()
            .await
            .expect_err("location conflict")
            .kind(),
        ErrorKind::RetryableAbort
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn independent_capacities_govern_online_leaf_and_internal_splits() {
    for (leaf_min, leaf_max, internal_min, internal_max) in [(2, 4, 1, 2), (1, 2, 2, 8)] {
        let backend = backend();
        let cfg = config(leaf_min, leaf_max)
            .with_internal_partition_entries(internal_min, internal_max)
            .unwrap();
        let (runtime, index, manifest, key) = open_index(&backend, cfg).await;
        let records = seed_records(&index, 1, 48).await;

        for pass in 0..100 {
            let mut split_any = false;
            for partition in all_partitions(&backend, &manifest, &key).await {
                let header = header_of(&backend, &manifest, &key, partition)
                    .await
                    .unwrap();
                if header.entry_count() > index.config().max_partition_entries(header.level()) {
                    complete_split_via_advance(&backend, &manifest, &key, partition).await;
                    split_any = true;
                }
            }
            if !split_any {
                break;
            }
            assert!(pass < 99, "splits must converge");
        }
        let root = header_of(&backend, &manifest, &key, pk(1)).await.unwrap();
        assert!(root.level() >= 3);
        for partition in all_partitions(&backend, &manifest, &key).await {
            let header = header_of(&backend, &manifest, &key, partition)
                .await
                .unwrap();
            assert_eq!(header.state(), PartitionState::Ready);
            assert!(header.entry_count() <= index.config().max_partition_entries(header.level()));
            if partition != pk(1) {
                assert!(
                    header.entry_count() >= index.config().min_partition_entries(header.level())
                );
            }
            // At the selected maximum, another explicit split must remain idle.
            assert!(matches!(
                split::advance(&backend, &manifest, &key, partition, &retry())
                    .await
                    .unwrap(),
                Advance::Idle
            ));
        }
        assert_exact_membership(&backend, &manifest, &key, &records).await;
        assert_searchable(&backend, &manifest, &key, &records).await;
        runtime.shutdown().await.unwrap();
    }
}

/// Foreground inserts into a level-1 `ReceivingSplit` target and concurrent
/// split-drain batches targeting the same leaf must not conflict on the target
/// Header or Synopsis: both transactions commit cleanly when open concurrently.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_foreground_insert_and_split_drain_commit_without_conflict() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    // Read a sample vector before opening the drain transaction.
    let sample_vec = {
        let mut read = read_txn(&backend, &manifest).await;
        let record = match read
            .get(LogicalKey::Record {
                index: manifest.logical_index_id(),
                id: rid(0),
            })
            .await
            .expect("get record")
        {
            Some(PersistentValue::VectorRecord(record)) => record,
            other => panic!("expected vector record, got {other:?}"),
        };
        record.vector().to_vec()
    };

    // Open a drain transaction moving record 0 from pk(1) to pk(2).
    let mut drain_txn = write_txn(&backend, &manifest).await;
    let candidate = read_raw_drain_candidate(&mut drain_txn, &key, pk(1), rid(0), pk(2)).await;
    relocate_split_leaf(&mut drain_txn, &manifest, &key, pk(1), vec![candidate])
        .await
        .expect("relocate");

    // While drain_txn is still open, execute and commit a foreground insert
    // directly into the same ReceivingSplit target pk(2).
    let new_id = rid(99);
    let new_record = VectorRecord::new(sample_vec.clone(), vec![Value::I64(1), Value::I64(99)]);
    let target_loc = RecordLocation::new(key.clone(), pk(2));
    {
        let mut fg_txn = write_txn(&backend, &manifest).await;
        // Encode against the ReceivingSplit target's own center.
        let new_entry =
            topology::leaf_entry_for(&mut fg_txn, &key, pk(2), vec![Value::I64(99)], &sample_vec)
                .await
                .expect("target leaf entry");
        let mut deferred = fg_txn.mutations();
        insert_one_record(
            &mut fg_txn,
            &manifest,
            &mut deferred,
            &new_id,
            &new_record,
            &target_loc,
            &new_entry,
        )
        .await
        .expect("stage foreground insert");
        fg_txn.apply(deferred).await.expect("apply foreground");
        fg_txn.commit().await.expect("foreground insert commits");
    }

    // The concurrent drain transaction must ALSO commit without RetryableAbort.
    drain_txn
        .commit()
        .await
        .expect("drain commits without conflicting on target Header/Synopsis");

    records.push((new_id, sample_vec[0]));
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2))
            .await
            .expect("primary header")
            .entry_count(),
        1
    );
    assert_eq!(
        drain_header_of(&backend, &manifest, &key, pk(2))
            .await
            .expect("drain header")
            .entry_count(),
        1
    );
    assert_searchable(&backend, &manifest, &key, &records).await;
    assert_verify_clean(&index).await;

    complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

/// Deleting or cross-leaf replacing a drained record from a `ReceivingSplit`
/// leaf whose primary `Header.entry_count == 0` falls through to `DrainHeader`
/// and preserves exact membership through split completion.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreground_delete_and_cross_leaf_replace_fall_through_to_drain_header() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;
    drain_to_zero(&backend, &manifest, &key, pk(1)).await;

    // All 6 entries sit in DrainHeader (primary Header count is 0 on both targets).
    let target = location_of(&backend, &manifest, &rid(0))
        .await
        .expect("loc")
        .leaf();
    assert!(target == pk(2) || target == pk(3));
    assert_eq!(
        header_of(&backend, &manifest, &key, target)
            .await
            .expect("header")
            .entry_count(),
        0
    );
    let drain_before = drain_header_of(&backend, &manifest, &key, target)
        .await
        .expect("drain header");
    assert!(drain_before.entry_count() >= 1);

    // Delete rid(0) from the ReceivingSplit target with primary count == 0.
    index.delete(rid(0)).await.expect("delete drained record");
    records.retain(|(id, _)| id != &rid(0));
    let drain_after = drain_header_of(&backend, &manifest, &key, target)
        .await
        .expect("drain header after delete");
    assert_eq!(drain_after.entry_count(), drain_before.entry_count() - 1);
    assert_eq!(drain_after.cache_epoch(), drain_before.cache_epoch() + 1);
    assert_eq!(
        header_of(&backend, &manifest, &key, target)
            .await
            .expect("header stays zero")
            .entry_count(),
        0
    );
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Cross-leaf upsert moving a record from its drained ReceivingSplit target
    // to another tree (bucket 2) also falls through to DrainHeader cleanly.
    let moved_id = rid(1);
    let old_leaf = location_of(&backend, &manifest, &moved_id)
        .await
        .expect("loc")
        .leaf();
    let old_drain = drain_header_of(&backend, &manifest, &key, old_leaf)
        .await
        .expect("old drain header");
    index
        .upsert(record(&moved_id, 1.0, 2))
        .await
        .expect("cross-tree upsert");
    records.retain(|(id, _)| id != &moved_id);
    let new_drain = drain_header_of(&backend, &manifest, &key, old_leaf)
        .await
        .expect("new drain header");
    assert_eq!(new_drain.entry_count(), old_drain.entry_count() - 1);
    assert_eq!(new_drain.cache_epoch(), old_drain.cache_epoch() + 1);

    assert_verify_clean(&index).await;

    split::complete_split(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect("complete");
    assert_searchable(&backend, &manifest, &key, &records).await;
    assert_verify_clean(&index).await;
    runtime.shutdown().await.expect("shutdown");
}

/// Exposure and leaf relocation batch their absence checks and writes rather
/// than issuing per-entry point inserts or puts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_exposure_and_leaf_relocation_bound_backend_calls() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 8)).await;
    seed_records(&index, 1, 10).await;

    let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
        .await
        .expect("train");

    backend.reset_operation_counts();
    {
        let mut txn = write_txn(&backend, &manifest).await;
        let outcome = topology::split_or_expose(
            &mut txn,
            &key,
            pk(1),
            Some((pk(2), pk(3))),
            [trained.left(), trained.right()],
            None,
        )
        .await
        .expect("expose");
        assert!(matches!(
            outcome,
            topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                left,
                right,
                ..
            }) if left == pk(2) && right == pk(3)
        ));
        txn.commit().await.expect("commit expose");
    }
    let expose_counts = backend.operation_counts();
    assert_eq!(expose_counts.put, 0, "no per-key puts");
    assert_eq!(expose_counts.delete, 0, "no per-key deletes");
    assert_eq!(expose_counts.batch_mutate, 1, "one batched mutation apply");

    backend.reset_operation_counts();
    {
        let mut txn = write_txn(&backend, &manifest).await;
        let ids: Vec<_> = (0..8_u8).map(rid).collect();
        let slots = topology::read_raw_leaf_drain_candidates(&mut txn, &key, pk(1), &ids)
            .await
            .expect("read raw candidates");
        let mut moves = Vec::new();
        for ((n, record_id), raw) in ids.into_iter().enumerate().zip(slots) {
            let routing = topology::read_routing_vector(&mut txn, &record_id)
                .await
                .expect("routing vector");
            moves.push(topology::RawLeafDrainEntry {
                record_id,
                raw_leaf_entry: raw.expect("entry exists"),
                target: if n % 2 == 0 { pk(2) } else { pk(3) },
                routing,
            });
        }
        let moved = relocate_split_leaf(&mut txn, &manifest, &key, pk(1), moves)
            .await
            .expect("relocate");
        assert_eq!(moved, 8);
        txn.commit().await.expect("commit relocate");
    }
    let relocate_counts = backend.operation_counts();
    assert_eq!(relocate_counts.put, 0, "no per-entry puts");
    assert_eq!(relocate_counts.delete, 0, "no per-entry deletes");
    assert_eq!(
        relocate_counts.batch_mutate, 1,
        "all 8 moves and sidecar updates land in one batch_mutate"
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relocate_child_entries_accumulates_multiple_target_headers_directly() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 8)).await;
    let k = TreeKeys::new(&manifest, &key);

    let source = pk(10);
    let targets = [pk(20), pk(30), pk(40)];
    let moved_children: Vec<(PartitionKey, ChildEntry, PartitionKey)> = [
        (pk(101), targets[2]),
        (pk(102), targets[0]),
        (pk(103), targets[1]),
        (pk(104), targets[0]),
        (pk(105), targets[2]),
        (pk(106), targets[0]),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (child, target))| (child, ChildEntry::new(vec![i as f32]), target))
    .collect();

    {
        let mut txn = write_txn(&backend, &manifest).await;
        let mut puts = vec![k.header(source, 2, 6, 10, PartitionTransition::Merging)];
        for (idx, &target) in targets.iter().enumerate() {
            puts.push(k.header(
                target,
                2,
                (idx + 1) as u32,
                (idx + 1) as u64,
                PartitionTransition::Ready,
            ));
        }
        for (child, entry, _) in &moved_children {
            puts.push((
                k.edge_key(source, *child),
                PersistentValue::ChildEntry(entry.clone()),
            ));
        }
        put_entries(&mut txn, puts).await;
        txn.commit().await.expect("commit setup");
    }

    {
        let mut txn = write_txn(&backend, &manifest).await;
        let moved = relocate_children(&mut txn, &manifest, &key, source, moved_children.clone())
            .await
            .expect("relocate child entries");
        assert_eq!(moved, 6);
        txn.commit().await.expect("commit relocate");
    }

    let source_header = header_of(&backend, &manifest, &key, source)
        .await
        .expect("source header");
    assert_eq!(source_header.entry_count(), 0);
    assert_eq!(source_header.cache_epoch(), 11);
    assert_eq!(source_header.child_edits(), 12);
    assert!(
        scan_child_entries(&backend, &manifest, &key, source)
            .await
            .is_empty()
    );

    // Internal `cache_epoch` increments by +1 per membership commit while
    // `child_edits` adds moved count to initial `child_edits`:
    // target 20 (1+3=4), target 30 (2+1=3), target 40 (3+2=5).
    let expected = [
        (
            targets[0],
            4_u32,
            2_u64,
            4_u64,
            vec![pk(102), pk(104), pk(106)],
        ),
        (targets[1], 3_u32, 3_u64, 3_u64, vec![pk(103)]),
        (targets[2], 5_u32, 4_u64, 5_u64, vec![pk(101), pk(105)]),
    ];
    for (target, expected_count, expected_epoch, expected_edits, expected_children) in expected {
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(header.entry_count(), expected_count);
        assert_eq!(header.cache_epoch(), expected_epoch);
        assert_eq!(header.child_edits(), expected_edits);
        let actual: Vec<PartitionKey> = scan_child_entries(&backend, &manifest, &key, target)
            .await
            .into_iter()
            .map(|(child, _)| child)
            .collect();
        assert_eq!(actual, expected_children);
    }

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// 1-transaction atomic leaf split with same-transaction expose_split fallback.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_leaf_split_root_and_non_root_commit_in_one_write_txn() {
    use ktann::api::{DataType, FieldId, FieldSchema, Metric, Record, SynopsisConfig};
    use ktann::storage::values::ChildDelta;
    use std::num::NonZeroU32;

    let read_child_delta = |backend: MemoryBackend,
                            manifest: IndexManifest,
                            key: TreeKey,
                            partition: PartitionKey,
                            epoch: u64| async move {
        let mut txn = read_txn(&backend, &manifest).await;
        match txn
            .get(LogicalKey::ChildDelta {
                index: manifest.logical_index_id(),
                tree_key: key,
                partition,
                epoch,
            })
            .await
            .expect("read child delta")
        {
            Some(PersistentValue::ChildDelta(delta)) => delta,
            other => panic!("expected ChildDelta at epoch {epoch}, got {other:?}"),
        }
    };

    let has_hint = |backend: MemoryBackend,
                    manifest: IndexManifest,
                    key: TreeKey,
                    partition: PartitionKey| async move {
        let mut txn = read_txn(&backend, &manifest).await;
        txn.get(LogicalKey::MaintenanceHint {
            index: manifest.logical_index_id(),
            tree_key: key,
            partition,
        })
        .await
        .expect("read hint")
        .is_some()
    };

    for (use_clear, metric) in [(false, Metric::L2), (true, Metric::Cosine)] {
        let backend = if use_clear {
            backend_with_clear()
        } else {
            backend()
        };
        let cfg = IndexConfig::new(2, metric)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("bucket", DataType::I64).expect("bucket"),
                FieldSchema::new("tag", DataType::I64)
                    .expect("tag")
                    .with_synopsis(SynopsisConfig::MinMaxBloom {
                        expected_distinct: NonZeroU32::new(16).expect("nonzero"),
                        false_positive_rate: 0.01,
                    })
                    .expect("synopsis"),
            ])
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("tree key")
            .with_leaf_partition_entries(2, 4)
            .and_then(|c| c.with_internal_partition_entries(2, 8))
            .expect("bounds");
        let (runtime, index, manifest, key) = open_index(&backend, cfg).await;

        // Seed 6 distinct vectors into root leaf pk(1) (exceeds max=4).
        let seed_points: [(u8, [f32; 2], i64); 6] = [
            (1, [1.0, 0.1], 10),
            (2, [1.0, 0.2], 20),
            (3, [1.0, 0.3], 30),
            (4, [-1.0, 0.8], 40),
            (5, [-1.0, 0.9], 50),
            (6, [-1.0, 1.0], 60),
        ];
        for &(n, vec2, tag) in &seed_points {
            index
                .insert(
                    Record::new(rid(n), vec2.to_vec(), vec![Value::I64(1), Value::I64(tag)])
                        .expect("record"),
                )
                .await
                .expect("insert");
        }
        assert!(has_hint(backend.clone(), manifest.clone(), key.clone(), pk(1)).await);

        // 1. Root leaf split commits in 1 single write transaction without clear_range.
        backend.reset_operation_counts();
        let root_step = split::advance(&backend, &manifest, &key, pk(1), &retry())
            .await
            .expect("root atomic split");
        let root_counts = backend.operation_counts();
        assert_eq!(
            root_counts.begin_write, 1,
            "root atomic split must use 1 write txn"
        );
        assert_eq!(
            root_counts.clear_range, 0,
            "root must never use clear_range"
        );
        let Advance::Completed {
            left: root_left,
            right: root_right,
            parent: None,
        } = root_step
        else {
            panic!("expected 1-txn root Completed, got {root_step:?}");
        };
        assert!(!has_hint(backend.clone(), manifest.clone(), key.clone(), pk(1)).await);
        for target in [root_left, root_right] {
            let hdr = header_of(&backend, &manifest, &key, target)
                .await
                .expect("target header");
            assert_eq!(hdr.state(), PartitionState::Ready);
            assert_eq!(hdr.cache_epoch(), 1);
            assert_eq!(hdr.parent_hint(), Some(pk(1)));
            assert!(
                drain_header_of(&backend, &manifest, &key, target)
                    .await
                    .is_none()
            );
            assert!(
                drain_synopsis_of(&backend, &manifest, &key, target)
                    .await
                    .is_none()
            );
            assert!(
                centroid_of(&backend, &manifest, &key, target)
                    .await
                    .is_none()
            );
            let syn = synopsis_of(&backend, &manifest, &key, target)
                .await
                .expect("exact target synopsis");
            let leaf_entries = scan_leaf_entries(&backend, &manifest, &key, target).await;
            let min_tag = leaf_entries
                .iter()
                .map(|(_, e)| match e.fields()[0] {
                    Value::I64(v) => v,
                    _ => panic!("expected i64"),
                })
                .min()
                .unwrap();
            let max_tag = leaf_entries
                .iter()
                .map(|(_, e)| match e.fields()[0] {
                    Value::I64(v) => v,
                    _ => panic!("expected i64"),
                })
                .max()
                .unwrap();
            assert_eq!(syn.fields()[0].minimum(), Some(Value::I64(min_tag)));
            assert_eq!(syn.fields()[0].maximum(), Some(Value::I64(max_tag)));
        }
        assert_verify_clean(&index).await;

        // 2. Overfill one non-root leaf (`root_left`), then split atomically in 1 write txn.
        for (idx, tag) in [(10_u8, 100_i64), (11, 200), (12, 300)] {
            index
                .insert(
                    Record::new(
                        rid(idx),
                        vec![1.0, 0.15 + f32::from(idx - 10) * 0.05],
                        vec![Value::I64(1), Value::I64(tag)],
                    )
                    .expect("record"),
                )
                .await
                .expect("insert");
        }
        let over_leaf = reachable_leaves(&backend, &manifest, &key)
            .await
            .into_iter()
            .find(|(_, hdr)| hdr.entry_count() > 4)
            .map(|(p, _)| p)
            .expect("overfull non-root leaf");
        assert!(has_hint(backend.clone(), manifest.clone(), key.clone(), over_leaf).await);
        let parent_before = header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("parent before");

        backend.reset_operation_counts();
        let leaf_step = split::advance(&backend, &manifest, &key, over_leaf, &retry())
            .await
            .expect("non-root atomic split");
        let leaf_counts = backend.operation_counts();
        assert_eq!(
            leaf_counts.begin_write, 1,
            "non-root atomic split must use 1 write txn"
        );
        assert_eq!(
            leaf_counts.clear_range,
            usize::from(use_clear),
            "clear_range used iff backend supports TransactionalClear"
        );
        let Advance::Completed {
            left,
            right,
            parent: Some(parent_pk),
        } = leaf_step
        else {
            panic!("expected 1-txn non-root Completed, got {leaf_step:?}");
        };
        assert_eq!(parent_pk, pk(1));
        assert!(
            header_of(&backend, &manifest, &key, over_leaf)
                .await
                .is_none()
        );
        assert!(!has_hint(backend.clone(), manifest.clone(), key.clone(), over_leaf).await);

        let parent_after = header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("parent after");
        assert_eq!(parent_after.entry_count(), parent_before.entry_count() + 1);
        assert_eq!(parent_after.cache_epoch(), parent_before.cache_epoch() + 1);
        assert_eq!(parent_after.child_edits(), parent_before.child_edits() + 3);
        let delta: ChildDelta = read_child_delta(
            backend.clone(),
            manifest.clone(),
            key.clone(),
            pk(1),
            parent_after.cache_epoch(),
        )
        .await;
        let mut expected_added = vec![left, right];
        expected_added.sort_unstable();
        assert_eq!(delta.added(), expected_added.as_slice());
        assert_eq!(delta.removed(), &[over_leaf]);

        for target in [left, right] {
            let hdr = header_of(&backend, &manifest, &key, target)
                .await
                .expect("target header");
            assert_eq!(hdr.state(), PartitionState::Ready);
            assert_eq!(hdr.cache_epoch(), 1);
            assert_eq!(hdr.parent_hint(), Some(pk(1)));
            assert!(
                drain_header_of(&backend, &manifest, &key, target)
                    .await
                    .is_none()
            );
            assert!(
                drain_synopsis_of(&backend, &manifest, &key, target)
                    .await
                    .is_none()
            );
            assert!(
                centroid_of(&backend, &manifest, &key, target)
                    .await
                    .is_none()
            );
        }
        assert_verify_clean(&index).await;
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_leaf_split_falls_back_to_expose_on_concurrent_epoch_bump() {
    use ktann::storage::backend::{AdmissionBudget, Capabilities, HardLimits};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;

    /// Backend wrapper that pauses right before the first `begin_write` so a
    /// concurrent foreground insert deterministically bumps `Header.cache_epoch`
    /// between `split::advance`'s read snapshot and its write transaction.
    #[derive(Clone)]
    struct InterceptFirstWrite {
        inner: MemoryBackend,
        armed: Arc<AtomicBool>,
        entered: Arc<Notify>,
        proceed: Arc<Notify>,
    }

    impl Backend for InterceptFirstWrite {
        type ReadTxn<'a> = crate::support::MemoryReadTxn;
        type WriteTxn<'a> = crate::support::MemoryWriteTxn<'a>;

        fn hard_limits(&self) -> HardLimits {
            self.inner.hard_limits()
        }

        fn admission_budget(&self) -> AdmissionBudget {
            self.inner.admission_budget()
        }

        fn capabilities(&self) -> Capabilities {
            self.inner.capabilities()
        }

        async fn begin_read(&self) -> ktann::api::Result<Self::ReadTxn<'_>> {
            self.inner.begin_read().await
        }

        async fn begin_write(&self) -> ktann::api::Result<Self::WriteTxn<'_>> {
            if self.armed.swap(false, Ordering::SeqCst) {
                self.entered.notify_one();
                self.proceed.notified().await;
            }
            self.inner.begin_write().await
        }
    }

    let raw_backend = backend();
    let (runtime, index, manifest, key) = open_index(&raw_backend, config(2, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;

    // Capture exact baseline centroids on the pre-race snapshot to verify the
    // fallback write reuses the already-trained centroids bit-for-bit.
    let expected_centroids =
        train_split_centroids(read_txn(&raw_backend, &manifest).await, &key, pk(1))
            .await
            .expect("baseline centroids");

    let entered = Arc::new(Notify::new());
    let proceed = Arc::new(Notify::new());
    let intercept = InterceptFirstWrite {
        inner: raw_backend.clone(),
        armed: Arc::new(AtomicBool::new(true)),
        entered: Arc::clone(&entered),
        proceed: Arc::clone(&proceed),
    };

    raw_backend.reset_operation_counts();
    let split_manifest = manifest.clone();
    let split_key = key.clone();
    let split_task = tokio::spawn(async move {
        split::advance(&intercept, &split_manifest, &split_key, pk(1), &retry()).await
    });

    // Wait until `split::advance` finishes its read snapshot + training and is
    // about to open its write transaction, then mutate pk(1) concurrently.
    entered.notified().await;
    insert_records(&index, &mut records, &[(99, 50.0)]).await;
    let writes_before_resume = raw_backend.operation_counts().begin_write;
    proceed.notify_one();

    let step = split_task
        .await
        .expect("split task join")
        .expect("fallback expose succeeds");
    let writes_after_resume = raw_backend.operation_counts().begin_write;
    assert_eq!(
        writes_after_resume - writes_before_resume,
        1,
        "fallback to expose_split must commit in the exact same single write txn"
    );
    let Advance::Exposed { left, right } = step else {
        panic!("expected same-transaction Exposed fallback on cache_epoch bump, got {step:?}");
    };
    assert_eq!(
        state_of(&raw_backend, &manifest, &key, pk(1)).await,
        Some(PartitionTransition::DrainingSplit { left, right })
    );
    assert_eq!(
        centroid_of(&raw_backend, &manifest, &key, left)
            .await
            .as_ref(),
        Some(expected_centroids.left()),
        "fallback must reuse already-trained left centroid"
    );
    assert_eq!(
        centroid_of(&raw_backend, &manifest, &key, right)
            .await
            .as_ref(),
        Some(expected_centroids.right()),
        "fallback must reuse already-trained right centroid"
    );
    assert!(
        drain_header_of(&raw_backend, &manifest, &key, left)
            .await
            .is_some()
    );
    assert!(
        drain_header_of(&raw_backend, &manifest, &key, right)
            .await
            .is_some()
    );

    // Drain and complete cleanly, preserving the concurrent insert.
    complete_split_via_advance(&raw_backend, &manifest, &key, pk(1)).await;
    assert_searchable(&raw_backend, &manifest, &key, &records).await;
    assert_verify_clean(&index).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_leaf_split_falls_back_to_expose_under_tight_admission_budget() {
    use crate::support::TestConfig;
    use ktann::storage::backend::{AdmissionBudget, Capabilities, HardLimits};

    // Case A: tight `max_mutations` (fits expose_split + small drain batches,
    // but too small for a 10-entry atomic leaf split).
    // Case B: tight `max_mutation_bytes` with non-zero adapter key overhead.
    let cases = [
        AdmissionBudget {
            max_mutations: 24,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        },
        AdmissionBudget {
            max_mutations: 1_000,
            max_mutation_bytes: 2_800,
            mutation_key_overhead_bytes: 32,
        },
    ];

    for tight_budget in cases {
        let test_cfg = TestConfig::new(
            HardLimits {
                max_key_bytes: 1_024,
                max_value_bytes: 4_096,
            },
            tight_budget,
            Capabilities {
                transactional_clear_range: false,
            },
        );
        let backend = MemoryBackend::with_test_config(test_cfg);
        let (runtime, index, manifest, key) = open_index(&backend, config(2, 4)).await;
        let records = seed_records(&index, 1, 10).await;

        backend.reset_operation_counts();
        let first = split::advance(&backend, &manifest, &key, pk(1), &retry())
            .await
            .expect("tight budget must fall back to expose_split, not LimitExceeded");
        assert_eq!(backend.operation_counts().begin_write, 1);
        let Advance::Exposed { left, right } = first else {
            panic!("expected Exposed fallback under tight budget {tight_budget:?}, got {first:?}");
        };
        assert_eq!(
            state_of(&backend, &manifest, &key, pk(1)).await,
            Some(PartitionTransition::DrainingSplit { left, right })
        );

        complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
        assert_searchable(&backend, &manifest, &key, &records).await;
        assert_verify_clean(&index).await;
        runtime.shutdown().await.expect("shutdown");
    }
}
