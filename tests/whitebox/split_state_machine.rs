//! Searchable split state machine contract tests.
//!
//! Every committed split phase must stay searchable and preserve exact
//! membership; moves atomically update target/source state and Record
//! Location; work per transaction is bounded; completion uses exact zero
//! counts; crashes and conflicts at every transition are covered.

use std::collections::BTreeMap;

use bytes::Bytes;
use ktann::api::{ErrorKind, Index, IndexConfig, PartitionKey, TreeId, Value, VerifyOptions};
use ktann::maintenance::routing::route_leaf;
use ktann::maintenance::split::{self, Advance};
use ktann::maintenance::training::train_split_centroids;
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::topology::{Fence, ReservedSplitKeys};
use ktann::storage::values::{
    ChildEntry, IndexManifest, LeafCenterValue, LeafEntry, PartitionCentroid, PartitionState,
    PartitionTransition, PersistentValue, RecordLocation, ValueCodec, VectorRecord,
};
use ktann::storage::{MutationBuilder, WriteLogicalTxn, membership, topology, tree_manifest};

use crate::support::builders::{
    LeafMove, create_committed_tree, pk, read_txn, tid, tree_id_of, tree_key, write_txn,
};
use crate::support::topology_probe::{
    StagedWrite, TreeKeys, all_partitions, assert_exact_membership, assert_fault_kind,
    assert_searchable, backend, config, drive_split_to_completion, edge_of, header_of, hint_of,
    leaf_center_of, leaf_entry_of, location_of, make_runtime, plant_orphan_record, put_entries,
    reachable_leaves, record, retry, rid, root_of, scan_child_entries, scan_leaf_entries,
    seed_records, stage_drained_branch, stage_foreground_write, state_of,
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
) -> (PartitionKey, PartitionKey) {
    let tree_id = tree_id_of(backend, manifest, key).await;
    let outcome = split::expose_targets(backend, manifest, tree_id, source, &retry())
        .await
        .expect("expose");
    match outcome {
        split::TargetExposure::Exposed { left, right } => (left, right),
        other => panic!("expected Exposed, got {other:?}"),
    }
}

/// Drives `split::advance` to completion and asserts the terminal outcome.
async fn complete_split_via_advance(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> (PartitionKey, PartitionKey, Option<PartitionKey>) {
    let outcomes = drive_split_to_completion(backend, manifest, key, partition).await;
    match outcomes.last() {
        Some(&Advance::Completed {
            left,
            right,
            parent,
        }) => (left, right, parent),
        other => panic!("expected Completed, got {other:?}"),
    }
}

/// Drains one split source to exact zero, one bounded batch at a time,
/// returning the total moved entries.
async fn drain_to_zero(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    source: PartitionKey,
) -> usize {
    let tree_id = tree_id_of(backend, manifest, key).await;
    let mut moved_total = 0_usize;
    loop {
        match split::drain_batch(backend, manifest, tree_id, source, &retry())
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

/// Reads one raw leaf drain candidate, protecting its Record Location, inside
/// the caller's transaction.
async fn read_raw_drain_candidate<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    leaf: PartitionKey,
    id: Bytes,
    target: PartitionKey,
) -> LeafMove {
    let raw_leaf_entry =
        topology::read_raw_leaf_drain_candidates(txn, tree_id, leaf, std::slice::from_ref(&id))
            .await
            .expect("read raw candidate")
            .pop()
            .flatten()
            .expect("candidate exists");
    let routing = topology::read_routing_vector(txn, &id)
        .await
        .expect("routing vector");
    LeafMove {
        record_id: id,
        raw_leaf_entry,
        target,
        routing,
    }
}

/// Fences `source`'s `DrainingSplit` structure and both targets' structure
/// in `txn` and delegates to [`topology::relocate_raw_leaf_entries`].
async fn relocate_split_leaf<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    moves: &[LeafMove],
) -> ktann::api::Result<usize> {
    let index = manifest.logical_index_id();
    let source_header = topology::header_for_update(txn, index, tree_id, source, Fence::Structure)
        .await?
        .expect("source header");
    let targets = topology::lock_split_targets(txn, tree_id, source, source_header).await?;
    let moves: Vec<_> = moves.iter().map(LeafMove::entry).collect();
    topology::relocate_raw_leaf_entries(txn, tree_id, &targets, &moves)
        .await
        .map(|(moved, _)| moved)
}

/// Locks `source` and target internal Headers in `txn` and delegates to
/// [`topology::relocate_child_entries`].
async fn relocate_children<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    moves: Vec<(PartitionKey, ChildEntry, PartitionKey)>,
) -> ktann::api::Result<usize> {
    let index = manifest.logical_index_id();
    let source_header = topology::header_for_update(txn, index, tree_id, source, Fence::Structure)
        .await?
        .expect("source header");
    let targets = match source_header.transition() {
        PartitionTransition::DrainingSplit { .. } => {
            topology::lock_split_targets(txn, tree_id, source, source_header).await?
        }
        PartitionTransition::Merging => {
            let targets: Vec<PartitionKey> = moves.iter().map(|&(_, _, t)| t).collect();
            topology::lock_ready_targets(txn, tree_id, source, source_header, &targets)
                .await?
                .expect("Ready merge targets")
        }
        other => panic!("unexpected internal relocation source transition {other:?}"),
    };
    topology::relocate_child_entries(txn, tree_id, &targets, moves)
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
    target: RecordLocation,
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
async fn seed_over_max_root(backend: &MemoryBackend) -> (IndexManifest, TreeKey, TreeId) {
    let (runtime, index, manifest, key) = open_index(backend, config(1, 4)).await;
    seed_records(&index, 1, 6).await;
    let tree_id = tree_id_of(backend, &manifest, &key).await;
    runtime.shutdown().await.expect("shutdown");
    (manifest, key, tree_id)
}

/// Reserves one split's never-reused keys from the index-wide `KeyAllocator` in
/// a committed transaction, as split drivers do before exposing.
async fn reserve_split_keys(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    is_root: bool,
) -> ReservedSplitKeys {
    let mut txn = write_txn(backend, manifest).await;
    let count = if is_root { 3 } else { 2 };
    let reservation = tree_manifest::reserve_keys(&mut txn, count)
        .await
        .expect("reserve split keys");
    txn.commit().await.expect("commit reservation");
    let first = reservation.next_raw();
    if is_root {
        ReservedSplitKeys::root(pk(first), pk(first + 1), pk(first + 2))
    } else {
        ReservedSplitKeys::non_root(pk(first), pk(first + 1))
    }
}

/// Installs a drained non-root split fixture: root PK 1 at level 2 with leaf
/// children PK 2 (the drained source) and PK 3, and exposed targets PK 4 and
/// PK 5. Returns the tree's `TreeId` after committing the fixture.
async fn seed_completable_non_root_split(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> TreeId {
    let tree_id = create_committed_tree(backend, manifest, key).await;

    let k = TreeKeys::new(manifest, tree_id);
    let mut txn = write_txn(backend, manifest).await;
    stage_drained_branch(
        &mut txn,
        manifest,
        tree_id,
        PartitionTransition::DrainingSplit {
            left: pk(4),
            right: pk(5),
        },
    )
    .await;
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
                vec![(
                    LogicalKey::LeafCenter {
                        index: manifest.logical_index_id(),
                        tree_id,
                        partition: target,
                    },
                    PersistentValue::LeafCenter(LeafCenterValue::quantize(&[1.0]).expect("center")),
                )],
            ],
        )
        .await;
    }
    txn.commit().await.expect("commit fixture");
    tree_id
}

// ---------------------------------------------------------------------------
// Lifecycle: completion under both backend capability branches.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completion_uses_range_clear() {
    {
        let backend = backend();
        let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
        let mut records = seed_records(&index, 1, 6).await;

        let (left_leaf, _right_leaf, new_root) =
            complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
        let root = root_of(&backend, &manifest, &key).await;
        assert_eq!(Some(root), new_root);
        assert_ne!(root, pk(1));
        insert_records(&index, &mut records, &[(10, 0.25), (11, 0.75), (12, 1.25)]).await;
        let (target_left, target_right, _) =
            complete_split_via_advance(&backend, &manifest, &key, left_leaf).await;

        // Both point deletes and transactional range clear remove the source
        // edge and full source prefix, decrement the parent count, and promote
        // both targets to Ready.
        assert_eq!(
            edge_of(&backend, &manifest, &key, root, left_leaf).await,
            None
        );
        assert_eq!(
            header_of(&backend, &manifest, &key, root)
                .await
                .expect("root header")
                .entry_count(),
            3
        );
        assert_eq!(header_of(&backend, &manifest, &key, left_leaf).await, None);
        assert_eq!(state_of(&backend, &manifest, &key, left_leaf).await, None);
        assert!(
            scan_leaf_entries(&backend, &manifest, &key, left_leaf)
                .await
                .is_empty()
        );
        for target in [target_left, target_right] {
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
    let (left_leaf, right_leaf, new_root) =
        complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    let root_l2 = root_of(&backend, &manifest, &key).await;
    assert_eq!(Some(root_l2), new_root);
    assert_ne!(root_l2, pk(1));
    insert_records(&index, &mut records, &[(10, 0.25), (11, 0.75), (12, 1.25)]).await;
    complete_split_via_advance(&backend, &manifest, &key, left_leaf).await;
    insert_records(&index, &mut records, &[(13, 3.25), (14, 3.75), (15, 4.25)]).await;
    complete_split_via_advance(&backend, &manifest, &key, right_leaf).await;
    assert_eq!(
        header_of(&backend, &manifest, &key, root_l2)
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
    let root_header = header_of(&backend, &manifest, &key, root_l2)
        .await
        .expect("root header");
    assert_eq!(root_header.entry_count(), 5);
    assert_eq!(root_header.level(), 2);

    let (target, _) = expose_split_targets(&backend, &manifest, &key, root_l2).await;
    let root_l3 = root_of(&backend, &manifest, &key).await;
    assert_ne!(root_l3, root_l2);
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let (child_pk, child_entry) =
        scan_child_entries(&backend, &manifest, &key, root_l2).await[0].clone();
    {
        let mut attempt = write_txn(&backend, &manifest).await;
        let moves = vec![
            (child_pk, child_entry.clone(), target),
            (child_pk, child_entry, target),
        ];
        assert_eq!(
            relocate_children(&mut attempt, &manifest, tree_id, root_l2, moves)
                .await
                .expect_err("duplicate child in batch")
                .kind(),
            ErrorKind::Corruption
        );
        drop(attempt);
    }

    // The former root drains Child Entries — no Record Location work — and
    // retires once empty, leaving the new level-3 root Ready.
    complete_split_via_advance(&backend, &manifest, &key, root_l2).await;
    assert_eq!(header_of(&backend, &manifest, &key, root_l2).await, None);
    let root_header = header_of(&backend, &manifest, &key, root_l3)
        .await
        .expect("new root header");
    assert_eq!(root_header.level(), 3);
    assert_eq!(root_header.entry_count(), 2);
    assert_eq!(root_header.state(), PartitionState::Ready);
    assert_searchable(&backend, &manifest, &key, &records).await;

    // The two level-2 targets are Ready and partition the former children.
    let children = scan_child_entries(&backend, &manifest, &key, root_l3).await;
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
    let tree_id = {
        let mut txn = write_txn(&backend, &manifest).await;
        let created =
            tree_manifest::create_tree(&mut txn, &key, &vec![0.0; manifest.config().dimension()])
                .await
                .expect("create tree");
        let tree_id = match created {
            tree_manifest::TreeCreation::Created(id) => id,
            other => panic!("expected Created, got {other:?}"),
        };
        let k = TreeKeys::new(&manifest, tree_id);
        // Reserve the fixture's Partition Keys so the split allocates fresh
        // never-reused targets (`create_tree` consumed ID 2 on this keyed index).
        let reservation = tree_manifest::reserve_keys(&mut txn, 16)
            .await
            .expect("reserve fixture keys");
        assert_eq!(reservation.last_partition(), pk(18));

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
        tree_id
    };

    // Atomic 2-state exposure reserves the never-reused pair after the
    // fixture's range, trains from the five Child Entry centroids, and installs
    // both `ReceivingSplit` targets into the parent with exact parent_hint.
    let exposed = split::expose_targets(&backend, &manifest, tree_id, pk(2), &retry())
        .await
        .expect("expose");
    let split::TargetExposure::Exposed { left, right } = exposed else {
        panic!("split must expose, got {exposed:?}");
    };
    assert_eq!((left, right), (pk(19), pk(20)));
    // Both targets were installed into the source's parent with their
    // centroids and exact parent_hint, growing the root's exact count to four.
    for (target, expected_centroid) in [(left, &[0.5][..]), (right, &[3.0][..])] {
        let edge = edge_of(&backend, &manifest, &key, pk(1), target)
            .await
            .expect("target edge");
        assert_eq!(
            edge.model(),
            &PartitionCentroid::new(expected_centroid).unwrap()
        );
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

    // Drain: Child Entries move to the nearer parent ChildEntry centroid with no
    // Record Location or Vector Record work.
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

    let completed = split::complete_split(&backend, &manifest, tree_id, pk(2), &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completed,
        topology::FinalizeOutcome::Finalized { .. }
    ));
    assert_eq!(header_of(&backend, &manifest, &key, pk(2)).await, None);
    assert_eq!(edge_of(&backend, &manifest, &key, pk(1), pk(2)).await, None);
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
    // transaction, installing a fresh new root above two targets.
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
    assert_eq!(outcomes.len(), 1);
    let Advance::Completed {
        parent: Some(expected_root),
        ..
    } = outcomes[0]
    else {
        panic!(
            "expected 1-txn Completed with new root, got {:?}",
            outcomes[0]
        );
    };
    assert_ne!(expected_root, pk(1));
    let new_root = root_of(&backend, &manifest, &key).await;
    assert_eq!(new_root, expected_root);

    // A settled partition is Idle, and a never-created or removed partition
    // has nothing to maintain.
    assert_eq!(
        split::advance(&backend, &manifest, tree_id, new_root, &retry())
            .await
            .expect("settled"),
        Advance::Idle
    );
    assert_eq!(
        split::advance(&backend, &manifest, tree_id, pk(1), &retry())
            .await
            .expect("retired root is idle"),
        Advance::Idle
    );
    assert_eq!(
        split::advance(&backend, &manifest, tree_id, pk(99), &retry())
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
    let (left, _) = expose_split_targets(&backend, &manifest, &key, over).await;
    assert_eq!(
        split::advance(&backend, &manifest, tree_id, left, &retry())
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
        split::expose_targets(&backend, &manifest, tree_id, over, &retry())
            .await
            .expect("expose"),
        split::TargetExposure::SourceAdvanced
    );
    assert_eq!(
        split::drain_batch(&backend, &manifest, tree_id, over, &retry())
            .await
            .expect("drain"),
        split::DrainStep::SourceAdvanced
    );
    assert_eq!(
        split::complete_split(&backend, &manifest, tree_id, over, &retry())
            .await
            .expect("complete"),
        topology::FinalizeOutcome::AlreadyCompleted
    );
    assert_eq!(
        split::advance(&backend, &manifest, tree_id, over, &retry())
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
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;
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
        let (manifest, key, tree_id) = seed_over_max_root(&backend).await;
        let trained = train_split_centroids(read_txn(&backend, &manifest).await, tree_id, pk(1))
            .await
            .expect("train");
        let reserved = reserve_split_keys(&backend, &manifest, true).await;
        let expected_root = reserved.new_root.expect("root split reservation");
        let (left_pk, right_pk) = (reserved.left, reserved.right);

        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let exposed = topology::split_or_expose(
            &mut txn,
            tree_id,
            pk(1),
            reserved,
            [trained.left(), trained.right()],
            Some(trained.source()),
            None,
            &[],
        )
        .await
        .expect("expose op");
        assert!(matches!(
            exposed,
            topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                left,
                right,
                ..
            }) if left == left_pk && right == right_pk
        ));
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);

        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::split_or_expose(
            &mut retry_txn,
            tree_id,
            pk(1),
            reserved,
            [trained.left(), trained.right()],
            Some(trained.source()),
            None,
            &[],
        )
        .await
        .expect("redriven expose");
        match fault {
            CommitFault::UnknownApplied => {
                // The committed exposure is adopted: the redrive writes nothing
                // and persisted centroids stand untouched.
                assert_eq!(
                    redriven,
                    topology::SplitStart::Exposure(topology::ExposeOutcome::AlreadyExposed {
                        left: left_pk,
                        right: right_pk
                    })
                );
                for target in [left_pk, right_pk] {
                    assert_eq!(
                        state_of(&backend, &manifest, &key, target).await,
                        Some(PartitionTransition::ReceivingSplit { source: pk(1) })
                    );
                }
                assert_eq!(
                    state_of(&backend, &manifest, &key, pk(1)).await,
                    Some(PartitionTransition::DrainingSplit {
                        left: left_pk,
                        right: right_pk,
                    })
                );
            }
            _ => assert!(matches!(
                redriven,
                topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                    left,
                    right,
                    ..
                }) if left == left_pk && right == right_pk
            )),
        }
        retry_txn.commit().await.expect("retry commits");

        // The published centroids live in new_root's ChildEntries and each
        // target's LeafCenter, however many attempts it took.
        let new_root = root_of(&backend, &manifest, &key).await;
        assert_eq!(new_root, expected_root);
        assert_eq!(
            edge_of(&backend, &manifest, &key, new_root, left_pk)
                .await
                .expect("left edge")
                .model(),
            trained.left()
        );
        assert_eq!(
            edge_of(&backend, &manifest, &key, new_root, right_pk)
                .await
                .expect("right edge")
                .model(),
            trained.right()
        );
        assert_eq!(
            leaf_center_of(&backend, &manifest, &key, left_pk)
                .await
                .expect("left leaf center"),
            LeafCenterValue::quantize(&trained.left().components()).expect("left center")
        );
        assert_eq!(
            leaf_center_of(&backend, &manifest, &key, right_pk)
                .await
                .expect("right leaf center"),
            LeafCenterValue::quantize(&trained.right().components()).expect("right center")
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
        let (manifest, key, tree_id) = seed_over_max_root(&backend).await;
        expose_split_targets(&backend, &manifest, &key, pk(1)).await;
        let new_root = root_of(&backend, &manifest, &key).await;
        assert_ne!(new_root, pk(1));

        // Drain everything, then finalize under the injected fault.
        drain_to_zero(&backend, &manifest, &key, pk(1)).await;
        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        topology::finalize_split(&mut txn, tree_id, pk(1))
            .await
            .expect("finalize op");
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);

        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::finalize_split(&mut retry_txn, tree_id, pk(1))
            .await
            .expect("redriven finalize");
        match fault {
            // The committed finalize retired the former root through the exact
            // non-root path, reporting AlreadyCompleted on redrive.
            CommitFault::UnknownApplied => {
                assert_eq!(redriven, topology::FinalizeOutcome::AlreadyCompleted)
            }
            _ => assert!(matches!(
                redriven,
                topology::FinalizeOutcome::Finalized { .. }
            )),
        }
        retry_txn.commit().await.expect("retry commits");

        assert_eq!(header_of(&backend, &manifest, &key, pk(1)).await, None);
        let root_header = header_of(&backend, &manifest, &key, new_root)
            .await
            .expect("new root header");
        assert_eq!(root_header.level(), 2);
        assert_eq!(root_header.state(), PartitionState::Ready);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_recovers_from_unknown_outcomes_without_losing_membership() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let records = seed_records(&index, 1, 6).await;
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    // The first batch's commit reports an unknown outcome after applying.
    backend
        .push_fault(CommitFault::UnknownApplied)
        .expect("push fault");
    let error = split::drain_batch(&backend, &manifest, tree_id, pk(1), &retry())
        .await
        .expect_err("unknown outcome");
    assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
    // Never retried blindly; rediscovery skips the already-moved prefix.
    assert_searchable(&backend, &manifest, &key, &records).await;
    loop {
        match split::drain_batch(&backend, &manifest, tree_id, pk(1), &retry())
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
    let completed = split::complete_split(&backend, &manifest, tree_id, pk(1), &retry())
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
async fn a_concurrent_source_write_commits_alongside_exposure() {
    let backend = backend();
    let (manifest, key, tree_id) = seed_over_max_root(&backend).await;

    // Exposure fences only the source's structure, and an insert into the
    // Ready source only adds to its Leaf Counter, so neither aborts the
    // other: the insert stays in the source and drains like every other
    // entry the counter accounts for (ADR 0014).
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, tree_id, pk(1))
        .await
        .expect("train");
    let reserved = reserve_split_keys(&backend, &manifest, true).await;
    let (left_pk, right_pk) = (reserved.left, reserved.right);
    let runtime = make_runtime(backend.clone());
    let index = runtime.open_index("index").await.expect("open");
    let mut attempt = write_txn(&backend, &manifest).await;
    let exposed = topology::split_or_expose(
        &mut attempt,
        tree_id,
        pk(1),
        reserved,
        [trained.left(), trained.right()],
        Some(trained.source()),
        None,
        &[],
    )
    .await
    .expect("expose op");
    assert!(matches!(
        exposed,
        topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
            left,
            right,
            ..
        }) if left == left_pk && right == right_pk
    ));
    index
        .insert(record(&rid(20), 2.5, 1))
        .await
        .expect("insert");
    attempt
        .commit()
        .await
        .expect("exposure commits alongside a concurrent source write");
    assert_eq!(
        location_of(&backend, &manifest, &rid(20))
            .await
            .expect("location")
            .leaf(),
        pk(1)
    );

    drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
    let leaf = location_of(&backend, &manifest, &rid(20))
        .await
        .expect("location")
        .leaf();
    assert!(leaf == left_pk || leaf == right_pk, "drained into a target");
    // Every reachable leaf's exact count matches its scanned entries.
    let leaves = reachable_leaves(&backend, &manifest, &key).await;
    assert!(leaves.contains_key(&leaf));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_exposure_aborts_the_losing_attempt() {
    let backend = backend();
    let (manifest, _key, tree_id) = seed_over_max_root(&backend).await;
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, tree_id, pk(1))
        .await
        .expect("train");

    // A concurrent worker exposing the same split conflicts on the
    // update-protected source Header. The losing attempt's keys never
    // persist, so it may name any fresh keys.
    let mut attempt = write_txn(&backend, &manifest).await;
    let exposed = topology::split_or_expose(
        &mut attempt,
        tree_id,
        pk(1),
        ReservedSplitKeys::root(pk(2), pk(3), pk(4)),
        [trained.left(), trained.right()],
        Some(trained.source()),
        None,
        &[],
    )
    .await
    .expect("expose op");
    assert!(matches!(
        exposed,
        topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
            left,
            right,
            ..
        }) if left == pk(3) && right == pk(4)
    ));
    let split::TargetExposure::Exposed {
        left: win_left,
        right: win_right,
    } = split::expose_targets(&backend, &manifest, tree_id, pk(1), &retry())
        .await
        .expect("concurrent expose")
    else {
        panic!("concurrent expose must succeed");
    };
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
        tree_id,
        pk(1),
        ReservedSplitKeys::root(pk(2), pk(3), pk(4)),
        [trained.left(), trained.right()],
        Some(trained.source()),
        None,
        &[],
    )
    .await
    .expect("redriven expose");
    assert_eq!(
        redriven,
        topology::SplitStart::Exposure(topology::ExposeOutcome::AlreadyExposed {
            left: win_left,
            right: win_right
        })
    );
    txn.commit().await.expect("redrive writes nothing");
    assert_eq!(backend.db_key_count(), key_count, "no writes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stale_worker_cannot_recreate_a_target_after_completion() {
    let backend = backend();
    let (manifest, key, tree_id) = seed_over_max_root(&backend).await;
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, tree_id, pk(1))
        .await
        .expect("train");
    complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    let new_root = root_of(&backend, &manifest, &key).await;
    let key_count = backend.db_key_count();

    // The split is complete: the former root pk(1) is retired (SourceAdvanced)
    // and new_root holds only 2 entries <= max (NotEligible), so stale exposure
    // attempts on either abandon without writing.
    for (partition, expected) in [
        (pk(1), topology::ExposeOutcome::SourceAdvanced),
        (new_root, topology::ExposeOutcome::NotEligible),
    ] {
        let mut txn = write_txn(&backend, &manifest).await;
        let outcome = topology::split_or_expose(
            &mut txn,
            tree_id,
            partition,
            ReservedSplitKeys::root(pk(10), pk(11), pk(12)),
            [trained.left(), trained.right()],
            Some(trained.source()),
            None,
            &[],
        )
        .await
        .expect("stale expose");
        assert_eq!(outcome, topology::SplitStart::Exposure(expected));
        txn.commit().await.expect("nothing written");
    }
    assert_eq!(backend.db_key_count(), key_count, "no orphan writes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_drain_move_conflicts_with_a_foreground_delete() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let (_left, right) = expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    // The drain's update-protected Record Location read conflicts with a concurrent
    // delete of the same record; the batch retries and skips the moved entry.
    let mut attempt = write_txn(&backend, &manifest).await;
    let candidate = read_raw_drain_candidate(&mut attempt, tree_id, pk(1), rid(3), right).await;
    assert!(index.delete(rid(3)).await.expect("delete"));
    records.retain(|(id, _)| *id != rid(3));
    relocate_split_leaf(&mut attempt, &manifest, tree_id, pk(1), &[candidate])
        .await
        .expect("relocate op");
    let error = attempt.commit().await.expect_err("delete conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // The retried batch skips the vanished entry; membership stays exact.
    drain_to_zero(&backend, &manifest, &key, pk(1)).await;
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completion_hints_a_promoted_target_whose_mark_a_concurrent_cleanup_deleted() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let tree_id = seed_completable_non_root_split(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);

    // Completion observes PK 4 within bounds (3 of at most 4 entries).
    let mut finalize = write_txn(&backend, &manifest).await;
    topology::finalize_split(&mut finalize, tree_id, pk(2))
        .await
        .expect("finalize");

    // Concurrent foreground writes push PK 4 past the maximum and mark it; a
    // cleanup then deletes the mark because a `ReceivingSplit` target is not
    // actionable. Neither touches the target structure completion protects.
    let mut concurrent = write_txn(&backend, &manifest).await;
    let grown_counter = k
        .header(
            pk(4),
            1,
            5,
            3,
            PartitionTransition::ReceivingSplit { source: pk(2) },
        )
        .into_iter()
        .filter(|(key, _)| matches!(key, LogicalKey::LeafCounter { .. }))
        .collect();
    put_entries(&mut concurrent, [grown_counter]).await;
    concurrent
        .delete(k.hint_key(pk(4)))
        .await
        .expect("delete hint");
    concurrent.commit().await.expect("concurrent writes commit");
    finalize.commit().await.expect("completion commits");

    let promoted = header_of(&backend, &manifest, &key, pk(4))
        .await
        .expect("promoted target");
    assert_eq!(promoted.transition(), PartitionTransition::Ready);
    assert_eq!(promoted.entry_count(), 5, "oversized after promotion");
    assert!(hint_of(&backend, &manifest, &key, pk(4)).await);
    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Fail-closed corruption and boundary paths.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_fails_closed_on_a_missing_edge_and_resolves_a_stale_hint() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let tree_id = seed_completable_non_root_split(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);

    // Missing edge: remove the source's only incoming Child Entry.
    let mut txn = write_txn(&backend, &manifest).await;
    txn.delete(k.edge_key(pk(1), pk(2)))
        .await
        .expect("delete edge");
    txn.commit().await.expect("commit");
    let mut txn = write_txn(&backend, &manifest).await;
    let error = topology::finalize_split(&mut txn, tree_id, pk(2))
        .await
        .expect_err("missing incoming edge");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    // Stale hint: the fixture rises one level so the parent level holds two
    // bodies, root PK 1 at level 3 over internals PK 6 and PK 7, and the
    // source's edge moves to PK 6 while its hint still names PK 1. Completion
    // resolves the edge by the exact level walk (unique ownership is audited
    // by `Index::verify`, not on this path).
    let tree_id = seed_completable_non_root_split(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);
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
    txn.commit().await.expect("commit depth-3 shape");
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome = topology::finalize_split(&mut txn, tree_id, pk(2))
        .await
        .expect("stale hint resolves through the level walk");
    assert!(
        matches!(outcome, topology::FinalizeOutcome::Finalized { parent, .. } if parent == pk(6)),
        "{outcome:?}"
    );
    txn.commit().await.expect("completion commits");

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_requires_exact_zero_count_and_draining_state() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let tree_id = seed_completable_non_root_split(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);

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
    let outcome = topology::finalize_split(&mut txn, tree_id, pk(2))
        .await
        .expect("finalize");
    assert_eq!(outcome, topology::FinalizeOutcome::NotDrained);
    txn.rollback().await;

    // A non-Draining source has nothing to complete.
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome = topology::finalize_split(&mut txn, tree_id, pk(3))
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
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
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

    let error = split::drain_batch(&backend, &manifest, tree_id, pk(1), &retry())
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
    let (runtime, _index, manifest, _key) = open_index(&backend, config(1, 4)).await;
    runtime.drop_index("index").await.expect("drop");

    // The read phase validates the persisted Manifest like every other
    // entry point, instead of reporting the missing topology keys as
    // Corruption.
    let error = split::advance(&backend, &manifest, tid(2), pk(1), &retry())
        .await
        .expect_err("a dropped index rejects maintenance");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
    let error = split::drain_batch(&backend, &manifest, tid(2), pk(1), &retry())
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
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let (left_pk, right_pk) = expose_split_targets(&backend, &manifest, &key, pk(1)).await;
    let new_root = root_of(&backend, &manifest, &key).await;
    assert_ne!(new_root, pk(1));

    // Newly exposed targets start empty with a zero epoch, exact parent_hint,
    // ChildEntries in new_root, and LeafCenters while ReceivingSplit.
    let mut exposed_centroids = BTreeMap::new();
    for target in [left_pk, right_pk] {
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(header.entry_count(), 0);
        assert_eq!(header.cache_epoch(), 0);
        assert_eq!(header.parent_hint(), Some(new_root));
        let edge = edge_of(&backend, &manifest, &key, new_root, target)
            .await
            .expect("target edge in new root");
        let center = leaf_center_of(&backend, &manifest, &key, target)
            .await
            .expect("target leaf center");
        assert_eq!(
            center,
            LeafCenterValue::quantize(&edge.centroid()).expect("edge center")
        );
        exposed_centroids.insert(target, edge.model().clone());
    }

    // Snapshot the source entries to prove verbatim fields after drain.
    let before: BTreeMap<Bytes, LeafEntry> = scan_leaf_entries(&backend, &manifest, &key, pk(1))
        .await
        .into_iter()
        .collect();

    // The leaf drain batch limit is `2 * max_leaf_partition_entries` (8),
    // so 10 entries drain across two bounded batches.
    for (expected_moved, expected_remaining) in [(8, 2), (2, 0)] {
        assert_eq!(
            split::drain_batch(&backend, &manifest, tree_id, pk(1), &retry())
                .await
                .expect("drain batch"),
            split::DrainStep::Drained {
                moved: expected_moved,
                remaining: expected_remaining,
            }
        );
    }

    // During ReceivingSplit, drained entries advance each target's Leaf
    // Counter (one epoch per moved entry).
    let mut expected_counts = BTreeMap::new();
    for target in [left_pk, right_pk] {
        let entries = scan_leaf_entries(&backend, &manifest, &key, target).await;
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(
            header.transition(),
            PartitionTransition::ReceivingSplit { source: pk(1) }
        );
        assert_eq!(header.entry_count() as usize, entries.len());
        assert_eq!(
            header.cache_epoch(),
            u64::from(header.entry_count()),
            "one epoch bump per moved entry"
        );
        expected_counts.insert(target, entries.len());
    }

    let completion = split::complete_split(&backend, &manifest, tree_id, pk(1), &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completion,
        topology::FinalizeOutcome::Finalized { .. }
    ));

    // Completion retires the drained former root through the exact non-root
    // path and promotes both targets' structure without touching their counters.
    assert_eq!(header_of(&backend, &manifest, &key, pk(1)).await, None);
    assert_eq!(
        edge_of(&backend, &manifest, &key, new_root, pk(1)).await,
        None
    );
    for target in [left_pk, right_pk] {
        let count = expected_counts[&target];
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("promoted header");
        assert_eq!(header.state(), PartitionState::Ready);
        assert_eq!(header.entry_count() as usize, count);
        assert_eq!(header.cache_epoch(), count as u64);
        let edge = edge_of(&backend, &manifest, &key, new_root, target)
            .await
            .expect("target edge");
        assert_eq!(edge.centroid(), exposed_centroids[&target].components());
    }

    // Every drained entry moved to its nearer target (Partition Key tie-break)
    // with its fields preserved verbatim.
    let left_centroid = exposed_centroids[&left_pk].components()[0];
    let right_centroid = exposed_centroids[&right_pk].components()[0];
    for (id, x) in &records {
        let location = location_of(&backend, &manifest, id)
            .await
            .expect("location");
        let expected = if (x - right_centroid).abs() < (x - left_centroid).abs() {
            right_pk
        } else {
            left_pk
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

    // A DrainingSplit leaf whose exact count claims one entry while the
    // entry range is empty: within one snapshot the two must agree. The
    // drain read phase fails before any target key is read, so the fixture
    // needs only the non-root source Header.
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);
    let mut txn = write_txn(&backend, &manifest).await;
    put_entries(
        &mut txn,
        [k.header(
            pk(2),
            1,
            1,
            0,
            PartitionTransition::DrainingSplit {
                left: pk(3),
                right: pk(4),
            },
        )],
    )
    .await;
    txn.commit().await.expect("commit fixture");

    let error = split::drain_batch(&backend, &manifest, tree_id, pk(2), &retry())
        .await
        .expect_err("a positive count with an empty entry range is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_root_finalize_recovers_from_an_unknown_commit_outcome() {
    {
        let backend = backend();
        let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
        let tree_id = seed_completable_non_root_split(&backend, &manifest, &key).await;

        // Finalize under an injected applied-but-unknown commit outcome.
        backend
            .push_fault(CommitFault::UnknownApplied)
            .expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let completed = topology::finalize_split(&mut txn, tree_id, pk(2))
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
        let redriven = topology::finalize_split(&mut retry_txn, tree_id, pk(2))
            .await
            .expect("redriven finalize");
        assert_eq!(redriven, topology::FinalizeOutcome::AlreadyCompleted);
        retry_txn.commit().await.expect("retry commits");

        // The switched topology stands: both targets are Ready, and the source is gone.
        for target in [pk(4), pk(5)] {
            let header = header_of(&backend, &manifest, &key, target)
                .await
                .expect("target header");
            assert_eq!(header.state(), PartitionState::Ready);
        }
        assert!(header_of(&backend, &manifest, &key, pk(2)).await.is_none());
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exposure_validates_the_source_before_reporting_targets() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;

    // Malformed Header bytes fail closed as Corruption.
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(
            manifest.logical_index_id(),
            tree_id,
            pk(1),
        )),
        Bytes::from_static(b"corrupt-header"),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");
    let policy = retry();
    let expose = || split::expose_targets(&backend, &manifest, tree_id, pk(1), &policy);
    assert_eq!(
        expose().await.expect_err("corrupt header").kind(),
        ErrorKind::Corruption
    );

    // A missing source view means the source was retired -> SourceAdvanced.
    let mut txn = write_txn(&backend, &manifest).await;
    for key in topology::header_keys(manifest.logical_index_id(), tree_id, pk(1)) {
        txn.delete(key).await.expect("delete view");
    }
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
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let (left_pk, _right_pk) = expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    let mut txn = write_txn(&backend, &manifest).await;
    let ids = [rid(3), rid(3)];
    let slots = topology::read_raw_leaf_drain_candidates(&mut txn, tree_id, pk(1), &ids)
        .await
        .expect("read raw candidates");
    let mut moves = Vec::new();
    for (record_id, raw) in ids.into_iter().zip(slots) {
        let routing = topology::read_routing_vector(&mut txn, &record_id)
            .await
            .expect("routing vector");
        moves.push(LeafMove {
            record_id,
            raw_leaf_entry: raw.expect("entry exists"),
            target: left_pk,
            routing,
        });
    }
    let error = relocate_split_leaf(&mut txn, &manifest, tree_id, pk(1), &moves)
        .await
        .expect_err("duplicate batch record");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    drop(txn);
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

/// The Record Location remains protected until the drain commits,
/// conflicting with any concurrent mutation relocating the same record.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn leaf_relocation_conflicts_with_a_concurrent_location_update() {
    let backend = backend();
    let (manifest, key, tree_id) = seed_over_max_root(&backend).await;
    let (_left_pk, right_pk) = expose_split_targets(&backend, &manifest, &key, pk(1)).await;

    let mut attempt = write_txn(&backend, &manifest).await;
    let candidate = read_raw_drain_candidate(&mut attempt, tree_id, pk(1), rid(3), right_pk).await;
    relocate_split_leaf(&mut attempt, &manifest, tree_id, pk(1), &[candidate])
        .await
        .expect("relocate");
    let mut concurrent = write_txn(&backend, &manifest).await;
    concurrent
        .put(
            LogicalKey::Location {
                index: manifest.logical_index_id(),
                id: rid(3),
            },
            PersistentValue::RecordLocation(RecordLocation::new(tree_id, right_pk)),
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
        let root_pk = root_of(&backend, &manifest, &key).await;
        let root = header_of(&backend, &manifest, &key, root_pk).await.unwrap();
        assert!(root.level() >= 3);
        let tree_id = tree_id_of(&backend, &manifest, &key).await;
        for partition in all_partitions(&backend, &manifest, &key).await {
            let header = header_of(&backend, &manifest, &key, partition)
                .await
                .unwrap();
            assert_eq!(header.state(), PartitionState::Ready);
            assert!(header.entry_count() <= index.config().max_partition_entries(header.level()));
            if partition != root_pk {
                assert!(
                    header.entry_count() >= index.config().min_partition_entries(header.level())
                );
            }
            // At the selected maximum, another explicit split must remain idle.
            assert!(matches!(
                split::advance(&backend, &manifest, tree_id, partition, &retry())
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
/// Header: both transactions commit cleanly when open concurrently.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_foreground_insert_and_split_drain_commit_without_conflict() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let (left_pk, _right_pk) = expose_split_targets(&backend, &manifest, &key, pk(1)).await;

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

    // Open a drain transaction moving record 0 from pk(1) to left_pk.
    let mut drain_txn = write_txn(&backend, &manifest).await;
    let candidate = read_raw_drain_candidate(&mut drain_txn, tree_id, pk(1), rid(0), left_pk).await;
    relocate_split_leaf(&mut drain_txn, &manifest, tree_id, pk(1), &[candidate])
        .await
        .expect("relocate");

    // While drain_txn is still open, execute and commit a foreground insert
    // directly into the same ReceivingSplit target left_pk.
    let new_id = rid(99);
    let new_record = VectorRecord::new(sample_vec.clone(), vec![Value::I64(1), Value::I64(99)]);
    let target_loc = RecordLocation::new(tree_id, left_pk);
    {
        let mut fg_txn = write_txn(&backend, &manifest).await;
        // Encode against the ReceivingSplit target's own center.
        let new_entry = topology::leaf_entry_for(
            &mut fg_txn,
            tree_id,
            left_pk,
            vec![Value::I64(99)],
            &sample_vec,
        )
        .await
        .expect("target leaf entry");
        let mut deferred = fg_txn.mutations();
        insert_one_record(
            &mut fg_txn,
            &manifest,
            &mut deferred,
            &new_id,
            &new_record,
            target_loc,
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
        .expect("drain commits without conflicting on the target Leaf Counter");

    records.push((new_id, sample_vec[0]));
    // Both commits' commutative adds land on the target's Leaf Counter.
    assert_eq!(
        header_of(&backend, &manifest, &key, left_pk)
            .await
            .expect("target header")
            .entry_count(),
        2
    );
    assert_searchable(&backend, &manifest, &key, &records).await;
    assert_verify_clean(&index).await;

    complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

/// Deleting or cross-leaf replacing a drained record from a `ReceivingSplit`
/// leaf decrements its Leaf Counter and preserves exact membership through
/// split completion.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreground_delete_and_cross_leaf_replace_decrement_receiving_split_counters() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let (left_pk, right_pk) = expose_split_targets(&backend, &manifest, &key, pk(1)).await;
    drain_to_zero(&backend, &manifest, &key, pk(1)).await;

    let target = location_of(&backend, &manifest, &rid(0))
        .await
        .expect("loc")
        .leaf();
    assert!(target == left_pk || target == right_pk);
    let before = header_of(&backend, &manifest, &key, target)
        .await
        .expect("header");
    assert!(before.entry_count() >= 1);

    // Delete rid(0) from the ReceivingSplit target.
    index.delete(rid(0)).await.expect("delete drained record");
    records.retain(|(id, _)| id != &rid(0));
    let after = header_of(&backend, &manifest, &key, target)
        .await
        .expect("header after delete");
    assert_eq!(after.entry_count(), before.entry_count() - 1);
    assert_eq!(after.cache_epoch(), before.cache_epoch() + 1);
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Cross-leaf upsert moving a record from its ReceivingSplit target to
    // another tree (bucket 2) decrements the old leaf the same way.
    let moved_id = rid(1);
    let old_leaf = location_of(&backend, &manifest, &moved_id)
        .await
        .expect("loc")
        .leaf();
    let old = header_of(&backend, &manifest, &key, old_leaf)
        .await
        .expect("old header");
    index
        .upsert(record(&moved_id, 1.0, 2))
        .await
        .expect("cross-tree upsert");
    records.retain(|(id, _)| id != &moved_id);
    let new = header_of(&backend, &manifest, &key, old_leaf)
        .await
        .expect("new header");
    assert_eq!(new.entry_count(), old.entry_count() - 1);
    assert_eq!(new.cache_epoch(), old.cache_epoch() + 1);

    assert_verify_clean(&index).await;

    split::complete_split(&backend, &manifest, tree_id, pk(1), &retry())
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
    let tree_id = tree_id_of(&backend, &manifest, &key).await;

    let trained = train_split_centroids(read_txn(&backend, &manifest).await, tree_id, pk(1))
        .await
        .expect("train");

    backend.reset_operation_counts();
    {
        let mut txn = write_txn(&backend, &manifest).await;
        let outcome = topology::split_or_expose(
            &mut txn,
            tree_id,
            pk(1),
            ReservedSplitKeys::root(pk(2), pk(3), pk(4)),
            [trained.left(), trained.right()],
            Some(trained.source()),
            None,
            &[],
        )
        .await
        .expect("expose");
        assert!(matches!(
            outcome,
            topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                left,
                right,
                ..
            }) if left == pk(3) && right == pk(4)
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
        let slots = topology::read_raw_leaf_drain_candidates(&mut txn, tree_id, pk(1), &ids)
            .await
            .expect("read raw candidates");
        let mut moves = Vec::new();
        for ((n, record_id), raw) in ids.into_iter().enumerate().zip(slots) {
            let routing = topology::read_routing_vector(&mut txn, &record_id)
                .await
                .expect("routing vector");
            moves.push(LeafMove {
                record_id,
                raw_leaf_entry: raw.expect("entry exists"),
                target: if n % 2 == 0 { pk(3) } else { pk(4) },
                routing,
            });
        }
        let moved = relocate_split_leaf(&mut txn, &manifest, tree_id, pk(1), &moves)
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
        "all 8 moves and counter updates land in one batch_mutate"
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relocate_child_entries_accumulates_multiple_target_headers_directly() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(1, 8)).await;
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);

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
            puts.push(vec![(
                k.edge_key(source, *child),
                PersistentValue::ChildEntry(entry.clone()),
            )]);
        }
        put_entries(&mut txn, puts).await;
        txn.commit().await.expect("commit setup");
    }

    {
        let mut txn = write_txn(&backend, &manifest).await;
        let moved = relocate_children(&mut txn, &manifest, tree_id, source, moved_children.clone())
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
    assert!(
        scan_child_entries(&backend, &manifest, &key, source)
            .await
            .is_empty()
    );

    // Internal `cache_epoch` increments by +1 per membership commit.
    let expected = [
        (targets[0], 4_u32, 2_u64, vec![pk(102), pk(104), pk(106)]),
        (targets[1], 3_u32, 3_u64, vec![pk(103)]),
        (targets[2], 5_u32, 4_u64, vec![pk(101), pk(105)]),
    ];
    for (target, expected_count, expected_epoch, expected_children) in expected {
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(header.entry_count(), expected_count);
        assert_eq!(header.cache_epoch(), expected_epoch);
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
    use ktann::api::{DataType, FieldId, FieldSchema, Metric, Record};
    use ktann::storage::values::ChildDelta;

    let read_child_delta = |backend: MemoryBackend,
                            manifest: IndexManifest,
                            tree_id: TreeId,
                            partition: PartitionKey,
                            epoch: u64| async move {
        let mut txn = read_txn(&backend, &manifest).await;
        match txn
            .get(LogicalKey::ChildDelta {
                index: manifest.logical_index_id(),
                tree_id,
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
                    tree_id: TreeId,
                    partition: PartitionKey| async move {
        let mut txn = read_txn(&backend, &manifest).await;
        txn.get(LogicalKey::MaintenanceHint {
            index: manifest.logical_index_id(),
            tree_id,
            partition,
        })
        .await
        .expect("read hint")
        .is_some()
    };

    for metric in [Metric::L2, Metric::Cosine] {
        let backend = backend();
        let cfg = IndexConfig::new(2, metric)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("bucket", DataType::I64).expect("bucket"),
                FieldSchema::new("tag", DataType::I64).expect("tag"),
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
        let tree_id = tree_id_of(&backend, &manifest, &key).await;
        assert!(has_hint(backend.clone(), manifest.clone(), tree_id, pk(1)).await);

        // 1. Root leaf split commits in 1 single write transaction, retiring
        // pk(1) (using clear_range when supported) and installing a new root.
        backend.reset_operation_counts();
        let root_step = split::advance(&backend, &manifest, tree_id, pk(1), &retry())
            .await
            .expect("root atomic split");
        let root_counts = backend.operation_counts();
        // A standalone driver reserves keys in one short write first; the split
        // itself is the second.
        assert_eq!(
            root_counts.begin_write, 2,
            "root atomic split must use 1 write txn after the key reservation"
        );
        assert_eq!(
            root_counts.clear_range, 1,
            "retired former root uses transactional clear_range"
        );
        let Advance::Completed {
            left: root_left,
            right: root_right,
            parent: Some(new_root),
        } = root_step
        else {
            panic!("expected 1-txn root Completed, got {root_step:?}");
        };
        assert_eq!(new_root, root_of(&backend, &manifest, &key).await);
        assert_eq!(header_of(&backend, &manifest, &key, pk(1)).await, None);
        assert!(!has_hint(backend.clone(), manifest.clone(), tree_id, pk(1)).await);
        for target in [root_left, root_right] {
            let hdr = header_of(&backend, &manifest, &key, target)
                .await
                .expect("target header");
            assert_eq!(hdr.state(), PartitionState::Ready);
            assert_eq!(hdr.cache_epoch(), 1);
            assert_eq!(hdr.parent_hint(), Some(new_root));
            assert!(
                !scan_leaf_entries(&backend, &manifest, &key, target)
                    .await
                    .is_empty()
            );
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
        assert!(has_hint(backend.clone(), manifest.clone(), tree_id, over_leaf).await);
        let parent_before = header_of(&backend, &manifest, &key, new_root)
            .await
            .expect("parent before");

        backend.reset_operation_counts();
        let leaf_step = split::advance(&backend, &manifest, tree_id, over_leaf, &retry())
            .await
            .expect("non-root atomic split");
        let leaf_counts = backend.operation_counts();
        assert_eq!(
            leaf_counts.begin_write, 2,
            "non-root atomic split must use 1 write txn after the key reservation"
        );
        assert_eq!(
            leaf_counts.clear_range, 1,
            "non-root atomic split uses transactional clear_range"
        );
        let Advance::Completed {
            left,
            right,
            parent: Some(parent_pk),
        } = leaf_step
        else {
            panic!("expected 1-txn non-root Completed, got {leaf_step:?}");
        };
        assert_eq!(parent_pk, new_root);
        assert!(
            header_of(&backend, &manifest, &key, over_leaf)
                .await
                .is_none()
        );
        assert!(!has_hint(backend.clone(), manifest.clone(), tree_id, over_leaf).await);

        let parent_after = header_of(&backend, &manifest, &key, new_root)
            .await
            .expect("parent after");
        assert_eq!(parent_after.entry_count(), parent_before.entry_count() + 1);
        assert_eq!(parent_after.cache_epoch(), parent_before.cache_epoch() + 1);
        let delta: ChildDelta = read_child_delta(
            backend.clone(),
            manifest.clone(),
            tree_id,
            new_root,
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
            assert_eq!(hdr.parent_hint(), Some(new_root));
        }
        assert_verify_clean(&index).await;
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_leaf_split_falls_back_to_expose_on_concurrent_epoch_bump() {
    use ktann::storage::backend::{AdmissionBudget, HardLimits};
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

        async fn sync_commits(&self) -> ktann::api::Result<()> {
            self.inner.sync_commits().await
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
    let tree_id = tree_id_of(&raw_backend, &manifest, &key).await;

    // Capture exact baseline centroids on the pre-race snapshot to verify the
    // fallback write reuses the already-trained centroids bit-for-bit.
    let expected_centroids =
        train_split_centroids(read_txn(&raw_backend, &manifest).await, tree_id, pk(1))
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
    let split_task = tokio::spawn(async move {
        split::advance(&intercept, &split_manifest, tree_id, pk(1), &retry()).await
    });

    // Wait until `split::advance` finishes its read snapshot + training and is
    // about to open its first write transaction (the standalone key
    // reservation), then mutate pk(1) concurrently.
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
        2,
        "after the key reservation, the exposure fallback must commit in the \
         exact same single write txn"
    );
    let Advance::Exposed { left, right } = step else {
        panic!("expected same-transaction Exposed fallback on cache_epoch bump, got {step:?}");
    };
    let new_root = root_of(&raw_backend, &manifest, &key).await;
    assert_eq!(
        state_of(&raw_backend, &manifest, &key, pk(1)).await,
        Some(PartitionTransition::DrainingSplit { left, right })
    );
    assert_eq!(
        edge_of(&raw_backend, &manifest, &key, new_root, left)
            .await
            .expect("left edge")
            .model(),
        expected_centroids.left(),
        "fallback must reuse already-trained left centroid"
    );
    assert_eq!(
        edge_of(&raw_backend, &manifest, &key, new_root, right)
            .await
            .expect("right edge")
            .model(),
        expected_centroids.right(),
        "fallback must reuse already-trained right centroid"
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
    use ktann::storage::backend::{AdmissionBudget, HardLimits};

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
            max_mutation_bytes: 2_600,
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
        );
        let backend = MemoryBackend::with_test_config(test_cfg);
        let (runtime, index, manifest, key) = open_index(&backend, config(2, 4)).await;
        let records = seed_records(&index, 1, 10).await;
        let tree_id = tree_id_of(&backend, &manifest, &key).await;

        backend.reset_operation_counts();
        let first = split::advance(&backend, &manifest, tree_id, pk(1), &retry())
            .await
            .expect("tight budget must fall back to expose_split, not LimitExceeded");
        // The key reservation write, then the single exposing split write.
        assert_eq!(backend.operation_counts().begin_write, 2);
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_hot_leaf_split_drain_reuses_trained_routings_and_invalidates_on_upsert() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use crate::support::TestConfig;
    use ktann::api::RuntimeConfig;
    use ktann::storage::backend::{
        AdmissionBudget, Backend, HardLimits, ReadOps, ReadTxn, ScanLimits, ScanPage,
    };
    use ktann::storage::keys::{KeyRange, record_key};
    use tokio::sync::Notify;

    /// Wraps `MemoryBackend` to (a) pause the first split write txn after
    /// training completes so the test can race a foreground insert or upsert,
    /// and (b) count `LogicalKey::Record` point reads during `DrainingSplit`.
    #[derive(Clone)]
    struct CountingInterceptBackend {
        inner: MemoryBackend,
        armed: Arc<AtomicBool>,
        entered: Arc<Notify>,
        proceed: Arc<Notify>,
        count_reads: Arc<AtomicBool>,
        record_key_prefix: Vec<u8>,
        record_key_suffix: u8,
        record_reads: Arc<AtomicUsize>,
    }

    struct CountingReadTxn {
        inner: crate::support::MemoryReadTxn,
        count_reads: Arc<AtomicBool>,
        record_key_prefix: Vec<u8>,
        record_key_suffix: u8,
        record_reads: Arc<AtomicUsize>,
    }

    impl CountingReadTxn {
        fn is_record_key(&self, key: &[u8]) -> bool {
            key.len() > self.record_key_prefix.len()
                && key.starts_with(self.record_key_prefix.as_slice())
                && key.last() == Some(&self.record_key_suffix)
        }
    }

    impl ReadOps for CountingReadTxn {
        async fn get(&mut self, key: Bytes) -> ktann::api::Result<Option<Bytes>> {
            if self.count_reads.load(Ordering::SeqCst) && self.is_record_key(&key) {
                self.record_reads.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get(key).await
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> ktann::api::Result<Vec<Option<Bytes>>> {
            if self.count_reads.load(Ordering::SeqCst) {
                let hits = keys.iter().filter(|k| self.is_record_key(k)).count();
                self.record_reads.fetch_add(hits, Ordering::SeqCst);
            }
            self.inner.batch_get(keys).await
        }

        async fn scan(
            &mut self,
            range: &KeyRange,
            limits: ScanLimits,
        ) -> ktann::api::Result<ScanPage> {
            self.inner.scan(range, limits).await
        }

        async fn batch_scan(
            &mut self,
            ranges: &[KeyRange],
            limits: ScanLimits,
        ) -> ktann::api::Result<Vec<ScanPage>> {
            self.inner.batch_scan(ranges, limits).await
        }

        async fn batch_get_and_scan(
            &mut self,
            keys: Vec<Bytes>,
            ranges: &[KeyRange],
            limits: ScanLimits,
        ) -> ktann::api::Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
            if self.count_reads.load(Ordering::SeqCst) {
                let hits = keys.iter().filter(|k| self.is_record_key(k)).count();
                self.record_reads.fetch_add(hits, Ordering::SeqCst);
            }
            self.inner.batch_get_and_scan(keys, ranges, limits).await
        }
    }

    impl ReadTxn for CountingReadTxn {}

    impl Backend for CountingInterceptBackend {
        type ReadTxn<'a> = CountingReadTxn;
        type WriteTxn<'a> = crate::support::MemoryWriteTxn<'a>;

        fn hard_limits(&self) -> HardLimits {
            self.inner.hard_limits()
        }

        fn admission_budget(&self) -> AdmissionBudget {
            self.inner.admission_budget()
        }

        async fn sync_commits(&self) -> ktann::api::Result<()> {
            self.inner.sync_commits().await
        }

        async fn begin_read(&self) -> ktann::api::Result<Self::ReadTxn<'_>> {
            Ok(CountingReadTxn {
                inner: self.inner.begin_read().await?,
                count_reads: Arc::clone(&self.count_reads),
                record_key_prefix: self.record_key_prefix.clone(),
                record_key_suffix: self.record_key_suffix,
                record_reads: Arc::clone(&self.record_reads),
            })
        }

        async fn begin_write(&self) -> ktann::api::Result<Self::WriteTxn<'_>> {
            if self.armed.swap(false, Ordering::SeqCst) {
                self.entered.notify_one();
                self.proceed.notified().await;
            }
            self.inner.begin_write().await
        }
    }

    async fn wait_source_retired(
        raw: &MemoryBackend,
        manifest: &IndexManifest,
        key: &TreeKey,
        source: PartitionKey,
    ) {
        for _ in 0..200 {
            if state_of(raw, manifest, key, source).await.is_none() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("source partition {source:?} did not complete split in time");
    }

    // Helper: seed `count` records into pk(1) (`config(2, max_leaf)`) with
    // maintenance disabled, then reopen with 1 background worker.
    async fn setup_hot_leaf(
        test_cfg: TestConfig,
        max_leaf: u32,
        count: u8,
    ) -> (
        MemoryBackend,
        IndexManifest,
        TreeKey,
        Vec<(Bytes, f32)>,
        Vec<u8>,
        u8,
    ) {
        let raw = MemoryBackend::with_test_config(test_cfg);
        let (seed_rt, seed_idx, manifest, key) = open_index(&raw, config(2, max_leaf)).await;
        let records = seed_records(&seed_idx, 1, count).await;
        let sample =
            record_key(manifest.logical_index_id(), &Bytes::from_static(b"x")).expect("record key");
        // `record_group_key` encodes `[prefix || escaped_id || 0x00 0x00 || subkind]`;
        // stripping the 1-byte id `"x"`, 2-byte terminator, and 1-byte tag isolates the prefix.
        let record_prefix = sample[..sample.len() - 4].to_vec();
        let record_suffix = *sample.last().expect("tag byte");
        seed_rt.shutdown().await.expect("shutdown seed");
        (raw, manifest, key, records, record_prefix, record_suffix)
    }

    // Case 1: Concurrent pure `Insert` between training and exposure ->
    // `Δepoch == Δcount == 1` holds -> drain reuses all 6 trained routings and
    // fetches ONLY the 1 newly inserted VectorRecord from KV.
    {
        let (raw, manifest, key, mut records, record_prefix, record_suffix) =
            setup_hot_leaf(TestConfig::default(), 4, 6).await;
        let entered = Arc::new(Notify::new());
        let proceed = Arc::new(Notify::new());
        let count_reads = Arc::new(AtomicBool::new(false));
        let record_reads = Arc::new(AtomicUsize::new(0));
        let wrapped = CountingInterceptBackend {
            inner: raw.clone(),
            armed: Arc::new(AtomicBool::new(true)),
            entered: Arc::clone(&entered),
            proceed: Arc::clone(&proceed),
            count_reads: Arc::clone(&count_reads),
            record_key_prefix: record_prefix,
            record_key_suffix: record_suffix,
            record_reads: Arc::clone(&record_reads),
        };
        let worker_cfg = RuntimeConfig::default()
            .with_maintenance(1, 16)
            .expect("worker")
            .with_background_hint_sweep(Some(Duration::from_millis(20)))
            .expect("sweep");
        let fg_rt = Runtime::new(raw.clone(), crate::support::manual_maintenance_config())
            .expect("fg runtime");
        let fg_idx = fg_rt.open_index("index").await.expect("open fg");
        let worker_rt = Runtime::new(wrapped, worker_cfg).expect("worker runtime");
        let _worker_idx = worker_rt.open_index("index").await.expect("open worker");

        entered.notified().await;
        insert_records(&fg_idx, &mut records, &[(99, 50.0)]).await;
        count_reads.store(true, Ordering::SeqCst);
        proceed.notify_one();

        wait_source_retired(&raw, &manifest, &key, pk(1)).await;
        assert_eq!(
            record_reads.load(Ordering::SeqCst),
            1,
            "drain must reuse all 6 trained routings and fetch only the 1 new insert"
        );
        assert_searchable(&raw, &manifest, &key, &records).await;
        assert_verify_clean(&fg_idx).await;
        worker_rt.shutdown().await.expect("shutdown worker");
        fg_rt.shutdown().await.expect("shutdown fg");
    }

    // Case 2: Concurrent in-place `Upsert` between training and exposure ->
    // `Δepoch = 1 != Δcount = 0` -> drain invalidates cache, re-reads all 6
    // VectorRecords from KV, and encodes the updated vector cleanly.
    {
        let (raw, manifest, key, mut records, record_prefix, record_suffix) =
            setup_hot_leaf(TestConfig::default(), 4, 6).await;
        let entered = Arc::new(Notify::new());
        let proceed = Arc::new(Notify::new());
        let count_reads = Arc::new(AtomicBool::new(false));
        let record_reads = Arc::new(AtomicUsize::new(0));
        let wrapped = CountingInterceptBackend {
            inner: raw.clone(),
            armed: Arc::new(AtomicBool::new(true)),
            entered: Arc::clone(&entered),
            proceed: Arc::clone(&proceed),
            count_reads: Arc::clone(&count_reads),
            record_key_prefix: record_prefix,
            record_key_suffix: record_suffix,
            record_reads: Arc::clone(&record_reads),
        };
        let worker_cfg = RuntimeConfig::default()
            .with_maintenance(1, 16)
            .expect("worker")
            .with_background_hint_sweep(Some(Duration::from_millis(20)))
            .expect("sweep");
        let fg_rt = Runtime::new(raw.clone(), crate::support::manual_maintenance_config())
            .expect("fg runtime");
        let fg_idx = fg_rt.open_index("index").await.expect("open fg");
        let worker_rt = Runtime::new(wrapped, worker_cfg).expect("worker runtime");
        let _worker_idx = worker_rt.open_index("index").await.expect("open worker");

        entered.notified().await;
        // Replace record 1 in place with a completely different coordinate.
        let target_id = records[0].0.clone();
        fg_idx
            .upsert(record(target_id.as_ref(), 77.5, 1))
            .await
            .expect("concurrent in-place upsert");
        records[0].1 = 77.5;
        count_reads.store(true, Ordering::SeqCst);
        proceed.notify_one();

        wait_source_retired(&raw, &manifest, &key, pk(1)).await;
        assert_eq!(
            record_reads.load(Ordering::SeqCst),
            6,
            "in-place upsert must invalidate SplitDrainCache and re-read all 6 records"
        );
        assert_searchable(&raw, &manifest, &key, &records).await;
        assert_verify_clean(&fg_idx).await;
        worker_rt.shutdown().await.expect("shutdown worker");
        fg_rt.shutdown().await.expect("shutdown fg");
    }

    // Case 3: Tight `AdmissionBudget` forcing expose + multi-batch drain with
    // zero concurrent mutations -> `SplitDrainCache` serves ALL drain batches
    // with ZERO KV VectorRecord reads.
    {
        let tight_cfg = TestConfig::new(
            HardLimits {
                max_key_bytes: 1_024,
                max_value_bytes: 4_096,
            },
            AdmissionBudget {
                max_mutations: 24,
                max_mutation_bytes: 1 << 20,
                mutation_key_overhead_bytes: 0,
            },
        );
        // 8 records with max_leaf=6 splits into 4+4 (so children do not split
        // further) while exceeding `max_mutations = 24` for a 1-txn atomic
        // split and requiring multiple drain batches.
        let (raw, manifest, key, records, record_prefix, record_suffix) =
            setup_hot_leaf(tight_cfg, 6, 8).await;
        let entered = Arc::new(Notify::new());
        let proceed = Arc::new(Notify::new());
        let count_reads = Arc::new(AtomicBool::new(false));
        let record_reads = Arc::new(AtomicUsize::new(0));
        let wrapped = CountingInterceptBackend {
            inner: raw.clone(),
            armed: Arc::new(AtomicBool::new(true)),
            entered: Arc::clone(&entered),
            proceed: Arc::clone(&proceed),
            count_reads: Arc::clone(&count_reads),
            record_key_prefix: record_prefix,
            record_key_suffix: record_suffix,
            record_reads: Arc::clone(&record_reads),
        };
        let worker_cfg = RuntimeConfig::default()
            .with_maintenance(1, 16)
            .expect("worker")
            .with_background_hint_sweep(Some(Duration::from_millis(20)))
            .expect("sweep");
        let fg_rt = Runtime::new(raw.clone(), crate::support::manual_maintenance_config())
            .expect("fg runtime");
        let fg_idx = fg_rt.open_index("index").await.expect("open fg");
        let worker_rt = Runtime::new(wrapped, worker_cfg).expect("worker runtime");
        let _worker_idx = worker_rt.open_index("index").await.expect("open worker");

        entered.notified().await;
        count_reads.store(true, Ordering::SeqCst);
        proceed.notify_one();

        wait_source_retired(&raw, &manifest, &key, pk(1)).await;
        assert_eq!(
            record_reads.load(Ordering::SeqCst),
            0,
            "multi-batch drain after budget-exceeded expose must read zero VectorRecords"
        );
        assert_searchable(&raw, &manifest, &key, &records).await;
        assert_verify_clean(&fg_idx).await;
        worker_rt.shutdown().await.expect("shutdown worker");
        fg_rt.shutdown().await.expect("shutdown fg");
    }
}

/// A staged foreground delete or cross-tree upsert reads only its record's
/// Record Location. Each split path that moves the record — the 1-transaction
/// atomic split, or exposure followed by drain batches and finalize — rewrites
/// that key, so the staged write aborts and its retry follows the record.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_split_moving_a_record_aborts_its_staged_foreground_write() {
    for atomic in [true, false] {
        for write in [StagedWrite::Delete, StagedWrite::MoveToBucket2] {
            let backend = backend();
            let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
            let mut records = seed_records(&index, 1, 6).await;
            if !atomic {
                expose_split_targets(&backend, &manifest, &key, pk(1)).await;
            }
            let fg = stage_foreground_write(&index, &backend, &manifest, &rid(3), 3.0, write).await;

            let outcomes = drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
            assert!(
                matches!(outcomes.last(), Some(Advance::Completed { .. })),
                "{outcomes:?}"
            );
            if atomic {
                assert_eq!(outcomes.len(), 1, "one atomic split: {outcomes:?}");
            }
            let error = fg.commit().await.expect_err("the split moved the record");
            assert_eq!(error.kind(), ErrorKind::RetryableAbort, "{write:?}");

            match write {
                StagedWrite::Delete => assert!(index.delete(rid(3)).await.expect("retry")),
                StagedWrite::MoveToBucket2 => {
                    index.upsert(record(&rid(3), 3.0, 2)).await.expect("retry");
                }
            }
            records.retain(|(id, _)| id != &rid(3));
            assert_searchable(&backend, &manifest, &key, &records).await;
            assert_verify_clean(&index).await;
            runtime.shutdown().await.expect("shutdown");
        }
    }
}

/// The atomic split does not protect the Record Locations it rewrites; it
/// fences the source `LeafCounter` instead. A foreground delete that reads
/// nothing but its Record Location still adds to that counter, so committing
/// it between the split transaction's snapshot and commit aborts the split,
/// whose retry observes the bumped epoch and exposes instead.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_foreground_delete_inside_the_atomic_split_window_aborts_the_split() {
    use ktann::storage::backend::{AdmissionBudget, HardLimits};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    use crate::support::CommitOutcome;

    /// Pauses right after opening the `pause_at`-th write transaction, so its
    /// snapshot predates whatever the test commits while it waits.
    #[derive(Clone)]
    struct PauseAfterBegin {
        inner: MemoryBackend,
        begun: Arc<AtomicUsize>,
        pause_at: usize,
        entered: Arc<Notify>,
        proceed: Arc<Notify>,
    }

    impl Backend for PauseAfterBegin {
        type ReadTxn<'a> = crate::support::MemoryReadTxn;
        type WriteTxn<'a> = crate::support::MemoryWriteTxn<'a>;

        fn hard_limits(&self) -> HardLimits {
            self.inner.hard_limits()
        }

        fn admission_budget(&self) -> AdmissionBudget {
            self.inner.admission_budget()
        }

        async fn sync_commits(&self) -> ktann::api::Result<()> {
            self.inner.sync_commits().await
        }

        async fn begin_read(&self) -> ktann::api::Result<Self::ReadTxn<'_>> {
            self.inner.begin_read().await
        }

        async fn begin_write(&self) -> ktann::api::Result<Self::WriteTxn<'_>> {
            let txn = self.inner.begin_write().await?;
            if self.begun.fetch_add(1, Ordering::SeqCst) + 1 == self.pause_at {
                self.entered.notify_one();
                self.proceed.notified().await;
            }
            Ok(txn)
        }
    }

    let raw_backend = backend();
    let (runtime, index, manifest, key) = open_index(&raw_backend, config(1, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;
    let tree_id = tree_id_of(&raw_backend, &manifest, &key).await;
    let entered = Arc::new(Notify::new());
    let proceed = Arc::new(Notify::new());
    // Write transaction 1 reserves the split keys; 2 is the atomic split.
    let paused = PauseAfterBegin {
        inner: raw_backend.clone(),
        begun: Arc::new(AtomicUsize::new(0)),
        pause_at: 2,
        entered: Arc::clone(&entered),
        proceed: Arc::clone(&proceed),
    };
    let history_before = raw_backend.history().len();
    let split_manifest = manifest.clone();
    let split_task = tokio::spawn(async move {
        split::advance(&paused, &split_manifest, tree_id, pk(1), &retry()).await
    });

    entered.notified().await;
    assert!(index.delete(rid(3)).await.expect("delete"));
    records.retain(|(id, _)| id != &rid(3));
    proceed.notify_one();

    let step = split_task.await.expect("join").expect("advance");
    assert!(
        matches!(step, Advance::Exposed { .. }),
        "the retried split observes the delete's epoch bump: {step:?}"
    );
    assert!(
        raw_backend.history()[history_before..]
            .iter()
            .any(|entry| entry.outcome == CommitOutcome::Aborted),
        "the stale atomic split aborted"
    );
    complete_split_via_advance(&raw_backend, &manifest, &key, pk(1)).await;
    assert_searchable(&raw_backend, &manifest, &key, &records).await;
    assert_verify_clean(&index).await;
    runtime.shutdown().await.expect("shutdown");
}

/// Deliberately corrupted index: an orphan Record Location (no Leaf Entry, no
/// count) in a `DrainingSplit` source makes a blind foreground delete
/// under-count it by one. The count-bounded drain then reaches zero with one
/// live entry left, and completion fails closed instead of range-clearing it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completion_fails_closed_when_an_under_count_leaves_a_live_entry() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(1, 4)).await;
    seed_records(&index, 1, 6).await;
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    expose_split_targets(&backend, &manifest, &key, pk(1)).await;
    plant_orphan_record(
        &backend,
        &manifest,
        &rid(99),
        RecordLocation::new(tree_id, pk(1)),
    )
    .await;
    assert!(index.delete(rid(99)).await.expect("blind delete"));
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("source")
            .entry_count(),
        5,
        "six live entries, one under-count"
    );

    let outcome = async {
        loop {
            match split::drain_batch(&backend, &manifest, tree_id, pk(1), &retry()).await? {
                split::DrainStep::Drained { remaining: 0, .. } => break,
                split::DrainStep::Drained { .. } => {}
                other => panic!("unexpected drain outcome {other:?}"),
            }
        }
        split::complete_split(&backend, &manifest, tree_id, pk(1), &retry()).await
    }
    .await;
    assert_eq!(
        outcome.expect_err("zero count with a live entry").kind(),
        ErrorKind::Corruption
    );
    assert_eq!(
        scan_leaf_entries(&backend, &manifest, &key, pk(1))
            .await
            .len(),
        1,
        "the live entry the count missed is not cleared"
    );
    assert!(matches!(
        state_of(&backend, &manifest, &key, pk(1)).await,
        Some(PartitionTransition::DrainingSplit { .. })
    ));
    runtime.shutdown().await.expect("shutdown");
}

/// A leaf whose `parent_hint` names a retired parent in a tree of depth >= 3
/// splits through `split::advance`: the start step's cached-descent candidates
/// find its parent, so it probes `ChildEntry(p, leaf)` for at most the bounded
/// candidate set rather than every level-2 partition.
///
/// The tree is grown deterministically: every record lands in the initial
/// root leaf, then manual maintenance drives the deterministic candidate order
/// to quiescence.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stale_hint_leaf_split_resolves_its_parent_through_candidates() {
    const RECORDS: u16 = 400;
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(2, 4)).await;
    let mut records = Vec::new();
    for n in 0..RECORDS {
        let id = [b'r', (n >> 8) as u8, n as u8];
        let x = f32::from(n);
        index.insert(record(&id, x, 1)).await.expect("insert");
        records.push((Bytes::copy_from_slice(&id), x));
    }
    settle_by_hand(&backend, &manifest).await;
    let tree_id = tree_id_of(&backend, &manifest, &key).await;

    // Overfill one leaf: the three equal far-right records route together.
    for n in 0..3_u8 {
        let id = [b'x', n];
        index.insert(record(&id, 1_000.0, 1)).await.expect("insert");
        records.push((Bytes::copy_from_slice(&id), 1_000.0));
    }

    let mut level2 = Vec::new();
    let mut leaf = None;
    for partition in all_partitions(&backend, &manifest, &key).await {
        let header = header_of(&backend, &manifest, &key, partition)
            .await
            .expect("header");
        match header.level() {
            2 => level2.push(partition),
            1 if header.entry_count() > 4 => leaf = Some((partition, header)),
            _ => {}
        }
    }
    let (leaf, leaf_header) = leaf.expect("an overfilled leaf");
    let root = root_of(&backend, &manifest, &key).await;
    let root_level = header_of(&backend, &manifest, &key, root)
        .await
        .expect("root")
        .level();
    assert!(root_level >= 3, "tree depth {root_level}");
    assert!(
        level2.len() > 17,
        "the level walk must be wider than the candidates: {}",
        level2.len()
    );
    let mut parent = None;
    for &p in &level2 {
        if scan_child_entries(&backend, &manifest, &key, p)
            .await
            .iter()
            .any(|(child, _)| *child == leaf)
        {
            parent = Some(p);
        }
    }
    let parent = parent.expect("the leaf's parent");

    // Point the leaf's advisory hint at a retired parent (structure only).
    let stale = pk(999_999);
    let mut txn = write_txn(&backend, &manifest).await;
    let header_only: Vec<_> = topology::header_entries(
        manifest.logical_index_id(),
        tree_id,
        leaf,
        ktann::storage::values::PartitionHeader::new(
            1,
            leaf_header.entry_count(),
            leaf_header.cache_epoch(),
            Some(stale),
            PartitionTransition::Ready,
        )
        .expect("header"),
    )
    .into_iter()
    .filter(|(key, _)| matches!(key, LogicalKey::Header { .. }))
    .collect();
    put_entries(&mut txn, [header_only]).await;
    txn.commit().await.expect("commit stale hint");

    backend.record_point_reads();
    let outcome = split::advance(&backend, &manifest, tree_id, leaf, &retry())
        .await
        .expect("advance");
    let reads = backend.take_point_reads();
    // A quiet leaf of at most seven entries fits one transaction, so the
    // split completes atomically under the resolved parent.
    assert!(
        matches!(outcome, Advance::Completed { parent: Some(p), .. } if p == parent),
        "{outcome:?}"
    );
    let probed: Vec<PartitionKey> = level2
        .iter()
        .copied()
        .filter(|&p| {
            let encoded = keys::child_entry_key(manifest.logical_index_id(), tree_id, p, leaf);
            reads.iter().any(|read| read.as_ref() == encoded.as_slice())
        })
        .collect();
    assert!(probed.contains(&parent), "{probed:?}");
    assert!(
        probed.len() <= 16,
        "probed {} of {}",
        probed.len(),
        level2.len()
    );

    assert_exact_membership(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

/// Drives manual Structure Maintenance in the shared deterministic candidate
/// order until no actionable split or merge remains.
async fn settle_by_hand(backend: &MemoryBackend, manifest: &IndexManifest) {
    use crate::support::topology_probe::{Work, collect_candidates};
    use ktann::maintenance::merge;

    let mut declined = std::collections::BTreeSet::new();
    for _ in 0..10_000_u32 {
        let listing = crate::support::audit::list_partitions(backend, manifest.logical_index_id())
            .await
            .expect("listing");
        let Some((tree_key, partition, work)) = collect_candidates(&listing, manifest.config())
            .into_iter()
            .find(|(tree_key, partition, _)| !declined.contains(&(tree_key.clone(), *partition)))
        else {
            return;
        };
        let tree_id = tree_id_of(backend, manifest, &tree_key).await;
        let progressed = match work {
            Work::Split => !matches!(
                split::advance(backend, manifest, tree_id, partition, &retry())
                    .await
                    .expect("split advance"),
                Advance::Idle
            ),
            Work::Merge => !matches!(
                merge::advance(backend, manifest, tree_id, partition, &retry())
                    .await
                    .expect("merge advance"),
                merge::Advance::Idle | merge::Advance::Stalled
            ),
        };
        if !progressed {
            declined.insert((tree_key, partition));
        }
    }
    panic!("manual maintenance did not settle");
}
