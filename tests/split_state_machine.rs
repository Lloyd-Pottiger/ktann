//! Searchable split state machine contract tests.
//!
//! Every committed split phase must stay searchable and preserve exact
//! membership; moves atomically update target/source state and Record
//! Location; work per transaction is bounded; completion uses exact zero
//! counts; crashes and conflicts at every transition are covered.

use std::collections::BTreeMap;

use bytes::Bytes;
use ktann::api::{ErrorKind, PartitionKey};
use ktann::maintenance::routing::route_leaf;
use ktann::maintenance::split::{self, Advance};
use ktann::maintenance::training::train_split_centroids;
use ktann::storage::backend::{Backend, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::values::{
    ChildEntry, DrainHeader, IndexManifest, LeafEntry, PartitionCentroid, PartitionHeader,
    PartitionState, PartitionSynopsis, PartitionTransition, PersistentValue,
};
use ktann::storage::{topology, tree_manifest};

use support::builders::{create_committed_tree, pk, read_txn, tree_key, write_txn};
use support::topology_probe::{
    all_partitions, assert_exact_membership, assert_fault_kind, assert_searchable, backend,
    backend_with_clear, centroid_of, config, drain_header_of, drain_synopsis_of,
    drive_split_to_completion, edge_of, header_of, leaf_entry_of, location_of, make_runtime,
    reachable_leaves, record, retry, rid, scan_child_entries, scan_leaf_entries, seed_records,
    stage_drained_branch, state_of, synopsis_of,
};
use support::{CommitFault, MemoryBackend, Rng, TestConfig, read_manifest};

#[allow(dead_code)]
mod support;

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

// ---------------------------------------------------------------------------
// Lifecycle: root leaf split, end to end, with foreground interleaving.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn root_leaf_split_runs_end_to_end_and_stays_searchable() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let mut records = seed_records(&index, 1, 6).await;

    // The leaf root is above the maximum of four entries.
    let root_header = header_of(&backend, &manifest, &key, pk(1))
        .await
        .expect("root header");
    assert_eq!(root_header.entry_count(), 6);
    assert_eq!(root_header.state(), PartitionState::Ready);

    // Begin reserves the target pair and persists Splitting.
    let start = split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    let topology::SplitStart::Started { left, right } = start else {
        panic!("split must start, got {start:?}");
    };
    assert_eq!((left, right), (pk(2), pk(3)));
    assert_eq!(
        state_of(&backend, &manifest, &key, pk(1)).await,
        Some(PartitionTransition::Splitting {
            left,
            right,
            started_at_unix_millis: 1_000,
        })
    );
    // Every committed phase is searchable.
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Re-driving begin is idempotent and never reserves a second pair.
    let again = split::begin_split(&backend, &manifest, &key, pk(1), 1_001, &retry())
        .await
        .expect("begin again");
    assert_eq!(
        again,
        topology::SplitStart::AlreadySplitting { left, right }
    );

    // While Splitting, inserts still land in the source.
    index.insert(record(&rid(6), 6.0, 1)).await.expect("insert");
    records.push((rid(6), 6.0));
    assert_eq!(
        location_of(&backend, &manifest, &rid(6))
            .await
            .expect("location")
            .leaf(),
        pk(1)
    );
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Exposure publishes both targets parentless — owned by the root's slot —
    // and advances the source to DrainingSplit in the same transaction; the
    // transition deliberately ignores the source's count.
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
        .await
        .expect("train");
    let exposed = split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose");
    assert_eq!(exposed, split::TargetExposure::Exposed { left, right });
    for target in [left, right] {
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(header.level(), 1);
        assert_eq!(header.entry_count(), 0);
        assert_eq!(header.state(), PartitionState::ReceivingSplit);
        assert_eq!(
            state_of(&backend, &manifest, &key, target).await,
            Some(PartitionTransition::ReceivingSplit {
                source: pk(1),
                started_at_unix_millis: 1_100,
            })
        );
        // Root targets have no parent Child Entry yet.
        assert_eq!(
            edge_of(&backend, &manifest, &key, pk(1), target).await,
            None
        );
    }
    // The published centroids are the trained routing model in creation order.
    assert_eq!(
        centroid_of(&backend, &manifest, &key, left).await.as_ref(),
        Some(trained.left())
    );
    assert_eq!(
        centroid_of(&backend, &manifest, &key, right).await.as_ref(),
        Some(trained.right())
    );
    assert_eq!(
        state_of(&backend, &manifest, &key, pk(1)).await,
        Some(PartitionTransition::DrainingSplit {
            left,
            right,
            started_at_unix_millis: 1_100,
        })
    );
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Snapshot the source entries to prove verbatim RaBitQ copies later.
    let before: BTreeMap<Bytes, LeafEntry> = scan_leaf_entries(&backend, &manifest, &key, pk(1))
        .await
        .into_iter()
        .map(|entry| (entry.record_id().clone(), entry))
        .collect();

    // During Draining: a new insert routes directly to the nearer target; an
    // upsert whose Record Location names the source relocates atomically; a
    // delete follows the exact location.
    index.insert(record(&rid(7), 5.5, 1)).await.expect("insert");
    records.push((rid(7), 5.5));
    let insert_leaf = location_of(&backend, &manifest, &rid(7))
        .await
        .expect("location")
        .leaf();
    assert!(
        insert_leaf == left || insert_leaf == right,
        "inserts redirect"
    );

    index
        .upsert(record(&rid(0), 0.25, 1))
        .await
        .expect("upsert");
    records[0] = (rid(0), 0.25);
    let upsert_leaf = location_of(&backend, &manifest, &rid(0))
        .await
        .expect("location")
        .leaf();
    assert!(
        upsert_leaf == left || upsert_leaf == right,
        "upsert relocates"
    );

    assert!(index.delete(rid(6)).await.expect("delete"));
    records.retain(|(id, _)| *id != rid(6));
    assert_eq!(location_of(&backend, &manifest, &rid(6)).await, None);
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Drain to exact zero in bounded batches.
    let mut moved_total = 0_usize;
    loop {
        match split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
            .await
            .expect("drain")
        {
            split::DrainStep::Drained { moved, remaining } => {
                moved_total += moved;
                assert_searchable(&backend, &manifest, &key, &records).await;
                if remaining == 0 {
                    break;
                }
            }
            other => panic!("unexpected drain outcome {other:?}"),
        }
    }
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("root header")
            .entry_count(),
        0
    );

    // Completion converts Partition Key 1 in place into a Ready internal root.
    let completed = split::complete_split(&backend, &manifest, &key, pk(1), 1_300, &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completed,
        topology::SplitCompletion::Completed { .. }
    ));

    let root_header = header_of(&backend, &manifest, &key, pk(1))
        .await
        .expect("root header");
    assert_eq!(root_header.level(), 2);
    assert_eq!(root_header.entry_count(), 2);
    assert_eq!(root_header.state(), PartitionState::Ready);
    assert_eq!(
        state_of(&backend, &manifest, &key, pk(1)).await,
        Some(PartitionTransition::Ready {
            started_at_unix_millis: 1_300,
        })
    );
    // The root holds both target Child Entries with their persisted centroids.
    for target in [left, right] {
        let edge = edge_of(&backend, &manifest, &key, pk(1), target)
            .await
            .expect("target edge");
        let centroid = centroid_of(&backend, &manifest, &key, target)
            .await
            .expect("target centroid");
        assert_eq!(edge.centroid(), centroid.components());
        let target_header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(target_header.state(), PartitionState::Ready);
    }
    // The obsolete leaf root Synopsis is gone.
    assert!(
        read_txn(&backend, &manifest)
            .await
            .get(LogicalKey::Synopsis {
                index: manifest.logical_index_id(),
                tree_key: key.clone(),
                partition: pk(1),
            })
            .await
            .expect("read synopsis")
            .is_none()
    );

    // Exact membership: every record moved to its nearer target with its
    // Record Location repointed and its Leaf Entry bytes copied verbatim.
    let left_centroid = centroid_of(&backend, &manifest, &key, left)
        .await
        .expect("left centroid");
    let right_centroid = centroid_of(&backend, &manifest, &key, right)
        .await
        .expect("right centroid");
    for (id, x) in &records {
        let location = location_of(&backend, &manifest, id)
            .await
            .expect("location");
        assert!(location.leaf() == left || location.leaf() == right);
        // The nearer-target rule with the Partition Key tie-break.
        let left_distance = (x - left_centroid.components()[0]).abs();
        let right_distance = (x - right_centroid.components()[0]).abs();
        let expected = if right_distance < left_distance {
            right
        } else {
            left
        };
        assert_eq!(location.leaf(), expected, "nearer target for x = {x}");
        let entry = leaf_entry_of(&backend, &manifest, &key, location.leaf(), id)
            .await
            .expect("entry");
        // The upsert re-encoded r0's vector; every other entry moved with
        // its absolute RaBitQ payload copied verbatim.
        if id != &rid(0)
            && let Some(before_entry) = before.get(id)
        {
            assert_eq!(&entry, before_entry, "RaBitQ payload copied verbatim");
        }
    }
    // The drain moved every snapshotted source entry except the upsert's
    // relocation and the delete.
    assert_eq!(
        moved_total,
        before.len() - 2,
        "drain moved every source entry"
    );
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Completion is idempotent: the source is no longer Draining.
    let again = split::complete_split(&backend, &manifest, &key, pk(1), 1_400, &retry())
        .await
        .expect("complete again");
    assert_eq!(again, topology::SplitCompletion::NotDraining);

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Lifecycle: non-root leaf split installs edges in the parent and completes.
// ---------------------------------------------------------------------------

async fn split_root_into_two_leaves(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> (PartitionKey, PartitionKey) {
    split::begin_split(backend, manifest, key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(backend, manifest, key, pk(1), 1_100, &retry())
        .await
        .expect("expose");
    drain_to_zero(backend, manifest, key, pk(1)).await;
    let completed = split::complete_split(backend, manifest, key, pk(1), 1_300, &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completed,
        topology::SplitCompletion::Completed { .. }
    ));
    (pk(2), pk(3))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_root_leaf_split_installs_edges_and_removes_the_source() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let mut records = seed_records(&index, 1, 6).await;

    // Root split: leaves pk 2 (x in {0,1,2}) and pk 3 (x in {3,4,5}).
    let (left_leaf, _) = split_root_into_two_leaves(&backend, &manifest, &key).await;
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Grow the left leaf past the maximum: x in {0.25, 0.75, 1.25} route left.
    for (n, x) in [(10, 0.25), (11, 0.75), (12, 1.25)] {
        index.insert(record(&rid(n), x, 1)).await.expect("insert");
        records.push((rid(n), x));
    }
    let source_header = header_of(&backend, &manifest, &key, left_leaf)
        .await
        .expect("source header");
    assert_eq!(source_header.entry_count(), 6);

    // Begin: targets come from the never-reused allocator after the root
    // split's reservations.
    let start = split::begin_split(&backend, &manifest, &key, left_leaf, 2_000, &retry())
        .await
        .expect("begin");
    let topology::SplitStart::Started { left, right } = start else {
        panic!("split must start, got {start:?}");
    };
    assert_eq!((left, right), (pk(4), pk(5)));
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Expose installs both targets' Child Entries in the source's parent and
    // advances the source to DrainingSplit in the same transaction.
    let exposed = split::expose_targets(&backend, &manifest, &key, left_leaf, 2_100, &retry())
        .await
        .expect("expose");
    assert_eq!(exposed, split::TargetExposure::Exposed { left, right });
    for target in [left, right] {
        let edge = edge_of(&backend, &manifest, &key, pk(1), target)
            .await
            .expect("target edge in parent");
        assert_eq!(edge.child(), target);
    }
    // The parent count grew exactly with the installed edges.
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("root header")
            .entry_count(),
        4
    );
    assert_searchable(&backend, &manifest, &key, &records).await;

    drain_to_zero(&backend, &manifest, &key, left_leaf).await;
    assert_searchable(&backend, &manifest, &key, &records).await;

    // Completion removes the source edge and the whole source prefix.
    let completed = split::complete_split(&backend, &manifest, &key, left_leaf, 2_300, &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completed,
        topology::SplitCompletion::Completed { .. }
    ));
    assert_eq!(
        edge_of(&backend, &manifest, &key, pk(1), left_leaf).await,
        None,
        "source edge removed"
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1))
            .await
            .expect("root header")
            .entry_count(),
        3,
        "parent count decremented"
    );
    // The deterministic backend has no transactional range clear: the source
    // prefix was removed by bounded point deletes.
    assert_eq!(header_of(&backend, &manifest, &key, left_leaf).await, None);
    assert_eq!(state_of(&backend, &manifest, &key, left_leaf).await, None);
    assert_eq!(
        centroid_of(&backend, &manifest, &key, left_leaf).await,
        None
    );
    assert!(
        scan_leaf_entries(&backend, &manifest, &key, left_leaf)
            .await
            .is_empty()
    );
    for target in [left, right] {
        assert_eq!(
            state_of(&backend, &manifest, &key, target).await,
            Some(PartitionTransition::Ready {
                started_at_unix_millis: 2_300,
            })
        );
    }
    assert_searchable(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Lifecycle: completion with transactional range clear.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completion_uses_range_clear_when_the_backend_supports_it() {
    let backend = backend_with_clear();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let records = seed_records(&index, 1, 6).await;

    let (left_leaf, _) = split_root_into_two_leaves(&backend, &manifest, &key).await;
    let mut records = records;
    for (n, x) in [(10, 0.25), (11, 0.75), (12, 1.25)] {
        index.insert(record(&rid(n), x, 1)).await.expect("insert");
        records.push((rid(n), x));
    }
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, left_leaf).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));

    assert_eq!(header_of(&backend, &manifest, &key, left_leaf).await, None);
    assert_eq!(state_of(&backend, &manifest, &key, left_leaf).await, None);
    assert_searchable(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Lifecycle: internal (Child Entry) splits, root and non-root.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn root_internal_split_moves_child_entries_and_rises_one_level() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let mut records = seed_records(&index, 1, 6).await;

    // Depth two, then grow the left leaf past the maximum twice so the root
    // accumulates four children and the next leaf split pushes it over.
    let (left_leaf, right_leaf) = split_root_into_two_leaves(&backend, &manifest, &key).await;
    for (n, x) in [(10, 0.25), (11, 0.75), (12, 1.25)] {
        index.insert(record(&rid(n), x, 1)).await.expect("insert");
        records.push((rid(n), x));
    }
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, left_leaf).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
    // Root children: {3, 4, 5}.
    for (n, x) in [(13, 3.25), (14, 3.75), (15, 4.25)] {
        index.insert(record(&rid(n), x, 1)).await.expect("insert");
        records.push((rid(n), x));
    }
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, right_leaf).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
    // Root children: {4, 5, 6, 7} — at the maximum, not above it.
    let root_header = header_of(&backend, &manifest, &key, pk(1))
        .await
        .expect("root header");
    assert_eq!(root_header.entry_count(), 4);
    assert_searchable(&backend, &manifest, &key, &records).await;

    // One more leaf split makes the root exceed the maximum. Two inserts near
    // x = 1.5 route to the same left-side leaf and push it over four entries.
    for (n, x) in [(16, 1.5), (17, 1.625)] {
        index.insert(record(&rid(n), x, 1)).await.expect("insert");
        records.push((rid(n), x));
    }
    let over = {
        let leaves = reachable_leaves(&backend, &manifest, &key).await;
        leaves
            .iter()
            .find(|(_, header)| header.entry_count() > 4)
            .map(|(partition, _)| *partition)
            .expect("a leaf above the maximum")
    };
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, over).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
    let root_header = header_of(&backend, &manifest, &key, pk(1))
        .await
        .expect("root header");
    assert_eq!(root_header.entry_count(), 5);
    assert_eq!(root_header.level(), 2);

    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin internal split");
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose internal targets");
    let target = match state_of(&backend, &manifest, &key, pk(1)).await {
        Some(PartitionTransition::DrainingSplit { left, .. }) => left,
        state => panic!("expected draining split, got {state:?}"),
    };
    let child = scan_child_entries(&backend, &manifest, &key, pk(1)).await[0].clone();
    for existing in [false, true] {
        let mut attempt = write_txn(&backend, &manifest).await;
        let moves = if existing {
            attempt
                .put(
                    LogicalKey::ChildEntry {
                        index: manifest.logical_index_id(),
                        tree_key: key.clone(),
                        partition: target,
                        child: child.child(),
                    },
                    PersistentValue::ChildEntry(child.clone()),
                )
                .await
                .expect("stage existing child");
            vec![(child.clone(), target)]
        } else {
            vec![(child.clone(), target), (child.clone(), target)]
        };
        assert_eq!(
            topology::relocate_child_entries(
                &mut attempt,
                &key,
                pk(1),
                moves,
                topology::Movement::Split
            )
            .await
            .expect_err("duplicate child destination")
            .kind(),
            ErrorKind::Corruption
        );
        drop(attempt);
    }

    // The root is an internal partition above the maximum: its split moves
    // Child Entries — no Record Location or Synopsis work — and converts
    // Partition Key 1 in place to level 3.
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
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
    for edge in children {
        let header = header_of(&backend, &manifest, &key, edge.child())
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
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);

    // A depth-3 fixture with exact counts: root PK 1 at level 3 over two
    // level-2 internals; the left internal PK 2 holds five Child Entries —
    // above the maximum of four — and is the split subject. Internal split
    // training reads Child Entry centroids only, so no Vector Records exist.
    let index_id = manifest.logical_index_id();
    {
        let mut txn = write_txn(&backend, &manifest).await;
        tree_manifest::create_tree(&mut txn, &key, 100)
            .await
            .expect("create tree");
        // Reserve the fixture's Partition Keys so the split allocates fresh
        // never-reused targets.
        let reservation = tree_manifest::reserve_partition_keys(&mut txn, &key, 17)
            .await
            .expect("reserve fixture keys");
        assert_eq!(reservation.last(), pk(18));

        let mut puts: Vec<(LogicalKey, PersistentValue)> = Vec::new();
        let header = |partition: PartitionKey, level: u32, count: u32| {
            (
                LogicalKey::Header {
                    index: index_id,
                    tree_key: key.clone(),
                    partition,
                },
                PersistentValue::PartitionHeader(
                    PartitionHeader::new(level, count, 0, PartitionState::Ready).expect("header"),
                ),
            )
        };
        let state = |partition: PartitionKey| {
            (
                LogicalKey::State {
                    index: index_id,
                    tree_key: key.clone(),
                    partition,
                },
                PersistentValue::PartitionState(PartitionTransition::Ready {
                    started_at_unix_millis: 100,
                }),
            )
        };
        let edge = |parent: PartitionKey, child: PartitionKey, centroid: f32| {
            (
                LogicalKey::ChildEntry {
                    index: index_id,
                    tree_key: key.clone(),
                    partition: parent,
                    child,
                },
                PersistentValue::ChildEntry(ChildEntry::new(child, vec![centroid])),
            )
        };
        puts.push(header(pk(1), 3, 2));
        puts.push(state(pk(1)));
        puts.push(edge(pk(1), pk(2), 2.0));
        puts.push(edge(pk(1), pk(3), 20.0));
        puts.push(header(pk(2), 2, 5));
        puts.push(state(pk(2)));
        puts.push(header(pk(3), 2, 2));
        puts.push(state(pk(3)));
        puts.push(edge(pk(3), pk(15), 19.0));
        puts.push(edge(pk(3), pk(16), 21.0));
        for (child, centroid) in [
            (pk(10), 0.0),
            (pk(11), 1.0),
            (pk(12), 2.0),
            (pk(13), 3.0),
            (pk(14), 4.0),
        ] {
            puts.push(edge(pk(2), child, centroid));
        }
        for leaf in [pk(10), pk(11), pk(12), pk(13), pk(14), pk(15), pk(16)] {
            puts.push(header(leaf, 1, 0));
            puts.push(state(leaf));
        }
        for (key, value) in puts {
            txn.put(key, value).await.expect("put fixture");
        }
        txn.commit().await.expect("commit fixture");
    }

    // The split reserves the never-reused pair after the fixture's range.
    let start = split::begin_split(&backend, &manifest, &key, pk(2), 2_000, &retry())
        .await
        .expect("begin");
    let topology::SplitStart::Started { left, right } = start else {
        panic!("split must start, got {start:?}");
    };
    assert_eq!((left, right), (pk(19), pk(20)));

    // The trained centroids come from the five Child Entry centroids: the
    // balanced deterministic assignment puts {pk 10, pk 11} left.
    let exposed = split::expose_targets(&backend, &manifest, &key, pk(2), 2_100, &retry())
        .await
        .expect("expose");
    assert_eq!(exposed, split::TargetExposure::Exposed { left, right });
    assert_eq!(
        centroid_of(&backend, &manifest, &key, left)
            .await
            .expect("left centroid")
            .components(),
        &[0.5]
    );
    assert_eq!(
        centroid_of(&backend, &manifest, &key, right)
            .await
            .expect("right centroid")
            .components(),
        &[3.0]
    );
    // Both targets were installed into the source's parent with their
    // centroids, growing the root's exact count to four.
    for target in [left, right] {
        let edge = edge_of(&backend, &manifest, &key, pk(1), target)
            .await
            .expect("target edge");
        assert_eq!(edge.child(), target);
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
        .map(|entry| entry.child())
        .collect();
    let right_children: Vec<PartitionKey> = scan_child_entries(&backend, &manifest, &key, right)
        .await
        .into_iter()
        .map(|entry| entry.child())
        .collect();
    assert_eq!(left_children, vec![pk(10), pk(11)]);
    assert_eq!(right_children, vec![pk(12), pk(13), pk(14)]);

    let completed = split::complete_split(&backend, &manifest, &key, pk(2), 2_300, &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completed,
        topology::SplitCompletion::Completed { .. }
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
    assert_eq!(route.parent(), Some(left));

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Rediscovery: advance alone converges a cold split.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_rediscovers_and_converges_a_cold_split() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let records = seed_records(&index, 1, 6).await;

    // No worker has run: advance performs each bounded step in turn.
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
    assert!(matches!(outcomes[0], Advance::Began { .. }));
    assert!(matches!(outcomes[1], Advance::Exposed { .. }));
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));

    // A settled partition is Idle, and a never-created or removed partition
    // has nothing to maintain.
    assert_eq!(
        split::advance(&backend, &manifest, &key, pk(1), 20_000, &retry())
            .await
            .expect("settled"),
        Advance::Idle
    );
    assert_eq!(
        split::advance(&backend, &manifest, &key, pk(99), 20_000, &retry())
            .await
            .expect("unknown partition is idle"),
        Advance::Idle
    );

    // A ReceivingSplit target is never split-eligible while its source drains:
    // run a second split and stop midway, then probe the target.
    let mut records = records;
    for (n, x) in [(10, 0.25), (11, 0.75), (12, 1.25), (13, 1.5), (14, 0.5)] {
        index.insert(record(&rid(n), x, 1)).await.expect("insert");
        records.push((rid(n), x));
    }
    let leaves = reachable_leaves(&backend, &manifest, &key).await;
    let (&over, _) = leaves
        .iter()
        .find(|(_, header)| header.entry_count() > 4)
        .expect("a leaf above the maximum");
    split::begin_split(&backend, &manifest, &key, over, 30_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(&backend, &manifest, &key, over, 30_100, &retry())
        .await
        .expect("expose");
    let state = state_of(&backend, &manifest, &key, over)
        .await
        .expect("source state");
    let PartitionTransition::DrainingSplit { left, .. } = state else {
        panic!("exposure leaves the source DrainingSplit");
    };
    // The target is over-threshold-empty but ReceivingSplit: not eligible.
    assert_eq!(
        split::advance(&backend, &manifest, &key, left, 30_200, &retry())
            .await
            .expect("target advance"),
        Advance::Idle
    );
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, over).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
    assert_searchable(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_converges_a_split_whose_source_shrank_to_one_entry() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let records = seed_records(&index, 1, 6).await;

    // Begin the split while the root is over the maximum, then let foreground
    // deletes legally shrink the Splitting source to one entry (ADR 0014).
    assert_eq!(
        split::advance(&backend, &manifest, &key, pk(1), 10_000, &retry())
            .await
            .expect("begin"),
        Advance::Began {
            left: pk(2),
            right: pk(3)
        }
    );
    for n in 0..5_u8 {
        assert!(index.delete(rid(n)).await.expect("delete"));
    }
    let remaining = &records[5..];
    assert_searchable(&backend, &manifest, &key, remaining).await;

    // Exposure trains on the shrunken snapshot; the machine must advance on
    // this valid persistent state instead of reporting Corruption.
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
    assert_searchable(&backend, &manifest, &key, remaining).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_converges_a_split_whose_source_emptied_out() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let records = seed_records(&index, 1, 6).await;

    assert_eq!(
        split::advance(&backend, &manifest, &key, pk(1), 10_000, &retry())
            .await
            .expect("begin"),
        Advance::Began {
            left: pk(2),
            right: pk(3)
        }
    );
    for (id, _) in &records {
        assert!(index.delete(id.clone()).await.expect("delete"));
    }
    assert_searchable(&backend, &manifest, &key, &[]).await;

    // An empty Splitting source trains two zero centroids, drains nothing,
    // and completes through the ordinary zero-count completion.
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
    assert_searchable(&backend, &manifest, &key, &[]).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Crash and unknown-outcome recovery at every transition.
// ---------------------------------------------------------------------------

/// Builds a committed over-maximum leaf root with six records and returns its
/// manifest; the caller drives the split with explicit transactions.
async fn seed_over_max_root(backend: &MemoryBackend) -> (IndexManifest, TreeKey) {
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    seed_records(&index, 1, 6).await;
    let manifest = read_manifest(backend, index.logical_index_id()).await;
    runtime.shutdown().await.expect("shutdown");
    (manifest, tree_key(1))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn begin_split_recovers_from_every_commit_outcome() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownNotApplied,
        CommitFault::UnknownApplied,
    ] {
        let backend = backend();
        let (manifest, key) = seed_over_max_root(&backend).await;

        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let started = topology::begin_split(&mut txn, &key, pk(1), 1_000)
            .await
            .expect("begin op");
        let topology::SplitStart::Started { left, right } = started else {
            panic!("split must start, got {started:?}");
        };
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);

        // Re-driving observes exactly the committed outcome: either the split
        // still needs to start, or the persisted pair is adopted.
        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::begin_split(&mut retry_txn, &key, pk(1), 1_001)
            .await
            .expect("redriven begin");
        match fault {
            CommitFault::UnknownApplied => assert_eq!(
                redriven,
                topology::SplitStart::AlreadySplitting { left, right },
                "the committed pair is adopted, never a second reservation"
            ),
            _ => assert_eq!(
                redriven,
                topology::SplitStart::Started { left, right },
                "nothing was applied, so the same pair is reserved again"
            ),
        }
        retry_txn.commit().await.expect("retry commits");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exposure_recovers_from_every_commit_outcome() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownNotApplied,
        CommitFault::UnknownApplied,
    ] {
        let backend = backend();
        let (manifest, key) = seed_over_max_root(&backend).await;
        split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
            .await
            .expect("begin");
        let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
            .await
            .expect("train");

        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let exposed = topology::expose_split_targets(
            &mut txn,
            &key,
            pk(1),
            [(pk(2), trained.left()), (pk(3), trained.right())],
            1_100,
        )
        .await
        .expect("expose op");
        assert_eq!(exposed, topology::SplitExposure::Exposed);
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);

        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::expose_split_targets(
            &mut retry_txn,
            &key,
            pk(1),
            [(pk(2), trained.left()), (pk(3), trained.right())],
            1_101,
        )
        .await
        .expect("redriven expose");
        match fault {
            CommitFault::UnknownApplied => {
                // The committed exposure is adopted: the persisted centroids
                // and the original start time stand, never overwritten.
                assert_eq!(redriven, topology::SplitExposure::AlreadyExposed);
                for target in [pk(2), pk(3)] {
                    assert_eq!(
                        state_of(&backend, &manifest, &key, target).await,
                        Some(PartitionTransition::ReceivingSplit {
                            source: pk(1),
                            started_at_unix_millis: 1_100,
                        })
                    );
                }
                assert_eq!(
                    state_of(&backend, &manifest, &key, pk(1)).await,
                    Some(PartitionTransition::DrainingSplit {
                        left: pk(2),
                        right: pk(3),
                        started_at_unix_millis: 1_100,
                    })
                );
            }
            _ => assert_eq!(redriven, topology::SplitExposure::Exposed),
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
        split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
            .await
            .expect("begin");
        split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
            .await
            .expect("expose");

        // Drain everything, then finalize under the injected fault.
        drain_to_zero(&backend, &manifest, &key, pk(1)).await;
        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        topology::finalize_split(
            &mut txn,
            &key,
            pk(1),
            1_300,
            topology::SourceRemoval::PointDeletes,
        )
        .await
        .expect("finalize op");
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);
        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::finalize_split(
            &mut retry_txn,
            &key,
            pk(1),
            1_301,
            topology::SourceRemoval::PointDeletes,
        )
        .await
        .expect("redriven finalize");
        match fault {
            // The committed finalize converted the root; it is no longer
            // Draining, which is the documented rediscovery signal.
            CommitFault::UnknownApplied => {
                assert_eq!(redriven, topology::SplitCompletion::NotDraining)
            }
            _ => assert!(matches!(
                redriven,
                topology::SplitCompletion::Completed { .. }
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
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let records = seed_records(&index, 1, 6).await;
    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose");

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
    let completed = split::complete_split(&backend, &manifest, &key, pk(1), 1_300, &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completed,
        topology::SplitCompletion::Completed { .. }
    ));
    assert_searchable(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restarted_process_rediscovers_the_durable_split_state() {
    let durable = TestConfig {
        durability: support::Durability::Durable,
        ..TestConfig::default()
    };
    let backend = MemoryBackend::with_test_config(durable);
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let records = seed_records(&index, 1, 6).await;
    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose");
    split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect("one batch");
    runtime.shutdown().await.expect("shutdown");

    // The process is gone; a reopened backend rediscovers the durable
    // DrainingSplit state and converges it.
    let reopened = backend.reopen();
    let outcomes = drive_split_to_completion(&reopened, &manifest, &key, pk(1)).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
    assert_searchable(&reopened, &manifest, &key, &records).await;
}

// ---------------------------------------------------------------------------
// Conflicts abort bounded steps and retry from fresh snapshots.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_source_write_aborts_begin_and_exposure() {
    let backend = backend();
    let (manifest, key) = seed_over_max_root(&backend).await;

    // A concurrent insert into the source conflicts with begin's
    // update-protected Header read.
    let mut attempt = write_txn(&backend, &manifest).await;
    topology::begin_split(&mut attempt, &key, pk(1), 1_000)
        .await
        .expect("begin op");
    let mut concurrent = write_txn(&backend, &manifest).await;
    let header = header_of(&backend, &manifest, &key, pk(1))
        .await
        .expect("header");
    concurrent
        .put(
            LogicalKey::Header {
                index: manifest.logical_index_id(),
                tree_key: key.clone(),
                partition: pk(1),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, header.entry_count() + 1, 1, PartitionState::Ready)
                    .expect("header"),
            ),
        )
        .await
        .expect("concurrent write");
    concurrent.commit().await.expect("concurrent commits");
    let error = attempt.commit().await.expect_err("begin conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // The retried begin observes the new count and starts.
    let mut retried = write_txn(&backend, &manifest).await;
    let started = topology::begin_split(&mut retried, &key, pk(1), 1_001)
        .await
        .expect("retried begin");
    assert!(matches!(started, topology::SplitStart::Started { .. }));
    retried.commit().await.expect("retry commits");

    // Exposure update-protects and rewrites the source authority pair, so an
    // insert into the Splitting source conflicts with it; the whole-step
    // retry absorbs the abort (ADR 0014).
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
        .await
        .expect("train");
    let runtime = make_runtime(backend.clone());
    let index = runtime.open_index("index").await.expect("open");
    let mut attempt = write_txn(&backend, &manifest).await;
    let exposed = topology::expose_split_targets(
        &mut attempt,
        &key,
        pk(1),
        [(pk(2), trained.left()), (pk(3), trained.right())],
        1_100,
    )
    .await
    .expect("expose op");
    assert_eq!(exposed, topology::SplitExposure::Exposed);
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
    // insert stayed in the source. (The doctored conflict write above skews
    // the source's exact count, so this test asserts no membership.)
    let redriven = split::expose_targets(&backend, &manifest, &key, pk(1), 1_101, &retry())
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
    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
        .await
        .expect("train");

    // A concurrent worker exposing the same split conflicts on the
    // update-protected source authority pair.
    let mut attempt = write_txn(&backend, &manifest).await;
    let exposed = topology::expose_split_targets(
        &mut attempt,
        &key,
        pk(1),
        [(pk(2), trained.left()), (pk(3), trained.right())],
        1_100,
    )
    .await
    .expect("expose op");
    assert_eq!(exposed, topology::SplitExposure::Exposed);
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_101, &retry())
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
    let redriven = topology::expose_split_targets(
        &mut txn,
        &key,
        pk(1),
        [(pk(2), trained.left()), (pk(3), trained.right())],
        1_102,
    )
    .await
    .expect("redriven expose");
    assert_eq!(redriven, topology::SplitExposure::AlreadyExposed);
    txn.commit().await.expect("redrive writes nothing");
    assert_eq!(backend.db_key_count(), key_count, "no writes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stale_worker_cannot_recreate_a_target_after_completion() {
    let backend = backend();
    let (manifest, key) = seed_over_max_root(&backend).await;
    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
        .await
        .expect("train");
    let outcomes = drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
    let key_count = backend.db_key_count();

    // The split is complete: the source State now says Ready (the root was
    // converted), so the stale exposure attempt abandons without writing.
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome = topology::expose_split_targets(
        &mut txn,
        &key,
        pk(1),
        [(pk(2), trained.left()), (pk(3), trained.right())],
        9_999,
    )
    .await
    .expect("stale expose");
    assert_eq!(outcome, topology::SplitExposure::SourceAdvanced);
    txn.commit().await.expect("nothing written");
    assert_eq!(backend.db_key_count(), key_count, "no orphan writes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_drain_move_conflicts_with_a_foreground_delete() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let mut records = seed_records(&index, 1, 6).await;
    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose");

    // The drain's update-protected entry read conflicts with a concurrent
    // delete of the same record; the batch retries and skips the moved entry.
    let mut attempt = write_txn(&backend, &manifest).await;
    let candidate = topology::read_leaf_drain_candidates(&mut attempt, &key, &[(pk(1), rid(3))])
        .await
        .expect("read candidate")
        .into_iter()
        .next()
        .expect("one slot")
        .expect("candidate exists");
    assert!(index.delete(rid(3)).await.expect("delete"));
    records.retain(|(id, _)| *id != rid(3));
    topology::relocate_leaf_entries(
        &mut attempt,
        &key,
        vec![(candidate, pk(3))],
        topology::Movement::Split,
    )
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
// Fail-closed corruption paths.
// ---------------------------------------------------------------------------

/// Installs a drained non-root split fixture: root PK 1 at level 2 with leaf
/// children PK 2 (the drained source) and PK 3, and exposed targets PK 4 and
/// PK 5. Returns after committing the fixture.
async fn seed_completable_non_root_split(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) {
    let mut txn = write_txn(backend, manifest).await;
    tree_manifest::create_tree(&mut txn, key, 100)
        .await
        .expect("create tree");
    txn.commit().await.expect("commit tree");

    let index = manifest.logical_index_id();
    let mut txn = write_txn(backend, manifest).await;
    stage_drained_branch(
        &mut txn,
        manifest,
        key,
        PartitionTransition::DrainingSplit {
            left: pk(4),
            right: pk(5),
            started_at_unix_millis: 200,
        },
    )
    .await;
    for target in [pk(4), pk(5)] {
        txn.put(
            LogicalKey::Header {
                index,
                tree_key: key.clone(),
                partition: target,
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 3, 1, PartitionState::ReceivingSplit).expect("header"),
            ),
        )
        .await
        .expect("put target header");
        txn.put(
            LogicalKey::State {
                index,
                tree_key: key.clone(),
                partition: target,
            },
            PersistentValue::PartitionState(PartitionTransition::ReceivingSplit {
                source: pk(2),
                started_at_unix_millis: 150,
            }),
        )
        .await
        .expect("put target state");
        txn.put(
            LogicalKey::Centroid {
                index,
                tree_key: key.clone(),
                partition: target,
            },
            PersistentValue::PartitionCentroid(PartitionCentroid::new(vec![1.0])),
        )
        .await
        .expect("put target centroid");
        txn.put(
            LogicalKey::Synopsis {
                index,
                tree_key: key.clone(),
                partition: target,
            },
            PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
        )
        .await
        .expect("put target synopsis");
        txn.put(
            LogicalKey::DrainHeader {
                index,
                tree_key: key.clone(),
                partition: target,
            },
            PersistentValue::DrainHeader(DrainHeader::empty()),
        )
        .await
        .expect("put target drain header");
        txn.put(
            LogicalKey::DrainSynopsis {
                index,
                tree_key: key.clone(),
                partition: target,
            },
            PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
        )
        .await
        .expect("put target drain synopsis");
    }
    txn.commit().await.expect("commit fixture");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_fails_closed_on_a_missing_or_duplicate_incoming_edge() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    seed_completable_non_root_split(&backend, &manifest, &key).await;

    // Missing edge: remove the source's only incoming Child Entry.
    let mut txn = write_txn(&backend, &manifest).await;
    txn.delete(LogicalKey::ChildEntry {
        index: manifest.logical_index_id(),
        tree_key: key.clone(),
        partition: pk(1),
        child: pk(2),
    })
    .await
    .expect("delete edge");
    txn.commit().await.expect("commit");
    let mut txn = write_txn(&backend, &manifest).await;
    let error = topology::finalize_split(
        &mut txn,
        &key,
        pk(2),
        300,
        topology::SourceRemoval::PointDeletes,
    )
    .await
    .expect_err("missing incoming edge");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    // Duplicate edge: a second reachable level-2 partition also references
    // the source. The fixture rises one level so the parent level holds two
    // bodies: root PK 1 at level 3 over internals PK 6 and PK 7, with the
    // source's real edge in PK 6 and a duplicate in PK 7.
    seed_completable_non_root_split(&backend, &manifest, &key).await;
    let index_id = manifest.logical_index_id();
    let mut txn = write_txn(&backend, &manifest).await;
    let fixture: Vec<(LogicalKey, PersistentValue)> = vec![
        (
            LogicalKey::Header {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(1),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(3, 2, 0, PartitionState::Ready).expect("header"),
            ),
        ),
        (
            LogicalKey::Header {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(6),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(2, 2, 0, PartitionState::Ready).expect("header"),
            ),
        ),
        (
            LogicalKey::State {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(6),
            },
            PersistentValue::PartitionState(PartitionTransition::Ready {
                started_at_unix_millis: 100,
            }),
        ),
        (
            LogicalKey::Header {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(7),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(2, 1, 0, PartitionState::Ready).expect("header"),
            ),
        ),
        (
            LogicalKey::State {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(7),
            },
            PersistentValue::PartitionState(PartitionTransition::Ready {
                started_at_unix_millis: 100,
            }),
        ),
        (
            LogicalKey::ChildEntry {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(1),
                child: pk(6),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(6), vec![0.0])),
        ),
        (
            LogicalKey::ChildEntry {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(1),
                child: pk(7),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(7), vec![10.0])),
        ),
        (
            LogicalKey::ChildEntry {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(6),
                child: pk(2),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(2), vec![0.0])),
        ),
        (
            LogicalKey::ChildEntry {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(6),
                child: pk(3),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(3), vec![10.0])),
        ),
        // The duplicate incoming reference.
        (
            LogicalKey::ChildEntry {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(7),
                child: pk(2),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(2), vec![0.5])),
        ),
    ];
    for (key, value) in fixture {
        txn.put(key, value).await.expect("put duplicate edge");
    }
    // The source's original level-2 parent edges are replaced by the depth-3
    // shape.
    txn.delete(LogicalKey::ChildEntry {
        index: index_id,
        tree_key: key.clone(),
        partition: pk(1),
        child: pk(2),
    })
    .await
    .expect("delete level-2 edge");
    txn.delete(LogicalKey::ChildEntry {
        index: index_id,
        tree_key: key.clone(),
        partition: pk(1),
        child: pk(3),
    })
    .await
    .expect("delete level-2 sibling edge");
    txn.commit().await.expect("commit duplicate");
    let mut txn = write_txn(&backend, &manifest).await;
    let error = topology::finalize_split(
        &mut txn,
        &key,
        pk(2),
        300,
        topology::SourceRemoval::PointDeletes,
    )
    .await
    .expect_err("duplicate incoming edge");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_requires_exact_zero_count_and_draining_state() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    seed_completable_non_root_split(&backend, &manifest, &key).await;

    // A nonzero exact count refuses completion without an entry rescan.
    let mut txn = write_txn(&backend, &manifest).await;
    txn.put(
        LogicalKey::Header {
            index: manifest.logical_index_id(),
            tree_key: key.clone(),
            partition: pk(2),
        },
        PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 1, 3, PartitionState::DrainingSplit).expect("header"),
        ),
    )
    .await
    .expect("put nonzero header");
    txn.commit().await.expect("commit");
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome = topology::finalize_split(
        &mut txn,
        &key,
        pk(2),
        300,
        topology::SourceRemoval::PointDeletes,
    )
    .await
    .expect("finalize");
    assert_eq!(outcome, topology::SplitCompletion::NotDrained);
    txn.rollback().await;

    // A non-Draining source has nothing to complete.
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome = topology::finalize_split(
        &mut txn,
        &key,
        pk(3),
        300,
        topology::SourceRemoval::PointDeletes,
    )
    .await
    .expect("finalize a Ready partition");
    assert_eq!(outcome, topology::SplitCompletion::NotDraining);
    txn.rollback().await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_fails_closed_on_an_inconsistent_entry() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let records = seed_records(&index, 1, 6).await;
    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose");

    // Corrupt one Record Location through the raw seam: it names a leaf that
    // is not the source.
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
    // The corrupted source stays put for offline diagnosis.
    assert_searchable_present(&backend, &manifest, &key, &records, &[rid(2)]).await;

    runtime.shutdown().await.expect("shutdown");
}

/// Membership assertion tolerant of one corrupted record: every other record
/// keeps exact membership.
async fn assert_searchable_present(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    records: &[(Bytes, f32)],
    except: &[Bytes],
) {
    let kept: Vec<(Bytes, f32)> = records
        .iter()
        .filter(|(id, _)| !except.contains(id))
        .cloned()
        .collect();
    let leaves = reachable_leaves(backend, manifest, key).await;
    for (id, _) in &kept {
        let location = location_of(backend, manifest, id).await.expect("location");
        assert!(leaves.contains_key(&location.leaf()));
    }
}

// ---------------------------------------------------------------------------
// Model history: mutations interleaved with splits and abort faults.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn seeded_model_history_interleaving_mutations_and_splits() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);

    let mut rng = Rng(0x5eed_u64);
    let mut model: BTreeMap<Bytes, f32> = BTreeMap::new();
    for step in 0..240_u64 {
        match rng.below(10) {
            // Upsert a record (create or replace).
            0..=4 => {
                let id = rid(rng.below(40) as u8);
                let x = (rng.below(400) as f32) / 10.0;
                match index.upsert(record(&id, x, 1)).await {
                    Ok(_) => {
                        model.insert(id, x);
                    }
                    Err(error) => {
                        assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
                        // Recover through the documented idempotent readback.
                        let group = index
                            .get(id.clone(), Default::default())
                            .await
                            .expect("get");
                        match group {
                            Some(stored) => {
                                model.insert(id, stored.vector()[0]);
                            }
                            None => {
                                model.remove(&id);
                            }
                        }
                    }
                }
            }
            // Delete a record.
            5 => {
                let id = rid(rng.below(40) as u8);
                match index.delete(id.clone()).await {
                    Ok(_) => {
                        model.remove(&id);
                    }
                    Err(error) => {
                        assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
                        let group = index
                            .get(id.clone(), Default::default())
                            .await
                            .expect("get");
                        if group.is_none() {
                            model.remove(&id);
                        }
                    }
                }
            }
            // Inject one definite abort into the next commit.
            6 => {
                backend.push_fault(CommitFault::Abort).expect("fault");
            }
            // Advance one random partition's split state.
            _ => {
                let partitions = all_partitions(&backend, &manifest, &key).await;
                if !partitions.is_empty() {
                    let partition = partitions[rng.below(partitions.len() as u64) as usize];
                    if let Err(error) = split::advance(
                        &backend,
                        &manifest,
                        &key,
                        partition,
                        50_000 + step,
                        &retry(),
                    )
                    .await
                    {
                        // A child split waits while its parent drains; the
                        // exhausted step applied nothing and is rediscovered
                        // later, exactly like the settling loop tolerates.
                        if error.kind() == ErrorKind::ContentionExhausted {
                            continue;
                        }
                        let header = header_of(&backend, &manifest, &key, partition).await;
                        let state = state_of(&backend, &manifest, &key, partition).await;
                        panic!(
                            "advance {partition:?} failed at step {step}: {error:?}; header {header:?}; state {state:?}"
                        );
                    }
                }
            }
        }
        if step % 25 == 0 {
            let model_records: Vec<(Bytes, f32)> =
                model.iter().map(|(id, x)| (id.clone(), *x)).collect();
            assert_exact_membership(&backend, &manifest, &key, &model_records).await;
        }
    }

    // Drive every remaining intermediate state to completion, then verify the
    // final tree against the model.
    let mut settled = false;
    for _ in 0..500 {
        let partitions = all_partitions(&backend, &manifest, &key).await;
        let mut progressed = false;
        let mut blocked = false;
        for partition in &partitions {
            let outcome =
                match split::advance(&backend, &manifest, &key, *partition, 60_000, &retry()).await
                {
                    Ok(outcome) => outcome,
                    // A child split waits while its parent drains; advancing the
                    // parent in this bounded loop makes a later attempt succeed.
                    Err(error) if error.kind() == ErrorKind::ContentionExhausted => {
                        blocked = true;
                        continue;
                    }
                    Err(error) => panic!("advance: {error:?}"),
                };
            if outcome != Advance::Idle {
                progressed = true;
            }
        }
        if !progressed {
            assert!(!blocked, "split convergence stalled on parent maintenance");
            settled = true;
            break;
        }
    }
    assert!(settled, "split convergence exceeded the bounded drive");
    for partition in all_partitions(&backend, &manifest, &key).await {
        assert_eq!(
            header_of(&backend, &manifest, &key, partition)
                .await
                .expect("reachable partition header")
                .state(),
            PartitionState::Ready,
            "partition {partition:?} did not settle"
        );
    }
    let model_records: Vec<(Bytes, f32)> = model.iter().map(|(id, x)| (id.clone(), *x)).collect();
    assert_searchable(&backend, &manifest, &key, &model_records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Recovery and fail-closed regressions.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn steps_on_a_completed_non_root_split_are_harmless_noops() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    seed_completable_non_root_split(&backend, &manifest, &key).await;

    // Complete the split: both targets promote and the source is removed.
    let mut txn = write_txn(&backend, &manifest).await;
    let completed = topology::finalize_split(
        &mut txn,
        &key,
        pk(2),
        300,
        topology::SourceRemoval::PointDeletes,
    )
    .await
    .expect("finalize op");
    assert!(matches!(
        completed,
        topology::SplitCompletion::Completed { .. }
    ));
    txn.commit().await.expect("commit finalize");
    assert!(state_of(&backend, &manifest, &key, pk(2)).await.is_none());
    assert!(header_of(&backend, &manifest, &key, pk(2)).await.is_none());

    // A competing or recovering worker that re-drives any step of the
    // finished split observes the removal and gets a graceful outcome, never
    // a spurious Corruption (maintenance.md §3).
    let start = split::begin_split(&backend, &manifest, &key, pk(2), 400, &retry())
        .await
        .expect("begin");
    assert_eq!(start, topology::SplitStart::NotEligible);
    let exposure = split::expose_targets(&backend, &manifest, &key, pk(2), 400, &retry())
        .await
        .expect("expose");
    assert_eq!(exposure, split::TargetExposure::SourceAdvanced);
    let drained = split::drain_batch(&backend, &manifest, &key, pk(2), &retry())
        .await
        .expect("drain");
    assert_eq!(drained, split::DrainStep::SourceAdvanced);
    let completion = split::complete_split(&backend, &manifest, &key, pk(2), 400, &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completion,
        topology::SplitCompletion::Completed { .. }
    ));
    let advance = split::advance(&backend, &manifest, &key, pk(2), 400, &retry())
        .await
        .expect("advance");
    assert_eq!(advance, Advance::Idle);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn steps_on_a_dropped_index_report_the_lifecycle_error() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    runtime.drop_index("index").await.expect("drop");

    // The read phase validates the persisted Manifest like every other
    // entry point, instead of reporting the missing topology keys as
    // Corruption.
    let error = split::advance(&backend, &manifest, &key, pk(1), 1_000, &retry())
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
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let records = seed_records(&index, 1, 10).await;

    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose");

    // Newly exposed targets start empty with a zero epoch.
    for target in [pk(2), pk(3)] {
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(header.entry_count(), 0);
        assert_eq!(header.cache_epoch(), 0);
    }

    // The configured threshold caps the batch at one partition's worth of
    // entries, so the exact count drives three bounded batches.
    let first = split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect("first batch");
    assert_eq!(
        first,
        split::DrainStep::Drained {
            moved: 4,
            remaining: 6
        }
    );
    let second = split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect("second batch");
    assert_eq!(
        second,
        split::DrainStep::Drained {
            moved: 4,
            remaining: 2
        }
    );
    let third = split::drain_batch(&backend, &manifest, &key, pk(1), &retry())
        .await
        .expect("third batch");
    assert_eq!(
        third,
        split::DrainStep::Drained {
            moved: 2,
            remaining: 0
        }
    );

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
        assert_eq!(drain_header.entry_count() as usize, entries.len());
        assert_eq!(
            drain_header.cache_epoch(),
            u64::from(drain_header.entry_count()),
            "one drain epoch bump per moved entry"
        );
        let mut expected = PartitionSynopsis::empty(&manifest);
        for entry in &entries {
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

    let completion = split::complete_split(&backend, &manifest, &key, pk(1), 1_300, &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completion,
        topology::SplitCompletion::Completed { .. }
    ));
    // Split completion folds DrainHeader and DrainSynopsis into Header and
    // Synopsis, bumps the epoch past the combined epoch, and deletes both
    // sidecar keys.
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
    }
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_fails_closed_when_the_count_disagrees_with_the_entries() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);

    // A DrainingSplit leaf root whose exact count claims one entry while the
    // entry range is empty: within one snapshot the two must agree. The
    // drain read phase fails before any target key is read, so the fixture
    // needs only the source's authority pair.
    create_committed_tree(&backend, &manifest, &key).await;
    let mut txn = write_txn(&backend, &manifest).await;
    let index_id = manifest.logical_index_id();
    txn.put(
        LogicalKey::Header {
            index: index_id,
            tree_key: key.clone(),
            partition: pk(1),
        },
        PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 1, 0, PartitionState::DrainingSplit).expect("header"),
        ),
    )
    .await
    .expect("put source header");
    txn.put(
        LogicalKey::State {
            index: index_id,
            tree_key: key.clone(),
            partition: pk(1),
        },
        PersistentValue::PartitionState(PartitionTransition::DrainingSplit {
            left: pk(2),
            right: pk(3),
            started_at_unix_millis: 200,
        }),
    )
    .await
    .expect("put source state");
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
        let runtime = make_runtime(backend.clone());
        let index = runtime
            .create_index("index", config(1, 4))
            .await
            .expect("create");
        let manifest = read_manifest(&backend, index.logical_index_id()).await;
        let key = tree_key(1);
        seed_completable_non_root_split(&backend, &manifest, &key).await;

        // Finalize under an injected applied-but-unknown commit outcome.
        backend
            .push_fault(CommitFault::UnknownApplied)
            .expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let completed = topology::finalize_split(&mut txn, &key, pk(2), 300, removal)
            .await
            .expect("finalize op");
        assert!(matches!(
            completed,
            topology::SplitCompletion::Completed { .. }
        ));
        let error = txn.commit().await.expect_err("injected fault");
        assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);

        // Re-driving observes the removed source and reports completion
        // instead of failing or repeating the topology switch.
        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::finalize_split(&mut retry_txn, &key, pk(2), 301, removal)
            .await
            .expect("redriven finalize");
        assert!(matches!(
            redriven,
            topology::SplitCompletion::Completed { .. }
        ));
        retry_txn.commit().await.expect("retry commits");

        // The switched topology stands: both targets are Ready and the
        // source is gone. (Their incoming edges are installed at target
        // creation, which this synthetic fixture omits.)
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
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    create_committed_tree(&backend, &manifest, &key).await;

    // Target exposure requires agreement between the source Header and State.
    let mut txn = write_txn(&backend, &manifest).await;
    txn.put(
        LogicalKey::State {
            index: index.logical_index_id(),
            tree_key: key.clone(),
            partition: pk(1),
        },
        PersistentValue::PartitionState(PartitionTransition::DrainingSplit {
            left: pk(2),
            right: pk(3),
            started_at_unix_millis: 200,
        }),
    )
    .await
    .expect("put state beside Ready header");
    txn.commit().await.expect("commit");
    let policy = retry();
    let expose = || split::expose_targets(&backend, &manifest, &key, pk(1), 400, &policy);
    assert_eq!(
        expose().await.expect_err("disagreeing header").kind(),
        ErrorKind::Corruption
    );

    let mut txn = write_txn(&backend, &manifest).await;
    txn.delete(LogicalKey::Header {
        index: index.logical_index_id(),
        tree_key: key.clone(),
        partition: pk(1),
    })
    .await
    .expect("delete header");
    txn.commit().await.expect("commit");
    assert_eq!(
        expose().await.expect_err("missing header").kind(),
        ErrorKind::Corruption
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exposure_fails_closed_on_a_torn_target_without_committing() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);

    // A Splitting leaf root whose left target carries only its State: Header
    // and Centroid are missing — a torn committed state.
    create_committed_tree(&backend, &manifest, &key).await;
    let mut txn = write_txn(&backend, &manifest).await;
    let index_id = manifest.logical_index_id();
    txn.put(
        LogicalKey::Header {
            index: index_id,
            tree_key: key.clone(),
            partition: pk(1),
        },
        PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 6, 0, PartitionState::Splitting).expect("header"),
        ),
    )
    .await
    .expect("put source header");
    txn.put(
        LogicalKey::State {
            index: index_id,
            tree_key: key.clone(),
            partition: pk(1),
        },
        PersistentValue::PartitionState(PartitionTransition::Splitting {
            left: pk(2),
            right: pk(3),
            started_at_unix_millis: 200,
        }),
    )
    .await
    .expect("put source state");
    txn.put(
        LogicalKey::State {
            index: index_id,
            tree_key: key.clone(),
            partition: pk(2),
        },
        PersistentValue::PartitionState(PartitionTransition::ReceivingSplit {
            source: pk(1),
            started_at_unix_millis: 200,
        }),
    )
    .await
    .expect("put torn target state");
    for (key_part, value) in [
        (
            LogicalKey::Header {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(3),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 0, 0, PartitionState::ReceivingSplit).expect("header"),
            ),
        ),
        (
            LogicalKey::State {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(3),
            },
            PersistentValue::PartitionState(PartitionTransition::ReceivingSplit {
                source: pk(1),
                started_at_unix_millis: 200,
            }),
        ),
        (
            LogicalKey::Centroid {
                index: index_id,
                tree_key: key.clone(),
                partition: pk(3),
            },
            PersistentValue::PartitionCentroid(PartitionCentroid::new(vec![1.0])),
        ),
    ] {
        txn.put(key_part, value).await.expect("put target");
    }
    txn.commit().await.expect("commit fixture");

    // Exposure refuses to commit against a pre-existing target: under the
    // atomic protocol a Splitting source has no installed targets, so the
    // committed right target is a torn state.
    let mut txn = write_txn(&backend, &manifest).await;
    let error = topology::expose_split_targets(
        &mut txn,
        &key,
        pk(1),
        [
            (pk(2), &PartitionCentroid::new(vec![0.0])),
            (pk(3), &PartitionCentroid::new(vec![1.0])),
        ],
        300,
    )
    .await
    .expect_err("a torn target fails closed");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    // ...and the source stays Splitting and therefore fully writable.
    assert_eq!(
        state_of(&backend, &manifest, &key, pk(1)).await,
        Some(PartitionTransition::Splitting {
            left: pk(2),
            right: pk(3),
            started_at_unix_millis: 200,
        })
    );

    runtime.shutdown().await.expect("shutdown");
}

/// Relocation rejects repeated destinations and observes uncommitted entries.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn leaf_relocation_rejects_duplicate_and_existing_destinations() {
    for existing in [false, true] {
        let backend = backend();
        let runtime = make_runtime(backend.clone());
        let index = runtime
            .create_index("index", config(1, 4))
            .await
            .expect("create");
        let manifest = read_manifest(&backend, index.logical_index_id()).await;
        let key = tree_key(1);
        let records = seed_records(&index, 1, 6).await;
        split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
            .await
            .expect("begin");
        split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
            .await
            .expect("expose");
        let mut txn = write_txn(&backend, &manifest).await;
        let ids = if existing {
            vec![rid(3)]
        } else {
            vec![rid(3), rid(3)]
        };
        let candidates = topology::read_leaf_drain_candidates(
            &mut txn,
            &key,
            &ids.iter()
                .cloned()
                .map(|id| (pk(1), id))
                .collect::<Vec<_>>(),
        )
        .await
        .expect("read candidates");
        if existing {
            // Uncommitted writes must be visible to the uniqueness check.
            txn.put(
                LogicalKey::LeafEntry {
                    index: manifest.logical_index_id(),
                    tree_key: key.clone(),
                    partition: pk(3),
                    id: rid(3),
                },
                PersistentValue::LeafEntry(
                    candidates[0].as_ref().expect("candidate").entry().clone(),
                ),
            )
            .await
            .expect("stage duplicate destination");
        }
        let moves = candidates
            .into_iter()
            .map(|entry| (entry.expect("candidate"), pk(3)))
            .collect();
        let error =
            topology::relocate_leaf_entries(&mut txn, &key, moves, topology::Movement::Split)
                .await
                .expect_err("duplicate destination");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        drop(txn);
        assert_searchable(&backend, &manifest, &key, &records).await;
        runtime.shutdown().await.expect("shutdown");
    }
}

/// Destination absence remains protected until the drain transaction commits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn leaf_relocation_conflicts_with_a_concurrent_destination_insert() {
    let backend = backend();
    let (manifest, key) = seed_over_max_root(&backend).await;
    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose");
    let mut attempt = write_txn(&backend, &manifest).await;
    let candidate = topology::read_leaf_drain_candidates(&mut attempt, &key, &[(pk(1), rid(3))])
        .await
        .expect("read candidate")
        .pop()
        .expect("slot")
        .expect("candidate");
    let entry = candidate.entry().clone();
    topology::relocate_leaf_entries(
        &mut attempt,
        &key,
        vec![(candidate, pk(3))],
        topology::Movement::Split,
    )
    .await
    .expect("relocate");
    let mut concurrent = write_txn(&backend, &manifest).await;
    concurrent
        .put(
            LogicalKey::LeafEntry {
                index: manifest.logical_index_id(),
                tree_key: key,
                partition: pk(3),
                id: rid(3),
            },
            PersistentValue::LeafEntry(entry),
        )
        .await
        .expect("insert destination");
    concurrent.commit().await.expect("commit concurrent insert");
    assert_eq!(
        attempt
            .commit()
            .await
            .expect_err("destination conflict")
            .kind(),
        ErrorKind::RetryableAbort
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn independent_capacities_govern_online_leaf_and_internal_splits() {
    for (leaf_min, leaf_max, internal_min, internal_max) in [(2, 4, 1, 2), (1, 2, 2, 8)] {
        let backend = backend();
        let runtime = make_runtime(backend.clone());
        let index = runtime
            .create_index(
                "capacity",
                config(leaf_min, leaf_max)
                    .with_internal_partition_entries(internal_min, internal_max)
                    .unwrap(),
            )
            .await
            .unwrap();
        let manifest = read_manifest(&backend, index.logical_index_id()).await;
        let key = tree_key(1);
        let records = seed_records(&index, 1, 48).await;
        for pass in 0..100 {
            let mut split_any = false;
            for partition in all_partitions(&backend, &manifest, &key).await {
                let header = header_of(&backend, &manifest, &key, partition)
                    .await
                    .unwrap();
                if header.entry_count() > index.config().max_partition_entries(header.level()) {
                    let outcomes =
                        drive_split_to_completion(&backend, &manifest, &key, partition).await;
                    assert!(matches!(outcomes.last(), Some(Advance::Completed { .. })));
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
                split::advance(&backend, &manifest, &key, partition, 20_000, &retry())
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
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("zero-conflict", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let mut records = seed_records(&index, 1, 6).await;

    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose");

    // Open a drain transaction moving record 0 from pk(1) to pk(2).
    let mut drain_txn = write_txn(&backend, &manifest).await;
    let candidate = topology::read_leaf_drain_candidates(&mut drain_txn, &key, &[(pk(1), rid(0))])
        .await
        .expect("read candidate")
        .pop()
        .expect("slot")
        .expect("candidate");
    let sample_entry = candidate.entry().clone();
    let sample_vec = candidate.record().vector().to_vec();
    topology::relocate_leaf_entries(
        &mut drain_txn,
        &key,
        vec![(candidate, pk(2))],
        topology::Movement::Split,
    )
    .await
    .expect("relocate");

    // While drain_txn is still open, execute and commit a foreground insert
    // directly into the same ReceivingSplit target pk(2).
    let new_id = rid(99);
    let new_vec = sample_vec;
    let new_fields = vec![ktann::api::Value::I64(1), ktann::api::Value::I64(99)];
    let new_record = ktann::storage::values::VectorRecord::new(
        new_id.clone(),
        new_vec.clone(),
        new_fields.clone(),
    );
    let new_entry = LeafEntry::new(
        new_id.clone(),
        vec![ktann::api::Value::I64(99)],
        sample_entry.rabitq().clone(),
    );
    let target_loc = ktann::storage::values::RecordLocation::new(key.clone(), pk(2));
    {
        let mut fg_txn = write_txn(&backend, &manifest).await;
        let mut deferred = fg_txn.mutations();
        ktann::storage::membership::insert_record(
            &mut fg_txn,
            &mut deferred,
            &new_record,
            None,
            &target_loc,
            &new_entry,
        )
        .await
        .expect("stage foreground insert");
        fg_txn.apply(deferred).await.expect("apply foreground");
        fg_txn.commit().await.expect("foreground insert commits");
    }

    // The concurrent drain transaction must ALSO commit without RetryableAbort!
    drain_txn
        .commit()
        .await
        .expect("drain commits without conflicting on target Header/Synopsis");

    records.push((new_id, new_vec[0]));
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
    let report = index
        .verify(ktann::api::VerifyOptions::default())
        .await
        .expect("verify");
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );

    drive_split_to_completion(&backend, &manifest, &key, pk(1)).await;
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

/// Deleting or cross-leaf replacing a drained record from a `ReceivingSplit`
/// leaf whose primary `Header.entry_count == 0` falls through to `DrainHeader`
/// and preserves exact membership through split completion.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreground_delete_and_cross_leaf_replace_fall_through_to_drain_header() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("drain-delete", config(1, 4))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let mut records = seed_records(&index, 1, 6).await;

    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry())
        .await
        .expect("expose");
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

    let report = index
        .verify(ktann::api::VerifyOptions::default())
        .await
        .expect("verify mid-drain");
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );

    split::complete_split(&backend, &manifest, &key, pk(1), 1_300, &retry())
        .await
        .expect("complete");
    assert_searchable(&backend, &manifest, &key, &records).await;
    let final_report = index
        .verify(ktann::api::VerifyOptions::default())
        .await
        .expect("verify post-complete");
    assert!(
        final_report.complete && final_report.issues.is_empty(),
        "{:?}",
        final_report.issues
    );
    runtime.shutdown().await.expect("shutdown");
}

/// Exposure and leaf relocation batch their absence checks and writes rather
/// than issuing per-entry point inserts or puts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_exposure_and_leaf_relocation_bound_backend_calls() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("batched-ops", config(1, 8))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    seed_records(&index, 1, 10).await;

    split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry())
        .await
        .expect("begin");
    let trained = train_split_centroids(read_txn(&backend, &manifest).await, &key, pk(1))
        .await
        .expect("train");

    backend.reset_operation_counts();
    {
        let mut txn = write_txn(&backend, &manifest).await;
        let outcome = topology::expose_split_targets(
            &mut txn,
            &key,
            pk(1),
            [(pk(2), trained.left()), (pk(3), trained.right())],
            1_100,
        )
        .await
        .expect("expose");
        assert_eq!(outcome, topology::SplitExposure::Exposed);
        txn.commit().await.expect("commit expose");
    }
    let expose_counts = backend.operation_counts();
    assert_eq!(expose_counts.insert, 0, "no per-key inserts");
    assert_eq!(expose_counts.put, 0, "no per-key puts");
    assert_eq!(expose_counts.delete, 0, "no per-key deletes");
    assert_eq!(expose_counts.batch_mutate, 1, "one batched mutation apply");

    backend.reset_operation_counts();
    {
        let mut txn = write_txn(&backend, &manifest).await;
        let ids: Vec<_> = (0..8_u8).map(|n| (pk(1), rid(n))).collect();
        let candidates = topology::read_leaf_drain_candidates(&mut txn, &key, &ids)
            .await
            .expect("read candidates");
        let moves = candidates
            .into_iter()
            .enumerate()
            .map(|(i, entry)| {
                (
                    entry.expect("candidate"),
                    if i % 2 == 0 { pk(2) } else { pk(3) },
                )
            })
            .collect();
        let moved =
            topology::relocate_leaf_entries(&mut txn, &key, moves, topology::Movement::Split)
                .await
                .expect("relocate");
        assert_eq!(moved, 8);
        txn.commit().await.expect("commit relocate");
    }
    let relocate_counts = backend.operation_counts();
    assert_eq!(relocate_counts.insert, 0, "no per-entry inserts");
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
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("multi-target-child-reloc", config(1, 8))
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let key = tree_key(1);
    let index_id = manifest.logical_index_id();

    let source = pk(10);
    let targets = [pk(20), pk(30), pk(40)];
    let moved_children: Vec<(ChildEntry, PartitionKey)> = [
        (pk(101), targets[2]),
        (pk(102), targets[0]),
        (pk(103), targets[1]),
        (pk(104), targets[0]),
        (pk(105), targets[2]),
        (pk(106), targets[0]),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (child, target))| (ChildEntry::new(child, vec![i as f32]), target))
    .collect();

    {
        let mut txn = write_txn(&backend, &manifest).await;
        txn.put(
            LogicalKey::Header {
                index: index_id,
                tree_key: key.clone(),
                partition: source,
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(2, 6, 10, PartitionState::Merging).expect("source header"),
            ),
        )
        .await
        .expect("put source header");
        for (idx, &target) in targets.iter().enumerate() {
            txn.put(
                LogicalKey::Header {
                    index: index_id,
                    tree_key: key.clone(),
                    partition: target,
                },
                PersistentValue::PartitionHeader(
                    PartitionHeader::new(
                        2,
                        (idx + 1) as u32,
                        (idx + 1) as u64,
                        PartitionState::Ready,
                    )
                    .expect("target header"),
                ),
            )
            .await
            .expect("put target header");
        }
        for (entry, _) in &moved_children {
            txn.put(
                LogicalKey::ChildEntry {
                    index: index_id,
                    tree_key: key.clone(),
                    partition: source,
                    child: entry.child(),
                },
                PersistentValue::ChildEntry(entry.clone()),
            )
            .await
            .expect("put source child");
        }
        txn.commit().await.expect("commit setup");
    }

    {
        let mut txn = write_txn(&backend, &manifest).await;
        let moved = topology::relocate_child_entries(
            &mut txn,
            &key,
            source,
            moved_children.clone(),
            topology::Movement::Merge,
        )
        .await
        .expect("relocate child entries");
        assert_eq!(moved, 6);
        txn.commit().await.expect("commit relocate");
    }

    let source_header = header_of(&backend, &manifest, &key, source)
        .await
        .expect("source header");
    assert_eq!(source_header.entry_count(), 0);
    assert_eq!(source_header.cache_epoch(), 16);
    assert!(
        scan_child_entries(&backend, &manifest, &key, source)
            .await
            .is_empty()
    );

    // Expected counts/epochs: target 20 (+3), target 30 (+1), target 40 (+2).
    let expected = [
        (targets[0], 4_u32, 4_u64, vec![pk(102), pk(104), pk(106)]),
        (targets[1], 3_u32, 3_u64, vec![pk(103)]),
        (targets[2], 5_u32, 5_u64, vec![pk(101), pk(105)]),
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
            .map(|c| c.child())
            .collect();
        assert_eq!(actual, expected_children);
    }

    drop(index);
    runtime.shutdown().await.expect("shutdown");
}
