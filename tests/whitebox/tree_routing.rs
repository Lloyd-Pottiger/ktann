//! Initial tree routing and empty-root growth contract tests.

use std::sync::{Arc, Mutex};

use bytes::Bytes;
use ktann::api::{DataType, ErrorKind, PartitionKey, Result, TreeId};
use ktann::maintenance::routing::{
    route_leaf, route_leaf_for_write, route_leaf_for_write_with_beam,
};
use ktann::storage::backend::{
    Backend, CommitStart, Mutation as BackendMutation, ReadOps, ReadTxn, ScanLimits, ScanPage,
    WriteTxn,
};
use ktann::storage::keys::{self, KeyRange, LogicalKey, TreeKey};
use ktann::storage::values::{
    ChildEntry, IndexManifest, PartitionHeader, PartitionTransition, PersistentValue, StoredHeader,
    TreeManifest,
};
use ktann::storage::{ReadLogicalTxn, WriteLogicalTxn, tree_manifest};

use crate::support::MemoryBackend;
use crate::support::builders::{
    complete_leaf_counters, create_committed_tree, id, manifest, pk, put_seed, read_txn,
    seed_key_allocator, tree_id_of, tree_key, write_txn,
};
use crate::support::topology_probe::header_of;

fn header_key_at(tree_id: TreeId, partition: PartitionKey) -> LogicalKey {
    LogicalKey::Header {
        index: id(7),
        tree_id,
        partition,
    }
}

fn edge_key_at(tree_id: TreeId, parent: PartitionKey, child: PartitionKey) -> LogicalKey {
    LogicalKey::ChildEntry {
        index: id(7),
        tree_id,
        partition: parent,
        child,
    }
}

fn header(partition: PartitionKey, level: u32, count: u32) -> PersistentValue {
    header_with(partition, level, count, PartitionTransition::Ready)
}

fn header_with(
    partition: PartitionKey,
    level: u32,
    count: u32,
    transition: PartitionTransition,
) -> PersistentValue {
    let parent_hint = (partition != pk(1)).then_some(pk(1));
    PersistentValue::PartitionHeader(StoredHeader::from(
        PartitionHeader::new(level, count, 0, parent_hint, transition).expect("header"),
    ))
}

fn edge(centroid: f32) -> PersistentValue {
    PersistentValue::ChildEntry(ChildEntry::new(vec![centroid]))
}

/// Commits one hand-built topology. Tests install grown shapes directly; the
/// Header entry counts must be exact because routing proves every scanned
/// Child Entry set against them.
async fn write_topology(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    mut values: Vec<(LogicalKey, PersistentValue)>,
) {
    crate::support::topology_probe::populate_internal_digests(&mut values);
    complete_leaf_counters(&mut values);
    let mut txn = write_txn(backend, manifest).await;
    for (key, value) in values {
        put_seed(&mut txn, key, value).await;
    }
    txn.commit().await.expect("commit topology");
}

/// Seeds the grown root shape: root PK 1 at level 2 with leaf children PK 2
/// (centroid 0.0) and PK 3 (centroid 10.0).
async fn seed_grown_root(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> TreeId {
    let tid = create_committed_tree(backend, manifest, key).await;
    write_topology(
        backend,
        manifest,
        vec![
            (header_key_at(tid, pk(1)), header(pk(1), 2, 2)),
            (header_key_at(tid, pk(2)), header(pk(2), 1, 0)),
            (header_key_at(tid, pk(3)), header(pk(3), 1, 0)),
            (edge_key_at(tid, pk(1), pk(2)), edge(0.0)),
            (edge_key_at(tid, pk(1), pk(3)), edge(10.0)),
        ],
    )
    .await;
    tid
}

/// Replaces the grown root shape with the result of a root split: the root
/// rises to level 3 and both leaf edges move under two new level-2 internal
/// parents, PK 4 (centroid 1.0) and PK 6 (centroid 10.0), keeping every
/// internal fanout at exactly two and every descent exactly one level.
async fn move_edge_under_new_parent(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tid: TreeId,
) {
    let mut txn = write_txn(backend, manifest).await;
    txn.delete(edge_key_at(tid, pk(1), pk(2)))
        .await
        .expect("delete moved edge");
    txn.delete(edge_key_at(tid, pk(1), pk(3)))
        .await
        .expect("delete sibling edge");
    let mut entries = vec![
        (header_key_at(tid, pk(1)), header(pk(1), 3, 2)),
        (header_key_at(tid, pk(4)), header(pk(4), 2, 2)),
        (header_key_at(tid, pk(6)), header(pk(6), 2, 2)),
        (header_key_at(tid, pk(5)), header(pk(5), 1, 0)),
        (header_key_at(tid, pk(7)), header(pk(7), 1, 0)),
        (edge_key_at(tid, pk(1), pk(4)), edge(1.0)),
        (edge_key_at(tid, pk(1), pk(6)), edge(10.0)),
        (edge_key_at(tid, pk(4), pk(2)), edge(0.0)),
        (edge_key_at(tid, pk(4), pk(5)), edge(2.0)),
        (edge_key_at(tid, pk(6), pk(3)), edge(10.0)),
        (edge_key_at(tid, pk(6), pk(7)), edge(12.0)),
    ];
    crate::support::topology_probe::populate_internal_digests(&mut entries);
    complete_leaf_counters(&mut entries);
    for (key, value) in entries {
        put_seed(&mut txn, key, value).await;
    }
    txn.commit().await.expect("commit move");
}

#[tokio::test]
async fn absent_tree_routes_to_none_for_reads() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);

    let route = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect("route");
    assert_eq!(route, None);
}

#[tokio::test]
async fn first_insert_creates_the_tree_and_routes_to_the_empty_root() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    let route = {
        let mut txn = write_txn(&backend, &manifest).await;
        let route = route_leaf_for_write(&mut txn, &key, &[1.0])
            .await
            .expect("write route");
        txn.commit().await.expect("commit");
        route
    };
    assert_eq!(route.leaf(), pk(1));
    assert_eq!(
        header_of(&backend, &manifest, &key, route.leaf())
            .await
            .expect("header"),
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("header")
    );

    // The committed empty root is immediately routable for reads.
    let route_after = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[9.0])
        .await
        .expect("read route");
    assert_eq!(route_after, Some(route));

    let directory =
        tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &key)
            .await
            .expect("read manifest")
            .expect("tree exists");
    assert_eq!(directory.root(), pk(1));
}

#[tokio::test]
async fn invalid_vectors_are_rejected_before_the_tree_is_created() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);

    for beam in [1, 4] {
        for vector in [&[1.0, 2.0][..], &[f32::NAN], &[f32::INFINITY]] {
            let mut txn = write_txn(&backend, &manifest).await;
            let error = route_leaf_for_write_with_beam(&mut txn, &key, vector, beam)
                .await
                .expect_err("invalid routing vector");
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
            txn.rollback().await;
        }
    }

    // Validation precedes storage work, so no tree exists afterwards either.
    let route = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect("route");
    assert_eq!(route, None);
}

#[tokio::test]
async fn concurrent_first_inserts_install_one_tree_and_reroute() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    let mut first = write_txn(&backend, &manifest).await;
    let mut second = write_txn(&backend, &manifest).await;
    let first_route = route_leaf_for_write(&mut first, &key, &[1.0])
        .await
        .expect("first route");
    let second_route = route_leaf_for_write(&mut second, &key, &[1.0])
        .await
        .expect("second route");
    assert_eq!(first_route, second_route);

    first.commit().await.expect("first creation commits");
    let error = second
        .commit()
        .await
        .expect_err("racing creation conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // The retried attempt observes the winner's tree and routes to the same
    // empty root without installing anything.
    let mut retry = write_txn(&backend, &manifest).await;
    let retried = route_leaf_for_write(&mut retry, &key, &[1.0])
        .await
        .expect("retried route");
    retry.commit().await.expect("retry commits");
    assert_eq!(retried, first_route);
}

#[tokio::test]
async fn grown_root_routes_to_the_nearest_child_and_breaks_ties() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    seed_grown_root(&backend, &manifest, &key).await;

    let cases = [
        (1.0_f32, pk(2)),
        (9.0, pk(3)),
        // An exact distance tie resolves to the smaller Partition Key.
        (5.0, pk(2)),
    ];
    for (query, expected_leaf) in cases {
        let route = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[query])
            .await
            .expect("route")
            .expect("tree exists");
        assert_eq!(route.leaf(), expected_leaf, "query {query}");
        assert_eq!(
            header_of(&backend, &manifest, &key, route.leaf())
                .await
                .expect("header")
                .level(),
            1
        );
    }

    // The write path agrees with the read path on the same topology.
    let mut txn = write_txn(&backend, &manifest).await;
    let route = route_leaf_for_write(&mut txn, &key, &[9.0])
        .await
        .expect("write route");
    assert_eq!(route.leaf(), pk(3));
    txn.rollback().await;
}

#[tokio::test]
async fn write_beam_keeps_a_second_internal_path_in_play() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(tid, pk(1)), header(pk(1), 3, 2)),
            (header_key_at(tid, pk(4)), header(pk(4), 2, 2)),
            (header_key_at(tid, pk(6)), header(pk(6), 2, 2)),
            (header_key_at(tid, pk(2)), header(pk(2), 1, 0)),
            (header_key_at(tid, pk(3)), header(pk(3), 1, 0)),
            (header_key_at(tid, pk(7)), header(pk(7), 1, 0)),
            (header_key_at(tid, pk(8)), header(pk(8), 1, 0)),
            (edge_key_at(tid, pk(1), pk(4)), edge(0.0)),
            (edge_key_at(tid, pk(1), pk(6)), edge(100.0)),
            (edge_key_at(tid, pk(4), pk(2)), edge(0.0)),
            (edge_key_at(tid, pk(4), pk(3)), edge(100.0)),
            (edge_key_at(tid, pk(6), pk(7)), edge(10.0)),
            (edge_key_at(tid, pk(6), pk(8)), edge(11.0)),
        ],
    )
    .await;

    // Top-1 greedily follows the centroid-0 branch and cannot see the leaf at
    // centroid 10 under the other root child.
    let mut greedy = write_txn(&backend, &manifest).await;
    let greedy_route = route_leaf_for_write(&mut greedy, &key, &[9.0])
        .await
        .expect("greedy write route");
    assert_eq!(greedy_route.leaf(), pk(2));
    greedy.rollback().await;

    // A wider write beam retains both root branches and chooses the genuinely
    // nearer terminal leaf.
    let mut beam = write_txn(&backend, &manifest).await;
    let beam_route = route_leaf_for_write_with_beam(&mut beam, &key, &[9.0], 4)
        .await
        .expect("beam write route");
    assert_eq!(beam_route.leaf(), pk(7));
    beam.rollback().await;
}

#[tokio::test]
async fn write_beam_is_global_across_parents_at_each_level() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;

    let mut values = vec![
        (header_key_at(tid, pk(1)), header(pk(1), 4, 3)),
        (header_key_at(tid, pk(2)), header(pk(2), 3, 4)),
        (header_key_at(tid, pk(3)), header(pk(3), 3, 4)),
        (header_key_at(tid, pk(4)), header(pk(4), 3, 1)),
        (edge_key_at(tid, pk(1), pk(2)), edge(0.0)),
        (edge_key_at(tid, pk(1), pk(3)), edge(100.0)),
        (edge_key_at(tid, pk(1), pk(4)), edge(200.0)),
    ];
    for (parent, children, leaf_start, centroid) in [
        (pk(2), [pk(10), pk(11), pk(12), pk(13)], 30_u64, 9.0_f32),
        (pk(3), [pk(20), pk(21), pk(22), pk(23)], 34_u64, 20.0_f32),
    ] {
        for (offset, child) in children.into_iter().enumerate() {
            values.push((header_key_at(tid, child), header(child, 2, 1)));
            values.push((
                edge_key_at(tid, parent, child),
                edge(if parent == pk(2) {
                    100.0 + offset as f32
                } else {
                    offset as f32
                }),
            ));
            let leaf = pk(leaf_start + offset as u64);
            values.push((header_key_at(tid, leaf), header(leaf, 1, 0)));
            values.push((edge_key_at(tid, child, leaf), edge(centroid)));
        }
    }
    // Third root branch hides an exact-match leaf behind a capped-out L3 parent.
    values.extend([
        (header_key_at(tid, pk(29)), header(pk(29), 2, 1)),
        (edge_key_at(tid, pk(4), pk(29)), edge(9.0)),
        (header_key_at(tid, pk(39)), header(pk(39), 1, 0)),
        (edge_key_at(tid, pk(29), pk(39)), edge(9.0)),
    ]);
    write_topology(&backend, &manifest, values).await;

    // Top-1 follows the root's nearest branch and reaches the leaf at 9.
    let mut greedy = write_txn(&backend, &manifest).await;
    let greedy_route = route_leaf_for_write(&mut greedy, &key, &[9.0])
        .await
        .expect("greedy write route");
    assert_eq!(greedy_route.leaf(), pk(30));
    greedy.rollback().await;

    // At write beam 8 (and 64), upper levels stay capped at 2: the root retains
    // only pk(2) and pk(3) (never loading pk(4)), and level 2 keeps the 2
    // nearest children globally — pk(22) and pk(23) from pk(3) — reaching pk(36).
    for beam_size in [8_u32, 64] {
        let mut beam = write_txn(&backend, &manifest).await;
        let beam_route = route_leaf_for_write_with_beam(&mut beam, &key, &[9.0], beam_size)
            .await
            .expect("beam write route");
        assert_eq!(beam_route.leaf(), pk(36), "write_beam_size={beam_size}");
        beam.rollback().await;
    }
}

/// Overlapping split-family hops deduplicate members per body so the write
/// beam explores distinct child branches rather than repeating one split
/// family's children inside the beam.
#[tokio::test]
async fn split_family_distance_reuse_explores_distinct_beam_candidates() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    let mut values = vec![
        (header_key_at(tid, pk(1)), header(pk(1), 4, 3)),
        (edge_key_at(tid, pk(1), pk(2)), edge(0.0)),
        (edge_key_at(tid, pk(1), pk(3)), edge(1.0)),
        (edge_key_at(tid, pk(1), pk(8)), edge(2.0)),
    ];
    for (partition, count, state) in [
        (
            2,
            2,
            PartitionTransition::DrainingSplit {
                left: pk(3),
                right: pk(8),
            },
        ),
        (3, 1, PartitionTransition::ReceivingSplit { source: pk(2) }),
        (8, 0, PartitionTransition::ReceivingSplit { source: pk(2) }),
    ] {
        values.push((
            header_key_at(tid, pk(partition)),
            header_with(pk(partition), 3, count, state),
        ));
    }
    for (parent, child, leaf, centroid, leaf_centroid) in [
        (2, 4, 10, 0.0, 100.0),
        (2, 5, 11, 5.0, 101.0),
        (3, 6, 12, 1.0, 0.0),
    ] {
        values.extend([
            (edge_key_at(tid, pk(parent), pk(child)), edge(centroid)),
            (header_key_at(tid, pk(child)), header(pk(child), 2, 1)),
            (edge_key_at(tid, pk(child), pk(leaf)), edge(leaf_centroid)),
            (header_key_at(tid, pk(leaf)), header(pk(leaf), 1, 0)),
        ]);
    }
    write_topology(&backend, &manifest, values).await;

    // The root beam retains source 2 and target 3. Both resolve the same split
    // family, and deduplicating members per body admits distinct children
    // [4, 6] into the size-2 level-2 beam (instead of repeating child 4 twice),
    // finding the nearer leaf 12 under parent 6.
    let mut txn = write_txn(&backend, &manifest).await;
    let route = route_leaf_for_write_with_beam(&mut txn, &key, &[0.0], 8)
        .await
        .expect("route through overlapping split family");
    assert_eq!(route.leaf(), pk(12));
    txn.rollback().await;
}

#[tokio::test]
async fn write_beam_rejects_duplicate_incoming_child_references() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(tid, pk(1)), header(pk(1), 3, 2)),
            (header_key_at(tid, pk(2)), header(pk(2), 2, 1)),
            (header_key_at(tid, pk(3)), header(pk(3), 2, 1)),
            (header_key_at(tid, pk(4)), header(pk(4), 1, 0)),
            (edge_key_at(tid, pk(1), pk(2)), edge(0.0)),
            (edge_key_at(tid, pk(1), pk(3)), edge(10.0)),
            (edge_key_at(tid, pk(2), pk(4)), edge(0.0)),
            (edge_key_at(tid, pk(3), pk(4)), edge(10.0)),
        ],
    )
    .await;

    let mut txn = write_txn(&backend, &manifest).await;
    let error = route_leaf_for_write_with_beam(&mut txn, &key, &[5.0], 8)
        .await
        .expect_err("duplicate child reference must fail closed");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;
}

#[tokio::test]
async fn descent_decrements_levels_through_ordinary_internal_partitions() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(tid, pk(1)), header(pk(1), 3, 2)),
            (header_key_at(tid, pk(2)), header(pk(2), 2, 2)),
            (header_key_at(tid, pk(3)), header(pk(3), 2, 2)),
            (header_key_at(tid, pk(4)), header(pk(4), 1, 0)),
            (header_key_at(tid, pk(5)), header(pk(5), 1, 0)),
            (header_key_at(tid, pk(6)), header(pk(6), 1, 0)),
            (header_key_at(tid, pk(7)), header(pk(7), 1, 0)),
            (edge_key_at(tid, pk(1), pk(2)), edge(0.0)),
            (edge_key_at(tid, pk(1), pk(3)), edge(10.0)),
            (edge_key_at(tid, pk(2), pk(4)), edge(0.0)),
            (edge_key_at(tid, pk(2), pk(5)), edge(4.0)),
            (edge_key_at(tid, pk(3), pk(6)), edge(8.0)),
            (edge_key_at(tid, pk(3), pk(7)), edge(12.0)),
        ],
    )
    .await;

    let route = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[3.5])
        .await
        .expect("route")
        .expect("tree exists");
    assert_eq!(route.leaf(), pk(5));

    let route = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[11.0])
        .await
        .expect("route")
        .expect("tree exists");
    assert_eq!(route.leaf(), pk(7));
}

#[tokio::test]
async fn a_concurrent_edge_move_does_not_abort_a_routed_write() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = seed_grown_root(&backend, &manifest, &key).await;

    // One attempt routes and update-protects only the leaf Header.
    let mut attempt = write_txn(&backend, &manifest).await;
    let route = route_leaf_for_write(&mut attempt, &key, &[1.0])
        .await
        .expect("write route");
    assert_eq!(route.leaf(), pk(2));

    // An ancestor split moves the leaf's incoming edge under a new parent
    // without touching the leaf, which stays reachable.
    move_edge_under_new_parent(&backend, &manifest, tid).await;
    attempt.commit().await.expect("edge move does not conflict");

    let fresh = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect("route")
        .expect("tree exists");
    assert_eq!(fresh.leaf(), pk(2));
}

#[tokio::test]
async fn a_concurrent_leaf_header_change_conflicts() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = seed_grown_root(&backend, &manifest, &key).await;

    let mut attempt = write_txn(&backend, &manifest).await;
    route_leaf_for_write(&mut attempt, &key, &[1.0])
        .await
        .expect("write route");

    // A concurrent topology transition rewrites the routed leaf's structure.
    // (Membership changes only add to its Leaf Counter and never conflict.)
    let mut concurrent = write_txn(&backend, &manifest).await;
    concurrent
        .put(
            header_key_at(tid, pk(2)),
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(1, 1, 1, Some(pk(1)), PartitionTransition::Ready)
                    .expect("header"),
            )),
        )
        .await
        .expect("put header");
    concurrent.commit().await.expect("concurrent commits");

    let error = attempt.commit().await.expect_err("header change conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);
}

#[tokio::test]
async fn a_missing_root_header_is_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    {
        let mut txn = write_txn(&backend, &manifest).await;
        route_leaf_for_write(&mut txn, &key, &[1.0])
            .await
            .expect("create");
        txn.commit().await.expect("commit");
    }

    // Remove the root Header through the raw seam.
    let tid = tree_id_of(&backend, &manifest, &key).await;
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.delete(Bytes::from(keys::header_key(id(7), tid, pk(1))))
        .await
        .expect("raw delete");
    raw.commit().await.expect("commit");

    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect_err("missing root header");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn a_child_at_the_wrong_level_is_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(tid, pk(1)), header(pk(1), 2, 2)),
            // A level-2 child of a level-2 root is not a leaf and cannot be
            // descended into; the exact one-level step is violated.
            (header_key_at(tid, pk(2)), header(pk(2), 2, 0)),
            (header_key_at(tid, pk(3)), header(pk(3), 1, 0)),
            (edge_key_at(tid, pk(1), pk(2)), edge(0.0)),
            (edge_key_at(tid, pk(1), pk(3)), edge(10.0)),
        ],
    )
    .await;

    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect_err("wrong child level");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn a_self_loop_is_corruption_instead_of_a_cycle() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(tid, pk(1)), header(pk(1), 2, 2)),
            (header_key_at(tid, pk(2)), header(pk(2), 1, 0)),
            // The root references itself; descending would revisit PK 1.
            (edge_key_at(tid, pk(1), pk(1)), edge(0.0)),
            (edge_key_at(tid, pk(1), pk(2)), edge(10.0)),
        ],
    )
    .await;

    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect_err("self loop");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn an_internal_partition_must_match_its_exact_header_count() {
    let backend = MemoryBackend::new();
    let manifest = manifest();

    // One child with an exact count of one: legal for a stable internal
    // partition (an unbalanced drain can leave a single-child target).
    let one_child = tree_key(1);
    let one_tid = create_committed_tree(&backend, &manifest, &one_child).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(one_tid, pk(1)), header(pk(1), 2, 1)),
            (header_key_at(one_tid, pk(2)), header(pk(2), 1, 0)),
            (edge_key_at(one_tid, pk(1), pk(2)), edge(0.0)),
        ],
    )
    .await;
    let route = route_leaf(&mut read_txn(&backend, &manifest).await, &one_child, &[1.0])
        .await
        .expect("one exact child routes")
        .expect("tree exists");
    assert_eq!(route.leaf(), pk(2));

    // More entries than the exact count: the bounded scan disproves the
    // Header.
    let too_many = tree_key(2);
    let many_tid = create_committed_tree(&backend, &manifest, &too_many).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(many_tid, pk(1)), header(pk(1), 2, 2)),
            (header_key_at(many_tid, pk(2)), header(pk(2), 1, 0)),
            (header_key_at(many_tid, pk(3)), header(pk(3), 1, 0)),
            (header_key_at(many_tid, pk(4)), header(pk(4), 1, 0)),
            (edge_key_at(many_tid, pk(1), pk(2)), edge(0.0)),
            (edge_key_at(many_tid, pk(1), pk(3)), edge(5.0)),
            (edge_key_at(many_tid, pk(1), pk(4)), edge(10.0)),
        ],
    )
    .await;
    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &too_many, &[1.0])
        .await
        .expect_err("more entries than the exact count");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    // Fewer entries than the exact count, and an empty stable internal
    // partition, are both Corruption.
    let too_few = tree_key(3);
    let few_tid = create_committed_tree(&backend, &manifest, &too_few).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(few_tid, pk(1)), header(pk(1), 2, 2)),
            (header_key_at(few_tid, pk(2)), header(pk(2), 1, 0)),
            (edge_key_at(few_tid, pk(1), pk(2)), edge(0.0)),
        ],
    )
    .await;
    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &too_few, &[1.0])
        .await
        .expect_err("fewer entries than the exact count");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn a_merging_root_is_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    {
        let mut txn = write_txn(&backend, &manifest).await;
        route_leaf_for_write(&mut txn, &key, &[1.0])
            .await
            .expect("create");
        txn.commit().await.expect("commit");
    }
    // The root cannot enter Merging; only non-root partitions can merge.
    // Inject the corrupt root Header via raw bytes because typed encode_for_key
    // rejects illegal root transitions fail-closed; routing must reject it too.
    let encoded = ktann::storage::values::ValueCodec::for_index(&manifest)
        .encode(&header_with(pk(1), 1, 0, PartitionTransition::Merging))
        .expect("encode merging root");
    let tid = tree_id_of(&backend, &manifest, &key).await;
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(manifest.logical_index_id(), tid, pk(1))),
        Bytes::from(encoded),
    )
    .await
    .expect("put merging root");
    raw.commit().await.expect("commit merging root");

    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect_err("a root cannot merge");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

type KeyLog = Arc<Mutex<Vec<Bytes>>>;

/// A transparent transaction wrapper that records every point/batch read and
/// update-protected read so routing tests can assert exact key-access and
/// conflict-isolation contracts.
struct RecordingTxn<T> {
    inner: T,
    read_keys: KeyLog,
    locked_keys: KeyLog,
}

impl<T> RecordingTxn<T> {
    fn new(inner: T) -> (Self, KeyLog, KeyLog) {
        let read_keys = Arc::new(Mutex::new(Vec::new()));
        let locked_keys = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                inner,
                read_keys: Arc::clone(&read_keys),
                locked_keys: Arc::clone(&locked_keys),
            },
            read_keys,
            locked_keys,
        )
    }
}

fn decoded_keys(log: &KeyLog) -> Vec<LogicalKey> {
    log.lock()
        .expect("read log lock")
        .iter()
        .map(|raw| keys::decode_key(&[DataType::I64], raw).expect("canonical key"))
        .collect()
}

impl<T: ReadOps> ReadOps for RecordingTxn<T> {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.read_keys
            .lock()
            .expect("read log lock")
            .push(key.clone());
        self.inner.get(key).await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.read_keys
            .lock()
            .expect("read log lock")
            .extend(keys.iter().cloned());
        self.inner.batch_get(keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.inner.scan(range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        self.inner.batch_scan(ranges, limits).await
    }
}

impl<T: ReadTxn> ReadTxn for RecordingTxn<T> {}

impl<T: WriteTxn> WriteTxn for RecordingTxn<T> {
    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        self.locked_keys
            .lock()
            .expect("locked log lock")
            .extend(keys.iter().cloned());
        self.inner.protect(keys)
    }

    async fn get_for_update(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.read_keys
            .lock()
            .expect("read log lock")
            .push(key.clone());
        self.locked_keys
            .lock()
            .expect("locked log lock")
            .push(key.clone());
        self.inner.get_for_update(key).await
    }

    async fn batch_get_for_update(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.read_keys
            .lock()
            .expect("read log lock")
            .extend(keys.iter().cloned());
        self.locked_keys
            .lock()
            .expect("locked log lock")
            .extend(keys.iter().cloned());
        self.inner.batch_get_for_update(keys).await
    }

    async fn put(&mut self, key: Bytes, value: Bytes) -> Result<()> {
        self.inner.put(key, value).await
    }

    async fn delete(&mut self, key: Bytes) -> Result<()> {
        self.inner.delete(key).await
    }

    async fn batch_mutate(&mut self, mutations: Vec<BackendMutation>) -> Result<()> {
        self.inner.batch_mutate(mutations).await
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        self.inner.clear_range(range).await
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        self.inner.commit_with(start).await
    }

    async fn rollback(self) {
        self.inner.rollback().await;
    }
}

#[tokio::test]
async fn steady_state_ready_routing_reads_only_headers_and_edges() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(tid, pk(1)), header(pk(1), 3, 2)),
            (header_key_at(tid, pk(2)), header(pk(2), 2, 2)),
            (header_key_at(tid, pk(3)), header(pk(3), 2, 2)),
            (header_key_at(tid, pk(4)), header(pk(4), 1, 0)),
            (header_key_at(tid, pk(5)), header(pk(5), 1, 0)),
            (header_key_at(tid, pk(6)), header(pk(6), 1, 0)),
            (header_key_at(tid, pk(7)), header(pk(7), 1, 0)),
            (edge_key_at(tid, pk(1), pk(2)), edge(0.0)),
            (edge_key_at(tid, pk(1), pk(3)), edge(10.0)),
            (edge_key_at(tid, pk(2), pk(4)), edge(0.0)),
            (edge_key_at(tid, pk(2), pk(5)), edge(4.0)),
            (edge_key_at(tid, pk(3), pk(6)), edge(8.0)),
            (edge_key_at(tid, pk(3), pk(7)), edge(12.0)),
        ],
    )
    .await;

    // Single-vector read descent through Ready partitions reads only single-key
    // Headers and TreeManifest.
    let (raw_read, read_log, _) =
        RecordingTxn::new(backend.begin_read().await.expect("begin read"));
    let mut rtxn = ReadLogicalTxn::for_index(raw_read, &manifest);
    let route = route_leaf(&mut rtxn, &key, &[3.5])
        .await
        .expect("route")
        .expect("tree exists");
    assert_eq!(route.leaf(), pk(5));
    let read_keys = decoded_keys(&read_log);
    assert!(read_keys.contains(&header_key_at(tid, pk(1))));
    assert!(read_keys.contains(&header_key_at(tid, pk(2))));
    assert!(read_keys.contains(&header_key_at(tid, pk(5))));

    // Multi-partition wave write descent (beam = 4) visits both level-2 parents
    // and all four leaves, protecting only the chosen leaf Header.
    let (raw_write, write_log, write_locks) =
        RecordingTxn::new(backend.begin_write().await.expect("begin write"));
    let mut wtxn = WriteLogicalTxn::for_index(
        raw_write,
        &manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    let route = route_leaf_for_write_with_beam(&mut wtxn, &key, &[3.5], 4)
        .await
        .expect("write route");
    assert_eq!(route.leaf(), pk(5));
    wtxn.rollback().await;
    let write_keys = decoded_keys(&write_log);
    for partition in [pk(1), pk(2), pk(3), pk(4), pk(5), pk(6), pk(7)] {
        assert!(
            write_keys.contains(&header_key_at(tid, partition)),
            "expected Header read for {partition:?} in {write_keys:?}"
        );
    }
    let locked = decoded_keys(&write_locks);
    assert_eq!(locked, vec![header_key_at(tid, pk(5))]);
}

#[tokio::test]
async fn receiving_split_with_ready_source_fails_closed() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(2);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    write_topology(
        &backend,
        &manifest,
        vec![
            (header_key_at(tid, pk(1)), header(pk(1), 3, 1)),
            (
                header_key_at(tid, pk(2)),
                header_with(
                    pk(2),
                    2,
                    0,
                    PartitionTransition::ReceivingSplit { source: pk(3) },
                ),
            ),
            (header_key_at(tid, pk(3)), header(pk(3), 2, 0)),
            (edge_key_at(tid, pk(1), pk(2)), edge(0.0)),
        ],
    )
    .await;
    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[0.0])
        .await
        .expect_err("ReceivingSplit with Ready source must fail closed");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn a_receiving_split_root_is_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;

    // The root is the one searchable entry point: it is never a split target.
    // Inject via raw bytes because typed encode_for_key rejects illegal root states.
    let encoded = ktann::storage::values::ValueCodec::for_index(&manifest)
        .encode(&header_with(
            pk(1),
            1,
            0,
            PartitionTransition::ReceivingSplit { source: pk(9) },
        ))
        .expect("encode receiving root");
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(manifest.logical_index_id(), tid, pk(1))),
        Bytes::from(encoded),
    )
    .await
    .expect("put receiving root");
    raw.commit().await.expect("commit receiving root");

    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect_err("receiving root on the read path");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    let mut txn = write_txn(&backend, &manifest).await;
    let error = route_leaf_for_write(&mut txn, &key, &[1.0])
        .await
        .expect_err("receiving root on the write path");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;
}

#[tokio::test]
async fn internal_body_without_a_route_is_corruption_for_every_entrypoint() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    write_topology(
        &backend,
        &manifest,
        vec![(header_key_at(tid, pk(1)), header(pk(1), 2, 0))],
    )
    .await;

    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect_err("an internal root must reach a leaf");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    for beam in [1, 4] {
        let mut txn = write_txn(&backend, &manifest).await;
        let error = route_leaf_for_write_with_beam(&mut txn, &key, &[1.0], beam)
            .await
            .expect_err("an internal root must reach a leaf");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        txn.rollback().await;
    }
}

#[tokio::test]
async fn malformed_child_entry_bytes_are_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = seed_grown_root(&backend, &manifest, &key).await;

    // Overwrite one Child Entry with garbage bytes through the raw seam.
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::child_entry_key(id(7), tid, pk(1), pk(2))),
        Bytes::from(vec![0xde, 0xad, 0xbe, 0xef]),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");

    let error = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect_err("garbage child entry");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn grouped_write_routing_rejects_nonfinite_child_centroids() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = seed_grown_root(&backend, &manifest, &key).await;
    let entry_key = Bytes::from(keys::child_entry_key(id(7), tid, pk(1), pk(2)));

    for component in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Keep the entry's structure valid but corrupt its sole centroid
        // component, so the decode boundary must reject it before scoring.
        let mut raw = backend.begin_write().await.expect("begin write");
        let mut encoded = raw
            .get(entry_key.clone())
            .await
            .expect("read entry")
            .expect("entry exists")
            .to_vec();
        let offset = encoded.len() - size_of::<f64>() - size_of::<f32>();
        encoded[offset..offset + size_of::<f32>()]
            .copy_from_slice(&component.to_bits().to_le_bytes());
        raw.put(entry_key.clone(), Bytes::from(encoded))
            .await
            .expect("corrupt entry");
        raw.commit().await.expect("commit corruption");

        let mut txn = write_txn(&backend, &manifest).await;
        let error = route_leaf_for_write_with_beam(&mut txn, &key, &[1.0], 4)
            .await
            .expect_err("nonfinite centroid");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        txn.rollback().await;
    }
}

#[tokio::test]
async fn allocation_exhaustion_is_stable_and_the_tree_stays_routable() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    {
        let mut txn = write_txn(&backend, &manifest).await;
        route_leaf_for_write(&mut txn, &key, &[1.0])
            .await
            .expect("create");
        txn.commit().await.expect("commit");
    }

    // Raise the allocator high-water mark to the end of the keyspace.
    {
        let mut txn = write_txn(&backend, &manifest).await;
        txn.put(
            LogicalKey::KeyAllocator(id(7)),
            PersistentValue::KeyAllocator(
                ktann::storage::values::KeyAllocator::new(u64::MAX).expect("allocator"),
            ),
        )
        .await
        .expect("raise high water");
        txn.commit().await.expect("commit");
    }

    // Topology growth cannot allocate another key and fails closed.
    let mut txn = write_txn(&backend, &manifest).await;
    let error = tree_manifest::reserve_keys(&mut txn, 1)
        .await
        .expect_err("space exhausted");
    assert_eq!(error.kind(), ErrorKind::IdExhausted);
    txn.rollback().await;

    // The existing tree remains routable.
    let route = route_leaf(&mut read_txn(&backend, &manifest).await, &key, &[1.0])
        .await
        .expect("route")
        .expect("tree exists");
    assert_eq!(route.leaf(), pk(1));
}

#[tokio::test]
async fn a_drain_redirect_survives_edges_moved_to_different_parents() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;

    // Two splits drain concurrently at adjacent levels: leaf PK 3 drains into
    // PK 4 and PK 5, and level-2 internal PK 1 drains into PK 8 and PK 9 under
    // level-3 Ready root PK 10. PK 1's drain has already moved the source edge
    // (to PK 3) into PK 8 while the redirect target's edge (to PK 4) still sits
    // in PK 1 — exactly the edge-separated window ADR 0014 permits. The redirect
    // must validate the target's ReceivingSplit header without locking PK 3.
    let index = id(7);
    let mut values = vec![
        (
            LogicalKey::TreeManifest {
                index,
                tree_key: key.clone(),
            },
            PersistentValue::TreeManifest(TreeManifest::new(tid, pk(10))),
        ),
        (
            header_key_at(tid, pk(10)),
            PersistentValue::PartitionHeader(ktann::storage::values::StoredHeader::from(
                PartitionHeader::new(3, 3, 1, None, PartitionTransition::Ready).unwrap(),
            )),
        ),
        (edge_key_at(tid, pk(10), pk(1)), edge(0.0)),
        (edge_key_at(tid, pk(10), pk(8)), edge(0.0)),
        (edge_key_at(tid, pk(10), pk(9)), edge(10.0)),
        (
            header_key_at(tid, pk(1)),
            PersistentValue::PartitionHeader(ktann::storage::values::StoredHeader::from(
                PartitionHeader::new(
                    2,
                    3,
                    1,
                    Some(pk(10)),
                    PartitionTransition::DrainingSplit {
                        left: pk(8),
                        right: pk(9),
                    },
                )
                .unwrap(),
            )),
        ),
        (
            header_key_at(tid, pk(8)),
            header_with(
                pk(8),
                2,
                2,
                PartitionTransition::ReceivingSplit { source: pk(1) },
            ),
        ),
        (
            header_key_at(tid, pk(9)),
            header_with(
                pk(9),
                2,
                0,
                PartitionTransition::ReceivingSplit { source: pk(1) },
            ),
        ),
        (
            header_key_at(tid, pk(3)),
            header_with(
                pk(3),
                1,
                2,
                PartitionTransition::DrainingSplit {
                    left: pk(4),
                    right: pk(5),
                },
            ),
        ),
    ];
    for target in [pk(4), pk(5)] {
        values.push((
            header_key_at(tid, target),
            header_with(
                target,
                1,
                0,
                PartitionTransition::ReceivingSplit { source: pk(3) },
            ),
        ));
    }
    values.push((
        LogicalKey::LeafCenter {
            index,
            tree_id: tid,
            partition: pk(4),
        },
        PersistentValue::LeafCenter(
            ktann::storage::values::LeafCenterValue::quantize(&[0.1]).unwrap(),
        ),
    ));
    values.push((
        LogicalKey::LeafCenter {
            index,
            tree_id: tid,
            partition: pk(5),
        },
        PersistentValue::LeafCenter(
            ktann::storage::values::LeafCenterValue::quantize(&[9.9]).unwrap(),
        ),
    ));
    // The draining root's remaining edges, plus the moved pair.
    values.push((edge_key_at(tid, pk(1), pk(4)), edge(0.2)));
    values.push((edge_key_at(tid, pk(1), pk(2)), edge(20.0)));
    values.push((edge_key_at(tid, pk(1), pk(6)), edge(30.0)));
    values.push((edge_key_at(tid, pk(8), pk(3)), edge(0.0)));
    values.push((edge_key_at(tid, pk(8), pk(5)), edge(9.9)));
    write_topology(&backend, &manifest, values).await;

    // Routing x = 0.05 descends the root's draining family to PK 3's edge in
    // PK 8, then redirects to the nearer target PK 4 — whose edge lives in PK
    // 1, a different parent body. Write validation must lock ONLY `Header(pk(4))`
    // (confirming `ReceivingSplit { source: pk(3) }`) without locking `Header(pk(3))`,
    // so a concurrent split-drain update to `Header(pk(3))` commits without conflict!
    let (raw_write, _, write_locks) =
        RecordingTxn::new(backend.begin_write().await.expect("begin write"));
    let mut txn = WriteLogicalTxn::for_index(
        raw_write,
        &manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    let route = route_leaf_for_write(&mut txn, &key, &[0.05])
        .await
        .expect("write route through edge-separated families");
    assert_eq!(route.leaf(), pk(4));
    assert_eq!(
        decoded_keys(&write_locks),
        vec![header_key_at(tid, pk(4))],
        "SourceSlot redirect must lock only Header(target), never Header(source)"
    );

    // Concurrent drain batch updates `Header(pk(3))` while the foreground write
    // transaction is open: both must commit cleanly with zero conflict!
    let mut drain_txn = write_txn(&backend, &manifest).await;
    drain_txn
        .put(
            header_key_at(tid, pk(3)),
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(
                    1,
                    1,
                    1,
                    Some(pk(1)),
                    PartitionTransition::DrainingSplit {
                        left: pk(4),
                        right: pk(5),
                    },
                )
                .expect("updated draining header"),
            )),
        )
        .await
        .expect("update source header");
    drain_txn.commit().await.expect("drain update commits");
    txn.commit()
        .await
        .expect("redirect route commits without conflicting on Header(source)");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tree_batch_mutate_coalesces_root_and_tree_manifest_reads() {
    use ktann::api::{
        FieldId, FieldSchema, IndexConfig, Metric, Mutation, Record, RuntimeConfig, Value,
    };
    use ktann::runtime::Runtime;

    let backend = MemoryBackend::new();
    let runtime = Runtime::new(backend.clone(), RuntimeConfig::read_only()).expect("runtime");
    let cfg = IndexConfig::new(2, Metric::L2)
        .expect("config")
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::I64).expect("field"),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("tree key");
    let index = runtime
        .create_index("multi-tree", cfg)
        .await
        .expect("create");

    // Cold-start batch creating 6 distinct trees on an empty KeyPool:
    // Attempt 1 discovers cold KeyPool and rolls back cleanly, one serialized
    // KeyPool refill reserves 65,536 IDs (coalescing Manifest + KeyAllocator
    // into 1 batch_get), and Attempt 2 commits all 6 trees in 1 batch_get RTT
    // (0 standalone point reads total).
    let cold_batch: Vec<Mutation> = (0_i64..6)
        .map(|tenant| {
            Mutation::Insert(
                Record::new(
                    Bytes::from(format!("cold-{tenant}")),
                    vec![tenant as f32, 1.0],
                    vec![Value::I64(tenant)],
                )
                .expect("record"),
            )
        })
        .collect();
    backend.reset_operation_counts();
    index.batch_mutate(cold_batch).await.expect("cold batch");
    let cold_counts = backend.operation_counts();
    assert_eq!(
        cold_counts.get, 0,
        "expected all reads coalesced into batch_get, got {cold_counts:?}"
    );
    assert_eq!(
        cold_counts.batch_get, 3,
        "expected attempt-1 detect + 1 KeyPool refill + attempt-2 commit batch_gets, got {cold_counts:?}"
    );

    // Subsequent batch creating 6 MORE brand-new trees with a warm KeyPool
    // commits in a single coalesced RTT with zero KeyAllocator reads/writes.
    let more_new_batch: Vec<Mutation> = (6_i64..12)
        .map(|tenant| {
            Mutation::Insert(
                Record::new(
                    Bytes::from(format!("new-{tenant}")),
                    vec![tenant as f32, 1.0],
                    vec![Value::I64(tenant)],
                )
                .expect("record"),
            )
        })
        .collect();
    backend.reset_operation_counts();
    index
        .batch_mutate(more_new_batch)
        .await
        .expect("warm-pool new trees batch");
    let warm_pool_new_counts = backend.operation_counts();
    assert_eq!(
        warm_pool_new_counts.get, 0,
        "warm-pool new trees must issue 0 point reads: {warm_pool_new_counts:?}"
    );
    assert_eq!(
        warm_pool_new_counts.batch_get, 1,
        "warm-pool new trees must commit in 1 coalesced batch_get RTT: {warm_pool_new_counts:?}"
    );
    assert_eq!(
        warm_pool_new_counts.begin_write, 1,
        "warm-pool new trees must commit in 1 write transaction: {warm_pool_new_counts:?}"
    );

    // Steady-state batch across all 6 existing trees: RTT 1 coalesces Manifest,
    // all 6 root views, and all 6 Insert Record keys, while PartitionCache
    // serves all 6 committed LeafCenters — 1 read RTT total.
    let warm_batch: Vec<Mutation> = (0_i64..6)
        .map(|tenant| {
            Mutation::Insert(
                Record::new(
                    Bytes::from(format!("warm-{tenant}")),
                    vec![tenant as f32, 2.0],
                    vec![Value::I64(tenant)],
                )
                .expect("record"),
            )
        })
        .collect();
    backend.reset_operation_counts();
    index.batch_mutate(warm_batch).await.expect("warm batch");
    let warm_counts = backend.operation_counts();
    assert_eq!(
        warm_counts.get, 0,
        "expected Manifest + root views coalesced into batch_get, got {warm_counts:?}"
    );
    assert_eq!(
        warm_counts.batch_get, 1,
        "expected single coalesced Manifest+root+record RTT with cached LeafCenters, got {warm_counts:?}"
    );

    // Cold root hint cache batch across 6 EXISTING trees (from a fresh Runtime):
    // RTT 1 coalesces Manifest + 6 TreeManifests + 6 Records, RTT 2 batch-warms
    // all 6 discovered root `[Header, LeafCounter]` views, RTT 3 batch-warms
    // all 6 uncached `LeafCenter`s — O(1) = 3 batch_gets instead of O(G) sequential RTTs.
    let fresh_rt = Runtime::new(backend.clone(), RuntimeConfig::read_only()).expect("fresh rt");
    let fresh_idx = fresh_rt.open_index("multi-tree").await.expect("open fresh");
    let cold_existing_batch: Vec<Mutation> = (0_i64..6)
        .map(|tenant| {
            Mutation::Insert(
                Record::new(
                    Bytes::from(format!("cold-existing-{tenant}")),
                    vec![tenant as f32, 3.0],
                    vec![Value::I64(tenant)],
                )
                .expect("record"),
            )
        })
        .collect();
    backend.reset_operation_counts();
    fresh_idx
        .batch_mutate(cold_existing_batch)
        .await
        .expect("cold existing multi-tree batch");
    let cold_existing_counts = backend.operation_counts();
    assert_eq!(
        cold_existing_counts.get, 0,
        "cold existing multi-tree batch must issue 0 point reads: {cold_existing_counts:?}"
    );
    assert_eq!(
        cold_existing_counts.batch_get, 3,
        "cold existing multi-tree batch must batch-warm all discovered roots in O(1) RTTs: {cold_existing_counts:?}"
    );

    fresh_rt.shutdown().await.expect("shutdown fresh");
    runtime.shutdown().await.expect("shutdown");

    // Multi-tree batch under tight `max_key_bytes` must attribute LimitExceeded
    // to the oversized TreeKey's exact input position (not fail unattributed in route_all).
    let tight_backend = MemoryBackend::with_test_config(crate::support::TestConfig::new(
        ktann::storage::backend::HardLimits {
            max_key_bytes: 80,
            max_value_bytes: 65_536,
        },
        crate::support::TestConfig::default().admission_budget,
    ));
    let tight_rt =
        Runtime::new(tight_backend.clone(), RuntimeConfig::read_only()).expect("tight rt");
    let tight_cfg = IndexConfig::new(2, Metric::L2)
        .expect("config")
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::String).expect("field"),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("tree key");
    let tight_idx = tight_rt
        .create_index("tight-multi-tree", tight_cfg)
        .await
        .expect("create tight");
    let err = tight_idx
        .batch_mutate(vec![
            Mutation::Insert(
                Record::new(
                    Bytes::from_static(b"ok-0"),
                    vec![0.0_f32, 0.0],
                    vec![Value::String("short".to_owned())],
                )
                .expect("rec 0"),
            ),
            Mutation::Insert(
                Record::new(
                    Bytes::from_static(b"bad-1"),
                    vec![1.0_f32, 0.0],
                    vec![Value::String("x".repeat(90))],
                )
                .expect("rec 1"),
            ),
        ])
        .await
        .expect_err("oversized TreeManifest key must fail with LimitExceeded");
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    assert_eq!(err.position(), Some(1));
    tight_rt.shutdown().await.expect("shutdown tight");
}
