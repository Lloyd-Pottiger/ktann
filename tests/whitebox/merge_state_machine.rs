//! Atomic merge and single-child root collapse contract tests (ADR 0008).
//!
//! Every leaf and internal merge executes in one atomic write transaction
//! (`Ready -> retired`), preserving searchability and exact membership without
//! any persisted `Merging` state. Entries route to current `Ready` same-level
//! peers; empty sources protect a `Ready` witness peer; single-child internal
//! roots collapse atomically onto their sole child; crashes, unknown commit
//! outcomes, concurrent writes, and corruption fail-closed paths are covered.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, Index, IndexConfig, Metric, PartitionKey, Record,
    TreeId, Value, VerifyOptions,
};
use ktann::maintenance::{merge, split};
use ktann::runtime::Runtime;
use ktann::storage::backend::{AdmissionBudget, Backend, HardLimits, WriteTxn};
use ktann::storage::keys::{self, TreeKey};
use ktann::storage::topology;
use ktann::storage::values::{
    IndexManifest, LeafEntry, PartitionHeader, PartitionState, PartitionTransition, RecordLocation,
};

use crate::support::builders::{create_committed_tree, pk, tid, tree_id_of, tree_key, write_txn};
use crate::support::oracle::{Model, ModelRecord};
use crate::support::topology_probe::{
    StagedWrite, TreeKeys, assert_exact_membership, assert_fault_kind, assert_searchable, backend,
    complete_split_via_advance, config, drive_merge_to_completion, edge_of, header_of, hint_of,
    insert_records, leaf_entry_of, leaf_member_ids, location_of, open_index, plant_orphan_record,
    put_entries, reachable_leaves, read_raw_drain_candidate, record, retry, rid, root_of,
    scan_child_entries, scan_leaf_entries, seed_records, stage_foreground_write, state_of,
};
use crate::support::{CommitFault, MemoryBackend, TestConfig, audit};

/// Runs the persistent-state audit against the caller's record model.
async fn run_audit(backend: &MemoryBackend, manifest: &IndexManifest, records: &[(Bytes, f32)]) {
    let model: Model = records
        .iter()
        .map(|(id, x)| {
            (
                id.clone(),
                ModelRecord {
                    vector: Arc::from([*x]),
                    fields: Box::from([Value::I64(1), Value::I64(i64::from(x.to_bits()))]),
                },
            )
        })
        .collect();
    audit::run(backend, manifest.logical_index_id(), &model)
        .await
        .expect("audit");
}

/// Asserts routing searchability, exact membership, and full persistent audit.
async fn assert_searchable_and_audited(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    records: &[(Bytes, f32)],
) {
    assert_searchable(backend, manifest, key, records).await;
    run_audit(backend, manifest, records).await;
}

/// Deletes every id through the public API, keeping the model in step.
async fn delete_ids(
    index: &Index<MemoryBackend>,
    records: &mut Vec<(Bytes, f32)>,
    ids: impl IntoIterator<Item = Bytes>,
) {
    for id in ids {
        assert!(index.delete(id.clone()).await.expect("delete"));
        records.retain(|(record_id, _)| record_id != &id);
    }
}

/// Deletes entries of one leaf until exactly `keep` remain, keeping the
/// entries with the largest vectors; returns the kept (id, x) pairs in
/// ascending-x order.
async fn trim_leaf(
    index: &Index<MemoryBackend>,
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    leaf: PartitionKey,
    keep: usize,
    records: &mut Vec<(Bytes, f32)>,
) -> Vec<(Bytes, f32)> {
    let mut entries: Vec<(Bytes, f32)> = leaf_member_ids(backend, manifest, key, leaf)
        .await
        .into_iter()
        .map(|id| {
            let x = records
                .iter()
                .find(|(record_id, _)| record_id == &id)
                .expect("modeled record")
                .1;
            (id, x)
        })
        .collect();
    entries.sort_by(|left, right| left.1.total_cmp(&right.1));
    let delete_count = entries.len() - keep;
    let deleted: Vec<Bytes> = entries[..delete_count]
        .iter()
        .map(|(id, _)| id.clone())
        .collect();
    delete_ids(index, records, deleted).await;
    entries.split_off(delete_count)
}

/// The single persisted routing centroid component of one leaf from its
/// incoming root `ChildEntry`.
async fn leaf_centroid(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    leaf: PartitionKey,
) -> f32 {
    let root = root_of(backend, manifest, key).await;
    edge_of(backend, manifest, key, root, leaf)
        .await
        .expect("leaf edge")
        .centroid()[0]
}

/// The canonical merge target for one vector: the nearest candidate by
/// squared distance with the Partition Key tie-break (ADR 0008). The
/// one-dimensional L2 rotation is the identity, so routing space is the raw
/// vector space.
fn expected_target(x: f32, targets: &[(PartitionKey, f32)]) -> PartitionKey {
    let mut best: Option<(f64, PartitionKey)> = None;
    for &(target, centroid) in targets {
        let delta = f64::from(x) - f64::from(centroid);
        let distance = delta * delta;
        if best.is_none_or(|(best_distance, best_partition)| {
            distance < best_distance || (distance == best_distance && target < best_partition)
        }) {
            best = Some((distance, target));
        }
    }
    best.expect("at least one target").1
}

struct TwoLeafTree {
    runtime: Runtime<MemoryBackend>,
    index: Index<MemoryBackend>,
    manifest: IndexManifest,
    key: TreeKey,
    tree_id: TreeId,
    root: PartitionKey,
    left: PartitionKey,
    right: PartitionKey,
    records: Vec<(Bytes, f32)>,
}

struct ThreeLeafTree {
    runtime: Runtime<MemoryBackend>,
    index: Index<MemoryBackend>,
    manifest: IndexManifest,
    key: TreeKey,
    tree_id: TreeId,
    root: PartitionKey,
    right: PartitionKey,
    left_a: PartitionKey,
    left_b: PartitionKey,
    records: Vec<(Bytes, f32)>,
}

/// Seeds `count` records under `config(minimum, maximum)` and splits the root
/// leaf into a new level-2 root with two child leaves `(left, right)`.
async fn seeded_two_leaf_tree(
    backend: &MemoryBackend,
    minimum: u32,
    maximum: u32,
    count: u8,
) -> TwoLeafTree {
    let (runtime, index, manifest, key) = open_index(backend, config(minimum, maximum)).await;
    let records = seed_records(&index, 1, count).await;
    let tree_id = tree_id_of(backend, &manifest, &key).await;
    let (left, right, root) = complete_split_via_advance(backend, &manifest, &key, pk(1)).await;
    TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        root: root.expect("root split installs new root"),
        left,
        right,
        records,
    }
}

/// A committed two-leaf tree: six records split off the root, leaving `left`
/// (x in {0,1,2}) and `right` (x in {3,4,5}) under level-2 `root`.
async fn two_leaf_tree(backend: &MemoryBackend) -> TwoLeafTree {
    let tree = seeded_two_leaf_tree(backend, 2, 4, 6).await;
    for leaf in [tree.left, tree.right] {
        let header = header_of(backend, &tree.manifest, &tree.key, leaf)
            .await
            .expect("leaf header");
        assert_eq!(header.entry_count(), 3, "balanced root split");
        assert_eq!(header.state(), PartitionState::Ready);
    }
    tree
}

/// A committed three-leaf tree: the two-leaf tree with `left` grown past the
/// maximum and split, leaving `right` (x in {3,4,5}) and `left_a`/`left_b`
/// sharing x in {0, 0.25, 0.75, 1, 1.25, 2} under level-2 `root`.
async fn three_leaf_tree(backend: &MemoryBackend) -> ThreeLeafTree {
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        root,
        left,
        right,
        mut records,
    } = two_leaf_tree(backend).await;
    insert_records(&index, &mut records, &[(10, 0.25), (11, 0.75), (12, 1.25)]).await;
    let (left_a, left_b, _) = complete_split_via_advance(backend, &manifest, &key, left).await;
    let leaves = reachable_leaves(backend, &manifest, &key).await;
    assert_eq!(
        leaves.keys().copied().collect::<Vec<_>>(),
        vec![right, left_a, left_b]
    );
    ThreeLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        root,
        right,
        left_a,
        left_b,
        records,
    }
}

/// A three-leaf fixture with the middle leaf (by entry x-order) trimmed to 12
/// entries (`< min 13`) beside two `Ready` targets with persisted centroids.
struct MiddleLeafMerge {
    runtime: Runtime<MemoryBackend>,
    manifest: IndexManifest,
    key: TreeKey,
    tree_id: TreeId,
    records: Vec<(Bytes, f32)>,
    source: PartitionKey,
    targets: [(PartitionKey, f32); 2],
    kept: Vec<(Bytes, f32)>,
}

async fn seed_middle_leaf_merge(backend: &MemoryBackend) -> MiddleLeafMerge {
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        right,
        mut records,
        ..
    } = seeded_two_leaf_tree(backend, 13, 32, 33).await;
    for n in 33..50_u8 {
        let x = f32::from(n);
        index.insert(record(&rid(n), x, 1)).await.expect("insert");
        records.push((rid(n), x));
    }
    complete_split_via_advance(backend, &manifest, &key, right).await;

    // The merge source is the middle leaf by entry x-order, so its entries
    // straddle the two targets' midpoint and both receive entries.
    let leaves = reachable_leaves(backend, &manifest, &key).await;
    assert_eq!(leaves.len(), 3);
    let mut by_mean: Vec<(f32, PartitionKey)> = Vec::new();
    for leaf in leaves.keys() {
        let ids = leaf_member_ids(backend, &manifest, &key, *leaf).await;
        let total: f32 = ids
            .iter()
            .map(|id| {
                records
                    .iter()
                    .find(|(record_id, _)| record_id == id)
                    .expect("modeled record")
                    .1
            })
            .sum();
        by_mean.push((total / ids.len() as f32, *leaf));
    }
    by_mean.sort_by(|left, right| left.0.total_cmp(&right.0));
    let source = by_mean[1].1;
    let targets = [
        (
            by_mean[0].1,
            leaf_centroid(backend, &manifest, &key, by_mean[0].1).await,
        ),
        (
            by_mean[2].1,
            leaf_centroid(backend, &manifest, &key, by_mean[2].1).await,
        ),
    ];
    let kept = trim_leaf(&index, backend, &manifest, &key, source, 12, &mut records).await;
    assert_eq!(kept.len(), 12);
    MiddleLeafMerge {
        runtime,
        manifest,
        key,
        tree_id,
        records,
        source,
        targets,
        kept,
    }
}

/// A depth-three tree whose smaller level-2 internal `source` holds exactly
/// one leaf child, below the internal minimum of two, beside the larger
/// level-2 internal `other`.
struct UndersizedInternal {
    runtime: Runtime<MemoryBackend>,
    index: Index<MemoryBackend>,
    manifest: IndexManifest,
    key: TreeKey,
    tree_id: TreeId,
    records: Vec<(Bytes, f32)>,
    source: PartitionKey,
    other: PartitionKey,
    other_before: PartitionHeader,
    remaining_child: PartitionKey,
}

async fn undersized_internal(backend: &MemoryBackend) -> UndersizedInternal {
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        left,
        right,
        mut records,
        ..
    } = two_leaf_tree(backend).await;

    // Grow to depth three: split each leaf past the maximum, then one more leaf
    // split pushes the root over and its split rises to level 3.
    insert_records(&index, &mut records, &[(10, 0.25), (11, 0.75), (12, 1.25)]).await;
    complete_split_via_advance(backend, &manifest, &key, left).await;
    insert_records(&index, &mut records, &[(13, 3.25), (14, 3.75), (15, 4.25)]).await;
    complete_split_via_advance(backend, &manifest, &key, right).await;
    insert_records(&index, &mut records, &[(16, 1.5), (17, 1.625)]).await;
    let over = reachable_leaves(backend, &manifest, &key)
        .await
        .into_iter()
        .find(|(_, header)| header.entry_count() > 4)
        .map(|(partition, _)| partition)
        .expect("a leaf above the maximum");
    complete_split_via_advance(backend, &manifest, &key, over).await;
    let root_l2 = root_of(backend, &manifest, &key).await;
    complete_split_via_advance(backend, &manifest, &key, root_l2).await;
    let root_l3 = root_of(backend, &manifest, &key).await;
    let root_header = header_of(backend, &manifest, &key, root_l3)
        .await
        .expect("root header");
    assert_eq!(root_header.level(), 3);
    assert_eq!(root_header.entry_count(), 2);
    assert_searchable_and_audited(backend, &manifest, &key, &records).await;

    // The two level-2 internals share the five leaves; work on the smaller.
    let internals: Vec<PartitionKey> = scan_child_entries(backend, &manifest, &key, root_l3)
        .await
        .into_iter()
        .map(|(child, _)| child)
        .collect();
    assert_eq!(internals.len(), 2);
    let mut counts = Vec::new();
    for internal in &internals {
        let header = header_of(backend, &manifest, &key, *internal)
            .await
            .expect("internal header");
        assert_eq!(header.level(), 2);
        counts.push(header.entry_count());
    }
    let (source, other) = if counts[0] <= counts[1] {
        (internals[0], internals[1])
    } else {
        (internals[1], internals[0])
    };
    let other_before = header_of(backend, &manifest, &key, other)
        .await
        .expect("other internal header");

    // Shrink the source below the minimum of two by merging its leaf
    // children away until one Child Entry remains.
    while header_of(backend, &manifest, &key, source)
        .await
        .expect("source header")
        .entry_count()
        > 1
    {
        let child = scan_child_entries(backend, &manifest, &key, source)
            .await
            .first()
            .expect("a child")
            .0;
        let ids = leaf_member_ids(backend, &manifest, &key, child).await;
        delete_ids(&index, &mut records, ids).await;
        let outcomes = drive_merge_to_completion(backend, &manifest, &key, child).await;
        assert_eq!(outcomes, vec![merge::Advance::Completed]);
        assert_searchable_and_audited(backend, &manifest, &key, &records).await;
    }
    let source_header = header_of(backend, &manifest, &key, source)
        .await
        .expect("source header");
    assert_eq!(source_header.entry_count(), 1);
    assert_eq!(source_header.state(), PartitionState::Ready);
    let remaining_child = scan_child_entries(backend, &manifest, &key, source)
        .await
        .first()
        .expect("one child")
        .0;

    UndersizedInternal {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        records,
        source,
        other,
        other_before,
        remaining_child,
    }
}

// ---------------------------------------------------------------------------
// 1-transaction atomic leaf merge: per-entry target selection & verbatim copy.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_leaf_merge_moves_all_entries_to_nearest_ready_targets_verbatim() {
    let backend = backend();
    let MiddleLeafMerge {
        runtime,
        manifest,
        key,
        tree_id,
        records,
        source,
        targets,
        kept,
    } = seed_middle_leaf_merge(&backend).await;

    let before: BTreeMap<Bytes, LeafEntry> = scan_leaf_entries(&backend, &manifest, &key, source)
        .await
        .into_iter()
        .collect();
    let mut target_before = BTreeMap::new();
    for (target, _) in targets {
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        target_before.insert(target, header);
    }

    let ops_before = backend.operation_counts();
    let outcome = merge::advance(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("atomic merge");
    let ops_after = backend.operation_counts();
    assert_eq!(outcome, merge::Advance::Completed);
    assert_eq!(ops_after.begin_write - ops_before.begin_write, 1);
    assert_eq!(header_of(&backend, &manifest, &key, source).await, None);
    assert!(
        scan_leaf_entries(&backend, &manifest, &key, source)
            .await
            .is_empty()
    );

    // Different entries moved to different targets, each to its nearest
    // Ready target by the canonical rule.
    let mut used: BTreeSet<PartitionKey> = BTreeSet::new();
    for (id, x) in &kept {
        let location = location_of(&backend, &manifest, id)
            .await
            .expect("location");
        let expected = expected_target(*x, &targets);
        assert_eq!(location.leaf(), expected);
        used.insert(location.leaf());
    }
    assert_eq!(used.len(), 2, "both Ready targets received entries");

    // Each target's exact count, cache epoch, and verbatim Leaf Entry fields
    // reflect exactly the entries it received.
    for (target, _) in targets {
        let header_before = target_before.get(&target).expect("snapshotted target");
        let mut entries = Vec::new();
        for (id, x) in &kept {
            if expected_target(*x, &targets) == target {
                let entry = leaf_entry_of(&backend, &manifest, &key, target, id)
                    .await
                    .expect("moved entry");
                assert_eq!(
                    entry.fields(),
                    before.get(id).expect("snapshotted entry").fields(),
                    "fields moved verbatim"
                );
                entries.push(entry);
            }
        }
        let header = header_of(&backend, &manifest, &key, target)
            .await
            .expect("target header");
        assert_eq!(
            header.entry_count(),
            header_before.entry_count() + entries.len() as u32,
            "exactly the received entries"
        );
        assert_eq!(
            header.cache_epoch(),
            header_before.cache_epoch() + entries.len() as u64,
            "one epoch bump per moved entry"
        );
    }

    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// 1-transaction atomic internal merge & single-child root collapse.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_internal_merge_commits_in_one_txn_and_single_child_root_collapses() {
    let backend = backend();
    let UndersizedInternal {
        runtime,
        index: _index,
        manifest,
        key,
        tree_id,
        records,
        source,
        other,
        other_before,
        remaining_child,
    } = undersized_internal(&backend).await;

    let root = root_of(&backend, &manifest, &key).await;
    let ops_before = backend.operation_counts();
    let outcome = merge::advance(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("atomic internal merge");
    let ops_after = backend.operation_counts();
    assert_eq!(outcome, merge::Advance::Completed);
    assert_eq!(ops_after.begin_write - ops_before.begin_write, 1);

    // The Child Entry moved to `other`, and `source` was retired atomically.
    assert_eq!(edge_of(&backend, &manifest, &key, root, source).await, None);
    assert_eq!(header_of(&backend, &manifest, &key, source).await, None);
    assert_eq!(state_of(&backend, &manifest, &key, source).await, None);
    assert!(
        scan_child_entries(&backend, &manifest, &key, source)
            .await
            .is_empty()
    );
    assert!(
        edge_of(&backend, &manifest, &key, other, remaining_child)
            .await
            .is_some(),
        "the Child Entry moved to the same-level Ready internal"
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, other)
            .await
            .expect("other header")
            .entry_count(),
        other_before.entry_count() + 1
    );

    // Level-3 root now holds a single child (`other`) and carries a collapse hint.
    let root_header = header_of(&backend, &manifest, &key, root)
        .await
        .expect("root header");
    assert_eq!(root_header.level(), 3);
    assert_eq!(root_header.entry_count(), 1);
    assert!(hint_of(&backend, &manifest, &key, root).await);
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    // Collapsing the single-child root promotes `other` to root in one txn.
    let ops_before = backend.operation_counts();
    let collapsed = merge::advance(&backend, &manifest, tree_id, root, &retry())
        .await
        .expect("collapse root");
    let ops_after = backend.operation_counts();
    assert_eq!(collapsed, merge::Advance::Completed);
    assert_eq!(ops_after.begin_write - ops_before.begin_write, 1);

    assert_eq!(root_of(&backend, &manifest, &key).await, other);
    assert_eq!(header_of(&backend, &manifest, &key, root).await, None);
    assert!(!hint_of(&backend, &manifest, &key, root).await);
    let promoted = header_of(&backend, &manifest, &key, other)
        .await
        .expect("promoted root");
    assert!(promoted.is_root());
    assert_eq!(promoted.level(), 2);
    assert_eq!(promoted.entry_count(), other_before.entry_count() + 1);
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_internal_merge_refills_a_childless_ready_peer() {
    let backend = backend();
    let UndersizedInternal {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        mut records,
        source,
        other,
        remaining_child,
        ..
    } = undersized_internal(&backend).await;

    // Empty `other`'s leaves into `source`'s remaining leaf so `other` is
    // Ready with zero children.
    for (child, _) in scan_child_entries(&backend, &manifest, &key, other).await {
        let ids = leaf_member_ids(&backend, &manifest, &key, child).await;
        delete_ids(&index, &mut records, ids).await;
        let outcomes = drive_merge_to_completion(&backend, &manifest, &key, child).await;
        assert_eq!(outcomes, vec![merge::Advance::Completed]);
    }
    let emptied = header_of(&backend, &manifest, &key, other)
        .await
        .expect("other header");
    assert_eq!(
        (emptied.state(), emptied.entry_count()),
        (PartitionState::Ready, 0)
    );

    // Atomic internal merge refills the childless peer, retiring `source`.
    let outcomes = drive_merge_to_completion(&backend, &manifest, &key, source).await;
    assert_eq!(outcomes, vec![merge::Advance::Completed]);
    assert!(
        edge_of(&backend, &manifest, &key, other, remaining_child)
            .await
            .is_some()
    );
    insert_records(&index, &mut records, &[(40, 2.0)]).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    // Now the level-3 root has one child (`other`) which itself has one child
    // (`remaining_child`): cascading collapses drop the tree back to a level-1
    // leaf root, which never merges or collapses further.
    let root_l3 = root_of(&backend, &manifest, &key).await;
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, root_l3, &retry())
            .await
            .expect("collapse l3->l2"),
        merge::Advance::Completed
    );
    assert_eq!(root_of(&backend, &manifest, &key).await, other);
    assert!(hint_of(&backend, &manifest, &key, other).await);
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, other, &retry())
            .await
            .expect("collapse l2->l1"),
        merge::Advance::Completed
    );
    assert_eq!(root_of(&backend, &manifest, &key).await, remaining_child);
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, remaining_child, &retry())
            .await
            .expect("level-1 root never merges"),
        merge::Advance::Idle
    );
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn empty_internal_merge_retires_via_ready_witness() {
    let backend = backend();
    let UndersizedInternal {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        mut records,
        source: _,
        other,
        ..
    } = undersized_internal(&backend).await;

    // Empty `other` completely by merging away its leaves into `source`'s leaf.
    for (child, _) in scan_child_entries(&backend, &manifest, &key, other).await {
        let ids = leaf_member_ids(&backend, &manifest, &key, child).await;
        delete_ids(&index, &mut records, ids).await;
        let outcomes = drive_merge_to_completion(&backend, &manifest, &key, child).await;
        assert_eq!(outcomes, vec![merge::Advance::Completed]);
    }
    assert_eq!(
        header_of(&backend, &manifest, &key, other)
            .await
            .expect("empty internal")
            .entry_count(),
        0
    );

    // Retiring the empty internal uses `source` as its Ready witness in 1 txn.
    let ops_before = backend.operation_counts();
    let outcome = merge::advance(&backend, &manifest, tree_id, other, &retry())
        .await
        .expect("empty internal merge");
    let ops_after = backend.operation_counts();
    assert_eq!(outcome, merge::Advance::Completed);
    assert_eq!(ops_after.begin_write - ops_before.begin_write, 1);
    assert_eq!(header_of(&backend, &manifest, &key, other).await, None);
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Exact source prefix cleanup & idempotency.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_merge_removes_exact_source_prefix_and_updates_parent() {
    let backend = backend();
    let ThreeLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        root,
        right,
        mut records,
        ..
    } = three_leaf_tree(&backend).await;
    trim_leaf(&index, &backend, &manifest, &key, right, 1, &mut records).await;
    assert!(hint_of(&backend, &manifest, &key, right).await);

    let keys_before = backend.db_key_count();
    let outcome = merge::advance(&backend, &manifest, tree_id, right, &retry())
        .await
        .expect("atomic merge");
    assert_eq!(outcome, merge::Advance::Completed);
    // Removed: Header, LeafCounter, LeafCenter, incoming ChildEntry,
    // MaintenanceHint, and 1 source LeafEntry (-6).
    // Added: 1 target LeafEntry, 1 target MaintenanceHint mark for its
    // commutative LeafCounter add, and 1 parent ChildDelta (+3; root still has
    // 2 children so no root hint) => net -3 keys.
    assert_eq!(
        backend.db_key_count(),
        keys_before - 3,
        "source prefix, incoming edge, and hint removed while target receives entry + hint and parent appends one ChildDelta"
    );
    assert_eq!(edge_of(&backend, &manifest, &key, root, right).await, None);
    assert_eq!(header_of(&backend, &manifest, &key, right).await, None);
    assert_eq!(state_of(&backend, &manifest, &key, right).await, None);
    assert!(!hint_of(&backend, &manifest, &key, right).await);
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_converges_cold_merge_and_is_idempotent_after_completion() {
    let backend = backend();
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        root,
        left,
        right,
        mut records,
    } = two_leaf_tree(&backend).await;
    trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;

    // A settled partition and a never-created partition have nothing to do.
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, right, &retry())
            .await
            .expect("settled"),
        merge::Advance::Idle
    );
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, pk(99), &retry())
            .await
            .expect("unknown partition is idle"),
        merge::Advance::Idle
    );

    // One advance pass merges `left` atomically and leaves `root` with 1 child.
    let ops_before = backend.operation_counts();
    let completed = merge::advance(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect("advance");
    let ops_after = backend.operation_counts();
    assert_eq!(completed, merge::Advance::Completed);
    assert_eq!(ops_after.begin_write - ops_before.begin_write, 1);
    assert_eq!(header_of(&backend, &manifest, &key, left).await, None);
    assert_eq!(
        header_of(&backend, &manifest, &key, root)
            .await
            .expect("root")
            .entry_count(),
        1
    );
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    // Re-driving on the retired source reports Idle, never spurious Corruption.
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("re-drive retired source"),
        merge::Advance::Idle
    );

    // Collapsing the single-child root promotes `right`, and re-driving the
    // retired root reports Idle.
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, root, &retry())
            .await
            .expect("collapse root"),
        merge::Advance::Completed
    );
    assert_eq!(root_of(&backend, &manifest, &key).await, right);
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, root, &retry())
            .await
            .expect("re-drive retired root"),
        merge::Advance::Idle
    );
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Crash and unknown-outcome recovery on atomic merge and root collapse.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_merge_recovers_from_every_commit_outcome() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownNotApplied,
        CommitFault::UnknownApplied,
    ] {
        let backend = backend();
        let TwoLeafTree {
            runtime,
            index,
            manifest,
            key,
            tree_id,
            root,
            left,
            right,
            mut records,
        } = two_leaf_tree(&backend).await;
        let kept = trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
        let snapshot_epoch = header_of(&backend, &manifest, &key, left)
            .await
            .expect("left header")
            .cache_epoch();

        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let candidate =
            read_raw_drain_candidate(&mut txn, tree_id, left, kept[0].0.clone(), right).await;
        let moves = [candidate.entry()];
        let outcome = topology::atomic_merge(
            &mut txn,
            tree_id,
            left,
            topology::AtomicMergePlan::Leaf {
                snapshot_epoch,
                moves: &moves,
            },
            &[],
        )
        .await
        .expect("atomic merge op");
        assert!(matches!(
            outcome,
            topology::AtomicMergeOutcome::Completed { .. }
        ));
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);

        // Re-driving observes the exact committed outcome without duplicating
        // or losing membership.
        assert_searchable_and_audited(&backend, &manifest, &key, &records).await;
        let redriven = merge::advance(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("redriven advance");
        match fault {
            CommitFault::UnknownApplied => assert_eq!(
                redriven,
                merge::Advance::Idle,
                "committed atomic merge stands"
            ),
            _ => assert_eq!(
                redriven,
                merge::Advance::Completed,
                "unapplied merge completes on redrive"
            ),
        }
        assert_eq!(header_of(&backend, &manifest, &key, left).await, None);
        assert_eq!(edge_of(&backend, &manifest, &key, root, left).await, None);
        assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn collapse_root_recovers_from_every_commit_outcome() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownNotApplied,
        CommitFault::UnknownApplied,
    ] {
        let backend = backend();
        let TwoLeafTree {
            runtime,
            index,
            manifest,
            key,
            tree_id,
            root,
            left,
            right,
            mut records,
        } = two_leaf_tree(&backend).await;
        trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
        assert_eq!(
            merge::advance(&backend, &manifest, tree_id, left, &retry())
                .await
                .expect("merge left"),
            merge::Advance::Completed
        );

        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let outcome = topology::collapse_root(&mut txn, tree_id, root)
            .await
            .expect("collapse op");
        assert!(matches!(
            outcome,
            topology::CollapseRootOutcome::Collapsed { new_root, .. } if new_root == right
        ));
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);

        assert_searchable_and_audited(&backend, &manifest, &key, &records).await;
        let redriven = merge::advance(&backend, &manifest, tree_id, root, &retry())
            .await
            .expect("redriven collapse");
        match fault {
            CommitFault::UnknownApplied => assert_eq!(redriven, merge::Advance::Idle),
            _ => assert_eq!(redriven, merge::Advance::Completed),
        }
        assert_eq!(root_of(&backend, &manifest, &key).await, right);
        assert_eq!(header_of(&backend, &manifest, &key, root).await, None);
        assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

        runtime.shutdown().await.expect("shutdown");
    }
}

// ---------------------------------------------------------------------------
// Concurrency, serialization, and target reselection (ADR 0008).
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_atomic_merges_never_leave_a_level_without_a_ready_partition() {
    // Cover both non-empty sources and empty sources (witness lock).
    for keep in [1_usize, 0_usize] {
        let backend = backend();
        let TwoLeafTree {
            runtime,
            index,
            manifest,
            key,
            tree_id,
            root,
            left: left_pk,
            right: right_pk,
            mut records,
        } = two_leaf_tree(&backend).await;
        let kept_left = trim_leaf(
            &index,
            &backend,
            &manifest,
            &key,
            left_pk,
            keep,
            &mut records,
        )
        .await;
        let kept_right = trim_leaf(
            &index,
            &backend,
            &manifest,
            &key,
            right_pk,
            keep,
            &mut records,
        )
        .await;
        let left_epoch = header_of(&backend, &manifest, &key, left_pk)
            .await
            .expect("left")
            .cache_epoch();
        let right_epoch = header_of(&backend, &manifest, &key, right_pk)
            .await
            .expect("right")
            .cache_epoch();

        let mut left_txn = write_txn(&backend, &manifest).await;
        let left_moves = if keep == 1 {
            vec![
                read_raw_drain_candidate(
                    &mut left_txn,
                    tree_id,
                    left_pk,
                    kept_left[0].0.clone(),
                    right_pk,
                )
                .await,
            ]
        } else {
            Vec::new()
        };
        let left_entries: Vec<_> = left_moves.iter().map(|m| m.entry()).collect();
        let left_outcome = topology::atomic_merge(
            &mut left_txn,
            tree_id,
            left_pk,
            topology::AtomicMergePlan::Leaf {
                snapshot_epoch: left_epoch,
                moves: &left_entries,
            },
            &[],
        )
        .await
        .expect("left merge");
        assert!(matches!(
            left_outcome,
            topology::AtomicMergeOutcome::Completed { .. }
        ));

        let mut right_txn = write_txn(&backend, &manifest).await;
        let right_moves = if keep == 1 {
            vec![
                read_raw_drain_candidate(
                    &mut right_txn,
                    tree_id,
                    right_pk,
                    kept_right[0].0.clone(),
                    left_pk,
                )
                .await,
            ]
        } else {
            Vec::new()
        };
        let right_entries: Vec<_> = right_moves.iter().map(|m| m.entry()).collect();
        let right_outcome = topology::atomic_merge(
            &mut right_txn,
            tree_id,
            right_pk,
            topology::AtomicMergePlan::Leaf {
                snapshot_epoch: right_epoch,
                moves: &right_entries,
            },
            &[],
        )
        .await
        .expect("right merge");
        assert!(matches!(
            right_outcome,
            topology::AtomicMergeOutcome::Completed { .. }
        ));

        left_txn.commit().await.expect("first merge commits");
        let error = right_txn
            .commit()
            .await
            .expect_err("second merge conflicts on witness/parent");
        assert_eq!(error.kind(), ErrorKind::RetryableAbort);

        // `right_pk` survived as Ready and keeps accepting inserts; collapsing
        // the single-child root promotes it cleanly.
        assert_eq!(
            state_of(&backend, &manifest, &key, right_pk).await,
            Some(PartitionTransition::Ready)
        );
        assert_eq!(
            merge::advance(&backend, &manifest, tree_id, root, &retry())
                .await
                .expect("collapse root"),
            merge::Advance::Completed
        );
        assert_eq!(root_of(&backend, &manifest, &key).await, right_pk);
        insert_records(&index, &mut records, &[(40, 1.5)]).await;
        assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_delete_aborts_staged_merge_and_retry_completes_remaining() {
    let backend = backend();
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        left: source,
        right: target,
        mut records,
        ..
    } = seeded_two_leaf_tree(&backend, 13, 32, 33).await;
    let kept = trim_leaf(&index, &backend, &manifest, &key, source, 12, &mut records).await;
    let snapshot_epoch = header_of(&backend, &manifest, &key, source)
        .await
        .expect("source")
        .cache_epoch();

    let mut attempt = write_txn(&backend, &manifest).await;
    let mut moves = Vec::with_capacity(kept.len());
    for (id, _) in &kept {
        moves.push(
            read_raw_drain_candidate(&mut attempt, tree_id, source, id.clone(), target).await,
        );
    }
    let entries: Vec<_> = moves.iter().map(|m| m.entry()).collect();
    let outcome = topology::atomic_merge(
        &mut attempt,
        tree_id,
        source,
        topology::AtomicMergePlan::Leaf {
            snapshot_epoch,
            moves: &entries,
        },
        &[],
    )
    .await
    .expect("stage atomic merge");
    assert!(matches!(
        outcome,
        topology::AtomicMergeOutcome::Completed { .. }
    ));

    // A concurrent delete of a record in `source` conflicts on `LeafCounter`
    // and `RecordLocation`, aborting the staged atomic merge.
    let victim = kept[0].0.clone();
    assert!(index.delete(victim.clone()).await.expect("delete"));
    records.retain(|(id, _)| id != &victim);
    let error = attempt.commit().await.expect_err("delete conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // Re-running `merge::advance` plans from the fresh snapshot and moves all
    // 11 remaining entries in one transaction.
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, source, &retry())
            .await
            .expect("retried atomic merge"),
        merge::Advance::Completed
    );
    assert_eq!(header_of(&backend, &manifest, &key, source).await, None);
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_target_transition_aborts_atomic_merge_and_retry_reselects() {
    let backend = backend();
    let ThreeLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        right,
        left_a,
        left_b,
        mut records,
        ..
    } = three_leaf_tree(&backend).await;

    insert_records(
        &index,
        &mut records,
        &[
            (20, 0.1),
            (21, 0.2),
            (22, 0.3),
            (23, 0.9),
            (24, 1.1),
            (25, 1.3),
        ],
    )
    .await;
    let mut split_target = None;
    for leaf in [left_a, left_b] {
        if header_of(&backend, &manifest, &key, leaf)
            .await
            .expect("leaf header")
            .entry_count()
            > 4
        {
            split_target = Some(leaf);
            break;
        }
    }
    let split_target = split_target.expect("one leaf above the maximum");
    let other_target = if split_target == left_a {
        left_b
    } else {
        left_a
    };

    let kept = trim_leaf(&index, &backend, &manifest, &key, right, 1, &mut records).await;
    let snapshot_epoch = header_of(&backend, &manifest, &key, right)
        .await
        .expect("right")
        .cache_epoch();

    // Stage an atomic merge targeting `split_target`, then concurrently expose
    // a split on `split_target` so the staged merge aborts.
    let mut attempt = write_txn(&backend, &manifest).await;
    let candidate = read_raw_drain_candidate(
        &mut attempt,
        tree_id,
        right,
        kept[0].0.clone(),
        split_target,
    )
    .await;
    let moves = [candidate.entry()];
    let outcome = topology::atomic_merge(
        &mut attempt,
        tree_id,
        right,
        topology::AtomicMergePlan::Leaf {
            snapshot_epoch,
            moves: &moves,
        },
        &[],
    )
    .await
    .expect("stage merge");
    assert!(matches!(
        outcome,
        topology::AtomicMergeOutcome::Completed { .. }
    ));

    let split_start = split::expose_targets(&backend, &manifest, tree_id, split_target, &retry())
        .await
        .expect("concurrent expose split");
    assert!(matches!(split_start, split::TargetExposure::Exposed { .. }));
    let error = attempt
        .commit()
        .await
        .expect_err("target transition conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // The retry reselects deterministically: the splitting target is skipped
    // and the entry moves to `other_target` in one transaction.
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, right, &retry())
            .await
            .expect("reselecting merge"),
        merge::Advance::Completed
    );
    assert_eq!(
        location_of(&backend, &manifest, &kept[0].0)
            .await
            .expect("location")
            .leaf(),
        other_target
    );
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    complete_split_via_advance(&backend, &manifest, &key, split_target).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_nearest_ready_target_wins_with_the_partition_key_tie_break() {
    for (centroid_a, centroid_b, expect_left_a) in
        [(100.0_f32, 6.0_f32, false), (4.0_f32, 6.0_f32, true)]
    {
        let backend = backend();
        let ThreeLeafTree {
            runtime,
            index,
            manifest,
            key,
            tree_id,
            root,
            right,
            left_a,
            left_b,
            mut records,
        } = three_leaf_tree(&backend).await;
        assert!(left_a < left_b);
        let expected = if expect_left_a { left_a } else { left_b };
        let kept = trim_leaf(&index, &backend, &manifest, &key, right, 1, &mut records).await;
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].1, 5.0);

        let k = TreeKeys::new(&manifest, tree_id);
        let mut txn = write_txn(&backend, &manifest).await;
        put_entries(
            &mut txn,
            [
                k.edge(root, left_a, centroid_a),
                k.edge(root, left_b, centroid_b),
            ],
        )
        .await;
        txn.commit().await.expect("commit edges");
        crate::support::topology_probe::sync_internal_digests(&backend, &manifest, &key, &[root])
            .await;

        assert_eq!(
            merge::advance(&backend, &manifest, tree_id, right, &retry())
                .await
                .expect("merge"),
            merge::Advance::Completed
        );
        assert_eq!(
            location_of(&backend, &manifest, &kept[0].0)
                .await
                .expect("location")
                .leaf(),
            expected,
            "centroids {centroid_a} vs {centroid_b}"
        );
        assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_target_may_cross_the_split_threshold_while_receiving() {
    let backend = backend();
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        left,
        right,
        mut records,
        ..
    } = two_leaf_tree(&backend).await;

    insert_records(&index, &mut records, &[(10, 3.5)]).await;
    assert_eq!(
        header_of(&backend, &manifest, &key, right)
            .await
            .expect("target header")
            .entry_count(),
        4
    );

    trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("merge"),
        merge::Advance::Completed
    );

    // The target exceeds the maximum, stays Ready, and carries a Split hint.
    let target_header = header_of(&backend, &manifest, &key, right)
        .await
        .expect("target header");
    assert_eq!(target_header.entry_count(), 5);
    assert_eq!(target_header.state(), PartitionState::Ready);
    assert!(hint_of(&backend, &manifest, &key, right).await);
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    complete_split_via_advance(&backend, &manifest, &key, right).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Eligibility guards and stall behavior (underfull Ready stays writable).
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_handles_ineligible_and_stalled_sources_without_blocking_writes() {
    let backend = backend();
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        left,
        right,
        mut records,
        ..
    } = two_leaf_tree(&backend).await;

    // At or above the minimum: idle.
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, right, &retry())
            .await
            .expect("above min"),
        merge::Advance::Idle
    );

    // A DrainingSplit partition is not merge-eligible.
    insert_records(&index, &mut records, &[(10, 3.5), (11, 4.5), (12, 5.5)]).await;
    let split_start = split::expose_targets(&backend, &manifest, tree_id, right, &retry())
        .await
        .expect("expose split");
    assert!(matches!(split_start, split::TargetExposure::Exposed { .. }));
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, right, &retry())
            .await
            .expect("draining split"),
        merge::Advance::Idle
    );

    // An under-minimum Ready leaf whose only sibling is DrainingSplit stalls
    // cleanly without leaving Ready, so foreground writes continue normally.
    trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("stalled"),
        merge::Advance::Stalled
    );
    assert_eq!(
        state_of(&backend, &manifest, &key, left).await,
        Some(PartitionTransition::Ready)
    );
    insert_records(&index, &mut records, &[(20, 1.9)]).await;
    assert_exact_membership(&backend, &manifest, &key, &records).await;

    // Unknown partition and level-1 root never merge.
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, pk(99), &retry())
            .await
            .expect("unknown"),
        merge::Advance::Idle
    );
    let empty_key = tree_key(2);
    let empty_tid = create_committed_tree(&backend, &manifest, &empty_key).await;
    assert_eq!(
        merge::advance(&backend, &manifest, empty_tid, pk(1), &retry())
            .await
            .expect("empty level-1 root"),
        merge::Advance::Idle
    );

    // Once the split publishes Ready targets, trimming `left` again merges cleanly.
    complete_split_via_advance(&backend, &manifest, &key, right).await;
    trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("merge after split"),
        merge::Advance::Completed
    );
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Fail-closed corruption and boundary paths.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_merge_fails_closed_on_missing_edge_and_resolves_stale_parent_hint() {
    let backend = backend();
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        root,
        left,
        mut records,
        ..
    } = two_leaf_tree(&backend).await;
    trim_leaf(&index, &backend, &manifest, &key, left, 0, &mut records).await;
    let k = TreeKeys::new(&manifest, tree_id);

    // Missing incoming edge: delete `ChildEntry(root, left)`.
    let mut txn = write_txn(&backend, &manifest).await;
    txn.delete(k.edge_key(root, left))
        .await
        .expect("delete edge");
    txn.commit().await.expect("commit");
    let error = merge::advance(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect_err("missing incoming edge");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    runtime.shutdown().await.expect("shutdown");

    // Stale parent hint: move `left` under a new level-2 internal `pk(6)`
    // beneath a level-3 root while `left.parent_hint` still points at `root`.
    let backend2 = crate::support::topology_probe::backend();
    let (runtime2, _index2, manifest2, key2) = open_index(&backend2, config(2, 4)).await;
    let tid2 = create_committed_tree(&backend2, &manifest2, &key2).await;
    let k2 = TreeKeys::new(&manifest2, tid2);
    let mut txn = write_txn(&backend2, &manifest2).await;
    put_entries(
        &mut txn,
        [
            k2.ready_header(pk(1), 3, 2),
            k2.ready_header(pk(6), 2, 2),
            k2.ready_header(pk(7), 2, 1),
            k2.edge(pk(1), pk(6), 0.0),
            k2.edge(pk(1), pk(7), 10.0),
            k2.edge(pk(6), pk(2), 0.0),
            k2.edge(pk(6), pk(3), 10.0),
            // `k2.ready_header` sets `parent_hint = Some(pk(1))` — stale for
            // `pk(2)` whose real parent is `pk(6)`.
            k2.ready_header(pk(2), 1, 0),
            k2.ready_header(pk(3), 1, 3),
        ],
    )
    .await;
    txn.commit().await.expect("commit depth-3 shape");

    let mut txn = write_txn(&backend2, &manifest2).await;
    let outcome = topology::atomic_merge(
        &mut txn,
        tid2,
        pk(2),
        topology::AtomicMergePlan::Leaf {
            snapshot_epoch: 0,
            moves: &[],
        },
        &[],
    )
    .await
    .expect("stale hint resolves through level walk");
    assert!(
        matches!(
            outcome,
            topology::AtomicMergeOutcome::Completed {
                updated_parent: (parent, _, _),
                ..
            } if parent == pk(6)
        ),
        "{outcome:?}"
    );
    txn.commit().await.expect("commit stale-hint merge");
    runtime2.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_fails_closed_when_count_disagrees_with_entries() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(2, 4)).await;

    // A Ready non-root leaf whose count claims 1 while its entry range is empty.
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);
    let mut txn = write_txn(&backend, &manifest).await;
    put_entries(
        &mut txn,
        [
            k.ready_header(pk(1), 2, 2),
            k.edge(pk(1), pk(2), 0.0),
            k.edge(pk(1), pk(3), 10.0),
            k.ready_header(pk(2), 1, 1),
            k.ready_header(pk(3), 1, 3),
        ],
    )
    .await;
    txn.commit().await.expect("commit fixture");

    let error = merge::advance(&backend, &manifest, tree_id, pk(2), &retry())
        .await
        .expect_err("positive count with empty entry range is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_fails_closed_on_malformed_vector_record_and_corrupt_header() {
    let backend = backend();
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        left,
        mut records,
        ..
    } = two_leaf_tree(&backend).await;
    let kept = trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;

    // Malformed VectorRecord fails closed during planning without mutating `left`.
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::record_key(manifest.logical_index_id(), &kept[0].0).expect("record key")),
        Bytes::from_static(b"invalid"),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");

    let error = merge::advance(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect_err("malformed vector record");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    assert_eq!(
        state_of(&backend, &manifest, &key, left).await,
        Some(PartitionTransition::Ready)
    );

    // Corrupt Header bytes fail closed.
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(
            manifest.logical_index_id(),
            tree_id,
            pk(99),
        )),
        Bytes::from_static(b"invalid-header"),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");
    let error = merge::advance(&backend, &manifest, tree_id, pk(99), &retry())
        .await
        .expect_err("corrupt header");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_on_a_dropped_index_reports_index_not_found() {
    let backend = backend();
    let (runtime, _index, manifest, _key) = open_index(&backend, config(2, 4)).await;
    runtime.drop_index("index").await.expect("drop");

    let error = merge::advance(&backend, &manifest, tid(2), pk(1), &retry())
        .await
        .expect_err("dropped index rejects maintenance");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn string_field_atomic_merge_commits_in_one_txn_with_actual_bytes() {
    let backend = MemoryBackend::with_test_config(TestConfig::new(
        HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 100_000,
        },
        AdmissionBudget {
            max_mutations: 512,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 64,
        },
    ));
    let cfg = IndexConfig::new(1, Metric::L2)
        .expect("config")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("bucket"),
            FieldSchema::new("label", DataType::String).expect("label"),
            FieldSchema::new("extra_a", DataType::String).expect("extra_a"),
            FieldSchema::new("extra_b", DataType::String).expect("extra_b"),
            FieldSchema::new("extra_c", DataType::String).expect("extra_c"),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("tree key")
        .with_leaf_partition_entries(25, 64)
        .expect("bounds");
    let (runtime, index, manifest, key) = open_index(&backend, cfg).await;

    for n in 0..65_u8 {
        index
            .insert(
                Record::new(
                    rid(n),
                    vec![f32::from(n)],
                    vec![
                        Value::I64(1),
                        Value::String(format!("t{n}")),
                        Value::String(format!("a{n}")),
                        Value::String(format!("b{n}")),
                        Value::String(format!("c{n}")),
                    ],
                )
                .expect("record"),
            )
            .await
            .expect("insert");
    }
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let (left, _right, _) = complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;

    let mut ids = leaf_member_ids(&backend, &manifest, &key, left).await;
    while ids.len() > 24 {
        let id = ids.pop_first().expect("member");
        assert!(index.delete(id).await.expect("delete"));
    }

    let ops_before = backend.operation_counts();
    let outcome = merge::advance(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect("single-txn string-field atomic merge");
    let ops_after = backend.operation_counts();
    assert_eq!(outcome, merge::Advance::Completed);
    assert_eq!(ops_after.begin_write - ops_before.begin_write, 1);
    assert_eq!(header_of(&backend, &manifest, &key, left).await, None);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_merge_moving_a_record_aborts_its_staged_foreground_write() {
    for write in [StagedWrite::Delete, StagedWrite::MoveToBucket2] {
        let backend = backend();
        let (runtime, index, manifest, key) = open_index(&backend, config(2, 4)).await;
        let mut records = seed_records(&index, 1, 6).await;
        let (left, _right, _) = complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
        let kept = trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
        let (victim, x) = kept[0].clone();
        let fg = stage_foreground_write(&index, &backend, &manifest, &victim, x, write).await;

        let outcomes = drive_merge_to_completion(&backend, &manifest, &key, left).await;
        assert_eq!(outcomes, vec![merge::Advance::Completed]);
        let error = fg.commit().await.expect_err("the merge moved the record");
        assert_eq!(error.kind(), ErrorKind::RetryableAbort, "{write:?}");

        match write {
            StagedWrite::Delete => assert!(index.delete(victim.clone()).await.expect("retry")),
            StagedWrite::MoveToBucket2 => {
                index.upsert(record(&victim, x, 2)).await.expect("retry");
            }
        }
        records.retain(|(id, _)| id != &victim);
        assert_searchable(&backend, &manifest, &key, &records).await;
        let report = index
            .verify(VerifyOptions::default())
            .await
            .expect("verify");
        assert!(report.complete && report.issues.is_empty(), "{report:?}");
        runtime.shutdown().await.expect("shutdown");
    }
}

/// Deliberately corrupted index: an orphan Record Location makes a blind
/// foreground delete drive a leaf's count to zero while one live entry remains.
/// The atomic merge's zero-count entry probe fails closed instead of
/// range-clearing the live entry.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_merge_of_a_zero_count_leaf_with_a_live_entry_fails_closed() {
    let backend = backend();
    let (runtime, index, manifest, key) = open_index(&backend, config(2, 4)).await;
    let mut records = seed_records(&index, 1, 6).await;
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let (left, _right, _) = complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
    plant_orphan_record(
        &backend,
        &manifest,
        &rid(99),
        RecordLocation::new(tree_id, left),
    )
    .await;
    assert!(index.delete(rid(99)).await.expect("blind delete"));
    let header = header_of(&backend, &manifest, &key, left)
        .await
        .expect("source");
    assert_eq!(header.entry_count(), 0, "one live entry, zero count");
    assert!(header.parent_hint().is_some());

    let error = merge::advance(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect_err("zero count with a live entry");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    assert_eq!(
        leaf_member_ids(&backend, &manifest, &key, left).await.len(),
        1,
        "the live entry is not cleared"
    );
    assert_eq!(
        state_of(&backend, &manifest, &key, left).await,
        Some(PartitionTransition::Ready)
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn contended_internal_merge_collapses_retry_onto_single_nearest_ready_peer() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(3, 6)).await;
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);

    // Level-3 root `pk(1)` owns three level-2 internals: `pk(2)` at 0.0,
    // undersized `pk(3)` (< min 3) at 4.0 holding children `pk(10)` (1.0) and
    // `pk(11)` (7.0), and `pk(4)` at 10.0. On attempt 0, `pk(10)` routes to
    // `pk(2)` and `pk(11)` routes to `pk(4)`; after an abort forces a retry,
    // both children collapse onto the single nearest peer of their mean (4.0),
    // which is `pk(2)` (0.0 vs 10.0).
    let mut txn = write_txn(&backend, &manifest).await;
    put_entries(
        &mut txn,
        [
            k.ready_header(pk(1), 3, 3),
            k.edge(pk(1), pk(2), 0.0),
            k.edge(pk(1), pk(3), 4.0),
            k.edge(pk(1), pk(4), 10.0),
            k.ready_header(pk(2), 2, 1),
            k.edge(pk(2), pk(8), 0.0),
            k.ready_header(pk(3), 2, 2),
            k.edge(pk(3), pk(10), 1.0),
            k.edge(pk(3), pk(11), 7.0),
            k.ready_header(pk(4), 2, 1),
            k.edge(pk(4), pk(9), 10.0),
            k.ready_header(pk(8), 1, 0),
            k.ready_header(pk(9), 1, 0),
            k.ready_header(pk(10), 1, 0),
            k.ready_header(pk(11), 1, 0),
        ],
    )
    .await;
    txn.commit().await.expect("commit tree");

    backend.push_fault(CommitFault::Abort).expect("push abort");
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, pk(3), &retry())
            .await
            .expect("contended internal merge retries onto single target"),
        merge::Advance::Completed
    );
    assert_eq!(header_of(&backend, &manifest, &key, pk(3)).await, None);
    assert!(
        edge_of(&backend, &manifest, &key, pk(2), pk(10))
            .await
            .is_some()
    );
    assert!(
        edge_of(&backend, &manifest, &key, pk(2), pk(11))
            .await
            .is_some()
    );
    assert!(
        edge_of(&backend, &manifest, &key, pk(4), pk(11))
            .await
            .is_none()
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_merge_of_a_zero_count_internal_with_a_live_child_fails_closed() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(2, 4)).await;
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);

    // `pk(2)` claims count 0 while holding a stray ChildEntry `pk(10)`.
    let mut txn = write_txn(&backend, &manifest).await;
    put_entries(
        &mut txn,
        [
            k.ready_header(pk(1), 3, 2),
            k.edge(pk(1), pk(2), 0.0),
            k.edge(pk(1), pk(3), 10.0),
            k.ready_header(pk(2), 2, 0),
            k.ready_header(pk(3), 2, 1),
            k.edge(pk(3), pk(11), 10.0),
            k.ready_header(pk(10), 1, 0),
            k.ready_header(pk(11), 1, 0),
        ],
    )
    .await;
    // Write the stray edge directly so `pk(2)`'s header keeps count 0.
    put_entries(&mut txn, [k.edge(pk(2), pk(10), 0.0)]).await;
    txn.commit().await.expect("commit corrupt internal");

    let error = merge::advance(&backend, &manifest, tree_id, pk(2), &retry())
        .await
        .expect_err("zero-count internal with stray child");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    assert!(
        edge_of(&backend, &manifest, &key, pk(2), pk(10))
            .await
            .is_some(),
        "the stray child entry is not cleared"
    );
    runtime.shutdown().await.expect("shutdown");
}
