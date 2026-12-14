//! Searchable merge state machine contract tests.
//!
//! Every committed merge phase must stay searchable and preserve exact
//! membership; each bounded drain batch reselects the nearest Ready same-level
//! target with no persisted target or cursor; completion uses the exact zero
//! count and removes the source's incoming reference and prefix without
//! touching any target state; stalls never revert to Ready; crashes and
//! conflicts at every transition are covered (ADR 0008).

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
use ktann::storage::values::{
    IndexManifest, LeafEntry, PartitionHeader, PartitionState, PartitionTransition, RecordLocation,
};
use ktann::storage::{WriteLogicalTxn, topology};

use crate::support::builders::{
    LeafMove, create_committed_tree, pk, tid, tree_id_of, tree_key, write_txn,
};
use crate::support::oracle::{Model, ModelRecord};
use crate::support::topology_probe::{
    StagedWrite, TreeKeys, assert_exact_membership, assert_fault_kind, assert_searchable, backend,
    config, drive_merge_to_completion, drive_split_to_completion, edge_of, header_of, hint_of,
    leaf_entry_of, leaf_member_ids, location_of, make_runtime, plant_orphan_record, put_entries,
    reachable_leaves, record, retry, rid, root_of, scan_child_entries, scan_leaf_entries,
    seed_records, stage_drained_branch, stage_foreground_write, state_of,
};
use crate::support::{CommitFault, MemoryBackend, TestConfig, audit, read_manifest};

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

/// Drives `split::advance` to completion and returns `(left, right, parent)`.
async fn complete_split_via_advance(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> (PartitionKey, PartitionKey, Option<PartitionKey>) {
    let outcomes = drive_split_to_completion(backend, manifest, key, partition).await;
    match outcomes.last() {
        Some(&split::Advance::Completed {
            left,
            right,
            parent,
        }) => (left, right, parent),
        other => panic!("expected Completed, got {other:?}"),
    }
}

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

/// Begins a merge on `source` and asserts `MergeStart::Started`.
async fn start_merge(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
) {
    assert_eq!(
        merge::begin_merge(backend, manifest, tree_id, source, &retry())
            .await
            .expect("begin"),
        topology::MergeStart::Started
    );
}

/// Completes a drained merge on `source` and asserts finalization.
async fn finish_merge(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
) {
    assert!(matches!(
        merge::complete_merge(backend, manifest, tree_id, source, &retry())
            .await
            .expect("complete"),
        topology::FinalizeMergeOutcome::Finalized { .. }
    ));
}

/// MemoryBackend whose `max_mutations = 29` fits exactly eight leaf merge moves
/// across two distinct targets (`1 source Leaf Counter + 2 * 2 target keys +
/// 8 * 3 entry moves = 29`; nine entries need `32`).
fn backend_with_eight_entry_merge_budget() -> MemoryBackend {
    MemoryBackend::with_test_config(TestConfig::new(
        HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 100_000,
        },
        AdmissionBudget {
            max_mutations: 29,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        },
    ))
}

/// Locks `source` and all distinct merge target Headers in `txn` and delegates
/// to [`topology::relocate_raw_leaf_entries`].
async fn relocate_merge_leaf<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    moves: &[LeafMove],
) -> ktann::api::Result<(usize, Vec<PartitionKey>)> {
    let index = manifest.logical_index_id();
    let source_header =
        topology::header_for_update(txn, index, tree_id, source, topology::Fence::Structure)
            .await?
            .expect("source header");
    let targets: Vec<PartitionKey> = moves.iter().map(|entry| entry.target).collect();
    let locked = topology::lock_ready_targets(txn, tree_id, source, source_header, &targets)
        .await?
        .expect("Ready merge targets");
    let moves: Vec<_> = moves.iter().map(LeafMove::entry).collect();
    topology::relocate_raw_leaf_entries(txn, tree_id, &locked, &moves).await
}

/// Reads one raw leaf drain candidate, protecting its Record Location, inside
/// the caller's transaction.
async fn read_raw_drain_candidate<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    leaf: PartitionKey,
    id: Bytes,
    target: PartitionKey,
    dimension: usize,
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
    debug_assert_eq!(routing.len(), dimension);
    LeafMove {
        record_id: id,
        raw_leaf_entry,
        target,
        routing,
    }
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

/// A wide-config fixture with the middle leaf (by entry x-order) begun as a
/// merge source: exactly twelve source entries and two Ready targets with
/// their persisted routing centroids. The default budget drains the
/// below-minimum source in one batch; `backend_with_eight_entry_merge_budget`
/// bounds the batch to eight entries for two-batch reselection coverage.
struct MiddleLeafMerge {
    runtime: Runtime<MemoryBackend>,
    index: Index<MemoryBackend>,
    manifest: IndexManifest,
    key: TreeKey,
    tree_id: TreeId,
    records: Vec<(Bytes, f32)>,
    source: PartitionKey,
    targets: [(PartitionKey, f32); 2],
    kept: Vec<(Bytes, f32)>,
}

async fn begin_middle_leaf_merge(backend: &MemoryBackend) -> MiddleLeafMerge {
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
    start_merge(backend, &manifest, tree_id, source).await;
    MiddleLeafMerge {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        records,
        source,
        targets,
        kept,
    }
}

/// Builds a committed two-leaf tree with `left` trimmed below the minimum — a
/// merge-eligible leaf — and returns its manifest, key, tree ID, and source leaf.
async fn seed_mergeable_leaf(
    backend: &MemoryBackend,
) -> (IndexManifest, TreeKey, TreeId, PartitionKey) {
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        left,
        mut records,
        ..
    } = two_leaf_tree(backend).await;
    trim_leaf(&index, backend, &manifest, &key, left, 1, &mut records).await;
    runtime.shutdown().await.expect("shutdown");
    (manifest, key, tree_id, left)
}

/// Builds a committed merge drained to exact zero: `left` is Merging with an
/// empty entry range, ready for completion.
async fn seed_drained_merge(
    backend: &MemoryBackend,
) -> (
    IndexManifest,
    TreeKey,
    TreeId,
    PartitionKey,
    PartitionKey,
    PartitionKey,
    Vec<(Bytes, f32)>,
) {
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
    trim_leaf(&index, backend, &manifest, &key, left, 1, &mut records).await;
    start_merge(backend, &manifest, tree_id, left).await;
    assert_eq!(
        merge::drain_batch(backend, &manifest, tree_id, left, &retry())
            .await
            .expect("drain"),
        merge::DrainStep::Drained {
            moved: 1,
            remaining: 0,
        }
    );
    runtime.shutdown().await.expect("shutdown");
    (manifest, key, tree_id, root, left, right, records)
}

/// Installs a drained non-root merge fixture: root PK 1 at level 2 with leaf
/// children PK 2 (the drained Merging source) and PK 3 (Ready). Returns the
/// tree's `TreeId` after committing the fixture.
async fn seed_completable_non_root_merge(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> TreeId {
    let tree_id = create_committed_tree(backend, manifest, key).await;

    let mut txn = write_txn(backend, manifest).await;
    stage_drained_branch(&mut txn, manifest, tree_id, PartitionTransition::Merging).await;
    txn.commit().await.expect("commit fixture");
    tree_id
}

// ---------------------------------------------------------------------------
// Bounded batching, per-entry target reselection, and verbatim entry copies.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_moves_bounded_batches_to_per_entry_reselected_targets() {
    // The small admission budget bounds each merge batch to eight entries, so
    // the twelve-entry source drains in two batches (the default budget would
    // drain the below-minimum source in one).
    let backend = backend_with_eight_entry_merge_budget();
    let MiddleLeafMerge {
        runtime,
        index: _,
        manifest,
        key,
        tree_id,
        records,
        source,
        targets,
        kept,
    } = begin_middle_leaf_merge(&backend).await;

    // Snapshot the source entries and target authorities before draining to
    // prove verbatim field copies and exact count/epoch updates.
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

    // The first bounded batch moves the eight smallest entries; the second
    // moves the remaining four.
    let first = merge::drain_batch(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("first batch");
    assert_eq!(
        first,
        merge::DrainStep::Drained {
            moved: 8,
            remaining: 4
        }
    );
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    let mut kept_by_id = kept.clone();
    kept_by_id.sort_by(|left, right| left.0.cmp(&right.0));
    for (position, (id, x)) in kept_by_id.iter().enumerate() {
        let location = location_of(&backend, &manifest, id)
            .await
            .expect("location");
        if position < 8 {
            assert_eq!(
                location.leaf(),
                expected_target(*x, &targets),
                "the nearest Ready target receives the entry"
            );
        } else {
            assert_eq!(location.leaf(), source, "not yet drained");
        }
    }

    let second = merge::drain_batch(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("second batch");
    assert_eq!(
        second,
        merge::DrainStep::Drained {
            moved: 4,
            remaining: 0
        }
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
                // Fields move verbatim; the code is re-encoded for the target.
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

    finish_merge(&backend, &manifest, tree_id, source).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Lifecycle: an internal (Child Entry) merge.
// ---------------------------------------------------------------------------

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
        assert_eq!(outcomes.last(), Some(&merge::Advance::Completed));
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_internal_merge_moves_child_entries_and_removes_the_source() {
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

    // Begin marks only the internal Merging; its incoming edge stays.
    let start = merge::begin_merge(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("begin");
    assert_eq!(start, topology::MergeStart::Started);
    assert_eq!(
        state_of(&backend, &manifest, &key, source).await,
        Some(PartitionTransition::Merging)
    );
    let root = root_of(&backend, &manifest, &key).await;
    assert!(
        edge_of(&backend, &manifest, &key, root, source)
            .await
            .is_some()
    );
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    // The drain moves the one Child Entry to the other Ready level-2
    // internal — no Record Location or Vector Record work.
    let step = merge::drain_batch(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("drain");
    assert_eq!(
        step,
        merge::DrainStep::Drained {
            moved: 1,
            remaining: 0
        }
    );
    assert_eq!(
        edge_of(&backend, &manifest, &key, source, remaining_child).await,
        None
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
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    // Completion removes the source's incoming edge and its prefix.
    let completed = merge::complete_merge(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("complete");
    assert!(matches!(
        completed,
        topology::FinalizeMergeOutcome::Finalized { .. }
    ));
    assert_eq!(edge_of(&backend, &manifest, &key, root, source).await, None);
    let root_header = header_of(&backend, &manifest, &key, root)
        .await
        .expect("root header");
    assert_eq!(root_header.entry_count(), 1);
    assert_eq!(root_header.level(), 3, "the root never collapses");
    assert_eq!(header_of(&backend, &manifest, &key, source).await, None);
    assert_eq!(state_of(&backend, &manifest, &key, source).await, None);
    assert!(
        scan_child_entries(&backend, &manifest, &key, source)
            .await
            .is_empty()
    );
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_internal_merge_drains_into_a_peer_whose_children_merged_away() {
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
    start_merge(&backend, &manifest, tree_id, source).await;

    // The witness's leaves merge away into the source's remaining leaf,
    // leaving the only other level-2 partition Ready without children.
    for (child, _) in scan_child_entries(&backend, &manifest, &key, other).await {
        let ids = leaf_member_ids(&backend, &manifest, &key, child).await;
        delete_ids(&index, &mut records, ids).await;
        let outcomes = drive_merge_to_completion(&backend, &manifest, &key, child).await;
        assert_eq!(outcomes.last(), Some(&merge::Advance::Completed));
    }
    let emptied = header_of(&backend, &manifest, &key, other)
        .await
        .expect("other header");
    assert_eq!(
        (emptied.state(), emptied.entry_count()),
        (PartitionState::Ready, 0)
    );

    // The drain refills the childless peer, so the level recovers and
    // writes descend again.
    let outcomes = drive_merge_to_completion(&backend, &manifest, &key, source).await;
    assert_eq!(outcomes.last(), Some(&merge::Advance::Completed));
    assert!(
        edge_of(&backend, &manifest, &key, other, remaining_child)
            .await
            .is_some()
    );
    insert_records(&index, &mut records, &[(40, 2.0)]).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Lifecycle: completion under both backend capability branches.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completion_removes_exactly_the_source_prefix_with_range_clear() {
    {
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

        start_merge(&backend, &manifest, tree_id, left).await;
        assert_eq!(
            merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
                .await
                .expect("drain"),
            merge::DrainStep::Drained {
                moved: 1,
                remaining: 0,
            }
        );

        let keys_before = backend.db_key_count();
        let completed = merge::complete_merge(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("complete");
        assert!(matches!(
            completed,
            topology::FinalizeMergeOutcome::Finalized { .. }
        ));
        // Exactly the source's three fixed metadata keys — Header, Leaf
        // Counter, and LeafCenter — plus its incoming Child Entry and retired
        // MaintenanceHint are removed (-5), while the parent records one
        // `ChildDelta` epoch entry for the removed child (+1) => net -4 keys.
        assert_eq!(
            backend.db_key_count(),
            keys_before - 4,
            "source prefix, incoming edge, and hint are removed while parent appends one ChildDelta"
        );
        assert_eq!(edge_of(&backend, &manifest, &key, root, left).await, None);
        assert_eq!(header_of(&backend, &manifest, &key, left).await, None);
        assert_eq!(state_of(&backend, &manifest, &key, left).await, None);
        // The target's authority values are untouched.
        let target_header = header_of(&backend, &manifest, &key, right)
            .await
            .expect("target header");
        assert_eq!(target_header.state(), PartitionState::Ready);
        assert_eq!(target_header.entry_count(), 4);
        assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

        runtime.shutdown().await.expect("shutdown");
    }
}

// ---------------------------------------------------------------------------
// Rediscovery: advance alone converges a cold merge; completed steps are no-ops.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn advance_rediscovers_and_converges_a_cold_merge() {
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

    // No worker has run: a quiet undersized Ready leaf completes atomically in
    // one advance pass without entering Merging.
    let completed = merge::advance(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect("advance");
    assert_eq!(completed, merge::Advance::Completed);
    assert_eq!(header_of(&backend, &manifest, &key, left).await, None);
    assert_eq!(state_of(&backend, &manifest, &key, left).await, None);
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    // A competing or recovering worker that re-drives any step on the removed
    // merge source observes a graceful no-op, never a spurious Corruption.
    assert_eq!(
        merge::begin_merge(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("begin"),
        topology::MergeStart::NotEligible
    );
    assert_eq!(
        merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("drain"),
        merge::DrainStep::SourceAdvanced
    );
    assert_eq!(
        merge::complete_merge(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("complete"),
        topology::FinalizeMergeOutcome::AlreadyCompleted
    );
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("advance"),
        merge::Advance::Idle
    );

    // Mid-merge rediscovery: an already-Merging partition drains and completes
    // on the next advance pass.
    let backend2 = crate::support::topology_probe::backend();
    let TwoLeafTree {
        runtime: runtime2,
        index: index2,
        manifest: manifest2,
        key: key2,
        tree_id: tree_id2,
        left: left2,
        records: mut records2,
        ..
    } = two_leaf_tree(&backend2).await;
    trim_leaf(
        &index2,
        &backend2,
        &manifest2,
        &key2,
        left2,
        1,
        &mut records2,
    )
    .await;
    assert_eq!(
        merge::begin_merge(&backend2, &manifest2, tree_id2, left2, &retry())
            .await
            .expect("begin"),
        topology::MergeStart::Started
    );
    assert_eq!(
        state_of(&backend2, &manifest2, &key2, left2).await,
        Some(PartitionTransition::Merging)
    );
    assert_searchable(&backend2, &manifest2, &key2, &records2).await;
    assert_eq!(
        merge::advance(&backend2, &manifest2, tree_id2, left2, &retry())
            .await
            .expect("advance merging"),
        merge::Advance::Completed
    );
    assert_eq!(header_of(&backend2, &manifest2, &key2, left2).await, None);
    assert_searchable_and_audited(&backend2, &manifest2, &key2, &records2).await;

    runtime2.shutdown().await.expect("shutdown");
    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Crash and unknown-outcome recovery at every transition.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn begin_merge_recovers_from_every_commit_outcome() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownNotApplied,
        CommitFault::UnknownApplied,
    ] {
        let backend = backend();
        let (manifest, key, tree_id, left) = seed_mergeable_leaf(&backend).await;

        backend.push_fault(fault).expect("push fault");
        let mut txn = write_txn(&backend, &manifest).await;
        let started = topology::begin_merge(&mut txn, tree_id, left)
            .await
            .expect("begin op");
        assert_eq!(started, topology::MergeStart::Started);
        let error = txn.commit().await.expect_err("injected fault");
        assert_fault_kind(fault, &error);

        // Re-driving observes exactly the committed outcome: either the merge
        // still needs to start, or the persisted Merging state is adopted.
        let mut retry_txn = write_txn(&backend, &manifest).await;
        let redriven = topology::begin_merge(&mut retry_txn, tree_id, left)
            .await
            .expect("redriven begin");
        match fault {
            CommitFault::UnknownApplied => assert_eq!(
                redriven,
                topology::MergeStart::AlreadyMerging,
                "the committed state is adopted, never restarted"
            ),
            _ => assert_eq!(
                redriven,
                topology::MergeStart::Started,
                "nothing was applied, so the merge starts"
            ),
        }
        retry_txn.commit().await.expect("retry commits");

        assert_eq!(
            state_of(&backend, &manifest, &key, left).await,
            Some(PartitionTransition::Merging)
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_recovers_from_unknown_outcomes_without_losing_membership() {
    for fault in [CommitFault::UnknownNotApplied, CommitFault::UnknownApplied] {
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
        trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
        start_merge(&backend, &manifest, tree_id, left).await;

        // The batch's commit reports an unknown outcome; it may or may not
        // have applied.
        backend.push_fault(fault).expect("push fault");
        let error = merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect_err("unknown outcome");
        assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
        // Never retried blindly; rediscovery observes the persisted state.
        assert_searchable(&backend, &manifest, &key, &records).await;
        let redriven = merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("redriven drain");
        match fault {
            CommitFault::UnknownApplied => assert_eq!(
                redriven,
                merge::DrainStep::Drained {
                    moved: 0,
                    remaining: 0
                },
                "the applied batch stands; nothing is left to move"
            ),
            _ => assert_eq!(
                redriven,
                merge::DrainStep::Drained {
                    moved: 1,
                    remaining: 0
                },
                "nothing was applied, so the batch moves the entry"
            ),
        }
        finish_merge(&backend, &manifest, tree_id, left).await;
        assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_recovers_from_every_commit_outcome() {
    {
        for fault in [
            CommitFault::Abort,
            CommitFault::UnknownNotApplied,
            CommitFault::UnknownApplied,
        ] {
            let backend = backend();
            let (manifest, key, tree_id, root, left, right, records) =
                seed_drained_merge(&backend).await;

            backend.push_fault(fault).expect("push fault");
            let mut txn = write_txn(&backend, &manifest).await;
            let completed = topology::finalize_merge(&mut txn, tree_id, left)
                .await
                .expect("finalize op");
            assert!(matches!(
                completed,
                topology::FinalizeMergeOutcome::Finalized { .. }
            ));
            let error = txn.commit().await.expect_err("injected fault");
            assert_fault_kind(fault, &error);

            // Re-driving observes the removed source and reports completion
            // whether or not the faulted commit applied.
            let mut retry_txn = write_txn(&backend, &manifest).await;
            let redriven = topology::finalize_merge(&mut retry_txn, tree_id, left)
                .await
                .expect("redriven finalize");
            match fault {
                CommitFault::UnknownApplied => {
                    assert_eq!(redriven, topology::FinalizeMergeOutcome::AlreadyCompleted);
                }
                _ => assert!(matches!(
                    redriven,
                    topology::FinalizeMergeOutcome::Finalized { .. }
                )),
            }
            retry_txn.commit().await.expect("retry commits");

            // The completed topology stands: the source is gone, its incoming
            // edge is removed, and no target state changed.
            assert_eq!(header_of(&backend, &manifest, &key, left).await, None);
            assert_eq!(state_of(&backend, &manifest, &key, left).await, None);
            assert_eq!(edge_of(&backend, &manifest, &key, root, left).await, None);
            assert_eq!(
                header_of(&backend, &manifest, &key, right)
                    .await
                    .expect("target header")
                    .state(),
                PartitionState::Ready
            );
            assert_searchable_and_audited(&backend, &manifest, &key, &records).await;
        }
    }
}

// ---------------------------------------------------------------------------
// Conflicts abort bounded steps and retry from fresh snapshots.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_source_write_aborts_begin_merge() {
    let backend = backend();
    let (manifest, key, tree_id, left) = seed_mergeable_leaf(&backend).await;
    let k = TreeKeys::new(&manifest, tree_id);

    // A concurrent write to the source Header conflicts with begin's
    // update-protected authority reads.
    let mut attempt = write_txn(&backend, &manifest).await;
    let started = topology::begin_merge(&mut attempt, tree_id, left)
        .await
        .expect("begin op");
    assert_eq!(started, topology::MergeStart::Started);
    let header = header_of(&backend, &manifest, &key, left)
        .await
        .expect("header");
    let mut concurrent = write_txn(&backend, &manifest).await;
    put_entries(
        &mut concurrent,
        [k.header(
            left,
            1,
            header.entry_count(),
            header.cache_epoch() + 1,
            PartitionTransition::Ready,
        )],
    )
    .await;
    concurrent.commit().await.expect("concurrent commits");
    let error = attempt.commit().await.expect_err("begin conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // The retried begin observes the touched Header and starts: the count is
    // still below the minimum.
    let mut retried = write_txn(&backend, &manifest).await;
    let started = topology::begin_merge(&mut retried, tree_id, left)
        .await
        .expect("retried begin");
    assert_eq!(started, topology::MergeStart::Started);
    retried.commit().await.expect("retry commits");
    assert_eq!(
        state_of(&backend, &manifest, &key, left).await,
        Some(PartitionTransition::Merging)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_merge_starts_never_leave_a_level_without_a_ready_partition() {
    let backend = backend();
    let TwoLeafTree {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        left: left_pk,
        right: right_pk,
        mut records,
        ..
    } = two_leaf_tree(&backend).await;
    let kept_left = trim_leaf(&index, &backend, &manifest, &key, left_pk, 1, &mut records).await;
    let kept_right = trim_leaf(&index, &backend, &manifest, &key, right_pk, 1, &mut records).await;

    // Both undersized leaves observe the other as their only Ready peer in
    // the same snapshot; only one may become Merging.
    let mut left = write_txn(&backend, &manifest).await;
    let mut right = write_txn(&backend, &manifest).await;
    for (txn, source) in [(&mut left, left_pk), (&mut right, right_pk)] {
        assert_eq!(
            topology::begin_merge(txn, tree_id, source)
                .await
                .expect("begin"),
            topology::MergeStart::Started
        );
    }
    left.commit().await.expect("first merge start commits");
    let error = right.commit().await.expect_err("witness was taken");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);
    let mut retried = write_txn(&backend, &manifest).await;
    assert_eq!(
        topology::begin_merge(&mut retried, tree_id, right_pk)
            .await
            .expect("retried begin"),
        topology::MergeStart::NoReadyTarget
    );
    retried.rollback().await;
    assert_eq!(
        state_of(&backend, &manifest, &key, right_pk).await,
        Some(PartitionTransition::Ready)
    );

    // Emptying both leaves retires only the Merging one; the survivor keeps
    // accepting inserts.
    delete_ids(
        &index,
        &mut records,
        [kept_left[0].0.clone(), kept_right[0].0.clone()],
    )
    .await;
    finish_merge(&backend, &manifest, tree_id, left_pk).await;
    insert_records(&index, &mut records, &[(40, 1.5)]).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_merge_start_keeps_its_source_hinted_across_a_concurrent_hint_cleanup() {
    let backend = backend();
    let (manifest, key, tree_id, left) = seed_mergeable_leaf(&backend).await;
    let k = TreeKeys::new(&manifest, tree_id);

    let mut begin = write_txn(&backend, &manifest).await;
    assert_eq!(
        topology::begin_merge(&mut begin, tree_id, left)
            .await
            .expect("begin"),
        topology::MergeStart::Started
    );
    // A stale-hint cleanup that saw a transient in-bounds count commits first;
    // it protects only the leaf view, which the merge start does not write.
    let mut cleanup = write_txn(&backend, &manifest).await;
    cleanup.delete(k.hint_key(left)).await.expect("delete hint");
    cleanup.commit().await.expect("cleanup commits");
    begin.commit().await.expect("merge start commits");

    assert_eq!(
        state_of(&backend, &manifest, &key, left).await,
        Some(PartitionTransition::Merging)
    );
    assert!(hint_of(&backend, &manifest, &key, left).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_delete_conflicts_with_a_drain_batch_and_the_retry_skips_it() {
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
    trim_leaf(&index, &backend, &manifest, &key, source, 12, &mut records).await;
    start_merge(&backend, &manifest, tree_id, source).await;

    // The drain's update-protected Record Location read conflicts with a concurrent
    // delete of the same record.
    let victim = leaf_member_ids(&backend, &manifest, &key, source)
        .await
        .pop_first()
        .expect("a first entry");
    let mut attempt = write_txn(&backend, &manifest).await;
    let candidate = read_raw_drain_candidate(
        &mut attempt,
        tree_id,
        source,
        victim.clone(),
        target,
        manifest.config().dimension(),
    )
    .await;
    assert!(index.delete(victim.clone()).await.expect("delete"));
    records.retain(|(id, _)| id != &victim);
    relocate_merge_leaf(&mut attempt, &manifest, tree_id, source, &[candidate])
        .await
        .expect("relocate op");
    let error = attempt.commit().await.expect_err("delete conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // The retried batch skips the vanished entry: eleven remain, all move.
    let drained = merge::drain_batch(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("retried batch");
    assert_eq!(
        drained,
        merge::DrainStep::Drained {
            moved: 11,
            remaining: 0
        }
    );
    assert_searchable(&backend, &manifest, &key, &records).await;
    finish_merge(&backend, &manifest, tree_id, source).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_concurrent_target_transition_aborts_the_relocate_and_the_next_batch_reselects() {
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

    // Grow one left-side leaf past the maximum so it can begin a split.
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

    // The merge source is `right`, trimmed to one entry.
    let kept = trim_leaf(&index, &backend, &manifest, &key, right, 1, &mut records).await;
    start_merge(&backend, &manifest, tree_id, right).await;

    // A drain attempt relocating to the chosen target conflicts with the
    // target's concurrent transition out of Ready.
    let mut attempt = write_txn(&backend, &manifest).await;
    let candidate = read_raw_drain_candidate(
        &mut attempt,
        tree_id,
        right,
        kept[0].0.clone(),
        split_target,
        manifest.config().dimension(),
    )
    .await;
    relocate_merge_leaf(&mut attempt, &manifest, tree_id, right, &[candidate])
        .await
        .expect("relocate op");
    let split_start = split::expose_targets(&backend, &manifest, tree_id, split_target, &retry())
        .await
        .expect("concurrent expose split");
    assert!(matches!(split_start, split::TargetExposure::Exposed { .. }));
    let error = attempt
        .commit()
        .await
        .expect_err("the target transition conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // The next batch reselects deterministically: the splitting target is
    // skipped and the entry moves to the remaining Ready target.
    let step = merge::drain_batch(&backend, &manifest, tree_id, right, &retry())
        .await
        .expect("reselecting batch");
    assert_eq!(
        step,
        merge::DrainStep::Drained {
            moved: 1,
            remaining: 0
        }
    );
    assert_eq!(
        location_of(&backend, &manifest, &kept[0].0)
            .await
            .expect("location")
            .leaf(),
        other_target
    );
    finish_merge(&backend, &manifest, tree_id, right).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    // The interrupted split still converges on its own state machine.
    complete_split_via_advance(&backend, &manifest, &key, split_target).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Target reselection (ADR 0008).
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_target_leaving_ready_between_batches_is_skipped_by_reselection() {
    // The small admission budget splits the drain into two batches so the
    // target transition lands between them.
    let backend = backend_with_eight_entry_merge_budget();
    let MiddleLeafMerge {
        runtime,
        index,
        manifest,
        key,
        tree_id,
        mut records,
        source,
        targets,
        kept,
    } = begin_middle_leaf_merge(&backend).await;

    // The first batch moves the eight smallest entries to their nearest
    // Ready targets.
    let first = merge::drain_batch(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("first batch");
    assert_eq!(
        first,
        merge::DrainStep::Drained {
            moved: 8,
            remaining: 4
        }
    );

    // The remaining four entries' nearest target leaves Ready: it is grown
    // past the maximum and begins a split.
    let mut remaining = kept.clone();
    remaining.sort_by(|left, right| left.0.cmp(&right.0));
    let flip = expected_target(remaining[8].1, &targets);
    let other = if flip == targets[0].0 {
        targets[1].0
    } else {
        targets[0].0
    };
    let centroid = leaf_centroid(&backend, &manifest, &key, flip).await;
    for n in 0..16_u8 {
        let x = centroid - 2.0 + f32::from(n) * 0.5;
        let id = rid(100 + n);
        index.insert(record(&id, x, 1)).await.expect("insert");
        assert_eq!(
            location_of(&backend, &manifest, &id)
                .await
                .expect("location")
                .leaf(),
            flip,
            "the growth inserts land on the flipping target"
        );
        records.push((id, x));
    }
    let split_start = split::expose_targets(&backend, &manifest, tree_id, flip, &retry())
        .await
        .expect("expose split");
    assert!(matches!(split_start, split::TargetExposure::Exposed { .. }));

    // The next batch reselects: every remaining entry moves to the one
    // remaining Ready target, however near the splitting target's centroid.
    let second = merge::drain_batch(&backend, &manifest, tree_id, source, &retry())
        .await
        .expect("second batch");
    assert_eq!(
        second,
        merge::DrainStep::Drained {
            moved: 4,
            remaining: 0
        }
    );
    for (id, _) in &remaining[8..] {
        assert_eq!(
            location_of(&backend, &manifest, id)
                .await
                .expect("location")
                .leaf(),
            other,
            "a non-Ready target is skipped"
        );
    }
    finish_merge(&backend, &manifest, tree_id, source).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_nearest_ready_target_wins_with_the_partition_key_tie_break() {
    // (centroid_a for smaller PK `left_a`, centroid_b for larger PK `left_b`,
    // expect_left_a): first the plainly nearer target wins even with the larger
    // Partition Key, then an exact distance tie breaks to the smaller Partition Key.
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
        // The merge source is `right`, trimmed to its last entry (x = 5.0).
        let kept = trim_leaf(&index, &backend, &manifest, &key, right, 1, &mut records).await;
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].1, 5.0);

        // Craft the two targets' incoming-edge centroids: persisted centroids
        // are routing models, so overwriting them is a legal topology.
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

        start_merge(&backend, &manifest, tree_id, right).await;
        let step = merge::drain_batch(&backend, &manifest, tree_id, right, &retry())
            .await
            .expect("drain");
        assert_eq!(
            step,
            merge::DrainStep::Drained {
                moved: 1,
                remaining: 0
            }
        );
        assert_eq!(
            location_of(&backend, &manifest, &kept[0].0)
                .await
                .expect("location")
                .leaf(),
            expected,
            "centroids {centroid_a} vs {centroid_b}"
        );
        finish_merge(&backend, &manifest, tree_id, right).await;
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

    // Grow the target to exactly the maximum of four.
    insert_records(&index, &mut records, &[(10, 3.5)]).await;
    assert_eq!(
        header_of(&backend, &manifest, &key, right)
            .await
            .expect("target header")
            .entry_count(),
        4
    );

    trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
    start_merge(&backend, &manifest, tree_id, left).await;
    let step = merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect("drain");
    assert_eq!(
        step,
        merge::DrainStep::Drained {
            moved: 1,
            remaining: 0
        }
    );

    // The target now exceeds the maximum and stays Ready: crossing the split
    // threshold is legal and starts no split by itself.
    let target_header = header_of(&backend, &manifest, &key, right)
        .await
        .expect("target header");
    assert_eq!(target_header.entry_count(), 5);
    assert_eq!(target_header.state(), PartitionState::Ready);
    finish_merge(&backend, &manifest, tree_id, left).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    // A later split of the over-maximum target converges normally.
    complete_split_via_advance(&backend, &manifest, &key, right).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Foreground exhaustion, eligibility guards, and stall boundary checks.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreground_writes_fail_with_contention_exhausted_when_no_ready_target_remains() {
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
    let kept = trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
    start_merge(&backend, &manifest, tree_id, left).await;

    // The only same-level alternative leaves Ready.
    insert_records(&index, &mut records, &[(10, 3.5), (11, 4.5), (12, 5.5)]).await;
    let split_start = split::expose_targets(&backend, &manifest, tree_id, right, &retry())
        .await
        .expect("expose split");
    assert!(matches!(split_start, split::TargetExposure::Exposed { .. }));

    // Draining without a Ready target reports NoReadyTarget without reverting.
    assert_eq!(
        merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("stalled drain"),
        merge::DrainStep::NoReadyTarget
    );

    // An insert descending into the Merging leaf retries bounded and then
    // reports ContentionExhausted rather than growing the source.
    let error = index
        .insert(record(&rid(20), 1.9, 1))
        .await
        .expect_err("no Ready target");
    assert_eq!(error.kind(), ErrorKind::ContentionExhausted);
    // An upsert of a record located in the source cannot relocate either.
    let error = index
        .upsert(record(&kept[0].0, 2.5, 1))
        .await
        .expect_err("no Ready target");
    assert_eq!(error.kind(), ErrorKind::ContentionExhausted);
    assert_eq!(
        header_of(&backend, &manifest, &key, left)
            .await
            .expect("source header")
            .entry_count(),
        1,
        "the source never grows"
    );

    // An exact delete follows the stored location and works throughout.
    assert!(index.delete(kept[0].0.clone()).await.expect("delete"));
    records.retain(|(id, _)| id != &kept[0].0);
    assert_eq!(
        header_of(&backend, &manifest, &key, left)
            .await
            .expect("source header")
            .entry_count(),
        0
    );
    assert_exact_membership(&backend, &manifest, &key, &records).await;

    // Once the split publishes Ready targets, foreground writes succeed and
    // the stalled merge completes.
    complete_split_via_advance(&backend, &manifest, &key, right).await;
    insert_records(&index, &mut records, &[(20, 1.9)]).await;
    let step = merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect("drain");
    assert_eq!(
        step,
        merge::DrainStep::Drained {
            moved: 0,
            remaining: 0
        }
    );
    finish_merge(&backend, &manifest, tree_id, left).await;
    assert_searchable_and_audited(&backend, &manifest, &key, &records).await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn begin_reports_not_eligible_for_ineligible_sources() {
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

    // At or above the minimum: nothing to merge.
    assert_eq!(
        merge::begin_merge(&backend, &manifest, tree_id, right, &retry())
            .await
            .expect("begin"),
        topology::MergeStart::NotEligible
    );

    // An intermediate-state partition cannot start another structural change.
    insert_records(&index, &mut records, &[(10, 3.5), (11, 4.5), (12, 5.5)]).await;
    let split_start = split::expose_targets(&backend, &manifest, tree_id, right, &retry())
        .await
        .expect("expose split");
    assert!(matches!(split_start, split::TargetExposure::Exposed { .. }));
    assert_eq!(
        merge::begin_merge(&backend, &manifest, tree_id, right, &retry())
            .await
            .expect("begin"),
        topology::MergeStart::NotEligible
    );

    // An under-minimum leaf whose only sibling is non-Ready starts nothing.
    trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
    let before = state_of(&backend, &manifest, &key, left).await;
    assert_eq!(
        merge::begin_merge(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("begin"),
        topology::MergeStart::NoReadyTarget
    );
    assert_eq!(state_of(&backend, &manifest, &key, left).await, before);
    assert_eq!(
        merge::advance(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("advance"),
        merge::Advance::Stalled
    );

    // A partition that never existed has nothing to start.
    assert_eq!(
        merge::begin_merge(&backend, &manifest, tree_id, pk(99), &retry())
            .await
            .expect("begin"),
        topology::MergeStart::NotEligible
    );

    // A root below the minimum (here an empty committed root) never merges.
    let empty_key = tree_key(2);
    let empty_tid = create_committed_tree(&backend, &manifest, &empty_key).await;
    assert_eq!(
        merge::begin_merge(&backend, &manifest, empty_tid, pk(1), &retry())
            .await
            .expect("begin"),
        topology::MergeStart::NotEligible
    );
    assert_eq!(
        merge::advance(&backend, &manifest, empty_tid, pk(1), &retry())
            .await
            .expect("advance"),
        merge::Advance::Idle
    );

    runtime.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Fail-closed corruption and boundary paths.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_requires_merging_state_and_an_exact_zero_count() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(2, 4)).await;
    let tree_id = seed_completable_non_root_merge(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);

    // A nonzero exact count refuses completion without an entry rescan.
    let mut txn = write_txn(&backend, &manifest).await;
    put_entries(
        &mut txn,
        [k.header(pk(2), 1, 1, 3, PartitionTransition::Merging)],
    )
    .await;
    txn.commit().await.expect("commit");
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome = topology::finalize_merge(&mut txn, tree_id, pk(2))
        .await
        .expect("finalize");
    assert_eq!(outcome, topology::FinalizeMergeOutcome::NotDrained);
    txn.rollback().await;

    // A non-Merging source has nothing to complete.
    let mut txn = write_txn(&backend, &manifest).await;
    let outcome = topology::finalize_merge(&mut txn, tree_id, pk(3))
        .await
        .expect("finalize a Ready partition");
    assert_eq!(outcome, topology::FinalizeMergeOutcome::NotMerging);
    txn.rollback().await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalize_fails_closed_on_a_missing_edge_and_resolves_a_stale_hint() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(2, 4)).await;
    let tree_id = seed_completable_non_root_merge(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);

    // Missing edge: remove the source's only incoming Child Entry.
    let mut txn = write_txn(&backend, &manifest).await;
    txn.delete(k.edge_key(pk(1), pk(2)))
        .await
        .expect("delete edge");
    txn.commit().await.expect("commit");
    let mut txn = write_txn(&backend, &manifest).await;
    let error = topology::finalize_merge(&mut txn, tree_id, pk(2))
        .await
        .expect_err("missing incoming edge");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    // Stale hint: the fixture rises one level so the parent level holds two
    // bodies, root PK 1 at level 3 over internals PK 6 and PK 7, and the
    // source's edge moves to PK 6 while its hint still names PK 1. Completion
    // resolves the edge by the exact level walk (unique ownership is audited
    // by `Index::verify`, not on this path).
    let tree_id = seed_completable_non_root_merge(&backend, &manifest, &key).await;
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
    let outcome = topology::finalize_merge(&mut txn, tree_id, pk(2))
        .await
        .expect("stale hint resolves through the level walk");
    assert!(
        matches!(
            outcome,
            topology::FinalizeMergeOutcome::Finalized { updated_parent: (parent, _) }
                if parent == pk(6)
        ),
        "{outcome:?}"
    );
    txn.commit().await.expect("completion commits");

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_fails_closed_when_the_count_disagrees_with_the_entries() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(2, 4)).await;

    // A Merging leaf whose exact count claims one entry while the entry
    // range is empty: within one snapshot the two must agree. The drain read
    // phase fails before any candidate is read, so the fixture needs only
    // the root edge and the source's authority pair.
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;
    let k = TreeKeys::new(&manifest, tree_id);
    let mut txn = write_txn(&backend, &manifest).await;
    put_entries(
        &mut txn,
        [
            k.ready_header(pk(1), 2, 1),
            k.edge(pk(1), pk(2), 0.0),
            k.header(pk(2), 1, 1, 0, PartitionTransition::Merging),
        ],
    )
    .await;
    txn.commit().await.expect("commit fixture");

    let error = merge::drain_batch(&backend, &manifest, tree_id, pk(2), &retry())
        .await
        .expect_err("a positive count with an empty entry range is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    let error = merge::advance(&backend, &manifest, tree_id, pk(2), &retry())
        .await
        .expect_err("advance drains and fails closed the same way");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_fails_closed_on_a_malformed_record_location() {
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
    start_merge(&backend, &manifest, tree_id, left).await;

    // Corrupt the draining record's Location through the raw seam.
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(
            keys::location_key(manifest.logical_index_id(), &kept[0].0).expect("location key"),
        ),
        Bytes::from_static(b"invalid"),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");

    let error = merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect_err("malformed location");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    // The corrupted source stays Merging for offline diagnosis.
    assert_eq!(
        state_of(&backend, &manifest, &key, left).await,
        Some(PartitionTransition::Merging)
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_and_advance_fail_closed_on_corrupt_header_bytes() {
    let backend = backend();
    let (runtime, _index, manifest, key) = open_index(&backend, config(2, 4)).await;
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;

    // Overwrite pk(2)'s single-key Header with malformed bytes.
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(
            manifest.logical_index_id(),
            tree_id,
            pk(2),
        )),
        Bytes::from_static(b"invalid-header"),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");

    let error = merge::drain_batch(&backend, &manifest, tree_id, pk(2), &retry())
        .await
        .expect_err("corrupt header");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    let error = merge::advance(&backend, &manifest, tree_id, pk(2), &retry())
        .await
        .expect_err("corrupt header");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn steps_on_a_dropped_index_report_the_lifecycle_error() {
    let backend = backend();
    let (runtime, _index, manifest, _key) = open_index(&backend, config(2, 4)).await;
    runtime.drop_index("index").await.expect("drop");

    // Every entry point validates the persisted Manifest instead of
    // reporting the missing topology keys as Corruption.
    let error = merge::advance(&backend, &manifest, tid(2), pk(1), &retry())
        .await
        .expect_err("a dropped index rejects maintenance");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
    let error = merge::drain_batch(&backend, &manifest, tid(2), pk(1), &retry())
        .await
        .expect_err("a dropped index rejects draining");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
    let error = merge::begin_merge(&backend, &manifest, tid(2), pk(1), &retry())
        .await
        .expect_err("a dropped index rejects beginning");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
    let error = merge::complete_merge(&backend, &manifest, tid(2), pk(1), &retry())
        .await
        .expect_err("a dropped index rejects completion");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);

    runtime.shutdown().await.expect("shutdown");
}

/// Dynamic actual-byte batching avoids worst-case String batch collapse: a
/// 24-entry merge under a multi-String schema and a 1 MiB budget drains all 24
/// short entries in one transaction rather than collapsing to 1–2 entries.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn string_field_merge_drains_short_entries_without_batch_collapse() {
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

    // Trim `left` down to 24 entries (< min 25) and begin merging into `right`.
    let mut ids = leaf_member_ids(&backend, &manifest, &key, left).await;
    while ids.len() > 24 {
        let id = ids.pop_first().expect("member");
        assert!(index.delete(id).await.expect("delete"));
    }
    assert_eq!(
        header_of(&backend, &manifest, &key, left)
            .await
            .expect("source header")
            .entry_count(),
        24
    );
    start_merge(&backend, &manifest, tree_id, left).await;

    // Charging the actual short LeafEntry bytes drains all 24 entries in one step.
    let step = merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect("single-batch string-field merge drain");
    assert_eq!(
        step,
        merge::DrainStep::Drained {
            moved: 24,
            remaining: 0,
        }
    );
    finish_merge(&backend, &manifest, tree_id, left).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_leaf_merge_completes_in_one_write_txn() {
    let backend = backend();
    let cfg = config(2, 4);
    let (runtime, index, manifest, key) = open_index(&backend, cfg).await;
    let mut records = seed_records(&index, 1, 6).await;
    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    let (left, _right, _) = complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
    let root = root_of(&backend, &manifest, &key).await;
    trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;

    let parent_before = header_of(&backend, &manifest, &key, root)
        .await
        .expect("parent header before");
    let ops_before = backend.operation_counts();
    let outcome = merge::advance(&backend, &manifest, tree_id, left, &retry())
        .await
        .expect("atomic leaf merge");
    let ops_after = backend.operation_counts();
    assert_eq!(outcome, merge::Advance::Completed);
    // Exactly one write transaction (zero intermediate Merging transition).
    assert_eq!(ops_after.begin_write - ops_before.begin_write, 1);
    assert_eq!(header_of(&backend, &manifest, &key, left).await, None);

    let parent_after = header_of(&backend, &manifest, &key, root)
        .await
        .expect("parent header after");
    assert_eq!(parent_after.entry_count(), parent_before.entry_count() - 1);
    assert_eq!(parent_after.cache_epoch(), parent_before.cache_epoch() + 1);

    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete, "verify incomplete: {report:?}");
    assert!(
        report.issues.is_empty(),
        "verify issues: {:?}",
        report.issues
    );
    assert_searchable(&backend, &manifest, &key, &records).await;
    runtime.shutdown().await.expect("shutdown");
}

/// A staged foreground delete or cross-tree upsert reads only its record's
/// Record Location. Each merge path that moves the record — the 1-transaction
/// atomic merge, or `Merging` drain batches and finalize — rewrites that key,
/// so the staged write aborts and its retry follows the record.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_merge_moving_a_record_aborts_its_staged_foreground_write() {
    for atomic in [true, false] {
        for write in [StagedWrite::Delete, StagedWrite::MoveToBucket2] {
            let backend = backend();
            let (runtime, index, manifest, key) = open_index(&backend, config(2, 4)).await;
            let mut records = seed_records(&index, 1, 6).await;
            let tree_id = tree_id_of(&backend, &manifest, &key).await;
            let (left, _right, _) =
                complete_split_via_advance(&backend, &manifest, &key, pk(1)).await;
            let kept = trim_leaf(&index, &backend, &manifest, &key, left, 1, &mut records).await;
            let (victim, x) = kept[0].clone();
            if !atomic {
                start_merge(&backend, &manifest, tree_id, left).await;
            }
            let fg = stage_foreground_write(&index, &backend, &manifest, &victim, x, write).await;

            let outcomes = drive_merge_to_completion(&backend, &manifest, &key, left).await;
            assert_eq!(
                outcomes.last(),
                Some(&merge::Advance::Completed),
                "{outcomes:?}"
            );
            if atomic {
                assert_eq!(outcomes.len(), 1, "one atomic merge: {outcomes:?}");
            }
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
}

/// Deliberately corrupted index: an orphan Record Location (no Leaf Entry, no
/// count) in an undersized leaf makes a blind foreground delete drive its
/// count to zero while one live entry remains. The `Merging` drain has
/// nothing to move at count zero, and completion fails closed instead of
/// range-clearing the live entry.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completion_fails_closed_on_a_zero_count_with_a_live_entry() {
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
    assert_eq!(
        header_of(&backend, &manifest, &key, left)
            .await
            .expect("source")
            .entry_count(),
        0,
        "one live entry, zero count"
    );

    start_merge(&backend, &manifest, tree_id, left).await;
    assert_eq!(
        merge::drain_batch(&backend, &manifest, tree_id, left, &retry())
            .await
            .expect("nothing to drain at count zero"),
        merge::DrainStep::Drained {
            moved: 0,
            remaining: 0
        }
    );
    let error = merge::complete_merge(&backend, &manifest, tree_id, left, &retry())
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
        Some(PartitionTransition::Merging)
    );
    runtime.shutdown().await.expect("shutdown");
}

/// Deliberately corrupted index, runtime path: `merge::advance` plans the
/// drifted zero-count leaf as an empty-source atomic merge, which retires a
/// source without draining it. Its entry probe fails closed instead of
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
    assert!(
        header.parent_hint().is_some(),
        "an under-minimum non-root leaf"
    );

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
