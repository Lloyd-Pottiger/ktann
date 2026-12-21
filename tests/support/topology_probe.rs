//! Shared probes and drivers for split/merge state-machine tests.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, Index, IndexConfig, LogicalIndexId, Metric,
    PartitionKey, Record, RuntimeConfig, TreeId, Value,
};
use ktann::maintenance::fixup::{self, FixupKind, StepDriver, StepStatus};
use ktann::maintenance::routing::route_leaf;
use ktann::runtime::{RetryPolicy, Runtime};
use ktann::storage::backend::{Backend, ScanLimits, WriteTxn};
use ktann::storage::digest::MultisetDigest;
use ktann::storage::keys::{self, TreeKey, VerifyKey};
use ktann::storage::values::{
    ChildEntry, IndexManifest, LeafCenterValue, LeafEntry, PartitionCentroid, PartitionHeader,
    PartitionState, PartitionTransition, RecordLocation, StoredHeader, child_entry_digest,
    validate_maintenance_hint,
};
use ktann::storage::{WriteLogicalTxn, topology};

use super::builders::{
    LeafMove, header_entries, pk, put_seed, read_txn, tree_id_of, tree_key, try_tree_id_of,
};
use super::{CommitFault, MemoryBackend, TestConfig};

pub fn backend() -> MemoryBackend {
    MemoryBackend::with_test_config(TestConfig::default())
}

/// A one-dimensional L2 index over one i64 tree-key field and one non-tree-key
/// i64 field with the given partition entry bounds, so small fixtures trigger
/// splits and merges.
pub fn config(minimum: u32, maximum: u32) -> IndexConfig {
    IndexConfig::new(1, Metric::L2)
        .expect("valid dimension")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("field"),
            FieldSchema::new("score", DataType::I64).expect("field"),
        ])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields")
        .with_leaf_partition_entries(minimum, maximum)
        .and_then(|config| config.with_internal_partition_entries(minimum, maximum))
        .expect("valid partition entries")
}

pub fn make_runtime(backend: MemoryBackend) -> Runtime<MemoryBackend> {
    // These suites drive the state machines by hand; background maintenance
    // workers would race the manual drives.
    Runtime::new(backend, super::manual_maintenance_config()).expect("runtime is valid")
}

pub fn retry() -> RetryPolicy {
    RetryPolicy::for_fixup(&RuntimeConfig::default())
}

pub fn rid(value: u8) -> Bytes {
    Bytes::copy_from_slice(&[b'r', value])
}

pub fn record(id: &[u8], x: f32, bucket: i64) -> Record {
    Record::new(
        Bytes::copy_from_slice(id),
        Arc::from([x]),
        vec![Value::I64(bucket), Value::I64(i64::from(x.to_bits()))],
    )
    .expect("valid record")
}

/// Reads one partition's complete view: its `Header` with, for a leaf, its
/// `LeafCounter`.
pub async fn header_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Option<PartitionHeader> {
    let tree_id = try_tree_id_of(backend, manifest, key).await?;
    let mut values = read_txn(backend, manifest)
        .await
        .batch_get_raw(
            topology::header_keys(manifest.logical_index_id(), tree_id, partition).into(),
        )
        .await
        .expect("read header")
        .into_iter();
    topology::compose_header(
        partition,
        values.next().expect("header"),
        values.next().expect("counter"),
    )
    .expect("header view")
}

pub async fn state_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Option<PartitionTransition> {
    header_of(backend, manifest, key, partition)
        .await
        .map(|header| header.transition())
}

/// Returns whether `partition` currently carries a persistent Maintenance Hint.
pub async fn hint_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> bool {
    let Some(tree_id) = try_tree_id_of(backend, manifest, key).await else {
        return false;
    };
    let hint = Bytes::from(keys::maintenance_hint_key(
        manifest.logical_index_id(),
        tree_id,
        partition,
    ));
    match read_txn(backend, manifest)
        .await
        .get_raw(hint)
        .await
        .expect("read hint")
    {
        Some(raw) => {
            validate_maintenance_hint(&raw).expect("valid maintenance hint");
            true
        }
        None => false,
    }
}

/// Returns the tree's authoritative root Partition Key from its `TreeManifest`.
pub async fn root_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> PartitionKey {
    let mut txn = read_txn(backend, manifest).await;
    ktann::storage::tree_manifest::read_tree_manifest(&mut txn, key)
        .await
        .expect("read tree manifest")
        .expect("tree manifest must exist")
        .root()
}

/// Reads a leaf partition's persisted `LeafCenter`, if present.
pub async fn leaf_center_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Option<LeafCenterValue> {
    let tree_id = try_tree_id_of(backend, manifest, key).await?;
    read_txn(backend, manifest)
        .await
        .get_raw(Bytes::from(keys::leaf_center_key(
            manifest.logical_index_id(),
            tree_id,
            partition,
        )))
        .await
        .expect("read leaf center")
        .map(|raw| LeafCenterValue::decode(manifest, &raw).expect("decode leaf center"))
}

pub async fn location_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    id: &Bytes,
) -> Option<RecordLocation> {
    read_txn(backend, manifest)
        .await
        .get_raw(Bytes::from(
            keys::location_key(manifest.logical_index_id(), id).expect("location key"),
        ))
        .await
        .expect("read location")
        .map(|raw| RecordLocation::decode(manifest, &raw).expect("decode location"))
}

pub async fn leaf_entry_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
    id: &Bytes,
) -> Option<LeafEntry> {
    let tree_id = try_tree_id_of(backend, manifest, key).await?;
    read_txn(backend, manifest)
        .await
        .get_raw(Bytes::from(
            keys::leaf_entry_key(manifest.logical_index_id(), tree_id, partition, id)
                .expect("leaf entry key"),
        ))
        .await
        .expect("read entry")
        .map(|raw| LeafEntry::decode(manifest, &raw).expect("decode leaf entry"))
}

pub async fn edge_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    parent: PartitionKey,
    child: PartitionKey,
) -> Option<ChildEntry> {
    let tree_id = try_tree_id_of(backend, manifest, key).await?;
    read_txn(backend, manifest)
        .await
        .get_raw(Bytes::from(keys::child_entry_key(
            manifest.logical_index_id(),
            tree_id,
            parent,
            child,
        )))
        .await
        .expect("read edge")
        .map(|raw| ChildEntry::decode(manifest, &raw).expect("decode child entry"))
}

pub async fn scan_child_entries(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Vec<(PartitionKey, ChildEntry)> {
    let tree_id = tree_id_of(backend, manifest, key).await;
    let range = keys::child_entry_range(manifest.logical_index_id(), tree_id, partition);
    let mut txn = read_txn(backend, manifest).await;
    let mut entries = Vec::new();
    let mut cursor = None;
    loop {
        let (items, next) = txn
            .scan_raw(
                &range,
                cursor.as_ref(),
                ScanLimits {
                    item_limit: 64,
                    byte_limit: 1 << 20,
                },
            )
            .await
            .expect("scan children");
        for (raw_key, raw_value) in items {
            let child = keys::parse_raw_child_key(range.start(), &raw_key).expect("child key");
            let entry = ChildEntry::decode(manifest, &raw_value).expect("child entry");
            entries.push((child, entry));
        }
        cursor = next;
        if cursor.is_none() {
            return entries;
        }
    }
}

pub async fn scan_leaf_entries(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Vec<(Bytes, LeafEntry)> {
    let tree_id = tree_id_of(backend, manifest, key).await;
    let range = keys::leaf_entry_range(manifest.logical_index_id(), tree_id, partition);
    let mut txn = read_txn(backend, manifest).await;
    let mut entries = Vec::new();
    let mut cursor = None;
    loop {
        let (items, next) = txn
            .scan_raw(
                &range,
                cursor.as_ref(),
                ScanLimits {
                    item_limit: 64,
                    byte_limit: 1 << 20,
                },
            )
            .await
            .expect("scan leaves");
        for (raw_key, raw_value) in items {
            let id = keys::parse_raw_leaf_entry_id(range.start(), &raw_key).expect("leaf id");
            let entry = LeafEntry::decode(manifest, &raw_value).expect("leaf entry");
            entries.push((id, entry));
        }
        cursor = next;
        if cursor.is_none() {
            return entries;
        }
    }
}

/// Reads the complete committed membership of one leaf, including all pages.
pub async fn leaf_member_ids(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> BTreeSet<Bytes> {
    scan_leaf_entries(backend, manifest, key, partition)
        .await
        .into_iter()
        .map(|(id, _)| id)
        .collect()
}

/// The set of leaves a traversal can reach, with exact-count validation.
///
/// Descent follows Child Entries from `TreeManifest.root`; split targets
/// remain reachable via their parent's Child Entries until completion
/// (ADR 0006). Every internal body's scanned Child
/// Entry count must equal its exact Header count, and no partition may be
/// discovered twice.
pub async fn reachable_leaves(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> BTreeMap<PartitionKey, PartitionHeader> {
    let mut leaves = BTreeMap::new();
    let mut visited = BTreeSet::new();
    let root = root_of(backend, manifest, key).await;
    let mut frontier = vec![root];
    while let Some(partition) = frontier.pop() {
        assert!(
            visited.insert(partition),
            "partition {partition:?} discovered twice"
        );
        let header = header_of(backend, manifest, key, partition)
            .await
            .unwrap_or_else(|| panic!("partition {partition:?} must have a Header"));
        if header.level() == 1 {
            let entries = scan_leaf_entries(backend, manifest, key, partition).await;
            assert_eq!(
                header.entry_count() as usize,
                entries.len(),
                "exact leaf entry count"
            );
            leaves.insert(partition, header);
        } else {
            let children = scan_child_entries(backend, manifest, key, partition).await;
            assert_eq!(
                header.entry_count() as usize,
                children.len(),
                "exact child entry count"
            );
            for (child, _) in children {
                frontier.push(child);
            }
        }
    }
    leaves
}

/// Asserts the exact-membership invariant for one tree: every record has
/// exactly one Record Location naming a reachable leaf, one corresponding
/// Leaf Entry, and the reachable leaves' exact counts sum to the record
/// count.
pub async fn assert_exact_membership(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    records: &[(Bytes, f32)],
) {
    let tree_id = tree_id_of(backend, manifest, key).await;
    let leaves = reachable_leaves(backend, manifest, key).await;
    for (id, _) in records {
        let location = location_of(backend, manifest, id)
            .await
            .unwrap_or_else(|| panic!("record must have a location"));
        assert_eq!(location.tree_id(), tree_id, "location names the tree");
        assert!(
            leaves.contains_key(&location.leaf()),
            "location leaf must be reachable"
        );
        let _entry = leaf_entry_of(backend, manifest, key, location.leaf(), id)
            .await
            .unwrap_or_else(|| panic!("leaf entry must exist"));
    }
    let total: u32 = leaves.values().map(|header| header.entry_count()).sum();
    assert_eq!(total as usize, records.len(), "total membership");
}

/// Asserts that routing reaches a live leaf for every record's vector.
pub async fn assert_searchable(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    records: &[(Bytes, f32)],
) {
    assert_exact_membership(backend, manifest, key, records).await;
    for (_, x) in records {
        route_leaf(&mut read_txn(backend, manifest).await, key, &[*x])
            .await
            .expect("route")
            .expect("tree exists");
    }
}

/// Seeds records 0..count at x = 0.0, 1.0, ... into one tree through the
/// public mutation API.
pub async fn seed_records(
    index: &Index<MemoryBackend>,
    bucket: i64,
    count: u8,
) -> Vec<(Bytes, f32)> {
    let mut records = Vec::new();
    for n in 0..count {
        let x = f32::from(n);
        index
            .insert(record(&rid(n), x, bucket))
            .await
            .expect("insert");
        records.push((rid(n), x));
    }
    records
}

/// The status of a completed atomic merge or single-child root collapse.
pub const MERGED: StepStatus = StepStatus::TopologyCompleted { split: None };

/// One standalone [`fixup::advance_partition`] step restricted to the split
/// state machine.
pub async fn split_step<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
) -> ktann::api::Result<StepStatus> {
    fixup::advance_partition(
        StepDriver::Standalone(backend),
        manifest,
        tree_id,
        partition,
        Some(FixupKind::Split),
        &retry(),
    )
    .await
}

/// One standalone [`fixup::advance_partition`] step restricted to the merge
/// state machine.
pub async fn merge_step<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
) -> ktann::api::Result<StepStatus> {
    fixup::advance_partition(
        StepDriver::Standalone(backend),
        manifest,
        tree_id,
        partition,
        Some(FixupKind::Merge),
        &retry(),
    )
    .await
}

/// Steps `kind`'s state machine on `partition` until it stops making
/// progress (anything but `Exposed`/`Drained`), returning the observed
/// status sequence.
async fn drive_to_completion(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
    kind: FixupKind,
) -> Vec<StepStatus> {
    let tree_id = tree_id_of(backend, manifest, key).await;
    let mut outcomes = Vec::new();
    for _ in 0..1_000_u32 {
        let outcome = fixup::advance_partition(
            StepDriver::Standalone(backend),
            manifest,
            tree_id,
            partition,
            Some(kind),
            &retry(),
        )
        .await
        .expect("advance");
        outcomes.push(outcome);
        if !matches!(
            outcome,
            StepStatus::Exposed { .. } | StepStatus::Drained { .. }
        ) {
            return outcomes;
        }
    }
    panic!("{kind:?} did not converge in 1000 steps");
}

/// Drives the split state machine until it stops making progress.
pub async fn drive_split_to_completion(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Vec<StepStatus> {
    drive_to_completion(backend, manifest, key, partition, FixupKind::Split).await
}

/// Drives the split state machine to completion and returns its terminal
/// `(left, right, parent)`.
pub async fn complete_split_via_advance(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> (PartitionKey, PartitionKey, Option<PartitionKey>) {
    let outcomes = drive_split_to_completion(backend, manifest, key, partition).await;
    match outcomes.last() {
        Some(&StepStatus::TopologyCompleted {
            split: Some(completed),
        }) => completed,
        other => panic!("expected a completed split, got {other:?}"),
    }
}

/// Runs one merge step; a merge or root collapse never spans steps.
pub async fn drive_merge_to_completion(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Vec<StepStatus> {
    drive_to_completion(backend, manifest, key, partition, FixupKind::Merge).await
}

/// Opens a manual-maintenance Runtime and creates one index with `cfg`,
/// returning it with its Manifest and the bucket-1 Tree Key.
pub async fn open_index(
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
    let manifest = super::read_manifest(backend, index.logical_index_id()).await;
    (runtime, index, manifest, tree_key(1))
}

/// Inserts `(rid(n), x)` pairs into bucket 1 and keeps the caller's model in step.
pub async fn insert_records(
    index: &Index<MemoryBackend>,
    records: &mut Vec<(Bytes, f32)>,
    items: &[(u8, f32)],
) {
    for &(n, x) in items {
        index.insert(record(&rid(n), x, 1)).await.expect("insert");
        records.push((rid(n), x));
    }
}

/// Reads one raw leaf drain candidate, protecting its Record Location, inside
/// the caller's transaction, as a move to `target`.
pub async fn read_raw_drain_candidate<T: WriteTxn>(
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

/// Asserts the error kind one injected commit fault produces.
pub fn assert_fault_kind(fault: CommitFault, error: &ktann::api::Error) {
    let expected = match fault {
        CommitFault::Abort => ErrorKind::RetryableAbort,
        _ => ErrorKind::CommitOutcomeUnknown,
    };
    assert_eq!(error.kind(), expected, "fault {fault:?}");
}

/// Enumerates every partition of one tree by following Child Entries from
/// `TreeManifest.root`.
pub async fn all_partitions(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> Vec<PartitionKey> {
    let mut seen = BTreeSet::new();
    let root = root_of(backend, manifest, key).await;
    let mut frontier = vec![root];
    while let Some(partition) = frontier.pop() {
        if !seen.insert(partition) {
            continue;
        }
        let Some(header) = header_of(backend, manifest, key, partition).await else {
            continue;
        };
        if header.level() > 1 {
            for (child, _) in scan_child_entries(backend, manifest, key, partition).await {
                frontier.push(child);
            }
        }
    }
    seen.into_iter().collect()
}

/// Orders maintenance candidates deterministically: in-flight splits,
/// over-full Ready partitions, single-child internal roots, then under-full
/// Ready non-roots. Histories and concurrent drivers share this policy so
/// replay ordering agrees.
pub fn collect_candidates(
    listing: &[(TreeKey, PartitionKey, PartitionHeader)],
    config: &IndexConfig,
) -> Vec<(TreeKey, PartitionKey, FixupKind)> {
    let mut candidates = Vec::new();

    let mut in_flight_splits: Vec<_> = listing
        .iter()
        .filter(|(_, _, header)| header.state() == PartitionState::DrainingSplit)
        .collect();
    in_flight_splits.sort_by_key(|(tree_key, partition, _)| (tree_key.clone(), *partition));
    candidates.extend(
        in_flight_splits
            .into_iter()
            .map(|(tree_key, partition, _)| (tree_key.clone(), *partition, FixupKind::Split)),
    );

    let mut over_full: Vec<_> = listing
        .iter()
        .filter(|(_, _, header)| {
            header.state() == PartitionState::Ready
                && header.entry_count() > config.max_partition_entries(header.level())
        })
        .collect();
    over_full.sort_by(|left, right| {
        right
            .2
            .entry_count()
            .cmp(&left.2.entry_count())
            .then_with(|| right.1.cmp(&left.1))
    });
    candidates.extend(
        over_full
            .into_iter()
            .map(|(tree_key, partition, _)| (tree_key.clone(), *partition, FixupKind::Split)),
    );

    let mut collapsible_roots: Vec<_> = listing
        .iter()
        .filter(|(_, _, header)| {
            header.is_root()
                && header.level() > 1
                && header.state() == PartitionState::Ready
                && header.entry_count() == 1
        })
        .collect();
    collapsible_roots.sort_by_key(|(tree_key, partition, _)| (tree_key.clone(), *partition));
    candidates.extend(
        collapsible_roots
            .into_iter()
            .map(|(tree_key, partition, _)| (tree_key.clone(), *partition, FixupKind::Merge)),
    );

    let mut under_full: Vec<_> = listing
        .iter()
        .filter(|(_, _, header)| {
            !header.is_root()
                && header.state() == PartitionState::Ready
                && header.entry_count() < config.min_partition_entries(header.level())
        })
        .collect();
    under_full.sort_by(|left, right| {
        left.2
            .entry_count()
            .cmp(&right.2.entry_count())
            .then_with(|| left.1.cmp(&right.1))
    });
    candidates.extend(
        under_full
            .into_iter()
            .map(|(tree_key, partition, _)| (tree_key.clone(), *partition, FixupKind::Merge)),
    );

    candidates
}

/// Stages the shared drained-source fixture: root 1 has leaf children 2 and 3,
/// source 2 has zero entries at epoch 3, and sibling 3 is empty and Ready.
/// The caller creates the tree first, adds any transition-specific targets,
/// and commits the whole fixture in its transaction.
pub async fn stage_drained_branch<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source_state: PartitionTransition,
) {
    let index = manifest.logical_index_id();
    let root_digest = (child_entry_digest(pk(2), &PartitionCentroid::new(&[0.0]).unwrap())
        + child_entry_digest(pk(3), &PartitionCentroid::new(&[10.0]).unwrap()))
    .to_be_bytes();
    let root =
        PartitionHeader::new_internal(2, 2, 0, None, PartitionTransition::Ready, root_digest)
            .unwrap();
    let mut entries = header_entries(index, tree_id, pk(1), root);
    for (partition, epoch, transition) in [
        (pk(2), 3, source_state),
        (pk(3), 0, PartitionTransition::Ready),
    ] {
        let leaf = PartitionHeader::new(1, 0, epoch, Some(pk(1)), transition).unwrap();
        entries.extend(header_entries(index, tree_id, partition, leaf));
    }
    for (entry_key, value) in entries {
        txn.put_bytes(entry_key, value).await.unwrap();
    }
    for (child, centroid) in [(pk(2), 0.0), (pk(3), 10.0)] {
        txn.put_bytes(
            Bytes::from(keys::child_entry_key(index, tree_id, pk(1), child)),
            Bytes::from(ChildEntry::new(vec![centroid]).encode(manifest).unwrap()),
        )
        .await
        .unwrap();
    }
}

/// Typed raw key/value constructors scoped to one `(manifest, tree_id)`
/// so hand-staged fixtures keep their topology and transaction boundaries explicit.
#[derive(Clone)]
pub struct TreeKeys {
    manifest: IndexManifest,
    tree_id: TreeId,
}

impl TreeKeys {
    pub fn new(manifest: &IndexManifest, tree_id: TreeId) -> Self {
        Self {
            manifest: manifest.clone(),
            tree_id,
        }
    }

    pub fn header_key(&self, partition: PartitionKey) -> Bytes {
        Bytes::from(keys::header_key(
            self.manifest.logical_index_id(),
            self.tree_id,
            partition,
        ))
    }

    pub fn header(
        &self,
        partition: PartitionKey,
        level: u32,
        count: u32,
        epoch: u64,
        transition: PartitionTransition,
    ) -> Vec<(Bytes, Bytes)> {
        let parent_hint = (partition != pk(1)).then_some(pk(1));
        header_entries(
            self.manifest.logical_index_id(),
            self.tree_id,
            partition,
            PartitionHeader::new(level, count, epoch, parent_hint, transition).expect("header"),
        )
    }

    pub fn ready_header(
        &self,
        partition: PartitionKey,
        level: u32,
        count: u32,
    ) -> Vec<(Bytes, Bytes)> {
        self.header(partition, level, count, 0, PartitionTransition::Ready)
    }

    pub fn hint_key(&self, partition: PartitionKey) -> Bytes {
        Bytes::from(keys::maintenance_hint_key(
            self.manifest.logical_index_id(),
            self.tree_id,
            partition,
        ))
    }

    pub fn edge_key(&self, parent: PartitionKey, child: PartitionKey) -> Bytes {
        Bytes::from(keys::child_entry_key(
            self.manifest.logical_index_id(),
            self.tree_id,
            parent,
            child,
        ))
    }

    pub fn edge(
        &self,
        parent: PartitionKey,
        child: PartitionKey,
        centroid: f32,
    ) -> Vec<(Bytes, Bytes)> {
        vec![(
            self.edge_key(parent, child),
            Bytes::from(
                ChildEntry::new(vec![centroid])
                    .encode(&self.manifest)
                    .expect("encode child entry"),
            ),
        )]
    }
}

/// Fills canonical `child_digest` values on synthetic internal `PartitionHeader`s
/// whose digest is still zero when their `ChildEntry` rows are present in `entries`.
pub fn populate_internal_digests(manifest: &IndexManifest, entries: &mut [(Bytes, Bytes)]) {
    let mut digests: BTreeMap<(LogicalIndexId, TreeId, PartitionKey), MultisetDigest> =
        BTreeMap::new();
    for (key, value) in entries.iter() {
        if let Ok(VerifyKey::ChildEntry {
            index,
            tree_id,
            partition,
            child,
        }) = keys::decode_for_verify(&[], key)
            && let Ok(entry) = ChildEntry::decode(manifest, value)
        {
            let sum = digests.entry((index, tree_id, partition)).or_default();
            *sum += child_entry_digest(child, entry.model());
        }
    }
    for (key, value) in entries.iter_mut() {
        if let Ok(VerifyKey::Header {
            index,
            tree_id,
            partition,
        }) = keys::decode_for_verify(&[], key)
            && let Ok(StoredHeader::Internal(hdr)) = StoredHeader::decode(value.as_ref())
            && hdr.level() > 1
            && hdr.child_digest() == [0; 16]
            && let Some(&sum) = digests.get(&(index, tree_id, partition))
        {
            let updated = PartitionHeader::new_internal(
                hdr.level(),
                hdr.entry_count(),
                hdr.cache_epoch(),
                hdr.parent_hint(),
                hdr.transition(),
                sum.to_be_bytes(),
            )
            .expect("valid internal header");
            *value = Bytes::from(
                StoredHeader::Internal(updated)
                    .encode()
                    .expect("encode updated header"),
            );
        }
    }
}

/// Recomputes and writes canonical `child_digest` on the committed `Header`s of
/// `partitions` from their current committed `ChildEntry` rows.
pub async fn sync_internal_digests(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partitions: &[PartitionKey],
) {
    let tree_id = tree_id_of(backend, manifest, tree_key).await;
    let mut txn = WriteLogicalTxn::for_index(
        backend.begin_write().await.expect("begin write"),
        manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    for &partition in partitions {
        let Some(hdr) = header_of(backend, manifest, tree_key, partition).await else {
            continue;
        };
        if hdr.level() <= 1 {
            continue;
        }
        let mut sum = MultisetDigest::ZERO;
        for (child, entry) in scan_child_entries(backend, manifest, tree_key, partition).await {
            sum += child_entry_digest(child, entry.model());
        }
        let updated = PartitionHeader::new_internal(
            hdr.level(),
            hdr.entry_count(),
            hdr.cache_epoch(),
            hdr.parent_hint(),
            hdr.transition(),
            sum.to_be_bytes(),
        )
        .expect("internal header");
        txn.put_bytes(
            Bytes::from(keys::header_key(
                manifest.logical_index_id(),
                tree_id,
                partition,
            )),
            Bytes::from(
                StoredHeader::Internal(updated)
                    .encode()
                    .expect("encode synced header"),
            ),
        )
        .await
        .expect("put synced header");
    }
    txn.commit().await.expect("commit synced digests");
}

/// Applies a sequence of typed puts inside the caller's explicit transaction,
/// populating canonical `child_digest` on staged internal headers.
pub async fn put_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    entries: impl IntoIterator<Item = Vec<(Bytes, Bytes)>>,
) {
    let manifest = txn.bound_manifest().expect("index-bound txn").clone();
    let mut entries: Vec<_> = entries.into_iter().flatten().collect();
    populate_internal_digests(&manifest, &mut entries);
    for (key, value) in entries {
        put_seed(txn, key, value).await;
    }
}

/// A foreground write staged in an open transaction by [`stage_foreground_write`].
#[derive(Clone, Copy, Debug)]
pub enum StagedWrite {
    /// Deletes the record.
    Delete,
    /// Upserts the record into the root leaf of another tree (bucket 2),
    /// removing it from its current leaf.
    MoveToBucket2,
}

/// Stages one foreground write of `id` (vector `x`) through the membership
/// API in a new transaction and returns it uncommitted with its deferred
/// writes applied. A bucket-2 upsert lazily creates that tree first, through
/// a committed insert of `rid(200)` the caller's bucket-1 model ignores.
pub async fn stage_foreground_write<'b>(
    index: &Index<MemoryBackend>,
    backend: &'b MemoryBackend,
    manifest: &'b IndexManifest,
    id: &Bytes,
    x: f32,
    write: StagedWrite,
) -> WriteLogicalTxn<'b, <MemoryBackend as Backend>::WriteTxn<'b>> {
    use ktann::storage::membership::{self, LeafAccumulator, PreparedWrite, WriteSinks};
    use ktann::storage::values::VectorRecord;

    let bucket2 = super::builders::tree_key(2);
    let target = match write {
        StagedWrite::Delete => None,
        StagedWrite::MoveToBucket2 => {
            if super::builders::try_tree_id_of(backend, manifest, &bucket2)
                .await
                .is_none()
            {
                index
                    .insert(record(&[b'r', 200], 1_000.0, 2))
                    .await
                    .expect("create bucket 2");
            }
            let tree = tree_id_of(backend, manifest, &bucket2).await;
            Some(RecordLocation::new(
                tree,
                root_of(backend, manifest, &bucket2).await,
            ))
        }
    };
    let mut txn = super::builders::write_txn(backend, manifest).await;
    let mut deferred = txn.mutations();
    let mut leaves = LeafAccumulator::new();
    let mut sinks = WriteSinks {
        deferred: &mut deferred,
        leaves: &mut leaves,
    };
    match target {
        None => {
            membership::delete_record(&mut txn, &mut sinks, id)
                .await
                .expect("stage delete")
                .expect("record exists");
        }
        Some(target) => {
            let score = Value::I64(i64::from(x.to_bits()));
            let entry = topology::leaf_entry_for(
                &mut txn,
                target.tree_id(),
                target.leaf(),
                vec![score.clone()],
                &[x],
            )
            .await
            .expect("target entry");
            let encoded_record = Bytes::from(
                VectorRecord::new(vec![x], vec![Value::I64(2), score])
                    .encode(manifest)
                    .expect("encode record"),
            );
            let encoded_entry = Bytes::from(entry.encode(manifest).expect("encode entry"));
            let replaced = membership::upsert_prepared_record(
                &mut txn,
                &mut sinks,
                PreparedWrite {
                    id,
                    encoded_record: &encoded_record,
                    encoded_payload: None,
                    encoded_entry: &encoded_entry,
                },
                target,
            )
            .await
            .expect("stage upsert");
            assert!(replaced, "the staged upsert replaces an existing record");
        }
    }
    leaves
        .flush_actionable(&txn, &mut deferred)
        .expect("flush leaves");
    txn.apply_final(deferred).await.expect("apply deferred");
    txn
}

/// Deliberately corrupts the index: plants a Vector Record and Record Location
/// for `id` at `location` with no Leaf Entry and no count, as an out-of-band
/// write or lost entry would leave them. A later foreground delete of `id`
/// follows that location blind and under-counts the leaf by one.
pub async fn plant_orphan_record(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    id: &Bytes,
    location: RecordLocation,
) {
    let index = manifest.logical_index_id();
    let mut txn = super::builders::write_txn(backend, manifest).await;
    txn.put_bytes(
        Bytes::from(keys::record_key(index, id).expect("record key")),
        Bytes::from(
            ktann::storage::values::VectorRecord::new(
                vec![0.5],
                vec![Value::I64(1), Value::I64(0)],
            )
            .encode(manifest)
            .expect("encode record"),
        ),
    )
    .await
    .expect("plant record");
    txn.put_bytes(
        Bytes::from(keys::location_key(index, id).expect("location key")),
        Bytes::from(location.encode()),
    )
    .await
    .expect("plant location");
    txn.commit().await.expect("commit orphan");
}
