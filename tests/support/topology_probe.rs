//! Shared probes and drivers for split/merge state-machine tests.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, Index, IndexConfig, LogicalIndexId, Metric,
    PartitionKey, Record, RuntimeConfig, Value,
};
use ktann::maintenance::routing::route_leaf;
use ktann::maintenance::{merge, split};
use ktann::runtime::{RetryPolicy, Runtime};
use ktann::storage::backend::{AdmissionBudget, Backend, Capabilities, ScanLimits, WriteTxn};
use ktann::storage::keys::{LogicalKey, TreeKey};
use ktann::storage::values::{
    ChildEntry, DrainHeader, IndexManifest, LeafEntry, PartitionCentroid, PartitionHeader,
    PartitionState, PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation,
    child_entry_digest_u128,
};
use ktann::storage::{LogicalRange, WriteLogicalTxn};

use super::builders::{pk, read_txn};
use super::{CommitFault, MemoryBackend, TestConfig};

pub fn backend() -> MemoryBackend {
    MemoryBackend::with_test_config(TestConfig::default())
}

/// A deterministic backend whose admission budget bounds a leaf merge drain
/// batch to eight entries, so merge reselection is exercised across batches.
///
/// A merge leaf relocation charges three mutations per entry plus three per
/// touched target (Header, Synopsis, and MaintenanceHint) and one for the
/// source Header; a merge may touch one target per entry, so a batch of eight
/// charges 49 mutations and a ninth entry would exceed the 49-mutation budget.
pub fn backend_with_merge_drain_budget() -> MemoryBackend {
    let config = TestConfig {
        admission_budget: AdmissionBudget {
            max_mutations: 49,
            ..TestConfig::default().admission_budget
        },
        ..TestConfig::default()
    };
    MemoryBackend::with_test_config(config)
}

pub fn backend_with_clear() -> MemoryBackend {
    let config = TestConfig {
        capabilities: Capabilities {
            transactional_clear_range: true,
        },
        ..TestConfig::default()
    };
    MemoryBackend::with_test_config(config)
}

/// A one-dimensional L2 index over one i64 tree-key field and one non-tree-key
/// i64 field with the given partition entry bounds, so small fixtures trigger
/// splits, merges, and leaf synopsis transitions.
pub fn config(minimum: u32, maximum: u32) -> IndexConfig {
    IndexConfig::new(1, Metric::L2)
        .expect("valid dimension")
        .without_local_graph()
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

pub async fn header_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Option<PartitionHeader> {
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::Header {
            index: manifest.logical_index_id(),
            tree_key: key.clone(),
            partition,
        })
        .await
        .expect("read header")
    {
        Some(PersistentValue::PartitionHeader(header)) => Some(header),
        None => None,
        other => panic!("wrong header kind: {other:?}"),
    }
}

pub async fn state_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Option<PartitionTransition> {
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::State {
            index: manifest.logical_index_id(),
            tree_key: key.clone(),
            partition,
        })
        .await
        .expect("read state")
    {
        Some(PersistentValue::PartitionState(state)) => Some(state),
        None => None,
        other => panic!("wrong state kind: {other:?}"),
    }
}

pub async fn centroid_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Option<PartitionCentroid> {
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::Centroid {
            index: manifest.logical_index_id(),
            tree_key: key.clone(),
            partition,
        })
        .await
        .expect("read centroid")
    {
        Some(PersistentValue::PartitionCentroid(centroid)) => Some(centroid),
        None => None,
        other => panic!("wrong centroid kind: {other:?}"),
    }
}

pub async fn synopsis_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Option<PartitionSynopsis> {
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::Synopsis {
            index: manifest.logical_index_id(),
            tree_key: key.clone(),
            partition,
        })
        .await
        .expect("read synopsis")
    {
        Some(PersistentValue::PartitionSynopsis(synopsis)) => Some(synopsis),
        None => None,
        other => panic!("wrong synopsis kind: {other:?}"),
    }
}

pub async fn drain_header_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Option<DrainHeader> {
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::DrainHeader {
            index: manifest.logical_index_id(),
            tree_key: key.clone(),
            partition,
        })
        .await
        .expect("read drain header")
    {
        Some(PersistentValue::DrainHeader(header)) => Some(header),
        None => None,
        other => panic!("wrong drain header kind: {other:?}"),
    }
}

pub async fn drain_synopsis_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Option<PartitionSynopsis> {
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::DrainSynopsis {
            index: manifest.logical_index_id(),
            tree_key: key.clone(),
            partition,
        })
        .await
        .expect("read drain synopsis")
    {
        Some(PersistentValue::PartitionSynopsis(synopsis)) => Some(synopsis),
        None => None,
        other => panic!("wrong drain synopsis kind: {other:?}"),
    }
}

pub async fn location_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    id: &Bytes,
) -> Option<RecordLocation> {
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::Location {
            index: manifest.logical_index_id(),
            id: id.clone(),
        })
        .await
        .expect("read location")
    {
        Some(PersistentValue::RecordLocation(location)) => Some(location),
        None => None,
        other => panic!("wrong location kind: {other:?}"),
    }
}

pub async fn leaf_entry_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
    id: &Bytes,
) -> Option<LeafEntry> {
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::LeafEntry {
            index: manifest.logical_index_id(),
            tree_key: key.clone(),
            partition,
            id: id.clone(),
        })
        .await
        .expect("read entry")
    {
        Some(PersistentValue::LeafEntry(entry)) => Some(entry),
        None => None,
        other => panic!("wrong entry kind: {other:?}"),
    }
}

pub async fn edge_of(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    parent: PartitionKey,
    child: PartitionKey,
) -> Option<ChildEntry> {
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::ChildEntry {
            index: manifest.logical_index_id(),
            tree_key: key.clone(),
            partition: parent,
            child,
        })
        .await
        .expect("read edge")
    {
        Some(PersistentValue::ChildEntry(entry)) => Some(entry),
        None => None,
        other => panic!("wrong edge kind: {other:?}"),
    }
}

pub async fn scan_child_entries(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Vec<ChildEntry> {
    let range = LogicalRange::child_entries(manifest, key, partition).expect("range");
    let mut txn = read_txn(backend, manifest).await;
    let mut entries = Vec::new();
    let mut cursor = None;
    loop {
        let page = txn
            .scan(
                &range,
                cursor.as_ref(),
                ScanLimits {
                    item_limit: 64,
                    byte_limit: 1 << 20,
                },
            )
            .await
            .expect("scan children");
        for item in page.items() {
            match item.value() {
                PersistentValue::ChildEntry(entry) => entries.push(entry.clone()),
                other => panic!("wrong child kind: {other:?}"),
            }
        }
        cursor = page.into_next_cursor();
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
) -> Vec<LeafEntry> {
    let range = LogicalRange::leaf_entries(manifest, key, partition).expect("range");
    let mut txn = read_txn(backend, manifest).await;
    let mut entries = Vec::new();
    let mut cursor = None;
    loop {
        let page = txn
            .scan(
                &range,
                cursor.as_ref(),
                ScanLimits {
                    item_limit: 64,
                    byte_limit: 1 << 20,
                },
            )
            .await
            .expect("scan leaves");
        for item in page.items() {
            match item.value() {
                PersistentValue::LeafEntry(entry) => entries.push(entry.clone()),
                other => panic!("wrong leaf kind: {other:?}"),
            }
        }
        cursor = page.into_next_cursor();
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
        .map(|entry| entry.into_parts().0)
        .collect()
}

/// The set of leaves a traversal can reach, with exact-count validation.
///
/// Descent follows Child Entries from the root; while the root is `Splitting`
/// or `DrainingSplit` its targets are reachable only through the root's
/// persisted state, so they join the frontier there (ADR 0006). A `Merging`
/// partition keeps its incoming edge until completion, so it is covered
/// unchanged. Every internal body's scanned Child Entry count must equal its
/// exact Header count, and no partition may be discovered twice.
pub async fn reachable_leaves(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> BTreeMap<PartitionKey, PartitionHeader> {
    let mut leaves = BTreeMap::new();
    let mut visited = BTreeSet::new();
    let mut frontier = vec![pk(1)];
    while let Some(partition) = frontier.pop() {
        assert!(
            visited.insert(partition),
            "partition {partition:?} discovered twice"
        );
        let header = header_of(backend, manifest, key, partition)
            .await
            .unwrap_or_else(|| panic!("partition {partition:?} must have a Header"));
        // A partition's Header and State discriminators always agree.
        let state = state_of(backend, manifest, key, partition)
            .await
            .unwrap_or_else(|| panic!("partition {partition:?} must have a State"));
        assert_eq!(header.state(), state.state(), "header/state agreement");
        if partition == pk(1) {
            match state {
                // While Splitting, root targets may not be exposed yet;
                // while Draining, they must exist.
                PartitionTransition::Splitting { left, right, .. } => {
                    for target in [left, right] {
                        if header_of(backend, manifest, key, target).await.is_some() {
                            frontier.push(target);
                        }
                    }
                }
                PartitionTransition::DrainingSplit { left, right, .. } => {
                    frontier.push(left);
                    frontier.push(right);
                }
                _ => {}
            }
        }
        if header.level() == 1 {
            let entries = scan_leaf_entries(backend, manifest, key, partition).await;
            let effective = if header.state() == PartitionState::ReceivingSplit {
                let drain = drain_header_of(backend, manifest, key, partition)
                    .await
                    .unwrap_or_else(|| {
                        panic!("ReceivingSplit leaf {partition:?} must have a DrainHeader")
                    });
                PartitionHeader::new(
                    header.level(),
                    header.entry_count() + drain.entry_count(),
                    header.cache_epoch() + drain.cache_epoch(),
                    header.state(),
                )
                .expect("effective header")
            } else {
                assert!(
                    drain_header_of(backend, manifest, key, partition)
                        .await
                        .is_none(),
                    "non-ReceivingSplit leaf {partition:?} must not have a DrainHeader"
                );
                header
            };
            assert_eq!(
                effective.entry_count() as usize,
                entries.len(),
                "exact leaf entry count"
            );
            leaves.insert(partition, effective);
        } else {
            let children = scan_child_entries(backend, manifest, key, partition).await;
            assert_eq!(
                header.entry_count() as usize,
                children.len(),
                "exact child entry count"
            );
            for entry in children {
                frontier.push(entry.child());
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
    let leaves = reachable_leaves(backend, manifest, key).await;
    for (id, _) in records {
        let location = location_of(backend, manifest, id)
            .await
            .unwrap_or_else(|| panic!("record must have a location"));
        assert_eq!(location.tree_key(), key, "location names the tree");
        assert!(
            leaves.contains_key(&location.leaf()),
            "location leaf must be reachable"
        );
        let entry = leaf_entry_of(backend, manifest, key, location.leaf(), id)
            .await
            .unwrap_or_else(|| panic!("leaf entry must exist"));
        assert_eq!(entry.record_id(), id);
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

/// Drives `split::advance` until the partition is no longer making progress,
/// returning the observed outcome sequence.
pub async fn drive_split_to_completion(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Vec<split::Advance> {
    let mut outcomes = Vec::new();
    for step in 0..1_000_u32 {
        let outcome = split::advance(
            backend,
            manifest,
            key,
            partition,
            10_000 + u64::from(step),
            &retry(),
        )
        .await
        .expect("advance");
        match outcome {
            split::Advance::Idle | split::Advance::Completed { .. } => {
                outcomes.push(outcome);
                return outcomes;
            }
            _ => outcomes.push(outcome),
        }
    }
    panic!("split did not converge in 1000 steps");
}

/// Drives `merge::advance` until the partition is no longer making progress,
/// returning the observed outcome sequence.
pub async fn drive_merge_to_completion(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    partition: PartitionKey,
) -> Vec<merge::Advance> {
    let mut outcomes = Vec::new();
    for step in 0..1_000_u32 {
        let outcome = merge::advance(
            backend,
            manifest,
            key,
            partition,
            10_000 + u64::from(step),
            &retry(),
        )
        .await
        .expect("advance");
        match outcome {
            merge::Advance::Idle | merge::Advance::Completed | merge::Advance::Stalled => {
                outcomes.push(outcome);
                return outcomes;
            }
            _ => outcomes.push(outcome),
        }
    }
    panic!("merge did not converge in 1000 steps");
}

/// Asserts the error kind one injected commit fault produces.
pub fn assert_fault_kind(fault: CommitFault, error: &ktann::api::Error) {
    let expected = match fault {
        CommitFault::Abort => ErrorKind::RetryableAbort,
        _ => ErrorKind::CommitOutcomeUnknown,
    };
    assert_eq!(error.kind(), expected, "fault {fault:?}");
}

/// Enumerates every partition of one tree, following Child Entries and the
/// root's persisted split target slots.
pub async fn all_partitions(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> Vec<PartitionKey> {
    let mut seen = BTreeSet::new();
    let mut frontier = vec![pk(1)];
    while let Some(partition) = frontier.pop() {
        if !seen.insert(partition) {
            continue;
        }
        let Some(header) = header_of(backend, manifest, key, partition).await else {
            continue;
        };
        if let Some(state) = state_of(backend, manifest, key, partition).await
            && partition == pk(1)
            && let PartitionTransition::Splitting { left, right, .. }
            | PartitionTransition::DrainingSplit { left, right, .. } = state
        {
            frontier.push(left);
            frontier.push(right);
        }
        if header.level() > 1 {
            for entry in scan_child_entries(backend, manifest, key, partition).await {
                frontier.push(entry.child());
            }
        }
    }
    seen.into_iter().collect()
}

/// One drivable unit of Structure Maintenance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Work {
    /// `split::advance`: an in-flight split or an over-full Ready partition.
    Split,
    /// `merge::advance`: an in-flight merge or an under-full Ready non-root.
    Merge,
}

/// Orders maintenance candidates deterministically: in-flight splits, in-flight
/// merges, over-full Ready partitions, then under-full Ready non-roots.
/// Histories and concurrent drivers share this policy so replay ordering agrees.
pub fn collect_candidates(
    listing: &[(TreeKey, PartitionKey, PartitionHeader)],
    config: &IndexConfig,
) -> Vec<(TreeKey, PartitionKey, Work)> {
    let mut candidates = Vec::new();

    let mut in_flight_splits: Vec<_> = listing
        .iter()
        .filter(|(_, _, header)| {
            matches!(
                header.state(),
                PartitionState::Splitting | PartitionState::DrainingSplit
            )
        })
        .collect();
    in_flight_splits.sort_by_key(|(tree_key, partition, _)| (tree_key.clone(), *partition));
    candidates.extend(
        in_flight_splits
            .into_iter()
            .map(|(tree_key, partition, _)| (tree_key.clone(), *partition, Work::Split)),
    );

    let mut in_flight_merges: Vec<_> = listing
        .iter()
        .filter(|(_, _, header)| header.state() == PartitionState::Merging)
        .collect();
    in_flight_merges.sort_by_key(|(tree_key, partition, _)| (tree_key.clone(), *partition));
    candidates.extend(
        in_flight_merges
            .into_iter()
            .map(|(tree_key, partition, _)| (tree_key.clone(), *partition, Work::Merge)),
    );

    let maximum = config.max_leaf_partition_entries();
    let mut over_full: Vec<_> = listing
        .iter()
        .filter(|(_, _, header)| {
            header.state() == PartitionState::Ready && header.entry_count() > maximum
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
            .map(|(tree_key, partition, _)| (tree_key.clone(), *partition, Work::Split)),
    );

    let minimum = config.min_leaf_partition_entries();
    let mut under_full: Vec<_> = listing
        .iter()
        .filter(|(_, partition, header)| {
            partition.get() != 1
                && header.state() == PartitionState::Ready
                && header.entry_count() < minimum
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
            .map(|(tree_key, partition, _)| (tree_key.clone(), *partition, Work::Merge)),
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
    key: &TreeKey,
    source_state: PartitionTransition,
) {
    let index = manifest.logical_index_id();
    let root_digest = child_entry_digest_u128(pk(2), &[0.0], 0.0)
        .wrapping_add(child_entry_digest_u128(pk(3), &[10.0], 0.0))
        .to_be_bytes();
    txn.put(
        LogicalKey::Header {
            index,
            tree_key: key.clone(),
            partition: pk(1),
        },
        PersistentValue::PartitionHeader(
            PartitionHeader::new_internal(2, 2, 0, PartitionState::Ready, 2, 0, 0, root_digest)
                .unwrap(),
        ),
    )
    .await
    .unwrap();
    for (partition, epoch, state) in [
        (pk(2), 3, source_state),
        (
            pk(3),
            0,
            PartitionTransition::Ready {
                started_at_unix_millis: 100,
            },
        ),
    ] {
        txn.put(
            LogicalKey::Header {
                index,
                tree_key: key.clone(),
                partition,
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 0, epoch, state.state()).unwrap(),
            ),
        )
        .await
        .unwrap();
        txn.put(
            LogicalKey::State {
                index,
                tree_key: key.clone(),
                partition,
            },
            PersistentValue::PartitionState(state),
        )
        .await
        .unwrap();
    }
    for (child, centroid) in [(pk(2), 0.0), (pk(3), 10.0)] {
        txn.put(
            LogicalKey::ChildEntry {
                index,
                tree_key: key.clone(),
                partition: pk(1),
                child,
            },
            PersistentValue::ChildEntry(ChildEntry::new(child, vec![centroid])),
        )
        .await
        .unwrap();
    }
}

/// Typed `LogicalKey`/`PersistentValue` constructors scoped to one `(index, tree_key)`
/// so hand-staged fixtures keep their topology and transaction boundaries explicit.
pub struct TreeKeys<'a> {
    index: LogicalIndexId,
    key: &'a TreeKey,
}

impl<'a> TreeKeys<'a> {
    pub fn new(manifest: &IndexManifest, key: &'a TreeKey) -> Self {
        Self {
            index: manifest.logical_index_id(),
            key,
        }
    }

    pub fn header_key(&self, partition: PartitionKey) -> LogicalKey {
        LogicalKey::Header {
            index: self.index,
            tree_key: self.key.clone(),
            partition,
        }
    }

    pub fn state_key(&self, partition: PartitionKey) -> LogicalKey {
        LogicalKey::State {
            index: self.index,
            tree_key: self.key.clone(),
            partition,
        }
    }

    pub fn edge_key(&self, parent: PartitionKey, child: PartitionKey) -> LogicalKey {
        LogicalKey::ChildEntry {
            index: self.index,
            tree_key: self.key.clone(),
            partition: parent,
            child,
        }
    }

    pub fn header(
        &self,
        partition: PartitionKey,
        level: u32,
        count: u32,
        epoch: u64,
        state: PartitionState,
    ) -> (LogicalKey, PersistentValue) {
        (
            self.header_key(partition),
            PersistentValue::PartitionHeader(
                PartitionHeader::new(level, count, epoch, state).expect("header"),
            ),
        )
    }

    pub fn ready_header(
        &self,
        partition: PartitionKey,
        level: u32,
        count: u32,
    ) -> (LogicalKey, PersistentValue) {
        self.header(partition, level, count, 0, PartitionState::Ready)
    }

    pub fn state(
        &self,
        partition: PartitionKey,
        transition: PartitionTransition,
    ) -> (LogicalKey, PersistentValue) {
        (
            self.state_key(partition),
            PersistentValue::PartitionState(transition),
        )
    }

    pub fn ready_state(&self, partition: PartitionKey) -> (LogicalKey, PersistentValue) {
        self.state(
            partition,
            PartitionTransition::Ready {
                started_at_unix_millis: 100,
            },
        )
    }

    pub fn edge(
        &self,
        parent: PartitionKey,
        child: PartitionKey,
        centroid: f32,
    ) -> (LogicalKey, PersistentValue) {
        (
            self.edge_key(parent, child),
            PersistentValue::ChildEntry(ChildEntry::new(child, vec![centroid])),
        )
    }

    pub fn centroid(
        &self,
        partition: PartitionKey,
        centroid: f32,
    ) -> (LogicalKey, PersistentValue) {
        (
            LogicalKey::Centroid {
                index: self.index,
                tree_key: self.key.clone(),
                partition,
            },
            PersistentValue::PartitionCentroid(PartitionCentroid::new(vec![centroid])),
        )
    }
}

/// Fills canonical `child_digest` values on synthetic internal `PartitionHeader`s
/// whose digest is still zero when their `ChildEntry` rows are present in `entries`.
pub fn populate_internal_digests(entries: &mut [(LogicalKey, PersistentValue)]) {
    let mut digests: BTreeMap<(LogicalIndexId, TreeKey, PartitionKey), u128> = BTreeMap::new();
    for (key, value) in entries.iter() {
        if let (
            LogicalKey::ChildEntry {
                index,
                tree_key,
                partition,
                ..
            },
            PersistentValue::ChildEntry(entry),
        ) = (key, value)
        {
            let sum = digests
                .entry((*index, tree_key.clone(), *partition))
                .or_insert(0);
            *sum = sum.wrapping_add(child_entry_digest_u128(
                entry.child(),
                entry.centroid(),
                entry.model().dispersion(),
            ));
        }
    }
    for (key, value) in entries.iter_mut() {
        if let (
            LogicalKey::Header {
                index,
                tree_key,
                partition,
            },
            PersistentValue::PartitionHeader(hdr),
        ) = (key, value)
            && hdr.level() > 1
            && hdr.child_digest() == [0; 16]
            && let Some(&sum) = digests.get(&(*index, tree_key.clone(), *partition))
        {
            *hdr = PartitionHeader::new_internal(
                hdr.level(),
                hdr.entry_count(),
                hdr.cache_epoch(),
                hdr.state(),
                hdr.child_edits().max(u64::from(hdr.entry_count())),
                hdr.graph_epoch(),
                hdr.graph_edits(),
                sum.to_be_bytes(),
            )
            .expect("valid internal header");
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
        let mut sum = 0_u128;
        for entry in scan_child_entries(backend, manifest, tree_key, partition).await {
            sum = sum.wrapping_add(child_entry_digest_u128(
                entry.child(),
                entry.centroid(),
                entry.model().dispersion(),
            ));
        }
        let updated = PartitionHeader::new_internal(
            hdr.level(),
            hdr.entry_count(),
            hdr.cache_epoch(),
            hdr.state(),
            hdr.child_edits().max(u64::from(hdr.entry_count())),
            hdr.graph_epoch(),
            hdr.graph_edits(),
            sum.to_be_bytes(),
        )
        .expect("internal header");
        txn.put(
            LogicalKey::Header {
                index: manifest.logical_index_id(),
                tree_key: tree_key.clone(),
                partition,
            },
            PersistentValue::PartitionHeader(updated),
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
    entries: impl IntoIterator<Item = (LogicalKey, PersistentValue)>,
) {
    let mut entries: Vec<_> = entries.into_iter().collect();
    populate_internal_digests(&mut entries);
    for (key, value) in entries {
        txn.put(key, value).await.expect("put fixture entry");
    }
}
