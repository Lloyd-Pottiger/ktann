//! Untimed benchmark diagnostics, excluded from production builds.
//!
//! All helpers run outside core search hot loops and without shared locks or
//! feature-gated fields on production search types.

use std::collections::{BTreeMap, HashSet};

use bytes::Bytes;
use sha2::{Digest, Sha256};

use crate::api::{
    Error, ErrorKind, Index, LogicalIndexId, OperationOptions, PartitionKey, Result, SearchOutcome,
    SearchRequest,
};
use crate::observe::labels::Operation;
use crate::runtime::search::{SearchObserver, search_with_observer};
use crate::search::candidates::LeafCandidate;
use crate::storage::backend::{Backend, ReadOps, ScanLimits};
use crate::storage::keys::{self, KeyRange, LogicalKey, TreeKey};
use crate::storage::values::{PartitionState, PartitionTransition, PersistentValue, ValueCodec};
use crate::storage::{LogicalRange, ReadLogicalTxn};

/// Bounded point-read chunk size for untimed diagnostic lookups.
const DIAGNOSTIC_BATCH: usize = 256;

/// Untimed quality diagnostics for one graph-index query.
///
/// Retains only scanned leaf identities and aggregate truth-neighbor counts,
/// never a second copy of the candidate pool or a shared mutex.
#[derive(Clone, Debug)]
pub struct SearchDiagnostics {
    /// True neighbors present in scanned leaf bodies before RaBitQ selection.
    pub neighbors_in_leaves: usize,
    /// True neighbors admitted to exact reranking.
    pub neighbors_reranked: usize,
    /// Actual scanned leaf identities in deterministic traversal order.
    pub leaves: Vec<PartitionKey>,
}

/// Plain local observer that collects per-stage truth coverage without locks.
struct DiagnosticObserver {
    truth: HashSet<Bytes>,
    leaves: Vec<PartitionKey>,
    neighbors_reranked: usize,
}

impl DiagnosticObserver {
    fn new(truth: Vec<Bytes>) -> Self {
        Self {
            truth: truth.into_iter().collect(),
            leaves: Vec::new(),
            neighbors_reranked: 0,
        }
    }
}

impl SearchObserver for DiagnosticObserver {
    fn on_leaf(&mut self, partition: PartitionKey) {
        self.leaves.push(partition);
    }

    fn on_rerank_candidates(&mut self, candidates: &[LeafCandidate]) {
        self.neighbors_reranked = candidates
            .iter()
            .filter(|candidate| self.truth.contains(candidate.record_id()))
            .count();
    }
}

/// Executes production search with untimed truth-coverage diagnostics on a
/// caller-frozen single-tree graph fixture.
pub async fn search_diagnostics<B: Backend>(
    index: &Index<B>,
    request: SearchRequest,
    truth: Vec<Bytes>,
) -> Result<(SearchOutcome, SearchDiagnostics)> {
    if index.config().local_graph().is_none()
        || !index.config().tree_key_fields().is_empty()
        || truth.len() > request.k()
    {
        return Err(Error::invalid_argument());
    }
    let prepared = index.prepare_search(request)?;
    let manifest = index.manifest_arc();
    let (outcome, diagnostics) = index
        .run_foreground(
            Operation::Search,
            OperationOptions::default(),
            move |context| async move {
                let mut observer = DiagnosticObserver::new(truth);
                let outcome =
                    search_with_observer(&context, &manifest, prepared, &mut observer).await?;
                let scanned_leaves: HashSet<PartitionKey> =
                    observer.leaves.iter().copied().collect();
                let neighbors_in_leaves = count_truth_in_leaves(
                    context.backend_ref(),
                    &manifest,
                    &observer.truth,
                    &scanned_leaves,
                )
                .await?;
                let diagnostics = SearchDiagnostics {
                    neighbors_in_leaves,
                    neighbors_reranked: observer.neighbors_reranked,
                    leaves: observer.leaves,
                };
                Ok((outcome, diagnostics))
            },
        )
        .await?;
    Ok((outcome, diagnostics))
}

/// Resolves truth memberships in one snapshot of a caller-frozen graph fixture.
/// This bounded, untimed diagnostic is deliberately outside ordinary search.
pub async fn truth_leaves<B: Backend>(
    index: &Index<B>,
    ids: Vec<Bytes>,
) -> Result<Vec<(PartitionKey, u64)>> {
    let id = index.logical_index_id();
    index
        .run_foreground(
            Operation::Search,
            OperationOptions::default(),
            move |context| async move {
                truth_leaves_from_backend(context.backend().as_ref(), id, &ids).await
            },
        )
        .await
}

/// Summary of reachable partition readiness for benchmark settlement polling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PartitionSettlement {
    /// Total reachable partitions across all trees.
    pub partitions: usize,
    /// Reachable partitions not yet `Ready` or still above their Split Threshold.
    pub unfinished: usize,
}

impl PartitionSettlement {
    /// Returns whether every reachable partition is `Ready` and within its
    /// configured Split Threshold.
    #[must_use]
    pub const fn is_settled(self) -> bool {
        self.unfinished == 0
    }
}

/// Audits reachable partition readiness across an index's trees for benchmark
/// settlement polling.
pub async fn partition_settlement<B: Backend>(index: &Index<B>) -> Result<PartitionSettlement> {
    let manifest = index.manifest_arc();
    index
        .run_foreground(
            Operation::Search,
            OperationOptions::default(),
            move |context| async move {
                partition_settlement_from_backend(context.backend().as_ref(), &manifest).await
            },
        )
        .await
}

/// Streams a canonical leaf-membership/centroid fingerprint for benchmark
/// comparability checks.
///
/// Partition identities and raw membership bytes are included; internal
/// grouping and graph parameters are deliberately excluded.
pub async fn leaf_layout_fingerprint<B: Backend>(index: &Index<B>) -> Result<[u8; 32]> {
    let id = index.logical_index_id();
    index
        .run_foreground(
            Operation::Search,
            OperationOptions::default(),
            move |context| async move {
                leaf_layout_fingerprint_from_backend(context.backend().as_ref(), id).await
            },
        )
        .await
}

/// Counts how many unique truth Record IDs live in `scanned_leaves` using
/// bounded batched `RecordLocation` lookups.
async fn count_truth_in_leaves<B: Backend>(
    backend: &B,
    manifest: &crate::storage::values::IndexManifest,
    truth: &HashSet<Bytes>,
    scanned_leaves: &HashSet<PartitionKey>,
) -> Result<usize> {
    if truth.is_empty() || scanned_leaves.is_empty() {
        return Ok(0);
    }
    let index = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let ids: Vec<Bytes> = truth.iter().cloned().collect();
    let mut txn = backend.begin_read().await?;
    let mut count = 0_usize;
    for chunk in ids.chunks(DIAGNOSTIC_BATCH) {
        let mut keys = Vec::with_capacity(chunk.len());
        for id in chunk {
            keys.push(keys::location_key(index, id)?.into());
        }
        let values = txn.batch_get(keys).await?;
        if values.len() != chunk.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        for (id, raw) in chunk.iter().zip(values) {
            let Some(raw) = raw else {
                continue;
            };
            let PersistentValue::RecordLocation(location) = codec.decode(
                &LogicalKey::Location {
                    index,
                    id: id.clone(),
                },
                raw,
            )?
            else {
                return Err(Error::new(ErrorKind::Corruption));
            };
            if scanned_leaves.contains(&location.leaf()) {
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Resolves truth leaf memberships and exact leaf entry counts using bounded
/// batched reads.
async fn truth_leaves_from_backend<B: Backend>(
    backend: &B,
    index: LogicalIndexId,
    ids: &[Bytes],
) -> Result<Vec<(PartitionKey, u64)>> {
    if ids.len() > 65_536 {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    let corrupt = || Error::new(ErrorKind::Corruption);
    let mut txn = backend.begin_read().await?;
    let raw = txn
        .get(keys::manifest_key(index).into())
        .await?
        .ok_or_else(corrupt)?;
    let PersistentValue::IndexManifest(manifest) =
        ValueCodec::bootstrap().decode(&LogicalKey::Manifest(index), raw)?
    else {
        return Err(corrupt());
    };
    if manifest.config().local_graph().is_none() || !manifest.config().tree_key_fields().is_empty()
    {
        return Err(Error::invalid_argument());
    }
    let codec = ValueCodec::for_index(&manifest);

    // Batch-resolve every truth Record ID to its `(TreeKey, leaf)`.
    let mut located: Vec<(TreeKey, PartitionKey)> = Vec::with_capacity(ids.len());
    let mut unique_leaves: BTreeMap<PartitionKey, TreeKey> = BTreeMap::new();
    for chunk in ids.chunks(DIAGNOSTIC_BATCH) {
        let mut keys = Vec::with_capacity(chunk.len());
        for id in chunk {
            keys.push(keys::location_key(index, id)?.into());
        }
        let values = txn.batch_get(keys).await?;
        if values.len() != chunk.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        for (id, raw) in chunk.iter().zip(values) {
            let raw = raw.ok_or_else(corrupt)?;
            let PersistentValue::RecordLocation(location) = codec.decode(
                &LogicalKey::Location {
                    index,
                    id: id.clone(),
                },
                raw,
            )?
            else {
                return Err(corrupt());
            };
            let leaf = location.leaf();
            let tree_key = location.tree_key().clone();
            unique_leaves
                .entry(leaf)
                .or_insert_with(|| tree_key.clone());
            located.push((tree_key, leaf));
        }
    }

    // Batch-fetch each unique leaf's Header once to obtain its exact count.
    let leaf_list: Vec<(PartitionKey, TreeKey)> = unique_leaves.into_iter().collect();
    let mut counts: BTreeMap<PartitionKey, u32> = BTreeMap::new();
    for chunk in leaf_list.chunks(DIAGNOSTIC_BATCH) {
        let mut keys = Vec::with_capacity(chunk.len());
        for (leaf, tree_key) in chunk {
            keys.push(keys::header_key(index, tree_key, *leaf).into());
        }
        let values = txn.batch_get(keys).await?;
        if values.len() != chunk.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        for ((leaf, tree_key), raw) in chunk.iter().zip(values) {
            let raw = raw.ok_or_else(corrupt)?;
            let PersistentValue::PartitionHeader(header) = codec.decode(
                &LogicalKey::Header {
                    index,
                    tree_key: tree_key.clone(),
                    partition: *leaf,
                },
                raw,
            )?
            else {
                return Err(corrupt());
            };
            if header.level() != 1 {
                return Err(corrupt());
            }
            counts.insert(*leaf, header.entry_count());
        }
    }

    let mut result = Vec::with_capacity(located.len());
    for (_, leaf) in located {
        let count = *counts.get(&leaf).ok_or_else(corrupt)?;
        result.push((leaf, u64::from(count)));
    }
    Ok(result)
}

/// Streams a canonical leaf-membership/centroid fingerprint using bounded
/// batched header and centroid reads while preserving exact hash byte order.
async fn leaf_layout_fingerprint_from_backend<B: Backend>(
    backend: &B,
    index: LogicalIndexId,
) -> Result<[u8; 32]> {
    let corrupt = || Error::new(ErrorKind::Corruption);
    let mut txn = backend.begin_read().await?;
    let raw = txn
        .get(keys::manifest_key(index).into())
        .await?
        .ok_or_else(corrupt)?;
    let PersistentValue::IndexManifest(manifest) =
        ValueCodec::bootstrap().decode(&LogicalKey::Manifest(index), raw)?
    else {
        return Err(corrupt());
    };
    if manifest.config().local_graph().is_none() || !manifest.config().tree_key_fields().is_empty()
    {
        return Err(Error::invalid_argument());
    }
    let codec = ValueCodec::for_index(&manifest);
    let tree_key = TreeKey::encode(&[], &[])?;
    let raw = txn
        .get(keys::tree_manifest_key(index, &tree_key).into())
        .await?
        .ok_or_else(corrupt)?;
    let PersistentValue::TreeManifest(tree) = codec.decode(
        &LogicalKey::TreeManifest {
            index,
            tree_key: tree_key.clone(),
        },
        raw,
    )?
    else {
        return Err(corrupt());
    };
    let high_water = tree.partition_key_high_water().get();
    if high_water > 262_144 {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }

    let mut hash = Sha256::new();
    hash.update(b"ktann-benchmark-leaf-layout-v1");
    let mut start = 1_u64;
    while start <= high_water {
        let end = start
            .saturating_add(DIAGNOSTIC_BATCH as u64 - 1)
            .min(high_water);
        let chunk_len =
            usize::try_from(end - start + 1).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let mut header_keys = Vec::with_capacity(chunk_len);
        let mut partitions = Vec::with_capacity(chunk_len);
        for id in start..=end {
            let partition = PartitionKey::new(id)?;
            partitions.push(partition);
            header_keys.push(keys::header_key(index, &tree_key, partition).into());
        }
        let header_values = txn.batch_get(header_keys).await?;
        if header_values.len() != partitions.len() {
            return Err(Error::new(ErrorKind::Backend));
        }

        let mut leaves: Vec<(PartitionKey, u32)> = Vec::new();
        for (partition, raw) in partitions.into_iter().zip(header_values) {
            let Some(raw) = raw else {
                continue;
            };
            let PersistentValue::PartitionHeader(header) = codec.decode(
                &LogicalKey::Header {
                    index,
                    tree_key: tree_key.clone(),
                    partition,
                },
                raw,
            )?
            else {
                return Err(corrupt());
            };
            if header.level() == 1 {
                leaves.push((partition, header.entry_count()));
            }
        }

        if !leaves.is_empty() {
            let centroid_keys: Vec<Bytes> = leaves
                .iter()
                .map(|(partition, _)| keys::centroid_key(index, &tree_key, *partition).into())
                .collect();
            let centroid_values = txn.batch_get(centroid_keys).await?;
            if centroid_values.len() != leaves.len() {
                return Err(Error::new(ErrorKind::Backend));
            }
            for ((partition, entry_count), centroid) in leaves.into_iter().zip(centroid_values) {
                let centroid = centroid.ok_or_else(corrupt)?;
                hash.update(partition.get().to_le_bytes());
                hash.update(entry_count.to_le_bytes());
                hash.update((centroid.len() as u64).to_le_bytes());
                hash.update(centroid);
                let mut range = keys::leaf_entry_range(index, &tree_key, partition);
                loop {
                    let page = txn
                        .scan(
                            &range,
                            ScanLimits {
                                item_limit: 256,
                                byte_limit: 1 << 20,
                            },
                        )
                        .await?;
                    for item in page.items() {
                        let LogicalKey::LeafEntry { id, .. } = keys::decode_key(&[], item.key())?
                        else {
                            return Err(corrupt());
                        };
                        hash.update((id.len() as u64).to_le_bytes());
                        hash.update(id);
                        hash.update((item.value().len() as u64).to_le_bytes());
                        hash.update(item.value());
                    }
                    let Some(next) = page.next_start() else {
                        break;
                    };
                    range = KeyRange::new(next.to_vec(), range.end().to_vec());
                }
            }
        }
        start = end.saturating_add(1);
    }
    Ok(hash.finalize().into())
}

/// Walks every reachable partition in one snapshot to count total and
/// unfinished partitions without scanning leaf entries.
async fn partition_settlement_from_backend<B: Backend>(
    backend: &B,
    manifest: &crate::storage::values::IndexManifest,
) -> Result<PartitionSettlement> {
    const SCAN: ScanLimits = ScanLimits {
        item_limit: 256,
        byte_limit: 1 << 20,
    };
    let corrupt = || Error::new(ErrorKind::Corruption);
    let raw = backend.begin_read().await?;
    let mut txn = ReadLogicalTxn::for_index(raw, manifest);
    let index = manifest.logical_index_id();
    let config = manifest.config();

    let mut trees = Vec::new();
    let tree_range = LogicalRange::tree_manifests(manifest);
    let mut cursor = None;
    loop {
        let page = txn.scan(&tree_range, cursor.as_ref(), SCAN).await?;
        let (items, next) = page.into_parts();
        for item in items {
            match (item.key(), item.value()) {
                (
                    LogicalKey::TreeManifest { tree_key, .. },
                    PersistentValue::TreeManifest(tree),
                ) => trees.push((tree_key.clone(), tree.root())),
                _ => return Err(corrupt()),
            }
        }
        cursor = next;
        if cursor.is_none() {
            break;
        }
    }

    let mut partitions = 0_usize;
    let mut unfinished = 0_usize;
    for (tree_key, root) in trees {
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        seen.insert(root);
        while let Some(partition) = stack.pop() {
            let Some(PersistentValue::PartitionHeader(header)) = txn
                .get(LogicalKey::Header {
                    index,
                    tree_key: tree_key.clone(),
                    partition,
                })
                .await?
            else {
                return Err(corrupt());
            };
            partitions += 1;
            if header.state() != PartitionState::Ready
                || header.entry_count() > config.max_partition_entries(header.level())
            {
                unfinished += 1;
            }
            if matches!(
                header.state(),
                PartitionState::Splitting | PartitionState::DrainingSplit
            ) {
                let Some(PersistentValue::PartitionState(transition)) = txn
                    .get(LogicalKey::State {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                    })
                    .await?
                else {
                    return Err(corrupt());
                };
                if let PartitionTransition::Splitting { left, right, .. }
                | PartitionTransition::DrainingSplit { left, right, .. } = transition
                {
                    for target in [left, right] {
                        if !seen.contains(&target)
                            && txn
                                .get(LogicalKey::Header {
                                    index,
                                    tree_key: tree_key.clone(),
                                    partition: target,
                                })
                                .await?
                                .is_some()
                        {
                            seen.insert(target);
                            stack.push(target);
                        }
                    }
                }
            }
            if header.level() > 1 {
                let child_range = LogicalRange::child_entries(manifest, &tree_key, partition)?;
                let mut child_cursor = None;
                loop {
                    let page = txn.scan(&child_range, child_cursor.as_ref(), SCAN).await?;
                    let (items, next) = page.into_parts();
                    for item in items {
                        let PersistentValue::ChildEntry(entry) = item.value() else {
                            return Err(corrupt());
                        };
                        let child = entry.child();
                        if seen.insert(child) {
                            stack.push(child);
                        }
                    }
                    child_cursor = next;
                    if child_cursor.is_none() {
                        break;
                    }
                }
            }
        }
    }

    Ok(PartitionSettlement {
        partitions,
        unfinished,
    })
}
