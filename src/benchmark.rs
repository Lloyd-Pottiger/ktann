//! Untimed benchmark diagnostics, excluded from production builds.
//!
//! All helpers run outside core search hot loops and without shared locks or
//! feature-gated fields on production search types.

use std::collections::{BTreeMap, HashSet};

use bytes::Bytes;
use sha2::{Digest, Sha256};

use crate::api::{
    Error, ErrorKind, Index, PartitionKey, Result, SearchOutcome, SearchRequest, TreeId,
};
use crate::observe::labels::Operation;
use crate::runtime::search::{SearchObserver, search_with_observer};
use crate::search::candidates::SelectedCandidates;
use crate::storage::backend::{Backend, ScanLimits};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionState, PartitionTransition, PersistentValue,
};
use crate::storage::{LogicalRange, ReadLogicalTxn, topology};

/// Bounded point-read chunk size for untimed diagnostic lookups.
const DIAGNOSTIC_BATCH: usize = 256;

/// Untimed quality diagnostics for one single-tree benchmark query.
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

    fn on_rerank_candidates(&mut self, candidates: &SelectedCandidates) {
        self.neighbors_reranked = candidates
            .iter()
            .filter(|candidate| self.truth.contains(candidate.record_id()))
            .count();
    }
}

/// Executes production search with untimed truth-coverage diagnostics on a
/// caller-frozen single-tree benchmark fixture.
pub async fn search_diagnostics<B: Backend>(
    index: &Index<B>,
    request: SearchRequest,
    truth: Vec<Bytes>,
) -> Result<(SearchOutcome, SearchDiagnostics)> {
    if !index.config().tree_key_fields().is_empty() || truth.len() > request.k() {
        return Err(Error::invalid_argument());
    }
    let prepared = index.prepare_search(request)?;
    let manifest = index.manifest();
    let (outcome, diagnostics) = index
        .run_context_read_inline(Operation::Search, async |context| {
            let mut observer = DiagnosticObserver::new(truth);
            let outcome = search_with_observer(context, manifest, prepared, &mut observer).await?;
            let scanned_leaves: HashSet<PartitionKey> = observer.leaves.iter().copied().collect();
            let neighbors_in_leaves = count_truth_in_leaves(
                context.backend_ref(),
                manifest,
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
        })
        .await?;
    Ok((outcome, diagnostics))
}

/// Resolves truth memberships in one snapshot of a caller-frozen benchmark fixture.
/// This bounded, untimed diagnostic is deliberately outside ordinary search.
pub async fn truth_leaves<B: Backend>(
    index: &Index<B>,
    ids: Vec<Bytes>,
) -> Result<Vec<(PartitionKey, u64)>> {
    let manifest = index.manifest();
    index
        .run_borrowed_read_inline(Operation::Search, async |backend, _opts| {
            truth_leaves_from_backend(backend, manifest, &ids).await
        })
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
    let manifest = index.manifest();
    index
        .run_borrowed_read_inline(Operation::Search, async |backend, _opts| {
            partition_settlement_from_backend(backend, manifest).await
        })
        .await
}

/// Streams a canonical leaf-membership/centroid fingerprint for benchmark
/// comparability checks.
///
/// Partition identities and raw membership bytes are included; internal
/// grouping is deliberately excluded.
pub async fn leaf_layout_fingerprint<B: Backend>(index: &Index<B>) -> Result<[u8; 32]> {
    let manifest = index.manifest();
    index
        .run_borrowed_read_inline(Operation::Search, async |backend, _opts| {
            leaf_layout_fingerprint_from_backend(backend, manifest).await
        })
        .await
}

/// Counts how many unique truth Record IDs live in `scanned_leaves` using
/// bounded batched `RecordLocation` lookups.
async fn count_truth_in_leaves<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    truth: &HashSet<Bytes>,
    scanned_leaves: &HashSet<PartitionKey>,
) -> Result<usize> {
    if truth.is_empty() || scanned_leaves.is_empty() {
        return Ok(0);
    }
    let index = manifest.logical_index_id();
    let ids: Vec<Bytes> = truth.iter().cloned().collect();
    let mut txn = ReadLogicalTxn::for_index(backend.begin_read().await?, manifest);
    let mut count = 0_usize;
    for chunk in ids.chunks(DIAGNOSTIC_BATCH) {
        let keys: Vec<LogicalKey> = chunk
            .iter()
            .map(|id| LogicalKey::Location {
                index,
                id: id.clone(),
            })
            .collect();
        let values = txn.batch_get(keys).await?;
        for value in values {
            let Some(value) = value else {
                continue;
            };
            let PersistentValue::RecordLocation(location) = value else {
                return Err(Error::corruption());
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
    manifest: &IndexManifest,
    ids: &[Bytes],
) -> Result<Vec<(PartitionKey, u64)>> {
    if ids.len() > 65_536 {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    if !manifest.config().tree_key_fields().is_empty() {
        return Err(Error::invalid_argument());
    }
    let index = manifest.logical_index_id();
    let mut txn = ReadLogicalTxn::for_index(backend.begin_read().await?, manifest);

    // Batch-resolve every truth Record ID to its `(TreeId, leaf)`.
    let mut located: Vec<(TreeId, PartitionKey)> = Vec::with_capacity(ids.len());
    let mut unique_leaves: BTreeMap<PartitionKey, TreeId> = BTreeMap::new();
    for chunk in ids.chunks(DIAGNOSTIC_BATCH) {
        let keys: Vec<LogicalKey> = chunk
            .iter()
            .map(|id| LogicalKey::Location {
                index,
                id: id.clone(),
            })
            .collect();
        let values = txn.batch_get(keys).await?;
        for value in values {
            let Some(PersistentValue::RecordLocation(location)) = value else {
                return Err(Error::corruption());
            };
            let leaf = location.leaf();
            let tree_id = location.tree_id();
            unique_leaves.entry(leaf).or_insert(tree_id);
            located.push((tree_id, leaf));
        }
    }

    // Batch-fetch each unique leaf's Leaf Counter once to obtain its exact count.
    let leaf_list: Vec<(PartitionKey, TreeId)> = unique_leaves.into_iter().collect();
    let mut counts: BTreeMap<PartitionKey, u32> = BTreeMap::new();
    for chunk in leaf_list.chunks(DIAGNOSTIC_BATCH) {
        let keys: Vec<LogicalKey> = chunk
            .iter()
            .map(|&(leaf, tree_id)| LogicalKey::LeafCounter {
                index,
                tree_id,
                partition: leaf,
            })
            .collect();
        let values = txn.batch_get(keys).await?;
        for ((leaf, _), value) in chunk.iter().zip(values) {
            // Only leaves carry a Leaf Counter, so its presence proves level 1.
            let Some(PersistentValue::LeafCounter(counter)) = value else {
                return Err(Error::corruption());
            };
            let count = u32::try_from(counter.entry_count()).map_err(|_| Error::corruption())?;
            counts.insert(*leaf, count);
        }
    }

    let mut result = Vec::with_capacity(located.len());
    for (_, leaf) in located {
        let count = *counts.get(&leaf).ok_or_else(Error::corruption)?;
        result.push((leaf, u64::from(count)));
    }
    Ok(result)
}

/// Streams a canonical leaf-membership/centroid fingerprint using bounded
/// batched header and centroid reads while preserving exact hash byte order.
async fn leaf_layout_fingerprint_from_backend<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
) -> Result<[u8; 32]> {
    const SCAN: ScanLimits = ScanLimits {
        item_limit: 256,
        byte_limit: 1 << 20,
    };
    if !manifest.config().tree_key_fields().is_empty() {
        return Err(Error::invalid_argument());
    }
    let index = manifest.logical_index_id();
    let mut txn = ReadLogicalTxn::for_index(backend.begin_read().await?, manifest);
    let tree_key = TreeKey::encode(&[], &[])?;
    let Some(PersistentValue::TreeManifest(tree)) = txn
        .get(LogicalKey::TreeManifest { index, tree_key })
        .await?
    else {
        return Err(Error::corruption());
    };
    let tree_id = tree.tree_id();
    let dimension = manifest.config().dimension();
    let mut all_leaves: Vec<(PartitionKey, u32)> = Vec::new();
    let mut leaf_centroids: BTreeMap<PartitionKey, Vec<u8>> = BTreeMap::new();
    let mut seen: HashSet<PartitionKey> = HashSet::from([tree.root()]);
    let mut frontier: Vec<PartitionKey> = vec![tree.root()];
    let mut visited_partitions = 0_usize;

    while !frontier.is_empty() {
        let mut next_frontier = Vec::new();
        for chunk in frontier.chunks(DIAGNOSTIC_BATCH) {
            visited_partitions = visited_partitions.saturating_add(chunk.len());
            if visited_partitions > 262_144 {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            let headers = topology::read_headers(&mut txn, index, tree_id, chunk).await?;
            for (&partition, header) in chunk.iter().zip(headers) {
                let header = header.ok_or_else(Error::corruption)?;
                if header.level() == 1 {
                    all_leaves.push((partition, header.entry_count()));
                } else {
                    let is_level2 = header.level() == 2;
                    let range = LogicalRange::child_entries(manifest, tree_id, partition)?;
                    let mut cursor = None;
                    loop {
                        let (items, next) = txn
                            .scan_raw_validated(&range, cursor.as_ref(), SCAN)
                            .await?;
                        for (raw_key, raw_value) in items {
                            let LogicalKey::ChildEntry { child, .. } =
                                keys::decode_key(&[], &raw_key)?
                            else {
                                return Err(Error::corruption());
                            };
                            if !seen.insert(child) {
                                return Err(Error::corruption());
                            }
                            if is_level2 {
                                let centroid = ChildEntry::encoded_centroid_slice_for_level(
                                    &raw_value, dimension, 2,
                                )?;
                                leaf_centroids.insert(child, centroid.to_vec());
                            }
                            next_frontier.push(child);
                        }
                        cursor = next;
                        if cursor.is_none() {
                            break;
                        }
                    }
                }
            }
        }
        frontier = next_frontier;
    }
    all_leaves.sort_unstable_by_key(|&(partition, _)| partition);

    let mut hash = Sha256::new();
    hash.update(b"ktann-benchmark-leaf-layout");
    for (partition, entry_count) in all_leaves {
        let centroid = if partition == tree.root() {
            leaf_centroids
                .get(&partition)
                .map_or(&[][..], Vec::as_slice)
        } else {
            leaf_centroids
                .get(&partition)
                .map(Vec::as_slice)
                .ok_or_else(Error::corruption)?
        };
        hash.update(partition.get().to_le_bytes());
        hash.update(entry_count.to_le_bytes());
        hash.update((centroid.len() as u64).to_le_bytes());
        hash.update(centroid);
        let range = LogicalRange::leaf_entries(manifest, tree_id, partition)?;
        let mut cursor = None;
        loop {
            let (items, next) = txn
                .scan_raw_validated(&range, cursor.as_ref(), SCAN)
                .await?;
            for (raw_key, raw_value) in items {
                let LogicalKey::LeafEntry { id, .. } = keys::decode_key(&[], &raw_key)? else {
                    return Err(Error::corruption());
                };
                hash.update((id.len() as u64).to_le_bytes());
                hash.update(id);
                hash.update((raw_value.len() as u64).to_le_bytes());
                hash.update(raw_value);
            }
            cursor = next;
            if cursor.is_none() {
                break;
            }
        }
    }
    Ok(hash.finalize().into())
}

/// Walks every reachable partition in one snapshot to count total and
/// unfinished partitions without scanning leaf entries.
async fn partition_settlement_from_backend<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
) -> Result<PartitionSettlement> {
    const SCAN: ScanLimits = ScanLimits {
        item_limit: 256,
        byte_limit: 1 << 20,
    };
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
                (LogicalKey::TreeManifest { .. }, PersistentValue::TreeManifest(tree)) => {
                    trees.push((tree.tree_id(), tree.root()))
                }
                _ => return Err(Error::corruption()),
            }
        }
        cursor = next;
        if cursor.is_none() {
            break;
        }
    }

    let mut partitions = 0_usize;
    let mut unfinished = 0_usize;
    for (tree_id, root) in trees {
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        seen.insert(root);
        while let Some(partition) = stack.pop() {
            let header = topology::read_header(&mut txn, index, tree_id, partition).await?;
            partitions += 1;
            if header.state() != PartitionState::Ready
                || header.entry_count() > config.max_partition_entries(header.level())
            {
                unfinished += 1;
            }
            if let PartitionTransition::DrainingSplit { left, right } = header.transition() {
                for target in [left, right] {
                    if seen.insert(target) {
                        stack.push(target);
                    }
                }
            }
            if header.level() > 1 {
                let child_range = LogicalRange::child_entries(manifest, tree_id, partition)?;
                let mut child_cursor = None;
                loop {
                    let page = txn.scan(&child_range, child_cursor.as_ref(), SCAN).await?;
                    let (items, next) = page.into_parts();
                    for item in items {
                        let LogicalKey::ChildEntry { child, .. } = item.key() else {
                            return Err(Error::corruption());
                        };
                        if seen.insert(*child) {
                            stack.push(*child);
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
