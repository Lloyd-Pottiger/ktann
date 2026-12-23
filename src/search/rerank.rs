//! Exact Vector Record reranking for globally selected Leaf Entries.
//!
//! Only SQL TRUE entries qualify. Following ADR 0019, reranking trusts
//! atomically maintained projections: it first batch-probes
//! [`PartitionCache`] for validated canonical vector bytes (`f32` or `f16`) keyed by each
//! candidate's leaf provenance `(index, tree_id, partition, record_id,
//! cache_epoch)` (zero KV reads on warm hits). Cache misses batch-read only
//! `VectorRecord` keys from one snapshot and validate each `VectorRecord`'s frame, trailing filter fields,
//! and exact exhaustion before validating canonical little-endian vector bits
//! and exact eight-chain `f64` distance ranking — and only after full
//! fail-closed validation succeeds are leaf vectors published to
//! [`PartitionCache`]. Ties use unsigned lexicographic Record ID order, and L2
//! square roots run only on the final `<= k` winners.

use std::ops::Range;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};

use crate::api::{Error, ErrorKind, LogicalIndexId, Result, SearchHit, TreeId};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::ReadOps;
use crate::storage::values::VectorRecord;

use super::CoopBudget;
use super::cache::{
    CachedRecord, CachedRecordInstall, PartitionCache, RecordIdKey, record_entry_bytes,
};
use super::candidates::SelectedCandidates;
use super::numeric::{ExactQuery, compare_finite};

/// Target raw-record payload budget per backend rerank batch (4 MiB).
const TARGET_RECORD_BATCH_BYTES: usize = 4 * 1024 * 1024;
/// Upper bound matching backend point-read batch ceilings (`1,024`).
const MAX_RECORD_LOAD_BATCH: usize = 1_024;
/// Minimum batch size even at `MAX_DIMENSION`.
const MIN_RECORD_LOAD_BATCH: usize = 32;

/// Precision- and dimension-aware rerank batch size: up to 1,024 records for
/// compact vectors (avoiding extra FDB RTTs at large `k`) while keeping raw
/// in-flight record bytes near 4 MiB at extreme dimensions.
pub(crate) const fn record_load_batch(vector_bytes: usize) -> usize {
    let per_record = vector_bytes.saturating_add(64);
    let by_bytes = TARGET_RECORD_BATCH_BYTES / per_record;
    if by_bytes < MIN_RECORD_LOAD_BATCH {
        MIN_RECORD_LOAD_BATCH
    } else if by_bytes > MAX_RECORD_LOAD_BATCH {
        MAX_RECORD_LOAD_BATCH
    } else {
        by_bytes
    }
}

/// Exact hits and the number of authoritative Vector Records read.
///
/// Global candidate admission owns the rerank budget; this stage reports the
/// actual reads through `SearchBudgetUsage::exact_rerank_candidates`.
pub(crate) struct ExactRerankOutcome {
    hits: Vec<SearchHit>,
    exact_rerank_candidates: u32,
}

impl ExactRerankOutcome {
    /// Consumes the outcome and returns its hits.
    pub(crate) fn into_hits(self) -> Vec<SearchHit> {
        self.hits
    }

    /// Returns how many Vector Records were read and exactly reranked.
    pub(crate) const fn exact_rerank_candidates(&self) -> u32 {
        self.exact_rerank_candidates
    }
}

/// Loads original Vector Records and exactly reranks the selected candidates
/// using an [`ExactQuery`] already validated and normalized during search
/// preparation.
///
/// `candidates` are the certified candidates in ascending `(optimistic bound,
/// Record ID)` order; `exact_query` borrows the original unrotated caller
/// vector. Every load reads only `VectorRecord` keys from `txn`'s one
/// consistent snapshot in bounded batches.
///
/// Candidates are reranked in that order and reranking stops at the first
/// candidate whose optimistic bound exceeds the `k`-th exact ranking so far:
/// no later candidate can enter the top `k` within the bounds' confidence.
/// The evaluated set therefore depends only on bounds and exact rankings,
/// never on cache state. Chunks of that order batch cache probes and backend
/// reads: at a chunk's first cache miss, all of its remaining misses whose
/// bounds the current `k`-th ranking does not already exclude are read in one
/// batch, so stopping never adds a round trip. Each evaluated candidate is
/// counted in `exact_rerank_candidates`.
///
/// The stage fails closed. A missing `VectorRecord` or any malformed or
/// noncanonical `VectorRecord` bytes (including trailing filter fields) are
/// `Corruption`. Candidate selection has already validated that surviving
/// candidate Record IDs are unique.
///
/// `k` comes from a validated `SearchRequest` and is in `1..=MAX_K`.
///
/// Final ordering selects the top `k` by exact ranking value and then unsigned
/// lexicographic Record ID bytes, sorts those `<= k` winners, and builds Search
/// Hits carrying the caller-visible exact f64 distance. The result is
/// deterministic for identical inputs.
#[expect(
    clippy::too_many_arguments,
    reason = "rerank stage borrows snapshot transaction, shared cache, tree IDs, prepared query, candidates, and cooperative check without wrapping allocations"
)]
pub(crate) async fn exact_rerank_validated<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    trees: &[TreeId],
    exact_query: ExactQuery<'_>,
    mut candidates: SelectedCandidates,
    k: usize,
    coop: &mut CoopBudget,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<ExactRerankOutcome> {
    let mut scored: Vec<(u32, f64)> = Vec::with_capacity(candidates.len().min(4 * k));
    // Max-heap of the `k` smallest exact rankings so far; its top is the
    // current `k`-th exact ranking once full.
    let mut kth = TopKThreshold::new(k);
    if !candidates.is_empty() {
        let manifest = txn.require_manifest()?;
        let index = manifest.logical_index_id();
        let dimension = manifest.config().dimension();
        let vector_bytes = manifest
            .config()
            .vector_precision()
            .encoded_vector_bytes(dimension)
            .unwrap_or(usize::MAX);
        let batch_size = record_load_batch(vector_bytes);
        let record_work = 64 + dimension.saturating_mul(2);
        let cache_enabled = cache.capacity_bytes() > 0;
        let mut cached: Vec<Option<CachedRecord>> = Vec::new();
        let mut miss_indices = Vec::new();
        let mut raw_by_slot: Vec<Option<Bytes>> = Vec::new();
        // Chunks size the batched cache probes and backend reads: chunk 1
        // holds `max(5 * k, MIN_RERANK_CHUNK)` candidates so typical RaBitQ
        // stopping points clear in 1-2 backend round trips, and follow-up
        // chunks start at `max(2 * k, MIN_RERANK_CHUNK)` and double up to
        // `batch_size`.
        let mut chunk_size = batch_size.min(
            k.saturating_mul(INITIAL_RERANK_CHUNK_MULTIPLIER)
                .max(MIN_RERANK_CHUNK),
        );
        let mut next_chunk = batch_size.min(
            k.saturating_mul(NEXT_RERANK_CHUNK_MULTIPLIER)
                .max(MIN_RERANK_CHUNK),
        );
        let mut start = 0;
        while start < candidates.len() {
            check()?;
            if start > 0 {
                // Skip probing and reading candidates the current `k`-th
                // exact ranking already excludes.
                let remaining =
                    candidates.partition_point_in(start..candidates.len(), |opt| !kth.beyond(opt));
                if remaining == 0 {
                    break;
                }
                candidates.truncate(start + remaining);
                coop.yield_now(check).await?;
            }
            let batch_start = start;
            let batch_end = (start + chunk_size).min(candidates.len());
            let batch_len = batch_end - batch_start;
            chunk_size = next_chunk;
            next_chunk = batch_size.min(next_chunk.saturating_mul(2));
            start = batch_end;

            if cache_enabled {
                probe_batch_cache(
                    cache,
                    index,
                    trees,
                    &candidates,
                    batch_start..batch_end,
                    &mut cached,
                );
            } else {
                cached.clear();
                cached.resize(batch_len, None);
            }
            // Score the chunk in bound order until the stop rule fires.
            let mut stopped = false;
            let mut fetched = false;
            let mut uncharged = 0_usize;
            let mut to_install = Vec::new();
            let mut pending_install_bytes = 0_u64;
            let mut refused_bytes = 0_u64;
            let mut slot = 0_usize;
            while slot < batch_len {
                let cand_idx = batch_start + slot;
                if kth.beyond(candidates.optimistic(cand_idx)) {
                    stopped = true;
                    break;
                }
                if uncharged >= 32 {
                    coop.consume(uncharged * record_work, check).await?;
                    uncharged = 0;
                }
                if let Some(first) = cached[slot].as_ref() {
                    // Pair two consecutive cached hits when evaluating `slot`
                    // cannot lower the `k`-th threshold past `slot + 1`'s
                    // optimistic bound, preserving the exact evaluated set.
                    if slot + 1 < batch_len
                        && let Some(second) = cached[slot + 1].as_ref()
                        && kth.can_pair_next(candidates.optimistic(cand_idx + 1))
                    {
                        if let Some(Some(ahead0)) = cached.get(slot + RERANK_PREFETCH_DISTANCE) {
                            exact_query.prefetch_head(ahead0.bytes());
                        }
                        if let Some(Some(ahead1)) = cached.get(slot + RERANK_PREFETCH_DISTANCE + 1)
                        {
                            exact_query.prefetch_head(ahead1.bytes());
                        }
                        let (r0, r1) = exact_query.distance_pair_cached(first, second)?;
                        push_scored(&mut scored, &mut kth, cand_idx as u32, r0);
                        push_scored(&mut scored, &mut kth, (cand_idx + 1) as u32, r1);
                        uncharged += 2;
                        slot += 2;
                        continue;
                    }
                    if let Some(Some(ahead)) = cached.get(slot + RERANK_PREFETCH_DISTANCE) {
                        exact_query.prefetch_head(ahead.bytes());
                    }
                    let ranking = exact_query.distance_cached(first)?;
                    push_scored(&mut scored, &mut kth, cand_idx as u32, ranking);
                    uncharged += 1;
                    slot += 1;
                    continue;
                }
                if !fetched {
                    // Bounds only grow and the `k`-th ranking only shrinks, so
                    // candidates it already excludes can never be evaluated
                    // and the batch stops at them. Every miss reranking can
                    // still reach is read now, in one Record-ID-ordered batch,
                    // so stopping never adds a round trip and the evaluated
                    // set never depends on cache state.
                    fetched = true;
                    let reachable = slot
                        + candidates
                            .partition_point_in(cand_idx..batch_end, |opt| !kth.beyond(opt));
                    miss_indices.clear();
                    miss_indices.extend((slot..reachable).filter(|&i| cached[i].is_none()));
                    miss_indices.sort_unstable_by(|&left, &right| {
                        candidates
                            .record_id(batch_start + left)
                            .cmp(candidates.record_id(batch_start + right))
                    });
                    let raw = fetch_raw_records(
                        txn,
                        miss_indices
                            .iter()
                            .map(|&i| candidates.record_id(batch_start + i)),
                    )
                    .await?;
                    raw_by_slot.clear();
                    raw_by_slot.resize(batch_len, None);
                    for (&miss, value) in miss_indices.iter().zip(raw) {
                        raw_by_slot[miss] = value;
                    }
                }
                let raw = raw_by_slot[slot]
                    .take()
                    .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                // Gate record caching before allocating an `Arc<[u8]>` so 1-hit
                // misses under full/constrained caches skip heap allocation and
                // shard write locks.
                let id_bytes = candidates.record_id(cand_idx);
                let ready_to_cache = if cache_enabled {
                    let ready = candidates.leaf_ref(cand_idx);
                    let tree_id = trees[ready.tree as usize];
                    let entry_bytes = record_entry_bytes(id_bytes.len(), vector_bytes);
                    let key = (index, tree_id, ready.partition, id_bytes);
                    if cache.should_admit_record(key, entry_bytes, pending_install_bytes) {
                        Some((tree_id, ready, entry_bytes))
                    } else {
                        refused_bytes = refused_bytes.saturating_add(entry_bytes);
                        None
                    }
                } else {
                    None
                };
                // Validate frame, trailing filter fields, exact exhaustion, and
                // canonical LE vector bits before publishing validated
                // `CachedRecord` entries (ADR 0019).
                let (ranking, cached_rec) =
                    VectorRecord::decode_with(manifest, &raw, |vec_bytes| {
                        let (ranking, norm) = exact_query.distance_le_bytes_with_norm(vec_bytes)?;
                        let cached = ready_to_cache
                            .is_some()
                            .then(|| CachedRecord::new(Arc::from(vec_bytes), norm));
                        Ok((ranking, cached))
                    })?;
                if let Some(((tree_id, ready, entry_bytes), record)) =
                    ready_to_cache.zip(cached_rec)
                {
                    pending_install_bytes = pending_install_bytes.saturating_add(entry_bytes);
                    to_install.push(CachedRecordInstall {
                        index,
                        tree_id,
                        partition: ready.partition,
                        // Inline short IDs (`<= 16 B`) with zero heap allocation
                        // and detach longer IDs from the per-search arena.
                        record_id: RecordIdKey::from_slice(id_bytes),
                        epoch: ready.epoch,
                        record,
                    });
                }
                push_scored(&mut scored, &mut kth, cand_idx as u32, ranking);
                uncharged += 1;
                slot += 1;
            }
            if uncharged > 0 {
                coop.consume(uncharged * record_work, check).await?;
            }
            cache.install_admitted_record_batch(to_install, refused_bytes);
            if stopped {
                break;
            }
        }
    }

    let evaluated = scored.len();
    let cmp_scored = |left: &(u32, f64), right: &(u32, f64)| {
        compare_finite(left.1, right.1).then_with(|| {
            candidates
                .record_id(left.0 as usize)
                .cmp(candidates.record_id(right.0 as usize))
        })
    };
    if scored.len() > k {
        scored.select_nth_unstable_by(k - 1, cmp_scored);
        scored.truncate(k);
    }
    scored.sort_unstable_by(cmp_scored);

    // Pack the `<= k` returned IDs into one contiguous slab so finalizing hits
    // detaches from the candidate arena in one allocation instead of `k`.
    let total_id_bytes: usize = scored
        .iter()
        .map(|&(idx, _)| candidates.record_id(idx as usize).len())
        .sum();
    let mut id_slab = BytesMut::with_capacity(total_id_bytes);
    let mut hits = Vec::with_capacity(scored.len());
    for (idx, ranking) in scored {
        id_slab.extend_from_slice(candidates.record_id(idx as usize));
        hits.push(SearchHit::from_validated(
            id_slab.split().freeze(),
            exact_query.public_distance(ranking),
        ));
    }

    Ok(ExactRerankOutcome {
        hits,
        exact_rerank_candidates: u32::try_from(evaluated)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?,
    })
}

/// Smallest rerank chunk, so early stopping rarely costs an extra round trip.
const MIN_RERANK_CHUNK: usize = 32;

/// Initial rerank chunk multiplier on `k`, sized to reach the typical RaBitQ
/// early-stopping point in 1-2 backend round trips without over-reading.
const INITIAL_RERANK_CHUNK_MULTIPLIER: usize = 5;

/// Follow-up rerank chunk multiplier on `k` before doubling to `batch_size`.
const NEXT_RERANK_CHUNK_MULTIPLIER: usize = 2;

/// Compact binary max-heap of the `k` smallest finite exact rankings so far.
///
/// Exposing both the `k`-th smallest (`heap[0]`) and the second-largest
/// (`max(heap[1], heap[2])`) lets warm reranking score consecutive cached pairs
/// whenever evaluating the first candidate cannot lower the threshold past the
/// second's optimistic bound, keeping the evaluated set identical cold or warm.
struct TopKThreshold {
    k: usize,
    heap: Vec<f64>,
}

impl TopKThreshold {
    fn new(k: usize) -> Self {
        Self {
            k,
            heap: Vec::with_capacity(k),
        }
    }

    /// Whether `optimistic` strictly exceeds the `k`-th smallest exact ranking.
    #[inline]
    fn beyond(&self, optimistic: f64) -> bool {
        self.k > 0 && self.heap.len() == self.k && optimistic > self.heap[0]
    }

    /// Whether evaluating the current candidate cannot cause early stopping
    /// before evaluating the next candidate at `next_optimistic`.
    #[inline]
    fn can_pair_next(&self, next_optimistic: f64) -> bool {
        let len = self.heap.len();
        if len + 1 < self.k {
            return true;
        }
        if len + 1 == self.k {
            return len > 0 && next_optimistic <= self.heap[0];
        }
        match self.k {
            0 | 1 => false,
            2 => next_optimistic <= self.heap[1],
            _ => next_optimistic <= self.heap[1].max(self.heap[2]),
        }
    }

    /// Inserts a finite exact `ranking`, keeping the `k` smallest values.
    #[inline]
    fn push(&mut self, ranking: f64) {
        if self.heap.len() < self.k {
            let mut idx = self.heap.len();
            self.heap.push(ranking);
            while idx > 0 {
                let parent = (idx - 1) >> 1;
                if self.heap[parent] < self.heap[idx] {
                    self.heap.swap(parent, idx);
                    idx = parent;
                } else {
                    break;
                }
            }
        } else if self.k > 0 && ranking < self.heap[0] {
            self.heap[0] = ranking;
            let len = self.heap.len();
            let mut idx = 0;
            loop {
                let left = (idx << 1) + 1;
                if left >= len {
                    break;
                }
                let right = left + 1;
                let largest = if right < len && self.heap[right] > self.heap[left] {
                    right
                } else {
                    left
                };
                if self.heap[largest] > self.heap[idx] {
                    self.heap.swap(idx, largest);
                    idx = largest;
                } else {
                    break;
                }
            }
        }
    }
}

/// Records one exact ranking and keeps `kth` at the `k` smallest rankings.
#[inline]
fn push_scored(scored: &mut Vec<(u32, f64)>, kth: &mut TopKThreshold, cand_idx: u32, ranking: f64) {
    kth.push(ranking);
    scored.push((cand_idx, ranking));
}

/// Candidates scored ahead of the vector being prefetched.
const RERANK_PREFETCH_DISTANCE: usize = 2;

/// Batch-probes `cache` for every candidate in `batch` directly into caller-reused
/// `cached` with zero intermediate request allocations.
fn probe_batch_cache(
    cache: &PartitionCache,
    index: LogicalIndexId,
    trees: &[TreeId],
    candidates: &SelectedCandidates,
    batch: Range<usize>,
    cached: &mut Vec<Option<CachedRecord>>,
) {
    let base = batch.start;
    let len = batch.len();
    cache.lookup_record_batch_into(
        index,
        len,
        |offset| {
            let cand_idx = base + offset;
            let leaf = candidates.leaf_ref(cand_idx);
            (
                trees[leaf.tree as usize],
                leaf.partition,
                candidates.record_id(cand_idx),
                leaf.epoch,
            )
        },
        cached,
    );
}

async fn fetch_raw_records<'a, T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    ids: impl ExactSizeIterator<Item = &'a [u8]> + Clone,
) -> Result<std::vec::IntoIter<Option<Bytes>>> {
    if ids.len() == 0 {
        return Ok(Vec::new().into_iter());
    }
    // `batch_get_raw_records` returns exactly one slot per requested ID.
    Ok(txn.batch_get_raw_records(ids).await?.into_iter())
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use bytes::Bytes;

    use crate::api::{
        DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric, PartitionKey, Result,
        TreeId, Value,
    };
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys;
    use crate::storage::test_support::{MockReadTxn, tid};
    use crate::storage::values::{IndexManifest, RecordLocation, VectorRecord};

    use super::super::CoopBudget;
    use super::super::cache::{PartitionCache, record_entry_bytes};
    use super::super::candidates::{LeafRef, SelectedCandidates};
    use super::super::numeric::MetricKernel;
    use super::super::test_support::exact_query;
    use super::{ExactRerankOutcome, exact_rerank_validated};

    const DIMENSION: usize = 3;
    const SEED: [u8; 32] = [7; 32];
    const QUERY: [f32; DIMENSION] = [3.5, -2.0, 7.25];

    #[derive(Clone)]
    struct TestRecord {
        id: String,
        vector: [f32; DIMENSION],
        bucket: i64,
        tag: Option<&'static str>,
        score: Option<f64>,
    }

    impl TestRecord {
        fn fields(&self) -> Vec<Value> {
            vec![
                Value::I64(self.bucket),
                self.tag
                    .map_or(Value::Null, |tag| Value::String(tag.to_owned())),
                self.score.map_or(Value::Null, Value::F64),
            ]
        }
    }

    fn manifest(metric: Metric) -> IndexManifest {
        let fields = vec![
            FieldSchema::new("bucket", DataType::I64).expect("valid field"),
            FieldSchema::new("tag", DataType::String)
                .expect("valid field")
                .nullable(),
            FieldSchema::new("score", DataType::F64)
                .expect("valid field")
                .nullable(),
        ];
        let config = IndexConfig::new(DIMENSION, metric)
            .expect("valid config")
            .with_fields(fields)
            .expect("valid fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("valid tree key fields");
        crate::storage::test_support::test_manifest(1, config, SEED)
    }

    /// A deterministic, replayable record set with NULLs and boundary values.
    fn fixture_records(count: i32) -> Vec<TestRecord> {
        let mut rng = crate::storage::test_support::TestRng::new(0x2545_f491);
        (0..count)
            .map(|index| TestRecord {
                id: format!("r{index:02}"),
                vector: [
                    rng.next_f32_symmetric(10.0) + 1.0,
                    rng.next_f32_symmetric(10.0),
                    rng.next_f32_symmetric(10.0),
                ],
                bucket: i64::from(index % 4),
                tag: match index % 3 {
                    0 => None,
                    1 => Some("red"),
                    _ => Some("blue"),
                },
                score: match index % 4 {
                    0 => None,
                    1 => Some(0.0),
                    2 => Some(1.5),
                    _ => Some(-2.5),
                },
            })
            .collect()
    }

    fn tree_id(bucket: i64) -> TreeId {
        tid(u64::try_from(bucket + 1).expect("positive bucket"))
    }

    fn leaf(value: u64) -> PartitionKey {
        crate::storage::test_support::pk(value)
    }

    /// One `(Record ID, optimistic bound, leaf)` rerank input.
    type Candidate = (Bytes, f64, LeafRef);

    fn candidate(record: &TestRecord, rough: f64) -> Candidate {
        let leaf_ref = LeafRef {
            tree: 0,
            partition: leaf(1),
            epoch: 1,
        };
        (
            Bytes::copy_from_slice(record.id.as_bytes()),
            rough,
            leaf_ref,
        )
    }

    fn record_item(manifest: &IndexManifest, record: &TestRecord) -> (Vec<u8>, Vec<u8>) {
        let id = Bytes::copy_from_slice(record.id.as_bytes());
        let key = keys::record_key(manifest.logical_index_id(), &id).expect("record key");
        let value = VectorRecord::new(record.vector.to_vec(), record.fields())
            .encode(manifest)
            .expect("encode record");
        (key, value)
    }

    fn location_item(
        manifest: &IndexManifest,
        record: &TestRecord,
        leaf: u64,
    ) -> (Vec<u8>, Vec<u8>) {
        let id = Bytes::copy_from_slice(record.id.as_bytes());
        let key = keys::location_key(manifest.logical_index_id(), &id).expect("location key");
        let value = RecordLocation::new(tree_id(record.bucket), self::leaf(leaf)).encode();
        (key, value)
    }

    fn record_data(manifest: &IndexManifest, records: &[TestRecord]) -> Vec<(Vec<u8>, Vec<u8>)> {
        records
            .iter()
            .map(|record| record_item(manifest, record))
            .collect()
    }

    /// A rerank fixture mock: the rerank stage only point-reads Vector Records;
    /// it never scans.
    fn mock_txn(items: Vec<(Vec<u8>, Vec<u8>)>) -> MockReadTxn {
        MockReadTxn::new(items).with_failing_scans()
    }

    async fn rerank(
        manifest: &IndexManifest,
        txn: MockReadTxn,
        candidates: Vec<Candidate>,
        k: usize,
    ) -> Result<ExactRerankOutcome> {
        let mut txn = ReadLogicalTxn::for_index(txn, manifest);
        let kernel =
            MetricKernel::new(DIMENSION, manifest.config().metric()).expect("valid kernel");
        let mut coop = CoopBudget::new();
        exact_rerank_validated(
            &mut txn,
            &PartitionCache::new(0),
            &[],
            exact_query(kernel, &QUERY),
            SelectedCandidates::from_test(candidates),
            k,
            &mut coop,
            &|| Ok(()),
        )
        .await
    }

    fn compare(left: f64, right: f64) -> Ordering {
        if left < right {
            Ordering::Less
        } else if left > right {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }

    fn oracle_topk(metric: Metric, records: &[&TestRecord], k: usize) -> Vec<(Bytes, f64)> {
        let mut scored: Vec<(Bytes, f64)> = records
            .iter()
            .map(|record| {
                (
                    Bytes::copy_from_slice(record.id.as_bytes()),
                    crate::search::test_support::exact_distance(metric, &QUERY, &record.vector),
                )
            })
            .collect();
        scored.sort_by(|left, right| compare(left.1, right.1).then_with(|| left.0.cmp(&right.0)));
        scored.truncate(k);
        scored
    }

    fn assert_hits(outcome: &ExactRerankOutcome, expected: &[(Bytes, f64)]) {
        assert_eq!(outcome.hits.len(), expected.len());
        for (hit, (id, distance)) in outcome.hits.iter().zip(expected) {
            assert_eq!(hit.id(), id);
            assert_eq!(hit.distance(), *distance);
        }
    }

    /// Unscreenable candidates (`-inf` bounds) that reranking always evaluates.
    fn candidates(records: &[TestRecord]) -> Vec<Candidate> {
        records
            .iter()
            .map(|record| candidate(record, f64::NEG_INFINITY))
            .collect()
    }

    #[tokio::test]
    async fn rerank_matches_the_brute_force_oracle_for_every_metric() {
        let records = fixture_records(24);
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            let manifest = manifest(metric);
            let data = record_data(&manifest, &records);
            let expected_reads = records.len() as u32;
            let outcome = rerank(&manifest, mock_txn(data), candidates(&records), 5)
                .await
                .expect("rerank succeeds");
            let expected = oracle_topk(metric, &records.iter().collect::<Vec<_>>(), 5);
            assert_hits(&outcome, &expected);
            assert_eq!(outcome.exact_rerank_candidates(), expected_reads);
        }
    }

    #[tokio::test]
    async fn a_missing_record_is_corruption() {
        let manifest = manifest(Metric::L2);
        let records = fixture_records(24);
        let outcome = rerank(
            &manifest,
            mock_txn(vec![]),
            vec![candidate(&records[0], 0.0)],
            1,
        )
        .await;
        assert_eq!(
            outcome.err().map(|error| error.kind()),
            Some(ErrorKind::Corruption)
        );
    }

    #[tokio::test]
    async fn rerank_reads_only_record_keys_per_adr_0019() {
        let manifest = manifest(Metric::L2);
        let records = fixture_records(6);

        // No RecordLocation rows exist at all (or they point elsewhere): rerank
        // reads only VectorRecord keys, issuing exactly N point reads.
        let mut data = record_data(&manifest, &records);
        data.push(location_item(&manifest, &records[0], 99));
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let kernel =
            MetricKernel::new(DIMENSION, manifest.config().metric()).expect("valid kernel");
        let mut coop = CoopBudget::new();
        let outcome = exact_rerank_validated(
            &mut txn,
            &PartitionCache::new(0),
            &[],
            exact_query(kernel, &QUERY),
            SelectedCandidates::from_test(candidates(&records)),
            3,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("rerank reads only VectorRecord keys");
        let expected = oracle_topk(Metric::L2, &records.iter().collect::<Vec<_>>(), 3);
        assert_hits(&outcome, &expected);
        assert_eq!(txn.into_raw().batch_sizes, vec![records.len()]);
    }

    #[tokio::test]
    async fn malformed_vector_record_bytes_fail_closed_as_corruption() {
        let manifest = manifest(Metric::L2);
        let record = TestRecord {
            id: "r00".to_owned(),
            vector: [1.0, 2.0, 3.0],
            bucket: 1,
            tag: Some("ok"),
            score: Some(1.5),
        };
        let (key, valid) = record_item(&manifest, &record);
        let mut wrong_tag = valid.clone();
        wrong_tag[0] = 0x05;
        let mut truncated = valid.clone();
        truncated.pop();
        let mut trailing_byte = valid;
        trailing_byte.push(0);

        for bad in [Vec::new(), wrong_tag, truncated, trailing_byte] {
            let outcome = rerank(
                &manifest,
                mock_txn(vec![(key.clone(), bad)]),
                vec![candidate(&record, 0.0)],
                1,
            )
            .await;
            assert_eq!(
                outcome.err().map(|error| error.kind()),
                Some(ErrorKind::Corruption)
            );
        }
    }

    #[tokio::test]
    async fn empty_candidates_do_not_load_records() {
        let manifest = manifest(Metric::L2);
        let outcome = rerank(&manifest, mock_txn(vec![]), vec![], 1)
            .await
            .expect("rerank succeeds");
        assert!(outcome.hits.is_empty());
        assert_eq!(outcome.exact_rerank_candidates(), 0);
    }

    #[tokio::test]
    async fn record_loads_respect_bounded_backend_batches() {
        let manifest = manifest(Metric::L2);
        let batch_size = super::record_load_batch(DIMENSION * 4);
        assert_eq!(super::record_load_batch(1_536 * 2), 1_024);
        assert!(super::record_load_batch(1_536 * 4) < 1_024);
        assert!(super::record_load_batch(3_072 * 2) > super::record_load_batch(3_072 * 4));
        // Force a full batch and a partial batch. Each candidate reads one
        // Record key, so max_batch_size == batch_size admits both
        // batches while rejecting any unbounded or 2x-key read.
        let records = fixture_records(batch_size as i32 + 6);
        let data = record_data(&manifest, &records);
        let mut txn = mock_txn(data);
        txn.max_batch_size = batch_size;
        let outcome = rerank(&manifest, txn, candidates(&records), 5)
            .await
            .expect("batched rerank succeeds");
        let expected = oracle_topk(Metric::L2, &records.iter().collect::<Vec<_>>(), 5);
        assert_hits(&outcome, &expected);
        assert_eq!(outcome.exact_rerank_candidates(), records.len() as u32);
    }

    /// With valid lower bounds in ascending order, reranking stops at the
    /// first bound beyond the `k`-th exact ranking yet returns the exact top
    /// `k`. Cold and warm passes evaluate the same candidates: the cold pass
    /// reads its first chunk in one batch, the warm pass reads nothing.
    #[tokio::test]
    async fn reranking_stops_at_the_first_bound_beyond_the_kth_ranking_cold_or_warm() {
        let manifest = manifest(Metric::L2);
        let records = fixture_records(300);
        let data = record_data(&manifest, &records);
        // Bounds on the squared-L2 ranking scale.
        let mut bounded: Vec<(f64, &TestRecord)> = records
            .iter()
            .map(|record| {
                let exact =
                    crate::search::test_support::exact_distance(Metric::L2, &QUERY, &record.vector);
                (exact * exact, record)
            })
            .collect();
        bounded.sort_by(|left, right| left.0.total_cmp(&right.0));
        let ordered = || -> SelectedCandidates {
            SelectedCandidates::from_test(
                bounded
                    .iter()
                    .map(|&(exact, record)| candidate(record, exact * 0.999)),
            )
        };
        let k = 5;
        let trees = [tree_id(0)];
        let cache = PartitionCache::new(1 << 20);
        let kernel = MetricKernel::new(DIMENSION, Metric::L2).expect("valid kernel");
        let mut coop = CoopBudget::new();
        let expected = oracle_topk(Metric::L2, &records.iter().collect::<Vec<_>>(), k);

        let mut cold_txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let cold = exact_rerank_validated(
            &mut cold_txn,
            &cache,
            &trees,
            exact_query(kernel, &QUERY),
            ordered(),
            k,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("cold rerank");
        assert_hits(&cold, &expected);
        assert_eq!(
            cold_txn.into_raw().batch_sizes,
            vec![super::MIN_RERANK_CHUNK]
        );

        let mut warm_txn = ReadLogicalTxn::for_index(mock_txn(vec![]), &manifest);
        let warm = exact_rerank_validated(
            &mut warm_txn,
            &cache,
            &trees,
            exact_query(kernel, &QUERY),
            ordered(),
            k,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("warm rerank");
        assert_hits(&warm, &expected);
        assert!(warm_txn.into_raw().batch_sizes.is_empty());
        let kth = bounded[k - 1].0;
        let needed = bounded
            .iter()
            .take_while(|&&(exact, _)| exact * 0.999 <= kth)
            .count();
        assert!(needed < super::MIN_RERANK_CHUNK);
        assert_eq!(cold.exact_rerank_candidates(), needed as u32);
        assert_eq!(warm.exact_rerank_candidates(), needed as u32);
    }

    /// Records `r00..r39` at squared-L2 rankings `i^2` with valid finite
    /// bounds `i^2 / 8`; for `k = 5` the 5th ranking is `16`, so reranking
    /// evaluates candidates `0..=11` (`i^2 / 8 <= 16`) in the 32-candidate
    /// first chunk.
    fn monotone_records() -> Vec<TestRecord> {
        (0..40_i32)
            .map(|i| TestRecord {
                id: format!("r{i:02}"),
                vector: [QUERY[0] + i as f32, QUERY[1], QUERY[2]],
                bucket: 0,
                tag: None,
                score: None,
            })
            .collect()
    }

    /// Candidates of [`monotone_records`] in bound order.
    fn monotone_candidates(records: &[TestRecord]) -> Vec<Candidate> {
        records
            .iter()
            .enumerate()
            .map(|(i, record)| candidate(record, (i * i) as f64 / 8.0))
            .collect()
    }

    /// A chunk interleaving cache hits and misses after the `k`-th ranking
    /// fills reads, in one batch, only the misses from the first miss up to
    /// the candidates that ranking already excludes, and evaluates exactly
    /// what a cold run evaluates.
    #[tokio::test]
    async fn interleaved_hits_and_misses_read_only_reachable_misses_once() {
        let manifest = manifest(Metric::L2);
        let records = monotone_records();
        let data = record_data(&manifest, &records);
        let k = 5;
        let trees = [tree_id(0)];
        let kernel = MetricKernel::new(DIMENSION, Metric::L2).expect("valid kernel");
        let expected = oracle_topk(Metric::L2, &records.iter().collect::<Vec<_>>(), k);
        let run = async |cache: &PartitionCache, candidates: Vec<Candidate>, k: usize| {
            let mut txn = ReadLogicalTxn::for_index(mock_txn(data.clone()), &manifest);
            let outcome = exact_rerank_validated(
                &mut txn,
                cache,
                &trees,
                exact_query(kernel, &QUERY),
                SelectedCandidates::from_test(candidates),
                k,
                &mut CoopBudget::new(),
                &|| Ok(()),
            )
            .await
            .expect("rerank succeeds");
            (outcome, txn.into_raw().batch_sizes)
        };

        let (cold, cold_batches) = run(
            &PartitionCache::new(1 << 20),
            monotone_candidates(&records),
            k,
        )
        .await;
        assert_hits(&cold, &expected);
        assert_eq!(cold_batches, vec![super::MIN_RERANK_CHUNK]);
        assert_eq!(cold.exact_rerank_candidates(), 12);

        // Warm `0..=5` and every even candidate after them: the first miss is
        // candidate 7, after the 5th ranking (16) is known, so only the misses
        // 7, 9, and 11 are still reachable.
        let cache = PartitionCache::new(1 << 20);
        let warmed: Vec<Candidate> = records
            .iter()
            .enumerate()
            .filter(|&(i, _)| i <= 5 || i % 2 == 0)
            .map(|(_, record)| candidate(record, f64::NEG_INFINITY))
            .collect();
        let warmed_len = warmed.len();
        let (prewarm, _) = run(&cache, warmed, 1).await;
        assert_eq!(prewarm.exact_rerank_candidates(), warmed_len as u32);
        let (mixed, mixed_batches) = run(&cache, monotone_candidates(&records), k).await;
        assert_hits(&mixed, &expected);
        assert_eq!(mixed_batches, vec![3]);
        assert_eq!(
            mixed.exact_rerank_candidates(),
            cold.exact_rerank_candidates()
        );
    }

    /// A malformed record that is read with its chunk but lies beyond the
    /// stop point is never decoded, so it cannot fail the search; the same
    /// record inside the evaluated prefix is Corruption.
    #[tokio::test]
    async fn malformed_record_read_after_the_stop_point_is_not_decoded() {
        let manifest = manifest(Metric::L2);
        let records = monotone_records();
        let expected = oracle_topk(Metric::L2, &records.iter().collect::<Vec<_>>(), 5);
        let corrupt = |index: usize| {
            let mut data = record_data(&manifest, &records);
            data[index].1.push(0);
            data
        };
        let mut txn = ReadLogicalTxn::for_index(mock_txn(corrupt(20)), &manifest);
        let kernel = MetricKernel::new(DIMENSION, Metric::L2).expect("valid kernel");
        let outcome = exact_rerank_validated(
            &mut txn,
            &PartitionCache::new(0),
            &[],
            exact_query(kernel, &QUERY),
            SelectedCandidates::from_test(monotone_candidates(&records)),
            5,
            &mut CoopBudget::new(),
            &|| Ok(()),
        )
        .await
        .expect("a corrupt record beyond the stop point is never decoded");
        assert_hits(&outcome, &expected);
        assert_eq!(txn.into_raw().batch_sizes, vec![super::MIN_RERANK_CHUNK]);

        let error = rerank(
            &manifest,
            mock_txn(corrupt(10)),
            monotone_candidates(&records),
            5,
        )
        .await
        .err()
        .map(|error| error.kind());
        assert_eq!(error, Some(ErrorKind::Corruption));
    }

    /// Chunk-1 sizing (`max(5 * k, MIN_RERANK_CHUNK)` capped by `record_load_batch`)
    /// preserves deterministic top-k hit ordering and early stopping across
    /// `k = 1, 10, 100, 1000`.
    #[tokio::test]
    async fn chunk_schedule_preserves_determinism_and_early_stopping_across_k() {
        let manifest = manifest(Metric::L2);
        let batch_size = super::record_load_batch(DIMENSION * 4);
        assert_eq!(super::record_load_batch(1_536 * 2), 1_024);
        assert!(super::record_load_batch(1_536 * 4) < 1_024);
        assert!(super::record_load_batch(3_072 * 2) > super::record_load_batch(3_072 * 4));
        // Distinct monotonic rankings `i^2` so Chunk 1's tight lower bounds
        // always stop reranking inside Chunk 1, while loose bounds exercise
        // multi-chunk follow-up doubling.
        let records: Vec<TestRecord> = (0..1_600_i32)
            .map(|i| TestRecord {
                id: format!("r{i:04}"),
                vector: [QUERY[0] + i as f32, QUERY[1], QUERY[2]],
                bucket: i64::from(i % 4),
                tag: None,
                score: None,
            })
            .collect();
        let data = record_data(&manifest, &records);
        let all_refs: Vec<&TestRecord> = records.iter().collect();

        for k in [1_usize, 10, 100, 1_000] {
            let expected = oracle_topk(Metric::L2, &all_refs, k);
            let expected_chunk1 = batch_size.min(
                k.saturating_mul(super::INITIAL_RERANK_CHUNK_MULTIPLIER)
                    .max(super::MIN_RERANK_CHUNK),
            );
            // Tight optimistic bounds (`0.99 * exact`) stop inside Chunk 1, which
            // is still read in one batch.
            let tight: Vec<Candidate> = records
                .iter()
                .enumerate()
                .map(|(i, record)| candidate(record, (i * i) as f64 * 0.99))
                .collect();
            let mut txn = ReadLogicalTxn::for_index(mock_txn(data.clone()), &manifest);
            let kernel =
                MetricKernel::new(DIMENSION, manifest.config().metric()).expect("valid kernel");
            let mut coop = CoopBudget::new();
            let outcome = exact_rerank_validated(
                &mut txn,
                &PartitionCache::new(0),
                &[],
                exact_query(kernel, &QUERY),
                SelectedCandidates::from_test(tight),
                k,
                &mut coop,
                &|| Ok(()),
            )
            .await
            .expect("tight rerank succeeds");
            assert_hits(&outcome, &expected);
            // Rankings are `i^2`: after the first `k`, candidate `i` stops the
            // rerank once its bound exceeds `(k - 1)^2`.
            let kth = ((k - 1) * (k - 1)) as f64;
            let needed = (0..records.len())
                .take_while(|&i| i < k || (i * i) as f64 * 0.99 <= kth)
                .count();
            assert_eq!(outcome.exact_rerank_candidates(), needed as u32);
            assert_eq!(txn.into_raw().batch_sizes, vec![expected_chunk1]);

            // Loose optimistic bounds (`exact * 0.01`) require multiple chunks and
            // must still return bit-identical hits.
            let loose: Vec<Candidate> = records
                .iter()
                .enumerate()
                .map(|(i, record)| candidate(record, (i * i) as f64 * 0.01))
                .collect();
            let outcome_loose = rerank(&manifest, mock_txn(data.clone()), loose, k)
                .await
                .expect("loose rerank succeeds");
            assert_hits(&outcome_loose, &expected);
        }
    }

    #[tokio::test]
    async fn identical_distances_order_by_record_id_bytes_deterministically() {
        let manifest = manifest(Metric::L2);
        let records: Vec<TestRecord> = ["b", "aa", "a", "ab"]
            .into_iter()
            .enumerate()
            .map(|(index, id)| TestRecord {
                id: id.to_owned(),
                vector: [1.0, 2.0, 3.0],
                bucket: index as i64,
                tag: None,
                score: None,
            })
            .collect();
        let data = record_data(&manifest, &records);

        for (k, expected_ids) in [
            (2, vec![b"a".as_slice(), b"aa"]),
            (4, vec![b"a".as_slice(), b"aa", b"ab", b"b"]),
        ] {
            let mut previous = None;
            for _ in 0..2 {
                let outcome = rerank(&manifest, mock_txn(data.clone()), candidates(&records), k)
                    .await
                    .expect("rerank succeeds");
                let ids: Vec<&[u8]> = outcome.hits.iter().map(|hit| hit.id().as_ref()).collect();
                assert_eq!(ids, expected_ids);
                let distances: Vec<f64> = outcome.hits.iter().map(|hit| hit.distance()).collect();
                assert!(distances.windows(2).all(|pair| pair[0] == pair[1]));
                if let Some(previous) = previous {
                    assert_eq!(distances, previous, "identical inputs rerank identically");
                }
                previous = Some(distances);
            }
        }
    }

    /// Unscreenable candidates of one leaf, which reranking always evaluates.
    fn ready_candidates(records: &[TestRecord], partition: u64, epoch: u64) -> SelectedCandidates {
        SelectedCandidates::from_test(records.iter().map(|record| {
            let leaf_ref = LeafRef {
                tree: 0,
                partition: leaf(partition),
                epoch,
            };
            (record.id.as_bytes(), f64::NEG_INFINITY, leaf_ref)
        }))
    }

    #[tokio::test]
    async fn warm_leaf_ref_rerank_skips_kv_reads_and_is_bit_identical_across_metrics() {
        let records = fixture_records(24);
        let trees = [tree_id(0)];
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            let manifest = manifest(metric);
            let data = record_data(&manifest, &records);
            let cache = PartitionCache::new(1 << 20);
            let kernel = MetricKernel::new(DIMENSION, metric).expect("valid kernel");
            let mut coop = CoopBudget::new();

            // Cold pass loads every candidate from KV and populates the record cache.
            let mut cold_txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
            let cold = exact_rerank_validated(
                &mut cold_txn,
                &cache,
                &trees,
                exact_query(kernel, &QUERY),
                ready_candidates(&records, 1, 7),
                5,
                &mut coop,
                &|| Ok(()),
            )
            .await
            .expect("cold rerank");
            assert_eq!(cold_txn.into_raw().batch_sizes, vec![records.len()]);
            assert_eq!(cold.exact_rerank_candidates(), records.len() as u32);

            // Warm pass runs against an EMPTY mock KV store: zero KV reads, bit-identical hits.
            let mut warm_txn = ReadLogicalTxn::for_index(mock_txn(vec![]), &manifest);
            let warm = exact_rerank_validated(
                &mut warm_txn,
                &cache,
                &trees,
                exact_query(kernel, &QUERY),
                ready_candidates(&records, 1, 7),
                5,
                &mut coop,
                &|| Ok(()),
            )
            .await
            .expect("warm rerank");
            assert!(
                warm_txn.into_raw().batch_sizes.is_empty(),
                "warm rerank must issue zero KV VectorRecord reads"
            );
            assert_eq!(
                warm.exact_rerank_candidates(),
                cold.exact_rerank_candidates()
            );
            assert_eq!(warm.hits.len(), cold.hits.len());
            for (w, c) in warm.hits.iter().zip(cold.hits) {
                assert_eq!(w.id(), c.id());
                assert_eq!(w.distance().to_bits(), c.distance().to_bits());
            }
        }
    }

    #[tokio::test]
    async fn partial_warmth_epoch_invalidation_and_historical_snapshots_stay_consistent() {
        let mut records_v1 = fixture_records(12);
        let manifest = manifest(Metric::L2);
        let trees = [tree_id(0)];
        let cache = PartitionCache::new(1 << 20);
        let kernel = MetricKernel::new(DIMENSION, Metric::L2).expect("valid kernel");
        let mut coop = CoopBudget::new();

        // Warm only the first 6 records at epoch 10.
        let mut txn1 =
            ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records_v1)), &manifest);
        exact_rerank_validated(
            &mut txn1,
            &cache,
            &trees,
            exact_query(kernel, &QUERY),
            ready_candidates(&records_v1[..6], 1, 10),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("warm first half");
        assert_eq!(txn1.into_raw().batch_sizes, vec![6]);

        // Reranking all 12 at epoch 10 reads ONLY the 6 uncached misses.
        let mut txn2 =
            ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records_v1)), &manifest);
        let partial = exact_rerank_validated(
            &mut txn2,
            &cache,
            &trees,
            exact_query(kernel, &QUERY),
            ready_candidates(&records_v1, 1, 10),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("partial warm rerank");
        assert_eq!(txn2.into_raw().batch_sizes, vec![6]);
        assert_hits(
            &partial,
            &oracle_topk(Metric::L2, &records_v1.iter().collect::<Vec<_>>(), 4),
        );

        // Mutate r00's vector directly to QUERY (distance 0.0) and bump leaf epoch 10 -> 11.
        let mut records_v2 = records_v1.clone();
        records_v2[0].vector = QUERY;
        let mut txn_v2 =
            ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records_v2)), &manifest);
        let updated = exact_rerank_validated(
            &mut txn_v2,
            &cache,
            &trees,
            exact_query(kernel, &QUERY),
            ready_candidates(&records_v2, 1, 11),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("epoch 11 rerank");
        assert_eq!(txn_v2.into_raw().batch_sizes, vec![12]);
        assert_eq!(updated.hits[0].id().as_ref(), b"r00");
        assert_eq!(updated.hits[0].distance(), 0.0);

        // Historical snapshot reading epoch 10 misses cache (epoch 11 > 10),
        // returns exact epoch-10 distances, and does NOT downgrade epoch 11.
        records_v1[0].vector = [100.0, 100.0, 100.0];
        let mut txn_old =
            ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records_v1)), &manifest);
        let historical = exact_rerank_validated(
            &mut txn_old,
            &cache,
            &trees,
            exact_query(kernel, &QUERY),
            ready_candidates(&records_v1, 1, 10),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("historical epoch 10 rerank");
        assert_eq!(txn_old.into_raw().batch_sizes, vec![12]);
        assert_hits(
            &historical,
            &oracle_topk(Metric::L2, &records_v1.iter().collect::<Vec<_>>(), 4),
        );

        // Epoch 11 remains warm in cache (zero KV reads against empty store).
        let mut txn_v2_warm = ReadLogicalTxn::for_index(mock_txn(vec![]), &manifest);
        let warm_v2 = exact_rerank_validated(
            &mut txn_v2_warm,
            &cache,
            &trees,
            exact_query(kernel, &QUERY),
            ready_candidates(&records_v2, 1, 11),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("epoch 11 still warm");
        assert!(txn_v2_warm.into_raw().batch_sizes.is_empty());
        assert_eq!(warm_v2.hits[0].id().as_ref(), b"r00");
        assert_eq!(warm_v2.hits[0].distance(), 0.0);
    }

    #[tokio::test]
    async fn corrupt_and_zero_capacity_never_cache_records() {
        let records = fixture_records(4);
        let manifest = manifest(Metric::L2);
        let trees = [tree_id(0)];
        let kernel = MetricKernel::new(DIMENSION, Metric::L2).expect("valid kernel");
        let mut coop = CoopBudget::new();

        let cache = PartitionCache::new(1 << 20);

        // 1. Corrupt VectorRecord fails closed and installs NOTHING from that batch.
        let mut corrupt_data = record_data(&manifest, &records);
        corrupt_data[1].1.push(0xff); // trailing garbage on second record
        let mut bad_txn = ReadLogicalTxn::for_index(mock_txn(corrupt_data), &manifest);
        let err = exact_rerank_validated(
            &mut bad_txn,
            &cache,
            &trees,
            exact_query(kernel, &QUERY),
            ready_candidates(&records, 1, 5),
            2,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .err()
        .expect("corrupt record fails closed");
        assert_eq!(err.kind(), ErrorKind::Corruption);
        assert!(
            cache
                .lookup_record_batch(
                    manifest.logical_index_id(),
                    &[
                        (trees[0], leaf(1), b"r00", 5),
                        (trees[0], leaf(1), b"r01", 5),
                    ],
                )
                .into_iter()
                .all(|entry| entry.is_none()),
            "corrupt batch must never populate record cache"
        );

        // 2. Zero capacity disables record caching completely.
        let disabled = PartitionCache::new(0);
        for _ in 0..2 {
            let mut txn =
                ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records)), &manifest);
            exact_rerank_validated(
                &mut txn,
                &disabled,
                &trees,
                exact_query(kernel, &QUERY),
                ready_candidates(&records, 1, 5),
                2,
                &mut coop,
                &|| Ok(()),
            )
            .await
            .expect("zero-capacity rerank");
            assert_eq!(txn.into_raw().batch_sizes, vec![records.len()]);
        }
    }

    #[tokio::test]
    async fn refused_records_count_as_cache_turnover() {
        let records = fixture_records(4);
        let manifest = manifest(Metric::L2);
        let kernel = MetricKernel::new(DIMENSION, Metric::L2).expect("valid kernel");
        let vector_bytes = DIMENSION * size_of::<f32>();
        let entry_bytes = record_entry_bytes(records[0].id.len(), vector_bytes);

        // Room for one record: the doorkeeper refuses the other three.
        let cache = PartitionCache::new(entry_bytes);
        let mut txn =
            ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records)), &manifest);
        exact_rerank_validated(
            &mut txn,
            &cache,
            &[tree_id(0)],
            exact_query(kernel, &QUERY),
            ready_candidates(&records, 1, 5),
            4,
            &mut CoopBudget::new(),
            &|| Ok(()),
        )
        .await
        .expect("rerank");
        assert_eq!(cache.turnover_bytes(), 3 * entry_bytes);
    }

    #[tokio::test]
    async fn followup_wave_truncates_tail_candidates_pruned_by_kth_in_ram() {
        let manifest = manifest(Metric::L2);
        let k = 10;
        let chunk1 = 5 * k; // 50
        let survivors_after_chunk1 = 7;
        let total = chunk1 + 40;
        let records: Vec<TestRecord> = (0..total)
            .map(|i| TestRecord {
                id: format!("r{i:03}"),
                vector: [QUERY[0] + i as f32, QUERY[1], QUERY[2]],
                bucket: 0,
                tag: None,
                score: None,
            })
            .collect();
        let data = record_data(&manifest, &records);
        let expected = oracle_topk(Metric::L2, &records.iter().collect::<Vec<_>>(), k);
        // True k-th squared L2 distance is `(k - 1)^2 = 81.0`.
        // Give chunk1 + 7 candidates optimistic bounds `<= 81.0` and the rest
        // `> 81.0` so Wave 2 must fetch only the 7 surviving candidates rather
        // than a full `2 * k = 20` chunk.
        let candidates: Vec<Candidate> = records
            .iter()
            .enumerate()
            .map(|(i, record)| {
                let rough = if i < chunk1 + survivors_after_chunk1 {
                    i as f64
                } else {
                    100.0 + i as f64
                };
                candidate(record, rough)
            })
            .collect();
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let kernel = MetricKernel::new(DIMENSION, Metric::L2).expect("valid kernel");
        let mut coop = CoopBudget::new();
        let outcome = exact_rerank_validated(
            &mut txn,
            &PartitionCache::new(0),
            &[],
            exact_query(kernel, &QUERY),
            SelectedCandidates::from_test(candidates),
            k,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("tail-pruned rerank succeeds");
        assert_hits(&outcome, &expected);
        assert_eq!(
            txn.into_raw().batch_sizes,
            vec![chunk1, survivors_after_chunk1],
            "Wave 2 must truncate provably-pruned tail candidates before KV batch_get"
        );
        assert_eq!(
            outcome.exact_rerank_candidates(),
            (chunk1 + survivors_after_chunk1) as u32
        );
    }

    #[test]
    fn top_k_threshold_can_pair_next_never_over_evaluates() {
        use super::TopKThreshold;

        let mut rng = crate::storage::test_support::TestRng::new(0x5eed_cafe);
        for k in [1, 2, 3, 4, 5, 17] {
            let mut kth = TopKThreshold::new(k);
            let mut sorted: Vec<f64> = Vec::new();
            for _ in 0..64 {
                // Probe optimistic bounds around the current 1st/2nd thresholds.
                let probes = [
                    -100.0,
                    0.0,
                    sorted.first().copied().unwrap_or(0.0),
                    sorted.get(k.saturating_sub(2)).copied().unwrap_or(0.0) - 1.0e-9,
                    sorted.get(k.saturating_sub(2)).copied().unwrap_or(0.0),
                    sorted.get(k.saturating_sub(2)).copied().unwrap_or(0.0) + 1.0e-9,
                    sorted.get(k.saturating_sub(1)).copied().unwrap_or(0.0),
                    100.0,
                ];
                let next_val = f64::from(rng.next_f32_symmetric(20.0));
                for next_opt in probes {
                    if kth.can_pair_next(next_opt) {
                        // Even if the next evaluated ranking is `-infinity`-small
                        // (`-1.0e300`), `beyond(next_opt)` must still be false.
                        let mut sim = TopKThreshold {
                            k: kth.k,
                            heap: kth.heap.clone(),
                        };
                        sim.push(-1.0e300);
                        assert!(
                            !sim.beyond(next_opt),
                            "k={k} len={} next_opt={next_opt} falsely allowed pairing",
                            kth.heap.len()
                        );
                    }
                }
                kth.push(next_val);
                sorted.push(next_val);
                sorted.sort_by(f64::total_cmp);
                if sorted.len() >= k {
                    let exact_kth = sorted[k - 1];
                    assert!(!kth.beyond(exact_kth));
                    assert!(kth.beyond(exact_kth + 1.0e-9));
                }
            }
        }
    }

    #[tokio::test]
    async fn paired_warm_and_partial_warm_rerank_match_cold_evaluated_count_and_hits() {
        let records = fixture_records(40);
        let trees = [tree_id(0)];
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            let manifest = manifest(metric);
            let kernel = MetricKernel::new(DIMENSION, metric).expect("valid kernel");
            let eq = exact_query(kernel, &QUERY);
            let data = record_data(&manifest, &records);

            // Build monotonically non-decreasing optimistic bounds that trigger
            // exact early stopping inside Chunk 1 for every `k`.
            let mut pairs: Vec<(usize, f64)> = records
                .iter()
                .enumerate()
                .map(|(i, rec)| {
                    let exact = eq.distance_validated(&rec.vector).expect("exact");
                    // Tighten optimistic bound by 5% below exact (valid lower bound).
                    (i, exact - exact.abs() * 0.05 - 0.01)
                })
                .collect();
            pairs.sort_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| records[a.0].id.cmp(&records[b.0].id))
            });
            let build_candidates = || {
                SelectedCandidates::from_test(
                    pairs
                        .iter()
                        .map(|&(idx, bound)| candidate(&records[idx], bound)),
                )
            };

            for k in [1, 2, 3, 5, 17] {
                let mut coop = CoopBudget::new();
                // 1. Cold baseline (uncached).
                let cold_cache = PartitionCache::new(0);
                let mut cold_txn = ReadLogicalTxn::for_index(mock_txn(data.clone()), &manifest);
                let cold = exact_rerank_validated(
                    &mut cold_txn,
                    &cold_cache,
                    &trees,
                    exact_query(kernel, &QUERY),
                    build_candidates(),
                    k,
                    &mut coop,
                    &|| Ok(()),
                )
                .await
                .expect("cold");

                // 2. Warm pass (first populates cache, second hits 100% paired cached path).
                let warm_cache = PartitionCache::new(1 << 20);
                let mut fill_txn = ReadLogicalTxn::for_index(mock_txn(data.clone()), &manifest);
                let fill = exact_rerank_validated(
                    &mut fill_txn,
                    &warm_cache,
                    &trees,
                    exact_query(kernel, &QUERY),
                    build_candidates(),
                    k,
                    &mut coop,
                    &|| Ok(()),
                )
                .await
                .expect("fill");
                let mut warm_txn = ReadLogicalTxn::for_index(mock_txn(vec![]), &manifest);
                let warm = exact_rerank_validated(
                    &mut warm_txn,
                    &warm_cache,
                    &trees,
                    exact_query(kernel, &QUERY),
                    build_candidates(),
                    k,
                    &mut coop,
                    &|| Ok(()),
                )
                .await
                .expect("warm");
                assert!(warm_txn.into_raw().batch_sizes.is_empty());

                // 3. Partial-warm pass: warm only even-indexed candidates so hits & misses interleave.
                let partial_cache = PartitionCache::new(1 << 20);
                let even_cands: Vec<Candidate> = pairs
                    .iter()
                    .enumerate()
                    .filter(|(pos, _)| pos % 2 == 0)
                    .map(|(_, &(idx, bound))| candidate(&records[idx], bound))
                    .collect();
                let mut seed_txn = ReadLogicalTxn::for_index(mock_txn(data.clone()), &manifest);
                exact_rerank_validated(
                    &mut seed_txn,
                    &partial_cache,
                    &trees,
                    exact_query(kernel, &QUERY),
                    SelectedCandidates::from_test(even_cands),
                    records.len(),
                    &mut coop,
                    &|| Ok(()),
                )
                .await
                .expect("seed even");
                let mut partial_txn = ReadLogicalTxn::for_index(mock_txn(data.clone()), &manifest);
                let partial = exact_rerank_validated(
                    &mut partial_txn,
                    &partial_cache,
                    &trees,
                    exact_query(kernel, &QUERY),
                    build_candidates(),
                    k,
                    &mut coop,
                    &|| Ok(()),
                )
                .await
                .expect("partial");

                for (label, got) in [("fill", &fill), ("warm", &warm), ("partial", &partial)] {
                    assert_eq!(
                        got.exact_rerank_candidates(),
                        cold.exact_rerank_candidates(),
                        "{label} metric={metric:?} k={k} evaluated count must match cold"
                    );
                    assert_eq!(got.hits.len(), cold.hits.len());
                    for (g, c) in got.hits.iter().zip(&cold.hits) {
                        assert_eq!(g.id(), c.id());
                        assert_eq!(
                            g.distance().to_bits(),
                            c.distance().to_bits(),
                            "{label} metric={metric:?} k={k}"
                        );
                    }
                }
            }
        }
    }
}
