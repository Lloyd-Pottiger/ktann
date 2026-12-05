//! Global rough-distance top-budget selection across every visited leaf.
//!
//! A bounded max heap retains only the `<= capacity` most competitive
//! candidates (Record ID and rough score), without pinning source leaf arrays
//! or tracking rejected/evicted Record IDs across the scan (ADR 0019).
//! Duplicate Record IDs naturally encountered among the surviving candidates or
//! colliding with the heap root fail closed with `Corruption`; whole-index
//! membership auditing belongs to `Index::verify`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, Metric, PartitionKey, Result, SearchRequest};
use crate::storage::keys::MAX_RECORD_ID_BYTES;

use super::CoopBudget;
use super::cache::LeafBody;
use super::numeric::compare_finite;
use super::rabitq::{RaBitQQuery, score_rough, score_rough_batch4};

/// Small-query floor for the engine-sized exact-rerank candidate pool:
/// `M = max(16, k + ceil(k / 4))`.
const DEFAULT_EXACT_RERANK_FLOOR: usize = 16;

/// Entries scored between cooperative async budget checkpoints during leaf scans.
const COOP_QUANTUM: usize = 64;

/// Compile-time metric tag hoisting `Metric` dispatch and L2-only
/// `recon_norm_sq` reads out of per-chunk leaf scoring loops.
trait RoughMetric {
    const METRIC: Metric;
}

struct L2Metric;

struct CosineMetric;

struct IpMetric;

impl RoughMetric for L2Metric {
    const METRIC: Metric = Metric::L2;
}

impl RoughMetric for CosineMetric {
    const METRIC: Metric = Metric::Cosine;
}

impl RoughMetric for IpMetric {
    const METRIC: Metric = Metric::InnerProduct;
}

/// Returns the engine-sized exact-rerank candidate pool capacity for `k`.
///
/// Keeps 25% candidate headroom while retaining the small-query floor.
pub(crate) fn exact_rerank_capacity(k: usize) -> Result<usize> {
    if !(1..=SearchRequest::MAX_K).contains(&k) {
        return Err(Error::invalid_argument());
    }
    Ok(k.checked_add(k.div_ceil(4))
        .ok_or_else(Error::invalid_argument)?
        .clamp(DEFAULT_EXACT_RERANK_FLOOR, SearchRequest::MAX_K))
}

/// Snapshot-validated `Ready` leaf provenance carried by admitted candidates so
/// exact reranking can look up and install epoch-validated canonical record
/// vector bytes in [`PartitionCache`](super::cache::PartitionCache) without
/// cloning `TreeKey`s during leaf scans.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ReadyLeafRef {
    pub(crate) tree: u32,
    pub(crate) partition: PartitionKey,
    pub(crate) epoch: u64,
}

/// One globally retained candidate with its rough approximate distance.
///
/// The worst candidate is greatest under [`Ord`] (largest rough distance, then
/// largest unsigned lexicographic Record ID) so `BinaryHeap<LeafCandidate>`
/// keeps the eviction cutoff at its root.
pub(crate) struct LeafCandidate {
    record_id: Bytes,
    rough: f64,
    ready_leaf: Option<ReadyLeafRef>,
}

impl LeafCandidate {
    /// Returns the candidate's Record ID.
    pub(crate) fn record_id(&self) -> &Bytes {
        &self.record_id
    }

    /// Takes ownership of the candidate's Record ID without cloning.
    pub(crate) fn take_record_id(&mut self) -> Bytes {
        std::mem::take(&mut self.record_id)
    }

    /// Returns the `Ready` leaf `(tree, partition, cache_epoch)` provenance
    /// when this candidate was scanned from a `PartitionState::Ready` leaf.
    pub(crate) const fn ready_leaf(&self) -> Option<ReadyLeafRef> {
        self.ready_leaf
    }

    /// Constructs a standalone candidate without `Ready`-leaf provenance for
    /// rerank and selection tests.
    #[cfg(test)]
    pub(crate) fn from_test(record_id: Bytes, rough: f64) -> Self {
        debug_assert!(rough.is_finite());
        Self {
            record_id,
            rough,
            ready_leaf: None,
        }
    }

    /// Constructs a standalone candidate carrying `Ready`-leaf provenance for
    /// record-cache rerank tests.
    #[cfg(test)]
    pub(crate) fn from_test_ready(record_id: Bytes, rough: f64, ready_leaf: ReadyLeafRef) -> Self {
        debug_assert!(rough.is_finite());
        Self {
            record_id,
            rough,
            ready_leaf: Some(ready_leaf),
        }
    }
}

impl Ord for LeafCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Every admitted rough distance is validated finite, so IEEE
        // comparison with -0.0/+0.0 falling through to Record ID is total.
        compare_finite(self.rough, other.rough).then_with(|| self.record_id.cmp(&other.record_id))
    }
}

impl PartialOrd for LeafCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for LeafCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for LeafCandidate {}

impl fmt::Debug for LeafCandidate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LeafCandidate([REDACTED])")
    }
}

/// Retains only globally competitive candidates up to the exact-rerank capacity.
pub(crate) struct GlobalCandidatePool {
    capacity: usize,
    candidates: BinaryHeap<LeafCandidate>,
    id_bytes: usize,
}

impl GlobalCandidatePool {
    /// Owns the global retention limit for one search.
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            candidates: BinaryHeap::new(),
            id_bytes: 0,
        }
    }

    /// Returns how many candidates are currently retained in the bounded pool.
    pub(crate) fn len(&self) -> usize {
        self.candidates.len()
    }

    /// Exposes the bounded pool for unit tests, without guaranteeing order.
    #[cfg(test)]
    pub(crate) fn candidates(&self) -> &[LeafCandidate] {
        self.candidates.as_slice()
    }

    /// An upper cutoff for screening; a partially filled pool cannot reject.
    #[inline]
    fn rough_cutoff(&self) -> Option<f64> {
        if self.candidates.len() == self.capacity {
            self.candidates.peek().map(|candidate| candidate.rough)
        } else {
            None
        }
    }

    /// Scores eligible ordinals in 4-way batches and admits only globally competitive entries.
    /// `None` means the whole leaf; predicate matches preserve original ordinals.
    /// `ready_leaf` is `Some(...)` only when the scanned leaf's snapshot state is `Ready`.
    pub(crate) async fn push_leaf(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        eligible: Option<&[usize]>,
        ready_leaf: Option<ReadyLeafRef>,
        coop: &mut CoopBudget,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        check()?;
        let dim = query.dimension();
        if dim == 0
            || leaf.dimension() != dim
            || leaf.codes().len() != leaf.len().saturating_mul(dim)
        {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let len = eligible.map_or(leaf.len(), <[usize]>::len);
        if len == 0 || self.capacity == 0 {
            return Ok(());
        }
        // Pre-size up to this leaf's maximum possible contribution so warm
        // searches avoid repeated doubling reallocations while keeping
        // `heap_bytes() <= projected_heap_bytes(len)`.
        let target = self.candidates.len().saturating_add(len).min(self.capacity);
        if target > self.candidates.capacity() {
            self.candidates
                .try_reserve_exact(target - self.candidates.len())
                .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        }

        match query.metric() {
            Metric::L2 => {
                self.push_leaf_metric::<L2Metric>(leaf, query, eligible, ready_leaf, coop, check)
                    .await
            }
            Metric::Cosine => {
                self.push_leaf_metric::<CosineMetric>(
                    leaf, query, eligible, ready_leaf, coop, check,
                )
                .await
            }
            Metric::InnerProduct => {
                self.push_leaf_metric::<IpMetric>(leaf, query, eligible, ready_leaf, coop, check)
                    .await
            }
        }
    }

    /// Runs cooperative 64-entry scoring quanta for a leaf under a hoisted
    /// compile-time metric, specializing the unfiltered whole-leaf scan to
    /// iterate contiguous 4-vector code chunks without per-entry filter checks.
    async fn push_leaf_metric<M: RoughMetric>(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        eligible: Option<&[usize]>,
        ready_leaf: Option<ReadyLeafRef>,
        coop: &mut CoopBudget,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        let entry_work = 64 + query.dimension();
        let mut cutoff = self.rough_cutoff().unwrap_or(f64::INFINITY);
        if let Some(ordinals) = eligible {
            for chunk in ordinals.chunks(COOP_QUANTUM) {
                self.score_filtered_chunk::<M>(leaf, query, chunk, ready_leaf, &mut cutoff)?;
                coop.consume(chunk.len() * entry_work, check).await?;
            }
        } else {
            let len = leaf.len();
            let mut start = 0;
            while start < len {
                let end = (start + COOP_QUANTUM).min(len);
                self.score_unfiltered_range::<M>(leaf, query, start, end, ready_leaf, &mut cutoff)?;
                coop.consume((end - start) * entry_work, check).await?;
                start = end;
            }
        }
        Ok(())
    }

    /// Unfiltered hot path: walks `leaf.codes()` in contiguous `4 * dim` slabs
    /// with zero per-entry filter branches or `row * dim` multiplications.
    fn score_unfiltered_range<M: RoughMetric>(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        start: usize,
        end: usize,
        ready_leaf: Option<ReadyLeafRef>,
        cutoff: &mut f64,
    ) -> Result<()> {
        let dim = query.dimension();
        let (d2, d3) = (dim * 2, dim * 3);
        let codes = &leaf.codes()[start * dim..end * dim];
        let mut chunks = codes.chunks_exact(4 * dim);
        let mut row = start;
        for chunk in &mut chunks {
            self.score_batch4_rows::<M>(
                leaf,
                query,
                [row, row + 1, row + 2, row + 3],
                [&chunk[..dim], &chunk[dim..d2], &chunk[d2..d3], &chunk[d3..]],
                ready_leaf,
                cutoff,
            )?;
            row += 4;
        }
        for code in chunks.remainder().chunks_exact(dim) {
            self.score_single_row::<M>(leaf, query, row, code, ready_leaf, cutoff)?;
            row += 1;
        }
        Ok(())
    }

    /// Filtered path: scores matching ordinals in 4-way batches under the
    /// hoisted metric.
    fn score_filtered_chunk<M: RoughMetric>(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        ordinals: &[usize],
        ready_leaf: Option<ReadyLeafRef>,
        cutoff: &mut f64,
    ) -> Result<()> {
        let (batches, remainder) = ordinals.as_chunks::<4>();
        for &rows in batches {
            self.score_batch4_rows::<M>(
                leaf,
                query,
                rows,
                rows.map(|row| leaf.code(row)),
                ready_leaf,
                cutoff,
            )?;
        }
        for &row in remainder {
            self.score_single_row::<M>(leaf, query, row, leaf.code(row), ready_leaf, cutoff)?;
        }
        Ok(())
    }

    #[inline(always)]
    fn score_batch4_rows<M: RoughMetric>(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        rows: [usize; 4],
        codes: [&[i8]; 4],
        ready_leaf: Option<ReadyLeafRef>,
        cutoff: &mut f64,
    ) -> Result<()> {
        let scales = rows.map(|row| leaf.scale(row));
        let recon = if M::METRIC == Metric::L2 {
            rows.map(|row| leaf.recon_norm_sq(row))
        } else {
            [0.0; 4]
        };
        for (lane, score) in score_rough_batch4(M::METRIC, scales, recon, codes, query)
            .into_iter()
            .enumerate()
        {
            if score <= *cutoff && self.admit(leaf.record_id(rows[lane]), score, ready_leaf)? {
                *cutoff = self.rough_cutoff().unwrap_or(f64::INFINITY);
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn score_single_row<M: RoughMetric>(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        row: usize,
        code: &[i8],
        ready_leaf: Option<ReadyLeafRef>,
        cutoff: &mut f64,
    ) -> Result<()> {
        let recon = if M::METRIC == Metric::L2 {
            leaf.recon_norm_sq(row)
        } else {
            0.0
        };
        let score = score_rough(leaf.scale(row), recon, code, query);
        if score <= *cutoff && self.admit(leaf.record_id(row), score, ready_leaf)? {
            *cutoff = self.rough_cutoff().unwrap_or(f64::INFINITY);
        }
        Ok(())
    }

    /// Admits one candidate against the bounded max heap without pinning leaf
    /// storage, copying `id` into `Bytes` only when it actually enters the
    /// top-capacity heap. Rejects an immediate duplicate collision at the full
    /// heap root. Returns `true` if the heap root cutoff may have tightened.
    fn admit(&mut self, id: &[u8], rough: f64, ready_leaf: Option<ReadyLeafRef>) -> Result<bool> {
        if self.capacity == 0 {
            return Ok(false);
        }
        if self.candidates.len() == self.capacity {
            let Some(mut worst) = self.candidates.peek_mut() else {
                return Ok(false);
            };
            match compare_finite(rough, worst.rough).then_with(|| id.cmp(worst.record_id.as_ref()))
            {
                Ordering::Greater => return Ok(false),
                Ordering::Equal => return Err(Error::new(ErrorKind::Corruption)),
                Ordering::Less => {
                    if worst.record_id.as_ref() == id {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    let next_id_bytes = self
                        .id_bytes
                        .checked_sub(worst.record_id.len())
                        .and_then(|bytes| bytes.checked_add(id.len()))
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                    *worst = LeafCandidate {
                        record_id: Bytes::copy_from_slice(id),
                        rough,
                        ready_leaf,
                    };
                    self.id_bytes = next_id_bytes;
                    return Ok(true);
                }
            }
        }
        let next_id_bytes = self
            .id_bytes
            .checked_add(id.len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.candidates
            .try_reserve(1)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        self.candidates.push(LeafCandidate {
            record_id: Bytes::copy_from_slice(id),
            rough,
            ready_leaf,
        });
        self.id_bytes = next_id_bytes;
        Ok(self.candidates.len() == self.capacity)
    }

    /// Conservatively bounds [`Self::heap_bytes`] after admitting up to
    /// `additional_entries` from one leaf into this fixed-capacity pool.
    pub(crate) fn projected_heap_bytes(&self, additional_entries: usize) -> Result<usize> {
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let next_len = self
            .candidates
            .len()
            .saturating_add(additional_entries)
            .min(self.capacity);
        if next_len == 0 {
            return Ok(0);
        }
        let slots = next_len
            .max(4)
            .max(self.candidates.capacity())
            .checked_next_power_of_two()
            .ok_or_else(limit)?;
        let candidate_bytes = slots
            .checked_mul(size_of::<LeafCandidate>())
            .ok_or_else(limit)?;
        let id_bytes = next_len
            .checked_mul(MAX_RECORD_ID_BYTES)
            .ok_or_else(limit)?;
        candidate_bytes.checked_add(id_bytes).ok_or_else(limit)
    }

    /// Charges the bounded candidate heap and retained Record ID payloads to
    /// routing working memory.
    pub(crate) fn heap_bytes(&self) -> Result<usize> {
        self.candidates
            .capacity()
            .checked_mul(size_of::<LeafCandidate>())
            .and_then(|bytes| bytes.checked_add(self.id_bytes))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    /// Checks uniqueness over the `<= capacity` surviving candidates and orders
    /// exact rerank work by ascending unsigned Record ID bytes for KV batch
    /// locality.
    pub(crate) fn select(self) -> Result<Vec<LeafCandidate>> {
        let mut candidates = self.candidates.into_vec();
        candidates.sort_unstable_by(|left, right| left.record_id.cmp(&right.record_id));
        if candidates
            .windows(2)
            .any(|pair| pair[0].record_id == pair[1].record_id)
        {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(candidates)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::rabitq::RaBitQ;
    use super::*;
    use crate::api::{DataType, FieldSchema, Metric, Value};
    use crate::storage::values::LeafEntry;

    fn leaf(n: u8) -> Arc<LeafBody> {
        let schemas = [FieldSchema::new("label", DataType::String).unwrap()];
        let entries = (0..20)
            .map(|i| {
                LeafEntry::new(
                    Bytes::copy_from_slice(&[n, i]),
                    vec![Value::String(format!("{n}-{i}"))],
                    RaBitQ::quantize(&[f32::from(i); 4]).unwrap(),
                )
            })
            .collect();
        Arc::new(LeafBody::from_test_entries(
            4,
            Metric::L2,
            &schemas,
            entries,
        ))
    }

    fn push_scored(
        pool: &mut GlobalCandidatePool,
        leaf: &LeafBody,
        scored: &[(usize, f64)],
    ) -> Result<()> {
        for &(entry, rough) in scored {
            pool.admit(leaf.record_id(entry), rough, None)?;
        }
        Ok(())
    }

    #[test]
    fn bounded_heap_matches_global_sort_and_does_not_pin_leaves() {
        for budget in [0, 1, 7, 125, 180, 1000] {
            for reverse in [false, true] {
                let mut pool = GlobalCandidatePool::new(budget);
                let mut expected = Vec::new();
                for n in if reverse {
                    (0..30).rev().collect::<Vec<_>>()
                } else {
                    (0..30).collect()
                } {
                    let entries = leaf(n);
                    let weak = Arc::downgrade(&entries);
                    let scored = [1, 4, 7, 10, 13, 19].map(|i| {
                        let rough = f64::from((n + i as u8) % 9);
                        expected.push((rough, Bytes::copy_from_slice(entries.record_id(i))));
                        (i, rough)
                    });
                    let projected = pool.projected_heap_bytes(scored.len()).unwrap();
                    push_scored(&mut pool, &entries, &scored).unwrap();
                    drop(entries);
                    // Candidates never pin the source leaf body.
                    assert!(weak.upgrade().is_none());
                    assert!(pool.candidates.len() <= budget);
                    assert!(pool.heap_bytes().unwrap() <= projected);
                }
                expected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                expected.truncate(budget);
                expected.sort_by(|a, b| a.1.cmp(&b.1));
                let actual = pool.select().unwrap();
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(actual.record_id(), &expected.1);
                    assert_eq!(actual.rough.to_bits(), expected.0.to_bits());
                }
            }
        }
    }

    #[test]
    fn signed_zero_distances_use_record_id_ties() {
        let mut pool = GlobalCandidatePool::new(1);
        let entries = leaf(0);
        let scored = [(0, 0.0), (1, -0.0)];
        push_scored(&mut pool, &entries, &scored).unwrap();
        let selected = pool.select().unwrap();
        assert_eq!(selected[0].record_id().as_ref(), entries.record_id(0));
    }

    /// Cancellation is checked during a leaf, including entries screened out
    /// by a full heap. No partial search result is returned to the caller.
    #[tokio::test]
    async fn scoring_checks_cancellation_before_finishing_a_leaf() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let query = RaBitQQuery::new(&[0.0; 4], Metric::L2).unwrap();
        let entries = LeafBody::from_test_entries(
            4,
            Metric::L2,
            &[],
            (0_u32..512)
                .map(|id| {
                    LeafEntry::new(
                        Bytes::copy_from_slice(&id.to_be_bytes()),
                        vec![],
                        RaBitQ::quantize(&[id as f32; 4]).unwrap(),
                    )
                })
                .collect(),
        );
        let checks = AtomicUsize::new(0);
        let check = || {
            if checks.fetch_add(1, Ordering::Relaxed) >= 2 {
                Err(Error::new(ErrorKind::Cancelled))
            } else {
                Ok(())
            }
        };
        let mut pool = GlobalCandidatePool::new(1);
        let mut coop = CoopBudget::new();
        let error = pool
            .push_leaf(&entries, &query, None, None, &mut coop, &check)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert!(coop.work() > 0 && coop.work() < entries.len() * (64 + 4));
    }

    #[tokio::test]
    async fn screened_entries_do_not_grow_pool_memory() {
        let query = RaBitQQuery::new(&[0.0; 4], Metric::L2).unwrap();
        let entries = LeafBody::from_test_entries(
            4,
            Metric::L2,
            &[],
            [0.0, 10.0, 10.0]
                .into_iter()
                .enumerate()
                .map(|(i, value)| {
                    LeafEntry::new(
                        Bytes::from(format!("r{i}")),
                        Vec::new(),
                        RaBitQ::quantize(&[value; 4]).unwrap(),
                    )
                })
                .collect(),
        );
        let mut pool = GlobalCandidatePool::new(1);
        let mut coop = CoopBudget::new();
        assert_eq!(pool.rough_cutoff(), None);
        pool.push_leaf(&entries, &query, Some(&[0]), None, &mut coop, &|| Ok(()))
            .await
            .unwrap();
        let cutoff = pool.rough_cutoff().unwrap();
        assert!(
            score_rough(
                entries.scale(1),
                entries.recon_norm_sq(1),
                entries.code(1),
                &query
            ) > cutoff
        );
        let before = pool.heap_bytes().unwrap();
        pool.push_leaf(&entries, &query, Some(&[1, 2]), None, &mut coop, &|| Ok(()))
            .await
            .unwrap();
        assert_eq!(pool.heap_bytes().unwrap(), before);
        let selected = pool.select().unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].record_id().as_ref(), b"r0");
    }

    #[test]
    fn duplicate_surviving_candidates_are_corruption() {
        let ids = [
            vec![0],
            vec![0, 0],
            vec![0, 1],
            vec![255; 16],
            vec![255; 17],
            vec![255; 255],
            vec![255; 256],
        ];
        for duplicate in std::iter::once(None).chain((0..ids.len()).map(Some)) {
            let mut pool = GlobalCandidatePool::new(64);
            for (ordinal, id) in (0..ids.len()).chain(duplicate).enumerate() {
                let entries = LeafBody::from_test_entries(
                    4,
                    Metric::L2,
                    &[],
                    vec![LeafEntry::new(
                        Bytes::copy_from_slice(&ids[id]),
                        vec![],
                        RaBitQ::quantize(&[0.0; 4]).unwrap(),
                    )],
                );
                push_scored(&mut pool, &entries, &[(0, ordinal as f64)]).unwrap();
            }
            let result = pool.select();
            if duplicate.is_some() {
                assert_eq!(result.err().unwrap().kind(), ErrorKind::Corruption);
            } else {
                assert_eq!(result.unwrap().len(), ids.len());
            }
        }
    }

    #[test]
    fn duplicate_at_full_heap_root_fails_closed() {
        let entries = leaf(0);

        // Identical rough score and Record ID colliding with the full root.
        let mut pool = GlobalCandidatePool::new(1);
        push_scored(&mut pool, &entries, &[(0, 5.0)]).unwrap();
        let error = push_scored(&mut pool, &entries, &[(0, 5.0)]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Corruption);

        // Better rough score for the same Record ID replacing the full root.
        let mut pool = GlobalCandidatePool::new(1);
        push_scored(&mut pool, &entries, &[(0, 5.0)]).unwrap();
        let error = push_scored(&mut pool, &entries, &[(0, 1.0)]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Corruption);
    }

    #[tokio::test]
    async fn screened_leaf_scores_preserve_the_entire_global_pool() {
        for dimension in [1, 3, 7, 64, 768] {
            let query_components: Vec<f32> = (0..dimension)
                .map(|i| ((i * 31 % 97) as f32 - 48.0) / 48.0)
                .collect();
            for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
                let leaves: Vec<LeafBody> = (0..8_u32)
                    .map(|leaf| {
                        LeafBody::from_test_entries(
                            dimension,
                            metric,
                            &[],
                            (0..(9 + leaf * 11))
                                .map(|ordinal| {
                                    let vector: Vec<f32> = (0..dimension)
                                        .map(|i| {
                                            ((i * 47 + ordinal as usize * 19 + leaf as usize * 23)
                                                % 127)
                                                as f32
                                                / 63.0
                                                - 1.0
                                        })
                                        .collect();
                                    LeafEntry::new(
                                        Bytes::from(
                                            ((u64::from(leaf) << 32) | u64::from(ordinal))
                                                .to_be_bytes()
                                                .to_vec(),
                                        ),
                                        Vec::new(),
                                        RaBitQ::quantize(&vector).unwrap(),
                                    )
                                })
                                .collect(),
                        )
                    })
                    .collect();
                let query = RaBitQQuery::new(&query_components, metric).unwrap();
                for budget in [0, 1, 7, 125] {
                    for filtered in [false, true] {
                        let mut reference = GlobalCandidatePool::new(budget);
                        let mut screened = GlobalCandidatePool::new(budget);
                        let mut coop = CoopBudget::new();
                        for (leaf_idx, leaf) in leaves.iter().enumerate() {
                            let indices: Vec<_> = (0..leaf.len())
                                .filter(|i| !filtered || i % 3 == 0)
                                .collect();
                            let scored: Vec<_> = indices
                                .iter()
                                .map(|&entry| {
                                    let score = score_rough(
                                        leaf.scale(entry),
                                        leaf.recon_norm_sq(entry),
                                        leaf.code(entry),
                                        &query,
                                    );
                                    (entry, score)
                                })
                                .collect();
                            push_scored(&mut reference, leaf, &scored).unwrap();
                            let projected = screened.projected_heap_bytes(indices.len()).unwrap();
                            screened
                                .push_leaf(
                                    leaf,
                                    &query,
                                    if filtered { Some(&indices) } else { None },
                                    None,
                                    &mut coop,
                                    &|| Ok(()),
                                )
                                .await
                                .unwrap();
                            assert!(screened.heap_bytes().unwrap() <= projected);
                            let ordered = |pool: &GlobalCandidatePool| {
                                let mut values: Vec<_> = pool
                                    .candidates()
                                    .iter()
                                    .map(|candidate| {
                                        (candidate.record_id().clone(), candidate.rough.to_bits())
                                    })
                                    .collect();
                                values.sort_unstable();
                                values
                            };
                            assert_eq!(
                                ordered(&reference),
                                ordered(&screened),
                                "dim={dimension}, metric={metric:?}, budget={budget}, filtered={filtered}, leaf={leaf_idx}"
                            );
                        }
                        let ref_selected = reference.select().unwrap();
                        let scr_selected = screened.select().unwrap();
                        assert_eq!(
                            ref_selected
                                .iter()
                                .map(|c| (c.record_id().clone(), c.rough.to_bits()))
                                .collect::<Vec<_>>(),
                            scr_selected
                                .iter()
                                .map(|c| (c.record_id().clone(), c.rough.to_bits()))
                                .collect::<Vec<_>>(),
                            "select() mismatch dim={dimension}, metric={metric:?}, budget={budget}, filtered={filtered}"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn push_leaf_charges_exact_coop_work_on_chunk_multiples() {
        let dim = 8_usize;
        let entry_work = 64 + dim;
        let query = RaBitQQuery::new(&[1.0; 8], Metric::L2).unwrap();
        for len in [0_usize, 1, 63, 64, 65, 128, 129, 256] {
            let leaf = LeafBody::from_test_entries(
                dim,
                Metric::L2,
                &[],
                (0..len)
                    .map(|i| {
                        LeafEntry::new(
                            Bytes::copy_from_slice(&(i as u32).to_be_bytes()),
                            vec![],
                            RaBitQ::quantize(&[i as f32 / 100.0; 8]).unwrap(),
                        )
                    })
                    .collect(),
            );
            let mut pool = GlobalCandidatePool::new(16);
            let mut coop = CoopBudget::new();
            pool.push_leaf(&leaf, &query, None, None, &mut coop, &|| Ok(()))
                .await
                .unwrap();
            assert_eq!(
                coop.work(),
                len * entry_work,
                "push_leaf must charge exact work for len={len}"
            );
        }
    }

    #[test]
    fn exact_rerank_capacity_uses_floor_and_25_percent_headroom() {
        assert_eq!(DEFAULT_EXACT_RERANK_FLOOR, 16);
        assert!(exact_rerank_capacity(0).is_err());
        assert_eq!(exact_rerank_capacity(1).unwrap(), 16);
        assert_eq!(exact_rerank_capacity(10).unwrap(), 16);
        assert_eq!(exact_rerank_capacity(12).unwrap(), 16);
        assert_eq!(exact_rerank_capacity(13).unwrap(), 17);
        assert_eq!(exact_rerank_capacity(20).unwrap(), 25);
        assert_eq!(exact_rerank_capacity(100).unwrap(), 125);
        assert_eq!(
            exact_rerank_capacity(SearchRequest::MAX_K).unwrap(),
            SearchRequest::MAX_K
        );
        assert!(exact_rerank_capacity(SearchRequest::MAX_K + 1).is_err());
    }
}
