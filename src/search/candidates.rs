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

use crate::api::{Error, ErrorKind, MAX_K, Metric, PartitionKey, Result};
use crate::storage::keys::MAX_RECORD_ID_BYTES;

use super::CoopBudget;
use super::cache::LeafBody;
use super::numeric::compare_finite;
use super::rabitq::{RaBitQQuery, SketchProbe, score_rough, score_rough_batch4};

/// Small-query floor for the engine-sized exact-rerank candidate pool:
/// `M = max(16, k + ceil(k / 4))`.
const DEFAULT_EXACT_RERANK_FLOOR: usize = 16;

/// Entries scored between cooperative async budget checkpoints during leaf scans.
const COOP_QUANTUM: usize = 64;

/// Compile-time metric tags hoisting `Metric` dispatch and L2-only
/// `recon_norm_sq` loads out of per-chunk leaf scoring loops.
const METRIC_L2: u8 = 0;
const METRIC_COSINE: u8 = 1;
const METRIC_IP: u8 = 2;

#[inline(always)]
const fn metric_from_tag(tag: u8) -> Metric {
    match tag {
        METRIC_L2 => Metric::L2,
        METRIC_COSINE => Metric::Cosine,
        _ => Metric::InnerProduct,
    }
}

/// Returns the engine-sized exact-rerank candidate pool capacity for `k`.
///
/// Keeps 25% candidate headroom while retaining the small-query floor. `k`
/// comes from a validated `SearchRequest` (`1..=MAX_K`), so the sum cannot
/// overflow.
pub(crate) fn exact_rerank_capacity(k: usize) -> usize {
    debug_assert!((1..=MAX_K).contains(&k));
    (k + k.div_ceil(4)).clamp(DEFAULT_EXACT_RERANK_FLOOR, MAX_K)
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

/// Per-leaf scan context shared by every scoring window of one leaf.
#[derive(Clone, Copy)]
struct LeafScan {
    ready_leaf: Option<ReadyLeafRef>,
    /// Query terms for the leaf's sketch (if any), computed once per leaf.
    probe: Option<SketchProbe>,
}

/// Retains only globally competitive candidates up to the exact-rerank capacity.
pub(crate) struct GlobalCandidatePool {
    capacity: usize,
    candidates: BinaryHeap<LeafCandidate>,
}

impl GlobalCandidatePool {
    /// Owns the global retention limit for one search, reserving the whole
    /// heap up front so admission never reallocates.
    pub(crate) fn new(capacity: usize) -> Result<Self> {
        let mut candidates = BinaryHeap::new();
        candidates
            .try_reserve_exact(capacity)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        Ok(Self {
            capacity,
            candidates,
        })
    }

    /// Bounds the reserved heap plus retained Record ID payloads of a pool
    /// with `capacity`, charged to routing working memory once per search.
    pub(crate) fn max_heap_bytes(capacity: usize) -> Option<usize> {
        capacity.checked_mul(size_of::<LeafCandidate>() + MAX_RECORD_ID_BYTES)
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
        if len == 0 {
            return Ok(());
        }
        match query.metric() {
            Metric::L2 => {
                self.push_leaf_metric::<METRIC_L2>(leaf, query, eligible, ready_leaf, coop, check)
                    .await
            }
            Metric::Cosine => {
                self.push_leaf_metric::<METRIC_COSINE>(
                    leaf, query, eligible, ready_leaf, coop, check,
                )
                .await
            }
            Metric::InnerProduct => {
                self.push_leaf_metric::<METRIC_IP>(leaf, query, eligible, ready_leaf, coop, check)
                    .await
            }
        }
    }

    /// Runs cooperative 64-entry scoring quanta for a leaf under a hoisted
    /// compile-time metric tag.
    async fn push_leaf_metric<const METRIC: u8>(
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
        let scan = LeafScan {
            ready_leaf,
            probe: leaf.sketch().map(|sketch| sketch.probe(query)),
        };
        let total = eligible.map_or(leaf.len(), <[usize]>::len);
        let mut offset = 0;
        while offset < total {
            let end = (offset + COOP_QUANTUM).min(total);
            self.score_window::<METRIC>(
                leaf,
                query,
                eligible.map(|ordinals| &ordinals[offset..end]),
                offset..end,
                scan,
                &mut cutoff,
            )?;
            coop.consume((end - offset) * entry_work, check).await?;
            offset = end;
        }
        Ok(())
    }

    /// Synchronous leaf scoring kernel for one cooperative window; keeps the
    /// unfiltered hot path on contiguous `4 * dim` code slabs without filter
    /// checks or `row * dim` multiplications.
    fn score_window<const METRIC: u8>(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        ordinals: Option<&[usize]>,
        range: std::ops::Range<usize>,
        scan: LeafScan,
        cutoff: &mut f64,
    ) -> Result<()> {
        if let Some(ordinals) = ordinals {
            let (batches, remainder) = ordinals.as_chunks::<4>();
            for &rows in batches {
                self.score_batch4::<METRIC>(
                    leaf,
                    query,
                    rows,
                    rows.map(|row| leaf.code(row)),
                    scan,
                    cutoff,
                )?;
            }
            for &row in remainder {
                self.score_one::<METRIC>(
                    leaf,
                    query,
                    row,
                    leaf.code(row),
                    scan.ready_leaf,
                    cutoff,
                )?;
            }
        } else {
            let dim = query.dimension();
            let (d2, d3) = (dim * 2, dim * 3);
            let mut chunks = leaf.codes()[range.start * dim..range.end * dim].chunks_exact(4 * dim);
            let mut row = range.start;
            for chunk in &mut chunks {
                self.score_batch4::<METRIC>(
                    leaf,
                    query,
                    [row, row + 1, row + 2, row + 3],
                    [&chunk[..dim], &chunk[dim..d2], &chunk[d2..d3], &chunk[d3..]],
                    scan,
                    cutoff,
                )?;
                row += 4;
            }
            for code in chunks.remainder().chunks_exact(dim) {
                self.score_one::<METRIC>(leaf, query, row, code, scan.ready_leaf, cutoff)?;
                row += 1;
            }
        }
        Ok(())
    }

    /// Scores four entries, first screening them with the leaf sketch (when
    /// the body has one) once the pool is full: an entry whose optimistic
    /// sketch estimate already loses to the cutoff skips exact `i8` scoring.
    #[inline(always)]
    fn score_batch4<const METRIC: u8>(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        rows: [usize; 4],
        codes: [&[i8]; 4],
        scan: LeafScan,
        cutoff: &mut f64,
    ) -> Result<()> {
        let recon = if METRIC == METRIC_L2 {
            rows.map(|row| leaf.recon_norm_sq(row))
        } else {
            [0.0; 4]
        };
        if let (Some(sketch), Some(probe)) = (leaf.sketch(), scan.probe)
            && cutoff.is_finite()
        {
            let optimistic =
                sketch.optimistic_rough4(metric_from_tag(METRIC), query, probe, rows, recon);
            // NaN passes: only a bound strictly worse than the cutoff skips.
            let passing =
                optimistic.map(|rough| rough.partial_cmp(cutoff) != Some(Ordering::Greater));
            if passing.iter().all(|&pass| !pass) {
                return Ok(());
            }
            if !passing.iter().all(|&pass| pass) {
                for lane in 0..4 {
                    if passing[lane] {
                        self.score_one::<METRIC>(
                            leaf,
                            query,
                            rows[lane],
                            codes[lane],
                            scan.ready_leaf,
                            cutoff,
                        )?;
                    }
                }
                return Ok(());
            }
        }
        let scales = rows.map(|row| leaf.scale(row));
        for (lane, score) in
            score_rough_batch4(metric_from_tag(METRIC), scales, recon, codes, query)
                .into_iter()
                .enumerate()
        {
            if score <= *cutoff && self.admit(leaf.record_id(rows[lane]), score, scan.ready_leaf)? {
                *cutoff = self.rough_cutoff().unwrap_or(f64::INFINITY);
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn score_one<const METRIC: u8>(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        row: usize,
        code: &[i8],
        ready_leaf: Option<ReadyLeafRef>,
        cutoff: &mut f64,
    ) -> Result<()> {
        let recon = if METRIC == METRIC_L2 {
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
                    *worst = LeafCandidate {
                        record_id: Bytes::copy_from_slice(id),
                        rough,
                        ready_leaf,
                    };
                    return Ok(true);
                }
            }
        }
        self.candidates.push(LeafCandidate {
            record_id: Bytes::copy_from_slice(id),
            rough,
            ready_leaf,
        });
        Ok(self.candidates.len() == self.capacity)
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

    use super::super::rabitq::ValidatedRaBitQ;
    use super::*;
    use crate::api::{DataType, FieldSchema, Metric, Value};
    use crate::storage::values::LeafEntry;

    fn leaf(n: u8) -> Arc<LeafBody> {
        let schemas = [FieldSchema::new("label", DataType::String).unwrap()];
        let entries = (0..20)
            .map(|i| {
                (
                    Bytes::copy_from_slice(&[n, i]),
                    LeafEntry::new(
                        vec![Value::String(format!("{n}-{i}"))],
                        ValidatedRaBitQ::quantize(&[f32::from(i); 4])
                            .map(ValidatedRaBitQ::into_bytes)
                            .unwrap(),
                    ),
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
                let mut pool = GlobalCandidatePool::new(budget).unwrap();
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
                    push_scored(&mut pool, &entries, &scored).unwrap();
                    drop(entries);
                    // Candidates never pin the source leaf body.
                    assert!(weak.upgrade().is_none());
                    assert!(pool.candidates.len() <= budget);
                    assert_eq!(pool.candidates.capacity(), budget);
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
        let mut pool = GlobalCandidatePool::new(1).unwrap();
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
                    (
                        Bytes::copy_from_slice(&id.to_be_bytes()),
                        LeafEntry::new(
                            vec![],
                            ValidatedRaBitQ::quantize(&[id as f32; 4])
                                .map(ValidatedRaBitQ::into_bytes)
                                .unwrap(),
                        ),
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
        let mut pool = GlobalCandidatePool::new(1).unwrap();
        let mut coop = CoopBudget::new();
        let error = pool
            .push_leaf(&entries, &query, None, None, &mut coop, &check)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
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
                    (
                        Bytes::from(format!("r{i}")),
                        LeafEntry::new(
                            Vec::new(),
                            ValidatedRaBitQ::quantize(&[value; 4])
                                .map(ValidatedRaBitQ::into_bytes)
                                .unwrap(),
                        ),
                    )
                })
                .collect(),
        );
        let mut pool = GlobalCandidatePool::new(1).unwrap();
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
        pool.push_leaf(&entries, &query, Some(&[1, 2]), None, &mut coop, &|| Ok(()))
            .await
            .unwrap();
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
            let mut pool = GlobalCandidatePool::new(64).unwrap();
            for (ordinal, id) in (0..ids.len()).chain(duplicate).enumerate() {
                let entries = LeafBody::from_test_entries(
                    4,
                    Metric::L2,
                    &[],
                    vec![(
                        Bytes::copy_from_slice(&ids[id]),
                        LeafEntry::new(
                            vec![],
                            ValidatedRaBitQ::quantize(&[0.0; 4])
                                .map(ValidatedRaBitQ::into_bytes)
                                .unwrap(),
                        ),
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
        let mut pool = GlobalCandidatePool::new(1).unwrap();
        push_scored(&mut pool, &entries, &[(0, 5.0)]).unwrap();
        let error = push_scored(&mut pool, &entries, &[(0, 5.0)]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Corruption);

        // Better rough score for the same Record ID replacing the full root.
        let mut pool = GlobalCandidatePool::new(1).unwrap();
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
                                    (
                                        Bytes::from(
                                            ((u64::from(leaf) << 32) | u64::from(ordinal))
                                                .to_be_bytes()
                                                .to_vec(),
                                        ),
                                        LeafEntry::new(
                                            Vec::new(),
                                            ValidatedRaBitQ::quantize(&vector)
                                                .map(ValidatedRaBitQ::into_bytes)
                                                .unwrap(),
                                        ),
                                    )
                                })
                                .collect(),
                        )
                    })
                    .collect();
                let query = RaBitQQuery::new(&query_components, metric).unwrap();
                for budget in [0, 1, 7, 125] {
                    for filtered in [false, true] {
                        let mut reference = GlobalCandidatePool::new(budget).unwrap();
                        let mut screened = GlobalCandidatePool::new(budget).unwrap();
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
}
