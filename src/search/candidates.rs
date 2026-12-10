//! Certified candidate selection across every visited leaf.
//!
//! Sign-code distance bounds certify which entries may be among the
//! `M = exact_rerank_capacity(k)` nearest; only those are reranked exactly.
//! The pool retains Record IDs and optimistic bounds without pinning source
//! leaf arrays or tracking rejected Record IDs across the scan (ADR 0019).
//! Admitted Record IDs are appended to one per-search byte arena rather than
//! allocated individually, so admission costs no heap allocation in the scan
//! loop; [`GlobalCandidatePool::select`] hands survivors out as zero-copy
//! slices of that arena.
//! Duplicate Record IDs among the surviving candidates fail closed with
//! `Corruption`; whole-index membership auditing belongs to `Index::verify`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, MAX_K, PartitionKey, Result};
use crate::storage::keys::MAX_RECORD_ID_BYTES;

use super::CoopBudget;
use super::cache::LeafBody;
use super::rabitq::{BLOCK, BlockBounds, DistanceBounds, RaBitQQuery};

/// Small-query floor for the engine-sized exact-rerank candidate pool:
/// `M = max(16, k + ceil(k / 4))`.
const DEFAULT_EXACT_RERANK_FLOOR: usize = 16;

/// Blocks scored between cooperative async budget checkpoints during leaf
/// scans; every scored block is charged in full.
const COOP_QUANTUM_BLOCKS: usize = 4;

/// Returns the engine-sized exact-rerank candidate pool capacity for `k`.
///
/// Keeps 25% candidate headroom while retaining the small-query floor. `k`
/// comes from a validated `SearchRequest` (`1..=MAX_K`), so the sum cannot
/// overflow.
pub(crate) fn exact_rerank_capacity(k: usize) -> usize {
    debug_assert!((1..=MAX_K).contains(&k));
    (k + k.div_ceil(4)).clamp(DEFAULT_EXACT_RERANK_FLOOR, MAX_K)
}

/// Snapshot-validated leaf provenance carried by admitted candidates so
/// exact reranking can look up and install epoch-validated canonical record
/// vector bytes in [`PartitionCache`](super::cache::PartitionCache) without
/// cloning `TreeKey`s during leaf scans.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LeafRef {
    pub(crate) tree: u32,
    pub(crate) partition: PartitionKey,
    pub(crate) epoch: u64,
}

/// One certified candidate with its optimistic distance bound (`-inf` for
/// entries whose code cannot be screened).
pub(crate) struct LeafCandidate {
    record_id: Bytes,
    rough: f64,
    leaf_ref: Option<LeafRef>,
}

impl LeafCandidate {
    /// Returns the candidate's Record ID.
    pub(crate) fn record_id(&self) -> &Bytes {
        &self.record_id
    }

    /// Returns the optimistic (lower) bound of the candidate's distance.
    pub(crate) const fn optimistic(&self) -> f64 {
        self.rough
    }

    /// Takes ownership of the candidate's Record ID without cloning.
    pub(crate) fn take_record_id(&mut self) -> Bytes {
        std::mem::take(&mut self.record_id)
    }

    /// Returns the leaf `(tree, partition, cache_epoch)` provenance of a
    /// candidate scanned from a leaf.
    pub(crate) const fn leaf_ref(&self) -> Option<LeafRef> {
        self.leaf_ref
    }

    /// Constructs a standalone candidate without leaf provenance for
    /// rerank and selection tests.
    #[cfg(test)]
    pub(crate) fn from_test(record_id: Bytes, rough: f64) -> Self {
        debug_assert!(!rough.is_nan());
        Self {
            record_id,
            rough,
            leaf_ref: None,
        }
    }

    /// Constructs a standalone candidate carrying leaf provenance for
    /// record-cache rerank tests.
    #[cfg(test)]
    pub(crate) fn from_test_leaf(record_id: Bytes, rough: f64, leaf_ref: LeafRef) -> Self {
        debug_assert!(!rough.is_nan());
        Self {
            record_id,
            rough,
            leaf_ref: Some(leaf_ref),
        }
    }
}

impl LeafCandidate {
    /// Orders candidates by optimistic bound, then unsigned Record ID bytes,
    /// for deterministic trimming.
    fn cmp_bound(&self, other: &Self) -> Ordering {
        self.rough
            .total_cmp(&other.rough)
            .then_with(|| self.record_id.cmp(&other.record_id))
    }
}

impl fmt::Debug for LeafCandidate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LeafCandidate([REDACTED])")
    }
}

/// Retains the certified candidate set across every visited leaf.
///
/// Each scanned entry contributes optimistic and pessimistic distance bounds
/// from its sign code. The certification threshold `T` is the `rank`-th
/// smallest pessimistic bound seen so far, so at least `rank` entries are
/// truly no farther than `T` (with the estimator's confidence). An entry whose
/// optimistic bound exceeds `T` cannot be among the `rank` nearest and is
/// dropped; every other entry is reranked exactly. `T` only decreases, so
/// earlier admissions are re-filtered when the pool compacts and at
/// [`Self::select`]. At most `cap` candidates survive; trimming beyond it
/// keeps the smallest optimistic bounds and is reported as truncation.
pub(crate) struct GlobalCandidatePool {
    rank: usize,
    cap: usize,
    /// Max-heap of the `rank` smallest pessimistic bounds seen so far.
    pessimistic: BinaryHeap<Distance>,
    /// Cached certification threshold: the heap's top once it holds `rank`
    /// bounds, `+inf` before.
    threshold: f64,
    candidates: Vec<Pending>,
    /// Record ID bytes of `candidates`, addressed by [`Pending::id`]. Compaction
    /// rewrites it to the survivors, so it never exceeds the bytes of
    /// `compaction_len()` maximum-length Record IDs.
    ids: Vec<u8>,
    /// Smallest optimistic bound among candidates the cap trimmed; the result
    /// is truncated only if it still reaches the final threshold.
    trimmed_min: f64,
}

/// One admitted entry whose Record ID lives in the pool's byte arena.
#[derive(Clone, Copy)]
struct Pending {
    /// Arena byte offset of the Record ID. The arena holds at most
    /// `compaction_len()` IDs of at most `MAX_RECORD_ID_BYTES` each
    /// (`< 2^25` bytes), so `u32` cannot overflow.
    id_start: u32,
    id_len: u16,
    rough: f64,
    leaf_ref: Option<LeafRef>,
}

impl Pending {
    /// The arena byte range holding this entry's Record ID.
    fn id(&self) -> std::ops::Range<usize> {
        let start = self.id_start as usize;
        start..start + usize::from(self.id_len)
    }
}

/// A finite distance bound ordered by `f64::total_cmp`.
#[derive(Clone, Copy, PartialEq)]
struct Distance(f64);

impl Eq for Distance {}

impl Ord for Distance {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for Distance {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Vector dimension at which the cap allows `16 * rank` candidates; lower
/// dimensions allow proportionally more (up to `MAX_LOW_DIMENSION_SCALE`
/// times), since their 1-bit estimates are looser while their record vectors
/// are cheaper to rerank.
const CAP_REFERENCE_DIMENSION: usize = 768;

/// Largest low-dimension multiplier on the per-rank candidate allowance.
const MAX_LOW_DIMENSION_SCALE: usize = 8;

/// Upper bound on any search's certified candidate count.
const MAX_CERTIFIED_CANDIDATES: usize = 65_536;

/// Returns the most candidates one search reranks exactly for certification
/// rank `rank` over `dimension`-wide vectors.
///
/// At high dimensions the certified set typically holds about 2% of scanned
/// entries (about 5x `rank` at k = 100 and beam 384); the cap bounds memory
/// and rerank IO by roughly constant vector bytes per rank.
pub(crate) fn certified_candidate_cap(rank: usize, dimension: usize) -> usize {
    let scale = CAP_REFERENCE_DIMENSION
        .div_ceil(dimension.max(1))
        .clamp(1, MAX_LOW_DIMENSION_SCALE);
    let per_rank = 15 * scale;
    rank.saturating_add(rank.saturating_mul(per_rank))
        .min(MAX_CERTIFIED_CANDIDATES.max(rank))
}

impl GlobalCandidatePool {
    /// Owns the certification rank (`M`) and dimension-scaled candidate cap
    /// for one search.
    pub(crate) fn new(rank: usize, dimension: usize) -> Result<Self> {
        let cap = certified_candidate_cap(rank, dimension);
        let mut pessimistic = BinaryHeap::new();
        pessimistic
            .try_reserve_exact(rank)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        // Typical certified sets hold a few times `rank`; the buffer grows on
        // demand within the working-memory bound charged by `max_heap_bytes`.
        let mut candidates = Vec::new();
        candidates
            .try_reserve_exact((4 * rank).min(cap))
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        Ok(Self {
            rank,
            cap,
            pessimistic,
            candidates,
            ids: Vec::new(),
            threshold: f64::INFINITY,
            trimmed_min: f64::INFINITY,
        })
    }

    /// Bounds the reserved buffers plus retained Record ID payloads of a pool
    /// with certification rank `rank`, charged to routing working memory once
    /// per search: up to `compaction_len()` pending entries whose arena may be
    /// transiently doubled while compaction rewrites it, plus the `cap`
    /// selected candidates.
    pub(crate) fn max_heap_bytes(rank: usize, dimension: usize) -> Option<usize> {
        let cap = certified_candidate_cap(rank, dimension);
        (cap + cap.div_ceil(4))
            .checked_mul(size_of::<Pending>() + 2 * MAX_RECORD_ID_BYTES)?
            .checked_add(cap.checked_mul(size_of::<LeafCandidate>())?)?
            .checked_add(rank.checked_mul(size_of::<Distance>())?)
    }

    /// Returns how many candidates are currently retained.
    pub(crate) fn len(&self) -> usize {
        self.candidates.len()
    }

    /// Exposes the retained candidates for unit tests, without guaranteeing order.
    #[cfg(test)]
    pub(crate) fn candidates(&self) -> Vec<LeafCandidate> {
        self.candidates
            .iter()
            .map(|pending| LeafCandidate {
                record_id: Bytes::copy_from_slice(&self.ids[pending.id()]),
                rough: pending.rough,
                leaf_ref: pending.leaf_ref,
            })
            .collect()
    }

    /// The current certification threshold `T` (`+inf` until `rank` finite
    /// pessimistic bounds were seen).
    #[inline]
    fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Scores the leaf block by block and admits every eligible entry that may
    /// be among the certification-rank nearest. `None` means the whole leaf;
    /// otherwise `eligible` is a bitmap with bit `i % 64` of word `i / 64` set
    /// for each eligible entry `i`. `leaf_ref` is the scanned leaf's snapshot
    /// provenance.
    pub(crate) async fn push_leaf(
        &mut self,
        leaf: &LeafBody,
        query: &RaBitQQuery,
        eligible: Option<&[u64]>,
        leaf_ref: Option<LeafRef>,
        coop: &mut CoopBudget,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        const _: () = assert!(64 % BLOCK == 0);
        check()?;
        if leaf.dimension() != query.dimension() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let codes = leaf.codes();
        let probe = query.probe(leaf.center().view(), leaf.center().norm_sq());
        let block_work = BLOCK * (64 + query.dimension() / 8);
        let mut bounds = BlockBounds::default();
        let mut uncharged = 0;
        for block in 0..codes.block_count() {
            let first = block * BLOCK;
            let lanes = (codes.len() - first).min(BLOCK);
            // Bit `lane` marks an eligible entry `first + lane`.
            let mut mask = (1_u32 << lanes) - 1;
            if let Some(bitmap) = eligible {
                mask &= (bitmap[first / 64] >> (first % 64)) as u32;
            }
            if mask == 0 {
                continue;
            }
            uncharged += block_work;
            query.block_bounds(probe, codes.block(block), &mut bounds);
            // `admit` changes nothing for an entry whose pessimistic bound is
            // not below the threshold and whose optimistic bound exceeds it.
            // The threshold only decreases, so testing against its value at
            // the block start skips exactly such entries; the others are
            // admitted in entry order.
            let threshold = self.threshold;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let screened_out = bounds.optimistic[lane] > threshold;
                if !screened_out || bounds.pessimistic[lane] < threshold {
                    self.admit(leaf.record_id(first + lane), bounds.lane(lane), leaf_ref);
                }
            }
            if uncharged >= COOP_QUANTUM_BLOCKS * block_work {
                coop.consume(uncharged, check).await?;
                uncharged = 0;
            }
        }
        if uncharged > 0 {
            coop.consume(uncharged, check).await?;
        }
        Ok(())
    }

    /// Records one entry's bounds, copying its Record ID into the arena only
    /// when its optimistic bound still reaches the threshold.
    #[inline(always)]
    fn admit(&mut self, id: &[u8], bounds: DistanceBounds, leaf_ref: Option<LeafRef>) {
        // Only a pessimistic bound below the threshold changes the heap.
        if bounds.pessimistic < self.threshold {
            if self.pessimistic.len() < self.rank {
                self.pessimistic.push(Distance(bounds.pessimistic));
                if self.pessimistic.len() == self.rank {
                    self.threshold = self.pessimistic.peek().map_or(f64::INFINITY, |top| top.0);
                }
            } else {
                if let Some(mut top) = self.pessimistic.peek_mut() {
                    *top = Distance(bounds.pessimistic);
                }
                self.threshold = self.pessimistic.peek().map_or(f64::INFINITY, |top| top.0);
            }
        }
        if bounds.optimistic > self.threshold {
            return;
        }
        // Leaf bodies hold validated Record IDs of at most
        // `MAX_RECORD_ID_BYTES`, and the arena stays below `2^25` bytes.
        debug_assert!(id.len() <= MAX_RECORD_ID_BYTES);
        self.candidates.push(Pending {
            id_start: self.ids.len() as u32,
            id_len: id.len() as u16,
            rough: bounds.optimistic,
            leaf_ref,
        });
        self.ids.extend_from_slice(id);
        if self.candidates.len() >= self.compaction_len() {
            self.compact();
        }
    }

    /// Retained length that triggers compaction: `cap` plus a quarter of
    /// slack so compaction runs O(1) amortized times per admitted entry.
    fn compaction_len(&self) -> usize {
        self.cap + self.cap.div_ceil(4)
    }

    /// Drops candidates the current threshold excludes, then trims to `cap`
    /// by `(optimistic, Record ID)`, remembering the smallest trimmed bound,
    /// and rewrites the arena to the survivors' Record IDs.
    fn compact(&mut self) {
        let threshold = self.threshold();
        self.candidates
            .retain(|candidate| candidate.rough <= threshold);
        if self.candidates.len() > self.cap {
            let ids = &self.ids;
            self.candidates
                .select_nth_unstable_by(self.cap, |left, right| {
                    left.rough
                        .total_cmp(&right.rough)
                        .then_with(|| ids[left.id()].cmp(&ids[right.id()]))
                });
            self.trimmed_min = self.trimmed_min.min(self.candidates[self.cap].rough);
            self.candidates.truncate(self.cap);
        }
        let mut ids = Vec::with_capacity(self.ids.capacity());
        for pending in &mut self.candidates {
            let range = pending.id();
            pending.id_start = ids.len() as u32;
            ids.extend_from_slice(&self.ids[range]);
        }
        self.ids = ids;
    }

    /// Finalizes the certified set: re-filters it by the final threshold,
    /// trims it to the cap, checks Record ID uniqueness, and orders exact
    /// rerank work by ascending `(optimistic bound, Record ID)` so reranking
    /// can stop once no remaining bound can beat its `k`-th exact distance.
    /// Returns the candidates and whether the cap truncated them.
    pub(crate) fn select(mut self) -> Result<(Vec<LeafCandidate>, bool)> {
        self.compact();
        let arena = Bytes::from(std::mem::take(&mut self.ids));
        let mut candidates: Vec<LeafCandidate> = self
            .candidates
            .iter()
            .map(|pending| LeafCandidate {
                record_id: arena.slice(pending.id()),
                rough: pending.rough,
                leaf_ref: pending.leaf_ref,
            })
            .collect();
        candidates.sort_unstable_by(|left, right| left.record_id.cmp(&right.record_id));
        if candidates
            .windows(2)
            .any(|pair| pair[0].record_id == pair[1].record_id)
        {
            return Err(Error::new(ErrorKind::Corruption));
        }
        candidates.sort_unstable_by(LeafCandidate::cmp_bound);
        // A trim matters only if a trimmed bound still reaches the final threshold.
        Ok((candidates, self.trimmed_min <= self.threshold))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::rabitq::{LeafCenter, ValidatedRaBitQ};
    use super::*;
    use crate::api::{DataType, FieldSchema, Metric, Value};
    use crate::storage::values::LeafEntry;

    /// A 20-entry leaf of 4-dimensional vectors `[i; 4]` with a string field.
    fn leaf(n: u8) -> Arc<LeafBody> {
        let schemas = [FieldSchema::new("label", DataType::String).unwrap()];
        let center = LeafCenter::quantize(&[5.0; 4]).unwrap();
        let entries = (0..20)
            .map(|i| {
                let code = ValidatedRaBitQ::encode(&[f32::from(i); 4], &center).unwrap();
                (
                    Bytes::copy_from_slice(&[n, i]),
                    LeafEntry::new(vec![Value::String(format!("{n}-{i}"))], code.into_bytes()),
                )
            })
            .collect();
        Arc::new(LeafBody::from_test_entries(center, &schemas, entries))
    }

    fn exact(distance: f64) -> DistanceBounds {
        DistanceBounds {
            optimistic: distance,
            pessimistic: distance,
        }
    }

    #[test]
    fn exact_bounds_certify_the_global_top_rank_without_pinning_leaves() {
        for rank in [1, 7, 125] {
            let mut pool = GlobalCandidatePool::new(rank, 768).unwrap();
            let mut expected = Vec::new();
            for n in 0..30 {
                let entries = leaf(n);
                let weak = Arc::downgrade(&entries);
                for i in [1, 4, 7, 10, 13, 19] {
                    // Distinct distances so the certified set is exactly the top rank.
                    let distance = f64::from(u32::from(n) * 20 + i as u32) * 0.5;
                    expected.push((distance, Bytes::copy_from_slice(entries.record_id(i))));
                    pool.admit(entries.record_id(i), exact(distance), None);
                }
                drop(entries);
                assert!(weak.upgrade().is_none(), "candidates never pin leaf bodies");
            }
            expected.sort_by(|a, b| a.0.total_cmp(&b.0));
            expected.truncate(rank);
            expected.sort_by(|a, b| a.1.cmp(&b.1));
            let (actual, truncated) = pool.select().unwrap();
            assert!(!truncated);
            let actual: Vec<_> = actual.iter().map(|c| c.record_id().clone()).collect();
            let expected: Vec<_> = expected.into_iter().map(|e| e.1).collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn overlapping_bounds_keep_every_possible_neighbor() {
        let entries = leaf(0);
        let mut pool = GlobalCandidatePool::new(2, 768).unwrap();
        // Two certain neighbors fix the threshold at 2.0; an entry whose
        // optimistic bound reaches it survives, one beyond it does not.
        pool.admit(entries.record_id(0), exact(1.0), None);
        pool.admit(entries.record_id(1), exact(2.0), None);
        let maybe = DistanceBounds {
            optimistic: 1.5,
            pessimistic: 9.0,
        };
        pool.admit(entries.record_id(2), maybe, None);
        let never = DistanceBounds {
            optimistic: 2.5,
            pessimistic: 3.0,
        };
        pool.admit(entries.record_id(3), never, None);
        let unscreenable = DistanceBounds {
            optimistic: f64::NEG_INFINITY,
            pessimistic: f64::INFINITY,
        };
        pool.admit(entries.record_id(4), unscreenable, None);
        let (selected, truncated) = pool.select().unwrap();
        assert!(!truncated);
        // `select` orders by optimistic bound: -inf, 1.0, 1.5, 2.0.
        let ids: Vec<_> = selected.iter().map(|c| c.record_id().as_ref()).collect();
        assert_eq!(ids, [4, 0, 2, 1].map(|i| entries.record_id(i)).to_vec());
    }

    #[test]
    fn the_cap_truncates_by_optimistic_bound_and_reports_it() {
        let rank = 1;
        let cap = certified_candidate_cap(rank, 768);
        let mut pool = GlobalCandidatePool::new(rank, 768).unwrap();
        let unbounded = |optimistic: f64| DistanceBounds {
            optimistic,
            pessimistic: f64::INFINITY,
        };
        for id in 0..(3 * cap) as u32 {
            let optimistic = f64::from(3 * cap as u32 - id);
            pool.admit(&id.to_be_bytes(), unbounded(optimistic), None);
            assert!(pool.len() < cap + cap.div_ceil(4));
        }
        let (selected, truncated) = pool.select().unwrap();
        assert!(truncated);
        assert_eq!(selected.len(), cap);
        assert!(selected.iter().all(|c| c.rough <= cap as f64));
    }

    #[test]
    fn compaction_keeps_variable_length_record_ids_intact() {
        let rank = 1;
        let cap = certified_candidate_cap(rank, 768);
        let mut pool = GlobalCandidatePool::new(rank, 768).unwrap();
        let unbounded = |optimistic: f64| DistanceBounds {
            optimistic,
            pessimistic: f64::INFINITY,
        };
        // Lengths 4..=MAX cycle so arena offsets shift on every compaction.
        let id_of = |n: u32| -> Vec<u8> {
            let len = 4 + n as usize % (MAX_RECORD_ID_BYTES - 3);
            let mut id = n.to_be_bytes().to_vec();
            id.resize(len, n as u8);
            id
        };
        let total = (5 * cap) as u32;
        for n in 0..total {
            // Interleave far and near bounds so every compaction trims some.
            let optimistic = f64::from((n * 7919) % total);
            pool.admit(&id_of(n), unbounded(optimistic), None);
        }
        let (selected, truncated) = pool.select().unwrap();
        assert!(truncated);
        let mut expected: Vec<(f64, Vec<u8>)> = (0..total)
            .map(|n| (f64::from((n * 7919) % total), id_of(n)))
            .collect();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        expected.truncate(cap);
        let actual: Vec<(f64, Vec<u8>)> = selected
            .iter()
            .map(|c| (c.optimistic(), c.record_id().to_vec()))
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn duplicate_surviving_candidates_are_corruption() {
        let entries = leaf(0);
        let mut pool = GlobalCandidatePool::new(4, 768).unwrap();
        pool.admit(entries.record_id(0), exact(1.0), None);
        pool.admit(entries.record_id(0), exact(2.0), None);
        assert_eq!(
            pool.select().err().map(|e| e.kind()),
            Some(ErrorKind::Corruption)
        );
    }

    /// Cancellation is checked during a leaf; no partial result is returned.
    #[tokio::test]
    async fn scanning_checks_cancellation_before_finishing_a_leaf() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let query = RaBitQQuery::new(&[0.0; 4], Metric::L2).unwrap();
        let center = LeafCenter::quantize(&[0.0; 4]).unwrap();
        let entries = LeafBody::from_test_entries(
            center.clone(),
            &[],
            (0_u32..512)
                .map(|id| {
                    let code = ValidatedRaBitQ::encode(&[id as f32; 4], &center).unwrap();
                    (
                        Bytes::copy_from_slice(&id.to_be_bytes()),
                        LeafEntry::new(vec![], code.into_bytes()),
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
        let mut pool = GlobalCandidatePool::new(1, 768).unwrap();
        let mut coop = CoopBudget::new();
        let error = pool
            .push_leaf(&entries, &query, None, None, &mut coop, &check)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
    }

    /// A scanned leaf's certified set contains its exact nearest entries and,
    /// for ordinal scans, only eligible ones.
    #[tokio::test]
    async fn scanned_leaves_certify_their_exact_nearest_entries() {
        let dimension = 96;
        let query_vector: Vec<f32> = (0..dimension).map(|d| (d as f32 * 0.21).sin()).collect();
        // Entries spread from near the query to far from it.
        let vectors: Vec<Vec<f32>> = (0..200_u32)
            .map(|id| {
                let spread = 0.1 + id as f32 * 0.02;
                (0..dimension)
                    .map(|d| {
                        let noise = ((id * 31 + d as u32 * 17) % 97) as f32 / 97.0 - 0.5;
                        query_vector[d] + spread * noise
                    })
                    .collect()
            })
            .collect();
        let mean: Vec<f32> = (0..dimension)
            .map(|d| vectors.iter().map(|v| v[d]).sum::<f32>() / vectors.len() as f32)
            .collect();
        let center = LeafCenter::quantize(&mean).unwrap();
        let entries = LeafBody::from_test_entries(
            center.clone(),
            &[],
            vectors
                .iter()
                .enumerate()
                .map(|(id, v)| {
                    let code = ValidatedRaBitQ::encode(v, &center).unwrap();
                    (
                        Bytes::copy_from_slice(&(id as u32).to_be_bytes()),
                        LeafEntry::new(vec![], code.into_bytes()),
                    )
                })
                .collect(),
        );
        let query = RaBitQQuery::new(&query_vector, Metric::L2).unwrap();
        let distance = |v: &[f32]| -> f64 {
            v.iter()
                .zip(&query_vector)
                .map(|(&x, &q)| (f64::from(x) - f64::from(q)).powi(2))
                .sum()
        };
        let eligible: Vec<usize> = (0..vectors.len()).filter(|i| i % 3 != 0).collect();
        let bitmap = bitmap_of(&eligible, vectors.len());
        for filtered in [false, true] {
            let mut pool = GlobalCandidatePool::new(10, 768).unwrap();
            let mut coop = CoopBudget::new();
            let mask = filtered.then_some(bitmap.as_slice());
            pool.push_leaf(&entries, &query, mask, None, &mut coop, &|| Ok(()))
                .await
                .unwrap();
            let (selected, _) = pool.select().unwrap();
            let mut nearest: Vec<usize> = if filtered {
                eligible.clone()
            } else {
                (0..vectors.len()).collect()
            };
            nearest.sort_by(|&a, &b| distance(&vectors[a]).total_cmp(&distance(&vectors[b])));
            let ids: Vec<u32> = selected
                .iter()
                .map(|c| u32::from_be_bytes(c.record_id().as_ref().try_into().unwrap()))
                .collect();
            for &row in &nearest[..10] {
                assert!(ids.contains(&(row as u32)), "nearest row {row} certified");
            }
            assert!(ids.iter().all(|id| !filtered || id % 3 != 0));
            assert!(
                selected.len() < nearest.len() / 2,
                "bounds screen most entries"
            );
        }
    }

    /// Block scanning certifies exactly what admitting every eligible entry
    /// one by one would, across leaves sharing one pool, partial last blocks,
    /// dense and sparse eligibility, and thresholds that drop mid-block.
    #[tokio::test]
    async fn block_scans_match_per_entry_admission() {
        let dimension = 96;
        let query_vector: Vec<f32> = (0..dimension).map(|d| (d as f32 * 0.37).cos()).collect();
        let query = RaBitQQuery::new(&query_vector, Metric::L2).unwrap();
        let leaves: Vec<LeafBody> = [61_u32, 16, 7, 40]
            .into_iter()
            .enumerate()
            .map(|(leaf, len)| {
                let vectors: Vec<Vec<f32>> = (0..len)
                    .map(|id| {
                        // Distances fall within a leaf, so the threshold drops
                        // inside blocks; leaves alternate near and far.
                        let spread = 0.05 + (len - id) as f32 * 0.03 + (leaf % 2) as f32;
                        (0..dimension)
                            .map(|d| {
                                let noise = ((id * 29 + d as u32 * 13 + leaf as u32 * 7) % 89)
                                    as f32
                                    / 89.0
                                    - 0.5;
                                query_vector[d] + spread * noise
                            })
                            .collect()
                    })
                    .collect();
                let center = LeafCenter::quantize(&vectors[0]).unwrap();
                LeafBody::from_test_entries(
                    center.clone(),
                    &[],
                    vectors
                        .iter()
                        .enumerate()
                        .map(|(id, v)| {
                            let code = ValidatedRaBitQ::encode(v, &center).unwrap();
                            let record = (leaf as u32) << 16 | id as u32;
                            (
                                Bytes::copy_from_slice(&record.to_be_bytes()),
                                LeafEntry::new(vec![], code.into_bytes()),
                            )
                        })
                        .collect(),
                )
            })
            .collect();
        let eligibility: [fn(usize) -> bool; 4] = [
            |_| true,
            |i| i % 3 != 0,
            |i| i == 5 || i == 33,
            |i| i % 16 == 15,
        ];
        for eligible in eligibility {
            for rank in [1, 3, 12] {
                let mut scanned = GlobalCandidatePool::new(rank, dimension).unwrap();
                let mut reference = GlobalCandidatePool::new(rank, dimension).unwrap();
                let mut coop = CoopBudget::new();
                for leaf in &leaves {
                    let rows: Vec<usize> = (0..leaf.len()).filter(|&i| eligible(i)).collect();
                    let bitmap = bitmap_of(&rows, leaf.len());
                    scanned
                        .push_leaf(leaf, &query, Some(&bitmap), None, &mut coop, &|| Ok(()))
                        .await
                        .unwrap();
                    let probe = query.probe(leaf.center().view(), leaf.center().norm_sq());
                    let mut bounds = BlockBounds::default();
                    for &row in &rows {
                        query.block_bounds(probe, leaf.codes().block(row / BLOCK), &mut bounds);
                        reference.admit(leaf.record_id(row), bounds.lane(row % BLOCK), None);
                    }
                }
                let summary = |pool: GlobalCandidatePool| {
                    let (selected, truncated) = pool.select().unwrap();
                    let selected: Vec<_> = selected
                        .iter()
                        .map(|c| (c.record_id().clone(), c.optimistic().to_bits()))
                        .collect();
                    (selected, truncated)
                };
                assert_eq!(summary(scanned), summary(reference), "rank {rank}");
            }
        }
    }

    fn bitmap_of(rows: &[usize], len: usize) -> Vec<u64> {
        let mut bitmap = vec![0_u64; len.div_ceil(64)];
        for &row in rows {
            bitmap[row / 64] |= 1 << (row % 64);
        }
        bitmap
    }
}
