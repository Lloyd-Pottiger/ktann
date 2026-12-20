//! Certified candidate selection across every visited leaf.
//!
//! Sign-code distance bounds certify which entries may be among the
//! `M = exact_rerank_capacity(k)` nearest; only those are reranked exactly.
//! The pool retains Record IDs and optimistic bounds without pinning source
//! leaf arrays or tracking rejected Record IDs across the scan (ADR 0019).
//! Admitted Record IDs are appended to one per-search byte arena and leaf
//! provenance is stored once per leaf rather than per candidate, so admission
//! costs no heap allocation in the scan loop and [`GlobalCandidatePool::select`]
//! hands survivors out directly in [`SelectedCandidates`] without per-candidate
//! `Bytes` slicing.
//! Duplicate Record IDs among the surviving candidates fail closed with
//! `Corruption`; whole-index membership auditing belongs to `Index::verify`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::BuildHasher;
use std::sync::OnceLock;

#[cfg(test)]
use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_64_with_seed;

use crate::api::{Error, ErrorKind, MAX_K, MAX_VISITED_PARTITIONS, PartitionKey, Result};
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

/// One standalone certified candidate used by unit tests.
#[cfg(test)]
pub(crate) struct LeafCandidate {
    record_id: Bytes,
    rough: f64,
    leaf_ref: LeafRef,
}

#[cfg(test)]
impl LeafCandidate {
    /// Returns the candidate's Record ID.
    pub(crate) fn record_id(&self) -> &Bytes {
        &self.record_id
    }

    /// Returns the optimistic (lower) bound of the candidate's distance.
    pub(crate) const fn optimistic(&self) -> f64 {
        self.rough
    }

    /// Returns the `(tree, partition, cache_epoch)` provenance of the leaf
    /// the candidate was scanned from.
    pub(crate) const fn leaf_ref(&self) -> LeafRef {
        self.leaf_ref
    }

    /// Constructs a standalone candidate for rerank tests.
    pub(crate) fn from_test(record_id: Bytes, rough: f64, leaf_ref: LeafRef) -> Self {
        debug_assert!(!rough.is_nan());
        Self {
            record_id,
            rough,
            leaf_ref,
        }
    }
}

#[cfg(test)]
impl fmt::Debug for LeafCandidate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LeafCandidate([REDACTED])")
    }
}

/// Borrowed view of one finalized certified candidate inside
/// [`SelectedCandidates`].
#[cfg(any(test, feature = "benchmark"))]
#[derive(Clone, Copy)]
pub(crate) struct SelectedCandidateRef<'a> {
    record_id: &'a [u8],
    #[cfg(test)]
    rough: f64,
    #[cfg(test)]
    leaf_ref: LeafRef,
}

#[cfg(any(test, feature = "benchmark"))]
impl<'a> SelectedCandidateRef<'a> {
    /// Returns the candidate's Record ID bytes.
    #[inline]
    pub(crate) const fn record_id(self) -> &'a [u8] {
        self.record_id
    }

    /// Returns the optimistic (lower) bound of the candidate's distance.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn optimistic(self) -> f64 {
        self.rough
    }

    /// Returns the leaf provenance of the leaf the candidate was scanned from.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn leaf_ref(self) -> LeafRef {
        self.leaf_ref
    }
}

/// Finalized certified candidates ordered by ascending `(optimistic bound,
/// Record ID)`.
///
/// Record IDs share one contiguous byte arena and leaf provenance lives in a
/// compact table indexed by `Pending::leaf_idx`, avoiding per-candidate `Bytes`
/// reference counting and wide struct copies during sorting.
pub(crate) struct SelectedCandidates {
    arena: Vec<u8>,
    leaves: Vec<LeafRef>,
    entries: Vec<Pending>,
}

impl SelectedCandidates {
    /// Returns how many candidates remain.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether no candidates remain.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Truncates the ordered candidate list to `len`.
    #[inline]
    pub(crate) fn truncate(&mut self, len: usize) {
        self.entries.truncate(len);
    }

    /// Returns the optimistic (lower) distance bound of candidate `index`.
    #[inline]
    pub(crate) fn optimistic(&self, index: usize) -> f64 {
        self.entries[index].rough
    }

    /// Returns the borrowed Record ID bytes of candidate `index`.
    #[inline]
    pub(crate) fn record_id(&self, index: usize) -> &[u8] {
        &self.arena[self.entries[index].id()]
    }

    /// Returns the snapshot-validated leaf provenance of candidate `index`.
    #[inline]
    pub(crate) fn leaf_ref(&self, index: usize) -> LeafRef {
        self.leaves[usize::from(self.entries[index].leaf_idx)]
    }

    /// Returns the partition point within `range` for a monotonic predicate on
    /// optimistic bounds.
    #[inline]
    pub(crate) fn partition_point_in(
        &self,
        range: std::ops::Range<usize>,
        mut pred: impl FnMut(f64) -> bool,
    ) -> usize {
        self.entries[range].partition_point(|entry| pred(entry.rough))
    }

    /// Iterates over every candidate in ascending `(optimistic, Record ID)` order.
    #[cfg(any(test, feature = "benchmark"))]
    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = SelectedCandidateRef<'_>> + '_ {
        self.entries.iter().map(|entry| SelectedCandidateRef {
            record_id: &self.arena[entry.id()],
            #[cfg(test)]
            rough: entry.rough,
            #[cfg(test)]
            leaf_ref: self.leaves[usize::from(entry.leaf_idx)],
        })
    }

    /// Builds a finalized candidate list from standalone test candidates.
    #[cfg(test)]
    pub(crate) fn from_test(candidates: Vec<LeafCandidate>) -> Self {
        let mut arena = Vec::new();
        let mut leaves = Vec::new();
        let mut entries = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let leaf_idx = if leaves.last() == Some(&candidate.leaf_ref) {
                (leaves.len() - 1) as u16
            } else {
                let idx = u16::try_from(leaves.len()).expect("test leaves fit in u16");
                leaves.push(candidate.leaf_ref);
                idx
            };
            let id_start = u32::try_from(arena.len()).expect("test arena fits in u32");
            let id_len = u16::try_from(candidate.record_id.len()).expect("test id fits in u16");
            arena.extend_from_slice(&candidate.record_id);
            entries.push(Pending {
                rough: candidate.rough,
                id_start,
                id_len,
                leaf_idx,
            });
        }
        Self {
            arena,
            leaves,
            entries,
        }
    }
}

impl fmt::Debug for SelectedCandidates {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SelectedCandidates([REDACTED])")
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
    /// Leaf provenance table addressed by [`Pending::leaf_idx`]. Compacted
    /// alongside `ids` so its length never exceeds `compaction_len()`.
    leaves: Vec<LeafRef>,
    /// Smallest optimistic bound among candidates the cap trimmed, if any;
    /// the result is truncated only if a trimmed bound still reaches the final
    /// threshold.
    trimmed_min: Option<f64>,
}

/// One admitted entry whose Record ID lives in the pool's byte arena and whose
/// leaf provenance lives in the pool's leaf table.
#[derive(Clone, Copy)]
struct Pending {
    rough: f64,
    /// Arena byte offset of the Record ID. The arena holds at most
    /// `compaction_len()` IDs of at most `MAX_RECORD_ID_BYTES` each
    /// (`< 2^25` bytes), so `u32` cannot overflow.
    id_start: u32,
    id_len: u16,
    /// Index into `GlobalCandidatePool::leaves` / `SelectedCandidates::leaves`.
    leaf_idx: u16,
}

const _: () = {
    assert!(size_of::<Pending>() == 16);
    assert!(MAX_VISITED_PARTITIONS as usize <= u16::MAX as usize);
};

impl Pending {
    /// The arena byte range holding this entry's Record ID.
    #[inline]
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
/// times), since statistical bounds widen as `1 / sqrt(D - 1)` while record
/// vectors are cheaper to rerank.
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
            leaves: Vec::new(),
            threshold: f64::INFINITY,
            trimmed_min: None,
        })
    }

    /// Bounds the reserved buffers plus retained Record ID payloads of a pool
    /// with certification rank `rank`, charged to routing working memory once
    /// per search: up to `compaction_len()` pending entries whose arena and
    /// leaf table may be transiently rewritten during compaction, plus the
    /// larger of compaction's leaf-remap buffer and any heap uniqueness table
    /// used by [`Self::select`].
    pub(crate) fn max_heap_bytes(rank: usize, dimension: usize) -> Option<usize> {
        let cap = certified_candidate_cap(rank, dimension);
        let compaction_len = cap.checked_add(cap.div_ceil(4))?;
        let compact_leaf_scratch =
            compaction_len.checked_mul(size_of::<LeafRef>() + size_of::<u32>())?;
        let dedup_table_bytes = if cap > 2048 {
            cap.checked_mul(2)?
                .checked_next_power_of_two()?
                .checked_mul(size_of::<u32>())?
        } else {
            0
        };
        compaction_len
            .checked_mul(size_of::<Pending>() + size_of::<LeafRef>() + 2 * MAX_RECORD_ID_BYTES)?
            .checked_add(compact_leaf_scratch.max(dedup_table_bytes))?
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
                leaf_ref: self.leaves[usize::from(pending.leaf_idx)],
            })
            .collect()
    }

    /// The current certification threshold `T` (`+inf` until `rank` finite
    /// pessimistic bounds were seen).
    #[inline]
    fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Returns the compact table index for `leaf_ref`, reusing the last entry
    /// in O(1) across consecutive admissions from the same leaf.
    #[inline]
    fn register_leaf(&mut self, leaf_ref: LeafRef) -> Result<u16> {
        if let Some(last) = self.leaves.last()
            && *last == leaf_ref
        {
            return Ok((self.leaves.len() - 1) as u16);
        }
        if self.leaves.len() > usize::from(u16::MAX) {
            self.compact();
            if let Some(last) = self.leaves.last()
                && *last == leaf_ref
            {
                return Ok((self.leaves.len() - 1) as u16);
            }
        }
        let idx =
            u16::try_from(self.leaves.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        self.leaves.push(leaf_ref);
        Ok(idx)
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
        leaf_ref: LeafRef,
        coop: &mut CoopBudget,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        const _: () = assert!(64 % BLOCK == 0);
        check()?;
        if leaf.dimension() != query.dimension() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let codes = leaf.codes();
        let probe = query.probe(leaf.center().i8_ref());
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
            // `admit_entry` changes nothing for an entry whose pessimistic bound
            // is not below the threshold and whose optimistic bound exceeds it.
            // The threshold only decreases, so testing against its value at
            // the block start skips exactly such entries; the others are
            // admitted in entry order.
            mask &= bounds.admission_mask(self.threshold);
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                self.admit_entry(leaf.record_id(first + lane), bounds.lane(lane), leaf_ref)?;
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
    fn admit_entry(&mut self, id: &[u8], bounds: DistanceBounds, leaf_ref: LeafRef) -> Result<()> {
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
            return Ok(());
        }
        // Leaf bodies hold validated Record IDs of at most
        // `MAX_RECORD_ID_BYTES`, and the arena stays below `2^25` bytes.
        debug_assert!(id.len() <= MAX_RECORD_ID_BYTES);
        let leaf_idx = self.register_leaf(leaf_ref)?;
        self.candidates.push(Pending {
            rough: bounds.optimistic,
            id_start: self.ids.len() as u32,
            id_len: id.len() as u16,
            leaf_idx,
        });
        self.ids.extend_from_slice(id);
        if self.candidates.len() >= self.compaction_len() {
            self.compact();
        }
        Ok(())
    }

    /// Test helper admitting one entry into the pool.
    #[cfg(test)]
    fn admit(&mut self, id: &[u8], bounds: DistanceBounds, leaf_ref: LeafRef) {
        self.admit_entry(id, bounds, leaf_ref)
            .expect("test leaves fit in u16");
    }

    /// Retained length that triggers compaction: `cap` plus a quarter of
    /// slack so compaction runs O(1) amortized times per admitted entry.
    fn compaction_len(&self) -> usize {
        self.cap + self.cap.div_ceil(4)
    }

    /// Drops candidates the current threshold excludes and trims to `cap` by
    /// `(optimistic, Record ID)`, remembering the smallest trimmed bound.
    fn trim_to_cap(&mut self) {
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
            let cut = self.candidates[self.cap].rough;
            self.trimmed_min = Some(self.trimmed_min.map_or(cut, |min| min.min(cut)));
            self.candidates.truncate(self.cap);
        }
    }

    /// Drops excluded/excess candidates and rewrites the ID arena and leaf
    /// table to only the survivors, bounding memory across repeated scans.
    fn compact(&mut self) {
        self.trim_to_cap();
        let survivor_id_bytes: usize = self.candidates.iter().map(|c| c.id().len()).sum();
        let mut ids = Vec::with_capacity(survivor_id_bytes);
        let mut remap = vec![u32::MAX; self.leaves.len()];
        let mut leaves = Vec::with_capacity(self.leaves.len().min(self.candidates.len()));
        for pending in &mut self.candidates {
            let range = pending.id();
            pending.id_start = ids.len() as u32;
            ids.extend_from_slice(&self.ids[range]);
            let old_leaf = usize::from(pending.leaf_idx);
            let mapped = if remap[old_leaf] == u32::MAX {
                let next = leaves.len() as u32;
                leaves.push(self.leaves[old_leaf]);
                remap[old_leaf] = next;
                next
            } else {
                remap[old_leaf]
            };
            pending.leaf_idx = mapped as u16;
        }
        self.ids = ids;
        self.leaves = leaves;
    }

    /// Finalizes the certified set: re-filters it by the final threshold,
    /// trims it to the cap, checks Record ID uniqueness, and orders exact
    /// rerank work by ascending `(optimistic bound, Record ID)` so reranking
    /// can stop once no remaining bound can beat its `k`-th exact distance.
    /// Returns the candidates and whether the cap truncated them.
    pub(crate) fn select(mut self) -> Result<(SelectedCandidates, bool)> {
        self.trim_to_cap();
        check_unique_ids(&self.candidates, &self.ids)?;
        let ids = &self.ids;
        self.candidates.sort_unstable_by(|left, right| {
            left.rough
                .total_cmp(&right.rough)
                .then_with(|| ids[left.id()].cmp(&ids[right.id()]))
        });
        // A trim matters only if a trimmed bound still reaches the final threshold.
        let truncated = self.trimmed_min.is_some_and(|min| min <= self.threshold);
        Ok((
            SelectedCandidates {
                arena: self.ids,
                leaves: self.leaves,
                entries: self.candidates,
            },
            truncated,
        ))
    }
}

/// Per-process hash seed for O(N) candidate Record ID uniqueness checks.
/// Uniqueness only returns `Ok(())` or `Corruption`, so the seed never affects
/// deterministic output order.
#[inline]
fn dedup_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| RandomState::new().hash_one(0_u64))
}

/// Fast seeded 64-bit hash over a Record ID, specializing common 8-byte and
/// 4-byte IDs with a splitmix64 finalizer so sequential big-endian and
/// little-endian IDs distribute uniformly.
#[inline]
fn hash_record_id(id: &[u8], seed: u64) -> u64 {
    match id {
        [b0, b1, b2, b3, b4, b5, b6, b7] => {
            let mut x = u64::from_ne_bytes([*b0, *b1, *b2, *b3, *b4, *b5, *b6, *b7]) ^ seed;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        }
        [b0, b1, b2, b3] => {
            let mut x = u64::from(u32::from_ne_bytes([*b0, *b1, *b2, *b3])) ^ seed;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        }
        _ => xxh3_64_with_seed(id, seed),
    }
}

/// Verifies every surviving candidate has a distinct Record ID, failing closed
/// with `Corruption` on duplicates.
///
/// Kept out-of-line so stack hash tables for typical candidate counts never
/// inflate calling async state machines.
#[inline(never)]
fn check_unique_ids(entries: &[Pending], ids: &[u8]) -> Result<()> {
    if entries.len() <= 1 {
        return Ok(());
    }
    // Lower 17 bits store `idx + 1` (1..=131_071, 0 = empty), upper 15 bits
    // store a hash fingerprint tag so non-duplicate probes skip slice compares.
    // `select()` trims to `cap <= max(MAX_CERTIFIED_CANDIDATES, MAX_K)` first.
    const MAX_TAGGED_ENTRIES: usize = 0x0001_FFFF;
    const _: () = {
        assert!(MAX_CERTIFIED_CANDIDATES <= MAX_TAGGED_ENTRIES);
        assert!(MAX_K <= MAX_TAGGED_ENTRIES);
    };
    debug_assert!(entries.len() <= MAX_TAGGED_ENTRIES);
    let table_len = (entries.len() * 2).next_power_of_two().max(16);
    let seed = dedup_seed();
    if table_len <= 256 {
        let mut table = [0_u32; 256];
        check_unique_ids_in_table(entries, ids, &mut table[..table_len], seed)
    } else if table_len <= 4096 {
        let mut table = [0_u32; 4096];
        check_unique_ids_in_table(entries, ids, &mut table[..table_len], seed)
    } else {
        let mut table = vec![0_u32; table_len];
        check_unique_ids_in_table(entries, ids, &mut table, seed)
    }
}

/// Linear-probing pass over a power-of-two table where `0` is empty and
/// non-zero entries pack `(15-bit hash tag << 17) | (idx + 1)`.
fn check_unique_ids_in_table(
    entries: &[Pending],
    ids: &[u8],
    table: &mut [u32],
    seed: u64,
) -> Result<()> {
    const IDX_MASK: u32 = 0x0001_FFFF;
    const TAG_SHIFT: u32 = 17;
    debug_assert!(table.len().is_power_of_two());
    let mask = table.len() - 1;
    for (idx, pending) in entries.iter().enumerate() {
        let id = &ids[pending.id()];
        let hash = hash_record_id(id, seed);
        let tag = ((hash >> 32) as u32) << TAG_SHIFT;
        let packed = tag | ((idx as u32) + 1);
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = table[pos];
            if slot == 0 {
                table[pos] = packed;
                break;
            }
            if (slot & !IDX_MASK) == tag {
                let existing = (slot & IDX_MASK) as usize - 1;
                if &ids[entries[existing].id()] == id {
                    return Err(Error::new(ErrorKind::Corruption));
                }
            }
            pos = (pos + 1) & mask;
        }
    }
    Ok(())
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

    /// Provenance for candidates admitted outside a traversal.
    fn test_leaf() -> LeafRef {
        LeafRef {
            tree: 0,
            partition: PartitionKey::new(1).unwrap(),
            epoch: 0,
        }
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
                    pool.admit(entries.record_id(i), exact(distance), test_leaf());
                }
                drop(entries);
                assert!(weak.upgrade().is_none(), "candidates never pin leaf bodies");
            }
            expected.sort_by(|a, b| a.0.total_cmp(&b.0));
            expected.truncate(rank);
            expected.sort_by(|a, b| a.1.cmp(&b.1));
            let (actual, truncated) = pool.select().unwrap();
            assert!(!truncated);
            let actual: Vec<_> = actual
                .iter()
                .map(|c| Bytes::copy_from_slice(c.record_id()))
                .collect();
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
        pool.admit(entries.record_id(0), exact(1.0), test_leaf());
        pool.admit(entries.record_id(1), exact(2.0), test_leaf());
        let maybe = DistanceBounds {
            optimistic: 1.5,
            pessimistic: 9.0,
        };
        pool.admit(entries.record_id(2), maybe, test_leaf());
        let never = DistanceBounds {
            optimistic: 2.5,
            pessimistic: 3.0,
        };
        pool.admit(entries.record_id(3), never, test_leaf());
        let unscreenable = DistanceBounds {
            optimistic: f64::NEG_INFINITY,
            pessimistic: f64::INFINITY,
        };
        pool.admit(entries.record_id(4), unscreenable, test_leaf());
        let (selected, truncated) = pool.select().unwrap();
        assert!(!truncated);
        // `select` orders by optimistic bound: -inf, 1.0, 1.5, 2.0.
        let ids: Vec<_> = selected.iter().map(|c| c.record_id()).collect();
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
            pool.admit(&id.to_be_bytes(), unbounded(optimistic), test_leaf());
            assert!(pool.len() < cap + cap.div_ceil(4));
        }
        let (selected, truncated) = pool.select().unwrap();
        assert!(truncated);
        assert_eq!(selected.len(), cap);
        assert!(selected.iter().all(|c| c.optimistic() <= cap as f64));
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
            pool.admit(&id_of(n), unbounded(optimistic), test_leaf());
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
        pool.admit(entries.record_id(0), exact(1.0), test_leaf());
        pool.admit(entries.record_id(0), exact(2.0), test_leaf());
        assert_eq!(
            pool.select().err().map(|e| e.kind()),
            Some(ErrorKind::Corruption)
        );
    }

    #[test]
    fn duplicate_detection_covers_all_id_lengths_and_hash_table_tiers() {
        let unbounded = |optimistic: f64| DistanceBounds {
            optimistic,
            pessimistic: f64::INFINITY,
        };
        // Exercise small stack (<=256), medium stack (<=4096), and heap (>4096)
        // hash tables across 4-byte, 8-byte, and variable-length IDs.
        for (rank, count) in [(8, 80_u64), (120, 1_500_u64), (200, 2_500_u64)] {
            for mode in 0..3_u8 {
                let make_id = |n: u64| -> Vec<u8> {
                    match mode {
                        0 => (n as u32).to_be_bytes().to_vec(),
                        1 => n.to_be_bytes().to_vec(),
                        _ => format!("rec-{n:08x}-suffix").into_bytes(),
                    }
                };
                let mut unique = GlobalCandidatePool::new(rank, 768).unwrap();
                for n in 0..count {
                    unique.admit(&make_id(n), unbounded(n as f64), test_leaf());
                }
                let (selected, truncated) = unique.select().unwrap();
                assert!(!truncated);
                assert_eq!(selected.len(), count as usize);

                let mut dup = GlobalCandidatePool::new(rank, 768).unwrap();
                for n in 0..count {
                    dup.admit(&make_id(n), unbounded(n as f64), test_leaf());
                }
                dup.admit(&make_id(count / 2), unbounded(0.5), test_leaf());
                assert_eq!(
                    dup.select().err().map(|e| e.kind()),
                    Some(ErrorKind::Corruption)
                );
            }
        }
    }

    #[test]
    fn compaction_preserves_leaf_provenance_across_multiple_leaves() {
        let rank = 1;
        let cap = certified_candidate_cap(rank, 768);
        let mut pool = GlobalCandidatePool::new(rank, 768).unwrap();
        let unbounded = |optimistic: f64| DistanceBounds {
            optimistic,
            pessimistic: f64::INFINITY,
        };
        let leaf_of = |n: u32| LeafRef {
            tree: n % 3,
            partition: PartitionKey::new(u64::from(n % 17) + 1).unwrap(),
            epoch: u64::from(n % 5),
        };
        let total = (5 * cap) as u32;
        for n in 0..total {
            let optimistic = f64::from((n * 7919) % total);
            pool.admit(&n.to_be_bytes(), unbounded(optimistic), leaf_of(n));
        }
        let (selected, truncated) = pool.select().unwrap();
        assert!(truncated);
        assert_eq!(selected.len(), cap);
        for candidate in selected.iter() {
            let n = u32::from_be_bytes(candidate.record_id().try_into().unwrap());
            assert_eq!(candidate.leaf_ref(), leaf_of(n));
        }
    }

    #[test]
    fn untrimmed_pool_with_infinite_threshold_is_not_truncated() {
        let empty = GlobalCandidatePool::new(16, 768).unwrap();
        let (selected, truncated) = empty.select().unwrap();
        assert!(selected.is_empty());
        assert!(!truncated);

        let mut pool = GlobalCandidatePool::new(16, 768).unwrap();
        for id in 0_u32..5 {
            pool.admit(&id.to_be_bytes(), exact(f64::from(id)), test_leaf());
        }
        let (selected, truncated) = pool.select().unwrap();
        assert_eq!(selected.len(), 5);
        assert!(!truncated);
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
            .push_leaf(&entries, &query, None, test_leaf(), &mut coop, &check)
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
            pool.push_leaf(&entries, &query, mask, test_leaf(), &mut coop, &|| Ok(()))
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
                .map(|c| u32::from_be_bytes(c.record_id().try_into().unwrap()))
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
                        .push_leaf(leaf, &query, Some(&bitmap), test_leaf(), &mut coop, &|| {
                            Ok(())
                        })
                        .await
                        .unwrap();
                    let probe = query.probe(leaf.center().i8_ref());
                    let mut bounds = BlockBounds::default();
                    for &row in &rows {
                        query.block_bounds(probe, leaf.codes().block(row / BLOCK), &mut bounds);
                        reference.admit(leaf.record_id(row), bounds.lane(row % BLOCK), test_leaf());
                    }
                }
                let summary = |pool: GlobalCandidatePool| {
                    let (selected, truncated) = pool.select().unwrap();
                    let selected: Vec<_> = selected
                        .iter()
                        .map(|c| (c.record_id().to_vec(), c.optimistic().to_bits()))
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

    #[test]
    fn compact_shrinks_id_arena_capacity_to_survivor_bytes() {
        let mut pool = GlobalCandidatePool::new(2, 2).expect("valid pool");
        // Admit many large-ID candidates with decreasing bounds so only the
        // last two survive trimming and peak capacity far exceeds survivors.
        let mut id_buf = [b'x'; 256];
        for i in 0..64_u32 {
            id_buf[..4].copy_from_slice(&i.to_be_bytes());
            let d = 100.0 - f64::from(i);
            pool.admit(
                &id_buf,
                DistanceBounds {
                    optimistic: d,
                    pessimistic: d,
                },
                test_leaf(),
            );
        }
        let peak_cap = pool.ids.capacity();
        assert!(peak_cap >= 1024);

        pool.compact();
        assert_eq!(pool.candidates.len(), 2);
        assert_eq!(pool.ids.len(), 512);
        assert!(
            pool.ids.capacity() < peak_cap,
            "compacted arena must drop peak capacity (got {}, peak {})",
            pool.ids.capacity(),
            peak_cap
        );
    }
}
