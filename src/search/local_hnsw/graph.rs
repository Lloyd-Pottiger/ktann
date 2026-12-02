//! Pure-Rust flat-CSR partition-local HNSW graph engine.
//!
//! Stores immutable topology in contiguous flat boxed slices with zero per-node
//! heap allocations, zero locks/mutexes, zero `unsafe`, and direct flat-slice
//! cloning. Layer-0 neighbor lists pack up to `2 * M <= 32` `u16` ordinals
//! (at most 64 bytes — one cache line) in strictly ascending ordinal order for
//! canonical serialization and sequential centroid access.
//!
//! Construction, incremental insertion, physical node retention/refresh, and
//! search all use monomorphized 4-way batched distance evaluation, checked
//! arithmetic, bounded working memory, and cooperative cancellation checkpoints.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::mem::size_of;

use crate::api::{Error, ErrorKind, Result};
use crate::search::numeric::compare_finite;

use super::codec::{
    COMPACT_HEADER_BYTES, csr_resident_bound, decode_graph, encode_graph, validate_shape,
};

/// Minimum upper-layer connectivity (`M`).
pub(crate) const MIN_CONNECTIVITY: usize = 2;

/// Maximum upper-layer connectivity (`M`), matching `LocalGraphConfig`.
pub(crate) const MAX_CONNECTIVITY: usize = 16;

/// Global level cap; degree-specific hierarchy caps are computed by [`max_level_for_m`].
pub(crate) const MAX_LEVEL_CAP: u32 = 16;

/// Maximum node count supported by the `u16`-ordinal flat-CSR engine (`65,536`
/// ordinals `0..=65_535`, matching `api::MAX_PARTITION_ENTRIES`).
pub(crate) const MAX_ENGINE_NODES: usize = crate::api::MAX_PARTITION_ENTRIES as usize;

/// One canonical child ordinal and its retained finite routing distance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Candidate {
    /// Ordinal in the canonical Child Entry sequence.
    pub(crate) node: u32,
    /// Unmodified finite routing distance; smaller is nearer.
    pub(crate) distance: f64,
}

/// Logical graph work performed during one search, independent of partition visits.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Stats {
    /// Number of centroid distance evaluations performed.
    pub(crate) distances: usize,
    /// Number of graph expansion iterations performed.
    pub(crate) visits: usize,
}

/// Inlined distance evaluation interface supporting scalar and 2..=4 batched scoring.
///
/// Monomorphization allows `MetricKernel`'s 4-way interleaved `f64` kernels to
/// inline directly into HNSW traversal and construction loops.
pub(crate) trait DistanceEval {
    /// Evaluates one finite distance between `a` (node ordinal or query sentinel)
    /// and node ordinal `b`.
    fn distance(&self, a: u32, b: u32) -> f64;

    /// Evaluates `2..=4` finite distances from `a` to `nodes` in order into `out`.
    fn distance_batch(&self, a: u32, nodes: &[u32], out: &mut [f64]) {
        for (&b, dst) in nodes.iter().zip(out) {
            *dst = self.distance(a, b);
        }
    }
}

/// Fixed degree-specific hierarchy envelope: `floor(log_M(65536))`.
///
/// Uses pure integer arithmetic so layer caps stay deterministic across hosts
/// (`M = 16` -> `4`, `M = 12` -> `4`, `M = 8` -> `5`, `M = 4` -> `8`, `M = 2` -> `16`).
#[must_use]
pub(crate) const fn max_level_for_m(m: usize) -> u32 {
    let mut level = 0_u32;
    let mut population = 1_usize << MAX_LEVEL_CAP;
    while population >= m {
        population /= m;
        level += 1;
    }
    level
}

/// Deterministic SplitMix64 geometric level sampler (`P(level >= k) = (1 / M)^k`).
fn sample_level(state: &mut u64, m: usize) -> u8 {
    let m_u64 = m as u64;
    let threshold = u64::MAX / m_u64 + u64::from(u64::MAX % m_u64 == m_u64 - 1);
    let highest = max_level_for_m(m);
    let mut level = 0_u32;
    while level < MAX_LEVEL_CAP {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut word = *state;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^= word >> 31;
        if word >= threshold {
            break;
        }
        level += 1;
    }
    level.min(highest) as u8
}

/// Canonical `(distance, node)` pair ordered by finite distance then ordinal.
#[derive(Clone, Copy, Debug)]
struct RankedCandidate {
    distance: f64,
    node: u32,
}

impl Ord for RankedCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        compare_finite(self.distance, other.distance).then_with(|| self.node.cmp(&other.node))
    }
}

impl PartialOrd for RankedCandidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for RankedCandidate {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for RankedCandidate {}

/// Max-heap wrapper so `BinaryHeap::peek` returns the worst (farthest) candidate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct MaxCandidate(RankedCandidate);

impl Ord for MaxCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

impl PartialOrd for MaxCandidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Min-heap wrapper so `BinaryHeap::peek` returns the best (nearest) candidate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct MinCandidate(RankedCandidate);

impl Ord for MinCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.cmp(&self.0)
    }
}

impl PartialOrd for MinCandidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Conservative worst-case admission bound for a reusable query [`Workspace`].
///
/// Covers the visited bitset (`ceil(n / 64) * 8` bytes), `ef`-sized `top_candidates`,
/// worst-case `next_candidates` growth up to `n` elements (with 2x transient growth),
/// and frame metadata. Actual initial allocation in [`Workspace::new`] is `ef`-sized.
pub(crate) fn workspace_bound(n: usize, m: usize) -> Result<usize> {
    validate_shape(n, m)?;
    let visited = n
        .div_ceil(64)
        .checked_mul(size_of::<u64>())
        .ok_or_else(limit)?;
    let heaps = n
        .max(1)
        .checked_mul(3 * size_of::<RankedCandidate>())
        .ok_or_else(limit)?;
    size_of::<Workspace>()
        .checked_add(visited)
        .and_then(|v| v.checked_add(heaps))
        .and_then(|v| v.checked_add(2048))
        .ok_or_else(limit)
}

/// Worst-case mutable builder storage for `(n, m)` before freezing to CSR.
fn mutable_graph_bound(n: usize, m: usize) -> Result<usize> {
    validate_shape(n, m)?;
    let max_level = max_level_for_m(m) as usize;
    let l0_adj = n
        .checked_mul(2 * m)
        .and_then(|slots| slots.checked_mul(size_of::<u16>()))
        .ok_or_else(limit)?;
    let upper_lists = n.checked_mul(max_level).ok_or_else(limit)?;
    let upper_adj = upper_lists
        .checked_mul(m)
        .and_then(|slots| slots.checked_mul(size_of::<u16>()))
        .ok_or_else(limit)?;
    let upper_base = n.checked_mul(size_of::<u32>()).ok_or_else(limit)?;
    // levels (n) + l0_deg (n) + l0_adj + upper_base + upper_deg (upper_lists) + upper_adj
    n.checked_mul(2)
        .and_then(|v| v.checked_add(l0_adj))
        .and_then(|v| v.checked_add(upper_base))
        .and_then(|v| v.checked_add(upper_lists))
        .and_then(|v| v.checked_add(upper_adj))
        .and_then(|v| v.checked_add(1024))
        .ok_or_else(limit)
}

/// Conservative peak working-memory bound for building, inserting into, or
/// retaining a flat-CSR graph, excluding caller-owned centroid projections.
pub(crate) fn build_bound(n: usize, m: usize) -> Result<usize> {
    validate_shape(n, m)?;
    let mutable = mutable_graph_bound(n, m)?;
    let csr = csr_resident_bound(n, m)?;
    let scratch = workspace_bound(n, m)?;
    let aux = n.checked_mul(8).ok_or_else(limit)?;
    mutable
        .checked_add(mutable.max(csr))
        .and_then(|v| v.checked_add(scratch))
        .and_then(|v| v.checked_add(aux))
        .and_then(|v| v.checked_add(16_384))
        .ok_or_else(limit)
}

/// Exact 3-phase working-memory admission bound for [`Graph::retain`].
///
/// Accounts for the maximum simultaneous resident state across:
/// - Phase 1 (compacting `self` into `MutableGraph`): `old_bytes + old_to_new + affected`,
/// - Phase 2 (repair + refresh with `BuildScratch`): `ws_bound + queue + affected`,
/// - Phase 3 (`MutableGraph::freeze` after dropping scratch/affected): `csr_resident_bound`.
pub(super) fn retain_bound(old_n: usize, old_bytes: usize, n: usize, m: usize) -> Result<usize> {
    let ws_bound = workspace_bound(n, m)?;
    let phase1 = old_bytes
        .checked_add(old_n.checked_mul(size_of::<u32>()).ok_or_else(limit)?)
        .and_then(|v| v.checked_add(n))
        .ok_or_else(limit)?;
    let phase2 = ws_bound
        .checked_add(n.checked_mul(size_of::<u16>()).ok_or_else(limit)?)
        .and_then(|v| v.checked_add(n))
        .ok_or_else(limit)?;
    let phase3 = csr_resident_bound(n, m)?;
    mutable_graph_bound(n, m)?
        .checked_add(phase1.max(phase2).max(phase3))
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(limit)
}

/// Exclusive, reusable query scratch sized to `(n, ef)` rather than reserving
/// `n`-sized candidate queues upfront.
#[derive(Debug)]
pub(crate) struct Workspace {
    visited: Vec<u64>,
    top_candidates: BinaryHeap<MaxCandidate>,
    next_candidates: BinaryHeap<MinCandidate>,
    max_nodes: usize,
    limit_bytes: usize,
}

impl Workspace {
    /// Allocates bounded scratch for graphs up to `n` nodes with initial
    /// candidate queues sized to `ef` (`min(ef, n).max(1)`).
    pub(crate) fn new(n: usize, ef: usize, budget: usize) -> Result<Self> {
        if n > MAX_ENGINE_NODES || ef == 0 {
            return Err(Error::invalid_argument());
        }
        let word_count = n.div_ceil(64);
        let initial_cap = ef.min(n).max(1);
        let initial_bytes = size_of::<Self>()
            .checked_add(word_count.checked_mul(size_of::<u64>()).ok_or_else(limit)?)
            .and_then(|v| {
                v.checked_add(
                    initial_cap
                        .checked_mul(2 * size_of::<RankedCandidate>())
                        .ok_or_else(limit)
                        .ok()?,
                )
            })
            .ok_or_else(limit)?;
        if initial_bytes > budget {
            return Err(limit());
        }
        let mut visited = Vec::new();
        visited.try_reserve_exact(word_count).map_err(|_| limit())?;
        visited.resize(word_count, 0);

        let mut top_candidates = BinaryHeap::new();
        top_candidates
            .try_reserve_exact(initial_cap)
            .map_err(|_| limit())?;

        let mut next_candidates = BinaryHeap::new();
        next_candidates
            .try_reserve_exact(initial_cap)
            .map_err(|_| limit())?;

        let ws = Self {
            visited,
            top_candidates,
            next_candidates,
            max_nodes: n,
            limit_bytes: budget,
        };
        if ws.allocated_bytes() > budget {
            return Err(limit());
        }
        Ok(ws)
    }

    /// Returns exact accounted heap and struct bytes currently held by this workspace.
    #[must_use]
    pub(crate) fn allocated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.visited.capacity() * size_of::<u64>()
            + (self.top_candidates.capacity() + self.next_candidates.capacity())
                * size_of::<RankedCandidate>()
    }

    /// Maximum graph node count covered by the allocated visited bitset.
    #[must_use]
    pub(crate) const fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    /// Raw allocation identity of the visited bitset for zero-reallocation reuse assertions.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn visited_ptr(&self) -> usize {
        self.visited.as_ptr() as usize
    }

    /// Updates the ceiling enforced during lazy frontier growth and validates
    /// current capacity fits within `budget`.
    pub(crate) fn set_limit(&mut self, budget: usize) -> Result<()> {
        if self.allocated_bytes() > budget {
            return Err(limit());
        }
        self.limit_bytes = budget;
        Ok(())
    }

    /// Ensures `top_candidates` can hold `ef` entries within `self.limit_bytes`.
    fn ensure_ef(&mut self, ef: usize) -> Result<()> {
        let needed = ef.min(self.max_nodes).max(1);
        if self.top_candidates.capacity() < needed {
            let extra = needed - self.top_candidates.capacity();
            let projected = self
                .allocated_bytes()
                .checked_add(
                    extra
                        .checked_mul(size_of::<RankedCandidate>())
                        .ok_or_else(limit)?,
                )
                .ok_or_else(limit)?;
            if projected > self.limit_bytes {
                return Err(limit());
            }
            self.top_candidates
                .try_reserve_exact(needed - self.top_candidates.len())
                .map_err(|_| limit())?;
            if self.allocated_bytes() > self.limit_bytes {
                return Err(limit());
            }
        }
        Ok(())
    }

    #[inline]
    fn clear_for_search(&mut self, n: usize) {
        let words = n.div_ceil(64);
        self.visited[..words].fill(0);
        self.top_candidates.clear();
        self.next_candidates.clear();
    }

    #[inline]
    fn mark_visited(&mut self, node: u16) -> bool {
        let idx = usize::from(node);
        let word = idx / 64;
        let mask = 1_u64 << (idx % 64);
        let was_visited = (self.visited[word] & mask) != 0;
        self.visited[word] |= mask;
        was_visited
    }

    #[inline]
    fn push_next(&mut self, cand: RankedCandidate) -> Result<()> {
        if self.next_candidates.len() == self.next_candidates.capacity() {
            let current_cap = self.next_candidates.capacity();
            let remaining_bytes = self.limit_bytes.saturating_sub(self.allocated_bytes());
            let max_extra = remaining_bytes / size_of::<RankedCandidate>();
            if max_extra == 0 {
                return Err(limit());
            }
            let desired_cap = current_cap
                .saturating_mul(2)
                .max(16)
                .min(self.max_nodes.max(1));
            let target_cap = desired_cap.min(current_cap.saturating_add(max_extra));
            if target_cap <= current_cap {
                return Err(limit());
            }
            self.next_candidates
                .try_reserve_exact(target_cap - self.next_candidates.len())
                .map_err(|_| limit())?;
            if self.allocated_bytes() > self.limit_bytes {
                return Err(limit());
            }
        }
        self.next_candidates.push(MinCandidate(cand));
        Ok(())
    }

    #[inline]
    fn push_top(&mut self, cand: RankedCandidate, ef: usize) {
        if self.top_candidates.len() < ef {
            self.top_candidates.push(MaxCandidate(cand));
        } else if let Some(mut worst) = self.top_candidates.peek_mut()
            && cand < worst.0
        {
            *worst = MaxCandidate(cand);
        }
    }
}

/// Immutable flat-CSR partition-local HNSW topology.
///
/// Centroid projections stay with KTANN (`InternalBody`); this type stores only
/// levels, entry point, and packed strictly-ascending `u16` adjacency slices.
/// Automatically `Send + Sync` with zero `unsafe` and zero runtime locks.
#[derive(Clone, Debug)]
pub(crate) struct Graph {
    n: usize,
    m: usize,
    max_level: u8,
    entry: u16,
    levels: Box<[u8]>,
    l0_offsets: Box<[u32]>,
    l0_edges: Box<[u16]>,
    upper_node_base: Box<[u32]>,
    upper_offsets: Box<[u32]>,
    upper_edges: Box<[u16]>,
    peak_bytes: usize,
}

impl Graph {
    /// Constructs an empty graph with connectivity `m`.
    pub(super) fn empty(m: usize) -> Self {
        Self {
            n: 0,
            m,
            max_level: 0,
            entry: 0,
            levels: Box::new([]),
            l0_offsets: Box::new([]),
            l0_edges: Box::new([]),
            upper_node_base: Box::new([]),
            upper_offsets: Box::new([]),
            upper_edges: Box::new([]),
            peak_bytes: size_of::<Self>(),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor assembling validated flat-CSR boxed slices"
    )]
    pub(super) fn from_csr_parts(
        n: usize,
        m: usize,
        max_level: u8,
        entry: u16,
        levels: Box<[u8]>,
        l0_offsets: Box<[u32]>,
        l0_edges: Box<[u16]>,
        upper_node_base: Box<[u32]>,
        upper_offsets: Box<[u32]>,
        upper_edges: Box<[u16]>,
        peak_bytes: usize,
    ) -> Self {
        Self {
            n,
            m,
            max_level,
            entry,
            levels,
            l0_offsets,
            l0_edges,
            upper_node_base,
            upper_offsets,
            upper_edges,
            peak_bytes,
        }
    }

    pub(super) fn set_peak_bytes(&mut self, peak_bytes: usize) {
        self.peak_bytes = peak_bytes;
    }

    /// Number of nodes in this topology.
    #[inline]
    pub(crate) const fn node_count(&self) -> usize {
        self.n
    }

    /// Configured upper-layer connectivity `M`.
    #[inline]
    pub(crate) const fn connectivity(&self) -> usize {
        self.m
    }

    /// Highest populated layer (`0` for empty or single-layer graphs).
    #[inline]
    pub(super) const fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Canonical entry node ordinal (`0` when `n == 0`).
    #[inline]
    pub(super) const fn entry(&self) -> u16 {
        self.entry
    }

    /// Per-node level table (`len == n`).
    #[inline]
    pub(super) fn levels(&self) -> &[u8] {
        &self.levels
    }

    /// Layer-0 strictly ascending neighbor slice for `node`.
    #[inline]
    pub(super) fn neighbors_l0(&self, node: usize) -> &[u16] {
        let start = self.l0_offsets[node] as usize;
        let end = self.l0_offsets[node + 1] as usize;
        &self.l0_edges[start..end]
    }

    /// Upper-layer (`layer >= 1`) strictly ascending neighbor slice for `node`.
    #[inline]
    pub(super) fn neighbors_upper(&self, node: usize, layer: usize) -> &[u16] {
        debug_assert!(layer >= 1 && layer <= usize::from(self.levels[node]));
        let base = self.upper_node_base[node] as usize + (layer - 1);
        let start = self.upper_offsets[base] as usize;
        let end = self.upper_offsets[base + 1] as usize;
        &self.upper_edges[start..end]
    }

    /// Exact compact little-endian encoded byte length of this graph.
    #[must_use]
    pub(crate) fn encoded_len(&self) -> usize {
        if self.n == 0 {
            return COMPACT_HEADER_BYTES;
        }
        let upper_list_count = self.upper_offsets.len().saturating_sub(1);
        COMPACT_HEADER_BYTES
            + self.n // levels
            + self.n // l0 degrees
            + upper_list_count // upper degrees
            + (self.l0_edges.len() + self.upper_edges.len()) * size_of::<u16>()
    }

    /// Exact resident memory footprint of this flat-CSR topology.
    #[must_use]
    pub(crate) fn resident_bytes(&self) -> usize {
        size_of::<Self>()
            + self.levels.len() * size_of::<u8>()
            + self.l0_offsets.len() * size_of::<u32>()
            + self.l0_edges.len() * size_of::<u16>()
            + self.upper_node_base.len() * size_of::<u32>()
            + self.upper_offsets.len() * size_of::<u32>()
            + self.upper_edges.len() * size_of::<u16>()
    }

    /// Peak working bytes recorded during construction, update, or decode.
    #[must_use]
    pub(crate) const fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Serializes into the canonical compact little-endian wire format.
    pub(crate) fn encode(&self, budget: usize, check: &dyn Fn() -> Result<()>) -> Result<Vec<u8>> {
        encode_graph(self, budget, check)
    }

    /// Validates and decodes a canonical compact little-endian stream directly
    /// into exact flat-CSR slices.
    pub(crate) fn decode(
        bytes: &[u8],
        n: usize,
        m: usize,
        budget: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        decode_graph(bytes, n, m, budget, check)
    }

    /// Direct flat-slice clone under `budget`, without serialize->deserialize.
    pub(crate) fn try_clone(&self, budget: usize, check: &dyn Fn() -> Result<()>) -> Result<Self> {
        check()?;
        let needed = self.resident_bytes();
        if needed > budget {
            return Err(limit());
        }
        let levels = clone_slice(&self.levels, check)?;
        let l0_offsets = clone_slice(&self.l0_offsets, check)?;
        let l0_edges = clone_slice(&self.l0_edges, check)?;
        let upper_node_base = clone_slice(&self.upper_node_base, check)?;
        let upper_offsets = clone_slice(&self.upper_offsets, check)?;
        let upper_edges = clone_slice(&self.upper_edges, check)?;
        check()?;
        Ok(Self {
            n: self.n,
            m: self.m,
            max_level: self.max_level,
            entry: self.entry,
            levels,
            l0_offsets,
            l0_edges,
            upper_node_base,
            upper_offsets,
            upper_edges,
            peak_bytes: needed,
        })
    }

    /// Builds a deterministic flat-CSR HNSW graph in ordinal order `0..n`.
    pub(crate) fn build<D: DistanceEval>(
        n: usize,
        m: usize,
        ef: usize,
        seed: u64,
        budget: usize,
        distance: &D,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        validate_shape(n, m)?;
        if ef < m {
            return Err(Error::invalid_argument());
        }
        if build_bound(n, m)? > budget {
            return Err(limit());
        }
        check()?;
        if n == 0 {
            return Ok(Self::empty(m));
        }

        let mut rng = seed;
        let mut levels = reserved_vec::<u8>(n)?;
        for idx in 0..n {
            if idx % 256 == 0 {
                check()?;
            }
            levels.push(sample_level(&mut rng, m));
        }

        let mut mg = MutableGraph::new(n, m, levels)?;
        let mut scratch = BuildScratch::new(n, ef.min(n), m)?;
        let mut calls = 0_usize;

        mg.entry = 0;
        mg.max_level = mg.levels[0];

        for node in 1..n {
            check()?;
            insert_node(
                &mut mg,
                &mut scratch,
                node,
                ef.min(node),
                distance,
                &mut calls,
                check,
            )?;
        }

        repair_reachability(&mut mg, &mut scratch, check)?;
        let peak = mg.allocated_bytes() + scratch.allocated_bytes();
        drop(scratch);
        let csr = mg.freeze(peak, check)?;
        Ok(csr)
    }

    /// Consumes a private graph, appends new slots `old_n..mapping.len()`,
    /// remaps all ordinals according to `mapping`, repairs reachability, and
    /// freezes into canonical flat-CSR order.
    pub(crate) fn insert<D: DistanceEval>(
        self,
        mapping: &[u32],
        ef: usize,
        seed: u64,
        budget: usize,
        distance: &D,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let n = mapping.len();
        validate_shape(n, self.m)?;
        if n < self.n || n == 0 || ef < self.m {
            return Err(Error::invalid_argument());
        }
        if build_bound(n, self.m)? > budget {
            return Err(limit());
        }
        check()?;

        // Verify `mapping` is a bijection on `0..n`.
        let mut seen = reserved_vec::<bool>(n)?;
        seen.resize(n, false);
        let mut is_identity = true;
        for (slot, &target) in mapping.iter().enumerate() {
            if slot % 256 == 0 {
                check()?;
            }
            let target_idx = target as usize;
            if target_idx >= n || std::mem::replace(&mut seen[target_idx], true) {
                return Err(Error::invalid_argument());
            }
            if target_idx != slot {
                is_identity = false;
            }
        }
        drop(seen);

        let old_n = self.n;
        let m = self.m;
        let mut levels = reserved_vec::<u8>(n)?;
        levels.extend_from_slice(&self.levels);
        let mut rng = seed;
        for idx in old_n..n {
            if idx % 256 == 0 {
                check()?;
            }
            levels.push(sample_level(&mut rng, m));
        }

        let old_bytes = self.resident_bytes();
        let mut mg = MutableGraph::from_csr_extended(&self, levels, check)?;
        let mut peak = old_bytes + mg.allocated_bytes();
        drop(self);

        let mut scratch = BuildScratch::new(n, ef.min(n), m)?;
        peak = peak.max(mg.allocated_bytes() + scratch.allocated_bytes());
        let mut calls = 0_usize;

        let start = if old_n == 0 {
            mg.entry = 0;
            mg.max_level = mg.levels[0];
            1
        } else {
            old_n
        };
        for node in start..n {
            check()?;
            insert_node(
                &mut mg,
                &mut scratch,
                node,
                ef.min(node),
                distance,
                &mut calls,
                check,
            )?;
        }

        if !is_identity {
            let remapped = mg.remap(mapping, check)?;
            peak = peak
                .max(mg.allocated_bytes() + remapped.allocated_bytes() + scratch.allocated_bytes());
            mg = remapped;
        }

        repair_reachability(&mut mg, &mut scratch, check)?;
        peak = peak.max(mg.allocated_bytes() + scratch.allocated_bytes());
        drop(scratch);
        mg.freeze(peak, check)
    }

    /// Physically removes all nodes outside strictly increasing `survivors`,
    /// compacts ordinals, repairs reachability, refreshes neighborhoods incident
    /// to removed nodes, and freezes into canonical flat-CSR order.
    pub(crate) fn retain<D: DistanceEval>(
        self,
        survivors: &[u32],
        ef: usize,
        budget: usize,
        distance: &D,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let n = survivors.len();
        if n == 0 || n > self.n || ef < self.m {
            return Err(Error::invalid_argument());
        }
        let mut prev: Option<u32> = None;
        for (idx, &slot) in survivors.iter().enumerate() {
            if idx % 256 == 0 {
                check()?;
            }
            if (slot as usize) >= self.n || prev.is_some_and(|p| slot <= p) {
                return Err(Error::invalid_argument());
            }
            prev = Some(slot);
        }
        let old_n = self.n;
        let m = self.m;
        let old_bytes = self.resident_bytes();
        let required = retain_bound(old_n, old_bytes, n, m)?;
        if required > budget {
            return Err(limit());
        }
        check()?;

        let mut old_to_new = reserved_vec::<u32>(old_n)?;
        old_to_new.resize(old_n, u32::MAX);
        let mut new_levels = reserved_vec::<u8>(n)?;
        let mut highest_level = 0_u8;
        let mut entry = 0_u16;
        let mut has_entry = false;
        for (new_idx, &old_slot) in survivors.iter().enumerate() {
            if new_idx % 256 == 0 {
                check()?;
            }
            old_to_new[old_slot as usize] = new_idx as u32;
            let level = self.levels[old_slot as usize];
            new_levels.push(level);
            if !has_entry || level > highest_level {
                highest_level = level;
                entry = new_idx as u16;
                has_entry = true;
            }
        }

        let mut affected = reserved_vec::<bool>(n)?;
        affected.resize(n, false);
        let mut mg = MutableGraph::new(n, m, new_levels)?;
        mg.max_level = highest_level;
        mg.entry = entry;

        for old in 0..old_n {
            if old % 64 == 0 {
                check()?;
            }
            let mapped = old_to_new[old];
            let node_level = usize::from(self.levels[old]);
            if mapped == u32::MAX {
                for &nb in self.neighbors_l0(old) {
                    let nb_new = old_to_new[usize::from(nb)];
                    if nb_new != u32::MAX {
                        affected[nb_new as usize] = true;
                    }
                }
                for layer in 1..=node_level {
                    for &nb in self.neighbors_upper(old, layer) {
                        let nb_new = old_to_new[usize::from(nb)];
                        if nb_new != u32::MAX {
                            affected[nb_new as usize] = true;
                        }
                    }
                }
                continue;
            }
            let target = mapped as usize;
            {
                let mut deg = 0_usize;
                let adj = mg.l0_slice_mut(target);
                for &nb in self.neighbors_l0(old) {
                    let nb_new = old_to_new[usize::from(nb)];
                    if nb_new == u32::MAX {
                        affected[target] = true;
                    } else {
                        adj[deg] = nb_new as u16;
                        deg += 1;
                    }
                }
                mg.l0_deg[target] = deg as u8;
            }
            for layer in 1..=node_level {
                let mut deg = 0_usize;
                let adj = mg.upper_slice_mut(target, layer);
                for &nb in self.neighbors_upper(old, layer) {
                    let nb_new = old_to_new[usize::from(nb)];
                    if nb_new == u32::MAX {
                        affected[target] = true;
                    } else {
                        adj[deg] = nb_new as u16;
                        deg += 1;
                    }
                }
                mg.set_upper_deg(target, layer, deg as u8);
            }
        }

        let mut peak = old_bytes + mg.allocated_bytes() + old_n * size_of::<u32>() + n;
        drop(old_to_new);
        drop(self);

        let mut scratch = BuildScratch::new(n, ef.min(n), m)?;
        peak = peak.max(mg.allocated_bytes() + scratch.allocated_bytes() + n);

        repair_reachability(&mut mg, &mut scratch, check)?;

        if n > 1 {
            let mut calls = 0_usize;
            let eff_ef = ef.min(n - 1);
            for (slot, &is_affected) in affected.iter().enumerate() {
                check()?;
                if !is_affected {
                    continue;
                }
                refresh_node(
                    &mut mg,
                    &mut scratch,
                    slot,
                    eff_ef,
                    distance,
                    &mut calls,
                    check,
                )?;
            }
            repair_reachability(&mut mg, &mut scratch, check)?;
        }

        peak = peak.max(mg.allocated_bytes() + scratch.allocated_bytes() + n);
        drop(scratch);
        drop(affected);
        mg.freeze(peak, check)
    }

    /// Searches for `output.len()` nearest nodes using caller-owned `scratch`.
    ///
    /// `self.n as u32` is passed as the query sentinel to `distance`; the second
    /// argument is always a valid node ordinal in `0..self.n`. Output entries
    /// are returned in strictly ascending `(distance, node)` order.
    pub(crate) fn search<D: DistanceEval>(
        &self,
        ef: usize,
        distance: &D,
        check: &dyn Fn() -> Result<()>,
        scratch: &mut Workspace,
        output: &mut [Candidate],
    ) -> Result<Stats> {
        check()?;
        if ef == 0 || output.len() > self.n || scratch.max_nodes < self.n {
            return Err(Error::invalid_argument());
        }
        if output.is_empty() {
            return Ok(Stats::default());
        }
        let query = self.n as u32;
        if output.len() == self.n {
            let mut calls = 0_usize;
            let mut idx = 0_usize;
            while idx < self.n {
                let chunk = (self.n - idx).min(4);
                if chunk >= 2 {
                    let mut nodes = [0_u32; 4];
                    let mut dists = [0.0_f64; 4];
                    for (lane, slot) in nodes.iter_mut().enumerate().take(chunk) {
                        *slot = (idx + lane) as u32;
                    }
                    eval_batch(
                        distance,
                        query,
                        &nodes[..chunk],
                        &mut dists[..chunk],
                        &mut calls,
                        check,
                    )?;
                    for lane in 0..chunk {
                        output[idx + lane] = Candidate {
                            node: nodes[lane],
                            distance: dists[lane],
                        };
                    }
                    idx += chunk;
                } else {
                    let d = eval_one(distance, query, idx as u32, &mut calls, check)?;
                    output[idx] = Candidate {
                        node: idx as u32,
                        distance: d,
                    };
                    idx += 1;
                }
            }
            check()?;
            output.sort_unstable_by(|a, b| {
                compare_finite(a.distance, b.distance).then_with(|| a.node.cmp(&b.node))
            });
            check()?;
            return Ok(Stats {
                distances: calls,
                visits: 0,
            });
        }

        let effective_ef = ef.max(output.len()).min(self.n);
        scratch.ensure_ef(effective_ef)?;

        let mut distances = 0_usize;
        let mut visits = 0_usize;

        // Greedy descent across upper layers `max_level..=1`.
        let mut current = self.entry;
        let mut current_dist =
            eval_one(distance, query, u32::from(current), &mut distances, check)?;
        for layer in (1..=usize::from(self.max_level)).rev() {
            loop {
                let mut changed = false;
                let neighbors = self.neighbors_upper(usize::from(current), layer);
                let mut offset = 0_usize;
                while offset < neighbors.len() {
                    let chunk = (neighbors.len() - offset).min(4);
                    if chunk >= 2 {
                        let mut nodes = [0_u32; 4];
                        let mut dists = [0.0_f64; 4];
                        for lane in 0..chunk {
                            nodes[lane] = u32::from(neighbors[offset + lane]);
                        }
                        eval_batch(
                            distance,
                            query,
                            &nodes[..chunk],
                            &mut dists[..chunk],
                            &mut distances,
                            check,
                        )?;
                        for lane in 0..chunk {
                            let d = dists[lane];
                            let nb = neighbors[offset + lane];
                            if d < current_dist || (d == current_dist && nb < current) {
                                current_dist = d;
                                current = nb;
                                changed = true;
                            }
                        }
                        offset += chunk;
                    } else {
                        let nb = neighbors[offset];
                        let d = eval_one(distance, query, u32::from(nb), &mut distances, check)?;
                        if d < current_dist || (d == current_dist && nb < current) {
                            current_dist = d;
                            current = nb;
                            changed = true;
                        }
                        offset += 1;
                    }
                }
                visits += 1;
                if !changed {
                    break;
                }
            }
        }

        // Layer-0 beam search with 4-way batched unvisited neighbor scoring.
        scratch.clear_for_search(self.n);
        scratch.mark_visited(current);
        let start = RankedCandidate {
            distance: current_dist,
            node: u32::from(current),
        };
        scratch.push_next(start)?;
        scratch.push_top(start, effective_ef);

        let mut popped = 0_usize;
        while let Some(MinCandidate(candidate)) = scratch.next_candidates.pop() {
            if popped.is_multiple_of(64) {
                check()?;
            }
            popped += 1;
            if scratch.top_candidates.len() >= effective_ef
                && let Some(MaxCandidate(worst)) = scratch.top_candidates.peek()
                && candidate.distance > worst.distance
            {
                break;
            }
            visits += 1;
            let neighbors = self.neighbors_l0(candidate.node as usize);
            let mut batch = [0_u32; 4];
            let mut count = 0_usize;
            for &nb in neighbors {
                if scratch.mark_visited(nb) {
                    continue;
                }
                batch[count] = u32::from(nb);
                count += 1;
                if count == 4 {
                    let mut dists = [0.0_f64; 4];
                    eval_batch(distance, query, &batch, &mut dists, &mut distances, check)?;
                    for lane in 0..4 {
                        let succ = RankedCandidate {
                            distance: dists[lane],
                            node: batch[lane],
                        };
                        let qualify = scratch.top_candidates.len() < effective_ef
                            || scratch
                                .top_candidates
                                .peek()
                                .is_none_or(|MaxCandidate(worst)| succ < *worst);
                        if qualify {
                            scratch.push_next(succ)?;
                            scratch.push_top(succ, effective_ef);
                        }
                    }
                    count = 0;
                }
            }
            if count >= 2 {
                let mut dists = [0.0_f64; 4];
                eval_batch(
                    distance,
                    query,
                    &batch[..count],
                    &mut dists[..count],
                    &mut distances,
                    check,
                )?;
                for lane in 0..count {
                    let succ = RankedCandidate {
                        distance: dists[lane],
                        node: batch[lane],
                    };
                    let qualify = scratch.top_candidates.len() < effective_ef
                        || scratch
                            .top_candidates
                            .peek()
                            .is_none_or(|MaxCandidate(worst)| succ < *worst);
                    if qualify {
                        scratch.push_next(succ)?;
                        scratch.push_top(succ, effective_ef);
                    }
                }
            } else if count == 1 {
                let succ_node = batch[0];
                let d = eval_one(distance, query, succ_node, &mut distances, check)?;
                let succ = RankedCandidate {
                    distance: d,
                    node: succ_node,
                };
                let qualify = scratch.top_candidates.len() < effective_ef
                    || scratch
                        .top_candidates
                        .peek()
                        .is_none_or(|MaxCandidate(worst)| succ < *worst);
                if qualify {
                    scratch.push_next(succ)?;
                    scratch.push_top(succ, effective_ef);
                }
            }
        }

        if scratch.top_candidates.len() < output.len() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        while scratch.top_candidates.len() > output.len() {
            let _ = scratch.top_candidates.pop();
        }
        for (idx, dst) in output.iter_mut().rev().enumerate() {
            if idx % 64 == 0 {
                check()?;
            }
            let Some(MaxCandidate(hit)) = scratch.top_candidates.pop() else {
                return Err(Error::new(ErrorKind::Corruption));
            };
            *dst = Candidate {
                node: hit.node,
                distance: hit.distance,
            };
        }
        check()?;
        Ok(Stats { distances, visits })
    }
}

/// Flat contiguous mutable builder used during `build`, `insert`, and `retain`.
struct MutableGraph {
    n: usize,
    m: usize,
    max_level: u8,
    entry: u16,
    levels: Vec<u8>,
    l0_deg: Vec<u8>,
    l0_adj: Vec<u16>,
    upper_base: Vec<u32>,
    upper_deg: Vec<u8>,
    upper_adj: Vec<u16>,
}

impl MutableGraph {
    fn new(n: usize, m: usize, levels: Vec<u8>) -> Result<Self> {
        let l0_cap = 2 * m;
        let mut l0_deg = reserved_vec::<u8>(n)?;
        l0_deg.resize(n, 0);
        let l0_slots = n.checked_mul(l0_cap).ok_or_else(limit)?;
        let mut l0_adj = reserved_vec::<u16>(l0_slots)?;
        l0_adj.resize(l0_slots, 0);

        let mut total_upper_lists = 0_usize;
        for &l in &levels {
            total_upper_lists = total_upper_lists
                .checked_add(usize::from(l))
                .ok_or_else(limit)?;
        }

        let (upper_base, upper_deg, upper_adj) = if total_upper_lists > 0 {
            let mut base = reserved_vec::<u32>(n)?;
            let mut next_list = 0_u32;
            for &l in &levels {
                if l == 0 {
                    base.push(u32::MAX);
                } else {
                    base.push(next_list);
                    next_list = next_list.checked_add(u32::from(l)).ok_or_else(limit)?;
                }
            }
            let mut deg = reserved_vec::<u8>(total_upper_lists)?;
            deg.resize(total_upper_lists, 0);
            let slots = total_upper_lists.checked_mul(m).ok_or_else(limit)?;
            let mut adj = reserved_vec::<u16>(slots)?;
            adj.resize(slots, 0);
            (base, deg, adj)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            n,
            m,
            max_level: 0,
            entry: 0,
            levels,
            l0_deg,
            l0_adj,
            upper_base,
            upper_deg,
            upper_adj,
        })
    }

    fn from_csr_extended(
        graph: &Graph,
        levels: Vec<u8>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let mut mg = Self::new(levels.len(), graph.m, levels)?;
        mg.max_level = graph.max_level;
        mg.entry = graph.entry;
        for node in 0..graph.n {
            if node % 64 == 0 {
                check()?;
            }
            let l0 = graph.neighbors_l0(node);
            mg.l0_slice_mut(node)[..l0.len()].copy_from_slice(l0);
            mg.l0_deg[node] = l0.len() as u8;
            let node_level = usize::from(graph.levels[node]);
            for layer in 1..=node_level {
                let nb = graph.neighbors_upper(node, layer);
                mg.upper_slice_mut(node, layer)[..nb.len()].copy_from_slice(nb);
                mg.set_upper_deg(node, layer, nb.len() as u8);
            }
        }
        Ok(mg)
    }

    fn allocated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.levels.capacity() * size_of::<u8>()
            + self.l0_deg.capacity() * size_of::<u8>()
            + self.l0_adj.capacity() * size_of::<u16>()
            + self.upper_base.capacity() * size_of::<u32>()
            + self.upper_deg.capacity() * size_of::<u8>()
            + self.upper_adj.capacity() * size_of::<u16>()
    }

    #[inline]
    fn cap_for_layer(&self, layer: usize) -> usize {
        if layer == 0 { 2 * self.m } else { self.m }
    }

    #[inline]
    fn l0_slice_mut(&mut self, node: usize) -> &mut [u16] {
        let cap = 2 * self.m;
        let start = node * cap;
        &mut self.l0_adj[start..start + cap]
    }

    #[inline]
    fn upper_list_index(&self, node: usize, layer: usize) -> usize {
        debug_assert!(layer >= 1 && layer <= usize::from(self.levels[node]));
        self.upper_base[node] as usize + (layer - 1)
    }

    #[inline]
    fn upper_slice_mut(&mut self, node: usize, layer: usize) -> &mut [u16] {
        let idx = self.upper_list_index(node, layer);
        let start = idx * self.m;
        &mut self.upper_adj[start..start + self.m]
    }

    #[inline]
    fn set_upper_deg(&mut self, node: usize, layer: usize, deg: u8) {
        let idx = self.upper_list_index(node, layer);
        self.upper_deg[idx] = deg;
    }

    #[inline]
    fn neighbors(&self, node: usize, layer: usize) -> &[u16] {
        if layer == 0 {
            let start = node * (2 * self.m);
            let deg = usize::from(self.l0_deg[node]);
            &self.l0_adj[start..start + deg]
        } else {
            let idx = self.upper_list_index(node, layer);
            let start = idx * self.m;
            let deg = usize::from(self.upper_deg[idx]);
            &self.upper_adj[start..start + deg]
        }
    }

    #[inline]
    fn set_neighbors(&mut self, node: usize, layer: usize, items: &[RankedCandidate]) {
        let deg = items.len();
        if layer == 0 {
            let dst = self.l0_slice_mut(node);
            for (slot, cand) in dst[..deg].iter_mut().zip(items) {
                *slot = cand.node as u16;
            }
            self.l0_deg[node] = deg as u8;
        } else {
            let dst = self.upper_slice_mut(node, layer);
            for (slot, cand) in dst[..deg].iter_mut().zip(items) {
                *slot = cand.node as u16;
            }
            self.set_upper_deg(node, layer, deg as u8);
        }
    }

    #[inline]
    fn push_neighbor(&mut self, node: usize, layer: usize, target: u16) {
        if layer == 0 {
            let deg = usize::from(self.l0_deg[node]);
            let start = node * (2 * self.m);
            self.l0_adj[start + deg] = target;
            self.l0_deg[node] = (deg + 1) as u8;
        } else {
            let idx = self.upper_list_index(node, layer);
            let deg = usize::from(self.upper_deg[idx]);
            let start = idx * self.m;
            self.upper_adj[start + deg] = target;
            self.upper_deg[idx] = (deg + 1) as u8;
        }
    }

    #[inline]
    fn ensure_l0_successor(&mut self, node: usize, successor: u16) {
        let cap = 2 * self.m;
        let deg = usize::from(self.l0_deg[node]);
        let start = node * cap;
        let active = &mut self.l0_adj[start..start + deg];
        if active.contains(&successor) {
            return;
        }
        if deg == cap {
            // Replace the final active slot deterministically without exceeding
            // `2 * m` so reachability repair never violates the layer-0 cap.
            active[deg - 1] = successor;
        } else {
            self.l0_adj[start + deg] = successor;
            self.l0_deg[node] = (deg + 1) as u8;
        }
    }

    /// Permutes all node ordinals and edge targets according to bijection `mapping`.
    fn remap(&self, mapping: &[u32], check: &dyn Fn() -> Result<()>) -> Result<Self> {
        let mut new_levels = reserved_vec::<u8>(self.n)?;
        new_levels.resize(self.n, 0);
        for (old, &level) in self.levels.iter().enumerate() {
            if old % 256 == 0 {
                check()?;
            }
            new_levels[mapping[old] as usize] = level;
        }
        let mut next = Self::new(self.n, self.m, new_levels)?;
        next.max_level = self.max_level;
        next.entry = mapping[usize::from(self.entry)] as u16;
        for old in 0..self.n {
            if old % 64 == 0 {
                check()?;
            }
            let target = mapping[old] as usize;
            let l0 = self.neighbors(old, 0);
            let dst = next.l0_slice_mut(target);
            for (slot, &nb) in dst[..l0.len()].iter_mut().zip(l0) {
                *slot = mapping[usize::from(nb)] as u16;
            }
            next.l0_deg[target] = l0.len() as u8;
            let node_level = usize::from(self.levels[old]);
            for layer in 1..=node_level {
                let upper = self.neighbors(old, layer);
                let dst = next.upper_slice_mut(target, layer);
                for (slot, &nb) in dst[..upper.len()].iter_mut().zip(upper) {
                    *slot = mapping[usize::from(nb)] as u16;
                }
                next.set_upper_deg(target, layer, upper.len() as u8);
            }
        }
        Ok(next)
    }

    /// Sorts every active neighbor list strictly ascending and packs active
    /// edges into an immutable flat-CSR [`Graph`].
    fn freeze(mut self, prior_peak: usize, check: &dyn Fn() -> Result<()>) -> Result<Graph> {
        let mut total_l0_edges = 0_usize;
        let mut total_upper_edges = 0_usize;
        for node in 0..self.n {
            if node % 64 == 0 {
                check()?;
            }
            let deg0 = usize::from(self.l0_deg[node]);
            let start0 = node * (2 * self.m);
            self.l0_adj[start0..start0 + deg0].sort_unstable();
            total_l0_edges += deg0;

            let node_level = usize::from(self.levels[node]);
            for layer in 1..=node_level {
                let idx = self.upper_list_index(node, layer);
                let deg = usize::from(self.upper_deg[idx]);
                let start = idx * self.m;
                self.upper_adj[start..start + deg].sort_unstable();
                total_upper_edges += deg;
            }
        }

        let mut l0_offsets = reserved_vec::<u32>(self.n + 1)?;
        let mut l0_edges = reserved_vec::<u16>(total_l0_edges)?;
        let has_upper = !self.upper_deg.is_empty();
        let mut upper_node_base = if has_upper {
            reserved_vec::<u32>(self.n)?
        } else {
            Vec::new()
        };
        let mut upper_offsets = if has_upper {
            reserved_vec::<u32>(self.upper_deg.len() + 1)?
        } else {
            Vec::new()
        };
        let mut upper_edges = if has_upper {
            reserved_vec::<u16>(total_upper_edges)?
        } else {
            Vec::new()
        };

        for node in 0..self.n {
            if node % 64 == 0 {
                check()?;
            }
            l0_offsets.push(l0_edges.len() as u32);
            let deg0 = usize::from(self.l0_deg[node]);
            let start0 = node * (2 * self.m);
            l0_edges.extend_from_slice(&self.l0_adj[start0..start0 + deg0]);

            if has_upper {
                let node_level = usize::from(self.levels[node]);
                if node_level == 0 {
                    upper_node_base.push(u32::MAX);
                } else {
                    upper_node_base.push(upper_offsets.len() as u32);
                    for layer in 1..=node_level {
                        upper_offsets.push(upper_edges.len() as u32);
                        let idx = self.upper_list_index(node, layer);
                        let deg = usize::from(self.upper_deg[idx]);
                        let start = idx * self.m;
                        upper_edges.extend_from_slice(&self.upper_adj[start..start + deg]);
                    }
                }
            }
        }
        l0_offsets.push(l0_edges.len() as u32);
        if has_upper {
            upper_offsets.push(upper_edges.len() as u32);
        }

        let mut levels = reserved_vec::<u8>(self.n)?;
        levels.extend_from_slice(&self.levels);
        let mg_bytes = self.allocated_bytes();
        let mut graph = Graph::from_csr_parts(
            self.n,
            self.m,
            if has_upper { self.max_level } else { 0 },
            self.entry,
            levels.into_boxed_slice(),
            l0_offsets.into_boxed_slice(),
            l0_edges.into_boxed_slice(),
            upper_node_base.into_boxed_slice(),
            upper_offsets.into_boxed_slice(),
            upper_edges.into_boxed_slice(),
            0,
        );
        let peak = prior_peak.max(mg_bytes + graph.resident_bytes());
        graph.set_peak_bytes(peak);
        check()?;
        Ok(graph)
    }
}

/// Reusable scratch buffers for `build`, `insert`, `retain`, and reachability repair.
struct BuildScratch {
    max_nodes: usize,
    visited: Vec<u64>,
    next: BinaryHeap<MinCandidate>,
    top: BinaryHeap<MaxCandidate>,
    work: Vec<RankedCandidate>,
    reverse_work: Vec<RankedCandidate>,
    queue: Vec<u16>,
}

impl BuildScratch {
    fn new(n: usize, ef: usize, m: usize) -> Result<Self> {
        let words = n.div_ceil(64);
        let mut visited = reserved_vec::<u64>(words)?;
        visited.resize(words, 0);

        let cap = ef.max(2 * m + 1).min(n.max(1));
        let mut next = BinaryHeap::new();
        next.try_reserve_exact(cap).map_err(|_| limit())?;
        let mut top = BinaryHeap::new();
        top.try_reserve_exact(cap).map_err(|_| limit())?;
        let work = reserved_vec::<RankedCandidate>(cap)?;
        let reverse_work = reserved_vec::<RankedCandidate>(2 * m + 1)?;
        let queue = reserved_vec::<u16>(n)?;
        Ok(Self {
            max_nodes: n,
            visited,
            next,
            top,
            work,
            reverse_work,
            queue,
        })
    }

    fn allocated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.visited.capacity() * size_of::<u64>()
            + (self.next.capacity()
                + self.top.capacity()
                + self.work.capacity()
                + self.reverse_work.capacity())
                * size_of::<RankedCandidate>()
            + self.queue.capacity() * size_of::<u16>()
    }

    #[inline]
    fn clear_search(&mut self) {
        self.visited.fill(0);
        self.next.clear();
        self.top.clear();
    }

    #[inline]
    fn mark_visited(&mut self, node: u16) -> bool {
        let idx = usize::from(node);
        let word = idx / 64;
        let mask = 1_u64 << (idx % 64);
        let was_visited = (self.visited[word] & mask) != 0;
        self.visited[word] |= mask;
        was_visited
    }

    #[inline]
    fn push_next(&mut self, cand: RankedCandidate) -> Result<()> {
        if self.next.len() == self.next.capacity() {
            let target_cap = self
                .next
                .capacity()
                .saturating_mul(2)
                .max(16)
                .min(self.max_nodes.max(1));
            self.next
                .try_reserve_exact(target_cap.saturating_sub(self.next.len()))
                .map_err(|_| limit())?;
        }
        self.next.push(MinCandidate(cand));
        Ok(())
    }

    #[inline]
    fn push_top(&mut self, cand: RankedCandidate, ef: usize) {
        if self.top.len() < ef {
            self.top.push(MaxCandidate(cand));
        } else if let Some(mut worst) = self.top.peek_mut()
            && cand < worst.0
        {
            *worst = MaxCandidate(cand);
        }
    }
}

/// Inserts a newly added `node` into `mg` at layers `0..=mg.levels[node]`.
fn insert_node<D: DistanceEval>(
    mg: &mut MutableGraph,
    scratch: &mut BuildScratch,
    node: usize,
    ef: usize,
    distance: &D,
    calls: &mut usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let target_level = mg.levels[node];
    let max_level = mg.max_level;
    let query = node as u32;
    let mut closest = mg.entry;
    let mut closest_dist = eval_one(distance, query, u32::from(closest), calls, check)?;

    // Greedy descent from `max_level` down to `target_level + 1`.
    for layer in (usize::from(target_level) + 1..=usize::from(max_level)).rev() {
        (closest, closest_dist) = greedy_layer(
            mg,
            query,
            closest,
            closest_dist,
            layer,
            distance,
            calls,
            check,
        )?;
    }

    // Beam search + bidirectional RNG-pruned linking from `min(target_level, max_level)` to 0.
    let top_layer = usize::from(target_level.min(max_level));
    for layer in (0..=top_layer).rev() {
        search_layer_build(
            mg, scratch, query, closest, layer, ef, None, distance, calls, check,
        )?;
        drain_top_into_work(scratch);
        refine_candidates(&mut scratch.work, mg.m, distance, calls, check)?;
        if let Some(first) = scratch.work.first() {
            closest = first.node as u16;
        }
        mg.set_neighbors(node, layer, &scratch.work);
        form_reverse_links(mg, scratch, node as u16, layer, distance, calls, check)?;
    }

    if target_level > max_level {
        mg.max_level = target_level;
        mg.entry = node as u16;
    }
    Ok(())
}

/// Refreshes an existing surviving `slot` after deleted neighbors were stripped.
fn refresh_node<D: DistanceEval>(
    mg: &mut MutableGraph,
    scratch: &mut BuildScratch,
    slot: usize,
    ef: usize,
    distance: &D,
    calls: &mut usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let target_level = mg.levels[slot];
    let max_level = mg.max_level;
    let query = slot as u32;
    let mut closest = mg.entry;
    let mut closest_dist = if usize::from(closest) == slot {
        0.0
    } else {
        eval_one(distance, query, u32::from(closest), calls, check)?
    };

    for layer in (usize::from(target_level) + 1..=usize::from(max_level)).rev() {
        (closest, closest_dist) = greedy_layer(
            mg,
            query,
            closest,
            closest_dist,
            layer,
            distance,
            calls,
            check,
        )?;
    }

    for layer in (0..=usize::from(target_level)).rev() {
        search_layer_build(
            mg,
            scratch,
            query,
            closest,
            layer,
            ef,
            Some(query),
            distance,
            calls,
            check,
        )?;
        drain_top_into_work(scratch);
        refine_candidates(&mut scratch.work, mg.m, distance, calls, check)?;
        if let Some(first) = scratch.work.first() {
            closest = first.node as u16;
        }
        mg.set_neighbors(slot, layer, &scratch.work);
        form_reverse_links(mg, scratch, slot as u16, layer, distance, calls, check)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal greedy descent across one upper layer during graph construction"
)]
fn greedy_layer<D: DistanceEval>(
    mg: &MutableGraph,
    query: u32,
    mut current: u16,
    mut current_dist: f64,
    layer: usize,
    distance: &D,
    calls: &mut usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<(u16, f64)> {
    loop {
        let mut changed = false;
        let neighbors = mg.neighbors(usize::from(current), layer);
        let mut offset = 0_usize;
        while offset < neighbors.len() {
            let chunk = (neighbors.len() - offset).min(4);
            if chunk >= 2 {
                let mut nodes = [0_u32; 4];
                let mut dists = [0.0_f64; 4];
                for lane in 0..chunk {
                    nodes[lane] = u32::from(neighbors[offset + lane]);
                }
                eval_batch(
                    distance,
                    query,
                    &nodes[..chunk],
                    &mut dists[..chunk],
                    calls,
                    check,
                )?;
                for lane in 0..chunk {
                    let d = dists[lane];
                    let nb = neighbors[offset + lane];
                    if d < current_dist || (d == current_dist && nb < current) {
                        current_dist = d;
                        current = nb;
                        changed = true;
                    }
                }
                offset += chunk;
            } else {
                let nb = neighbors[offset];
                let d = eval_one(distance, query, u32::from(nb), calls, check)?;
                if d < current_dist || (d == current_dist && nb < current) {
                    current_dist = d;
                    current = nb;
                    changed = true;
                }
                offset += 1;
            }
        }
        if !changed {
            return Ok((current, current_dist));
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal layer beam search during construction and refresh"
)]
fn search_layer_build<D: DistanceEval>(
    mg: &MutableGraph,
    scratch: &mut BuildScratch,
    query: u32,
    start: u16,
    layer: usize,
    ef: usize,
    exclude: Option<u32>,
    distance: &D,
    calls: &mut usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    scratch.clear_search();
    scratch.mark_visited(start);
    let start_u32 = u32::from(start);
    let start_dist = if exclude == Some(start_u32) {
        0.0
    } else {
        eval_one(distance, query, start_u32, calls, check)?
    };
    let seed = RankedCandidate {
        distance: start_dist,
        node: start_u32,
    };
    scratch.push_next(seed)?;
    if exclude != Some(start_u32) {
        scratch.push_top(seed, ef);
    }

    let mut popped = 0_usize;
    while let Some(MinCandidate(candidate)) = scratch.next.pop() {
        if popped.is_multiple_of(64) {
            check()?;
        }
        popped += 1;
        if scratch.top.len() >= ef
            && let Some(MaxCandidate(worst)) = scratch.top.peek()
            && candidate.distance > worst.distance
        {
            break;
        }
        let neighbors = mg.neighbors(candidate.node as usize, layer);
        let mut batch = [0_u32; 4];
        let mut count = 0_usize;
        for &nb in neighbors {
            if scratch.mark_visited(nb) {
                continue;
            }
            let nb_u32 = u32::from(nb);
            if exclude == Some(nb_u32) {
                // Allow traversal through the refreshed node's own existing
                // neighborhood without admitting a self-edge into `top`.
                scratch.push_next(RankedCandidate {
                    distance: 0.0,
                    node: nb_u32,
                })?;
                continue;
            }
            batch[count] = nb_u32;
            count += 1;
            if count == 4 {
                let mut dists = [0.0_f64; 4];
                eval_batch(distance, query, &batch, &mut dists, calls, check)?;
                for lane in 0..4 {
                    admit_build_candidate(
                        scratch,
                        RankedCandidate {
                            distance: dists[lane],
                            node: batch[lane],
                        },
                        ef,
                    )?;
                }
                count = 0;
            }
        }
        if count >= 2 {
            let mut dists = [0.0_f64; 4];
            eval_batch(
                distance,
                query,
                &batch[..count],
                &mut dists[..count],
                calls,
                check,
            )?;
            for lane in 0..count {
                admit_build_candidate(
                    scratch,
                    RankedCandidate {
                        distance: dists[lane],
                        node: batch[lane],
                    },
                    ef,
                )?;
            }
        } else if count == 1 {
            let d = eval_one(distance, query, batch[0], calls, check)?;
            admit_build_candidate(
                scratch,
                RankedCandidate {
                    distance: d,
                    node: batch[0],
                },
                ef,
            )?;
        }
    }
    Ok(())
}

#[inline]
fn admit_build_candidate(
    scratch: &mut BuildScratch,
    succ: RankedCandidate,
    ef: usize,
) -> Result<()> {
    let qualify = scratch.top.len() < ef
        || scratch
            .top
            .peek()
            .is_none_or(|MaxCandidate(worst)| succ < *worst);
    if qualify {
        scratch.push_next(succ)?;
        scratch.push_top(succ, ef);
    }
    Ok(())
}

fn drain_top_into_work(scratch: &mut BuildScratch) {
    scratch.work.clear();
    while let Some(MaxCandidate(item)) = scratch.top.pop() {
        scratch.work.push(item);
    }
}

/// Malkov & Yashunin Algorithm 4 RNG diversity pruning over `candidates`.
fn refine_candidates<D: DistanceEval>(
    candidates: &mut Vec<RankedCandidate>,
    needed: usize,
    distance: &D,
    calls: &mut usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    if candidates.is_empty() || needed == 0 {
        candidates.clear();
        return Ok(());
    }
    candidates.sort_unstable();
    if candidates.len() < needed {
        return Ok(());
    }
    let mut kept = 1_usize;
    let total = candidates.len();
    for cursor in 1..total {
        if kept >= needed {
            break;
        }
        let cand = candidates[cursor];
        let mut good = true;
        let mut idx = 0_usize;
        while idx < kept {
            let chunk = (kept - idx).min(4);
            if chunk >= 2 {
                let mut nodes = [0_u32; 4];
                let mut dists = [0.0_f64; 4];
                for lane in 0..chunk {
                    nodes[lane] = candidates[idx + lane].node;
                }
                eval_batch(
                    distance,
                    cand.node,
                    &nodes[..chunk],
                    &mut dists[..chunk],
                    calls,
                    check,
                )?;
                for &d in &dists[..chunk] {
                    if d < cand.distance {
                        good = false;
                        break;
                    }
                }
                if !good {
                    break;
                }
                idx += chunk;
            } else {
                let d = eval_one(distance, cand.node, candidates[idx].node, calls, check)?;
                if d < cand.distance {
                    good = false;
                    break;
                }
                idx += 1;
            }
        }
        if good {
            candidates[kept] = cand;
            kept += 1;
        }
    }
    candidates.truncate(kept);
    Ok(())
}

/// Adds reverse links `nb -> new_node` at `layer`, applying RNG pruning if full.
fn form_reverse_links<D: DistanceEval>(
    mg: &mut MutableGraph,
    scratch: &mut BuildScratch,
    new_node: u16,
    layer: usize,
    distance: &D,
    calls: &mut usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let cap = mg.cap_for_layer(layer);
    for idx in 0..scratch.work.len() {
        let nb_cand = scratch.work[idx];
        let nb = nb_cand.node as usize;
        if nb == usize::from(new_node) {
            continue;
        }
        let existing = mg.neighbors(nb, layer);
        if existing.contains(&new_node) {
            continue;
        }
        if existing.len() < cap {
            mg.push_neighbor(nb, layer, new_node);
            continue;
        }
        // Reverse neighborhood is full: evaluate existing edges + new_node and prune.
        scratch.reverse_work.clear();
        scratch.reverse_work.push(RankedCandidate {
            distance: nb_cand.distance,
            node: u32::from(new_node),
        });
        let existing_len = existing.len();
        let mut offset = 0_usize;
        while offset < existing_len {
            let chunk = (existing_len - offset).min(4);
            let existing = mg.neighbors(nb, layer);
            if chunk >= 2 {
                let mut nodes = [0_u32; 4];
                let mut dists = [0.0_f64; 4];
                for lane in 0..chunk {
                    nodes[lane] = u32::from(existing[offset + lane]);
                }
                eval_batch(
                    distance,
                    nb as u32,
                    &nodes[..chunk],
                    &mut dists[..chunk],
                    calls,
                    check,
                )?;
                for lane in 0..chunk {
                    scratch.reverse_work.push(RankedCandidate {
                        distance: dists[lane],
                        node: nodes[lane],
                    });
                }
                offset += chunk;
            } else {
                let succ = u32::from(existing[offset]);
                let d = eval_one(distance, nb as u32, succ, calls, check)?;
                scratch.reverse_work.push(RankedCandidate {
                    distance: d,
                    node: succ,
                });
                offset += 1;
            }
        }
        refine_candidates(&mut scratch.reverse_work, cap, distance, calls, check)?;
        mg.set_neighbors(nb, layer, &scratch.reverse_work);
    }
    Ok(())
}

/// Audits directed base-layer reachability from `mg.entry`; if disconnected
/// (e.g. duplicate-heavy graphs after reverse-link pruning), adds the canonical
/// directed successor cycle `node -> (node + 1) % n` replacing at most one edge
/// per full node.
fn repair_reachability(
    mg: &mut MutableGraph,
    scratch: &mut BuildScratch,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    if mg.n <= 1 {
        return Ok(());
    }
    scratch.visited.fill(0);
    scratch.queue.clear();
    scratch.mark_visited(mg.entry);
    scratch.queue.push(mg.entry);
    let mut head = 0_usize;
    let mut edges = 0_usize;
    while head < scratch.queue.len() {
        check()?;
        let node = usize::from(scratch.queue[head]);
        head += 1;
        for &nb in mg.neighbors(node, 0) {
            if edges.is_multiple_of(64) {
                check()?;
            }
            edges += 1;
            if !scratch.mark_visited(nb) {
                scratch.queue.push(nb);
            }
        }
    }
    if scratch.queue.len() != mg.n {
        for node in 0..mg.n {
            if node % 64 == 0 {
                check()?;
            }
            let successor = ((node + 1) % mg.n) as u16;
            mg.ensure_l0_successor(node, successor);
        }
    }
    Ok(())
}

#[inline]
fn eval_one<D: DistanceEval>(
    distance: &D,
    a: u32,
    b: u32,
    calls: &mut usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<f64> {
    if (*calls & 63) == 0 {
        check()?;
    }
    *calls += 1;
    let value = distance.distance(a, b);
    if !value.is_finite() {
        return Err(Error::invalid_argument());
    }
    Ok(value)
}

#[inline]
fn eval_batch<D: DistanceEval>(
    distance: &D,
    a: u32,
    nodes: &[u32],
    out: &mut [f64],
    calls: &mut usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    debug_assert!((2..=4).contains(&nodes.len()) && nodes.len() == out.len());
    let prev = *calls;
    let next = prev + nodes.len();
    if (prev & 63) == 0 || (prev >> 6) != ((next - 1) >> 6) {
        check()?;
    }
    distance.distance_batch(a, nodes, out);
    *calls = next;
    for &value in out.iter() {
        if !value.is_finite() {
            return Err(Error::invalid_argument());
        }
    }
    Ok(())
}

fn reserved_vec<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| limit())?;
    Ok(values)
}

fn clone_slice<T: Copy>(src: &[T], check: &dyn Fn() -> Result<()>) -> Result<Box<[T]>> {
    let mut dst = reserved_vec::<T>(src.len())?;
    let stride = (65_536 / size_of::<T>().max(1)).max(1);
    for chunk in src.chunks(stride) {
        check()?;
        dst.extend_from_slice(chunk);
    }
    Ok(dst.into_boxed_slice())
}

fn limit() -> Error {
    Error::new(ErrorKind::LimitExceeded)
}
