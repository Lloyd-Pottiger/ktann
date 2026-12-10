//! Pure-Rust flat-CSR partition-local HNSW graph engine.
//!
//! Stores immutable topology in contiguous flat boxed slices with zero per-node
//! heap allocations, zero locks/mutexes, and zero `unsafe`. Layer-0 neighbor
//! lists pack up to `2 * M <= 32` `u16` ordinals (at most 64 bytes — one cache
//! line) in strictly ascending ordinal order for canonical serialization and
//! sequential centroid access.
//!
//! Construction and tombstone-bridged search use monomorphized scalar distance
//! evaluation, checked arithmetic, bounded working memory, and cooperative
//! cancellation checkpoints.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::mem::size_of;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::numeric::compare_finite;

use super::codec::{
    csr_resident_bound, decode_graph, encode_graph, encode_topology, encoded_len, validate_shape,
};

/// Minimum upper-layer connectivity (`M`).
pub(crate) const MIN_CONNECTIVITY: usize = 2;

/// Maximum upper-layer connectivity (`M`), matching `LocalGraphConfig`.
pub(crate) const MAX_CONNECTIVITY: usize = 16;

/// Maximum node count supported by the `u16`-ordinal flat-CSR engine (`16,386`,
/// matching `storage::values::MAX_GRAPH_NODES`).
pub(crate) const MAX_ENGINE_NODES: usize = crate::storage::values::MAX_GRAPH_NODES as usize;

const _: () = assert!(MAX_ENGINE_NODES <= crate::api::MAX_PARTITION_ENTRIES as usize);

/// Global level cap across all supported connectivities (`max_level_for_m(2) = 14`).
#[cfg(test)]
pub(crate) const MAX_LEVEL_CAP: u32 = max_level_for_m(MIN_CONNECTIVITY);

/// Logical graph work performed during one search, independent of partition visits.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Stats {
    /// Number of centroid distance evaluations performed.
    pub(crate) distances: usize,
    /// Number of graph expansion iterations performed.
    pub(crate) visits: usize,
}

/// Inlined scalar distance evaluation interface for HNSW traversal and construction.
///
/// Monomorphization allows `MetricKernel`'s eight-chain `f64` kernels to
/// inline directly into HNSW loops without enum or mode branching.
pub(crate) trait DistanceEval {
    /// Evaluates one finite distance between `a` (node ordinal or query sentinel)
    /// and node ordinal `b`.
    fn distance(&self, a: u32, b: u32) -> f64;
}

/// Fixed degree-specific hierarchy envelope: `floor(log_M(MAX_ENGINE_NODES))`.
///
/// Uses pure integer arithmetic so layer caps stay deterministic across hosts
/// (`M = 16` -> `3`, `M = 12` -> `3`, `M = 8` -> `4`, `M = 4` -> `7`, `M = 2` -> `14`).
#[must_use]
pub(crate) const fn max_level_for_m(m: usize) -> u32 {
    let mut level = 0_u32;
    let mut population = MAX_ENGINE_NODES;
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
    while level < highest {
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
    level as u8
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

/// Monomorphized base-node liveness predicate for tombstone-aware HNSW search.
///
/// Setting `HAS_TOMBSTONES = false` lets the compiler eliminate all tombstone
/// checks on zero-drift graphs while guaranteeing bit-identical traversal when
/// `HAS_TOMBSTONES = true` across warm (`Base + Overlay`) and cold
/// (`base_to_body`) cache representations.
pub(crate) trait LiveSet {
    /// Whether any base node in `0..graph.node_count()` may be tombstoned.
    const HAS_TOMBSTONES: bool;

    /// Returns whether base node ordinal `node` is live in the current snapshot.
    fn is_live(&self, node: u16) -> bool;
}

/// Zero-overhead liveness predicate for clean (zero-tombstone) graphs.
pub(crate) struct AllLive;

impl LiveSet for AllLive {
    const HAS_TOMBSTONES: bool = false;

    #[inline]
    fn is_live(&self, _node: u16) -> bool {
        true
    }
}

/// Conservative worst-case admission bound for a reusable query [`Workspace`].
///
/// Covers the visited bitset (`ceil(n / 64) * 8` bytes), `ef`-sized `top_candidates`,
/// worst-case `next_candidates` growth up to `n` elements, optional tombstoned-entry
/// BFS queue (`n * 2` bytes), and frame metadata. Actual initial allocation in
/// [`Workspace::new`] is `ef`-sized.
pub(crate) fn workspace_bound(n: usize) -> Result<usize> {
    if n == 0 || n > MAX_ENGINE_NODES {
        return Err(Error::invalid_argument());
    }
    let visited = n
        .div_ceil(64)
        .checked_mul(size_of::<u64>())
        .ok_or_else(limit)?;
    let heaps = n
        .checked_mul(3 * size_of::<RankedCandidate>())
        .ok_or_else(limit)?;
    let bfs = n.checked_mul(size_of::<u16>()).ok_or_else(limit)?;
    size_of::<Workspace>()
        .checked_add(visited)
        .and_then(|v| v.checked_add(heaps))
        .and_then(|v| v.checked_add(bfs))
        .and_then(|v| v.checked_add(2048))
        .ok_or_else(limit)
}

/// Worst-case mutable builder storage for `(n, m)` before freezing to CSR or
/// encoding directly.
pub(super) fn mutable_graph_bound(n: usize, m: usize) -> Result<usize> {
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

/// Conservative peak working-memory bound for building a [`MutableGraph`]
/// without freezing a resident flat-CSR [`Graph`], excluding caller-owned
/// centroid projections.
pub(super) fn mutable_build_bound(n: usize, m: usize) -> Result<usize> {
    validate_shape(n, m)?;
    let mutable = mutable_graph_bound(n, m)?;
    let scratch = workspace_bound(n)?;
    let aux = n.checked_mul(8).ok_or_else(limit)?;
    mutable
        .checked_add(scratch)
        .and_then(|v| v.checked_add(aux))
        .and_then(|v| v.checked_add(16_384))
        .ok_or_else(limit)
}

/// Conservative peak working-memory bound for building a flat-CSR graph,
/// excluding caller-owned centroid projections.
pub(crate) fn build_bound(n: usize, m: usize) -> Result<usize> {
    let mutable_build = mutable_build_bound(n, m)?;
    let csr = csr_resident_bound(n, m)?;
    mutable_build.checked_add(csr).ok_or_else(limit)
}

/// Exact accounted heap and struct bytes for a [`Workspace`] with the given
/// visited word count, candidate heap capacities, and BFS queue capacity.
fn workspace_bytes_for(
    words: usize,
    top_cap: usize,
    next_cap: usize,
    bfs_cap: usize,
) -> Result<usize> {
    let visited = words.checked_mul(size_of::<u64>()).ok_or_else(limit)?;
    let heaps = top_cap
        .checked_add(next_cap)
        .and_then(|slots| slots.checked_mul(size_of::<RankedCandidate>()))
        .ok_or_else(limit)?;
    let bfs = bfs_cap.checked_mul(size_of::<u16>()).ok_or_else(limit)?;
    size_of::<Workspace>()
        .checked_add(visited)
        .and_then(|v| v.checked_add(heaps))
        .and_then(|v| v.checked_add(bfs))
        .ok_or_else(limit)
}

/// Ensures a cleared or partially-used `BinaryHeap` holds at least `needed` slots.
fn reserve_heap<T: Ord>(heap: &mut BinaryHeap<T>, needed: usize) -> Result<()> {
    if heap.capacity() < needed {
        heap.try_reserve_exact(needed - heap.len())
            .map_err(|_| limit())?;
    }
    Ok(())
}

/// Exclusive, reusable query scratch sized to `(n, ef)` rather than reserving
/// `n`-sized candidate queues upfront.
#[derive(Debug)]
pub(crate) struct Workspace {
    visited: Vec<u64>,
    top_candidates: BinaryHeap<RankedCandidate>,
    next_candidates: BinaryHeap<Reverse<RankedCandidate>>,
    bfs_queue: Vec<u16>,
    max_nodes: usize,
}

impl Workspace {
    const fn empty() -> Self {
        Self {
            visited: Vec::new(),
            top_candidates: BinaryHeap::new(),
            next_candidates: BinaryHeap::new(),
            bfs_queue: Vec::new(),
            max_nodes: 0,
        }
    }

    /// Allocates scratch for graphs up to `n` nodes with initial `top_candidates`
    /// sized to `min(ef, n)` and `next_candidates` pre-reserved to `min(2 * ef, n)`.
    pub(crate) fn new(n: usize, ef: usize) -> Result<Self> {
        let mut ws = Self::empty();
        ws.prepare(n, ef, usize::MAX)?;
        Ok(ws)
    }

    /// Prepares this workspace in-place for graphs up to `n` nodes and search
    /// effort `ef` within `available` bytes.
    ///
    /// When the grown footprint fits `available`, resizes `visited` and candidate
    /// queues in-place without dropping existing allocations. Under a tighter
    /// ceiling where the existing buffers exceed `available`, releases oversized
    /// buffers before reserving fresh `(n, ef)` capacity so peak scratch stays
    /// within `available`.
    pub(crate) fn prepare(&mut self, n: usize, ef: usize, available: usize) -> Result<()> {
        if n == 0 || n > MAX_ENGINE_NODES || ef == 0 {
            return Err(Error::invalid_argument());
        }
        self.top_candidates.clear();
        self.next_candidates.clear();
        self.bfs_queue.clear();
        let words = n.div_ceil(64);
        let top_needed = ef.min(n);
        let next_needed = ef.saturating_mul(2).min(n);
        let grown_bytes = workspace_bytes_for(
            self.visited.capacity().max(words),
            self.top_candidates.capacity().max(top_needed),
            self.next_candidates.capacity().max(next_needed),
            self.bfs_queue.capacity(),
        )?;
        if grown_bytes > available {
            if workspace_bytes_for(words, top_needed, next_needed, 0)? > available {
                return Err(limit());
            }
            // Drop oversized allocations before re-reserving so peak stays <= available.
            *self = Self::empty();
        }
        if words > self.visited.len() {
            self.visited
                .try_reserve_exact(words - self.visited.len())
                .map_err(|_| limit())?;
            self.visited.resize(words, 0);
        }
        self.ensure_ef(n, ef)?;
        self.max_nodes = self.max_nodes.max(n);
        if self.allocated_bytes() > available {
            return Err(limit());
        }
        Ok(())
    }

    /// Returns exact accounted heap and struct bytes currently held by this workspace.
    #[must_use]
    pub(crate) fn allocated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.visited.capacity() * size_of::<u64>()
            + (self.top_candidates.capacity() + self.next_candidates.capacity())
                * size_of::<RankedCandidate>()
            + self.bfs_queue.capacity() * size_of::<u16>()
    }

    /// Maximum graph node count covered by the allocated visited bitset.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    /// Ensures `top_candidates` (`min(ef, n)`) and `next_candidates`
    /// (`min(2 * ef, n)`) are reserved before a search walk.
    fn ensure_ef(&mut self, n: usize, ef: usize) -> Result<()> {
        reserve_heap(&mut self.top_candidates, ef.min(n).max(1))?;
        reserve_heap(
            &mut self.next_candidates,
            ef.saturating_mul(2).min(n).max(1),
        )
    }

    #[inline]
    fn clear_for_search(&mut self, n: usize) {
        self.visited[..n.div_ceil(64)].fill(0);
        self.top_candidates.clear();
        self.next_candidates.clear();
        self.bfs_queue.clear();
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
    fn push_next(&mut self, cand: RankedCandidate, max_len: usize) -> Result<()> {
        if self.next_candidates.len() == self.next_candidates.capacity() {
            self.grow_next_candidates(max_len)?;
        }
        self.next_candidates.push(Reverse(cand));
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn grow_next_candidates(&mut self, max_len: usize) -> Result<()> {
        let len = self.next_candidates.len();
        let target = max_len.max(len + 1).min(len.saturating_mul(2).max(16));
        self.next_candidates
            .try_reserve_exact(target - len)
            .map_err(|_| limit())
    }

    /// Admits `cand` into `top_candidates` if the heap is below `ef` or `cand`
    /// improves on the current worst entry, updating register-cached `worst_dist`
    /// whenever the heap is full and returning whether `cand` was admitted.
    #[inline]
    fn try_admit_top(&mut self, cand: RankedCandidate, ef: usize, worst_dist: &mut f64) -> bool {
        if self.top_candidates.len() < ef {
            self.top_candidates.push(cand);
        } else if let Some(mut worst) = self.top_candidates.peek_mut()
            && cand < *worst
        {
            *worst = cand;
        } else {
            return false;
        }
        if self.top_candidates.len() >= ef
            && let Some(worst) = self.top_candidates.peek()
        {
            *worst_dist = worst.distance;
        }
        true
    }
}

/// Immutable flat-CSR partition-local HNSW topology.
///
/// Centroid projections stay with KTANN (`InternalBody`); this type stores the
/// snapshot's strictly ascending `base_keys`, node levels, entry point, and
/// packed strictly-ascending `u16` adjacency slices. Automatically `Send + Sync`
/// with zero `unsafe` and zero runtime locks.
#[derive(Debug)]
pub(crate) struct Graph {
    n: usize,
    m: usize,
    max_level: u8,
    entry: u16,
    base_keys: Box<[PartitionKey]>,
    levels: Box<[u8]>,
    l0_offsets: Box<[u32]>,
    l0_edges: Box<[u16]>,
    upper_node_base: Box<[u32]>,
    upper_offsets: Box<[u32]>,
    upper_edges: Box<[u16]>,
}

impl Graph {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor assembling validated flat-CSR boxed slices"
    )]
    pub(super) fn from_csr_parts(
        n: usize,
        m: usize,
        max_level: u8,
        entry: u16,
        base_keys: Box<[PartitionKey]>,
        levels: Box<[u8]>,
        l0_offsets: Box<[u32]>,
        l0_edges: Box<[u16]>,
        upper_node_base: Box<[u32]>,
        upper_offsets: Box<[u32]>,
        upper_edges: Box<[u16]>,
    ) -> Self {
        debug_assert_eq!(base_keys.len(), n);
        Self {
            n,
            m,
            max_level,
            entry,
            base_keys,
            levels,
            l0_offsets,
            l0_edges,
            upper_node_base,
            upper_offsets,
            upper_edges,
        }
    }

    /// Number of nodes in this topology.
    #[inline]
    pub(crate) const fn node_count(&self) -> usize {
        self.n
    }

    /// Strictly ascending `PartitionKey`s of the snapshot this graph was built on.
    #[inline]
    pub(crate) fn base_keys(&self) -> &[PartitionKey] {
        &self.base_keys
    }

    /// Configured upper-layer connectivity `M`.
    #[inline]
    pub(crate) const fn connectivity(&self) -> usize {
        self.m
    }

    /// Highest populated layer (`0` for single-layer graphs).
    #[inline]
    pub(super) const fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Canonical entry node ordinal (`0..self.n`).
    #[inline]
    pub(super) const fn entry(&self) -> u16 {
        self.entry
    }

    /// Per-node level table (`len == n`).
    #[inline]
    pub(super) fn levels(&self) -> &[u8] {
        &self.levels
    }

    /// Total active layer-0 edges in this flat-CSR topology.
    #[inline]
    pub(super) fn l0_edge_count(&self) -> usize {
        self.l0_edges.len()
    }

    /// Total upper-layer adjacency lists in this flat-CSR topology.
    #[inline]
    pub(super) fn upper_list_count(&self) -> usize {
        self.upper_offsets.len().saturating_sub(1)
    }

    /// Total active upper-layer edges in this flat-CSR topology.
    #[inline]
    pub(super) fn upper_edge_count(&self) -> usize {
        self.upper_edges.len()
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

    /// Strictly ascending neighbor slice for `node` at `layer` (`0..=levels[node]`).
    #[inline]
    pub(super) fn neighbors(&self, node: usize, layer: usize) -> &[u16] {
        if layer == 0 {
            self.neighbors_l0(node)
        } else {
            self.neighbors_upper(node, layer)
        }
    }

    /// Exact compact little-endian encoded byte length of this graph.
    #[must_use]
    pub(crate) fn encoded_len(&self) -> usize {
        encoded_len(
            self.n,
            self.upper_list_count(),
            self.l0_edges.len(),
            self.upper_edges.len(),
        )
    }

    /// Exact resident memory footprint of this flat-CSR topology.
    #[must_use]
    pub(crate) fn resident_bytes(&self) -> usize {
        size_of::<Self>()
            + self.base_keys.len() * size_of::<PartitionKey>()
            + self.levels.len() * size_of::<u8>()
            + self.l0_offsets.len() * size_of::<u32>()
            + self.l0_edges.len() * size_of::<u16>()
            + self.upper_node_base.len() * size_of::<u32>()
            + self.upper_offsets.len() * size_of::<u32>()
            + self.upper_edges.len() * size_of::<u16>()
    }

    /// Serializes into the canonical compact little-endian wire format.
    pub(crate) fn encode(&self, check: &dyn Fn() -> Result<()>) -> Result<Vec<u8>> {
        encode_graph(self, check)
    }

    /// Validates all structural CSR invariants fail-closed and decodes a compact
    /// little-endian stream for cold search loading, deferring full layer-0
    /// reachability DFS to `Index::verify` (ADR 0019).
    pub(crate) fn decode_for_search(
        bytes: &[u8],
        n: usize,
        m: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        decode_graph(bytes, n, m, check)
    }

    /// Searches for up to `beam.min(live_base_count)` nearest live base nodes
    /// using caller-owned `scratch`, writing mapped results directly into `out`.
    ///
    /// Results are a deterministic function of the live set, independent of
    /// how it was materialized: tombstoned nodes are never scored; encountering a tombstoned layer-0 neighbor `v` marks `v` visited
    /// once and performs deterministic 1-hop bridging through `neighbors_l0(v)`
    /// in strictly ascending CSR order; a tombstoned `self.entry` selects the
    /// first live node via deterministic ascending-neighbor BFS on layer 0.
    ///
    /// `self.n as u32` is passed as the query sentinel to `distance`; the second
    /// argument is always a live base node ordinal in `0..self.n`.
    #[expect(
        clippy::too_many_arguments,
        reason = "monomorphized zero-copy HNSW search with liveness predicate"
    )]
    pub(crate) fn search_into_live<D: DistanceEval, L: LiveSet, O>(
        &self,
        ef: usize,
        beam: usize,
        live_base_count: usize,
        live: &L,
        distance: &D,
        check: &dyn Fn() -> Result<()>,
        scratch: &mut Workspace,
        out: &mut Vec<O>,
        mut map: impl FnMut(u32, f64) -> O,
    ) -> Result<Stats> {
        check()?;
        if ef == 0
            || beam == 0
            || live_base_count == 0
            || live_base_count > self.n
            || scratch.max_nodes < self.n
        {
            return Err(Error::invalid_argument());
        }
        out.clear();

        let query = self.n as u32;
        let target_beam = beam.min(live_base_count);
        let effective_ef = ef.max(target_beam).min(live_base_count);
        scratch.clear_for_search(self.n);
        scratch.ensure_ef(self.n, effective_ef)?;

        let mut distances = 0_usize;
        let mut visits = 0_usize;
        let mut next_check = 64_usize;

        // Resolve the deterministic live starting entry point without ever
        // evaluating distances on tombstoned nodes.
        let live_entry = if !L::HAS_TOMBSTONES || live.is_live(self.entry) {
            self.entry
        } else {
            let entry = self.find_first_live_entry_bfs(live, scratch, check)?;
            scratch.visited[..self.n.div_ceil(64)].fill(0);
            entry
        };

        // Greedy descent across upper layers down to layer 1, skipping any
        // tombstoned upper-layer neighbors without scoring them.
        let mut current = live_entry;
        let entry_dist = eval_finite(distance, query, u32::from(current), &mut distances)?;
        let mut current_dist = entry_dist;
        let start_layer = usize::from(self.levels[usize::from(live_entry)]);
        for layer in (1..=start_layer).rev() {
            loop {
                if distances >= next_check {
                    check()?;
                    next_check = distances + 64;
                }
                let mut changed = false;
                for &nb in self.neighbors_upper(usize::from(current), layer) {
                    if L::HAS_TOMBSTONES && !live.is_live(nb) {
                        continue;
                    }
                    let d = eval_finite(distance, query, u32::from(nb), &mut distances)?;
                    if d < current_dist || (d == current_dist && nb < current) {
                        current_dist = d;
                        current = nb;
                        changed = true;
                    }
                }
                visits += 1;
                if !changed {
                    break;
                }
            }
        }

        // Layer-0 beam search with monomorphized scalar scoring, register-cached
        // worst-distance cutoff, deterministic 1-hop tombstone bridging, and
        // hoisted cooperative cancellation checks.
        scratch.mark_visited(current);
        let start = RankedCandidate {
            distance: current_dist,
            node: u32::from(current),
        };
        let mut worst_dist = f64::INFINITY;
        scratch.push_next(start, self.n)?;
        let _ = scratch.try_admit_top(start, effective_ef, &mut worst_dist);

        let mut entry_fallback_pending = current != live_entry;
        let mut popped = 0_usize;
        loop {
            while let Some(Reverse(candidate)) = scratch.next_candidates.pop() {
                if distances >= next_check || popped.is_multiple_of(64) {
                    check()?;
                    next_check = distances + 64;
                }
                popped += 1;
                if candidate.distance > worst_dist {
                    break;
                }
                visits += 1;
                for &nb in self.neighbors_l0(candidate.node as usize) {
                    if scratch.mark_visited(nb) {
                        continue;
                    }
                    if !L::HAS_TOMBSTONES || live.is_live(nb) {
                        let node = u32::from(nb);
                        let d = eval_finite(distance, query, node, &mut distances)?;
                        if d > worst_dist {
                            continue;
                        }
                        let succ = RankedCandidate { distance: d, node };
                        if scratch.try_admit_top(succ, effective_ef, &mut worst_dist) {
                            scratch.push_next(succ, self.n)?;
                        }
                    } else {
                        // Tombstoned neighbor `nb` was marked visited once; never
                        // score it and bridge deterministically 1-hop through its
                        // strictly ascending layer-0 CSR neighbor list.
                        for &hop in self.neighbors_l0(usize::from(nb)) {
                            if !live.is_live(hop) || scratch.mark_visited(hop) {
                                continue;
                            }
                            if distances >= next_check {
                                check()?;
                                next_check = distances + 64;
                            }
                            let hop_node = u32::from(hop);
                            let d = eval_finite(distance, query, hop_node, &mut distances)?;
                            if d > worst_dist {
                                continue;
                            }
                            let succ = RankedCandidate {
                                distance: d,
                                node: hop_node,
                            };
                            if scratch.try_admit_top(succ, effective_ef, &mut worst_dist) {
                                scratch.push_next(succ, self.n)?;
                            }
                        }
                    }
                }
            }
            if scratch.top_candidates.len() < target_beam
                && entry_fallback_pending
                && !scratch.mark_visited(live_entry)
            {
                entry_fallback_pending = false;
                let entry_cand = RankedCandidate {
                    distance: entry_dist,
                    node: u32::from(live_entry),
                };
                scratch.push_next(entry_cand, self.n)?;
                let _ = scratch.try_admit_top(entry_cand, effective_ef, &mut worst_dist);
                continue;
            }
            break;
        }

        if !L::HAS_TOMBSTONES && scratch.top_candidates.len() < target_beam {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let mut excess = 0_usize;
        while scratch.top_candidates.len() > target_beam {
            if excess.is_multiple_of(64) {
                check()?;
            }
            excess += 1;
            let _ = scratch.top_candidates.pop();
        }
        out.try_reserve_exact(scratch.top_candidates.len())
            .map_err(|_| limit())?;
        for (idx, hit) in scratch.top_candidates.drain().enumerate() {
            if idx % 64 == 0 {
                check()?;
            }
            out.push(map(hit.node, hit.distance));
        }
        check()?;
        Ok(Stats { distances, visits })
    }

    /// Selects the first live node reachable from a tombstoned `self.entry`
    /// via deterministic FIFO BFS over strictly ascending layer-0 neighbors.
    #[cold]
    fn find_first_live_entry_bfs<L: LiveSet>(
        &self,
        live: &L,
        scratch: &mut Workspace,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<u16> {
        scratch.bfs_queue.clear();
        scratch.mark_visited(self.entry);
        if scratch.bfs_queue.capacity() == 0 {
            scratch
                .bfs_queue
                .try_reserve_exact(16.min(self.n))
                .map_err(|_| limit())?;
        }
        scratch.bfs_queue.push(self.entry);
        let mut head = 0_usize;
        while head < scratch.bfs_queue.len() {
            if head.is_multiple_of(64) {
                check()?;
            }
            let node = scratch.bfs_queue[head];
            head += 1;
            for &nb in self.neighbors_l0(usize::from(node)) {
                if live.is_live(nb) {
                    return Ok(nb);
                }
                if !scratch.mark_visited(nb) {
                    if scratch.bfs_queue.len() == scratch.bfs_queue.capacity() {
                        let next_cap = scratch
                            .bfs_queue
                            .len()
                            .saturating_mul(2)
                            .max(16)
                            .min(self.n);
                        scratch
                            .bfs_queue
                            .try_reserve_exact(next_cap - scratch.bfs_queue.len())
                            .map_err(|_| limit())?;
                    }
                    scratch.bfs_queue.push(nb);
                }
            }
        }
        Err(Error::new(ErrorKind::Corruption))
    }
}

/// Flat contiguous mutable builder used during HNSW construction.
pub(super) struct MutableGraph {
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
    /// Builds a deterministic HNSW topology in ordinal order `0..n`, returning
    /// `(mutable_graph, build_peak_bytes)` after releasing construction scratch.
    pub(super) fn build<D: DistanceEval>(
        n: usize,
        m: usize,
        ef: usize,
        seed: u64,
        distance: &D,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Self, usize)> {
        validate_shape(n, m)?;
        if ef < m {
            return Err(Error::invalid_argument());
        }
        check()?;

        let mut rng = seed;
        let mut levels = reserved_vec::<u8>(n)?;
        for idx in 0..n {
            if idx % 256 == 0 {
                check()?;
            }
            levels.push(sample_level(&mut rng, m));
        }

        let mut mg = Self::new(n, m, levels)?;
        let mut scratch = BuildScratch::new(n, ef.min(n), m)?;
        let mut calls = 0_usize;

        mg.entry = 0;
        mg.max_level = mg.levels[0];

        for node in 1..n {
            check()?;
            link_node(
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
        Ok((mg, peak))
    }

    fn new(n: usize, m: usize, levels: Vec<u8>) -> Result<Self> {
        let l0_deg = filled_vec(n, 0_u8)?;
        let l0_slots = n.checked_mul(2 * m).ok_or_else(limit)?;
        let l0_adj = filled_vec(l0_slots, 0_u16)?;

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
            let deg = filled_vec(total_upper_lists, 0_u8)?;
            let slots = total_upper_lists.checked_mul(m).ok_or_else(limit)?;
            let adj = filled_vec(slots, 0_u16)?;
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

    pub(super) fn allocated_bytes(&self) -> usize {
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
    fn upper_list_index(&self, node: usize, layer: usize) -> usize {
        debug_assert!(layer >= 1 && layer <= usize::from(self.levels[node]));
        self.upper_base[node] as usize + (layer - 1)
    }

    #[inline]
    fn layer_slot_mut(&mut self, node: usize, layer: usize) -> (&mut [u16], &mut u8) {
        if layer == 0 {
            let cap = 2 * self.m;
            let start = node * cap;
            (&mut self.l0_adj[start..start + cap], &mut self.l0_deg[node])
        } else {
            let idx = self.upper_list_index(node, layer);
            let start = idx * self.m;
            (
                &mut self.upper_adj[start..start + self.m],
                &mut self.upper_deg[idx],
            )
        }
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
        let (dst, deg_slot) = self.layer_slot_mut(node, layer);
        for (slot, cand) in dst[..items.len()].iter_mut().zip(items) {
            *slot = cand.node as u16;
        }
        *deg_slot = items.len() as u8;
    }

    #[inline]
    fn push_neighbor(&mut self, node: usize, layer: usize, target: u16) {
        let (dst, deg_slot) = self.layer_slot_mut(node, layer);
        let deg = usize::from(*deg_slot);
        dst[deg] = target;
        *deg_slot = (deg + 1) as u8;
    }

    /// Adds a layer-0 edge `anchor -> target` for targeted reachability repair,
    /// using a free slot when available or replacing the final active slot on a
    /// full BFS-leaf anchor without exceeding `2 * m`.
    #[inline]
    fn link_l0_repair(&mut self, anchor: usize, target: u16) {
        let cap = 2 * self.m;
        let deg = usize::from(self.l0_deg[anchor]);
        let start = anchor * cap;
        let active = &mut self.l0_adj[start..start + deg];
        debug_assert!(!active.contains(&target) && usize::from(target) != anchor);
        if deg == cap {
            active[deg - 1] = target;
        } else {
            self.l0_adj[start + deg] = target;
            self.l0_deg[anchor] = (deg + 1) as u8;
        }
    }

    /// Canonical highest populated layer (`0` when no upper adjacency lists exist).
    #[inline]
    fn canonical_max_level(&self) -> u8 {
        if self.upper_deg.is_empty() {
            0
        } else {
            self.max_level
        }
    }

    /// Sorts every active neighbor list strictly ascending in place and returns
    /// `(total_l0_edges, total_upper_edges)`.
    fn sort_canonical(&mut self, check: &dyn Fn() -> Result<()>) -> Result<(usize, usize)> {
        let mut total_l0_edges = 0_usize;
        let mut total_upper_edges = 0_usize;
        for node in 0..self.n {
            if node % 64 == 0 {
                check()?;
            }
            for layer in 0..=usize::from(self.levels[node]) {
                let (adj, deg_slot) = self.layer_slot_mut(node, layer);
                let deg = usize::from(*deg_slot);
                adj[..deg].sort_unstable();
                if layer == 0 {
                    total_l0_edges += deg;
                } else {
                    total_upper_edges += deg;
                }
            }
        }
        Ok((total_l0_edges, total_upper_edges))
    }

    /// Sorts every active neighbor list strictly ascending and encodes directly
    /// into the canonical compact little-endian wire format without allocating a
    /// throwaway flat-CSR [`Graph`], returning `(encoded_bytes, encode_peak_bytes)`.
    pub(super) fn encode_canonical(
        &mut self,
        base_keys: &[PartitionKey],
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<u8>, usize)> {
        if base_keys.len() != self.n || base_keys.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::invalid_argument());
        }
        let (total_l0_edges, total_upper_edges) = self.sort_canonical(check)?;
        let out = encode_topology(
            self.n,
            self.m,
            self.canonical_max_level(),
            self.entry,
            base_keys,
            &self.levels,
            total_l0_edges,
            self.upper_deg.len(),
            total_upper_edges,
            |node, layer| self.neighbors(node, layer),
            check,
        )?;
        let encode_peak = self.allocated_bytes() + out.len();
        Ok((out, encode_peak))
    }

    /// Sorts every active neighbor list strictly ascending and packs active
    /// edges into an immutable flat-CSR [`Graph`], returning `(graph, peak_bytes)`.
    pub(super) fn freeze(
        mut self,
        base_keys: Box<[PartitionKey]>,
        prior_peak: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Graph, usize)> {
        if base_keys.len() != self.n || base_keys.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::invalid_argument());
        }
        let (total_l0_edges, total_upper_edges) = self.sort_canonical(check)?;

        let mut l0_offsets = reserved_vec::<u32>(self.n + 1)?;
        let mut l0_edges = reserved_vec::<u16>(total_l0_edges)?;
        let has_upper = !self.upper_deg.is_empty();
        let (mut upper_node_base, mut upper_offsets, mut upper_edges) = if has_upper {
            (
                reserved_vec::<u32>(self.n)?,
                reserved_vec::<u32>(self.upper_deg.len() + 1)?,
                reserved_vec::<u16>(total_upper_edges)?,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        for node in 0..self.n {
            if node % 64 == 0 {
                check()?;
            }
            l0_offsets.push(l0_edges.len() as u32);
            l0_edges.extend_from_slice(self.neighbors(node, 0));

            if has_upper {
                let node_level = usize::from(self.levels[node]);
                if node_level == 0 {
                    upper_node_base.push(u32::MAX);
                } else {
                    upper_node_base.push(upper_offsets.len() as u32);
                    for layer in 1..=node_level {
                        upper_offsets.push(upper_edges.len() as u32);
                        upper_edges.extend_from_slice(self.neighbors(node, layer));
                    }
                }
            }
        }
        l0_offsets.push(l0_edges.len() as u32);
        if has_upper {
            upper_offsets.push(upper_edges.len() as u32);
        }

        let mg_bytes = self.allocated_bytes();
        let max_level = self.canonical_max_level();
        let graph = Graph::from_csr_parts(
            self.n,
            self.m,
            max_level,
            self.entry,
            base_keys,
            self.levels.into_boxed_slice(),
            l0_offsets.into_boxed_slice(),
            l0_edges.into_boxed_slice(),
            upper_node_base.into_boxed_slice(),
            upper_offsets.into_boxed_slice(),
            upper_edges.into_boxed_slice(),
        );
        let peak = prior_peak.max(mg_bytes + graph.resident_bytes());
        check()?;
        Ok((graph, peak))
    }
}

/// Reusable scratch buffers for `build` and reachability repair.
///
/// Composes [`Workspace`] for visited tracking and candidate heaps alongside
/// construction-only pruning and BFS buffers.
struct BuildScratch {
    ws: Workspace,
    work: Vec<RankedCandidate>,
    reverse_work: Vec<RankedCandidate>,
    queue: Vec<u16>,
}

impl BuildScratch {
    fn new(n: usize, ef: usize, m: usize) -> Result<Self> {
        let cap = ef.max(2 * m + 1).min(n);
        let ws = Workspace::new(n, cap)?;
        let work = reserved_vec::<RankedCandidate>(cap)?;
        let reverse_work = reserved_vec::<RankedCandidate>(2 * m + 1)?;
        let queue = reserved_vec::<u16>(n)?;
        Ok(Self {
            ws,
            work,
            reverse_work,
            queue,
        })
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        size_of::<Self>() - size_of::<Workspace>()
            + self.ws.allocated_bytes()
            + (self.work.capacity() + self.reverse_work.capacity()) * size_of::<RankedCandidate>()
            + self.queue.capacity() * size_of::<u16>()
    }
}

/// Links `node` into `mg` across layers `0..=min(mg.levels[node], mg.max_level)`
/// via greedy upper-layer descent, layer beam search, RNG pruning, and reverse
/// linking.
fn link_node<D: DistanceEval>(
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
            mg, scratch, query, closest, layer, ef, distance, calls, check,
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
        for &nb in mg.neighbors(usize::from(current), layer) {
            let d = eval_one(distance, query, u32::from(nb), calls, check)?;
            if d < current_dist || (d == current_dist && nb < current) {
                current_dist = d;
                current = nb;
                changed = true;
            }
        }
        if !changed {
            return Ok((current, current_dist));
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal layer beam search during graph construction"
)]
fn search_layer_build<D: DistanceEval>(
    mg: &MutableGraph,
    scratch: &mut BuildScratch,
    query: u32,
    start: u16,
    layer: usize,
    ef: usize,
    distance: &D,
    calls: &mut usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    scratch.ws.clear_for_search(mg.n);
    scratch.ws.mark_visited(start);
    let start_u32 = u32::from(start);
    let start_dist = eval_finite(distance, query, start_u32, calls)?;
    let seed = RankedCandidate {
        distance: start_dist,
        node: start_u32,
    };
    let mut worst_dist = f64::INFINITY;
    scratch.ws.push_next(seed, mg.n)?;
    let _ = scratch.ws.try_admit_top(seed, ef, &mut worst_dist);

    let mut next_check = calls.saturating_add(64);
    let mut popped = 0_usize;
    while let Some(Reverse(candidate)) = scratch.ws.next_candidates.pop() {
        if *calls >= next_check || popped.is_multiple_of(64) {
            check()?;
            next_check = calls.saturating_add(64);
        }
        popped += 1;
        if candidate.distance > worst_dist {
            break;
        }
        for &nb in mg.neighbors(candidate.node as usize, layer) {
            if scratch.ws.mark_visited(nb) {
                continue;
            }
            let nb_u32 = u32::from(nb);
            let d = eval_finite(distance, query, nb_u32, calls)?;
            if d > worst_dist {
                continue;
            }
            let succ = RankedCandidate {
                distance: d,
                node: nb_u32,
            };
            if scratch.ws.try_admit_top(succ, ef, &mut worst_dist) {
                scratch.ws.push_next(succ, mg.n)?;
            }
        }
    }
    Ok(())
}

fn drain_top_into_work(scratch: &mut BuildScratch) {
    scratch.work.clear();
    while let Some(item) = scratch.ws.top_candidates.pop() {
        scratch.work.push(item);
    }
    // Popping a max-heap yields strictly descending `RankedCandidate` order;
    // reversing produces the unique ascending order expected by `refine_candidates`.
    scratch.work.reverse();
}

/// Malkov & Yashunin Algorithm 4 RNG diversity pruning over `candidates`,
/// which callers must supply in ascending [`RankedCandidate`] order.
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
    debug_assert!(candidates.windows(2).all(|pair| pair[0] <= pair[1]));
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
        // Evaluate kept neighbors one at a time and exit on the first closer
        // neighbor so redundant candidates avoid speculative distance work.
        for chosen in &candidates[..kept] {
            let d = eval_one(distance, cand.node, chosen.node, calls, check)?;
            if d < cand.distance {
                good = false;
                break;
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
        for &succ in mg.neighbors(nb, layer) {
            let succ_u32 = u32::from(succ);
            let d = eval_one(distance, nb as u32, succ_u32, calls, check)?;
            scratch.reverse_work.push(RankedCandidate {
                distance: d,
                node: succ_u32,
            });
        }
        scratch.reverse_work.sort_unstable();
        refine_candidates(&mut scratch.reverse_work, cap, distance, calls, check)?;
        mg.set_neighbors(nb, layer, &scratch.reverse_work);
    }
    Ok(())
}

/// Audits directed base-layer reachability from `mg.entry`; if any components
/// are unreachable, links each unreachable component with a single edge from a
/// reachable node with spare degree or from a BFS-tree leaf (whose outgoing
/// edges are never tree edges), preserving all existing reachable paths.
fn repair_reachability(
    mg: &mut MutableGraph,
    scratch: &mut BuildScratch,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    if mg.n <= 1 {
        return Ok(());
    }
    scratch.ws.visited.fill(0);
    scratch.queue.clear();
    scratch.ws.mark_visited(mg.entry);
    scratch.queue.push(mg.entry);

    let cap = 2 * mg.m;
    let mut head = 0_usize;
    let mut edges = 0_usize;
    let mut next_unvisited = 0_usize;
    let mut spare_cursor = 0_usize;

    loop {
        while head < scratch.queue.len() {
            if head.is_multiple_of(64) {
                check()?;
            }
            let node = usize::from(scratch.queue[head]);
            head += 1;
            for &nb in mg.neighbors(node, 0) {
                if edges.is_multiple_of(64) {
                    check()?;
                }
                edges += 1;
                if !scratch.ws.mark_visited(nb) {
                    scratch.queue.push(nb);
                }
            }
        }
        if scratch.queue.len() == mg.n {
            return Ok(());
        }

        // Advance monotonically to the smallest unvisited node.
        while next_unvisited < mg.n {
            if next_unvisited.is_multiple_of(64) {
                check()?;
            }
            let word = next_unvisited / 64;
            let mask = 1_u64 << (next_unvisited % 64);
            if (scratch.ws.visited[word] & mask) == 0 {
                break;
            }
            next_unvisited += 1;
        }
        debug_assert!(next_unvisited < mg.n);

        // Prefer a reachable anchor with spare layer-0 capacity so no existing
        // edge is overwritten; otherwise use the last BFS-tree leaf (which has
        // zero outgoing BFS tree edges, so replacing one slot cannot disconnect
        // any previously reached node).
        let Some(&last_reached) = scratch.queue.last() else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        let mut anchor = usize::from(last_reached);
        while spare_cursor < scratch.queue.len() {
            let cand = usize::from(scratch.queue[spare_cursor]);
            if usize::from(mg.l0_deg[cand]) < cap {
                anchor = cand;
                break;
            }
            spare_cursor += 1;
        }

        let target = next_unvisited as u16;
        mg.link_l0_repair(anchor, target);
        scratch.ws.mark_visited(target);
        scratch.queue.push(target);
        next_unvisited += 1;
    }
}

#[inline]
fn eval_finite<D: DistanceEval>(distance: &D, a: u32, b: u32, calls: &mut usize) -> Result<f64> {
    *calls += 1;
    let value = distance.distance(a, b);
    if !value.is_finite() {
        return Err(Error::invalid_argument());
    }
    Ok(value)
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
    eval_finite(distance, a, b, calls)
}

use super::{limit, reserved_vec};

fn filled_vec<T: Copy>(len: usize, value: T) -> Result<Vec<T>> {
    let mut vec = reserved_vec::<T>(len)?;
    vec.resize(len, value);
    Ok(vec)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn targeted_repair_reachability_links_only_unreachable_components() {
        // Construct an 8-node graph with m=2 (l0 cap=4):
        // Component A: nodes 0..=4 form a complete K_5 (every node at full degree 4).
        // Component B: nodes 5..=7 form a 3-cycle 5 -> 6 -> 7 -> 5 (unreachable from entry 0).
        let n = 8_usize;
        let m = 2_usize;
        let mut mg = MutableGraph::new(n, m, vec![0; n]).unwrap();
        mg.entry = 0;
        mg.max_level = 0;
        for u in 0..5 {
            for v in 0..5 {
                if u != v {
                    mg.push_neighbor(u, 0, v as u16);
                }
            }
        }
        mg.push_neighbor(5, 0, 6);
        mg.push_neighbor(6, 0, 7);
        mg.push_neighbor(7, 0, 5);

        let before: Vec<Vec<u16>> = (0..n).map(|u| mg.neighbors(u, 0).to_vec()).collect();
        let mut scratch = BuildScratch::new(n, 8, m).unwrap();
        repair_reachability(&mut mg, &mut scratch, &|| Ok(())).unwrap();

        let base_keys: Box<[PartitionKey]> = (1..=n as u64)
            .map(|k| PartitionKey::new(k).unwrap())
            .collect();
        let (graph, _) = mg.freeze(base_keys, 0, &|| Ok(())).unwrap();
        let encoded = graph.encode(&|| Ok(())).unwrap();
        super::super::codec::validate_encoded(&encoded, n, m, &|| Ok(())).unwrap();

        let mut modified_nodes = 0_usize;
        for (u, orig) in before.iter().enumerate() {
            let mut orig_sorted = orig.clone();
            orig_sorted.sort_unstable();
            if graph.neighbors_l0(u) != orig_sorted.as_slice() {
                modified_nodes += 1;
            }
        }
        assert_eq!(
            modified_nodes, 1,
            "repair must modify exactly 1 anchor node for 1 unreachable component, not all n nodes"
        );
    }

    #[test]
    fn workspace_prepare_grows_in_place_shrinks_under_ceiling_and_pre_reserves_next() {
        let mut ws = Workspace::new(64, 12).unwrap();
        assert_eq!(ws.max_nodes(), 64);
        assert!(ws.top_candidates.capacity() >= 12);
        assert!(ws.next_candidates.capacity() >= 24);

        // Growing `n` in-place expands `visited` without dropping/reallocating the heaps.
        let top_cap = ws.top_candidates.capacity();
        let next_cap = ws.next_candidates.capacity();
        ws.prepare(256, 12, usize::MAX).unwrap();
        assert_eq!(ws.max_nodes(), 256);
        assert_eq!(ws.visited.len(), 4);
        assert_eq!(ws.top_candidates.capacity(), top_cap);
        assert_eq!(ws.next_candidates.capacity(), next_cap);

        // A smaller graph keeps the larger retained capacity.
        ws.prepare(200, 12, usize::MAX).unwrap();
        assert_eq!(ws.max_nodes(), 256);

        // Checked `push_next` grows cleanly up to `n` without panicking.
        for node in 0..200_u32 {
            ws.push_next(
                RankedCandidate {
                    distance: node as f64,
                    node,
                },
                200,
            )
            .unwrap();
        }
        assert_eq!(ws.next_candidates.len(), 200);
        assert!(ws.next_candidates.capacity() <= 200);

        // Under a tight ceiling that fits `(64, 12)` but not the grown 256-node workspace,
        // `prepare` shrinks cleanly; below a fresh `(64, 12)` footprint it fails closed.
        let fresh_small = Workspace::new(64, 12).unwrap().allocated_bytes();
        assert!(ws.allocated_bytes() > fresh_small);
        assert_eq!(
            ws.prepare(64, 12, fresh_small - 1).unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        ws.prepare(64, 12, fresh_small).unwrap();
        assert_eq!(ws.max_nodes(), 64);
        assert!(ws.allocated_bytes() <= fresh_small);

        for (n, ef) in [(0, 12), (MAX_ENGINE_NODES + 1, 12), (64, 0)] {
            assert_eq!(
                ws.prepare(n, ef, usize::MAX).unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
        }
    }
}
