//! Decoupled internal graph bodies combining an immutable shared anchor
//! `Arc<InternalBody>`, an immutable `Arc<Graph>` (with embedded `base_keys`),
//! and a lightweight catch-up overlay (`anchor_live` bitset + sorted
//! `overlay_added` SoA).
//!
//! Warm caught-up (`Base + Overlay`) and cold-loaded (`base_to_body`)
//! representations of the same snapshot execute identical tombstone-bridged
//! HNSW search, added-child scoring, and snapshot-determined `Δ_hard` Exact
//! fallback, so routing results do not depend on cache state.

use std::cmp::Ordering;
use std::sync::Arc;

use super::graph::{AllLive, LiveSet};
use super::persistence::{GraphSource, VerifiedGraphPayload, restore_graph_from_bytes};
use super::*;
use crate::api::Metric;
use crate::search::cache::InternalBody;
use crate::search::numeric::compare_finite;
use crate::storage::values::{PartitionHeader, child_entry_digest_u128};

/// One internal graph body at a specific `(cache_epoch, graph_epoch)` snapshot.
///
/// The large `anchor` SoA body and flat-CSR `graph` are shared via `Arc` so
/// `ChildDelta` catch-up at unchanged `graph_epoch` performs zero `GraphChunk`
/// reads and zero full-body copies.
#[derive(Debug)]
pub(crate) struct InternalGraphBody {
    anchor: Arc<InternalBody>,
    kernel: MetricKernel,
    graph: Arc<Graph>,
    /// `Header.graph_epoch` of the bound persisted graph.
    graph_epoch: u64,
    /// Maps each graph base ordinal `v in 0..graph.node_count()` to either
    /// `u16::MAX` (absent from `anchor`) or its slot in `anchor`. Empty only
    /// when `anchor.len() >= usize::from(u16::MAX)`, which always takes the
    /// snapshot-determined `Δ_hard` Exact fallback.
    base_to_anchor: Arc<[u16]>,
    /// Strictly ascending slots in `anchor` whose keys are not in
    /// `graph.base_keys()`.
    anchor_extra_ordinals: Arc<[u32]>,
    /// True iff `base_to_anchor[v] == v as u16` for every `v in 0..n_base`.
    is_identity_base: bool,
    /// Bitset over `0..anchor.len()` (`1` = currently live, `0` = tombstoned).
    anchor_live: Box<[u64]>,
    /// Strictly ascending live children added after `anchor` was formed
    /// (disjoint from `anchor.keys()`).
    overlay_added: InternalBody,
    /// Exact count of base nodes (`0..n_base`) live in this snapshot.
    live_base_count: usize,
    /// Exact count of all live children (`anchor` live + `overlay_added.len()`).
    live_count: usize,
    /// Snapshot `Header.cache_epoch` this body represents.
    cache_epoch: u64,
    /// Snapshot `Header.child_digest` verified over all live children.
    child_digest: [u8; 16],
    /// Tree level (`> 1`).
    level: u32,
    /// Whether Cosine dispersion scoring is active on any live child.
    has_dispersion: bool,
}

impl InternalGraphBody {
    /// Builds a clean zero-drift graph body from an exact build-time
    /// `(children, graph)` pair where `children.keys() == graph.base_keys()`,
    /// bound to the graph published at `header.graph_epoch()`.
    pub(crate) fn prepared_from_body(
        children: Arc<InternalBody>,
        kernel: MetricKernel,
        graph: Arc<Graph>,
        header: PartitionHeader,
    ) -> Result<Self> {
        if children.len() != graph.node_count()
            || children.len() != header.entry_count() as usize
            || children.dimension() != kernel.dimension()
            || header.graph_epoch() == 0
            || children.child_digest() != header.child_digest()
        {
            return Err(corrupt());
        }
        Self::from_aligned_anchor(children, kernel, graph, header)
    }

    /// Restores persisted topology for cold search loading from a
    /// checksum-verified payload and canonically decoded SoA child
    /// projections, aligning `graph.base_keys()` against `children` in one
    /// `O(n)` merge.
    pub(crate) fn restore_from_bytes(
        children: Arc<InternalBody>,
        kernel: MetricKernel,
        source: GraphSource<'_>,
        encoded: &VerifiedGraphPayload,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        if children.dimension() != kernel.dimension() {
            return Err(corrupt());
        }
        children.check_membership(
            source.header.entry_count() as usize,
            source.header.child_digest(),
        )?;
        let graph = restore_graph_from_bytes(source, kernel, encoded, check)?;
        Self::from_aligned_anchor(children, kernel, Arc::new(graph), source.header)
    }

    fn from_aligned_anchor(
        anchor: Arc<InternalBody>,
        kernel: MetricKernel,
        graph: Arc<Graph>,
        header: PartitionHeader,
    ) -> Result<Self> {
        let BaseAlignment {
            base_to_anchor,
            anchor_extra_ordinals,
            live_base_count,
            is_identity_base,
        } = align_graph_to_body(&graph, &anchor)?;
        let anchor_live = all_live_bitset(anchor.len())?;
        let live_count = anchor.len();
        let has_dispersion = kernel.metric() == Metric::Cosine && anchor.has_dispersions();
        let overlay_added = InternalBody::empty(anchor.dimension());
        Ok(Self {
            anchor,
            kernel,
            graph,
            graph_epoch: header.graph_epoch(),
            base_to_anchor,
            anchor_extra_ordinals,
            is_identity_base,
            anchor_live,
            overlay_added,
            live_base_count,
            live_count,
            cache_epoch: header.cache_epoch(),
            child_digest: header.child_digest(),
            level: header.level(),
            has_dispersion,
        })
    }

    /// Advances this cached graph body across a `ChildDelta` window at unchanged
    /// `graph_epoch` without copying `anchor` or reading `GraphChunk`s.
    ///
    /// Fails closed with [`ErrorKind::Corruption`] if any removed key is absent,
    /// any added key collides, or the resulting count or homomorphic
    /// `child_digest` disagrees with `header`.
    pub(crate) fn apply_delta(
        &self,
        net_removed: &[PartitionKey],
        fetched_added: &InternalBody,
        header: PartitionHeader,
    ) -> Result<Self> {
        if header.level() != self.level
            || header.graph_epoch() != self.graph_epoch
            || header.cache_epoch() <= self.cache_epoch
        {
            return Err(corrupt());
        }
        let mut anchor_live = self.anchor_live.clone();
        let mut live_base_count = self.live_base_count;
        // Digest of the live anchor children; the overlay contributes its own
        // homomorphic digest, so only removed anchor children are rehashed.
        let mut anchor_digest = u128::from_be_bytes(self.child_digest)
            .wrapping_sub(u128::from_be_bytes(self.overlay_added.child_digest()));
        let mut removed_overlay = Vec::new();
        for &rm_key in net_removed {
            if let Ok(slot) = self.anchor.keys().binary_search(&rm_key) {
                if !bit_is_set(&anchor_live, slot) {
                    return Err(corrupt());
                }
                clear_bit(&mut anchor_live, slot);
                anchor_digest = anchor_digest.wrapping_sub(child_entry_digest_u128(
                    rm_key,
                    self.anchor.centroid(slot),
                    self.anchor.dispersion(slot),
                ));
                if self.graph.base_keys().binary_search(&rm_key).is_ok() {
                    live_base_count = live_base_count.checked_sub(1).ok_or_else(corrupt)?;
                }
            } else {
                removed_overlay.push(rm_key);
            }
        }
        // Partition Keys are never reused, so added keys cannot match any
        // anchor key, live or tombstoned; overlay collisions fail in the merge.
        for &add_key in fetched_added.keys() {
            if self.anchor.keys().binary_search(&add_key).is_ok() {
                return Err(corrupt());
            }
        }
        let overlay_added = InternalBody::merge_delta(
            self.anchor.dimension(),
            self.overlay_added.iter(),
            self.overlay_added.len(),
            self.overlay_added.child_digest(),
            &removed_overlay,
            fetched_added,
        )?;
        let live_count = self
            .live_count
            .checked_sub(net_removed.len())
            .and_then(|n| n.checked_add(fetched_added.len()))
            .ok_or_else(corrupt)?;
        let child_digest = anchor_digest
            .wrapping_add(u128::from_be_bytes(overlay_added.child_digest()))
            .to_be_bytes();
        if live_count != header.entry_count() as usize || child_digest != header.child_digest() {
            return Err(corrupt());
        }

        let has_dispersion = self.kernel.metric() == Metric::Cosine
            && (self.anchor.has_dispersions() || overlay_added.has_dispersions());
        let next = Self {
            anchor: Arc::clone(&self.anchor),
            kernel: self.kernel,
            graph: Arc::clone(&self.graph),
            graph_epoch: self.graph_epoch,
            base_to_anchor: Arc::clone(&self.base_to_anchor),
            anchor_extra_ordinals: Arc::clone(&self.anchor_extra_ordinals),
            is_identity_base: self.is_identity_base,
            anchor_live,
            overlay_added,
            live_base_count,
            live_count,
            cache_epoch: header.cache_epoch(),
            child_digest,
            level: self.level,
            has_dispersion,
        };
        // If `anchor` was previously `>= u16::MAX` (so `base_to_anchor` was
        // deferred) and deletions shrank the partition back below `u16::MAX`,
        // compact once so HNSW indexing has a populated `base_to_anchor`.
        if next.base_to_anchor.is_empty() && next.live_count < usize::from(u16::MAX) {
            let compacted = Arc::new(next.compact_internal_body()?);
            return Self::from_aligned_anchor(compacted, next.kernel, next.graph, header);
        }
        Ok(next)
    }

    /// Compacts all live entries of `self` into a contiguous `InternalBody`.
    pub(crate) fn compact_internal_body(&self) -> Result<InternalBody> {
        let dim = self.anchor.dimension();
        InternalBody::merge_delta(
            dim,
            self.live_children(),
            self.live_count,
            self.child_digest,
            &[],
            &InternalBody::empty(dim),
        )
    }

    /// Materializes a compacted `Arc<InternalBody>` reflecting `self` after
    /// applying `(net_removed, fetched_added)` and asserting agreement with
    /// `header` (used when `header.graph_epoch()` changed or dropped).
    pub(crate) fn compact_with_delta(
        &self,
        net_removed: &[PartitionKey],
        fetched_added: &InternalBody,
        header: PartitionHeader,
    ) -> Result<Arc<InternalBody>> {
        if header.level() != self.level || header.cache_epoch() < self.cache_epoch {
            return Err(corrupt());
        }
        let body = match self.clean_anchor() {
            Some(anchor) if net_removed.is_empty() && fetched_added.is_empty() => anchor,
            _ => Arc::new(InternalBody::merge_delta(
                self.anchor.dimension(),
                self.live_children(),
                self.live_count,
                self.child_digest,
                net_removed,
                fetched_added,
            )?),
        };
        body.check_membership(header.entry_count() as usize, header.child_digest())?;
        Ok(body)
    }

    /// Iterates every live child `(PartitionKey, centroid, dispersion)` in
    /// strictly ascending `PartitionKey` order with zero allocations.
    pub(crate) fn live_children(&self) -> LiveChildIter<'_> {
        LiveChildIter {
            anchor: &self.anchor,
            anchor_live: &self.anchor_live,
            anchor_slots: None,
            overlay_added: &self.overlay_added,
            ai: 0,
            oi: 0,
        }
    }

    /// Iterates every live child NOT in `graph.base_keys()` in strictly
    /// ascending `PartitionKey` order (live `anchor_extra_ordinals` merged
    /// with `overlay_added`).
    fn live_added(&self) -> LiveChildIter<'_> {
        LiveChildIter {
            anchor_slots: Some(&self.anchor_extra_ordinals),
            ..self.live_children()
        }
    }

    /// Returns the centroid dimension of this internal partition.
    #[must_use]
    pub(crate) fn dimension(&self) -> usize {
        self.anchor.dimension()
    }

    /// Returns a zero-copy `Arc<InternalBody>` when this graph body has no
    /// tombstones or overlay additions, or `None` when compaction is needed.
    #[must_use]
    pub(crate) fn clean_anchor(&self) -> Option<Arc<InternalBody>> {
        if self.live_count == self.anchor.len() && self.overlay_added.is_empty() {
            Some(Arc::clone(&self.anchor))
        } else {
            None
        }
    }

    /// Returns the number of live children in this snapshot.
    #[must_use]
    pub(crate) const fn live_len(&self) -> usize {
        self.live_count
    }

    /// Returns the tree level of this internal partition.
    #[must_use]
    pub(crate) const fn level(&self) -> u32 {
        self.level
    }

    /// Returns the `Header.cache_epoch` represented by this body.
    #[must_use]
    pub(crate) const fn cache_epoch(&self) -> u64 {
        self.cache_epoch
    }

    /// Returns the `Header.graph_epoch` (`GraphDescriptor.epoch`) of the bound graph.
    #[must_use]
    pub(crate) const fn graph_epoch(&self) -> u64 {
        self.graph_epoch
    }

    /// Returns the verified 16-byte homomorphic `child_digest` of live children.
    #[must_use]
    pub(crate) const fn child_digest(&self) -> [u8; 16] {
        self.child_digest
    }

    /// Validated immutable flat-CSR graph topology owned by this body.
    #[must_use]
    pub(crate) fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns whether this cached body matches `header` directly without catch-up.
    #[must_use]
    pub(crate) fn matches_header(&self, header: PartitionHeader) -> bool {
        self.level == header.level()
            && self.cache_epoch == header.cache_epoch()
            && self.graph_epoch == header.graph_epoch()
            && self.live_count == header.entry_count() as usize
            && self.child_digest == header.child_digest()
    }

    /// Returns whether snapshot drift has reached `Δ_hard = max(256, n_base / 8)`
    /// (or zero live base nodes remain), requiring deterministic Exact fallback.
    #[must_use]
    pub(crate) fn is_delta_hard_exact(&self) -> bool {
        let n_base = self.graph.node_count();
        let deleted_base = n_base - self.live_base_count;
        let added_live = self.live_count - self.live_base_count;
        let delta_hard = (n_base / 8).max(256);
        added_live + deleted_base >= delta_hard || self.live_base_count == 0
    }

    /// Exact accounted heap bytes owned by this body for cache budgeting.
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.anchor.heap_bytes())
            .saturating_add(self.overlay_added.heap_bytes())
            .saturating_add(self.graph.resident_bytes())
            .saturating_add(self.base_to_anchor.len().saturating_mul(size_of::<u16>()))
            .saturating_add(
                self.anchor_extra_ordinals
                    .len()
                    .saturating_mul(size_of::<u32>()),
            )
            .saturating_add(self.anchor_live.len().saturating_mul(size_of::<u64>()))
    }

    /// Returns the count of live children NOT in `graph.base_keys()`.
    #[must_use]
    pub(crate) const fn added_live_count(&self) -> usize {
        self.live_count.saturating_sub(self.live_base_count)
    }

    /// Routes `query` over the live children with HNSW (or the
    /// snapshot-determined Exact fallback when `beam >= live_len()` or
    /// `Δ_hard` is reached), writing canonical `(PartitionKey, f64)` results
    /// into `out`.
    ///
    /// [`SearchMode::Query`] uses the index metric and Cosine dispersion
    /// penalty; [`SearchMode::Write`] uses the clustering metric without
    /// dispersion. `scratch` is required only for the HNSW path.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared compile-time specialized dispatch for query and write graph routing"
    )]
    pub(crate) fn search_into(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        mode: SearchMode,
        scratch: Option<&mut Workspace>,
        out: &mut Vec<(PartitionKey, f64)>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Stats> {
        if beam == 0 || ef == 0 || query.len() != self.kernel.dimension() {
            return Err(Error::invalid_argument());
        }
        debug_assert!(query.iter().all(|v| v.is_finite()));
        if self.live_count == 0 {
            out.clear();
            return Ok(Stats::default());
        }

        let is_l2 = uses_l2_kernel(self.kernel, mode);
        let use_dispersion = mode == SearchMode::Query && self.has_dispersion;
        debug_assert!(!use_dispersion || !is_l2);

        match (is_l2, use_dispersion) {
            (true, _) => self.search_specialized::<true, false>(
                query,
                beam,
                ef,
                scratch,
                out,
                check,
            ),
            (false, false) => self.search_specialized::<false, false>(
                query,
                beam,
                ef,
                scratch,
                out,
                check,
            ),
            (false, true) => self.search_specialized::<false, true>(
                query,
                beam,
                ef,
                scratch,
                out,
                check,
            ),
        }
    }

    fn search_specialized<const IS_L2: bool, const HAS_DISPERSION: bool>(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        scratch: Option<&mut Workspace>,
        out: &mut Vec<(PartitionKey, f64)>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Stats> {
        let live_n = self.live_count;
        let target_beam = beam.min(live_n);
        if target_beam >= live_n || self.is_delta_hard_exact() {
            // Deterministic Exact fallback over all live children in ascending PartitionKey order.
            check()?;
            out.clear();
            out.try_reserve_exact(live_n).map_err(|_| limit())?;
            for (count, (key, centroid, dispersion)) in self.live_children().enumerate() {
                if count.is_multiple_of(64) {
                    check()?;
                }
                let d = eval_centroid_soa::<IS_L2, HAS_DISPERSION>(
                    query,
                    centroid,
                    dispersion,
                    );
                if !d.is_finite() {
                    return Err(Error::invalid_argument());
                }
                out.push((key, d));
            }
            if out.len() > target_beam {
                out.sort_unstable_by(compare_scored_child);
                out.truncate(target_beam);
            }
            check()?;
            return Ok(Stats {
                distances: live_n,
                visits: 0,
            });
        }

        let scratch = scratch.ok_or_else(Error::invalid_argument)?;
        let n_base = self.graph.node_count();
        let deleted_base = n_base - self.live_base_count;
        let added_live = live_n - self.live_base_count;
        let base_keys = self.graph.base_keys();
        let mut stats = if deleted_base == 0 && self.is_identity_base {
            let distance = SoaDistance::<IS_L2, HAS_DISPERSION> {
                body: &self.anchor,
                query,
            };
            self.graph.search_into_live(
                ef,
                target_beam,
                self.live_base_count,
                &AllLive,
                &distance,
                check,
                scratch,
                out,
                |node, dist| (base_keys[node as usize], dist),
            )?
        } else if deleted_base == 0 {
            let distance = MappedSoaDistance::<IS_L2, HAS_DISPERSION> {
                body: &self.anchor,
                base_to_anchor: &self.base_to_anchor,
                query,
            };
            self.graph.search_into_live(
                ef,
                target_beam,
                self.live_base_count,
                &AllLive,
                &distance,
                check,
                scratch,
                out,
                |node, dist| (base_keys[node as usize], dist),
            )?
        } else {
            let live = AnchorLive {
                base_to_anchor: &self.base_to_anchor,
                anchor_live: &self.anchor_live,
            };
            let distance = MappedSoaDistance::<IS_L2, HAS_DISPERSION> {
                body: &self.anchor,
                base_to_anchor: &self.base_to_anchor,
                query,
            };
            self.graph.search_into_live(
                ef,
                target_beam,
                self.live_base_count,
                &live,
                &distance,
                check,
                scratch,
                out,
                |node, dist| (base_keys[node as usize], dist),
            )?
        };

        if added_live > 0 {
            out.try_reserve(added_live).map_err(|_| limit())?;
            let mut scored = 0_usize;
            for (key, centroid, dispersion) in self.live_added() {
                if scored.is_multiple_of(64) {
                    check()?;
                }
                scored += 1;
                let d = eval_centroid_soa::<IS_L2, HAS_DISPERSION>(
                    query,
                    centroid,
                    dispersion,
                    );
                if !d.is_finite() {
                    return Err(Error::invalid_argument());
                }
                out.push((key, d));
            }
            debug_assert_eq!(scored, added_live);
            stats.distances = stats.distances.saturating_add(scored);
        }

        if deleted_base > 0 || added_live > 0 {
            out.sort_unstable_by(compare_scored_child);
            if out.len() > target_beam {
                out.truncate(target_beam);
            }
        }
        Ok(stats)
    }
}

/// Zero-allocation iterator over live `(PartitionKey, centroid, dispersion)`
/// children of an [`InternalGraphBody`] in strictly ascending `PartitionKey`
/// order, merging live anchor slots with `overlay_added`.
///
/// Anchor slots are either every slot of `anchor` or, when `anchor_slots` is
/// set, only those strictly ascending slots (the non-base extras).
pub(crate) struct LiveChildIter<'a> {
    anchor: &'a InternalBody,
    anchor_live: &'a [u64],
    anchor_slots: Option<&'a [u32]>,
    overlay_added: &'a InternalBody,
    /// Cursor into `anchor_slots` (or `anchor` when `anchor_slots` is `None`).
    ai: usize,
    oi: usize,
}

impl LiveChildIter<'_> {
    /// Advances `ai` past tombstoned slots and returns the next live anchor slot.
    #[inline]
    fn peek_anchor_slot(&mut self) -> Option<usize> {
        loop {
            let slot = match self.anchor_slots {
                Some(slots) => *slots.get(self.ai)? as usize,
                None if self.ai < self.anchor.len() => self.ai,
                None => return None,
            };
            if bit_is_set(self.anchor_live, slot) {
                return Some(slot);
            }
            self.ai += 1;
        }
    }
}

impl<'a> Iterator for LiveChildIter<'a> {
    type Item = (PartitionKey, &'a [f32], f64);

    fn next(&mut self) -> Option<Self::Item> {
        let (anchor, overlay) = (self.anchor, self.overlay_added);
        let take_overlay = |slot: usize, ok: PartitionKey| {
            debug_assert_ne!(anchor.keys()[slot], ok);
            anchor.keys()[slot] > ok
        };
        match (self.peek_anchor_slot(), overlay.keys().get(self.oi)) {
            (Some(slot), Some(&ok)) if take_overlay(slot, ok) => {}
            (Some(slot), _) => {
                self.ai += 1;
                return Some((
                    anchor.keys()[slot],
                    anchor.centroid(slot),
                    anchor.dispersion(slot),
                ));
            }
            (None, Some(_)) => {}
            (None, None) => return None,
        }
        let idx = self.oi;
        self.oi += 1;
        Some((
            overlay.keys()[idx],
            overlay.centroid(idx),
            overlay.dispersion(idx),
        ))
    }
}

/// Liveness predicate over `base_to_anchor` + `anchor_live`.
struct AnchorLive<'a> {
    base_to_anchor: &'a [u16],
    anchor_live: &'a [u64],
}

impl LiveSet for AnchorLive<'_> {
    const HAS_TOMBSTONES: bool = true;

    #[inline]
    fn is_live(&self, node: u16) -> bool {
        let slot = self.base_to_anchor[usize::from(node)];
        slot != u16::MAX && bit_is_set(self.anchor_live, usize::from(slot))
    }
}

#[inline]
fn compare_scored_child(a: &(PartitionKey, f64), b: &(PartitionKey, f64)) -> Ordering {
    compare_finite(a.1, b.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn bit_is_set(words: &[u64], idx: usize) -> bool {
    (words[idx / 64] & (1_u64 << (idx % 64))) != 0
}

#[inline]
fn clear_bit(words: &mut [u64], idx: usize) {
    words[idx / 64] &= !(1_u64 << (idx % 64));
}

fn all_live_bitset(len: usize) -> Result<Box<[u64]>> {
    let words = len.div_ceil(64);
    let mut bits = reserved_vec::<u64>(words)?;
    bits.resize(words, u64::MAX);
    let rem = len % 64;
    if rem != 0
        && let Some(last) = bits.last_mut()
    {
        *last = (1_u64 << rem) - 1;
    }
    Ok(bits.into_boxed_slice())
}

/// Result of aligning `graph.base_keys()` against an `InternalBody`.
struct BaseAlignment {
    base_to_anchor: Arc<[u16]>,
    anchor_extra_ordinals: Arc<[u32]>,
    live_base_count: usize,
    is_identity_base: bool,
}

/// Single `O(n_base + live_n)` merge aligning `graph.base_keys()` against `body.keys()`.
fn align_graph_to_body(graph: &Graph, body: &InternalBody) -> Result<BaseAlignment> {
    let base_keys = graph.base_keys();
    let body_keys = body.keys();
    let can_index_u16 = body_keys.len() < usize::from(u16::MAX);
    let mut base_to_anchor = if can_index_u16 {
        let mut v = reserved_vec::<u16>(base_keys.len())?;
        v.resize(base_keys.len(), u16::MAX);
        v
    } else {
        Vec::new()
    };
    let mut extra = Vec::new();
    let mut live_base_count = 0_usize;
    let mut is_identity_base = can_index_u16;
    let (mut gi, mut bi) = (0_usize, 0_usize);
    while gi < base_keys.len() && bi < body_keys.len() {
        match base_keys[gi].cmp(&body_keys[bi]) {
            Ordering::Equal => {
                if can_index_u16 {
                    base_to_anchor[gi] = bi as u16;
                }
                if gi != bi {
                    is_identity_base = false;
                }
                live_base_count += 1;
                gi += 1;
                bi += 1;
            }
            Ordering::Less => {
                is_identity_base = false;
                gi += 1;
            }
            Ordering::Greater => {
                if can_index_u16 {
                    extra.push(bi as u32);
                }
                bi += 1;
            }
        }
    }
    if gi < base_keys.len() {
        is_identity_base = false;
    }
    if can_index_u16 {
        while bi < body_keys.len() {
            extra.push(bi as u32);
            bi += 1;
        }
    }
    Ok(BaseAlignment {
        base_to_anchor: Arc::from(base_to_anchor.into_boxed_slice()),
        anchor_extra_ordinals: Arc::from(extra.into_boxed_slice()),
        live_base_count,
        is_identity_base,
    })
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
