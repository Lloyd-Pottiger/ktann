//! Owns deterministic beam selection, selected-edge uniqueness, and internal routing.
//!
//! Ordinary searches use bounded top-B beams; filtered searches retain branches
//! (and, under `RoutingMode::PartitionLocalHnsw`, fallback parent references) until
//! each tree reaches its effective-leaf target. Per ADR 0019, incoming-edge
//! uniqueness and cycle detection run fail-closed on partitions selected into
//! the active frontier (roots and promoted children) without scanning
//! thousands of unvisited siblings.

use std::cmp::{Ordering, Reverse};
use std::collections::btree_map::Entry as BTreeEntry;
use std::collections::{BTreeMap, BinaryHeap, HashSet};
use std::num::NonZeroU32;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::cache::graph::{BatchMemory, GraphRead, QueryWorkspace};
use crate::search::cache::{CachedBody, InternalLiveView};
use crate::search::numeric::compare_finite;
use crate::search::{CoopBudget, beam_width};
use crate::storage::keys::TreeKey;
use crate::storage::values::PartitionHeader;

use super::VisitContext;
use super::partition::PreparedVisit;

/// Minimum speculative leaf-wave floor during `EffectiveLeaves` refill waves
/// (bounded by `leaf_beam` and remaining partition visits) to prevent geometric
/// wave collapse (`192 -> 96 -> 48 -> ... -> 1`) on moderate-selectivity filters.
const MIN_EFFECTIVE_LEAF_WAVE: u32 = 16;

/// Minimum upper-level parent count promoted per `EffectiveLeaves` refill wave
/// once leaves have been visited (bounded by the level's fanout-aware beam).
/// Batches wide internal misses per wave without re-expanding a full upper beam.
const MIN_EFFECTIVE_UPPER_REFILL: u32 = 2;

/// Fixed-point unit representing one full effective leaf (`1.0`).
pub(super) const CREDIT_SCALE: u64 = 1_024;

/// Deterministic fixed-point concave credit for a scanned leaf with `eligible`
/// SQL `TRUE` entries out of `total` entries under `min_leaf` floor.
///
/// Computes `floor(CREDIT_SCALE * (m / denom)^(5/16))` via exact integer square
/// roots (`u128::isqrt`), where `denom = max(total, min_leaf, 1)` and
/// `m = min(eligible, denom)`. Leaves meeting at least 95% of `denom` earn full
/// `CREDIT_SCALE` credit so high-selectivity filters (such as 99% matches)
/// finish in Wave 1 without spurious refill waves, while sparse underfull
/// leaves stay damped by `min_leaf`. Any leaf with `eligible >= 1` earns at
/// least `1` unit of credit.
pub(super) fn leaf_credit(eligible: usize, total: usize, min_leaf: u32) -> u64 {
    if eligible == 0 {
        return 0;
    }
    let denom = (total as u64).max(u64::from(min_leaf)).max(1);
    let m = (eligible as u64).min(denom);
    if m.saturating_mul(20) >= denom.saturating_mul(19) {
        return CREDIT_SCALE;
    }
    // Exact integer `(m / denom)^(5/16) = (m / denom)^(1/4) * (m / denom)^(1/16)`
    // in Q64/Q32 fixed point using four `u128::isqrt` calls (no libm `powf`).
    let r64 = (u128::from(m) << 64) / u128::from(denom);
    let r_half = r64.isqrt();
    let r_qtr = (r_half << 32).isqrt();
    let r_eighth = (r_qtr << 32).isqrt();
    let r_16th = (r_eighth << 32).isqrt();
    const _: () = assert!(CREDIT_SCALE == (1 << 10));
    let scaled = ((r_qtr * r_16th) >> 54) as u64;
    scaled.clamp(1, CREDIT_SCALE)
}

/// One queued frontier partition.
///
/// The active frontier order key is `(routing distance, tree, partition)`.
///
/// `expected_level` is the persistent level the referencing edge established —
/// `None` for a tree root — and the visited Header must agree. The active
/// frontier contains only the selected beam for one wave; roots bypass the
/// beam.
#[derive(Clone, Copy, Debug)]
pub(super) struct FrontierEntry {
    pub(super) distance: f64,
    pub(super) partition: PartitionKey,
    pub(super) tree: u32,
    pub(super) expected_level: Option<NonZeroU32>,
}

const _: () = assert!(size_of::<FrontierEntry>() == 24);

impl FrontierEntry {
    /// Returns whether this entry represents a tree root without an incoming edge.
    #[inline]
    pub(super) const fn is_root(self) -> bool {
        self.expected_level.is_none()
    }

    /// Returns whether the referencing edge proves this entry is a level-1 leaf.
    #[inline]
    pub(super) const fn is_leaf(self) -> bool {
        match self.expected_level {
            Some(level) => level.get() == 1,
            None => false,
        }
    }
}

impl Ord for FrontierEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Every queued distance is validated finite, so IEEE comparison with
        // the -0.0/+0.0 tie falling through to the stable keys is total.
        compare_finite(self.distance, other.distance)
            .then_with(|| self.tree.cmp(&other.tree))
            .then_with(|| self.partition.cmp(&other.partition))
    }
}

impl PartialOrd for FrontierEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for FrontierEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for FrontierEntry {}

/// One batch of funded frontier entries selected by [`Frontier::next_batch`].
#[derive(Clone, Copy)]
pub(super) struct BatchKind {
    /// `true` only for promoted `EffectiveLeaves` waves (never for roots or
    /// `TopB` beams).
    pub(super) allow_early_stop: bool,
}

/// An HNSW-routed internal parent retained for lazy Exact fallback when
/// filtered `PartitionLocalHnsw` routing exhausts HNSW's returned children
/// before reaching `leaf_beam` effective leaves.
pub(super) struct HnswFallbackParent {
    pub(super) entry: FrontierEntry,
    pub(super) header: PartitionHeader,
    /// Sorted child Partition Keys already emitted by this parent's HNSW pass,
    /// skipped during Exact fallback so real multi-parent DAG duplicates from
    /// distinct parents still fail closed as `Corruption`.
    pub(super) hnsw_emitted: Vec<PartitionKey>,
}

impl HnswFallbackParent {
    fn heap_bytes(&self) -> usize {
        size_of::<Self>().saturating_add(
            self.hnsw_emitted
                .capacity()
                .saturating_mul(size_of::<PartitionKey>()),
        )
    }
}

/// Pending traversal work and the identities of every frontier-admitted partition.
pub(super) struct Frontier {
    /// Descending-sorted active frontier (nearest/smallest entry at the back for
    /// O(1) `.last()` / `.pop()` with zero heap sifting).
    frontier: Vec<FrontierEntry>,
    /// Pending children grouped by `(level, tree)` for either top-B or
    /// filtered effective-leaf promotion.
    pending: PendingLevels,
    /// Every `(tree, partition)` admitted into the active frontier: roots and
    /// promoted children. A second incoming edge to any admitted partition (or
    /// a cycle back to an ancestor) is `Corruption`.
    referenced: HashSet<(u32, PartitionKey)>,
    /// Query-owned reusable native HNSW scratch shared across internal visits.
    workspace: QueryWorkspace,
}

impl Frontier {
    /// Seeds the frontier with every eligible tree's authoritative root
    /// (`roots[i]`) in descending order so tree `0` pops first in O(1).
    pub(super) fn seed(
        trees: &[TreeKey],
        roots: &[PartitionKey],
        max_internal: u32,
    ) -> Result<Self> {
        debug_assert_eq!(trees.len(), roots.len());
        let mut frontier = Vec::new();
        frontier
            .try_reserve_exact(trees.len())
            .map_err(|_| limit())?;
        let mut referenced = HashSet::new();
        referenced.try_reserve(trees.len()).map_err(|_| limit())?;
        for (ordinal, &root) in roots.iter().enumerate().rev() {
            let ordinal =
                u32::try_from(ordinal).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            // Tree ordinals are unique within one enumeration, so the root
            // reference is always new.
            referenced.insert((ordinal, root));
            frontier.push(FrontierEntry {
                distance: 0.0,
                partition: root,
                tree: ordinal,
                expected_level: None,
            });
        }
        Ok(Self {
            frontier,
            pending: PendingLevels::top_b(max_internal),
            referenced,
            workspace: QueryWorkspace::default(),
        })
    }

    /// Returns whether the active frontier currently has no queued entries.
    pub(super) fn frontier_is_empty(&self) -> bool {
        self.frontier.is_empty()
    }

    fn drain_tail(&mut self, count: usize, out: &mut Vec<FrontierEntry>) {
        out.clear();
        let start = self.frontier.len() - count;
        out.extend(self.frontier.drain(start..).rev());
    }

    /// Selects the next funded batch in deterministic order into `out`.
    ///
    /// Roots and non-root partitions (both leaves and internals, including
    /// `PartitionLocalHnsw` internals) coalesce into one unified metadata wave
    /// bounded by `min(PARTITION_METADATA_BATCH, remaining)`.
    pub(super) fn next_batch(
        &mut self,
        remaining: u32,
        out: &mut Vec<FrontierEntry>,
    ) -> Result<Option<BatchKind>> {
        if remaining == 0 {
            return Ok(None);
        }
        if self.frontier.is_empty() {
            self.pending
                .promote(&mut self.frontier, &mut self.referenced, remaining)?;
        }
        let Some(&first) = self.frontier.last() else {
            return Ok(None);
        };
        let is_root = first.is_root();
        let limit = super::PARTITION_METADATA_BATCH.min(remaining as usize);
        let count = self
            .frontier
            .iter()
            .rev()
            .take(limit)
            .take_while(|entry| entry.is_root() == is_root)
            .count();
        self.drain_tail(count, out);
        Ok(Some(BatchKind {
            allow_early_stop: !is_root && self.pending.retains_branches(),
        }))
    }

    /// Includes selected children and deferred HNSW fallback parents not yet
    /// promoted to the active depth.
    pub(super) fn has_pending(&self) -> bool {
        !self.frontier.is_empty() || self.pending.has_work()
    }

    /// Enables predicate-aware branch retention before the first visit.
    pub(super) fn enable_continuation(
        &mut self,
        leaf_beam: u32,
        trees: usize,
        visits: u32,
    ) -> Result<()> {
        let max_internal = self.pending.max_internal;
        self.pending = PendingLevels::effective_leaves(leaf_beam, max_internal, trees, visits)?;
        Ok(())
    }

    /// Whether leaf eligibility controls continued exploration for each tree.
    pub(super) fn retains_branches(&self) -> bool {
        self.pending.retains_branches()
    }

    /// Returns whether `tree` has already satisfied its `EffectiveLeaves` target.
    pub(super) fn is_tree_satisfied(&self, tree: u32) -> bool {
        self.pending.is_tree_satisfied(tree)
    }

    /// Returns remaining effective-leaf credit needed for `tree` (`u64::MAX` in `TopB`).
    pub(super) fn remaining_effective_allowance(&self, tree: u32) -> u64 {
        self.pending.remaining_effective_allowance(tree)
    }

    /// Returns the deterministic per-filtered-leaf credit estimate for `tree`,
    /// snapshotted before a sub-batch's `prepare_visit` calls advance `leaf_visits`.
    pub(super) fn estimated_may_match_credit(&self, tree: u32) -> u64 {
        self.pending.estimated_may_match_credit(tree)
    }

    /// Records one visited leaf (whether empty or scanned) for adaptive refill
    /// wave sizing and anti-starvation parent expansion.
    pub(super) fn record_leaf_visit(&mut self, tree: u32) {
        self.pending.record_leaf_visit(tree);
    }

    /// Credits an admitted leaf with exact predicate matches, before rough scoring,
    /// and immediately evicts completed-tree buckets, fallback parents, and
    /// unvisited non-mandatory active-frontier entries.
    pub(super) fn record_effective_leaf(&mut self, tree: u32, credit: u64) {
        self.pending.record_effective_leaf(tree, credit);
        if self.pending.is_tree_satisfied(tree) {
            self.frontier.retain(|entry| entry.tree != tree);
        }
    }

    /// Extracts any lazy HNSW fallback parents that must now be scanned via
    /// Exact routing because their HNSW-selected children ran dry while the
    /// owning tree still needs more effective leaves.
    pub(super) fn take_needed_fallback_parents(&mut self) -> Vec<HnswFallbackParent> {
        self.pending.take_needed_fallback_parents()
    }

    pub(super) fn total_retained_bytes(
        &self,
        context: &VisitContext<'_>,
        children: usize,
        cap: usize,
    ) -> Result<usize> {
        self.routing_bytes(children, cap)?
            .checked_add(context.input_bytes)
            .ok_or_else(limit)
    }

    /// Bounds retained routing and candidate state against `routing_working_bytes`,
    /// independently of Partition Cache retention.
    pub(super) fn check_retained(
        &self,
        context: &VisitContext<'_>,
        children: usize,
        cap: usize,
    ) -> Result<()> {
        if self.total_retained_bytes(context, children, cap)?
            > context.execution.working_byte_limit()
        {
            return Err(limit());
        }
        Ok(())
    }

    fn fallback_entry_bytes(&self, emitted: usize) -> usize {
        if self.retains_branches() {
            size_of::<HnswFallbackParent>()
                .saturating_add(emitted.saturating_mul(size_of::<PartitionKey>()))
        } else {
            0
        }
    }

    /// Exact single-parent retained bytes for one local-graph visit.
    fn graph_retained_bytes(
        &self,
        context: &VisitContext<'_>,
        header: &PartitionHeader,
        remaining: u32,
    ) -> Result<usize> {
        let child_level = child_level_of(header)?;
        let beam = beam_width(
            context.request.leaf_beam,
            child_level.get(),
            context.max_internal(),
        ) as usize;
        let cap = self
            .pending
            .cap_for(child_level.get(), context.request.leaf_beam, remaining);
        let emitted = (header.entry_count() as usize).min(beam);
        self.total_retained_bytes(context, emitted, cap)?
            .checked_add(self.fallback_entry_bytes(emitted))
            .ok_or_else(limit)
    }

    /// Working-memory bounds for [`crate::search::cache::graph::GraphBatch::next_read`]
    /// from exact current retained state plus conservative per-parent growth.
    pub(super) fn graph_batch_memory(
        &self,
        context: &VisitContext<'_>,
        header: &PartitionHeader,
        max_nodes: usize,
        remaining: u32,
        max_run: usize,
    ) -> Result<BatchMemory> {
        let retained_now = self.graph_retained_bytes(context, header, remaining)?;
        let max_emitted = (context.request.leaf_beam as usize).min(max_nodes);
        let cap_max = self
            .pending
            .cap_for(1, context.request.leaf_beam, remaining);
        let fallback = self.fallback_entry_bytes(max_emitted);
        // Bound existing-bucket doubling once in the base and each extra parent's
        // bucket/fallback growth per step; saturation falls back to 1-at-a-time.
        let batch_base_retained = self
            .total_retained_bytes(context, max_emitted, cap_max)
            .unwrap_or(usize::MAX)
            .saturating_add(fallback)
            .saturating_add(
                self.pending
                    .pending_capacity
                    .saturating_mul(size_of::<FrontierEntry>()),
            );
        let per_parent_growth = max_emitted
            .saturating_mul(2)
            .saturating_add(4)
            .saturating_mul(size_of::<FrontierEntry>())
            .saturating_add(size_of::<((u32, u32), PendingBucket)>() + 32)
            .saturating_add(fallback);
        Ok(BatchMemory {
            working_limit: context.execution.working_byte_limit(),
            retained_now,
            batch_base_retained,
            per_parent_growth,
            workspace_bytes: self.workspace.allocated_bytes(),
            max_run,
        })
    }

    /// Exposes one internal partition's local-HNSW candidates to the next depth.
    ///
    /// Under filtered `PartitionLocalHnsw` routing (`self.retains_branches()`),
    /// when HNSW returns fewer children than `header.entry_count()`, retains a
    /// lightweight [`HnswFallbackParent`] so Exact fallback can inspect the
    /// remaining children ONLY if the HNSW leaves run dry before hitting
    /// `leaf_beam` effective leaves.
    pub(super) async fn visit_graph(
        &mut self,
        context: &VisitContext<'_>,
        visit: &PreparedVisit<'_>,
        read: GraphRead,
        remaining: u32,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let entry = visit.entry;
        let header = &visit.header;
        let ef_search = context.request.ef_search;
        let retain_fallback = self.retains_branches();
        let child_level = child_level_of(header)?;
        let beam = beam_width(
            context.request.leaf_beam,
            child_level.get(),
            context.max_internal(),
        ) as usize;
        let cap = self
            .pending
            .cap_for(child_level.get(), context.request.leaf_beam, remaining);
        self.workspace = context
            .execution
            .route_search_graph_read(
                context.cache,
                read,
                context.routing_query,
                beam,
                ef_search,
                std::mem::take(&mut self.workspace),
            )
            .await?;
        let emitted_count = self.workspace.candidates().len();
        if emitted_count == 0 {
            return Ok(());
        }
        let Self {
            pending, workspace, ..
        } = self;
        let Some((bucket, before)) = pending.open_bucket(child_level.get(), entry.tree) else {
            return Ok(());
        };
        let mut hnsw_emitted = if retain_fallback && emitted_count < header.entry_count() as usize {
            let mut ids = Vec::new();
            ids.try_reserve_exact(emitted_count).map_err(|_| limit())?;
            Some(ids)
        } else {
            None
        };
        let mut uncharged = 0_usize;
        if let Some(mut writer) = bucket.writer(cap) {
            for &(child, distance) in workspace.candidates() {
                if uncharged >= 64 {
                    coop.consume(uncharged * 64, &|| context.execution.checkpoint())
                        .await?;
                    uncharged = 0;
                }
                if let Some(ids) = &mut hnsw_emitted {
                    ids.push(child);
                }
                writer.push(distance, child, entry.tree, child_level)?;
                uncharged += 1;
            }
        }
        let (after, empty) = (bucket.capacity(), bucket.is_empty());
        pending.close_bucket((child_level.get(), entry.tree), before, after, empty);
        if uncharged > 0 {
            coop.consume(uncharged * 64, &|| context.execution.checkpoint())
                .await?;
        }
        if let Some(mut ids) = hnsw_emitted {
            ids.sort_unstable();
            self.pending.push_fallback_parent(
                child_level.get(),
                entry.tree,
                HnswFallbackParent {
                    entry,
                    header: *header,
                    hnsw_emitted: ids,
                },
            )?;
        }
        Ok(())
    }

    /// Exact routing over contiguous SoA Child Entries; reuses cached
    /// `InternalGraph` projections on warm hits without touching graph records.
    ///
    /// When `skip_sorted` is non-empty (lazy Exact fallback for an HNSW-routed
    /// parent), children already emitted by this same parent's HNSW pass are
    /// skipped so duplicate edges from *other* parents still fail closed.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal routing helper avoids allocating a wrapper struct on the hot path"
    )]
    pub(super) async fn visit_internal(
        &mut self,
        context: &VisitContext<'_>,
        tree: u32,
        header: &PartitionHeader,
        body: &CachedBody,
        remaining: u32,
        skip_sorted: &[PartitionKey],
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let child_level = child_level_of(header)?;
        let view = body.internal_live_view(*header, context.kernel.dimension())?;
        let n = view.len();
        let cap = self
            .pending
            .cap_for(child_level.get(), context.request.leaf_beam, remaining);
        self.check_retained(context, n, cap)?;
        #[cfg(feature = "benchmark")]
        ::metrics::counter!("ktann.routing.distances").increment(n as u64);
        if n == 0 {
            return Ok(());
        }
        debug_assert!(skip_sorted.windows(2).all(|pair| pair[0] <= pair[1]));
        let query = context.routing_query;
        let kernel = context.kernel;
        let child_work = 64 + kernel.dimension().saturating_mul(2);
        let Some((bucket, before)) = self.pending.open_bucket(child_level.get(), tree) else {
            return Ok(());
        };
        let mut uncharged = 0_usize;
        if let Some(mut writer) = bucket.writer(cap) {
            let mut skip_idx = 0_usize;
            match view {
                InternalLiveView::Contiguous(flat) => {
                    const DOT_TILE: usize = 64;
                    let mut dots = [0_i32; DOT_TILE];
                    let dim = flat.dimension();
                    let keys = flat.keys();
                    let codes = flat.codes();
                    let scales = flat.scales();
                    let norms = flat.code_norms();
                    let has_disp = flat.has_dispersions();
                    let has_skip = !skip_sorted.is_empty();
                    let mut start = 0_usize;
                    while start < n {
                        if uncharged >= DOT_TILE {
                            coop.consume(uncharged * child_work, &|| {
                                context.execution.checkpoint()
                            })
                            .await?;
                            uncharged = 0;
                        }
                        let end = (start + DOT_TILE).min(n);
                        let count = end - start;
                        query.dot_batch(&codes[start * dim..end * dim], &mut dots[..count]);
                        for (j, &dot) in dots[..count].iter().enumerate() {
                            let idx = start + j;
                            let partition = keys[idx];
                            if has_skip {
                                while skip_idx < skip_sorted.len()
                                    && skip_sorted[skip_idx] < partition
                                {
                                    skip_idx += 1;
                                }
                                if skip_idx < skip_sorted.len()
                                    && skip_sorted[skip_idx] == partition
                                {
                                    skip_idx += 1;
                                    continue;
                                }
                            }
                            let distance = kernel.routing_distance_from_dot(
                                query,
                                scales[idx],
                                norms[idx],
                                dot,
                            );
                            let score = if has_disp {
                                kernel.leaf_routing_score(distance, flat.dispersion(idx))
                            } else {
                                distance
                            };
                            writer.push(score, partition, tree, child_level)?;
                        }
                        uncharged += count;
                        start = end;
                    }
                }
                InternalLiveView::Iter { iter, .. } => {
                    for (partition, centroid, dispersion) in iter {
                        if uncharged >= 64 {
                            coop.consume(uncharged * child_work, &|| {
                                context.execution.checkpoint()
                            })
                            .await?;
                            uncharged = 0;
                        }
                        while skip_idx < skip_sorted.len() && skip_sorted[skip_idx] < partition {
                            skip_idx += 1;
                        }
                        if skip_idx < skip_sorted.len() && skip_sorted[skip_idx] == partition {
                            skip_idx += 1;
                            uncharged += 1;
                            continue;
                        }
                        let distance = kernel.routing_distance_code(query, centroid);
                        let score = kernel.leaf_routing_score(distance, dispersion);
                        writer.push(score, partition, tree, child_level)?;
                        uncharged += 1;
                    }
                }
            }
        }
        let (after, empty) = (bucket.capacity(), bucket.is_empty());
        self.pending
            .close_bucket((child_level.get(), tree), before, after, empty);
        if uncharged > 0 {
            coop.consume(uncharged * child_work, &|| context.execution.checkpoint())
                .await?;
        }
        Ok(())
    }

    /// O(1) working-memory bound for retained frontier, pending buckets,
    /// selected-edge reference set, and growth for up to `min(children, cap)`
    /// newly admitted candidates.
    fn routing_bytes(&self, children: usize, cap: usize) -> Result<usize> {
        let admitted = children.min(cap);
        let identities = self
            .referenced
            .len()
            .checked_add(admitted)
            .ok_or_else(limit)?
            .max(self.referenced.capacity())
            .checked_next_power_of_two()
            .ok_or_else(limit)?;
        // HashSet slot payload + 1 control byte, doubled for transient growth.
        let referenced_bytes = identities
            .checked_mul(2 * (size_of::<(u32, PartitionKey)>() + 1))
            .ok_or_else(limit)?;
        let existing_entries = self
            .frontier
            .capacity()
            .checked_add(self.pending.pending_capacity)
            .ok_or_else(limit)?;
        // Account for up to 2x transient buffer coexistence while one bucket grows.
        let entry_bytes = admitted
            .checked_mul(2)
            .and_then(|growth| existing_entries.checked_add(growth))
            .and_then(|entries| entries.checked_mul(size_of::<FrontierEntry>()))
            .ok_or_else(limit)?;
        let bucket_overhead = self
            .pending
            .buckets
            .len()
            .checked_add(1)
            .and_then(|buckets| buckets.checked_mul(size_of::<((u32, u32), PendingBucket)>() + 32))
            .ok_or_else(limit)?;
        referenced_bytes
            .checked_add(entry_bytes)
            .and_then(|bytes| bytes.checked_add(bucket_overhead))
            .and_then(|bytes| bytes.checked_add(self.pending.policy_bytes()))
            .ok_or_else(limit)
    }
}

/// Per-tree progress counters for `EffectiveLeaves` filtered continuation.
///
/// `effective_credit` and `wasted_credit_since_expand` are in fixed-point
/// units of [`CREDIT_SCALE`] (`1.0` full leaf = `CREDIT_SCALE`).
#[derive(Clone, Copy, Default)]
struct TreeProgress {
    effective_credit: u64,
    leaf_visits: u32,
    wasted_credit_since_expand: u64,
}

/// Filtered continuation state retained across waves until each tree reaches
/// its `leaf_beam * CREDIT_SCALE` effective-leaf target.
struct EffectiveLeavesState {
    trees: Vec<TreeProgress>,
    leaf_beam: u32,
    target_credit: u64,
    visit_limit: usize,
    /// HNSW-routed parents keyed by `(child_level, tree)` awaiting lazy
    /// Exact fallback if HNSW leaves run dry before `leaf_beam`.
    fallback_parents: BTreeMap<(u32, u32), Vec<HnswFallbackParent>>,
    fallback_bytes: usize,
}

impl EffectiveLeavesState {
    fn new(leaf_beam: u32, tree_count: usize, visit_limit: u32) -> Result<Self> {
        let mut trees = Vec::new();
        trees.try_reserve_exact(tree_count).map_err(|_| limit())?;
        trees.resize(tree_count, TreeProgress::default());
        Ok(Self {
            trees,
            leaf_beam,
            target_credit: u64::from(leaf_beam).saturating_mul(CREDIT_SCALE),
            visit_limit: visit_limit as usize,
            fallback_parents: BTreeMap::new(),
            fallback_bytes: 0,
        })
    }

    #[inline]
    fn is_satisfied(&self, tree: u32) -> bool {
        self.trees[tree as usize].effective_credit >= self.target_credit
    }

    #[inline]
    fn remaining_allowance(&self, tree: u32) -> u64 {
        self.target_credit
            .saturating_sub(self.trees[tree as usize].effective_credit)
    }

    #[inline]
    fn remaining_min_leaves(&self, tree: u32) -> usize {
        self.remaining_allowance(tree).div_ceil(CREDIT_SCALE) as usize
    }

    #[inline]
    fn estimated_may_match_credit(&self, tree: u32) -> u64 {
        let progress = self.trees[tree as usize];
        if progress.leaf_visits == 0 {
            return CREDIT_SCALE;
        }
        if progress.effective_credit > 0 {
            (progress.effective_credit / u64::from(progress.leaf_visits)).max(1)
        } else {
            (CREDIT_SCALE / u64::from(progress.leaf_visits).max(2)).max(1)
        }
    }

    fn pop_nearest_fallback_parent(&mut self, key: &(u32, u32)) -> Option<HnswFallbackParent> {
        let BTreeEntry::Occupied(mut entry) = self.fallback_parents.entry(*key) else {
            return None;
        };
        let parents = entry.get_mut();
        let (min_idx, _) = parents
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| left.entry.cmp(&right.entry))?;
        let parent = parents.swap_remove(min_idx);
        self.fallback_bytes = self.fallback_bytes.saturating_sub(parent.heap_bytes());
        if parents.is_empty() {
            entry.remove();
        }
        Some(parent)
    }

    fn evict_fallbacks(&mut self, tree: u32) {
        let mut freed = 0_usize;
        self.fallback_parents.retain(|&(_, t), parents| {
            if t == tree {
                for parent in parents.iter() {
                    freed = freed.saturating_add(parent.heap_bytes());
                }
                false
            } else {
                true
            }
        });
        self.fallback_bytes = self.fallback_bytes.saturating_sub(freed);
    }

    fn heap_bytes(&self) -> usize {
        self.trees
            .capacity()
            .saturating_mul(size_of::<TreeProgress>())
            .saturating_add(self.fallback_bytes)
    }
}

/// Unified pending-child storage keyed by `(level, tree)` with O(1) capacity
/// tracking for working-memory admission.
///
/// When `effective` is `None`, traversal uses level-scaled top-B beams merged
/// through a global `remaining + 1` bounded max-heap. When `Some`, traversal
/// retains branches per `(level, tree)` and promotes deepest levels with
/// anti-starvation and lazy HNSW fallback until each tree reaches `leaf_beam`.
struct PendingLevels {
    max_internal: u32,
    effective: Option<EffectiveLeavesState>,
    buckets: BTreeMap<(u32, u32), PendingBucket>,
    pending_capacity: usize,
}

impl PendingLevels {
    fn top_b(max_internal: u32) -> Self {
        Self {
            max_internal,
            effective: None,
            buckets: BTreeMap::new(),
            pending_capacity: 0,
        }
    }

    fn effective_leaves(
        leaf_beam: u32,
        max_internal: u32,
        trees: usize,
        visit_limit: u32,
    ) -> Result<Self> {
        Ok(Self {
            max_internal,
            effective: Some(EffectiveLeavesState::new(leaf_beam, trees, visit_limit)?),
            buckets: BTreeMap::new(),
            pending_capacity: 0,
        })
    }

    const fn retains_branches(&self) -> bool {
        self.effective.is_some()
    }

    fn is_tree_satisfied(&self, tree: u32) -> bool {
        self.effective
            .as_ref()
            .is_some_and(|state| state.is_satisfied(tree))
    }

    fn remaining_effective_allowance(&self, tree: u32) -> u64 {
        self.effective
            .as_ref()
            .map_or(u64::MAX, |state| state.remaining_allowance(tree))
    }

    fn estimated_may_match_credit(&self, tree: u32) -> u64 {
        self.effective
            .as_ref()
            .map_or(CREDIT_SCALE, |state| state.estimated_may_match_credit(tree))
    }

    fn cap_for(&self, level: u32, leaf_beam: u32, remaining: u32) -> usize {
        match &self.effective {
            None => beam_width(leaf_beam, level, self.max_internal) as usize,
            Some(state) => (remaining as usize)
                .saturating_add(1)
                .min(state.visit_limit),
        }
    }

    fn remove_if_empty(&mut self, key: &(u32, u32)) {
        if let BTreeEntry::Occupied(entry) = self.buckets.entry(*key)
            && entry.get().is_empty()
        {
            let bucket = entry.remove();
            self.pending_capacity = self.pending_capacity.saturating_sub(bucket.capacity());
        }
    }

    /// Opens one `(level, tree)` bucket once via `BTreeMap::entry` for a batch
    /// of pushes; pair with [`Self::close_bucket`] to sync `pending_capacity`.
    fn open_bucket(&mut self, level: u32, tree: u32) -> Option<(&mut PendingBucket, usize)> {
        if self.is_tree_satisfied(tree) {
            return None;
        }
        let bucket = self.buckets.entry((level, tree)).or_default();
        let before = bucket.capacity();
        Some((bucket, before))
    }

    fn close_bucket(&mut self, key: (u32, u32), before: usize, after: usize, empty: bool) {
        self.pending_capacity = self
            .pending_capacity
            .saturating_sub(before)
            .saturating_add(after);
        if empty {
            self.remove_if_empty(&key);
        }
    }

    fn push_fallback_parent(
        &mut self,
        child_level: u32,
        tree: u32,
        parent: HnswFallbackParent,
    ) -> Result<()> {
        let Some(state) = &mut self.effective else {
            return Ok(());
        };
        if state.is_satisfied(tree) {
            return Ok(());
        }
        let added = parent.heap_bytes();
        let list = state
            .fallback_parents
            .entry((child_level, tree))
            .or_default();
        list.try_reserve(1).map_err(|_| limit())?;
        list.push(parent);
        state.fallback_bytes = state.fallback_bytes.saturating_add(added);
        Ok(())
    }

    fn record_leaf_visit(&mut self, tree: u32) {
        if let Some(state) = &mut self.effective {
            let progress = &mut state.trees[tree as usize];
            progress.leaf_visits = progress.leaf_visits.saturating_add(1);
            progress.wasted_credit_since_expand = progress
                .wasted_credit_since_expand
                .saturating_add(CREDIT_SCALE);
        }
    }

    fn record_effective_leaf(&mut self, tree: u32, credit: u64) {
        let completed = self.effective.as_mut().is_some_and(|state| {
            let progress = &mut state.trees[tree as usize];
            progress.effective_credit = progress.effective_credit.saturating_add(credit);
            progress.wasted_credit_since_expand =
                progress.wasted_credit_since_expand.saturating_sub(credit);
            progress.effective_credit >= state.target_credit
        });
        if completed {
            self.evict_tree(tree);
        }
    }

    /// Immediately evicts all pending buckets and fallback parents for a tree
    /// that has reached its `leaf_beam` effective-leaf target.
    fn evict_tree(&mut self, tree: u32) {
        let mut freed_cap = 0_usize;
        self.buckets.retain(|&(_, t), bucket| {
            if t == tree {
                freed_cap = freed_cap.saturating_add(bucket.capacity());
                false
            } else {
                true
            }
        });
        self.pending_capacity = self.pending_capacity.saturating_sub(freed_cap);
        if let Some(state) = &mut self.effective {
            state.evict_fallbacks(tree);
        }
    }

    /// Indexes each tree's deepest and second-deepest pending bucket levels in
    /// one `O(buckets)` pass.
    fn bucket_levels(&self) -> BTreeMap<u32, (u32, Option<u32>)> {
        let mut levels: BTreeMap<u32, (u32, Option<u32>)> = BTreeMap::new();
        for &(level, tree) in self.buckets.keys() {
            levels
                .entry(tree)
                .and_modify(|(_, upper)| {
                    if upper.is_none() {
                        *upper = Some(level);
                    }
                })
                .or_insert((level, None));
        }
        levels
    }

    /// Extracts deferred HNSW fallback parents incrementally (nearest parent
    /// first) for unfinished trees whose HNSW-supplied candidates at
    /// `child_level` have drained, fallen short of remaining effective-leaf
    /// need, or hit the non-effective anti-starvation drain cap.
    fn take_needed_fallback_parents(&mut self) -> Vec<HnswFallbackParent> {
        if self
            .effective
            .as_ref()
            .is_none_or(|state| state.fallback_parents.is_empty())
        {
            return Vec::new();
        }
        let bucket_levels = self.bucket_levels();
        let Some(state) = &mut self.effective else {
            return Vec::new();
        };

        // For each unfinished tree's smallest fallback level `fb_level`:
        // - For `fb_level == 1`: trigger only when queued level-1 leaves are
        //   exhausted or strictly fewer than `remaining_allowance` (pigeonhole
        //   shortfall), or when non-effective leaf visits hit `leaf_beam`
        //   (anti-starvation).
        // - For `fb_level >= 2`: trigger when no pending bucket exists at
        //   `<= fb_level`, or when non-effective leaf visits hit `leaf_beam`
        //   and no upper pending bucket already exists in `2..=fb_level`.
        let mut trigger_keys = Vec::new();
        let mut seen_trees = HashSet::new();
        for &(fb_level, tree) in state.fallback_parents.keys() {
            debug_assert!(!state.is_satisfied(tree));
            if !seen_trees.insert(tree) {
                continue;
            }
            let levels = bucket_levels.get(&tree).copied();
            let wasted_cap =
                state.trees[tree as usize].wasted_credit_since_expand >= state.target_credit;
            let trigger = match (fb_level, levels) {
                (_, None) => true,
                (_, Some((min_l, _))) if fb_level < min_l => true,
                (1, Some((1, _))) => {
                    let queued_leaves = self.buckets.get(&(1, tree)).map_or(0, PendingBucket::len);
                    queued_leaves < state.remaining_min_leaves(tree) || wasted_cap
                }
                (_, Some((1, upper_l))) => wasted_cap && upper_l.is_none_or(|ul| ul > fb_level),
                _ => false,
            };
            if trigger {
                trigger_keys.push((fb_level, tree));
            }
        }

        let mut ready = Vec::new();
        for key in trigger_keys {
            let (fb_level, tree) = key;
            let mut covered = if fb_level == 1 {
                self.buckets.get(&(1, tree)).map_or(0, PendingBucket::len)
            } else {
                usize::MAX
            };
            let target = state.remaining_min_leaves(tree);
            let mut popped_any = false;
            while let Some(parent) = state.pop_nearest_fallback_parent(&key) {
                popped_any = true;
                let unemitted = (parent.header.entry_count() as usize)
                    .saturating_sub(parent.hnsw_emitted.len());
                covered = covered.saturating_add(unemitted);
                ready.push(parent);
                if covered >= target {
                    break;
                }
            }
            // Reset the non-effective drain counter only when fallback feeds
            // level-1 leaves directly; when fallback feeds level >= 2 parents,
            // keep `wasted_credit_since_expand >= target_credit` so the immediately
            // following `promote()` promotes the newly unlocked upper branch
            // instead of scanning more far leaves first.
            if popped_any && fb_level == 1 {
                state.trees[tree as usize].wasted_credit_since_expand = 0;
            }
        }
        ready
    }

    fn has_work(&self) -> bool {
        debug_assert!(self.effective.as_ref().is_none_or(|state| {
            self.buckets
                .keys()
                .all(|&(_, tree)| !state.is_satisfied(tree))
                && state
                    .fallback_parents
                    .keys()
                    .all(|&(_, tree)| !state.is_satisfied(tree))
        }));
        !self.buckets.is_empty()
            || self
                .effective
                .as_ref()
                .is_some_and(|state| !state.fallback_parents.is_empty())
    }

    fn policy_bytes(&self) -> usize {
        self.effective
            .as_ref()
            .map_or(0, EffectiveLeavesState::heap_bytes)
    }

    /// Promotes selected children into descending-sorted `frontier` (bounded
    /// globally by `remaining + 1`), checking incoming-edge uniqueness and
    /// cycle freedom on every admitted partition.
    fn promote(
        &mut self,
        frontier: &mut Vec<FrontierEntry>,
        referenced: &mut HashSet<(u32, PartitionKey)>,
        remaining: u32,
    ) -> Result<()> {
        let global_cap = (remaining as usize).saturating_add(1);
        if self.effective.is_none() {
            self.promote_top_b(frontier, referenced, global_cap)?;
        } else {
            self.promote_effective_leaves(frontier, referenced, global_cap)?;
        }
        debug_assert_eq!(
            self.pending_capacity,
            self.buckets
                .values()
                .map(PendingBucket::capacity)
                .sum::<usize>()
        );
        Ok(())
    }

    fn promote_top_b(
        &mut self,
        frontier: &mut Vec<FrontierEntry>,
        referenced: &mut HashSet<(u32, PartitionKey)>,
        global_cap: usize,
    ) -> Result<()> {
        let buckets = std::mem::take(&mut self.buckets);
        self.pending_capacity = 0;
        let total: usize = buckets.values().map(PendingBucket::len).sum();
        if total == 0 {
            return Ok(());
        }
        let mut selected = if total <= global_cap {
            let mut vec = std::mem::take(frontier);
            vec.try_reserve(total).map_err(|_| limit())?;
            for (_, bucket) in buckets {
                vec.extend(bucket.into_vec());
            }
            vec
        } else {
            // Merge across all `(level, tree)` buckets through one global
            // `remaining + 1` bounded max-heap so deterministic global
            // `(distance, tree, partition)` order is preserved without
            // materializing or referencing unfunded multi-tree tails.
            let mut merged = PendingBucket::default();
            for (_, bucket) in buckets {
                for entry in bucket.into_vec() {
                    merged.push_bounded(entry, global_cap)?;
                }
            }
            merged.into_vec()
        };
        referenced
            .try_reserve(selected.len())
            .map_err(|_| limit())?;
        for entry in &selected {
            if !referenced.insert((entry.tree, entry.partition)) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
        selected.sort_unstable_by(|a, b| b.cmp(a));
        *frontier = selected;
        Ok(())
    }

    fn promote_effective_leaves(
        &mut self,
        frontier: &mut Vec<FrontierEntry>,
        referenced: &mut HashSet<(u32, PartitionKey)>,
        global_cap: usize,
    ) -> Result<()> {
        // Collect each unfinished tree's deepest pending level (plus optional
        // upper level for anti-starvation checks) so shallower trees never
        // starve deeper trees in mixed-height forests.
        let tree_levels = self.bucket_levels();
        let Some(state) = &mut self.effective else {
            return Ok(());
        };
        if tree_levels.is_empty() {
            return Ok(());
        }
        debug_assert!(tree_levels.keys().all(|&tree| !state.is_satisfied(tree)));

        // Decide the active level and bounded wave width per unfinished tree.
        let leaf_beam = state.leaf_beam;
        let target_credit = state.target_credit;
        let mut targets: Vec<(u32, u32, usize)> = Vec::new();
        targets
            .try_reserve_exact(tree_levels.len())
            .map_err(|_| limit())?;
        for (tree, (min_level, upper_level)) in tree_levels {
            let progress = &mut state.trees[tree as usize];
            let chosen_level = if min_level == 1
                && let Some(upper_l) = upper_level
            {
                let drained_cap = progress.wasted_credit_since_expand >= target_credit;
                // Short-circuit before `peek_min()` so `drained_cap` never
                // triggers a wasted O(M log M) sort of the level-1 bucket right
                // before an upper branch appends new leaves and re-heapifies it.
                if drained_cap
                    || matches!(
                        (
                            self.buckets
                                .get_mut(&(1, tree))
                                .and_then(PendingBucket::peek_min),
                            self.buckets
                                .get_mut(&(upper_l, tree))
                                .and_then(PendingBucket::peek_min),
                        ),
                        (Some(l), Some(p))
                            if compare_finite(l.distance, p.distance) == Ordering::Greater
                    )
                {
                    upper_l
                } else {
                    1
                }
            } else {
                min_level
            };
            if chosen_level > 1 {
                progress.wasted_credit_since_expand = 0;
            }
            let width = if chosen_level == 1 {
                let raw = effective_leaf_wave_width(
                    leaf_beam,
                    progress.effective_credit,
                    progress.leaf_visits,
                );
                // When unexpanded upper branches remain and partial-match leaves
                // have already earned credit, cap each level-1 wave at `leaf_beam`
                // so anti-starvation re-checks `wasted_credit_since_expand` before
                // one subtree's low-density leaves consume the whole beam.
                if upper_level.is_some() && progress.effective_credit > 0 {
                    raw.min(leaf_beam)
                } else {
                    raw
                }
            } else {
                let remaining_leaves = target_credit
                    .saturating_sub(progress.effective_credit)
                    .div_ceil(CREDIT_SCALE);
                let remaining_leaves = u32::try_from(remaining_leaves).unwrap_or(leaf_beam);
                effective_upper_wave_width(
                    leaf_beam,
                    chosen_level,
                    self.max_internal,
                    remaining_leaves,
                    progress.leaf_visits,
                )
            };
            targets.push((chosen_level, tree, (width as usize).min(global_cap)));
        }

        // K-way merge across unfinished trees bounded globally by
        // `global_cap = remaining + 1`, leaving any unpromoted entries
        // safely inside their buckets for later waves.
        let mut heap: BinaryHeap<Reverse<(FrontierEntry, usize)>> = BinaryHeap::new();
        heap.try_reserve_exact(targets.len()).map_err(|_| limit())?;
        let mut remaining_for_target: Vec<usize> = Vec::new();
        remaining_for_target
            .try_reserve_exact(targets.len())
            .map_err(|_| limit())?;
        remaining_for_target.extend(targets.iter().map(|&(_, _, w)| w));
        for (slot, &(level, tree, width)) in targets.iter().enumerate() {
            if width > 0
                && let Some(min_entry) = self
                    .buckets
                    .get_mut(&(level, tree))
                    .and_then(PendingBucket::peek_min)
            {
                heap.push(Reverse((min_entry, slot)));
            }
        }
        let mut promoted = 0_usize;
        while promoted < global_cap
            && let Some(Reverse((_, slot))) = heap.pop()
        {
            let (level, tree, _) = targets[slot];
            let Some(bucket) = self.buckets.get_mut(&(level, tree)) else {
                continue;
            };
            let Some(entry) = bucket.pop_min() else {
                continue;
            };
            referenced.try_reserve(1).map_err(|_| limit())?;
            if !referenced.insert((entry.tree, entry.partition)) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            frontier.try_reserve(1).map_err(|_| limit())?;
            frontier.push(entry);
            promoted += 1;
            remaining_for_target[slot] -= 1;
            if remaining_for_target[slot] > 0
                && let Some(next_entry) = bucket.peek_min()
            {
                heap.push(Reverse((next_entry, slot)));
            }
        }
        frontier.reverse();
        for (level, tree, _) in targets {
            self.remove_if_empty(&(level, tree));
        }
        Ok(())
    }
}

fn child_level_of(header: &PartitionHeader) -> Result<NonZeroU32> {
    header
        .level()
        .checked_sub(1)
        .and_then(NonZeroU32::new)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))
}

/// Computes the next leaf metadata wave width for one tree in `EffectiveLeaves`.
///
/// Wave 1 (`leaf_visits == 0`) requests exact `leaf_beam` (zero over-fetch on
/// unfiltered/high-selectivity predicates). Refill waves estimate required
/// leaves from observed credit-per-leaf with a bounded floor
/// (`MIN_EFFECTIVE_LEAF_WAVE`) and ceiling (`PARTITION_METADATA_BATCH`) to
/// eliminate geometric `192 -> 96 -> 48 -> ... -> 1` RTT tails across both
/// moderate and highly selective filters.
fn effective_leaf_wave_width(leaf_beam: u32, done_credit: u64, leaf_visits: u32) -> u32 {
    let target = u64::from(leaf_beam).saturating_mul(CREDIT_SCALE);
    let needed_credit = target.saturating_sub(done_credit);
    if needed_credit == 0 {
        return 0;
    }
    let needed_full = needed_credit.div_ceil(CREDIT_SCALE);
    if leaf_visits == 0 {
        return u32::try_from(needed_full).unwrap_or(leaf_beam);
    }
    let floor = needed_full.max(u64::from(MIN_EFFECTIVE_LEAF_WAVE.min(leaf_beam)));
    let est = if done_credit > 0 {
        needed_credit
            .saturating_mul(u64::from(leaf_visits))
            .div_ceil(done_credit)
    } else {
        u64::from(leaf_visits)
            .saturating_mul(2)
            .max(needed_full.saturating_mul(2))
    };
    let cap = super::PARTITION_METADATA_BATCH as u64;
    u32::try_from(est.clamp(floor, cap)).unwrap_or(super::PARTITION_METADATA_BATCH as u32)
}

/// Computes the next upper-level (`level >= 2`) wave width for one tree in
/// `EffectiveLeaves`.
///
/// Initial descent (`leaf_visits == 0`) promotes the full fanout-aware
/// [`beam_width`] so Wave 1 matches unfiltered boundary coverage. Refills
/// (`leaf_visits > 0`) promote a bounded wave sized to remaining leaf need over
/// half the configured internal fan-out, floored at [`MIN_EFFECTIVE_UPPER_REFILL`]
/// and capped at the level's beam width.
fn effective_upper_wave_width(
    leaf_beam: u32,
    level: u32,
    max_internal: u32,
    remaining_leaves: u32,
    leaf_visits: u32,
) -> u32 {
    let upper = beam_width(leaf_beam, level, max_internal);
    if leaf_visits == 0 {
        return upper;
    }
    let half_fanout = (max_internal / 2).max(1);
    remaining_leaves
        .div_ceil(half_fanout)
        .max(MIN_EFFECTIVE_UPPER_REFILL)
        .min(upper)
}

/// Two-phase bounded bucket over `FrontierEntry` backed by stdlib `BinaryHeap`
/// and descending-sorted `Vec`.
///
/// In the Fill phase (`Heap`), a stdlib max-heap keeps the nearest `cap`
/// entries with O(1) rejection of farther children and fail-closed duplicate
/// detection at the tie boundary. On the first extraction (`peek_min` /
/// `pop_min`), it sorts once descending into `SortedDesc` for O(1) `Vec::pop()`.
/// If a later parent adds entries to a partially drained bucket, `SortedDesc`
/// converts back to `Heap` in O(n) via Floyd heapify (`BinaryHeap::from`).
enum PendingBucket {
    Heap(BinaryHeap<FrontierEntry>),
    SortedDesc(Vec<FrontierEntry>),
}

impl Default for PendingBucket {
    fn default() -> Self {
        Self::Heap(BinaryHeap::new())
    }
}

impl PendingBucket {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Heap(heap) => heap.len(),
            Self::SortedDesc(vec) => vec.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn capacity(&self) -> usize {
        match self {
            Self::Heap(heap) => heap.capacity(),
            Self::SortedDesc(vec) => vec.capacity(),
        }
    }

    /// Opens a bounded top-`cap` writer over this bucket's heap, hoisting the
    /// `SortedDesc -> Heap` transition, capacity trim, and scalar worst-distance
    /// threshold outside per-child scoring loops.
    fn writer(&mut self, cap: usize) -> Option<BoundedBucketWriter<'_>> {
        if cap == 0 {
            return None;
        }
        if let Self::SortedDesc(vec) = self {
            let owned = std::mem::take(vec);
            *self = Self::Heap(BinaryHeap::from(owned));
        }
        let Self::Heap(heap) = self else {
            unreachable!("transitioned to Heap above");
        };
        while heap.len() > cap {
            heap.pop();
        }
        let worst_distance = if heap.len() == cap {
            heap.peek().map_or(f64::INFINITY, |entry| entry.distance)
        } else {
            f64::INFINITY
        };
        Some(BoundedBucketWriter {
            heap,
            cap,
            worst_distance,
        })
    }

    /// Inserts `entry`, keeping only the nearest `cap` elements without
    /// eagerly allocating `cap` slots for tiny trees.
    fn push_bounded(&mut self, entry: FrontierEntry, cap: usize) -> Result<()> {
        let Some(mut writer) = self.writer(cap) else {
            return Ok(());
        };
        writer.push_entry(entry)
    }

    /// Transitions to descending-sorted storage once for O(1) nearest extraction.
    fn ensure_sorted_desc(&mut self) -> &mut Vec<FrontierEntry> {
        if let Self::Heap(heap) = self {
            let mut vec = std::mem::take(heap).into_vec();
            vec.sort_unstable_by(|a, b| b.cmp(a));
            *self = Self::SortedDesc(vec);
        }
        let Self::SortedDesc(vec) = self else {
            unreachable!("transitioned to SortedDesc above");
        };
        vec
    }

    /// Peeks the nearest (smallest) entry in O(1) after sorting.
    fn peek_min(&mut self) -> Option<FrontierEntry> {
        self.ensure_sorted_desc().last().copied()
    }

    /// Extracts the nearest (smallest) entry in O(1) after sorting.
    fn pop_min(&mut self) -> Option<FrontierEntry> {
        self.ensure_sorted_desc().pop()
    }

    /// Consumes all retained entries without sorting.
    fn into_vec(self) -> Vec<FrontierEntry> {
        match self {
            Self::Heap(heap) => heap.into_vec(),
            Self::SortedDesc(vec) => vec,
        }
    }
}

/// Hot-loop bounded top-`cap` writer over one [`PendingBucket`] max-heap.
///
/// Tracks `worst_distance` in a register (`f64::INFINITY` while under `cap`) so
/// strictly farther children skip `FrontierEntry` construction and heap peeks
/// while exact ties (`distance == worst_distance`) still go through
/// [`FrontierEntry::cmp`] for deterministic tie-breaking and duplicate-edge
/// `Corruption` detection.
struct BoundedBucketWriter<'a> {
    heap: &'a mut BinaryHeap<FrontierEntry>,
    cap: usize,
    worst_distance: f64,
}

impl BoundedBucketWriter<'_> {
    #[inline(always)]
    fn push(
        &mut self,
        distance: f64,
        partition: PartitionKey,
        tree: u32,
        expected_level: NonZeroU32,
    ) -> Result<()> {
        if distance > self.worst_distance {
            return Ok(());
        }
        self.push_admitted(FrontierEntry {
            distance,
            partition,
            tree,
            expected_level: Some(expected_level),
        })
    }

    #[inline(always)]
    fn push_entry(&mut self, entry: FrontierEntry) -> Result<()> {
        if entry.distance > self.worst_distance {
            return Ok(());
        }
        self.push_admitted(entry)
    }

    #[inline(never)]
    fn push_admitted(&mut self, entry: FrontierEntry) -> Result<()> {
        if self.heap.len() < self.cap {
            if self.heap.len() == self.heap.capacity() {
                let target = self.cap.min(self.heap.capacity().saturating_mul(2).max(4));
                self.heap
                    .try_reserve_exact(target - self.heap.len())
                    .map_err(|_| limit())?;
            }
            self.heap.push(entry);
            if self.heap.len() == self.cap {
                self.worst_distance = self
                    .heap
                    .peek()
                    .map_or(f64::INFINITY, |worst| worst.distance);
            }
            return Ok(());
        }
        let Some(mut worst) = self.heap.peek_mut() else {
            return Ok(());
        };
        match entry.cmp(&*worst) {
            Ordering::Greater => Ok(()),
            // `FrontierEntry::cmp` is a total order on `(distance, tree, partition)`,
            // so `Ordering::Equal` guarantees an identical `(tree, partition)` edge.
            Ordering::Equal => Err(Error::new(ErrorKind::Corruption)),
            Ordering::Less => {
                *worst = entry;
                drop(worst);
                self.worst_distance = self
                    .heap
                    .peek()
                    .map_or(f64::INFINITY, |worst| worst.distance);
                Ok(())
            }
        }
    }
}

fn limit() -> Error {
    Error::new(ErrorKind::LimitExceeded)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashSet};
    use std::num::NonZeroU32;

    use super::{ErrorKind, Frontier, FrontierEntry, PartitionKey, PendingBucket, PendingLevels};
    use crate::storage::test_support::pk;

    impl PendingLevels {
        fn push_bounded(
            &mut self,
            level: u32,
            tree: u32,
            entry: FrontierEntry,
            cap: usize,
        ) -> crate::api::Result<()> {
            let Some((bucket, before)) = self.open_bucket(level, tree) else {
                return Ok(());
            };
            let res = bucket.push_bounded(entry, cap);
            let (after, empty) = (bucket.capacity(), bucket.is_empty());
            self.close_bucket((level, tree), before, after, empty);
            res
        }

        fn remove_bucket(&mut self, key: &(u32, u32)) {
            if let Some(bucket) = self.buckets.remove(key) {
                self.pending_capacity = self.pending_capacity.saturating_sub(bucket.capacity());
            }
        }
    }

    fn entry(tree: u32, level: u32, partition: u64, distance: f64) -> FrontierEntry {
        FrontierEntry {
            distance,
            partition: pk(partition),
            tree,
            expected_level: NonZeroU32::new(level),
        }
    }

    #[test]
    fn bounded_merge_matches_full_exposure_without_full_beam_allocation() {
        let mut state = Frontier::seed(&[], &[], 16_384).unwrap();
        // A very wide request over many tiny trees must grow with actual entries.
        for tree in 0..4096 {
            let cap = state.pending.cap_for(1, 16_384, 16_384);
            state
                .pending
                .push_bounded(1, tree, entry(tree, 1, 1, 0.0), cap)
                .unwrap();
        }
        assert_eq!(
            state
                .pending
                .buckets
                .values()
                .map(PendingBucket::len)
                .sum::<usize>(),
            4096
        );
        assert!(
            state
                .pending
                .buckets
                .values()
                .all(|bucket| bucket.capacity() <= 4)
        );
        assert_eq!(
            state.pending.pending_capacity,
            state
                .pending
                .buckets
                .values()
                .map(PendingBucket::capacity)
                .sum::<usize>()
        );

        for width in [1, 4, 17, 128] {
            let mut state = Frontier::seed(&[], &[], 16_384).unwrap();
            let mut all = Vec::new();
            // Deliberately interleave parents and ties; the independent oracle
            // materializes every candidate and sorts once after full exposure.
            for ordinal in 1_u32..1000 {
                let distance = f64::from((ordinal * 37) % 53);
                let partition = pk(u64::from(ordinal));
                let cap = state.pending.cap_for(1, width, 16_384);
                state
                    .pending
                    .push_bounded(1, 0, entry(0, 1, u64::from(ordinal), distance), cap)
                    .unwrap();
                all.push((distance, partition));
                let bucket = &state.pending.buckets[&(1, 0)];
                assert!(bucket.len() <= width as usize);
                assert!(bucket.capacity() <= width as usize);
            }
            all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
            all.truncate(width as usize);
            let mut bucket = state.pending.buckets.remove(&(1, 0)).unwrap();
            let mut actual = Vec::new();
            while let Some(item) = bucket.pop_min() {
                actual.push((item.distance, item.partition));
            }
            assert_eq!(actual, all);
        }
    }

    #[test]
    fn two_phase_bucket_matches_oracle_under_interleaved_push_pop_and_duplicates() {
        for cap in [1_usize, 2, 3, 4, 7, 16, 64] {
            let mut bucket = PendingBucket::default();
            let mut oracle: Vec<FrontierEntry> = Vec::new();
            let mut seed = 0x517c_c1b7_2722_0a95_u64;
            for step in 1_u64..=400 {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let dist = ((seed >> 48) % 29) as f64;
                let item = entry(0, 1, step, dist);
                bucket.push_bounded(item, cap).unwrap();
                oracle.push(item);
                oracle.sort();
                oracle.truncate(cap);
                assert_eq!(bucket.len(), oracle.len());
                assert!(bucket.capacity() <= cap);
                if step % 5 == 0 && !oracle.is_empty() {
                    let popped = bucket.pop_min().unwrap();
                    let expected = oracle.remove(0);
                    assert_eq!(popped, expected);
                }
            }
            while !oracle.is_empty() {
                assert_eq!(bucket.pop_min().unwrap(), oracle.remove(0));
            }
            assert!(bucket.pop_min().is_none());
        }

        // Exact-tie duplicate at cap=1 fails closed immediately.
        let mut bucket = PendingBucket::default();
        bucket.push_bounded(entry(0, 1, 4, 1.0), 1).unwrap();
        assert_eq!(
            bucket
                .push_bounded(entry(0, 1, 4, 1.0), 1)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn visit_bound_preserves_every_funded_candidate() {
        for budget in 1..=16 {
            for beam in [1, 3, 20] {
                let mut state = PendingLevels::effective_leaves(beam, 16_384, 1, budget).unwrap();
                let mut all = Vec::new();
                let remaining = budget - 1;
                let cap = state.cap_for(1, beam, remaining);
                for ordinal in 1..=64 {
                    let item = FrontierEntry {
                        tree: 0,
                        expected_level: NonZeroU32::new(1),
                        partition: PartitionKey::new(ordinal).unwrap(),
                        distance: ((ordinal * 37) % 23) as f64,
                    };
                    state.push_bounded(1, 0, item, cap).unwrap();
                    all.push(item);
                }
                all.sort();
                let mut frontier = Vec::new();
                let mut referenced = HashSet::new();
                // The parent has already consumed one visit. All leaves here
                // reject the predicate, so the effective target never stops us.
                let mut rem = remaining;
                for expected in all.iter().take(remaining as usize) {
                    if frontier.is_empty() {
                        state.promote(&mut frontier, &mut referenced, rem).unwrap();
                    }
                    assert_eq!(frontier.pop().unwrap(), *expected);
                    rem -= 1;
                }
                // If entries were omitted, eligible retained work still exposes
                // budget exhaustion; the queue cannot falsely claim completion.
                assert!(!frontier.is_empty() || state.has_work());
            }
        }
    }

    #[test]
    fn later_parents_preserve_the_remaining_funded_prefix() {
        let budget = 20;
        let mut state = PendingLevels::effective_leaves(1, 16_384, 1, budget).unwrap();
        let mut reference = BTreeSet::new();
        let mut referenced = HashSet::new();
        let mut remaining = budget - 1;
        for round in 0..2 {
            let cap = state.cap_for(1, 1, remaining);
            // A parent visit precedes discovery. The second parent is expanded
            // after some of the first parent's candidates have been consumed.
            for ordinal in 1..=64 {
                let item = FrontierEntry {
                    tree: 0,
                    expected_level: NonZeroU32::new(1),
                    partition: PartitionKey::new(round * 64 + ordinal).unwrap(),
                    distance: ((ordinal * 37 + round * 13) % 71) as f64,
                };
                state.push_bounded(1, 0, item, cap).unwrap();
                reference.insert(item);
            }
            let leaves = if round == 0 { 5 } else { budget - 2 - 5 };
            for _ in 0..leaves {
                let mut frontier = Vec::new();
                state
                    .promote(&mut frontier, &mut referenced, remaining)
                    .unwrap();
                assert_eq!(frontier.pop().unwrap(), reference.pop_first().unwrap());
                remaining -= 1;
            }
            if round == 0 {
                // Account for the second parent's visit.
                remaining -= 1;
            }
        }
        assert!(state.has_work());
    }

    #[test]
    fn top_b_promote_bounds_by_remaining_in_global_distance_order() {
        let mut state = PendingLevels::top_b(16_384);
        let mut all = Vec::new();
        // Interleave distances across 10 trees so naive `(level, tree)` truncation
        // would pick the wrong global prefix.
        for tree in 0..10_u32 {
            for idx in 1..=16_u64 {
                let distance = f64::from(((tree * 17 + idx as u32 * 31) % 97) + 1);
                let item = entry(tree, 1, idx, distance);
                state.push_bounded(1, tree, item, 16).unwrap();
                all.push(item);
            }
        }
        all.sort();
        let remaining = 12_u32;
        let mut frontier = Vec::new();
        let mut referenced = HashSet::new();
        state
            .promote(&mut frontier, &mut referenced, remaining)
            .unwrap();
        assert_eq!(frontier.len(), (remaining + 1) as usize);
        assert_eq!(referenced.len(), (remaining + 1) as usize);
        let mut actual = Vec::new();
        while let Some(item) = frontier.pop() {
            actual.push(item);
        }
        assert_eq!(actual, all[..(remaining + 1) as usize]);
    }

    #[test]
    fn promote_rejects_duplicate_selected_edge_and_ancestor_cycle() {
        let mut state = PendingLevels::top_b(16_384);
        state.push_bounded(1, 0, entry(0, 1, 4, 0.0), 8).unwrap();
        state.push_bounded(1, 0, entry(0, 1, 4, 0.0), 8).unwrap();
        let mut frontier = Vec::new();
        let mut referenced = HashSet::new();
        assert_eq!(
            state
                .promote(&mut frontier, &mut referenced, 8)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // A child edge pointing back to an already-admitted root fails closed.
        let mut state = PendingLevels::top_b(16_384);
        state.push_bounded(1, 0, entry(0, 1, 1, 0.0), 8).unwrap();
        let mut frontier = Vec::new();
        let mut referenced = HashSet::from([(0, pk(1))]);
        assert_eq!(
            state
                .promote(&mut frontier, &mut referenced, 8)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn incremental_fallback_pops_nearest_parent_first_and_tracks_wasted_leaves() {
        use super::HnswFallbackParent;
        use crate::storage::values::{PartitionHeader, PartitionTransition};

        let mut state = PendingLevels::effective_leaves(4, 16_384, 1, 128).unwrap();
        // Queue 12 HNSW leaves (3 parents * 4 leaves).
        for i in 1..=12_u64 {
            state
                .push_bounded(1, 0, entry(0, 1, 1_000 + i, i as f64), 128)
                .unwrap();
        }
        let header =
            PartitionHeader::new(2, 64, 0, Some(pk(1)), PartitionTransition::Ready).unwrap();
        // Push parents out of distance order to verify deterministic nearest-first pop.
        for (parent_pk, dist) in [(30_u64, 30.0), (10, 10.0), (20, 20.0)] {
            state
                .push_fallback_parent(
                    1,
                    0,
                    HnswFallbackParent {
                        entry: entry(0, 2, parent_pk, dist),
                        header,
                        hnsw_emitted: vec![pk(1_001), pk(1_002), pk(1_003), pk(1_004)],
                    },
                )
                .unwrap();
        }

        // Simulate Wave 1: 4 visits, 3 effective, 1 wasted (75% selectivity).
        for _ in 0..4 {
            state.record_leaf_visit(0);
        }
        for _ in 0..3 {
            state.record_effective_leaf(0, super::CREDIT_SCALE);
        }
        // Only 1 wasted leaf (< 4) and 12 queued leaves (>= 1 remaining): NO fallback!
        assert!(
            state.take_needed_fallback_parents().is_empty(),
            "effective leaves must not advance anti-starvation or trigger premature fallback"
        );

        // Simulate 3 more wasted leaves (total 4 wasted == leaf_beam) -> pops ONLY nearest parent pk=10!
        for _ in 0..3 {
            state.record_leaf_visit(0);
        }
        let first = state.take_needed_fallback_parents();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].entry.partition, pk(10));
        // Reset wasted counter prevents immediate second pop while queued leaves remain.
        assert!(state.take_needed_fallback_parents().is_empty());

        // Drain bucket 1 completely -> pops ONLY next nearest parent pk=20 (leaving pk=30 queued).
        state.remove_bucket(&(1, 0));
        let second = state.take_needed_fallback_parents();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].entry.partition, pk(20));

        // Drain again -> pops final parent pk=30 and zeroes fallback_bytes.
        let third = state.take_needed_fallback_parents();
        assert_eq!(third.len(), 1);
        assert_eq!(third[0].entry.partition, pk(30));
        assert_eq!(
            state.effective.as_ref().unwrap().fallback_bytes,
            0,
            "fallback_bytes must return to 0 after all fallback parents are popped"
        );
    }

    #[test]
    fn leaf_credit_concave_properties_and_receiving_split_damping() {
        use super::{CREDIT_SCALE, leaf_credit};

        assert_eq!(leaf_credit(0, 350, 64), 0);
        assert_eq!(leaf_credit(0, 0, 64), 0);
        // Full Ready leaves and >= 95% density leaves earn full 1.0 credit.
        assert_eq!(leaf_credit(64, 64, 64), CREDIT_SCALE);
        assert_eq!(leaf_credit(350, 350, 64), CREDIT_SCALE);
        assert_eq!(leaf_credit(333, 350, 64), CREDIT_SCALE); // 95.1%
        assert_eq!(leaf_credit(1, 1, 1), CREDIT_SCALE);

        // A 1-entry ReceivingSplit leaf under min_leaf=64 cannot claim full credit.
        let split_credit = leaf_credit(1, 1, 64);
        assert!((1..CREDIT_SCALE / 3).contains(&split_credit));
        assert_eq!(split_credit, leaf_credit(1, 64, 64));

        // Monotonic in eligible matches and strictly concave over partial densities.
        let mut prev = 0;
        for m in 1..=350 {
            let c = leaf_credit(m, 350, 64);
            assert!((prev..=CREDIT_SCALE).contains(&c));
            prev = c;
        }
        // Check representative 5/16-power operating points on a 350-entry leaf.
        let c1 = leaf_credit(4, 350, 64); // ~1.1%
        let c10 = leaf_credit(35, 350, 64); // 10%
        let c50 = leaf_credit(175, 350, 64); // 50%
        assert!((201..300).contains(&c1), "1% credit={c1}");
        assert!((451..530).contains(&c10), "10% credit={c10}");
        assert!((801..850).contains(&c50), "50% credit={c50}");
    }

    #[test]
    fn wasted_credit_advances_anti_starvation_under_fractional_credit() {
        use super::{CREDIT_SCALE, leaf_credit};

        // beam = 2 -> target_credit = 2048. Each 1/64 leaf earns ~279 credit and
        // wastes 745 credit, so 3 such leaves waste 2235 >= 2048 and trigger
        // upper-branch anti-starvation even though every leaf matched once.
        let mut state = PendingLevels::effective_leaves(2, 16_384, 1, 64).unwrap();
        let low = leaf_credit(1, 64, 64);
        assert!(low < CREDIT_SCALE / 3);
        for _ in 0..3 {
            state.record_leaf_visit(0);
            state.record_effective_leaf(0, low);
        }
        let progress = state.effective.as_ref().unwrap().trees[0];
        assert!(progress.effective_credit < 2 * CREDIT_SCALE);
        assert!(progress.wasted_credit_since_expand >= 2 * CREDIT_SCALE);
    }

    #[test]
    fn effective_leaves_upper_refills_promote_small_waves_for_wide_parents() {
        use super::effective_upper_wave_width;

        assert_eq!(effective_upper_wave_width(192, 2, 16_384, 192, 0), 16);
        assert_eq!(effective_upper_wave_width(192, 2, 16_384, 192, 192), 2);
        assert_eq!(effective_upper_wave_width(192, 2, 8, 192, 192), 48);
        assert_eq!(effective_upper_wave_width(1, 2, 16_384, 1, 1), 1);

        let mut state = PendingLevels::effective_leaves(192, 16_384, 1, 4_096).unwrap();
        for i in 1..=40_u64 {
            state
                .push_bounded(2, 0, entry(0, 2, 100 + i, i as f64), 4_096)
                .unwrap();
        }
        let mut frontier = Vec::new();
        let mut referenced = HashSet::new();
        state
            .promote(&mut frontier, &mut referenced, 4_096)
            .unwrap();
        assert_eq!(frontier.len(), 16, "Wave 1 promotes fanout-aware L2 beam");
        frontier.clear();

        state.record_leaf_visit(0);
        state
            .promote(&mut frontier, &mut referenced, 4_096)
            .unwrap();
        assert_eq!(
            frontier.len(),
            2,
            "L2 refill promotes a 2-parent wave instead of another full L2 beam"
        );
    }
}
