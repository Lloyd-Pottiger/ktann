//! Deterministic, bounded best-first traversal across selected Tree Keys.
//!
//! Roots are always admitted. Filtered searches retain branches (and, under
//! lazy HNSW-first Auto routing, fallback parent references) until each Tree
//! Key reaches its effective-leaf beam; unfiltered and explicit HNSW searches
//! use top-B. Each distinct partition is charged before visiting its complete
//! body. Beam pruning is not budget exhaustion; exhaustion means eligible work
//! was prevented by a depleted budget (ADR 0011).
//!
//! Current Child Entries reach non-root partitions in every committed state.
//! A Splitting root exposes only its body; DrainingSplit also injects both
//! persisted targets at the root level. ReceivingSplit or Merging roots,
//! missing authority, inconsistent levels or counts, duplicate frontier
//! references, and duplicate candidate Record IDs are Corruption.
//!
//! Synopses prune only proven NoMatch leaves. Exact predicates admit entries;
//! RaBitQ rough distances feed a global bounded candidate heap.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, RoutingMode, SearchBudgets};
use crate::runtime::routing_graph::SearchExecution;
use crate::storage::backend::ReadOps;
use crate::storage::keys::TreeKey;
use crate::storage::topology;
use crate::storage::values::{
    DrainHeader, IndexManifest, PartitionHeader, PartitionState, PartitionSynopsis,
    requires_persisted_graph,
};
use crate::storage::{PartitionMetaKey, PartitionMetaKind, ReadLogicalTxn};

use super::cache::{
    BODY_PREFETCH_BATCH, BODY_PREFETCH_MAX_BYTES, BodyEntries, BodyRequest, BodyScan, CacheKeyRef,
    CachedBody, PartitionCache, PartitionKind, estimated_body_bytes, load_bodies_lockstep,
    load_body,
};
#[cfg(test)]
use super::candidates::LeafCandidate;
use super::candidates::{GlobalCandidatePool, ReadyLeafRef};
use super::numeric::MetricKernel;
use super::plan::TreePredicates;
use super::predicate::CompiledPredicate;
use super::rabitq::RaBitQQuery;
use super::{CoopBudget, beam_width};

mod frontier;
mod partition;

use frontier::{Frontier, FrontierEntry, VisitBatch};
use partition::{PartitionReader, PrefetchedMetadata, PrefetchedSynopsis, PreparedVisit};

/// The default leaf-level base beam (design `search.md` section 6).
pub(crate) const DEFAULT_LEAF_BEAM: u32 = 384;

/// Bounds metadata prefetch; adapters independently chunk point reads.
const PARTITION_METADATA_BATCH: usize = 1_024;

/// Residual leaf predicate view passed into traversal without unpacking into
/// mutually exclusive options or cloning per tree.
#[derive(Clone, Copy, Default)]
pub(crate) enum TraversalPredicates<'a> {
    #[default]
    None,
    Shared(&'a CompiledPredicate),
    PerTree(&'a [Option<CompiledPredicate>]),
}

impl<'a> TraversalPredicates<'a> {
    fn has_any(self) -> bool {
        match self {
            Self::None => false,
            Self::Shared(_) => true,
            Self::PerTree(predicates) => predicates.iter().any(Option::is_some),
        }
    }

    fn for_tree(self, tree: u32) -> Option<&'a CompiledPredicate> {
        match self {
            Self::None => None,
            Self::Shared(predicate) => Some(predicate),
            Self::PerTree(per_tree) => per_tree
                .get(tree as usize)
                .and_then(|predicate| predicate.as_ref()),
        }
    }
}

impl<'a> From<&'a TreePredicates> for TraversalPredicates<'a> {
    fn from(predicates: &'a TreePredicates) -> Self {
        match predicates {
            TreePredicates::None => Self::None,
            TreePredicates::Shared(predicate) => Self::Shared(predicate),
            TreePredicates::PerTree(per_tree) => Self::PerTree(per_tree.as_slice()),
        }
    }
}

impl<'a> From<Option<&'a CompiledPredicate>> for TraversalPredicates<'a> {
    fn from(predicate: Option<&'a CompiledPredicate>) -> Self {
        match predicate {
            Some(predicate) => Self::Shared(predicate),
            None => Self::None,
        }
    }
}

/// Internal routing policy resolved from [`SearchOptions::routing_mode`],
/// local-graph availability, and predicate presence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TraversalRouting {
    /// Score every child centroid via SoA exact scan.
    Exact,
    /// Explicitly bounded HNSW routing (no Exact fallback; top-B beam).
    ExplicitHnsw { ef_search: usize },
    /// Automatic filtered routing on a `LocalGraphIndex`: route internal
    /// partitions via HNSW first (`max(ef_search, beam)`), falling back lazily
    /// to Exact scan on a parent only if its HNSW-selected leaves run dry
    /// before reaching `leaf_beam` effective leaves.
    LazyHnswFallback { ef_search: usize },
}

impl TraversalRouting {
    const fn enables_continuation(self, has_predicate: bool) -> bool {
        has_predicate && !matches!(self, Self::ExplicitHnsw { .. })
    }

    const fn hnsw_ef_search(self) -> Option<(usize, bool)> {
        match self {
            Self::Exact => None,
            Self::ExplicitHnsw { ef_search } => Some((ef_search, false)),
            Self::LazyHnswFallback { ef_search } => Some((ef_search, true)),
        }
    }
}

impl From<RoutingMode> for TraversalRouting {
    fn from(mode: RoutingMode) -> Self {
        match mode {
            RoutingMode::Exact => Self::Exact,
            RoutingMode::PartitionLocalHnsw { ef_search } => Self::ExplicitHnsw { ef_search },
        }
    }
}

/// One pending entry in a hit-resolved, miss-batched traversal wave.
enum WaveEntry {
    Hit(Arc<CachedBody>),
    Miss,
}

/// Raw snapshot bytes prefetched for one guaranteed-funded multi-tree root.
struct PrefetchedRoot {
    tree: u32,
    header: Option<Bytes>,
    /// `Some(raw)` when a speculative `Synopsis` was fetched in the root batch;
    /// `None` when omitted (no predicate, no synopsis schema, or likely warm).
    speculative_synopsis: Option<Option<Bytes>>,
    likely_warm_synopsis: bool,
}

/// Compact per-slot metadata decoded from `visit_beam`'s primary `batch_get_raw`.
struct RawPrimarySlot {
    header: Result<PartitionHeader>,
    /// `Some(raw)` if `Synopsis` was fetched in batch #1; `None` if not needed
    /// or omitted due to `likely_warm`.
    synopsis_raw: Option<Option<Bytes>>,
    needs_synopsis: bool,
    likely_warm: bool,
}

/// Compact follow-up metadata item indexed by ascending slot ordinal.
struct FollowupSlot {
    slot: usize,
    stale_synopsis: Option<Option<Bytes>>,
    drain_header: Option<Option<Bytes>>,
    drain_synopsis: Option<Option<Bytes>>,
}

/// Tracks per-tree queued leaf counts during one `EffectiveLeaves` sub-batch
/// without allocating a map on single-tree queries.
enum SubBatchLeafCounts {
    Single { tree: u32, count: u32 },
    Multi(HashMap<u32, u32>),
}

impl SubBatchLeafCounts {
    fn new(single_tree: bool) -> Self {
        if single_tree {
            Self::Single {
                tree: u32::MAX,
                count: 0,
            }
        } else {
            Self::Multi(HashMap::new())
        }
    }

    fn get(&self, tree: u32) -> u32 {
        match self {
            Self::Single {
                tree: current,
                count,
            } => {
                if *current == tree {
                    *count
                } else {
                    0
                }
            }
            Self::Multi(map) => map.get(&tree).copied().unwrap_or(0),
        }
    }

    fn increment(&mut self, tree: u32) {
        match self {
            Self::Single {
                tree: current,
                count,
            } => {
                *current = tree;
                *count = count.saturating_add(1);
            }
            Self::Multi(map) => {
                let entry = map.entry(tree).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
    }
}

/// One bounded traversal request over the enumerated trees of one snapshot.
///
/// `routing` is the validated, metric-preprocessed, rotated query vector.
/// `trees` are the materialized eligible trees in canonical Tree Key order.
/// `budgets` bound visited partitions, while `rerank_capacity` bounds the
/// global candidate pool. All entries in an admitted leaf are
/// considered; their count is observational. `leaf_beam` is
/// the leaf-level base beam; [`DEFAULT_LEAF_BEAM`] is the production default.
pub(crate) struct TraversalRequest<'a> {
    routing: Arc<[f32]>,
    trees: &'a [TreeKey],
    predicates: TraversalPredicates<'a>,
    prefetched_root_header: Option<PartitionHeader>,
    budgets: SearchBudgets,
    rerank_capacity: usize,
    leaf_beam: u32,
    routing_mode: TraversalRouting,
}

impl<'a> TraversalRequest<'a> {
    /// Sets the positive global exact-rerank candidate pool capacity.
    pub(crate) fn with_rerank_capacity(mut self, capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::invalid_argument());
        }
        self.rerank_capacity = capacity;
        Ok(self)
    }

    /// Supplies a snapshot-consistent root Header prefetched during startup
    /// for tree ordinal `0` so the root visit avoids a second point read.
    pub(crate) fn with_prefetched_root_header(mut self, header: Option<PartitionHeader>) -> Self {
        self.prefetched_root_header = header;
        self
    }

    /// Uses the already validated and resolved internal routing mode.
    pub(crate) fn with_routing_mode(mut self, mode: impl Into<TraversalRouting>) -> Self {
        self.routing_mode = mode.into();
        self
    }

    /// Creates one traversal request, rejecting a zero beam.
    pub(crate) fn new(
        routing: Arc<[f32]>,
        trees: &'a [TreeKey],
        predicates: impl Into<TraversalPredicates<'a>>,
        budgets: SearchBudgets,
        leaf_beam: u32,
    ) -> Result<Self> {
        if leaf_beam == 0 {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            routing,
            trees,
            predicates: predicates.into(),
            prefetched_root_header: None,
            budgets,
            rerank_capacity: 64,
            leaf_beam,
            routing_mode: TraversalRouting::Exact,
        })
    }
}

/// The bounded, deterministic result of forest traversal.
///
/// Candidates are merged across every visited leaf for global selection, which
/// owns their final rough-distance/Record-ID ordering. Reports visited-partition
/// and Leaf Entry usage together with partition budget exhaustion.
pub(crate) struct TraversalOutcome {
    candidates: GlobalCandidatePool,
    visited_partitions: u32,
    visited_leaf_entries: u64,
    partition_budget_exhausted: bool,
}

impl TraversalOutcome {
    /// Returns the merged candidate pool before global selection.
    #[cfg(test)]
    pub(crate) fn candidates(&self) -> &[LeafCandidate] {
        self.candidates.candidates()
    }

    /// Consumes the outcome and returns the merged candidates.
    #[must_use]
    pub(crate) fn into_candidates(self) -> GlobalCandidatePool {
        self.candidates
    }

    /// Returns the distinct partition bodies logically visited.
    #[must_use]
    pub(crate) const fn visited_partitions(&self) -> u32 {
        self.visited_partitions
    }

    /// Returns the Leaf Entries read and considered under the exact predicate.
    #[must_use]
    pub(crate) const fn visited_leaf_entries(&self) -> u64 {
        self.visited_leaf_entries
    }

    /// Returns whether the depleted Partition budget prevented eligible work.
    #[must_use]
    pub(crate) const fn partition_budget_exhausted(&self) -> bool {
        self.partition_budget_exhausted
    }
}

impl fmt::Debug for TraversalOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Counts and flags are safe; candidate Record IDs stay redacted.
        formatter
            .debug_struct("TraversalOutcome")
            .field("candidates", &self.candidates.candidates().len())
            .field("visited_partitions", &self.visited_partitions)
            .field("visited_leaf_entries", &self.visited_leaf_entries)
            .field(
                "partition_budget_exhausted",
                &self.partition_budget_exhausted,
            )
            .finish()
    }
}

/// Traverses every requested tree under one consistent snapshot (test wrapper).
#[cfg(test)]
pub(crate) async fn traverse<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    kernel: impl Into<MetricKernel>,
    request: TraversalRequest<'_>,
    execution: &SearchExecution<'_>,
    coop: &mut CoopBudget,
) -> Result<TraversalOutcome> {
    traverse_with_leaf_observer(txn, cache, kernel, request, execution, coop, &mut |_| {}).await
}

/// Traverses every requested tree under one consistent snapshot, notifying
/// `on_leaf` after each admitted Leaf Partition is scanned.
///
/// Production search passes an inline no-op closure so zero observation overhead
/// remains in the hot loop; untimed diagnostics observe visited leaves without
/// feature-gated fields or mutexes inside traversal.
pub(crate) async fn traverse_with_leaf_observer<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    kernel: impl Into<MetricKernel>,
    mut request: TraversalRequest<'_>,
    execution: &SearchExecution<'_>,
    coop: &mut CoopBudget,
    on_leaf: &mut impl FnMut(PartitionKey),
) -> Result<TraversalOutcome> {
    if let TraversalPredicates::PerTree(per_tree) = request.predicates
        && per_tree.len() != request.trees.len()
    {
        return Err(Error::invalid_argument());
    }
    let prefetched_root_header = request.prefetched_root_header.take();
    let kernel = kernel.into();
    kernel.validate_routing(&request.routing)?;
    let manifest = txn.require_manifest()?;
    let query = RaBitQQuery::from_validated(&request.routing, manifest.config().metric());
    let has_predicate = request.predicates.has_any();
    let enable_continuation = request.routing_mode.enables_continuation(has_predicate);
    let input_bytes = request.trees.iter().try_fold(
        request
            .routing
            .len()
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| bytes.checked_add(query.heap_bytes()))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?,
        |bytes, tree_key| {
            bytes
                .checked_add(2 * size_of::<TreeKey>() + tree_key.as_bytes().len() + 64)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
        },
    )?;
    let context = VisitContext {
        input_bytes,
        execution,
        manifest,
        cache,
        kernel,
        query: &query,
        request,
    };
    let capacity = context.request.rerank_capacity;
    let mut state = Traversal::seed(context.request.trees, capacity, prefetched_root_header)?;
    if enable_continuation {
        state.frontier.enable_continuation(
            context.request.leaf_beam,
            context.request.trees.len(),
            context.request.budgets.visited_partitions(),
        )?;
        state
            .frontier
            .check_retained(&context, 0, 0, state.candidates.heap_bytes()?)?;
    }
    state.run(txn, &context, coop, on_leaf).await?;
    Ok(state.finish(context.request.budgets.visited_partitions()))
}

/// The manifest-bound inputs shared by every partition visit.
struct VisitContext<'a> {
    input_bytes: usize,
    execution: &'a SearchExecution<'a>,
    manifest: &'a IndexManifest,
    cache: &'a PartitionCache,
    kernel: MetricKernel,
    query: &'a RaBitQQuery,
    request: TraversalRequest<'a>,
}

impl<'a> VisitContext<'a> {
    /// Returns the residual predicate active for `tree`, if any.
    fn predicate_for_tree(&self, tree: u32) -> Option<&'a CompiledPredicate> {
        self.request.predicates.for_tree(tree)
    }
}

/// Coordinates snapshot reads, internal routing, and complete leaf scans.
struct Traversal {
    frontier: Frontier,
    partitions: PartitionReader,
    candidates: GlobalCandidatePool,
    visited_leaf_entries: u64,
    prefetched_root_header: Option<PartitionHeader>,
    prefetched_roots: VecDeque<PrefetchedRoot>,
    eligible_scratch: Vec<usize>,
}

impl Traversal {
    /// Seeds all eligible roots without charging visits before metadata is read.
    fn seed(
        trees: &[TreeKey],
        capacity: usize,
        prefetched_root_header: Option<PartitionHeader>,
    ) -> Result<Self> {
        Ok(Self {
            frontier: Frontier::seed(trees)?,
            partitions: PartitionReader::default(),
            candidates: GlobalCandidatePool::new(capacity),
            visited_leaf_entries: 0,
            prefetched_root_header,
            prefetched_roots: VecDeque::new(),
            eligible_scratch: Vec::new(),
        })
    }

    /// Advances funded work until the forest drains or the partition budget stops it.
    async fn run<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        loop {
            let remaining =
                context.request.budgets.visited_partitions() - self.partitions.visited_partitions();
            if remaining == 0 {
                break;
            }
            if self.frontier.frontier_is_empty() {
                self.expand_fallback_parents(txn, context, remaining, coop)
                    .await?;
            }
            let Some(batch) = self.frontier.next_batch(remaining)? else {
                break;
            };
            if self.partitions.visited_partitions() > 0 {
                coop.consume(256, &|| context.execution.checkpoint())
                    .await?;
            } else {
                context.execution.checkpoint()?;
            }
            match batch {
                VisitBatch::Single(entry) => {
                    self.visit_partition(txn, context, entry, coop, on_leaf)
                        .await?;
                }
                VisitBatch::RootBatch(entries) => {
                    self.visit_root_batch(txn, context, &entries, coop, on_leaf)
                        .await?;
                }
                VisitBatch::Prefetch {
                    entries,
                    allow_early_stop,
                } => {
                    self.visit_beam(txn, context, &entries, allow_early_stop, coop, on_leaf)
                        .await?;
                }
            }
        }
        Ok(())
    }

    /// Lazily scans HNSW-routed parents whose HNSW-selected children ran dry
    /// before their tree reached `leaf_beam` effective leaves.
    ///
    /// Does not re-charge `visited_partitions` because each parent was already
    /// visited once, and reuses the warm `InternalGraph` cached by its HNSW pass.
    async fn expand_fallback_parents<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        remaining: u32,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let parents = self.frontier.take_needed_fallback_parents();
        for parent in parents {
            context.execution.checkpoint()?;
            let tree_key = &context.request.trees[parent.entry.tree as usize];
            let body = load_body(
                txn,
                context.cache,
                context.manifest,
                tree_key,
                parent.entry.partition,
                &parent.header,
                &|| context.execution.checkpoint(),
            )
            .await?;
            self.frontier
                .visit_internal(
                    context,
                    parent.entry.tree,
                    &parent.header,
                    &body,
                    remaining,
                    self.candidates.heap_bytes()?,
                    &parent.hnsw_emitted,
                    coop,
                )
                .await?;
        }
        Ok(())
    }

    /// Flushes a hit-resolved, miss-batched wave in exact deterministic order.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper carries mutable wave buffers and leaf observer without bundling allocations"
    )]
    async fn flush_wave<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        wave: &mut Vec<(PreparedVisit<'a>, WaveEntry)>,
        misses: &mut Vec<BodyScan>,
        miss_bytes: &mut usize,
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        if wave.is_empty() {
            return Ok(());
        }
        let mut loaded = load_bodies_lockstep(
            txn,
            context.cache,
            context.manifest,
            std::mem::take(misses),
            &|| context.execution.checkpoint(),
        )
        .await?
        .into_iter();
        *miss_bytes = 0;
        for (visit, slot) in wave.drain(..) {
            let body = match slot {
                WaveEntry::Hit(body) => body,
                WaveEntry::Miss => loaded
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?,
            };
            self.visit_body(context, &visit, &body, coop, on_leaf)
                .await?;
        }
        Ok(())
    }

    /// Executes a batch of metadata-validated visits through one batched
    /// `PartitionCache::lookup_batch`, coalescing cache misses into lockstep
    /// `batch_scan` waves and routing `PartitionLocalHnsw` internals in order.
    async fn execute_prepared_wave<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: Vec<PreparedVisit<'a>>,
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        if prepared.is_empty() {
            return Ok(());
        }
        let index = context.manifest.logical_index_id();
        let hnsw_routing = context.request.routing_mode.hnsw_ef_search();
        let is_graph_routed = |visit: &PreparedVisit<'_>| {
            hnsw_routing.is_some()
                && requires_persisted_graph(visit.header.level(), visit.header.entry_count())
        };
        let lookup_keys: Vec<_> = prepared
            .iter()
            .filter(|visit| !is_graph_routed(visit))
            .map(|visit| {
                let kind = if visit.header.level() == 1 {
                    PartitionKind::Leaf
                } else {
                    PartitionKind::Internal
                };
                (
                    CacheKeyRef::new(
                        index,
                        &context.request.trees[visit.entry.tree as usize],
                        visit.entry.partition,
                        kind,
                    ),
                    visit.header.cache_epoch(),
                )
            })
            .collect();
        let mut cached_hits = context.cache.lookup_batch(&lookup_keys).into_iter();

        let dimension = context.manifest.config().dimension();
        let wave_byte_limit = BODY_PREFETCH_MAX_BYTES.min(context.execution.working_byte_limit());
        let mut wave: Vec<(PreparedVisit<'_>, WaveEntry)> = Vec::new();
        let mut misses: Vec<BodyScan> = Vec::new();
        let mut miss_bytes: usize = 0;

        for visit in prepared {
            if let Some((ef_search, retain_fallback)) = hnsw_routing
                && requires_persisted_graph(visit.header.level(), visit.header.entry_count())
            {
                let child_level = visit.header.level().saturating_sub(1);
                let beam = beam_width(context.request.leaf_beam, child_level) as usize;
                // Warm `InternalGraph` hits with `beam >= n` score every child
                // directly via `visit_internal` without graph-search ceremony.
                if beam >= visit.header.entry_count() as usize {
                    let key = CacheKeyRef::new(
                        index,
                        &context.request.trees[visit.entry.tree as usize],
                        visit.entry.partition,
                        PartitionKind::Internal,
                    );
                    if let Some(body) = context
                        .cache
                        .lookup_internal_graph_hit(key, visit.header.cache_epoch())
                    {
                        self.flush_wave(
                            txn,
                            context,
                            &mut wave,
                            &mut misses,
                            &mut miss_bytes,
                            coop,
                            on_leaf,
                        )
                        .await?;
                        let remaining = context.request.budgets.visited_partitions()
                            - self.partitions.visited_partitions();
                        self.frontier
                            .visit_internal(
                                context,
                                visit.entry.tree,
                                &visit.header,
                                &body,
                                remaining,
                                self.candidates.heap_bytes()?,
                                &[],
                                coop,
                            )
                            .await?;
                        continue;
                    }
                }
                self.flush_wave(
                    txn,
                    context,
                    &mut wave,
                    &mut misses,
                    &mut miss_bytes,
                    coop,
                    on_leaf,
                )
                .await?;
                let remaining = context.request.budgets.visited_partitions()
                    - self.partitions.visited_partitions();
                self.frontier
                    .visit_graph(
                        txn,
                        context,
                        &visit,
                        ef_search,
                        retain_fallback,
                        remaining,
                        self.candidates.heap_bytes()?,
                        coop,
                    )
                    .await?;
                continue;
            }

            let cached_body = cached_hits.next().flatten();
            if let Some(body) = cached_body {
                if wave.is_empty() {
                    self.visit_body(context, &visit, &body, coop, on_leaf)
                        .await?;
                } else {
                    wave.push((visit, WaveEntry::Hit(body)));
                }
            } else {
                let kind = if visit.header.level() == 1 {
                    PartitionKind::Leaf
                } else {
                    PartitionKind::Internal
                };
                let request = BodyRequest {
                    tree_key: &context.request.trees[visit.entry.tree as usize],
                    partition: visit.entry.partition,
                    header: &visit.header,
                };
                let scan = BodyScan::new(context.manifest, &request, kind)?;
                let estimated = estimated_body_bytes(&visit.header, dimension);
                if !misses.is_empty()
                    && (misses.len() >= BODY_PREFETCH_BATCH
                        || miss_bytes.saturating_add(estimated) > wave_byte_limit)
                {
                    self.flush_wave(
                        txn,
                        context,
                        &mut wave,
                        &mut misses,
                        &mut miss_bytes,
                        coop,
                        on_leaf,
                    )
                    .await?;
                }
                misses.push(scan);
                miss_bytes = miss_bytes.saturating_add(estimated);
                wave.push((visit, WaveEntry::Miss));
                if misses.len() >= BODY_PREFETCH_BATCH || miss_bytes >= wave_byte_limit {
                    self.flush_wave(
                        txn,
                        context,
                        &mut wave,
                        &mut misses,
                        &mut miss_bytes,
                        coop,
                        on_leaf,
                    )
                    .await?;
                }
            }
        }
        self.flush_wave(
            txn,
            context,
            &mut wave,
            &mut misses,
            &mut miss_bytes,
            coop,
            on_leaf,
        )
        .await
    }

    /// Batches a funded non-root prefix without changing its visitation order.
    ///
    /// Uses `batch_get_raw` with `PartitionCache::has_synopsis_batch` /
    /// `peek_synopsis_batch` so warm leaves skip KV `Synopsis` reads while cold
    /// leaves keep `(Header, Synopsis)` adjacent for FDB range coalescing.
    /// Level-1 `ReceivingSplit` leaves and stale synopsis fallbacks coalesce
    /// into one follow-up `batch_get_raw` using a compact slot-ordered cursor.
    async fn visit_beam<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        entries: &[FrontierEntry],
        allow_early_stop: bool,
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        let index = context.manifest.logical_index_id();
        let has_synopsis = context.manifest.has_synopsis();

        // 1. Pre-peek PartitionCache for leaves needing a synopsis so likely-warm
        //    leaves fetch only Header while cold leaves keep (Header, Synopsis)
        //    adjacent for FDB consecutive-key coalescing.
        let mut syn_slots = Vec::new();
        let mut syn_reqs = Vec::new();
        if has_synopsis {
            for (slot, &entry) in entries.iter().enumerate() {
                if entry.is_leaf() && context.predicate_for_tree(entry.tree).is_some() {
                    syn_slots.push(slot);
                    syn_reqs.push((&context.request.trees[entry.tree as usize], entry.partition));
                }
            }
        }
        let likely_warm_flags = context.cache.has_synopsis_batch(index, &syn_reqs);

        // 2. Primary slab-packed raw metadata read.
        let mut meta_keys = Vec::with_capacity(entries.len() + syn_slots.len());
        let mut syn_cursor = 0_usize;
        for (slot, &entry) in entries.iter().enumerate() {
            let tree_key = &context.request.trees[entry.tree as usize];
            meta_keys.push(PartitionMetaKey {
                tree_key,
                partition: entry.partition,
                kind: PartitionMetaKind::Header,
            });
            if syn_cursor < syn_slots.len() && syn_slots[syn_cursor] == slot {
                let warm = likely_warm_flags[syn_cursor];
                syn_cursor += 1;
                if !warm {
                    meta_keys.push(PartitionMetaKey {
                        tree_key,
                        partition: entry.partition,
                        kind: PartitionMetaKind::Synopsis,
                    });
                }
            }
        }
        let mut raw_values = txn.batch_get_raw(&meta_keys).await?.into_iter();

        let mut primary = Vec::with_capacity(entries.len());
        let mut warm_epoch_slots = Vec::new();
        let mut warm_epoch_reqs = Vec::new();
        let mut drain_plan: Vec<(usize, bool, bool)> = Vec::new();
        syn_cursor = 0;
        for (slot, &entry) in entries.iter().enumerate() {
            let header = raw_values
                .next()
                .flatten()
                .ok_or_else(|| Error::new(ErrorKind::Corruption))
                .and_then(PartitionHeader::decode_raw);
            let (needs_synopsis, likely_warm) =
                if syn_cursor < syn_slots.len() && syn_slots[syn_cursor] == slot {
                    let warm = likely_warm_flags[syn_cursor];
                    syn_cursor += 1;
                    (true, warm)
                } else {
                    (false, false)
                };
            let synopsis_raw = if needs_synopsis && !likely_warm {
                Some(raw_values.next().flatten())
            } else {
                None
            };
            if let Ok(decoded) = &header
                && entry.expected_level.map(NonZeroU32::get) == Some(decoded.level())
            {
                if decoded.has_drain_sidecar() {
                    drain_plan.push((slot, needs_synopsis, likely_warm));
                } else if likely_warm {
                    warm_epoch_slots.push(slot);
                    warm_epoch_reqs.push((
                        &context.request.trees[entry.tree as usize],
                        entry.partition,
                        decoded.cache_epoch(),
                    ));
                }
            }
            primary.push(RawPrimarySlot {
                header,
                synopsis_raw,
                needs_synopsis,
                likely_warm,
            });
        }

        // 3. Epoch-validate likely-warm synopses and coalesce any stale misses +
        //    ReceivingSplit drain sidecars into at most one follow-up batch_get_raw.
        let warm_results = context.cache.peek_synopsis_batch(index, &warm_epoch_reqs);
        let mut cached_synopses: VecDeque<(usize, Arc<PartitionSynopsis>)> = VecDeque::new();
        let mut stale_slots = Vec::new();
        for (slot, result) in warm_epoch_slots.into_iter().zip(warm_results) {
            match result {
                Some(arc) => cached_synopses.push_back((slot, arc)),
                None => stale_slots.push(slot),
            }
        }

        let mut followups: VecDeque<FollowupSlot> = VecDeque::new();
        if !stale_slots.is_empty() || !drain_plan.is_empty() {
            // Merge sorted `stale_slots` and `drain_plan` into one slot-ordered key list.
            enum PlanItem {
                Stale(usize),
                Drain {
                    slot: usize,
                    needs_synopsis: bool,
                    missing_base_synopsis: bool,
                },
            }
            let mut plan = Vec::with_capacity(stale_slots.len() + drain_plan.len());
            let mut s_idx = 0;
            let mut d_idx = 0;
            while s_idx < stale_slots.len() || d_idx < drain_plan.len() {
                let take_stale = match (stale_slots.get(s_idx), drain_plan.get(d_idx)) {
                    (Some(&s), Some(&(d, _, _))) => s < d,
                    (Some(_), None) => true,
                    (None, Some(_)) => false,
                    (None, None) => break,
                };
                if take_stale {
                    plan.push(PlanItem::Stale(stale_slots[s_idx]));
                    s_idx += 1;
                } else {
                    let (slot, needs_synopsis, missing_base_synopsis) = drain_plan[d_idx];
                    plan.push(PlanItem::Drain {
                        slot,
                        needs_synopsis,
                        missing_base_synopsis,
                    });
                    d_idx += 1;
                }
            }
            let mut followup_keys = Vec::with_capacity(plan.len() * 3);
            for item in &plan {
                match *item {
                    PlanItem::Stale(slot) => {
                        let entry = entries[slot];
                        followup_keys.push(PartitionMetaKey {
                            tree_key: &context.request.trees[entry.tree as usize],
                            partition: entry.partition,
                            kind: PartitionMetaKind::Synopsis,
                        });
                    }
                    PlanItem::Drain {
                        slot,
                        needs_synopsis,
                        missing_base_synopsis,
                    } => {
                        let entry = entries[slot];
                        let tree_key = &context.request.trees[entry.tree as usize];
                        // Keep (DrainHeader=0x08, DrainSynopsis=0x09) adjacent for FDB coalescing.
                        followup_keys.push(PartitionMetaKey {
                            tree_key,
                            partition: entry.partition,
                            kind: PartitionMetaKind::DrainHeader,
                        });
                        if needs_synopsis {
                            followup_keys.push(PartitionMetaKey {
                                tree_key,
                                partition: entry.partition,
                                kind: PartitionMetaKind::DrainSynopsis,
                            });
                            if missing_base_synopsis {
                                followup_keys.push(PartitionMetaKey {
                                    tree_key,
                                    partition: entry.partition,
                                    kind: PartitionMetaKind::Synopsis,
                                });
                            }
                        }
                    }
                }
            }
            let mut followup_vals = txn.batch_get_raw(&followup_keys).await?.into_iter();
            for item in plan {
                match item {
                    PlanItem::Stale(slot) => {
                        followups.push_back(FollowupSlot {
                            slot,
                            stale_synopsis: Some(followup_vals.next().flatten()),
                            drain_header: None,
                            drain_synopsis: None,
                        });
                    }
                    PlanItem::Drain {
                        slot,
                        needs_synopsis,
                        missing_base_synopsis,
                    } => {
                        let drain_header = Some(followup_vals.next().flatten());
                        let (drain_synopsis, stale_synopsis) = if needs_synopsis {
                            let ds = Some(followup_vals.next().flatten());
                            let bs = if missing_base_synopsis {
                                Some(followup_vals.next().flatten())
                            } else {
                                None
                            };
                            (ds, bs)
                        } else {
                            (None, None)
                        };
                        followups.push_back(FollowupSlot {
                            slot,
                            stale_synopsis,
                            drain_header,
                            drain_synopsis,
                        });
                    }
                }
            }
        }

        // 4. Validate, prune, and execute in deterministic order.
        //    When `allow_early_stop` is true (EffectiveLeaves speculative refill),
        //    sub-batch at each tree's remaining effective allowance so excess
        //    speculative leaves are never charged or body-scanned once a tree
        //    hits `leaf_beam`, while reusing the already-prefetched metadata on
        //    zero extra `batch_get_raw` RTTs.
        let mut primary = primary.into_iter().enumerate().peekable();
        let mut synopses_to_install = Vec::new();
        let single_tree = context.request.trees.len() == 1;
        while primary.peek().is_some() {
            let mut prepared = Vec::new();
            let mut queued = SubBatchLeafCounts::new(single_tree);
            while let Some(&(slot, _)) = primary.peek() {
                let entry = entries[slot];
                if allow_early_stop && self.frontier.is_tree_satisfied(entry.tree) {
                    let _ = primary.next();
                    if cached_synopses.front().is_some_and(|(s, _)| *s == slot) {
                        cached_synopses.pop_front();
                    }
                    if followups.front().is_some_and(|f| f.slot == slot) {
                        followups.pop_front();
                    }
                    continue;
                }
                if allow_early_stop
                    && entry.is_leaf()
                    && queued.get(entry.tree)
                        >= self.frontier.remaining_effective_allowance(entry.tree)
                {
                    break;
                }
                let Some((_, raw_slot)) = primary.next() else {
                    break;
                };
                coop.consume(256, &|| context.execution.checkpoint())
                    .await?;

                let cached_syn = if cached_synopses.front().is_some_and(|(s, _)| *s == slot) {
                    cached_synopses.pop_front().map(|(_, arc)| arc)
                } else {
                    None
                };
                let followup = if followups.front().is_some_and(|f| f.slot == slot) {
                    followups.pop_front()
                } else {
                    None
                };

                let header = raw_slot.header?;
                let synopsis = if !raw_slot.needs_synopsis {
                    None
                } else if let Some(arc) = cached_syn {
                    Some(PrefetchedSynopsis::Cached(arc))
                } else if let Some(raw_opt) = raw_slot.synopsis_raw {
                    Some(PrefetchedSynopsis::Raw(
                        raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?,
                    ))
                } else if let Some(raw_opt) =
                    followup.as_ref().and_then(|f| f.stale_synopsis.clone())
                {
                    Some(PrefetchedSynopsis::Raw(
                        raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?,
                    ))
                } else if raw_slot.likely_warm {
                    // Header level mismatch prevented epoch check; `prepare` will reject level mismatch.
                    None
                } else {
                    return Err(Error::new(ErrorKind::Corruption));
                };
                let drain =
                    match followup.and_then(|f| f.drain_header.map(|dh| (dh, f.drain_synopsis))) {
                        Some((dh_raw, ds_raw)) => {
                            let drain_header = DrainHeader::decode_raw(
                                dh_raw.ok_or_else(|| Error::new(ErrorKind::Corruption))?,
                            )?;
                            let drain_synopsis = match ds_raw {
                                Some(raw_opt) => {
                                    Some(raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?)
                                }
                                None => None,
                            };
                            Some((drain_header, drain_synopsis))
                        }
                        None => None,
                    };

                if let Some(visit) = self
                    .partitions
                    .prepare(
                        txn,
                        context,
                        &mut self.frontier,
                        entry,
                        Some(PrefetchedMetadata {
                            header,
                            synopsis,
                            drain,
                        }),
                        &mut synopses_to_install,
                    )
                    .await?
                {
                    if allow_early_stop && entry.is_leaf() {
                        queued.increment(entry.tree);
                    }
                    prepared.push(visit);
                }
            }
            if !synopses_to_install.is_empty() {
                context
                    .cache
                    .install_synopsis_batch(std::mem::take(&mut synopses_to_install));
            }
            if !prepared.is_empty() {
                self.execute_prepared_wave(txn, context, prepared, coop, on_leaf)
                    .await?;
            }
        }
        Ok(())
    }

    /// Batches both `Header` (+ speculative `Synopsis`) and `Ready | Splitting`
    /// body scans for guaranteed-funded multi-tree roots, pausing and requeuing
    /// trailing roots immediately if any root is `DrainingSplit` so injected
    /// root-split targets always execute ahead of later trees.
    async fn visit_root_batch<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        entries: &[FrontierEntry],
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        let index = context.manifest.logical_index_id();
        let has_synopsis = context.manifest.has_synopsis();
        let root = topology::root_partition();

        // Prefetch any entries in this batch not already sitting in `self.prefetched_roots`.
        let already_prefetched = entries
            .iter()
            .zip(self.prefetched_roots.iter())
            .take_while(|(entry, cached)| entry.tree == cached.tree)
            .count();
        let to_fetch = &entries[already_prefetched..];
        if !to_fetch.is_empty() {
            let mut syn_indices = Vec::new();
            let mut syn_reqs = Vec::new();
            if has_synopsis {
                for (i, &entry) in to_fetch.iter().enumerate() {
                    if context.predicate_for_tree(entry.tree).is_some() {
                        syn_indices.push(i);
                        syn_reqs.push((&context.request.trees[entry.tree as usize], root));
                    }
                }
            }
            let warm_flags = context.cache.has_synopsis_batch(index, &syn_reqs);
            let mut meta_keys = Vec::with_capacity(to_fetch.len() + syn_indices.len());
            let mut syn_cursor = 0;
            for (i, &entry) in to_fetch.iter().enumerate() {
                let tree_key = &context.request.trees[entry.tree as usize];
                meta_keys.push(PartitionMetaKey {
                    tree_key,
                    partition: root,
                    kind: PartitionMetaKind::Header,
                });
                if syn_cursor < syn_indices.len() && syn_indices[syn_cursor] == i {
                    let warm = warm_flags[syn_cursor];
                    syn_cursor += 1;
                    if !warm {
                        meta_keys.push(PartitionMetaKey {
                            tree_key,
                            partition: root,
                            kind: PartitionMetaKind::Synopsis,
                        });
                    }
                }
            }
            let mut values = txn.batch_get_raw(&meta_keys).await?.into_iter();
            syn_cursor = 0;
            for (i, &entry) in to_fetch.iter().enumerate() {
                let header = values.next().flatten();
                let (speculative_synopsis, likely_warm_synopsis) =
                    if syn_cursor < syn_indices.len() && syn_indices[syn_cursor] == i {
                        let warm = warm_flags[syn_cursor];
                        syn_cursor += 1;
                        if warm {
                            (None, true)
                        } else {
                            (Some(values.next().flatten()), false)
                        }
                    } else {
                        (None, false)
                    };
                self.prefetched_roots.push_back(PrefetchedRoot {
                    tree: entry.tree,
                    header,
                    speculative_synopsis,
                    likely_warm_synopsis,
                });
            }
        }

        let mut prepared = Vec::with_capacity(entries.len());
        let mut synopses_to_install = Vec::new();
        for (idx, &entry) in entries.iter().enumerate() {
            coop.consume(256, &|| context.execution.checkpoint())
                .await?;
            let prefetched = self.pop_prefetched_root_metadata(context, entry)?;
            let is_draining = prefetched.header.state() == PartitionState::DrainingSplit;
            if is_draining && idx + 1 < entries.len() {
                // Requeue trailing roots BEFORE `prepare` injects this root's
                // split targets so targets sit strictly ahead of later trees.
                self.frontier.requeue_roots(&entries[idx + 1..]);
            }
            if let Some(visit) = self
                .partitions
                .prepare(
                    txn,
                    context,
                    &mut self.frontier,
                    entry,
                    Some(prefetched),
                    &mut synopses_to_install,
                )
                .await?
            {
                prepared.push(visit);
            }
            if is_draining {
                break;
            }
        }
        if !synopses_to_install.is_empty() {
            context.cache.install_synopsis_batch(synopses_to_install);
        }
        self.execute_prepared_wave(txn, context, prepared, coop, on_leaf)
            .await
    }

    /// Consumes the front `PrefetchedRoot` for `entry.tree`, decoding its
    /// header and resolving any cached or raw speculative leaf synopsis.
    fn pop_prefetched_root_metadata(
        &mut self,
        context: &VisitContext<'_>,
        entry: FrontierEntry,
    ) -> Result<PrefetchedMetadata> {
        let root = self
            .prefetched_roots
            .pop_front()
            .filter(|front| front.tree == entry.tree)
            .ok_or_else(|| Error::new(ErrorKind::Backend))?;
        let header = PartitionHeader::decode_raw(
            root.header
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?,
        )?;
        let synopsis = if header.level() == 1 {
            if let Some(raw_opt) = root.speculative_synopsis {
                Some(PrefetchedSynopsis::Raw(
                    raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?,
                ))
            } else if root.likely_warm_synopsis {
                let index = context.manifest.logical_index_id();
                let tree_key = &context.request.trees[entry.tree as usize];
                context
                    .cache
                    .peek_synopsis_batch(
                        index,
                        &[(tree_key, entry.partition, header.cache_epoch())],
                    )
                    .pop()
                    .flatten()
                    .map(PrefetchedSynopsis::Cached)
            } else {
                None
            }
        } else {
            None
        };
        Ok(PrefetchedMetadata {
            header,
            synopsis,
            drain: None,
        })
    }

    /// Takes any already-prefetched root metadata for a single root visit.
    fn take_prefetched_root(
        &mut self,
        context: &VisitContext<'_>,
        entry: FrontierEntry,
    ) -> Result<Option<PrefetchedMetadata>> {
        if entry.tree == 0
            && let Some(header) = self.prefetched_root_header.take()
        {
            return Ok(Some(PrefetchedMetadata {
                header,
                synopsis: None,
                drain: None,
            }));
        }
        if self
            .prefetched_roots
            .front()
            .is_some_and(|front| front.tree == entry.tree)
        {
            return Ok(Some(self.pop_prefetched_root_metadata(context, entry)?));
        }
        Ok(None)
    }

    /// Loads a single visit when a single root or a 1-entry batch is active.
    async fn visit_partition<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        entry: FrontierEntry,
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        let prefetched = if entry.is_root() {
            self.take_prefetched_root(context, entry)?
        } else {
            None
        };
        let mut synopses_to_install = Vec::new();
        let Some(visit) = self
            .partitions
            .prepare(
                txn,
                context,
                &mut self.frontier,
                entry,
                prefetched,
                &mut synopses_to_install,
            )
            .await?
        else {
            if !synopses_to_install.is_empty() {
                context.cache.install_synopsis_batch(synopses_to_install);
            }
            return Ok(());
        };
        if !synopses_to_install.is_empty() {
            context.cache.install_synopsis_batch(synopses_to_install);
        }
        let tree_key = &context.request.trees[entry.tree as usize];
        if requires_persisted_graph(visit.header.level(), visit.header.entry_count())
            && let Some((ef_search, retain_fallback)) =
                context.request.routing_mode.hnsw_ef_search()
        {
            let child_level = visit.header.level().saturating_sub(1);
            let beam = beam_width(context.request.leaf_beam, child_level) as usize;
            let remaining =
                context.request.budgets.visited_partitions() - self.partitions.visited_partitions();
            if beam >= visit.header.entry_count() as usize {
                let key = CacheKeyRef::new(
                    context.manifest.logical_index_id(),
                    tree_key,
                    entry.partition,
                    PartitionKind::Internal,
                );
                if let Some(body) = context
                    .cache
                    .lookup_internal_graph_hit(key, visit.header.cache_epoch())
                {
                    return self
                        .frontier
                        .visit_internal(
                            context,
                            entry.tree,
                            &visit.header,
                            &body,
                            remaining,
                            self.candidates.heap_bytes()?,
                            &[],
                            coop,
                        )
                        .await;
                }
            }
            return self
                .frontier
                .visit_graph(
                    txn,
                    context,
                    &visit,
                    ef_search,
                    retain_fallback,
                    remaining,
                    self.candidates.heap_bytes()?,
                    coop,
                )
                .await;
        }
        let body = load_body(
            txn,
            context.cache,
            context.manifest,
            tree_key,
            entry.partition,
            &visit.header,
            &|| context.execution.checkpoint(),
        )
        .await?;
        self.visit_body(context, &visit, &body, coop, on_leaf).await
    }

    /// Consumes complete bodies in the original deterministic traversal order.
    async fn visit_body(
        &mut self,
        context: &VisitContext<'_>,
        visit: &PreparedVisit<'_>,
        body: &CachedBody,
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        if visit.header.level() > 1 {
            let remaining =
                context.request.budgets.visited_partitions() - self.partitions.visited_partitions();
            self.frontier
                .visit_internal(
                    context,
                    visit.entry.tree,
                    &visit.header,
                    body,
                    remaining,
                    self.candidates.heap_bytes()?,
                    &[],
                    coop,
                )
                .await
        } else {
            let ready_leaf =
                (visit.header.state() == PartitionState::Ready).then_some(ReadyLeafRef {
                    tree: visit.entry.tree,
                    partition: visit.entry.partition,
                    epoch: visit.header.cache_epoch(),
                });
            self.scan_leaf(
                context,
                visit.entry.tree,
                ready_leaf,
                body,
                visit.predicate,
                coop,
            )
            .await?;
            on_leaf(visit.entry.partition);
            Ok(())
        }
    }

    /// Considers every entry of an admitted Leaf Partition, filters exactly,
    /// and admits scores to the global bounded candidate heap. The snapshot-validated cache
    /// supplies the whole decoded body; scanning has no independent entry cap.
    async fn scan_leaf(
        &mut self,
        context: &VisitContext<'_>,
        tree: u32,
        ready_leaf: Option<ReadyLeafRef>,
        body: &CachedBody,
        predicate: Option<&CompiledPredicate>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let BodyEntries::Leaf { body: leaf } = body.entries() else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        let entry_count = leaf.len();
        self.visited_leaf_entries = self
            .visited_leaf_entries
            .checked_add(entry_count as u64)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let eligible_count = if let Some(predicate) = predicate {
            let columns = leaf.columns();
            self.eligible_scratch.clear();
            let mut uncharged = 0_usize;
            for ordinal in 0..entry_count {
                if uncharged >= 64 {
                    coop.consume(uncharged * 64, &|| context.execution.checkpoint())
                        .await?;
                    uncharged = 0;
                }
                if predicate.matches_leaf_row(columns, ordinal)? {
                    self.eligible_scratch.push(ordinal);
                }
                uncharged += 1;
            }
            if uncharged > 0 {
                coop.consume(uncharged * 64, &|| context.execution.checkpoint())
                    .await?;
            }
            self.eligible_scratch.len()
        } else {
            entry_count
        };
        if eligible_count == 0 {
            return Ok(());
        }
        // Count exact eligibility, not admission to the bounded rough pool.
        // A far leaf with matches still satisfies one unit of search effort.
        self.frontier.record_effective_leaf(tree);
        if self.frontier.retains_branches()
            && self.candidates.candidates().len() < context.request.rerank_capacity
        {
            self.frontier.check_retained(
                context,
                0,
                0,
                self.candidates.projected_heap_bytes(eligible_count)?,
            )?;
        }
        let eligible = predicate.map(|_| self.eligible_scratch.as_slice());
        self.candidates
            .push_leaf(leaf, context.query, eligible, ready_leaf, coop, &|| {
                context.execution.checkpoint()
            })
            .await?;
        Ok(())
    }

    /// Reports the bounded candidate pool and traversal accounting.
    fn finish(self, partition_budget: u32) -> TraversalOutcome {
        TraversalOutcome {
            candidates: self.candidates,
            visited_partitions: self.partitions.visited_partitions(),
            visited_leaf_entries: self.visited_leaf_entries,
            // A depleted budget is exhaustion only when eligible work remains.
            partition_budget_exhausted: self.partitions.visited_partitions() == partition_budget
                && self.frontier.has_pending(),
        }
    }
}

#[cfg(test)]
mod request_tests {
    use std::sync::Arc;

    use super::{DEFAULT_LEAF_BEAM, SearchBudgets, TraversalRequest};

    #[test]
    fn request_rejects_zero_beam() {
        assert_eq!(DEFAULT_LEAF_BEAM, 384);
        let budgets = SearchBudgets::new(1_024, 8).expect("valid budgets");
        assert!(TraversalRequest::new(Arc::from([0.0, 0.0]), &[], None, budgets, 0).is_err());
        assert!(
            TraversalRequest::new(Arc::from([0.0, 0.0]), &[], None, budgets, 1)
                .expect("valid request")
                .with_rerank_capacity(0)
                .is_err()
        );
    }
}

#[cfg(test)]
mod tests;
