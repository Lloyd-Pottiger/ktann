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
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, RoutingMode, SearchBudgets};
use crate::runtime::routing_graph::SearchExecution;
use crate::storage::backend::ReadOps;
use crate::storage::keys::TreeKey;
use crate::storage::values::{
    DrainHeader, IndexManifest, PartitionHeader, PartitionState, requires_persisted_graph,
};
use crate::storage::{PartitionMetaKey, PartitionMetaKind, ReadLogicalTxn};

use super::CoopBudget;
use super::cache::{
    BODY_PREFETCH_BATCH, BODY_PREFETCH_MAX_BYTES, BodyEntries, BodyRequest, BodyScan, CacheKeyRef,
    CachedBody, CachedSynopsisInstall, PartitionCache, PartitionKind, estimated_body_bytes,
    load_bodies_lockstep,
};
#[cfg(test)]
use super::candidates::LeafCandidate;
use super::candidates::{GlobalCandidatePool, ReadyLeafRef};
use super::numeric::MetricKernel;
use super::plan::TreePredicates;
use super::predicate::CompiledPredicate;
use super::rabitq::RaBitQQuery;

mod frontier;
mod partition;

use frontier::{Frontier, FrontierEntry, HnswFallbackParent, VisitBatch};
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

/// Internal routing policy resolved from [`crate::api::SearchOptions::routing_mode`],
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

/// Accumulated cache hits and batched miss scans awaiting lockstep execution.
struct PendingWave<T> {
    entries: Vec<(T, WaveEntry)>,
    misses: Vec<BodyScan>,
    miss_bytes: usize,
}

impl<T> Default for PendingWave<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            misses: Vec::new(),
            miss_bytes: 0,
        }
    }
}

/// Single follow-up metadata key needed in wave round #2 for one slot.
#[derive(Clone, Copy)]
enum Followup {
    DrainHeader(usize),
    Synopsis(usize),
}

impl Followup {
    const fn slot(self) -> usize {
        match self {
            Self::DrainHeader(slot) | Self::Synopsis(slot) => slot,
        }
    }

    const fn kind(self) -> PartitionMetaKind {
        match self {
            Self::DrainHeader(_) => PartitionMetaKind::DrainHeader,
            Self::Synopsis(_) => PartitionMetaKind::Synopsis,
        }
    }
}

/// Tracks per-tree queued leaf counts during one `EffectiveLeaves` sub-batch
/// without allocating a map on single-tree queries.
enum SubBatchLeafCounts {
    Single(u32),
    Multi(HashMap<u32, u32>),
}

impl SubBatchLeafCounts {
    fn new(single_tree: bool) -> Self {
        if single_tree {
            Self::Single(0)
        } else {
            Self::Multi(HashMap::new())
        }
    }

    fn get(&self, tree: u32) -> u32 {
        match self {
            Self::Single(count) => *count,
            Self::Multi(map) => map.get(&tree).copied().unwrap_or(0),
        }
    }

    fn increment(&mut self, tree: u32) {
        match self {
            Self::Single(count) => *count = count.saturating_add(1),
            Self::Multi(map) => {
                let entry = map.entry(tree).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
    }
}

/// Pops the front of a slot-ordered queue if its slot equals `slot`.
fn pop_slot<T>(queue: &mut VecDeque<T>, slot: usize, slot_of: impl Fn(&T) -> usize) -> Option<T> {
    queue
        .front()
        .is_some_and(|item| slot_of(item) == slot)
        .then(|| queue.pop_front())
        .flatten()
}

/// Installs any newly decoded synopses into `PartitionCache` in one batch.
fn flush_synopses(cache: &PartitionCache, pending: &mut Vec<CachedSynopsisInstall>) {
    if !pending.is_empty() {
        cache.install_synopsis_batch(std::mem::take(pending));
    }
}

/// Dispatches 0 keys as a no-op, 1 key to `get_raw`, and 2+ keys to `batch_get_raw`.
async fn fetch_meta_keys<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    keys: &[PartitionMetaKey<'_>],
) -> Result<Vec<Option<Bytes>>> {
    match keys {
        [] => Ok(Vec::new()),
        [single] => Ok(vec![txn.get_raw(*single).await?]),
        many => txn.batch_get_raw(many).await,
    }
}

/// Fetches snapshot-consistent metadata (`Header`, plus `Synopsis` or
/// `DrainHeader` as needed) for a funded wave of 1..=`PARTITION_METADATA_BATCH`
/// entries in at most two KV rounds.
///
/// - Non-root leaves (`entry.is_leaf()`) on filtered synopsis-enabled queries
///   probe `PartitionCache::has_synopsis_batch` before round #1: cold leaves
///   keep `(Header, Synopsis)` adjacent for FDB consecutive-key coalescing,
///   while likely-warm leaves fetch only `Header`.
/// - Roots (`entry.is_root()`) have unknown level before reading `Header`, so
///   round #1 fetches `Header` only (avoiding speculative `Synopsis` reads on
///   internal roots); filtered level-1 roots resolve through the same batched
///   round #2 cache lookup and follow-up read as likely-warm leaves.
/// - Non-root level-1 `ReceivingSplit` leaves fetch only `DrainHeader` in
///   round #2 (conservative `MayMatch`; no `DrainSynopsis` read or merged
///   synopsis caching).
async fn fetch_metadata_wave<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    context: &VisitContext<'_>,
    entries: &[FrontierEntry],
    mut prefetched_root_header: Option<PartitionHeader>,
) -> Result<Vec<Result<PrefetchedMetadata>>> {
    let index = context.manifest.logical_index_id();
    let has_synopsis = context.manifest.has_synopsis();

    let mut leaf_syn_slots = Vec::new();
    let mut leaf_syn_reqs = Vec::new();
    if has_synopsis {
        for (slot, &entry) in entries.iter().enumerate() {
            if entry.is_leaf() && context.predicate_for_tree(entry.tree).is_some() {
                leaf_syn_slots.push(slot);
                leaf_syn_reqs.push((&context.request.trees[entry.tree as usize], entry.partition));
            }
        }
    }
    let warm_flags = context.cache.has_synopsis_batch(index, &leaf_syn_reqs);

    let mut primary_keys = Vec::with_capacity(entries.len() + leaf_syn_slots.len());
    let mut syn_cursor = 0_usize;
    for (slot, &entry) in entries.iter().enumerate() {
        let tree_key = &context.request.trees[entry.tree as usize];
        let skip_header = entry.is_root() && entry.tree == 0 && prefetched_root_header.is_some();
        if !skip_header {
            primary_keys.push(PartitionMetaKey {
                tree_key,
                partition: entry.partition,
                kind: PartitionMetaKind::Header,
            });
        }
        if syn_cursor < leaf_syn_slots.len() && leaf_syn_slots[syn_cursor] == slot {
            let warm = warm_flags[syn_cursor];
            syn_cursor += 1;
            if !warm {
                primary_keys.push(PartitionMetaKey {
                    tree_key,
                    partition: entry.partition,
                    kind: PartitionMetaKind::Synopsis,
                });
            }
        }
    }

    let mut raw_values = fetch_meta_keys(txn, &primary_keys).await?.into_iter();
    let mut headers = Vec::with_capacity(entries.len());
    let mut primary_synopses = Vec::with_capacity(entries.len());
    syn_cursor = 0;
    for (slot, &entry) in entries.iter().enumerate() {
        let header = if entry.is_root()
            && entry.tree == 0
            && let Some(header) = prefetched_root_header.take()
        {
            Ok(header)
        } else {
            raw_values
                .next()
                .flatten()
                .ok_or_else(|| Error::new(ErrorKind::Corruption))
                .and_then(PartitionHeader::decode_raw)
        };
        let synopsis_raw =
            if syn_cursor < leaf_syn_slots.len() && leaf_syn_slots[syn_cursor] == slot {
                let warm = warm_flags[syn_cursor];
                syn_cursor += 1;
                (!warm).then(|| raw_values.next().flatten())
            } else {
                None
            };
        headers.push(header);
        primary_synopses.push(synopsis_raw);
    }

    let mut peek_slots = Vec::new();
    let mut peek_reqs = Vec::new();
    let mut plan = Vec::new();
    for (slot, (&entry, header_res)) in entries.iter().zip(&headers).enumerate() {
        let Ok(header) = header_res else {
            continue;
        };
        if let Some(expected) = entry.expected_level
            && header.level() != expected.get()
        {
            continue;
        }
        if header.level() > 1 {
            continue;
        }
        if header.has_drain_sidecar() {
            if !entry.is_root() {
                plan.push(Followup::DrainHeader(slot));
            }
        } else if has_synopsis
            && context.predicate_for_tree(entry.tree).is_some()
            && primary_synopses[slot].is_none()
        {
            peek_slots.push(slot);
            peek_reqs.push((
                &context.request.trees[entry.tree as usize],
                entry.partition,
                header.cache_epoch(),
            ));
        }
    }

    let drain_count = plan.len();
    let mut cached_synopses = VecDeque::new();
    if !peek_reqs.is_empty() {
        let peek_results = context.cache.peek_synopsis_batch(index, &peek_reqs);
        for (slot, result) in peek_slots.into_iter().zip(peek_results) {
            match result {
                Some(arc) => cached_synopses.push_back((slot, arc)),
                None => plan.push(Followup::Synopsis(slot)),
            }
        }
    }

    let mut followup_values = VecDeque::new();
    if !plan.is_empty() {
        if drain_count > 0 && plan.len() > drain_count {
            plan.sort_unstable_by_key(|item| item.slot());
        }
        let followup_keys: Vec<_> = plan
            .iter()
            .map(|&item| {
                let entry = entries[item.slot()];
                PartitionMetaKey {
                    tree_key: &context.request.trees[entry.tree as usize],
                    partition: entry.partition,
                    kind: item.kind(),
                }
            })
            .collect();
        let vals = fetch_meta_keys(txn, &followup_keys).await?;
        for (item, raw) in plan.into_iter().zip(vals) {
            followup_values.push_back((item, raw));
        }
    }

    let mut out = Vec::with_capacity(entries.len());
    for (slot, (header_res, primary_syn)) in headers.into_iter().zip(primary_synopses).enumerate() {
        let cached_syn = pop_slot(&mut cached_synopses, slot, |&(s, _)| s).map(|(_, arc)| arc);
        let followup = pop_slot(&mut followup_values, slot, |&(item, _)| item.slot());
        let assembled = header_res.and_then(|header| {
            let (synopsis, drain_header) = match followup {
                Some((Followup::DrainHeader(_), raw_opt)) => {
                    let raw = raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                    (None, Some(DrainHeader::decode_raw(raw)?))
                }
                Some((Followup::Synopsis(_), raw_opt)) => {
                    let raw = raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                    (Some(PrefetchedSynopsis::Raw(raw)), None)
                }
                None => {
                    let synopsis = if header.has_drain_sidecar() {
                        None
                    } else if let Some(arc) = cached_syn {
                        Some(PrefetchedSynopsis::Cached(arc))
                    } else if let Some(raw_opt) = primary_syn {
                        if header.level() == 1 {
                            Some(PrefetchedSynopsis::Raw(
                                raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?,
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (synopsis, None)
                }
            };
            Ok(PrefetchedMetadata {
                header,
                synopsis,
                drain_header,
            })
        });
        out.push(assembled);
    }
    debug_assert!(cached_synopses.is_empty());
    debug_assert!(followup_values.is_empty());
    Ok(out)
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
    prefetched_roots: VecDeque<(u32, Result<PrefetchedMetadata>)>,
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
                VisitBatch::Single(entry) if entry.is_root() => {
                    self.visit_roots(txn, context, &[entry], coop, on_leaf)
                        .await?;
                }
                VisitBatch::Single(entry) => {
                    self.visit_beam(txn, context, &[entry], false, coop, on_leaf)
                        .await?;
                }
                VisitBatch::RootBatch(entries) => {
                    self.visit_roots(txn, context, &entries, coop, on_leaf)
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

    /// Flushes a hit-resolved, miss-batched wave of lazy HNSW fallback parents.
    async fn flush_fallback_wave<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        wave: &mut PendingWave<HnswFallbackParent>,
        remaining: u32,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        if wave.entries.is_empty() {
            return Ok(());
        }
        let mut loaded = load_bodies_lockstep(
            txn,
            context.cache,
            context.manifest,
            std::mem::take(&mut wave.misses),
            &|| context.execution.checkpoint(),
        )
        .await?
        .into_iter();
        wave.miss_bytes = 0;
        for (parent, slot) in wave.entries.drain(..) {
            let body = match slot {
                WaveEntry::Hit(body) => body,
                WaveEntry::Miss => loaded
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?,
            };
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
        if parents.is_empty() {
            return Ok(());
        }
        let index = context.manifest.logical_index_id();
        let lookup_keys: Vec<_> = parents
            .iter()
            .map(|parent| {
                (
                    CacheKeyRef::new(
                        index,
                        &context.request.trees[parent.entry.tree as usize],
                        parent.entry.partition,
                        PartitionKind::Internal,
                    ),
                    parent.header.cache_epoch(),
                )
            })
            .collect();
        let cached = context.cache.lookup_batch(&lookup_keys);
        let dimension = context.manifest.config().dimension();
        let wave_byte_limit = BODY_PREFETCH_MAX_BYTES.min(context.execution.working_byte_limit());
        let mut wave = PendingWave::default();

        for (parent, hit) in parents.into_iter().zip(cached) {
            context.execution.checkpoint()?;
            if let Some(body) = hit {
                if wave.entries.is_empty() {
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
                } else {
                    wave.entries.push((parent, WaveEntry::Hit(body)));
                }
            } else {
                let request = BodyRequest {
                    tree_key: &context.request.trees[parent.entry.tree as usize],
                    partition: parent.entry.partition,
                    header: &parent.header,
                };
                let scan = BodyScan::new(context.manifest, &request, PartitionKind::Internal)?;
                let estimated = estimated_body_bytes(&parent.header, dimension);
                if !wave.misses.is_empty()
                    && (wave.misses.len() >= BODY_PREFETCH_BATCH
                        || wave.miss_bytes.saturating_add(estimated) > wave_byte_limit)
                {
                    self.flush_fallback_wave(txn, context, &mut wave, remaining, coop)
                        .await?;
                }
                wave.misses.push(scan);
                wave.miss_bytes = wave.miss_bytes.saturating_add(estimated);
                wave.entries.push((parent, WaveEntry::Miss));
                if wave.misses.len() >= BODY_PREFETCH_BATCH || wave.miss_bytes >= wave_byte_limit {
                    self.flush_fallback_wave(txn, context, &mut wave, remaining, coop)
                        .await?;
                }
            }
        }
        self.flush_fallback_wave(txn, context, &mut wave, remaining, coop)
            .await
    }

    /// Routes a graph-enabled internal partition through `route_graph` so
    /// working-memory admission, inline/blocking dispatch, and cache lookup
    /// accounting stay single-path even when `beam >= n`.
    async fn visit_graph_partition<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        visit: &PreparedVisit<'_>,
        ef_search: usize,
        retain_fallback: bool,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let remaining =
            context.request.budgets.visited_partitions() - self.partitions.visited_partitions();
        self.frontier
            .visit_graph(
                txn,
                context,
                visit,
                ef_search,
                retain_fallback,
                remaining,
                self.candidates.heap_bytes()?,
                coop,
            )
            .await
    }

    /// Flushes a hit-resolved, miss-batched wave in exact deterministic order.
    async fn flush_wave<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        wave: &mut PendingWave<PreparedVisit<'a>>,
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        if wave.entries.is_empty() {
            return Ok(());
        }
        let mut loaded = load_bodies_lockstep(
            txn,
            context.cache,
            context.manifest,
            std::mem::take(&mut wave.misses),
            &|| context.execution.checkpoint(),
        )
        .await?
        .into_iter();
        wave.miss_bytes = 0;
        for (visit, slot) in wave.entries.drain(..) {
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
                let kind = PartitionKind::from_level(visit.header.level());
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
        let mut wave = PendingWave::default();

        for visit in prepared {
            if let Some((ef_search, retain_fallback)) = hnsw_routing
                && requires_persisted_graph(visit.header.level(), visit.header.entry_count())
            {
                self.flush_wave(txn, context, &mut wave, coop, on_leaf)
                    .await?;
                self.visit_graph_partition(txn, context, &visit, ef_search, retain_fallback, coop)
                    .await?;
                continue;
            }

            if let Some(body) = cached_hits.next().flatten() {
                if wave.entries.is_empty() {
                    self.visit_body(context, &visit, &body, coop, on_leaf)
                        .await?;
                } else {
                    wave.entries.push((visit, WaveEntry::Hit(body)));
                }
            } else {
                let kind = PartitionKind::from_level(visit.header.level());
                let request = BodyRequest {
                    tree_key: &context.request.trees[visit.entry.tree as usize],
                    partition: visit.entry.partition,
                    header: &visit.header,
                };
                let scan = BodyScan::new(context.manifest, &request, kind)?;
                let estimated = estimated_body_bytes(&visit.header, dimension);
                if !wave.misses.is_empty()
                    && (wave.misses.len() >= BODY_PREFETCH_BATCH
                        || wave.miss_bytes.saturating_add(estimated) > wave_byte_limit)
                {
                    self.flush_wave(txn, context, &mut wave, coop, on_leaf)
                        .await?;
                }
                wave.misses.push(scan);
                wave.miss_bytes = wave.miss_bytes.saturating_add(estimated);
                wave.entries.push((visit, WaveEntry::Miss));
                if wave.misses.len() >= BODY_PREFETCH_BATCH || wave.miss_bytes >= wave_byte_limit {
                    self.flush_wave(txn, context, &mut wave, coop, on_leaf)
                        .await?;
                }
            }
        }
        self.flush_wave(txn, context, &mut wave, coop, on_leaf)
            .await
    }

    /// Loads and visits a funded non-root slice (1 or more entries) through
    /// the unified metadata wave loader without changing visitation order.
    async fn visit_beam<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        entries: &[FrontierEntry],
        allow_early_stop: bool,
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        let mut metadata = fetch_metadata_wave(txn, context, entries, None)
            .await?
            .into_iter()
            .enumerate()
            .peekable();

        // Validate, prune, and execute in deterministic order. Under
        // `EffectiveLeaves` (`allow_early_stop`), sub-batch at each tree's
        // remaining effective allowance so excess speculative leaves are never
        // charged or body-scanned once a tree hits `leaf_beam`.
        let mut synopses_to_install = Vec::new();
        let single_tree = context.request.trees.len() == 1;
        while metadata.peek().is_some() {
            let mut prepared = Vec::new();
            let mut queued = SubBatchLeafCounts::new(single_tree);
            while let Some(&(slot, _)) = metadata.peek() {
                let entry = entries[slot];
                if allow_early_stop && self.frontier.is_tree_satisfied(entry.tree) {
                    let _ = metadata.next();
                    continue;
                }
                if allow_early_stop
                    && entry.is_leaf()
                    && queued.get(entry.tree)
                        >= self.frontier.remaining_effective_allowance(entry.tree)
                {
                    break;
                }
                let Some((_, meta)) = metadata.next() else {
                    break;
                };
                if slot > 0 {
                    coop.consume(256, &|| context.execution.checkpoint())
                        .await?;
                }
                let prefetched = meta?;
                if let Some(visit) = self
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
                {
                    if allow_early_stop && entry.is_leaf() {
                        queued.increment(entry.tree);
                    }
                    prepared.push(visit);
                }
            }
            flush_synopses(context.cache, &mut synopses_to_install);
            if !prepared.is_empty() {
                self.execute_prepared_wave(txn, context, prepared, coop, on_leaf)
                    .await?;
            }
        }
        Ok(())
    }

    /// Loads and visits one or more guaranteed-funded roots through the unified
    /// metadata wave loader, pausing and requeuing trailing roots immediately
    /// if any root is `DrainingSplit` so injected root-split targets always
    /// execute ahead of later trees without re-reading trailing root metadata.
    async fn visit_roots<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        entries: &[FrontierEntry],
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        let mut single_meta = None;
        if entries.len() == 1
            && !self
                .prefetched_roots
                .front()
                .is_some_and(|(tree, _)| *tree == entries[0].tree)
        {
            let prefetched_header = (entries[0].tree == 0)
                .then(|| self.prefetched_root_header.take())
                .flatten();
            single_meta = fetch_metadata_wave(txn, context, entries, prefetched_header)
                .await?
                .pop();
        } else {
            let already_prefetched = entries
                .iter()
                .zip(self.prefetched_roots.iter())
                .take_while(|(entry, (tree, _))| entry.tree == *tree)
                .count();
            let to_fetch = &entries[already_prefetched..];
            if !to_fetch.is_empty() {
                let prefetched_header = (to_fetch[0].tree == 0)
                    .then(|| self.prefetched_root_header.take())
                    .flatten();
                let fetched =
                    fetch_metadata_wave(txn, context, to_fetch, prefetched_header).await?;
                for (entry, meta) in to_fetch.iter().zip(fetched) {
                    self.prefetched_roots.push_back((entry.tree, meta));
                }
            }
        }

        let mut prepared = Vec::with_capacity(entries.len());
        let mut synopses_to_install = Vec::new();
        for (idx, &entry) in entries.iter().enumerate() {
            if idx > 0 {
                coop.consume(256, &|| context.execution.checkpoint())
                    .await?;
            }
            let prefetched = if let Some(meta) = single_meta.take() {
                meta?
            } else {
                self.prefetched_roots
                    .pop_front()
                    .filter(|(tree, _)| *tree == entry.tree)
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?
                    .1?
            };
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
                    prefetched,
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
        flush_synopses(context.cache, &mut synopses_to_install);
        self.execute_prepared_wave(txn, context, prepared, coop, on_leaf)
            .await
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
