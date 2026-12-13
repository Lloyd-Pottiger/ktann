//! Deterministic, bounded best-first traversal across selected Tree Keys.
//!
//! Roots are always admitted. Filtered searches retain branches (and, under
//! `RoutingMode::PartitionLocalHnsw`, fallback parent references) until each
//! Tree Key reaches its effective-leaf beam; unfiltered searches use top-B.
//! Each distinct partition is charged before visiting its complete
//! body. Beam pruning is not budget exhaustion; exhaustion means eligible work
//! was prevented by a depleted budget (ADR 0011).
//!
//! Current Child Entries reach every non-root partition in every committed
//! state (Invariant 3), and every tree root is always `Ready`. Missing
//! authority, non-`Ready` roots, inconsistent levels or counts, duplicate
//! frontier references, and duplicate candidate Record IDs are Corruption.
//!
//! Exact predicates filter Leaf Entries inside columnar leaf scans; RaBitQ
//! distance bounds feed one global certified candidate pool.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, RoutingMode, SearchBudgets};
use crate::runtime::routing_graph::RoutingExecution;
use crate::storage::backend::ReadOps;
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexManifest, LeafCounter, PartitionHeader, StoredHeader};
use crate::storage::{
    LogicalRange, LogicalScanCursor, PartitionMetaKey, PartitionMetaKind, RawScanPage,
    ReadLogicalTxn,
};

use super::cache::graph::GraphBatch;
use super::cache::{
    BODY_PREFETCH_BATCH, BODY_PREFETCH_MAX_BYTES, BODY_SCAN_LIMITS, BodyEntries, BodyRequest,
    BodyScan, CacheKeyRef, CachedBody, PartitionCache, PartitionKind, estimated_leaf_body_bytes,
    load_bodies_lockstep,
};
#[cfg(test)]
use super::candidates::LeafCandidate;
use super::candidates::{GlobalCandidatePool, LeafRef};
use super::local_hnsw::search_routes_by_graph;
use super::numeric::MetricKernel;
use super::plan::TreePredicates;
use super::predicate::CompiledPredicate;
use super::rabitq::{CentroidQuery, RaBitQQuery};
use super::{CoopBudget, beam_width};

mod frontier;
mod partition;

use frontier::{Frontier, FrontierEntry, HnswFallbackParent, leaf_credit};
use partition::PreparedVisit;

/// Bounds metadata prefetch; adapters independently chunk point reads.
const PARTITION_METADATA_BATCH: usize = 1_024;

/// One staged entry inside [`PendingWave`] awaiting body delivery in exact
/// deterministic order.
enum WaveItem {
    Prepared(usize),
    Fallback(HnswFallbackParent, u32),
}

/// Accumulated cache hits and batched miss scans awaiting lockstep execution.
struct PendingWave {
    entries: Vec<(WaveItem, Option<Arc<CachedBody>>)>,
    misses: Vec<BodyScan>,
    miss_bytes: usize,
    byte_limit: usize,
}

impl PendingWave {
    /// Bounds queued miss bytes by the prefetch cap and routing working memory.
    fn new(working_byte_limit: usize) -> Self {
        Self {
            entries: Vec::new(),
            misses: Vec::new(),
            miss_bytes: 0,
            byte_limit: BODY_PREFETCH_MAX_BYTES.min(working_byte_limit),
        }
    }

    fn needs_flush_before(&self, estimated_bytes: usize) -> bool {
        !self.misses.is_empty()
            && (self.misses.len() >= BODY_PREFETCH_BATCH
                || self.miss_bytes.saturating_add(estimated_bytes) > self.byte_limit)
    }

    fn is_full(&self) -> bool {
        self.misses.len() >= BODY_PREFETCH_BATCH || self.miss_bytes >= self.byte_limit
    }
}

/// Reusable per-tree queued credit and wave-start filtered-leaf estimates for
/// `EffectiveLeaves` sub-batches, sized to the enumerated tree count
/// (`touched` keeps `clear` O(touched) with zero per-wave allocation).
struct SubBatchLeafCredits {
    credits: Vec<u64>,
    may_match_est: Vec<u64>,
    touched: Vec<u32>,
}

impl SubBatchLeafCredits {
    fn new(tree_count: usize) -> Self {
        Self {
            credits: vec![0; tree_count],
            may_match_est: vec![0; tree_count],
            touched: Vec::new(),
        }
    }

    fn clear(&mut self) {
        for tree in self.touched.drain(..) {
            let idx = tree as usize;
            self.credits[idx] = 0;
            self.may_match_est[idx] = 0;
        }
    }

    fn get(&self, tree: u32) -> u64 {
        self.credits[tree as usize]
    }

    /// Returns this sub-batch's snapshotted per-filtered-leaf credit estimate
    /// for `tree`, initializing it once from `init` before any `prepare_visit`
    /// in this sub-batch advances `leaf_visits`.
    fn may_match_estimate(&mut self, tree: u32, init: impl FnOnce() -> u64) -> u64 {
        let idx = tree as usize;
        if self.may_match_est[idx] == 0 {
            if self.credits[idx] == 0 {
                self.touched.push(tree);
            }
            self.may_match_est[idx] = init().max(1);
        }
        self.may_match_est[idx]
    }

    fn add(&mut self, tree: u32, delta: u64) {
        let idx = tree as usize;
        if self.credits[idx] == 0 && self.may_match_est[idx] == 0 {
            self.touched.push(tree);
        }
        self.credits[idx] = self.credits[idx].saturating_add(delta);
    }
}

/// Fetches snapshot-consistent metadata (`Header` with, for a possible leaf,
/// its `LeafCounter`) for a funded wave of 1..=`PARTITION_METADATA_BATCH`
/// entries in a single KV round, optionally pipelining speculative first-page
/// body scans for cold leaves (`spec_ranges`) in the same round trip via
/// [`ReadLogicalTxn::batch_get_and_scan_raw`].
///
/// - Entries the referencing edge proves are leaves (`entry.is_leaf()`) read
///   their `LeafCounter` only ([`LeafCounter::visit_view`]): a leaf's
///   structure never affects its visit. Roots, whose level is unknown before
///   reading, read the `(Header, LeafCounter)` pair; entries proven internal
///   read `Header` only.
async fn fetch_metadata_wave<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    context: &VisitContext<'_>,
    entries: &[FrontierEntry],
    mut prefetched_root_header: Option<PartitionHeader>,
    spec_ranges: &[(usize, LogicalRange)],
) -> Result<(Vec<Result<PartitionHeader>>, Vec<Option<RawScanPage>>)> {
    // `Some` marks the one slot served by the startup-prefetched root Header.
    let mut prefetched_slot = None;
    let mut primary_keys = Vec::with_capacity(2 * entries.len());
    for (slot_idx, entry) in entries.iter().enumerate() {
        let tree_key = &context.request.trees[entry.tree as usize];
        if entry.is_root()
            && entry.tree == 0
            && let Some(header) = prefetched_root_header.take()
        {
            prefetched_slot = Some((slot_idx, header));
        } else {
            if !entry.is_leaf() {
                primary_keys.push(PartitionMetaKey {
                    tree_key,
                    partition: entry.partition,
                    kind: PartitionMetaKind::Header,
                });
            }
            if entry.is_leaf() || entry.is_root() {
                primary_keys.push(PartitionMetaKey {
                    tree_key,
                    partition: entry.partition,
                    kind: PartitionMetaKind::LeafCounter,
                });
            }
        }
    }

    let (raw_values, prefetched_pages) = if spec_ranges.is_empty() {
        (txn.batch_get_raw(&primary_keys).await?, Vec::new())
    } else {
        let legs: Vec<(&LogicalRange, Option<&LogicalScanCursor>)> =
            spec_ranges.iter().map(|(_, range)| (range, None)).collect();
        let (values, pages) = txn
            .batch_get_and_scan_raw(&primary_keys, &legs, BODY_SCAN_LIMITS)
            .await?;
        let mut by_slot: Vec<Option<RawScanPage>> = (0..entries.len()).map(|_| None).collect();
        for (&(slot, _), page) in spec_ranges.iter().zip(pages) {
            by_slot[slot] = Some(page);
        }
        (values, by_slot)
    };

    let mut raw_values = raw_values.into_iter();
    let mut headers = Vec::with_capacity(entries.len());
    for (slot_idx, entry) in entries.iter().enumerate() {
        headers.push(match prefetched_slot.take_if(|(idx, _)| *idx == slot_idx) {
            Some((_, header)) => Ok(header),
            None if entry.is_leaf() => raw_values
                .next()
                .flatten()
                .ok_or_else(|| Error::new(ErrorKind::Corruption))
                .and_then(LeafCounter::decode_raw)
                .and_then(LeafCounter::visit_view),
            None => {
                let raw_header = raw_values.next().flatten();
                let raw_counter = if entry.is_root() {
                    raw_values.next().flatten()
                } else {
                    None
                };
                decode_header_view(entry.partition, raw_header, raw_counter)
            }
        });
    }
    Ok((headers, prefetched_pages))
}

/// Decodes one partition's raw `Header` and, for a possible leaf, its raw
/// `LeafCounter` into the complete authority view. A missing `Header` is
/// Corruption: a referenced or root partition always exists.
fn decode_header_view(
    partition: crate::api::PartitionKey,
    raw_header: Option<Bytes>,
    raw_counter: Option<Bytes>,
) -> Result<PartitionHeader> {
    let raw_header = raw_header.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let counter = raw_counter.map(LeafCounter::decode_raw).transpose()?;
    StoredHeader::decode_raw_for_partition(partition, raw_header)?.with_counter(counter)
}

/// One bounded traversal request over the enumerated trees of one snapshot.
///
/// `routing` is the validated, metric-preprocessed, rotated query vector.
/// `trees` are the materialized eligible trees in canonical Tree Key order.
/// `prefetched_root_header` is a snapshot-consistent root Header for tree
/// ordinal `0` read during startup, sparing the root visit a point read.
/// `budgets` bound visited partitions, while the positive `rerank_capacity`
/// bounds the global candidate pool. All entries in an admitted leaf are
/// considered; their count is observational. The positive `leaf_beam` is the
/// leaf-level base beam, and the positive `ef_search` is the HNSW exploration
/// width used under [`RoutingMode::PartitionLocalHnsw`].
pub(crate) struct TraversalRequest<'a> {
    pub(crate) routing: &'a [f32],
    pub(crate) trees: &'a [TreeKey],
    pub(crate) roots: &'a [PartitionKey],
    pub(crate) predicates: &'a TreePredicates<'a>,
    pub(crate) prefetched_root_header: Option<PartitionHeader>,
    pub(crate) budgets: SearchBudgets,
    pub(crate) rerank_capacity: usize,
    pub(crate) leaf_beam: u32,
    pub(crate) routing_mode: RoutingMode,
    pub(crate) ef_search: usize,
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
    pub(crate) fn candidates(&self) -> Vec<LeafCandidate> {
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
            .field("candidates", &self.candidates.len())
            .field("visited_partitions", &self.visited_partitions)
            .field("visited_leaf_entries", &self.visited_leaf_entries)
            .field(
                "partition_budget_exhausted",
                &self.partition_budget_exhausted,
            )
            .finish()
    }
}

/// Optional leaf-visit observer stored on [`Traversal`]; zero-sized in default
/// non-benchmark builds so production traversal compiles zero observer plumbing.
/// Callers without an observer pass `LeafObserver::default()`.
#[cfg(feature = "benchmark")]
pub(crate) type LeafObserver<'a> = Option<&'a mut (dyn FnMut(PartitionKey) + Send)>;

#[cfg(not(feature = "benchmark"))]
pub(crate) type LeafObserver<'a> = std::marker::PhantomData<&'a ()>;

/// Traverses every requested tree under one consistent snapshot, notifying
/// `on_leaf` (benchmark builds only) after each admitted Leaf Partition is
/// scanned.
pub(crate) async fn traverse<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    kernel: MetricKernel,
    mut request: TraversalRequest<'_>,
    execution: &RoutingExecution<'_>,
    coop: &mut CoopBudget,
    on_leaf: LeafObserver<'_>,
) -> Result<TraversalOutcome> {
    // Tree Key enumeration pushes one per-tree predicate for every accepted tree.
    debug_assert!(
        !matches!(request.predicates, TreePredicates::PerTree(per_tree) if per_tree.len() != request.trees.len())
    );
    let prefetched_root_header = request.prefetched_root_header.take();
    debug_assert!(kernel.validate_routing(request.routing).is_ok());
    let manifest = txn.require_manifest()?;
    let query = RaBitQQuery::from_validated(request.routing, manifest.config().metric());
    let routing_query = CentroidQuery::new(request.routing)?;
    // Continuation (`EffectiveLeaves`) is strictly orthogonal to `RoutingMode`:
    // unfiltered searches use top-B, filtered searches use `EffectiveLeaves`
    // (with lazy per-parent Exact fallback when routing via HNSW).
    let enable_continuation = request.predicates.has_leaf_predicate();
    // Fixed per-search inputs plus the candidate pool's worst case, so later
    // admission checks need not track the pool's dynamic size.
    let input_bytes = request.trees.iter().try_fold(
        request
            .routing
            .len()
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| bytes.checked_add(query.heap_bytes()))
            .and_then(|bytes| bytes.checked_add(routing_query.heap_bytes()))
            .and_then(|bytes| {
                bytes.checked_add(GlobalCandidatePool::max_heap_bytes(
                    request.rerank_capacity,
                    request.routing.len(),
                )?)
            })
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
        routing_query: &routing_query,
        request,
    };
    let candidates = GlobalCandidatePool::new(
        context.request.rerank_capacity,
        context.request.routing.len(),
    )?;
    let mut state = Traversal::seed(
        context.request.trees,
        context.request.roots,
        context.max_internal(),
        candidates,
        prefetched_root_header,
    )?;
    state._on_leaf = on_leaf;
    if enable_continuation {
        state.frontier.enable_continuation(
            context.request.leaf_beam,
            context.request.trees.len(),
            context.request.budgets.visited_partitions(),
        )?;
        state.frontier.check_retained(&context, 0, 0)?;
    }
    state.run(txn, &context, coop).await?;
    Ok(state.finish(context.request.budgets.visited_partitions()))
}

/// The manifest-bound inputs shared by every partition visit.
struct VisitContext<'a> {
    input_bytes: usize,
    execution: &'a RoutingExecution<'a>,
    manifest: &'a IndexManifest,
    cache: &'a PartitionCache,
    kernel: MetricKernel,
    query: &'a RaBitQQuery,
    /// The routing vector quantized for centroid-code routing distances.
    routing_query: &'a CentroidQuery,
    request: TraversalRequest<'a>,
}

impl<'a> VisitContext<'a> {
    /// Returns the residual predicate active for `tree`, if any.
    fn predicate_for_tree(&self, tree: u32) -> Option<&'a CompiledPredicate> {
        self.request.predicates.for_tree(tree)
    }
    /// Returns the index's configured internal partition fan-out ceiling.
    #[inline]
    fn max_internal(&self) -> u32 {
        self.manifest.config().max_internal_partition_entries()
    }
}

/// Coordinates snapshot reads, internal routing, and complete leaf scans.
struct Traversal<'obs> {
    frontier: Frontier,
    /// Charged partition visits, including empty-body visits.
    visited_partitions: u32,
    candidates: GlobalCandidatePool,
    visited_leaf_entries: u64,
    prefetched_root_header: Option<PartitionHeader>,
    /// Eligibility bitmap of the leaf being scanned (bit `i % 64` of word
    /// `i / 64` marks entry `i`).
    eligible_scratch: Vec<u64>,
    sub_batch_credits: SubBatchLeafCredits,
    _on_leaf: LeafObserver<'obs>,
}

impl Traversal<'_> {
    /// Seeds all eligible roots without charging visits before metadata is read.
    fn seed(
        trees: &[TreeKey],
        roots: &[PartitionKey],
        max_internal: u32,
        candidates: GlobalCandidatePool,
        prefetched_root_header: Option<PartitionHeader>,
    ) -> Result<Self> {
        Ok(Self {
            frontier: Frontier::seed(trees, roots, max_internal)?,
            visited_partitions: 0,
            candidates,
            visited_leaf_entries: 0,
            prefetched_root_header,
            eligible_scratch: Vec::new(),
            sub_batch_credits: SubBatchLeafCredits::new(trees.len()),
            _on_leaf: Default::default(),
        })
    }

    fn remaining_partition_budget(&self, context: &VisitContext<'_>) -> u32 {
        context
            .request
            .budgets
            .visited_partitions()
            .saturating_sub(self.visited_partitions)
    }

    /// Charges one funded visit, then validates it via [`partition::prepare`].
    fn prepare_visit<'a>(
        &mut self,
        context: &VisitContext<'a>,
        entry: FrontierEntry,
        header: PartitionHeader,
    ) -> Result<Option<PreparedVisit<'a>>> {
        self.visited_partitions = self
            .visited_partitions
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        partition::prepare(context, &mut self.frontier, entry, header)
    }

    /// Advances funded work until the forest drains or the partition budget stops it.
    async fn run<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let mut entries = Vec::new();
        loop {
            let remaining = self.remaining_partition_budget(context);
            if remaining == 0 {
                break;
            }
            if self.frontier.frontier_is_empty() {
                self.expand_fallback_parents(txn, context, remaining, coop)
                    .await?;
            }
            let Some(batch) = self.frontier.next_batch(remaining, &mut entries)? else {
                break;
            };
            if self.visited_partitions > 0 {
                coop.consume(256, &|| context.execution.checkpoint())
                    .await?;
            } else {
                context.execution.checkpoint()?;
            }
            self.visit_batch(txn, context, &entries, batch.allow_early_stop, coop)
                .await?;
        }
        Ok(())
    }

    async fn visit_wave_item<'a>(
        &mut self,
        context: &VisitContext<'a>,
        prepared: &[PreparedVisit<'a>],
        item: WaveItem,
        body: &CachedBody,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        match item {
            WaveItem::Prepared(pos) => self.visit_body(context, &prepared[pos], body, coop).await,
            WaveItem::Fallback(parent, remaining) => {
                self.frontier
                    .visit_internal(
                        context,
                        parent.entry.tree,
                        &parent.header,
                        body,
                        remaining,
                        &parent.hnsw_emitted,
                        coop,
                    )
                    .await
            }
        }
    }

    /// Loads queued miss scans in lockstep and visits every staged item in exact
    /// deterministic order.
    async fn flush_wave<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: &[PreparedVisit<'a>],
        wave: &mut PendingWave,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        if wave.entries.is_empty() {
            return Ok(());
        }
        let mut loaded = load_bodies_lockstep(
            txn,
            context.manifest,
            std::mem::take(&mut wave.misses),
            Some(context.cache),
            BODY_SCAN_LIMITS,
            &|| context.execution.checkpoint(),
        )
        .await?
        .into_iter();
        wave.miss_bytes = 0;
        for (item, hit) in wave.entries.drain(..) {
            let body = match hit {
                Some(body) => body,
                None => loaded
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?,
            };
            self.visit_wave_item(context, prepared, item, &body, coop)
                .await?;
        }
        Ok(())
    }

    /// Visits a cache hit immediately when no misses are queued, or stages the
    /// item into `wave` and flushes whenever batch count or byte limits fill.
    ///
    /// `cached` is the item's `PartitionCache::lookup_batch` result: a body at
    /// the request's `cache_epoch` is a hit, and an older internal body rides
    /// along with the miss for `ChildDelta` catch-up.
    #[expect(
        clippy::too_many_arguments,
        reason = "wave staging binds txn, context, prepared slice, wave state, item, cached body, optional prefetched page, body request, and coop budget"
    )]
    async fn push_wave_item<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: &[PreparedVisit<'a>],
        wave: &mut PendingWave,
        item: WaveItem,
        cached: Option<Arc<CachedBody>>,
        prefetched_page: Option<RawScanPage>,
        request: BodyRequest<'_>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let stale = match cached {
            Some(body) if body.epoch() == request.header.cache_epoch() => {
                if wave.entries.is_empty() {
                    self.visit_wave_item(context, prepared, item, &body, coop)
                        .await?;
                } else {
                    wave.entries.push((item, Some(body)));
                }
                return Ok(());
            }
            stale => stale,
        };
        let scan =
            BodyScan::new(context.manifest, &request, stale)?.with_prefetched_page(prefetched_page);
        let estimated = scan.estimated_bytes();
        if wave.needs_flush_before(estimated) {
            self.flush_wave(txn, context, prepared, wave, coop).await?;
        }
        wave.misses.push(scan);
        wave.miss_bytes = wave.miss_bytes.saturating_add(estimated);
        wave.entries.push((item, None));
        if wave.is_full() {
            self.flush_wave(txn, context, prepared, wave, coop).await?;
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
        let cached = context
            .cache
            .lookup_batch(lookup_keys.len(), |i| lookup_keys[i]);
        let mut wave = PendingWave::new(context.execution.working_byte_limit());

        for (parent, cached) in parents.into_iter().zip(cached) {
            context.execution.checkpoint()?;
            let header = parent.header;
            let request = BodyRequest {
                tree_key: &context.request.trees[parent.entry.tree as usize],
                partition: parent.entry.partition,
                header: &header,
            };
            self.push_wave_item(
                txn,
                context,
                &[],
                &mut wave,
                WaveItem::Fallback(parent, remaining),
                cached,
                None,
                request,
                coop,
            )
            .await?;
        }
        self.flush_wave(txn, context, &[], &mut wave, coop).await
    }

    /// Executes a batch of metadata-validated visits through batched
    /// `PartitionCache` lookups, coalescing non-graph misses into lockstep
    /// `batch_scan` waves and local-graph waves through [`GraphBatch`] while
    /// preserving exact deterministic frontier order.
    async fn execute_prepared_wave<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: Vec<PreparedVisit<'a>>,
        mut prefetched: Vec<Option<RawScanPage>>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        if prepared.is_empty() {
            return Ok(());
        }
        let index = context.manifest.logical_index_id();
        let use_hnsw = context.request.routing_mode == RoutingMode::PartitionLocalHnsw;
        // Graph-bearing parents too small for their beam route Exact through
        // the ordinary body path, skipping graph descriptor and chunk reads.
        let is_graph_routed = |visit: &PreparedVisit<'_>| {
            let level = visit.header.level();
            use_hnsw
                && level > 1
                && visit.header.graph_epoch() > 0
                && search_routes_by_graph(
                    visit.header.entry_count(),
                    beam_width(context.request.leaf_beam, level - 1, context.max_internal()),
                    context.request.ef_search,
                )
        };
        let lookup_keys: Vec<_> = prepared
            .iter()
            .filter(|visit| !is_graph_routed(visit))
            .map(|visit| {
                (
                    CacheKeyRef::new(
                        index,
                        &context.request.trees[visit.entry.tree as usize],
                        visit.entry.partition,
                        PartitionKind::from_level(visit.header.level()),
                    ),
                    visit.header.cache_epoch(),
                )
            })
            .collect();
        let mut cached = context
            .cache
            .lookup_batch(lookup_keys.len(), |i| lookup_keys[i])
            .into_iter();

        let mut graph_batch = None;
        let mut max_graph_nodes = 0_usize;
        let mut wave = PendingWave::new(context.execution.working_byte_limit());

        for pos in 0..prepared.len() {
            if is_graph_routed(&prepared[pos]) {
                self.flush_wave(txn, context, &prepared, &mut wave, coop)
                    .await?;
                let check = || context.execution.checkpoint();
                let batch = match &mut graph_batch {
                    Some(batch) => batch,
                    None => {
                        let graph_reqs: Vec<_> = prepared[pos..]
                            .iter()
                            .filter(|v| is_graph_routed(v))
                            .map(|v| {
                                max_graph_nodes =
                                    max_graph_nodes.max(v.header.entry_count() as usize);
                                BodyRequest {
                                    tree_key: &context.request.trees[v.entry.tree as usize],
                                    partition: v.entry.partition,
                                    header: &v.header,
                                }
                            })
                            .collect();
                        let base_retained = self.frontier.total_retained_bytes(context, 0, 0)?;
                        graph_batch.insert(
                            GraphBatch::prepare(
                                txn,
                                context.cache,
                                context.manifest,
                                &graph_reqs,
                                context.execution.working_byte_limit(),
                                base_retained,
                                &check,
                            )
                            .await?,
                        )
                    }
                };
                let remaining = self.remaining_partition_budget(context);
                let max_run = prepared[pos..]
                    .iter()
                    .take_while(|v| is_graph_routed(v))
                    .count();
                let mem = self.frontier.graph_batch_memory(
                    context,
                    &prepared[pos].header,
                    max_graph_nodes,
                    remaining,
                    max_run,
                )?;
                let read = batch.next_read(txn, mem, &check).await?;
                self.frontier
                    .visit_graph(context, &prepared[pos], read, remaining, coop)
                    .await?;
                continue;
            }

            let prefetched_page = prefetched.get_mut(pos).and_then(Option::take);
            let header = prepared[pos].header;
            let entry = prepared[pos].entry;
            let request = BodyRequest {
                tree_key: &context.request.trees[entry.tree as usize],
                partition: entry.partition,
                header: &header,
            };
            self.push_wave_item(
                txn,
                context,
                &prepared,
                &mut wave,
                WaveItem::Prepared(pos),
                cached.next().flatten(),
                prefetched_page,
                request,
                coop,
            )
            .await?;
        }
        self.flush_wave(txn, context, &prepared, &mut wave, coop)
            .await
    }

    /// Selects cold level-1 leaf slots in `entries` eligible for speculative
    /// 1-RTT `LeafCenter..LeafEntries` scans alongside RTT-1 `LeafCounter`
    /// reads, respecting `BODY_PREFETCH_BATCH`, working-memory byte caps, and
    /// (when `allow_early_stop`) the first sub-batch's credit ceiling.
    fn select_speculative_cold_leaves(
        &mut self,
        context: &VisitContext<'_>,
        entries: &[FrontierEntry],
        allow_early_stop: bool,
    ) -> Result<Vec<(usize, LogicalRange)>> {
        let mut candidate_slots = Vec::new();
        if allow_early_stop {
            self.sub_batch_credits.clear();
            let mut sub_batch_len = 0_usize;
            for (slot, &entry) in entries.iter().enumerate() {
                if self.frontier.is_tree_satisfied(entry.tree) {
                    continue;
                }
                if entry.is_leaf()
                    && (sub_batch_len >= BODY_PREFETCH_BATCH
                        || self.sub_batch_credits.get(entry.tree)
                            >= self.frontier.remaining_effective_allowance(entry.tree))
                {
                    break;
                }
                sub_batch_len += 1;
                if entry.is_leaf() {
                    let est = if context.predicate_for_tree(entry.tree).is_none() {
                        frontier::CREDIT_SCALE
                    } else {
                        self.sub_batch_credits.may_match_estimate(entry.tree, || {
                            self.frontier.estimated_may_match_credit(entry.tree)
                        })
                    };
                    self.sub_batch_credits.add(entry.tree, est);
                    candidate_slots.push(slot);
                }
            }
        } else {
            for (slot, &entry) in entries.iter().enumerate() {
                if entry.is_leaf() {
                    candidate_slots.push(slot);
                }
            }
        }
        if candidate_slots.is_empty() {
            return Ok(Vec::new());
        }

        let index = context.manifest.logical_index_id();
        let probe_reqs: Vec<(&TreeKey, PartitionKey)> = candidate_slots
            .iter()
            .map(|&slot| {
                let entry = entries[slot];
                (&context.request.trees[entry.tree as usize], entry.partition)
            })
            .collect();
        let warm = context.cache.has_leaf_batch(index, &probe_reqs);

        let leaf_est = estimated_leaf_body_bytes(
            context.manifest.config().max_leaf_partition_entries() as usize,
            context.manifest.config().dimension(),
        );
        let byte_cap = BODY_PREFETCH_MAX_BYTES.min(context.execution.working_byte_limit());
        let mut spec_bytes = 0_usize;
        let mut spec_ranges = Vec::new();
        for (slot, is_warm) in candidate_slots.into_iter().zip(warm) {
            if is_warm {
                continue;
            }
            if !spec_ranges.is_empty()
                && (spec_ranges.len() >= BODY_PREFETCH_BATCH
                    || spec_bytes.saturating_add(leaf_est) > byte_cap)
            {
                break;
            }
            let entry = entries[slot];
            let tree_key = &context.request.trees[entry.tree as usize];
            let range = LogicalRange::leaf_body(context.manifest, tree_key, entry.partition)?;
            spec_bytes = spec_bytes.saturating_add(leaf_est);
            spec_ranges.push((slot, range));
        }
        Ok(spec_ranges)
    }

    /// Loads and visits a funded slice (1 or more root or non-root entries)
    /// through the unified metadata wave loader without changing visitation order.
    async fn visit_batch<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        entries: &[FrontierEntry],
        allow_early_stop: bool,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let prefetched_header = (entries[0].is_root() && entries[0].tree == 0)
            .then(|| self.prefetched_root_header.take())
            .flatten();
        let spec_ranges =
            self.select_speculative_cold_leaves(context, entries, allow_early_stop)?;
        let (headers, mut prefetched_pages) =
            fetch_metadata_wave(txn, context, entries, prefetched_header, &spec_ranges).await?;
        let mut metadata = headers.into_iter().enumerate().peekable();

        // Validate and execute in deterministic order. Under `EffectiveLeaves`
        // (`allow_early_stop`), sub-batch by estimated credit (exact credit for
        // unfiltered `MatchAll` trees; wave-start observed credit per leaf for
        // filtered leaves, clamped by `BODY_PREFETCH_BATCH`) so cold body scans
        // execute in O(1) lockstep `batch_scan` waves without depending on
        // cache warmth.
        let min_leaf = context.manifest.config().min_leaf_partition_entries();
        while metadata.peek().is_some() {
            let mut prepared = Vec::new();
            let mut prepared_prefetched = Vec::new();
            self.sub_batch_credits.clear();
            while let Some(&(slot, _)) = metadata.peek() {
                let entry = entries[slot];
                if allow_early_stop && self.frontier.is_tree_satisfied(entry.tree) {
                    let _ = metadata.next();
                    continue;
                }
                if allow_early_stop
                    && entry.is_leaf()
                    && (prepared.len() >= BODY_PREFETCH_BATCH
                        || self.sub_batch_credits.get(entry.tree)
                            >= self.frontier.remaining_effective_allowance(entry.tree))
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
                let may_match_est = if allow_early_stop && entry.is_leaf() {
                    self.sub_batch_credits.may_match_estimate(entry.tree, || {
                        self.frontier.estimated_may_match_credit(entry.tree)
                    })
                } else {
                    0
                };
                let header = meta?;
                if let Some(visit) = self.prepare_visit(context, entry, header)? {
                    if allow_early_stop && entry.is_leaf() {
                        let est = if visit.predicate.is_none() {
                            let n = visit.header.entry_count() as usize;
                            leaf_credit(n, n, min_leaf)
                        } else {
                            may_match_est
                        };
                        self.sub_batch_credits.add(entry.tree, est);
                    }
                    prepared_prefetched.push(prefetched_pages.get_mut(slot).and_then(Option::take));
                    prepared.push(visit);
                }
            }
            if !prepared.is_empty() {
                self.execute_prepared_wave(txn, context, prepared, prepared_prefetched, coop)
                    .await?;
            }
        }
        Ok(())
    }

    /// Consumes complete bodies in the original deterministic traversal order.
    async fn visit_body(
        &mut self,
        context: &VisitContext<'_>,
        visit: &PreparedVisit<'_>,
        body: &CachedBody,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        if visit.header.level() > 1 {
            let remaining = self.remaining_partition_budget(context);
            self.frontier
                .visit_internal(
                    context,
                    visit.entry.tree,
                    &visit.header,
                    body,
                    remaining,
                    &[],
                    coop,
                )
                .await
        } else {
            let leaf_ref = LeafRef {
                tree: visit.entry.tree,
                partition: visit.entry.partition,
                epoch: visit.header.cache_epoch(),
            };
            self.scan_leaf(context, leaf_ref, body, visit.predicate, coop)
                .await?;
            #[cfg(feature = "benchmark")]
            if let Some(observer) = self._on_leaf.as_deref_mut() {
                observer(visit.entry.partition);
            }
            Ok(())
        }
    }

    /// Considers every entry of an admitted Leaf Partition, filters exactly,
    /// and admits scores to the global bounded candidate heap. The snapshot-validated cache
    /// supplies the whole decoded body; scanning has no independent entry cap.
    async fn scan_leaf(
        &mut self,
        context: &VisitContext<'_>,
        leaf_ref: LeafRef,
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
            predicate.validate_leaf_columns(columns)?;
            self.eligible_scratch.clear();
            let mut eligible = 0_usize;
            let mut start = 0_usize;
            while start < entry_count {
                let len = (entry_count - start).min(64);
                let mask = predicate.eval_chunk_mask(columns, start, len);
                eligible += mask.count_ones() as usize;
                self.eligible_scratch.push(mask);
                coop.consume(len * 64, &|| context.execution.checkpoint())
                    .await?;
                start += len;
            }
            eligible
        } else {
            entry_count
        };
        if eligible_count == 0 {
            return Ok(());
        }
        // Award deterministic concave fixed-point credit based on exact
        // predicate eligibility, before rough candidate screening.
        let credit = leaf_credit(
            eligible_count,
            entry_count,
            context.manifest.config().min_leaf_partition_entries(),
        );
        self.frontier.record_effective_leaf(leaf_ref.tree, credit);
        let eligible = (eligible_count < entry_count).then_some(self.eligible_scratch.as_slice());
        self.candidates
            .push_leaf(leaf, context.query, eligible, leaf_ref, coop, &|| {
                context.execution.checkpoint()
            })
            .await?;
        Ok(())
    }

    /// Reports the bounded candidate pool and traversal accounting.
    fn finish(self, partition_budget: u32) -> TraversalOutcome {
        TraversalOutcome {
            candidates: self.candidates,
            visited_partitions: self.visited_partitions,
            visited_leaf_entries: self.visited_leaf_entries,
            // A depleted budget is exhaustion only when eligible work remains.
            partition_budget_exhausted: self.visited_partitions == partition_budget
                && self.frontier.has_pending(),
        }
    }
}

#[cfg(test)]
mod tests;
