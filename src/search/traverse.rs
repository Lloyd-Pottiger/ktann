//! Deterministic, bounded best-first traversal across selected Tree Keys.
//!
//! Roots are always admitted. Beams then span the whole forest: each level
//! selects across every enumerated Tree Key in global distance order. Filtered
//! searches retain branches until beam-selected leaves reach one forest-wide
//! effective-leaf target; unfiltered searches use top-B.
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

use crate::api::{Error, ErrorKind, PartitionKey, Result, SearchBudgets, TreeId};
use crate::storage::backend::ReadOps;
use crate::storage::values::{IndexManifest, LeafCounter, PartitionHeader, StoredHeader};
use crate::storage::{
    LogicalRange, LogicalScanCursor, PartitionMetaKey, PartitionMetaKind, RawScanPage,
    ReadLogicalTxn,
};

use super::CoopBudget;
use super::cache::{
    BODY_PREFETCH_BATCH, BODY_PREFETCH_MAX_BYTES, BODY_SCAN_LIMITS, BodyEntries, BodyRequest,
    BodyScan, CacheKeyRef, CachedBody, LeafSizeObserver, PartitionCache, PartitionKind,
    first_page_entry_bytes, leg_scan_limits, load_bodies_lockstep,
};
#[cfg(test)]
use super::candidates::LeafCandidate;
use super::candidates::{GlobalCandidatePool, LeafRef};
use super::numeric::MetricKernel;
use super::plan::TreePredicates;
use super::predicate::CompiledPredicate;
use super::rabitq::{CentroidQuery, RaBitQQuery};

mod frontier;
mod partition;

use frontier::{Frontier, FrontierEntry, leaf_credit};
use partition::PreparedVisit;

/// Bounds metadata prefetch; adapters independently chunk point reads.
const PARTITION_METADATA_BATCH: usize = 1_024;

/// Accumulated cache hits and batched miss scans awaiting lockstep execution.
struct PendingWave {
    entries: Vec<(usize, Option<Arc<CachedBody>>)>,
    misses: Vec<BodyScan>,
    miss_bytes: usize,
    byte_limit: usize,
}

impl PendingWave {
    /// Bounds queued estimated miss bytes ([`LeafSizeObserver`]) by
    /// `byte_limit` ([`VisitContext::prefetch_byte_cap`]), which also caps each
    /// lockstep round's raw page bytes at twice it ([`leg_scan_limits`]).
    fn new(byte_limit: usize) -> Self {
        Self {
            entries: Vec::new(),
            misses: Vec::new(),
            miss_bytes: 0,
            byte_limit,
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

/// Leaf slots of one funded batch prepared before its metadata round trip.
#[derive(Default)]
struct LeafPrefetchPlan {
    /// Cold leaf slots scanned speculatively alongside metadata, with their
    /// leaf-body ranges.
    spec_ranges: Vec<(usize, LogicalRange)>,
    /// By slot (empty when no leaf is a candidate): the per-entry bytes of a
    /// candidate leaf's body resident at any epoch, which size the leaf's
    /// reload if that body proves stale.
    resident_entry_bytes: Vec<Option<u64>>,
}

/// Queued effective-leaf credit for one `EffectiveLeaves` sub-batch, shared
/// by speculative cold-leaf selection and metadata-validated visits so cold
/// body scans stop at the forest-wide target in O(1) lockstep waves.
#[derive(Default)]
struct SubBatchCredit {
    queued: u64,
    /// Per-filtered-leaf estimate snapshotted before this sub-batch's
    /// `prepare_visit` calls advance `leaf_visits`.
    filtered_estimate: Option<u64>,
}

impl SubBatchCredit {
    /// Returns whether `leaf` must start a new sub-batch: `len` staged entries
    /// already fill a body-prefetch wave or queued credit covers the target.
    fn is_full(&self, frontier: &Frontier, len: usize) -> bool {
        len >= BODY_PREFETCH_BATCH || self.queued >= frontier.remaining_effective_allowance()
    }

    fn filtered_estimate(&mut self, frontier: &Frontier) -> u64 {
        *self
            .filtered_estimate
            .get_or_insert_with(|| frontier.estimated_may_match_credit().max(1))
    }

    fn add(&mut self, credit: u64) {
        self.queued = self.queued.saturating_add(credit);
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
        let tree_id = context.request.trees[entry.tree as usize];
        if entry.is_root()
            && entry.tree == 0
            && let Some(header) = prefetched_root_header.take()
        {
            prefetched_slot = Some((slot_idx, header));
        } else {
            if !entry.is_leaf() {
                primary_keys.push(PartitionMetaKey {
                    tree_id,
                    partition: entry.partition,
                    kind: PartitionMetaKind::Header,
                });
            }
            if entry.is_leaf() || entry.is_root() {
                primary_keys.push(PartitionMetaKey {
                    tree_id,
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
        // The speculative legs share one round under the wave cap, whatever their
        // bodies' size.
        let limits = leg_scan_limits(
            BODY_SCAN_LIMITS,
            context.prefetch_byte_cap(),
            legs.len(),
            context.manifest.config().dimension(),
        );
        let (values, pages) = txn
            .batch_get_and_scan_raw(&primary_keys, &legs, limits)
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
/// leaf-level base beam.
pub(crate) struct TraversalRequest<'a> {
    pub(crate) routing: &'a [f32],
    pub(crate) trees: &'a [TreeId],
    pub(crate) roots: &'a [PartitionKey],
    pub(crate) predicates: &'a TreePredicates<'a>,
    pub(crate) prefetched_root_header: Option<PartitionHeader>,
    pub(crate) budgets: SearchBudgets,
    pub(crate) rerank_capacity: usize,
    pub(crate) leaf_beam: u32,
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
#[expect(
    clippy::too_many_arguments,
    reason = "top-level search traversal binds snapshot txn, cache, metric kernel, request, working-memory limit, cancellation check, coop budget, and benchmark observer"
)]
pub(crate) async fn traverse<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    kernel: MetricKernel,
    mut request: TraversalRequest<'_>,
    working_byte_limit: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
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
    // Unfiltered searches use top-B; filtered searches use `EffectiveLeaves`.
    let enable_continuation = request.predicates.has_leaf_predicate();
    // Fixed per-search inputs plus the candidate pool's worst case, so later
    // admission checks need not track the pool's dynamic size.
    let input_bytes = request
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
        .and_then(|bytes| {
            let per_tree = size_of::<TreeId>() + size_of::<PartitionKey>() + 64;
            bytes.checked_add(request.trees.len().checked_mul(per_tree)?)
        })
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    let context = VisitContext {
        input_bytes,
        working_byte_limit,
        check,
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
            context.request.budgets.visited_partitions(),
        );
        state.frontier.check_retained(&context, 0, 0)?;
    }
    state.run(txn, &context, coop).await?;
    Ok(state.finish(context.request.budgets.visited_partitions()))
}

/// The manifest-bound inputs shared by every partition visit.
struct VisitContext<'a> {
    input_bytes: usize,
    working_byte_limit: usize,
    check: &'a (dyn Fn() -> Result<()> + Sync),
    manifest: &'a IndexManifest,
    cache: &'a PartitionCache,
    kernel: MetricKernel,
    query: &'a RaBitQQuery,
    /// The routing vector quantized for centroid-code routing distances.
    routing_query: &'a CentroidQuery,
    request: TraversalRequest<'a>,
}

impl<'a> VisitContext<'a> {
    /// Checks caller cancellation and deadline.
    #[inline]
    fn checkpoint(&self) -> Result<()> {
        (self.check)()
    }

    /// Byte cap shared by one body-prefetch wave (speculative cold-leaf scans or
    /// lockstep miss loads): `BODY_PREFETCH_MAX_BYTES` within routing working
    /// memory. It bounds the wave's estimated body bytes at admission, and each
    /// lockstep round's raw page bytes at twice it.
    fn prefetch_byte_cap(&self) -> usize {
        BODY_PREFETCH_MAX_BYTES.min(self.working_byte_limit)
    }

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
    /// Leaf Entry sizes seen so far, sizing body-prefetch admission.
    leaf_sizes: LeafSizeObserver,
    _on_leaf: LeafObserver<'obs>,
}

impl Traversal<'_> {
    /// Seeds all eligible roots without charging visits before metadata is read.
    fn seed(
        trees: &[TreeId],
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
            leaf_sizes: LeafSizeObserver::default(),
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
            let Some(batch) = self.frontier.next_batch(remaining, &mut entries)? else {
                break;
            };
            if self.visited_partitions > 0 {
                coop.consume(256, &|| context.checkpoint()).await?;
            } else {
                context.checkpoint()?;
            }
            self.visit_batch(txn, context, &entries, batch.allow_early_stop, coop)
                .await?;
        }
        Ok(())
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
        let loaded = load_bodies_lockstep(
            txn,
            context.manifest,
            std::mem::take(&mut wave.misses),
            Some(context.cache),
            BODY_SCAN_LIMITS,
            wave.byte_limit,
            &|| context.checkpoint(),
        )
        .await?;
        for body in &loaded {
            self.leaf_sizes.observe_body(body);
        }
        let mut loaded = loaded.into_iter();
        wave.miss_bytes = 0;
        for (pos, hit) in wave.entries.drain(..) {
            let body = match hit {
                Some(body) => body,
                None => loaded
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?,
            };
            self.visit_body(context, &prepared[pos], &body, coop)
                .await?;
        }
        Ok(())
    }

    /// Visits a cache hit immediately when no misses are queued, or stages the
    /// item into `wave` and flushes whenever batch count or byte limits fill.
    ///
    /// `cached` is the item's `PartitionCache::lookup_batch` result: a body at
    /// the request's `cache_epoch` is a hit, and an older internal body rides
    /// along with the miss for `ChildDelta` catch-up. `own_entry_bytes` is a
    /// leaf miss's own per-entry size evidence ([`LeafSizeObserver`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "wave staging binds txn, context, prepared slice, wave state, position, cached body, optional prefetched page and its size evidence, body request, and coop budget"
    )]
    async fn push_wave_item<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: &[PreparedVisit<'a>],
        wave: &mut PendingWave,
        pos: usize,
        cached: Option<Arc<CachedBody>>,
        prefetched_page: Option<RawScanPage>,
        own_entry_bytes: Option<u64>,
        request: BodyRequest<'_>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let stale = match cached {
            Some(body) if body.epoch() == request.header.cache_epoch() => {
                if wave.entries.is_empty() {
                    self.visit_body(context, &prepared[pos], &body, coop)
                        .await?;
                } else {
                    wave.entries.push((pos, Some(body)));
                }
                return Ok(());
            }
            stale => stale,
        };
        if let Some(entry_bytes) = own_entry_bytes {
            self.leaf_sizes.observe(entry_bytes);
        }
        let estimated = self.leaf_sizes.body_bytes(
            request.header,
            context.manifest.config().dimension(),
            own_entry_bytes,
        );
        let scan =
            BodyScan::new(context.manifest, &request, stale)?.with_prefetched_page(prefetched_page);
        if wave.needs_flush_before(estimated) {
            self.flush_wave(txn, context, prepared, wave, coop).await?;
        }
        wave.misses.push(scan);
        wave.miss_bytes = wave.miss_bytes.saturating_add(estimated);
        wave.entries.push((pos, None));
        if wave.is_full() {
            self.flush_wave(txn, context, prepared, wave, coop).await?;
        }
        Ok(())
    }

    /// Executes a batch of metadata-validated visits through batched
    /// `PartitionCache` lookups, coalescing misses into lockstep `batch_scan`
    /// waves while preserving exact deterministic frontier order.
    ///
    /// `prefetched[i]` holds visit `i`'s speculative first page, if any, and
    /// its leaf's own per-entry size evidence (that page's, else a resident
    /// body's), which sizes the leaf if it misses.
    async fn execute_prepared_wave<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: Vec<PreparedVisit<'a>>,
        mut prefetched: Vec<(Option<RawScanPage>, Option<u64>)>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        if prepared.is_empty() {
            return Ok(());
        }
        let index = context.manifest.logical_index_id();
        let lookup_keys: Vec<_> = prepared
            .iter()
            .map(|visit| {
                (
                    CacheKeyRef::new(
                        index,
                        context.request.trees[visit.entry.tree as usize],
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
        let mut wave = PendingWave::new(context.prefetch_byte_cap());

        for pos in 0..prepared.len() {
            let (prefetched_page, own_entry_bytes) = prefetched
                .get_mut(pos)
                .map(std::mem::take)
                .unwrap_or_default();
            let header = prepared[pos].header;
            let entry = prepared[pos].entry;
            let request = BodyRequest {
                tree_id: context.request.trees[entry.tree as usize],
                partition: entry.partition,
                header: &header,
            };
            self.push_wave_item(
                txn,
                context,
                &prepared,
                &mut wave,
                pos,
                cached.next().flatten(),
                prefetched_page,
                own_entry_bytes,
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
        &self,
        context: &VisitContext<'_>,
        entries: &[FrontierEntry],
        allow_early_stop: bool,
    ) -> Result<LeafPrefetchPlan> {
        let mut candidate_slots = Vec::new();
        if allow_early_stop {
            let mut sub_batch = SubBatchCredit::default();
            for (slot, &entry) in entries.iter().enumerate() {
                if entry.is_leaf() && sub_batch.is_full(&self.frontier, slot) {
                    break;
                }
                if entry.is_leaf() {
                    let est = if context.predicate_for_tree(entry.tree).is_none() {
                        frontier::CREDIT_SCALE
                    } else {
                        sub_batch.filtered_estimate(&self.frontier)
                    };
                    sub_batch.add(est);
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
            return Ok(LeafPrefetchPlan::default());
        }

        let index = context.manifest.logical_index_id();
        let probe_reqs: Vec<(TreeId, PartitionKey)> = candidate_slots
            .iter()
            .map(|&slot| {
                let entry = entries[slot];
                (context.request.trees[entry.tree as usize], entry.partition)
            })
            .collect();
        // Resident bodies (at any epoch, so possibly stale and reloaded below)
        // skip speculation.
        let resident = context.cache.probe_leaf_batch(index, &probe_reqs);

        let leaf_est = self.leaf_sizes.leaf_body_bytes(
            context.manifest.config().max_leaf_partition_entries() as usize,
            context.manifest.config().dimension(),
            None,
        );
        let byte_cap = context.prefetch_byte_cap();
        let mut spec_bytes = 0_usize;
        let mut spec_ranges = Vec::new();
        let mut resident_entry_bytes = vec![None; entries.len()];
        for (slot, resident) in candidate_slots.into_iter().zip(resident) {
            if let Some(entry_bytes) = resident {
                resident_entry_bytes[slot] = entry_bytes;
                continue;
            }
            // Once full, speculation stays full; later resident slots still
            // report their sizes.
            if !spec_ranges.is_empty()
                && (spec_ranges.len() >= BODY_PREFETCH_BATCH
                    || spec_bytes.saturating_add(leaf_est) > byte_cap)
            {
                continue;
            }
            let entry = entries[slot];
            let tree_id = context.request.trees[entry.tree as usize];
            let range = LogicalRange::leaf_body(context.manifest, tree_id, entry.partition)?;
            spec_bytes = spec_bytes.saturating_add(leaf_est);
            spec_ranges.push((slot, range));
        }
        Ok(LeafPrefetchPlan {
            spec_ranges,
            resident_entry_bytes,
        })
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
        let LeafPrefetchPlan {
            spec_ranges,
            resident_entry_bytes,
        } = self.select_speculative_cold_leaves(context, entries, allow_early_stop)?;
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
            // Reaching the forest-wide target drops the funded remainder.
            if allow_early_stop && self.frontier.is_satisfied() {
                break;
            }
            let mut prepared = Vec::new();
            let mut prepared_prefetched = Vec::new();
            let mut sub_batch = SubBatchCredit::default();
            while let Some(&(slot, _)) = metadata.peek() {
                let entry = entries[slot];
                if allow_early_stop
                    && entry.is_leaf()
                    && sub_batch.is_full(&self.frontier, prepared.len())
                {
                    break;
                }
                let Some((_, meta)) = metadata.next() else {
                    break;
                };
                if slot > 0 {
                    coop.consume(256, &|| context.checkpoint()).await?;
                }
                let may_match_est = if allow_early_stop && entry.is_leaf() {
                    sub_batch.filtered_estimate(&self.frontier)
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
                        sub_batch.add(est);
                    }
                    let page = prefetched_pages.get_mut(slot).and_then(Option::take);
                    let entry_bytes = page
                        .as_ref()
                        .and_then(first_page_entry_bytes)
                        .or_else(|| resident_entry_bytes.get(slot).copied().flatten());
                    prepared_prefetched.push((page, entry_bytes));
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
                    coop,
                )
                .await
        } else {
            let leaf_ref = LeafRef {
                tree: visit.entry.tree,
                partition: visit.entry.partition,
                epoch: visit.header.cache_epoch(),
            };
            let credit = self
                .scan_leaf(context, leaf_ref, body, visit.predicate, coop)
                .await?;
            // Mandatory roots never advance the forest-wide beam target.
            if !visit.entry.is_root() && credit > 0 {
                self.frontier.record_effective_leaf(credit);
            }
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
    ///
    /// Returns the leaf's deterministic effective-leaf credit (`0` without
    /// SQL `TRUE` entries), derived from exact eligibility before rough scoring.
    async fn scan_leaf(
        &mut self,
        context: &VisitContext<'_>,
        leaf_ref: LeafRef,
        body: &CachedBody,
        predicate: Option<&CompiledPredicate>,
        coop: &mut CoopBudget,
    ) -> Result<u64> {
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
                coop.consume(len * 64, &|| context.checkpoint()).await?;
                start += len;
            }
            eligible
        } else {
            entry_count
        };
        if eligible_count == 0 {
            return Ok(0);
        }
        let eligible = (eligible_count < entry_count).then_some(self.eligible_scratch.as_slice());
        self.candidates
            .push_leaf(leaf, context.query, eligible, leaf_ref, coop, &|| {
                context.checkpoint()
            })
            .await?;
        Ok(leaf_credit(
            eligible_count,
            entry_count,
            context.manifest.config().min_leaf_partition_entries(),
        ))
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
