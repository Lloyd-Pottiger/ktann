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
use crate::storage::values::{
    IndexManifest, LeafCounter, PartitionHeader, PartitionState, StoredHeader,
};
use crate::storage::{
    LogicalRange, LogicalScanCursor, PartitionMetaKey, PartitionMetaKind, RawScanPage,
    ReadLogicalTxn,
};

use super::CoopBudget;
use super::cache::{
    BODY_PREFETCH_BATCH, BODY_PREFETCH_MAX_BYTES, BODY_SCAN_LIMITS, BodyRequest, BodyScan,
    BodyWave, CachedInternal, LeafBody, LoadedBody, PartitionCache, estimated_leaf_body_bytes,
    leg_scan_limits, max_round_legs,
};
#[cfg(test)]
use super::candidates::LeafCandidate;
use super::candidates::{GlobalCandidatePool, LeafRef};
use super::numeric::MetricKernel;
use super::plan::TreePredicates;
use super::predicate::CompiledPredicate;
use super::rabitq::{CentroidQuery, RaBitQQuery};

mod frontier;

use frontier::{EffectiveLeavesState, Frontier, FrontierEntry, leaf_credit};

/// Bounds metadata prefetch; adapters independently chunk point reads.
const PARTITION_METADATA_BATCH: usize = 1_024;

/// A funded, metadata-validated visit with a non-empty body to load.
struct PreparedVisit<'a> {
    entry: FrontierEntry,
    header: PartitionHeader,
    predicate: Option<&'a CompiledPredicate>,
}

/// Validates one charged visit's metadata and skips authoritatively empty
/// partition bodies.
///
/// Search is strictly read-only and never inspects split/merge transitions:
/// every root is `Ready` and every non-root partition is reached purely via its
/// unique incoming `ChildEntry` (Invariant 3).
fn prepare_partition<'a>(
    context: &VisitContext<'a>,
    frontier: &mut Frontier,
    entry: FrontierEntry,
    header: PartitionHeader,
) -> Result<Option<PreparedVisit<'a>>> {
    let predicate = context.predicate_for_tree(entry.tree);

    // Every Child Entry descends exactly one level, so a referenced
    // partition's Header must agree with the level its edge established;
    // the same check rejects cycles before they can repeat a partition.
    if let Some(expected) = entry.expected_level
        && header.level() != expected.get()
    {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let level = header.level();

    if entry.is_root() && (!header.is_root() || header.state() != PartitionState::Ready) {
        return Err(Error::new(ErrorKind::Corruption));
    }

    // The exact count authoritatively proves an empty internal body has no Child Entries.
    if level > 1 && header.entry_count() == 0 {
        return Ok(None);
    }

    if level > 1 {
        return Ok(Some(PreparedVisit {
            entry,
            header,
            predicate: None,
        }));
    }

    // Mandatory roots never advance the forest-wide beam progress.
    if !entry.is_root() {
        frontier.record_leaf_visit();
    }
    // The exact Leaf Counter count authoritatively proves emptiness.
    if header.entry_count() == 0 {
        return Ok(None);
    }
    Ok(Some(PreparedVisit {
        entry,
        header,
        predicate,
    }))
}

/// Result of peeking resident leaves before a metadata wave: speculative body
/// scan ranges for cold leaves plus peeked `(epoch, Arc<LeafBody>)` entries
/// aligned 1:1 with the wave's entries (or empty when the wave holds no leaves).
#[derive(Default)]
struct SpeculativeLeafPlan {
    ranges: Vec<(usize, LogicalRange)>,
    peeked: Vec<Option<(u64, Arc<LeafBody>)>>,
}

/// Resolved lookup state of one prepared visit before wave staging.
enum ResolvedVisit {
    Hit(LoadedBody),
    Miss(Option<CachedInternal>),
}

/// Staged visits in deterministic order (each with its cache hit, or `None`
/// for the next queued miss) and up to [`BODY_PREFETCH_BATCH`] miss scans
/// awaiting one [`BodyWave`].
#[derive(Default)]
struct PendingWave {
    entries: Vec<(usize, Option<LoadedBody>)>,
    misses: Vec<BodyScan>,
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
            .get_or_insert_with(|| frontier.estimated_may_match_credit())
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
async fn fetch_metadata_wave<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    context: &VisitContext<'_>,
    entries: &[FrontierEntry],
    prefetched_root_header: &mut Option<PartitionHeader>,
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

    let legs: Vec<(&LogicalRange, Option<&LogicalScanCursor>)> =
        spec_ranges.iter().map(|(_, range)| (range, None)).collect();
    let limits = leg_scan_limits(BODY_SCAN_LIMITS, context.prefetch_byte_cap(), legs.len());
    let (raw_values, pages) = txn
        .batch_get_and_scan_raw(&primary_keys, &legs, limits)
        .await?;
    let mut prefetched_pages: Vec<Option<RawScanPage>> = Vec::new();
    if !pages.is_empty() {
        prefetched_pages.resize_with(entries.len(), || None);
        for (&(slot, _), page) in spec_ranges.iter().zip(pages) {
            prefetched_pages[slot] = Some(page);
        }
    }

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
    let effective_leaves = request.predicates.has_leaf_predicate().then(|| {
        EffectiveLeavesState::new(request.leaf_beam, request.budgets.visited_partitions())
    });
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
        effective_leaves,
        candidates,
        prefetched_root_header,
    )?;
    state._on_leaf = on_leaf;
    // Reserves the fixed inputs and the candidate pool's worst case once.
    state.frontier.check_retained(&context, 0, 0)?;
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
    /// memory.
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
    _on_leaf: LeafObserver<'obs>,
}

impl Traversal<'_> {
    /// Seeds all eligible roots without charging visits before metadata is
    /// read; `effective_leaves` selects filtered branch retention.
    fn seed(
        trees: &[TreeId],
        roots: &[PartitionKey],
        max_internal: u32,
        effective_leaves: Option<EffectiveLeavesState>,
        candidates: GlobalCandidatePool,
        prefetched_root_header: Option<PartitionHeader>,
    ) -> Result<Self> {
        Ok(Self {
            frontier: Frontier::seed(trees, roots, max_internal, effective_leaves)?,
            visited_partitions: 0,
            candidates,
            visited_leaf_entries: 0,
            prefetched_root_header,
            eligible_scratch: Vec::new(),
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

    /// Charges one funded visit, then validates it via [`prepare_partition`].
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
        prepare_partition(context, &mut self.frontier, entry, header)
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
            let Some(allow_early_stop) = self.frontier.next_batch(remaining, &mut entries)? else {
                break;
            };
            if self.visited_partitions > 0 {
                coop.consume(256, &|| context.checkpoint()).await?;
            } else {
                context.checkpoint()?;
            }
            self.visit_batch(txn, context, &entries, allow_early_stop, coop)
                .await?;
        }
        Ok(())
    }

    /// Loads the staged misses through one [`BodyWave`] and visits every staged
    /// item in exact deterministic order.
    async fn flush_wave<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: &[PreparedVisit<'a>],
        wave: &mut PendingWave,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let mut misses = BodyWave::new(
            std::mem::take(&mut wave.misses),
            BODY_SCAN_LIMITS,
            context.prefetch_byte_cap(),
        );
        let mut group = Vec::new().into_iter();
        for (pos, hit) in wave.entries.drain(..) {
            let body = match hit {
                Some(body) => body,
                None => match group.next() {
                    Some(body) => body,
                    None => {
                        group = misses
                            .next_group(txn, context.manifest, Some(context.cache), &|| {
                                context.checkpoint()
                            })
                            .await?
                            .into_iter();
                        group.next().ok_or_else(|| Error::new(ErrorKind::Backend))?
                    }
                },
            };
            self.visit_body(context, &prepared[pos], &body, coop)
                .await?;
        }
        Ok(())
    }

    /// Visits a cache hit immediately when no misses are queued, or stages the
    /// item into `wave` and flushes once [`BODY_PREFETCH_BATCH`] misses queue.
    #[expect(
        clippy::too_many_arguments,
        reason = "wave staging binds txn, context, prepared slice, wave state, position, resolved lookup, optional prefetched page, body request, and coop budget"
    )]
    async fn push_wave_item<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: &[PreparedVisit<'a>],
        wave: &mut PendingWave,
        pos: usize,
        resolved: ResolvedVisit,
        prefetched_page: Option<RawScanPage>,
        request: BodyRequest<'_>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let stale = match resolved {
            ResolvedVisit::Hit(body) => {
                if wave.entries.is_empty() {
                    self.visit_body(context, &prepared[pos], &body, coop)
                        .await?;
                } else {
                    wave.entries.push((pos, Some(body)));
                }
                return Ok(());
            }
            ResolvedVisit::Miss(stale) => stale,
        };
        let scan =
            BodyScan::new(context.manifest, &request, stale)?.with_prefetched_page(prefetched_page);
        wave.misses.push(scan);
        wave.entries.push((pos, None));
        if wave.misses.len() >= BODY_PREFETCH_BATCH {
            self.flush_wave(txn, context, prepared, wave, coop).await?;
        }
        Ok(())
    }

    /// Executes a batch of metadata-validated visits through typed
    /// `PartitionCache` tiers, reusing pre-peeked leaf bodies whose epoch
    /// matches the snapshot header and coalescing misses into lockstep
    /// `batch_scan` waves while preserving exact deterministic frontier order.
    async fn execute_prepared_wave<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: Vec<PreparedVisit<'a>>,
        mut prefetched: Vec<Option<RawScanPage>>,
        mut peeked: Vec<Option<(u64, Arc<LeafBody>)>>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        if prepared.is_empty() {
            return Ok(());
        }
        debug_assert_eq!(peeked.len(), prepared.len());
        let index = context.manifest.logical_index_id();
        let all_leaves = prepared.iter().all(|v| v.header.level() == 1);
        let all_internals = !all_leaves && prepared.iter().all(|v| v.header.level() > 1);

        let mut resolved = Vec::with_capacity(prepared.len());
        if all_leaves {
            context
                .cache
                .resolve_leaf_batch_with_peeked(&mut peeked, |i| {
                    let v = &prepared[i];
                    (
                        index,
                        context.request.trees[v.entry.tree as usize],
                        v.entry.partition,
                        v.header.cache_epoch(),
                    )
                });
            for slot in peeked {
                resolved.push(match slot {
                    Some((_, leaf)) => ResolvedVisit::Hit(LoadedBody::Leaf(leaf)),
                    None => ResolvedVisit::Miss(None),
                });
            }
        } else if all_internals {
            let internals = context.cache.lookup_internal_batch(prepared.len(), |i| {
                let v = &prepared[i];
                (
                    index,
                    context.request.trees[v.entry.tree as usize],
                    v.entry.partition,
                    v.header.cache_epoch(),
                )
            });
            for (v, cached) in prepared.iter().zip(internals) {
                resolved.push(match cached {
                    Some(hit) if hit.epoch == v.header.cache_epoch() => {
                        ResolvedVisit::Hit(LoadedBody::Internal {
                            level: hit.level,
                            body: hit.body,
                        })
                    }
                    stale => ResolvedVisit::Miss(stale),
                });
            }
        } else {
            // Mixed-height root wave: split cleanly into typed leaf and internal batches.
            let mut leaf_pos = Vec::new();
            let mut leaf_peeked = Vec::new();
            let mut int_pos = Vec::new();
            for (i, v) in prepared.iter().enumerate() {
                if v.header.level() == 1 {
                    leaf_pos.push(i);
                    leaf_peeked.push(peeked[i].take());
                } else {
                    int_pos.push(i);
                }
            }
            context
                .cache
                .resolve_leaf_batch_with_peeked(&mut leaf_peeked, |j| {
                    let v = &prepared[leaf_pos[j]];
                    (
                        index,
                        context.request.trees[v.entry.tree as usize],
                        v.entry.partition,
                        v.header.cache_epoch(),
                    )
                });
            let internals = context.cache.lookup_internal_batch(int_pos.len(), |j| {
                let v = &prepared[int_pos[j]];
                (
                    index,
                    context.request.trees[v.entry.tree as usize],
                    v.entry.partition,
                    v.header.cache_epoch(),
                )
            });
            resolved.resize_with(prepared.len(), || ResolvedVisit::Miss(None));
            for (i, slot) in leaf_pos.into_iter().zip(leaf_peeked) {
                if let Some((_, leaf)) = slot {
                    resolved[i] = ResolvedVisit::Hit(LoadedBody::Leaf(leaf));
                }
            }
            for (i, cached) in int_pos.into_iter().zip(internals) {
                resolved[i] = match cached {
                    Some(hit) if hit.epoch == prepared[i].header.cache_epoch() => {
                        ResolvedVisit::Hit(LoadedBody::Internal {
                            level: hit.level,
                            body: hit.body,
                        })
                    }
                    stale => ResolvedVisit::Miss(stale),
                };
            }
        }

        let mut wave = PendingWave::default();
        for (pos, item) in resolved.into_iter().enumerate() {
            let prefetched_page = prefetched.get_mut(pos).and_then(Option::take);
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
                item,
                prefetched_page,
                request,
                coop,
            )
            .await?;
        }
        self.flush_wave(txn, context, &prepared, &mut wave, coop)
            .await
    }

    /// Peeks resident level-1 leaves and selects cold leaves in `entries`
    /// eligible for speculative 1-RTT `LeafCenter..LeafEntries` scans alongside
    /// RTT-1 `LeafCounter` reads, respecting `BODY_PREFETCH_BATCH`, the wave
    /// cap's [`max_round_legs`], the upfront full-leaf byte budget, and (when
    /// `allow_early_stop`) the first sub-batch's credit ceiling.
    fn select_speculative_cold_leaves(
        &self,
        context: &VisitContext<'_>,
        entries: &[FrontierEntry],
        allow_early_stop: bool,
    ) -> Result<SpeculativeLeafPlan> {
        if entries.is_empty() {
            return Ok(SpeculativeLeafPlan::default());
        }
        let index = context.manifest.logical_index_id();
        let cap = context.prefetch_byte_cap();
        let full_leaf_est = estimated_leaf_body_bytes(
            context.manifest,
            context.manifest.config().max_leaf_partition_entries() as usize,
        )
        .max(1);
        let max_legs = BODY_PREFETCH_BATCH
            .min(max_round_legs(cap))
            .min((cap / full_leaf_est).max(1));

        // Fast path for unfiltered all-leaf waves: peek `entries` directly
        // without allocating a candidate-slot index vector.
        let mut ranges = Vec::new();
        let push_cold = |slot: usize, ranges: &mut Vec<(usize, LogicalRange)>| -> Result<()> {
            if ranges.len() < max_legs {
                let entry = entries[slot];
                let tree_id = context.request.trees[entry.tree as usize];
                ranges.push((
                    slot,
                    LogicalRange::leaf_body(context.manifest, tree_id, entry.partition)?,
                ));
            }
            Ok(())
        };

        if !allow_early_stop && entries.iter().all(|entry| entry.is_leaf()) {
            let peeked = context.cache.peek_leaf_batch(index, entries.len(), |slot| {
                let entry = entries[slot];
                (context.request.trees[entry.tree as usize], entry.partition)
            });
            for (slot, body) in peeked.iter().enumerate() {
                if body.is_none() {
                    push_cold(slot, &mut ranges)?;
                }
            }
            return Ok(SpeculativeLeafPlan { ranges, peeked });
        }

        let mut candidate_slots = Vec::new();
        let mut sub_batch = SubBatchCredit::default();
        for (slot, &entry) in entries.iter().enumerate() {
            if !entry.is_leaf() {
                continue;
            }
            if allow_early_stop {
                if sub_batch.is_full(&self.frontier, slot) {
                    break;
                }
                let est = if context.predicate_for_tree(entry.tree).is_none() {
                    frontier::CREDIT_SCALE
                } else {
                    sub_batch.filtered_estimate(&self.frontier)
                };
                sub_batch.add(est);
            }
            candidate_slots.push(slot);
        }
        if candidate_slots.is_empty() {
            return Ok(SpeculativeLeafPlan::default());
        }

        let peeked_candidates = context
            .cache
            .peek_leaf_batch(index, candidate_slots.len(), |i| {
                let entry = entries[candidate_slots[i]];
                (context.request.trees[entry.tree as usize], entry.partition)
            });
        let mut peeked = vec![None; entries.len()];
        for (slot, body) in candidate_slots.into_iter().zip(peeked_candidates) {
            if body.is_some() {
                peeked[slot] = body;
            } else {
                push_cold(slot, &mut ranges)?;
            }
        }
        Ok(SpeculativeLeafPlan { ranges, peeked })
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
        let SpeculativeLeafPlan {
            ranges: spec_ranges,
            peeked: mut peeked_bodies,
        } = self.select_speculative_cold_leaves(context, entries, allow_early_stop)?;
        let (headers, mut prefetched_pages) = fetch_metadata_wave(
            txn,
            context,
            entries,
            &mut self.prefetched_root_header,
            &spec_ranges,
        )
        .await?;
        let mut metadata = headers.into_iter().enumerate().peekable();

        let min_leaf = context.manifest.config().min_leaf_partition_entries();
        while metadata.peek().is_some() {
            // Reaching the forest-wide target drops the funded remainder.
            if allow_early_stop && self.frontier.is_satisfied() {
                break;
            }
            let mut prepared = Vec::new();
            let mut prepared_prefetched = Vec::new();
            let mut prepared_peeked = Vec::new();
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
                    prepared_prefetched.push(prefetched_pages.get_mut(slot).and_then(Option::take));
                    prepared_peeked.push(peeked_bodies.get_mut(slot).and_then(Option::take));
                    prepared.push(visit);
                }
            }
            if !prepared.is_empty() {
                self.execute_prepared_wave(
                    txn,
                    context,
                    prepared,
                    prepared_prefetched,
                    prepared_peeked,
                    coop,
                )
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
        body: &LoadedBody,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        if visit.header.level() > 1 {
            let flat = body.internal_body(visit.header, context.kernel.dimension())?;
            let remaining = self.remaining_partition_budget(context);
            self.frontier
                .visit_internal(
                    context,
                    visit.entry.tree,
                    &visit.header,
                    flat,
                    remaining,
                    coop,
                )
                .await
        } else {
            let LoadedBody::Leaf(leaf) = body else {
                return Err(Error::new(ErrorKind::Corruption));
            };
            let leaf_ref = LeafRef {
                tree: visit.entry.tree,
                partition: visit.entry.partition,
                epoch: visit.header.cache_epoch(),
            };
            let credit = self
                .scan_leaf(context, leaf_ref, leaf, visit.predicate, coop)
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
    /// and admits scores to the global bounded candidate heap.
    ///
    /// Returns the leaf's deterministic effective-leaf credit (`0` without
    /// SQL `TRUE` entries), derived from exact eligibility before rough scoring.
    async fn scan_leaf(
        &mut self,
        context: &VisitContext<'_>,
        leaf_ref: LeafRef,
        leaf: &LeafBody,
        predicate: Option<&CompiledPredicate>,
        coop: &mut CoopBudget,
    ) -> Result<u64> {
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
