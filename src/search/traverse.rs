//! Deterministic, bounded best-first traversal across selected Tree Keys.
//!
//! Roots are always admitted. Filtered Exact searches retain branches until
//! each Tree Key reaches its effective-leaf beam; other searches use top-B.
//! Each distinct partition is charged before visiting its complete body.
//! Beam pruning is not budget exhaustion; exhaustion means eligible work was
//! prevented by a depleted budget (ADR 0011).
//!
//! Current Child Entries reach non-root partitions in every committed state.
//! A Splitting root exposes only its body; DrainingSplit also injects both
//! persisted targets at the root level. ReceivingSplit or Merging roots,
//! missing authority, inconsistent levels or counts, duplicate frontier
//! references, and duplicate candidate Record IDs are Corruption.
//!
//! Synopses prune only proven NoMatch leaves. Exact predicates admit entries;
//! RaBitQ rough distances feed a global bounded candidate heap.

use std::collections::VecDeque;
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

use crate::api::{Error, ErrorKind, PartitionKey, Result, RoutingMode, SearchBudgets};
use crate::runtime::routing_graph::SearchExecution;
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::ReadOps;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::topology;
use crate::storage::values::{
    IndexManifest, PartitionHeader, PersistentValue, expect_drain_header, expect_header,
    expect_synopsis, requires_persisted_graph,
};

use super::CoopBudget;
use super::cache::{
    BODY_PREFETCH_BATCH, BODY_PREFETCH_MAX_BYTES, BodyEntries, BodyRequest, BodyScan, CacheKeyRef,
    CachedBody, PartitionCache, PartitionKind, estimated_body_bytes, load_bodies_lockstep,
    load_body,
};
use super::candidates::GlobalCandidatePool;
#[cfg(test)]
use super::candidates::LeafCandidate;
use super::numeric::MetricKernel;
use super::predicate::CompiledPredicate;
use super::rabitq::RaBitQQuery;

mod frontier;
mod partition;

use frontier::{Frontier, FrontierEntry, VisitBatch};
use partition::{PartitionReader, PrefetchedMetadata, PreparedVisit};

/// The default leaf-level base beam (design `search.md` section 6).
pub(crate) const DEFAULT_LEAF_BEAM: u32 = 384;

/// Bounds metadata prefetch; adapters independently chunk point reads.
const PARTITION_METADATA_BATCH: usize = 1_024;

/// Caps buffered hits + misses in one wave before flushing in deterministic order.
const WAVE_MAX_ENTRIES: usize = 256;

/// One pending entry in a hit-resolved, miss-batched traversal wave.
enum WaveEntry {
    Hit(Arc<CachedBody>),
    Miss(usize),
}

/// Raw snapshot values prefetched for one guaranteed-funded multi-tree root.
struct PrefetchedRoot {
    tree: u32,
    header: Option<PersistentValue>,
    /// `Some(value)` when a speculative `Synopsis` was batched for a tree with
    /// a residual predicate; validated only when the root turns out to be a leaf.
    speculative_synopsis: Option<Option<PersistentValue>>,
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
    predicate: Option<&'a CompiledPredicate>,
    tree_predicates: Option<&'a [Option<CompiledPredicate>]>,
    prefetched_root_header: Option<PartitionHeader>,
    budgets: SearchBudgets,
    rerank_capacity: usize,
    leaf_beam: u32,
    routing_mode: RoutingMode,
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

    /// Attaches per-tree specialized residual predicates aligned with `trees`.
    ///
    /// Trees whose slot is `None` collapsed to `MatchAll` during specialization
    /// and skip leaf `Synopsis` reads and per-entry predicate checks.
    pub(crate) fn with_tree_predicates(
        mut self,
        tree_predicates: Option<&'a [Option<CompiledPredicate>]>,
    ) -> Self {
        self.tree_predicates = tree_predicates;
        self
    }

    /// Supplies a snapshot-consistent root Header prefetched during startup
    /// for tree ordinal `0` so the root visit avoids a second point read.
    pub(crate) fn with_prefetched_root_header(mut self, header: Option<PartitionHeader>) -> Self {
        self.prefetched_root_header = header;
        self
    }

    /// Uses the already validated and resolved internal routing mode.
    pub(crate) fn with_routing_mode(mut self, mode: RoutingMode) -> Self {
        self.routing_mode = mode;
        self
    }

    /// Creates one traversal request, rejecting a zero beam.
    pub(crate) fn new(
        routing: Arc<[f32]>,
        trees: &'a [TreeKey],
        predicate: Option<&'a CompiledPredicate>,
        budgets: SearchBudgets,
        leaf_beam: u32,
    ) -> Result<Self> {
        if leaf_beam == 0 {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            routing,
            trees,
            predicate,
            tree_predicates: None,
            prefetched_root_header: None,
            budgets,
            rerank_capacity: 64,
            leaf_beam,
            routing_mode: RoutingMode::Exact,
        })
    }
}

/// The bounded, deterministic result of forest traversal.
///
/// Candidates are merged across every visited leaf for global overlap
/// selection, which owns their final rough-distance/Record-ID ordering.
/// Reports visited-partition and Leaf Entry usage together with partition
/// budget exhaustion.
pub(crate) struct TraversalOutcome {
    candidates: GlobalCandidatePool,
    /// Visited partitions worth offering to the Runtime's demand-driven Fixup
    /// queue: split or merge states and threshold-crossing `Ready` partitions.
    maintenance: Vec<(TreeKey, PartitionKey)>,
    visited_partitions: u32,
    visited_leaf_entries: u64,
    partition_budget_exhausted: bool,
}

impl TraversalOutcome {
    /// Returns the merged candidate pool before global overlap selection.
    #[cfg(test)]
    pub(crate) fn candidates(&self) -> &[LeafCandidate] {
        self.candidates.candidates()
    }

    /// Consumes the outcome and returns the merged candidates.
    #[must_use]
    pub(crate) fn into_candidates(self) -> GlobalCandidatePool {
        self.candidates
    }

    /// Takes the visited partitions worth offering to maintenance — split or
    /// merge states and threshold-crossing `Ready` partitions — leaving an
    /// empty list behind.
    pub(crate) fn take_maintenance(&mut self) -> Vec<(TreeKey, PartitionKey)> {
        std::mem::take(&mut self.maintenance)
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

/// Traverses every requested tree under one consistent snapshot.
///
/// Returns the global candidate pool and the traversal-owned
/// budget accounting. Partition bodies come from the snapshot-validated
/// `cache`: a hit serves the decoded body without backend reads, and a miss
/// scans, validates, and publishes the body from `txn`'s snapshot. The result
/// is a deterministic function of the snapshot, the request, and the budgets,
/// independent of cache warmth.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by tests and callers without observation")
)]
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
    if request.predicate.is_some() && request.tree_predicates.is_some() {
        return Err(Error::invalid_argument());
    }
    if let Some(per_tree) = request.tree_predicates
        && per_tree.len() != request.trees.len()
    {
        return Err(Error::invalid_argument());
    }
    let prefetched_root_header = request.prefetched_root_header.take();
    let kernel = kernel.into();
    kernel.validate_routing(&request.routing)?;
    let manifest = txn.require_manifest()?;
    let query = RaBitQQuery::from_validated(&request.routing, manifest.config().metric());
    let has_predicate = request.predicate.is_some()
        || request
            .tree_predicates
            .is_some_and(|predicates| predicates.iter().any(Option::is_some));
    let filtered_exact = has_predicate && request.routing_mode == RoutingMode::Exact;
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
    if filtered_exact {
        state.frontier.enable_continuation(
            context.request.leaf_beam,
            context.request.trees.len(),
            context.request.budgets.visited_partitions(),
        )?;
        state
            .frontier
            .check_retained(&context, 0, 0, state.candidates.heap_bytes()?, 0)?;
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
        match self.request.tree_predicates {
            Some(per_tree) => per_tree
                .get(tree as usize)
                .and_then(|predicate| predicate.as_ref()),
            None => self.request.predicate,
        }
    }

    /// Builds a tree-specialized context view for `partition.rs::prepare`.
    fn for_tree(&self, tree: u32) -> Self {
        Self {
            input_bytes: self.input_bytes,
            execution: self.execution,
            manifest: self.manifest,
            cache: self.cache,
            kernel: self.kernel,
            query: self.query,
            request: TraversalRequest {
                routing: Arc::clone(&self.request.routing),
                trees: self.request.trees,
                predicate: self.predicate_for_tree(tree),
                tree_predicates: None,
                prefetched_root_header: None,
                budgets: self.request.budgets,
                rerank_capacity: self.request.rerank_capacity,
                leaf_beam: self.request.leaf_beam,
                routing_mode: self.request.routing_mode,
            },
        }
    }
}

/// Coordinates snapshot reads, internal routing and complete leaf scans.
struct Traversal {
    frontier: Frontier,
    partitions: PartitionReader,
    candidates: GlobalCandidatePool,
    visited_leaf_entries: u64,
    prefetched_root_header: Option<PartitionHeader>,
    prefetched_roots: VecDeque<PrefetchedRoot>,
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
        let use_local_graph = matches!(
            context.request.routing_mode,
            RoutingMode::PartitionLocalHnsw { .. }
        );
        while let Some(batch) = self.frontier.next_batch(
            context.request.budgets.visited_partitions() - self.partitions.visited_partitions(),
            use_local_graph,
        )? {
            if self.partitions.visited_partitions() > 0 {
                coop.consume(256, &|| context.execution.checkpoint())
                    .await?;
            } else {
                context.execution.checkpoint()?;
            }
            match batch {
                VisitBatch::Single(entry) => {
                    self.visit_partition(txn, context, entry, coop, on_leaf)
                        .await?
                }
                VisitBatch::Prefetch(entries) => {
                    self.visit_beam(txn, context, &entries, coop, on_leaf)
                        .await?
                }
            }
        }
        Ok(())
    }

    /// Prepares one partition visit, dispatching any per-tree specialized
    /// predicate without cloning the context on the single-predicate fast path.
    async fn prepare_entry<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        entry: FrontierEntry,
        prefetched_metadata: Option<PrefetchedMetadata>,
    ) -> Result<Option<PreparedVisit<'a>>> {
        if context.request.tree_predicates.is_some() {
            let tree_context = context.for_tree(entry.tree);
            self.partitions
                .prepare(
                    txn,
                    &tree_context,
                    &mut self.frontier,
                    entry,
                    prefetched_metadata,
                )
                .await
        } else {
            self.partitions
                .prepare(txn, context, &mut self.frontier, entry, prefetched_metadata)
                .await
        }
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
        let mut loaded: Vec<Option<Arc<CachedBody>>> = load_bodies_lockstep(
            txn,
            context.cache,
            context.manifest,
            std::mem::take(misses),
            &|| context.execution.checkpoint(),
        )
        .await?
        .into_iter()
        .map(Some)
        .collect();
        *miss_bytes = 0;
        for (visit, slot) in wave.drain(..) {
            let body = match slot {
                WaveEntry::Hit(body) => body,
                WaveEntry::Miss(index) => loaded[index]
                    .take()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?,
            };
            self.visit_body(context, &visit, &body, coop, on_leaf)
                .await?;
        }
        Ok(())
    }

    /// Batches a funded prefix without changing its visitation order.
    ///
    /// Non-root entries do not inject root-split targets into the active
    /// frontier. Every fetched Header will therefore be visited unless the
    /// whole operation fails. Level-1 `ReceivingSplit` leaves coalesce their
    /// `(DrainHeader, [DrainSynopsis])` sidecars into one follow-up `batch_get`
    /// per wave. Cache hits resolve immediately without taking miss-batch slots,
    /// while actual cache misses coalesce into lockstep `batch_scan` waves
    /// bounded by `BODY_PREFETCH_BATCH` and `BODY_PREFETCH_MAX_BYTES`.
    async fn visit_beam<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        entries: &[FrontierEntry],
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        let index = context.manifest.logical_index_id();
        let has_synopsis = context.manifest.has_synopsis();
        let mut keys = Vec::with_capacity(entries.len() * 2);
        for &entry in entries {
            let tree_key = &context.request.trees[entry.tree as usize];
            keys.push(LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: entry.partition,
            });
            if has_synopsis && context.predicate_for_tree(entry.tree).is_some() && entry.is_leaf() {
                keys.push(LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: entry.partition,
                });
            }
        }
        let mut values = txn.batch_get(keys).await?.into_iter();
        let mut primary = Vec::with_capacity(entries.len());
        let mut drain_slots = Vec::new();
        let mut drain_keys = Vec::new();
        for (slot, &entry) in entries.iter().enumerate() {
            let header_val = values.next().flatten();
            let needs_synopsis =
                has_synopsis && context.predicate_for_tree(entry.tree).is_some() && entry.is_leaf();
            let synopsis_val = if needs_synopsis {
                Some(values.next().flatten())
            } else {
                None
            };
            if let Some(PersistentValue::PartitionHeader(header)) = &header_val
                && entry.expected_level.map(NonZeroU32::get) == Some(header.level())
                && header.has_drain_sidecar()
            {
                let tree_key = &context.request.trees[entry.tree as usize];
                drain_slots.push((slot, needs_synopsis));
                drain_keys.push(LogicalKey::DrainHeader {
                    index,
                    tree_key: tree_key.clone(),
                    partition: entry.partition,
                });
                if needs_synopsis {
                    drain_keys.push(LogicalKey::DrainSynopsis {
                        index,
                        tree_key: tree_key.clone(),
                        partition: entry.partition,
                    });
                }
            }
            primary.push((header_val, synopsis_val));
        }

        let mut prefetched_drains = if drain_keys.is_empty() {
            None
        } else {
            let mut drain_values = txn.batch_get(drain_keys).await?.into_iter();
            let mut drains = Vec::with_capacity(entries.len());
            drains.resize_with(entries.len(), || None);
            for (slot, needs_synopsis) in drain_slots {
                let drain_header = drain_values.next().flatten();
                let drain_synopsis = if needs_synopsis {
                    Some(drain_values.next().flatten())
                } else {
                    None
                };
                drains[slot] = Some((drain_header, drain_synopsis));
            }
            Some(drains)
        };

        let mut prepared = Vec::with_capacity(entries.len());
        for (slot, (&entry, (header_val, synopsis_val))) in entries.iter().zip(primary).enumerate()
        {
            coop.consume(256, &|| context.execution.checkpoint())
                .await?;
            let header =
                expect_header(header_val)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            let synopsis = match synopsis_val {
                Some(val) => {
                    Some(expect_synopsis(val)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?)
                }
                None => None,
            };
            let drain = match prefetched_drains
                .as_mut()
                .and_then(|drains| drains[slot].take())
            {
                Some((drain_header_val, drain_synopsis_val)) => {
                    let drain_header = expect_drain_header(drain_header_val)?
                        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                    let drain_synopsis = match drain_synopsis_val {
                        Some(val) => Some(
                            expect_synopsis(val)?
                                .ok_or_else(|| Error::new(ErrorKind::Corruption))?,
                        ),
                        None => None,
                    };
                    Some((drain_header, drain_synopsis))
                }
                None => None,
            };
            if let Some(visit) = self
                .prepare_entry(
                    txn,
                    context,
                    entry,
                    Some(PrefetchedMetadata {
                        header,
                        synopsis,
                        drain,
                    }),
                )
                .await?
            {
                prepared.push(visit);
            }
        }

        let lookup_keys: Vec<_> = prepared
            .iter()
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
        let cached_hits = context.cache.lookup_batch(&lookup_keys);

        let dimension = context.manifest.config().dimension();
        let wave_byte_limit = BODY_PREFETCH_MAX_BYTES.min(context.execution.working_byte_limit());
        let mut wave: Vec<(PreparedVisit<'_>, WaveEntry)> = Vec::new();
        let mut misses: Vec<BodyScan> = Vec::new();
        let mut miss_bytes: usize = 0;

        for (visit, cached_body) in prepared.into_iter().zip(cached_hits) {
            if let Some(body) = cached_body {
                if wave.is_empty() {
                    self.visit_body(context, &visit, &body, coop, on_leaf)
                        .await?;
                } else {
                    wave.push((visit, WaveEntry::Hit(body)));
                    if wave.len() >= WAVE_MAX_ENTRIES {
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
                let miss_index = misses.len();
                misses.push(scan);
                miss_bytes = miss_bytes.saturating_add(estimated);
                wave.push((visit, WaveEntry::Miss(miss_index)));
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

    /// Prefetches `Header` (+ speculative `Synopsis` when the tree has a
    /// residual filter) for up to `min(remaining_roots, remaining / 3)` roots
    /// during multi-tree fan-out.
    ///
    /// Because a `DrainingSplit` root consumes at most 3 visits (itself plus
    /// both injected targets) ahead of the next root, every prefetched root is
    /// guaranteed to be funded while preserving exact root and target order.
    async fn take_prefetched_root<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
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
            .is_none_or(|front| front.tree != entry.tree)
        {
            let remaining =
                context.request.budgets.visited_partitions() - self.partitions.visited_partitions();
            let remaining_roots = context
                .request
                .trees
                .len()
                .saturating_sub(entry.tree as usize);
            let batch_len = remaining_roots
                .min((remaining / 3) as usize)
                .min(PARTITION_METADATA_BATCH);
            if batch_len >= 2 {
                let index = context.manifest.logical_index_id();
                let has_synopsis = context.manifest.has_synopsis();
                let root = topology::root_partition();
                let mut keys = Vec::with_capacity(batch_len * 2);
                for offset in 0..batch_len {
                    let tree = entry.tree + offset as u32;
                    let tree_key = &context.request.trees[tree as usize];
                    keys.push(LogicalKey::Header {
                        index,
                        tree_key: tree_key.clone(),
                        partition: root,
                    });
                    if has_synopsis && context.predicate_for_tree(tree).is_some() {
                        keys.push(LogicalKey::Synopsis {
                            index,
                            tree_key: tree_key.clone(),
                            partition: root,
                        });
                    }
                }
                let mut values = txn.batch_get(keys).await?.into_iter();
                for offset in 0..batch_len {
                    let tree = entry.tree + offset as u32;
                    let header = values.next().flatten();
                    let speculative_synopsis =
                        if has_synopsis && context.predicate_for_tree(tree).is_some() {
                            Some(values.next().flatten())
                        } else {
                            None
                        };
                    self.prefetched_roots.push_back(PrefetchedRoot {
                        tree,
                        header,
                        speculative_synopsis,
                    });
                }
            }
        }
        let Some(root) = self
            .prefetched_roots
            .front()
            .is_some_and(|front| front.tree == entry.tree)
            .then(|| self.prefetched_roots.pop_front())
            .flatten()
        else {
            return Ok(None);
        };
        let header =
            expect_header(root.header)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let synopsis = match root.speculative_synopsis {
            Some(val) if header.level() == 1 => {
                Some(expect_synopsis(val)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?)
            }
            Some(_) | None => None,
        };
        Ok(Some(PrefetchedMetadata {
            header,
            synopsis,
            drain: None,
        }))
    }

    /// Loads a single visit when roots, local-HNSW internals, or budget
    /// boundaries prevent non-root beam batching.
    async fn visit_partition<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        entry: FrontierEntry,
        coop: &mut CoopBudget,
        on_leaf: &mut impl FnMut(PartitionKey),
    ) -> Result<()> {
        let prefetched = if entry.is_root() {
            self.take_prefetched_root(txn, context, entry).await?
        } else {
            None
        };
        let Some(visit) = self.prepare_entry(txn, context, entry, prefetched).await? else {
            return Ok(());
        };
        let tree_key = &context.request.trees[entry.tree as usize];
        if requires_persisted_graph(visit.header.level(), visit.header.entry_count())
            && let RoutingMode::PartitionLocalHnsw { ef_search } = context.request.routing_mode
        {
            return self
                .frontier
                .visit_graph(
                    txn,
                    context,
                    &visit,
                    ef_search,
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
            self.frontier
                .visit_internal(
                    context,
                    visit.entry.tree,
                    &visit.header,
                    body,
                    self.candidates.heap_bytes()?,
                    coop,
                )
                .await
        } else {
            self.scan_leaf(context, visit.entry.tree, body, visit.predicate, coop)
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
        // Filtering retains only original ordinals; the pool owns all scoring.
        let eligible = if let Some(predicate) = predicate {
            let columns = leaf.columns();
            let mut ordinals = Vec::new();
            let mut uncharged = 0_usize;
            for ordinal in 0..entry_count {
                if uncharged >= 64 {
                    coop.consume(uncharged * 64, &|| context.execution.checkpoint())
                        .await?;
                    uncharged = 0;
                }
                if predicate.matches_leaf_row(columns, ordinal)? {
                    ordinals.push(ordinal);
                }
                uncharged += 1;
            }
            if uncharged > 0 {
                coop.consume(uncharged * 64, &|| context.execution.checkpoint())
                    .await?;
            }
            Some(ordinals)
        } else {
            None
        };
        if eligible
            .as_ref()
            .map_or(entry_count > 0, |ordinals| !ordinals.is_empty())
        {
            // Count exact eligibility, not admission to the bounded rough pool.
            // A far leaf with matches still satisfies one unit of search effort.
            self.frontier.record_effective_leaf(tree);
        }
        if self.frontier.retains_branches() {
            let count = eligible.as_ref().map_or(entry_count, Vec::len);
            self.frontier.check_retained(
                context,
                0,
                0,
                self.candidates.projected_heap_bytes(count)?,
                0,
            )?;
        }
        self.candidates
            .push_leaf(leaf, context.query, eligible.as_deref(), coop, &|| {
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
            maintenance: self.partitions.into_maintenance(),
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
