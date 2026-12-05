//! Deterministic, bounded best-first traversal across selected Tree Keys.
//!
//! Roots are always admitted. Filtered searches retain branches (and, under
//! `RoutingMode::PartitionLocalHnsw`, fallback parent references) until each
//! Tree Key reaches its effective-leaf beam; unfiltered searches use top-B.
//! Each distinct partition is charged before visiting its complete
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

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use bytes::Bytes;

#[cfg(feature = "benchmark")]
use crate::api::PartitionKey;
#[cfg(test)]
use crate::api::RuntimeConfig;
use crate::api::{Error, ErrorKind, Result, RoutingMode, SearchBudgets, SearchOptions};
use crate::runtime::routing_graph::RoutingExecution;
use crate::storage::backend::ReadOps;
use crate::storage::keys::TreeKey;
use crate::storage::values::{
    DrainHeader, IndexManifest, PartitionHeader, PartitionState, PartitionSynopsis,
    requires_persisted_graph,
};
use crate::storage::{PartitionMetaKey, PartitionMetaKind, ReadLogicalTxn};

use super::CoopBudget;
use super::cache::graph::{GraphBatch, GraphBatchRequest, GraphRead};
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

/// Default leaf-level base beam for unit tests, matching [`RuntimeConfig`].
#[cfg(test)]
pub(crate) const DEFAULT_LEAF_BEAM: u32 = RuntimeConfig::DEFAULT_LEAF_BEAM_SIZE;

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

    fn uses_any_synopsis(self) -> bool {
        match self {
            Self::None => false,
            Self::Shared(predicate) => predicate.uses_synopsis(),
            Self::PerTree(predicates) => predicates
                .iter()
                .flatten()
                .any(CompiledPredicate::uses_synopsis),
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

impl<'a> From<&'a TreePredicates<'_>> for TraversalPredicates<'a> {
    fn from(predicates: &'a TreePredicates<'_>) -> Self {
        match predicates {
            TreePredicates::None => Self::None,
            TreePredicates::Borrowed(predicate) => Self::Shared(predicate),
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

/// One pending entry in a hit-resolved, miss-batched traversal wave.
enum WaveEntry {
    Hit(Arc<CachedBody>),
    Miss,
}

/// Iterator yielding resolved `(item, body)` pairs in exact wave order after a
/// lockstep miss scan completes.
struct LoadedWave<'a, T> {
    entries: std::vec::Drain<'a, (T, WaveEntry)>,
    loaded: std::vec::IntoIter<Arc<CachedBody>>,
}

impl<T> Iterator for LoadedWave<'_, T> {
    type Item = Result<(T, Arc<CachedBody>)>;

    fn next(&mut self) -> Option<Self::Item> {
        let (item, slot) = self.entries.next()?;
        let body = match slot {
            WaveEntry::Hit(body) => Ok(body),
            WaveEntry::Miss => self
                .loaded
                .next()
                .ok_or_else(|| Error::new(ErrorKind::Backend)),
        };
        Some(body.map(|body| (item, body)))
    }
}

/// Accumulated cache hits and batched miss scans awaiting lockstep execution.
struct PendingWave<T> {
    entries: Vec<(T, WaveEntry)>,
    misses: Vec<BodyScan>,
    miss_bytes: usize,
    byte_limit: usize,
}

impl<T> PendingWave<T> {
    fn new(byte_limit: usize) -> Self {
        Self {
            entries: Vec::new(),
            misses: Vec::new(),
            miss_bytes: 0,
            byte_limit,
        }
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn push_hit(&mut self, item: T, body: Arc<CachedBody>) {
        self.entries.push((item, WaveEntry::Hit(body)));
    }

    fn needs_flush_before(&self, estimated_bytes: usize) -> bool {
        !self.misses.is_empty()
            && (self.misses.len() >= BODY_PREFETCH_BATCH
                || self.miss_bytes.saturating_add(estimated_bytes) > self.byte_limit)
    }

    fn push_miss(&mut self, item: T, scan: BodyScan, estimated_bytes: usize) {
        self.misses.push(scan);
        self.miss_bytes = self.miss_bytes.saturating_add(estimated_bytes);
        self.entries.push((item, WaveEntry::Miss));
    }

    fn is_full(&self) -> bool {
        self.misses.len() >= BODY_PREFETCH_BATCH || self.miss_bytes >= self.byte_limit
    }

    async fn load<R: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, R>,
        context: &VisitContext<'_>,
    ) -> Result<Option<LoadedWave<'_, T>>> {
        if self.entries.is_empty() {
            return Ok(None);
        }
        let loaded = load_bodies_lockstep(
            txn,
            context.cache,
            context.manifest,
            std::mem::take(&mut self.misses),
            &|| context.execution.checkpoint(),
        )
        .await?
        .into_iter();
        self.miss_bytes = 0;
        Ok(Some(LoadedWave {
            entries: self.entries.drain(..),
            loaded,
        }))
    }
}

/// Single follow-up sidecar kind needed in wave round #2 for one slot.
#[derive(Clone, Copy)]
enum FollowupKind {
    DrainHeader,
    Synopsis,
}

impl FollowupKind {
    const fn meta_kind(self) -> PartitionMetaKind {
        match self {
            Self::DrainHeader => PartitionMetaKind::DrainHeader,
            Self::Synopsis => PartitionMetaKind::Synopsis,
        }
    }
}

/// Mutually exclusive sidecar progression for one slot across metadata rounds #1 and #2.
enum SidecarState {
    None,
    PrimarySynopsisRequested,
    PrimarySynopsis(Option<Bytes>),
    CachedSynopsis(Arc<PartitionSynopsis>),
    DrainHeader(Option<Bytes>),
    FollowupSynopsis(Option<Bytes>),
}

/// Per-slot state owned by [`fetch_metadata_wave`] across its two KV rounds.
struct MetadataSlot {
    header: Option<Result<PartitionHeader>>,
    sidecar: SidecarState,
}

/// Reusable per-tree queued leaf counts for `EffectiveLeaves` sub-batches,
/// avoiding per-wave `HashMap` allocations while keeping `clear` O(touched).
enum SubBatchLeafCounts {
    Single(u32),
    Multi { counts: Vec<u32>, touched: Vec<u32> },
}

impl SubBatchLeafCounts {
    fn new(single_tree: bool) -> Self {
        if single_tree {
            Self::Single(0)
        } else {
            Self::Multi {
                counts: Vec::new(),
                touched: Vec::new(),
            }
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Single(count) => *count = 0,
            Self::Multi { counts, touched } => {
                for tree in touched.drain(..) {
                    counts[tree as usize] = 0;
                }
            }
        }
    }

    fn get(&self, tree: u32) -> u32 {
        match self {
            Self::Single(count) => *count,
            Self::Multi { counts, .. } => counts.get(tree as usize).copied().unwrap_or(0),
        }
    }

    fn increment(&mut self, tree: u32, tree_count: usize) {
        match self {
            Self::Single(count) => *count = count.saturating_add(1),
            Self::Multi { counts, touched } => {
                if counts.len() < tree_count {
                    counts.resize(tree_count, 0);
                }
                let slot = &mut counts[tree as usize];
                if *slot == 0 {
                    touched.push(tree);
                }
                *slot = slot.saturating_add(1);
            }
        }
    }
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
/// - Non-root leaves (`entry.is_leaf()`) whose predicate references at least
///   one synopsis-tracked field (`CompiledPredicate::uses_synopsis()`) probe
///   `PartitionCache::has_synopsis_batch` before round #1: cold leaves keep
///   `(Header, Synopsis)` adjacent for FDB consecutive-key coalescing, while
///   likely-warm leaves fetch only `Header`. Predicates referencing only
///   `SynopsisConfig::None` fields skip all synopsis cache lookups and KV reads.
/// - Roots (`entry.is_root()`) have unknown level before reading `Header`, so
///   round #1 fetches `Header` only (avoiding speculative `Synopsis` reads on
///   internal roots); filtered level-1 roots whose predicate uses synopses
///   resolve through the same batched round #2 cache lookup and follow-up read
///   as likely-warm leaves.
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
    let fetch_synopses =
        context.manifest.has_synopsis() && context.request.predicates.uses_any_synopsis();

    let mut slots: Vec<MetadataSlot> = (0..entries.len())
        .map(|_| MetadataSlot {
            header: None,
            sidecar: SidecarState::None,
        })
        .collect();
    let mut primary_synopsis_count = 0_usize;
    if fetch_synopses {
        let mut leaf_syn_slots = Vec::new();
        let mut leaf_syn_reqs = Vec::new();
        for (slot_idx, &entry) in entries.iter().enumerate() {
            if entry.is_leaf() && context.uses_synopsis_for_tree(entry.tree) {
                leaf_syn_slots.push(slot_idx);
                leaf_syn_reqs.push((&context.request.trees[entry.tree as usize], entry.partition));
            }
        }
        if !leaf_syn_reqs.is_empty() {
            for (slot_idx, warm) in leaf_syn_slots
                .into_iter()
                .zip(context.cache.has_synopsis_batch(index, &leaf_syn_reqs))
            {
                if !warm {
                    slots[slot_idx].sidecar = SidecarState::PrimarySynopsisRequested;
                    primary_synopsis_count += 1;
                }
            }
        }
    }

    let mut primary_keys = Vec::with_capacity(entries.len() + primary_synopsis_count);
    for (entry, slot) in entries.iter().zip(&mut slots) {
        let tree_key = &context.request.trees[entry.tree as usize];
        if entry.is_root()
            && entry.tree == 0
            && let Some(header) = prefetched_root_header.take()
        {
            slot.header = Some(Ok(header));
        } else {
            primary_keys.push(PartitionMetaKey {
                tree_key,
                partition: entry.partition,
                kind: PartitionMetaKind::Header,
            });
        }
        if matches!(slot.sidecar, SidecarState::PrimarySynopsisRequested) {
            primary_keys.push(PartitionMetaKey {
                tree_key,
                partition: entry.partition,
                kind: PartitionMetaKind::Synopsis,
            });
        }
    }

    let mut raw_values = fetch_meta_keys(txn, &primary_keys).await?.into_iter();
    for slot in &mut slots {
        if slot.header.is_none() {
            slot.header = Some(
                raw_values
                    .next()
                    .flatten()
                    .ok_or_else(|| Error::new(ErrorKind::Corruption))
                    .and_then(PartitionHeader::decode_raw),
            );
        }
        if matches!(slot.sidecar, SidecarState::PrimarySynopsisRequested) {
            slot.sidecar = SidecarState::PrimarySynopsis(raw_values.next().flatten());
        }
    }

    let mut peek_slots = Vec::new();
    let mut peek_reqs = Vec::new();
    let mut followups = Vec::new();
    for (slot_idx, (&entry, slot)) in entries.iter().zip(&slots).enumerate() {
        let Some(Ok(header)) = &slot.header else {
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
                followups.push((slot_idx, FollowupKind::DrainHeader));
            }
        } else if fetch_synopses
            && context.uses_synopsis_for_tree(entry.tree)
            && matches!(slot.sidecar, SidecarState::None)
        {
            peek_slots.push(slot_idx);
            peek_reqs.push((
                &context.request.trees[entry.tree as usize],
                entry.partition,
                header.cache_epoch(),
            ));
        }
    }

    let drain_count = followups.len();
    if !peek_reqs.is_empty() {
        for (slot_idx, result) in peek_slots
            .into_iter()
            .zip(context.cache.peek_synopsis_batch(index, &peek_reqs))
        {
            match result {
                Some(arc) => slots[slot_idx].sidecar = SidecarState::CachedSynopsis(arc),
                None => followups.push((slot_idx, FollowupKind::Synopsis)),
            }
        }
    }

    if !followups.is_empty() {
        if drain_count > 0 && followups.len() > drain_count {
            followups.sort_unstable_by_key(|&(slot_idx, _)| slot_idx);
        }
        let followup_keys: Vec<_> = followups
            .iter()
            .map(|&(slot_idx, kind)| {
                let entry = entries[slot_idx];
                PartitionMetaKey {
                    tree_key: &context.request.trees[entry.tree as usize],
                    partition: entry.partition,
                    kind: kind.meta_kind(),
                }
            })
            .collect();
        for ((slot_idx, kind), raw) in followups
            .into_iter()
            .zip(fetch_meta_keys(txn, &followup_keys).await?)
        {
            slots[slot_idx].sidecar = match kind {
                FollowupKind::DrainHeader => SidecarState::DrainHeader(raw),
                FollowupKind::Synopsis => SidecarState::FollowupSynopsis(raw),
            };
        }
    }

    let mut out = Vec::with_capacity(slots.len());
    for slot in slots {
        let header_res = slot.header.ok_or_else(|| Error::new(ErrorKind::Backend))?;
        let assembled = header_res.and_then(|header| {
            let (synopsis, drain_header) = match slot.sidecar {
                SidecarState::DrainHeader(raw_opt) => {
                    let raw = raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                    (None, Some(DrainHeader::decode_raw(raw)?))
                }
                SidecarState::FollowupSynopsis(raw_opt) => {
                    let raw = raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                    (Some(PrefetchedSynopsis::Raw(raw)), None)
                }
                SidecarState::CachedSynopsis(arc) if !header.has_drain_sidecar() => {
                    (Some(PrefetchedSynopsis::Cached(arc)), None)
                }
                SidecarState::PrimarySynopsis(raw_opt)
                    if !header.has_drain_sidecar() && header.level() == 1 =>
                {
                    let raw = raw_opt.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                    (Some(PrefetchedSynopsis::Raw(raw)), None)
                }
                SidecarState::None
                | SidecarState::PrimarySynopsisRequested
                | SidecarState::CachedSynopsis(_)
                | SidecarState::PrimarySynopsis(_) => (None, None),
            };
            Ok(PrefetchedMetadata {
                header,
                synopsis,
                drain_header,
            })
        });
        out.push(assembled);
    }
    Ok(out)
}

/// One bounded traversal request over the enumerated trees of one snapshot.
///
/// `routing` is the validated, metric-preprocessed, rotated query vector.
/// `trees` are the materialized eligible trees in canonical Tree Key order.
/// `budgets` bound visited partitions, while `rerank_capacity` bounds the
/// global candidate pool. All entries in an admitted leaf are
/// considered; their count is observational. `leaf_beam` is
/// the leaf-level base beam.
pub(crate) struct TraversalRequest<'a> {
    routing: &'a [f32],
    trees: &'a [TreeKey],
    predicates: TraversalPredicates<'a>,
    prefetched_root_header: Option<PartitionHeader>,
    budgets: SearchBudgets,
    rerank_capacity: usize,
    leaf_beam: u32,
    routing_mode: RoutingMode,
    ef_search: usize,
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
    pub(crate) const fn with_routing_mode(mut self, mode: RoutingMode) -> Self {
        self.routing_mode = mode;
        self
    }

    /// Sets the positive HNSW exploration width used under
    /// [`RoutingMode::PartitionLocalHnsw`].
    pub(crate) fn with_ef_search(mut self, ef_search: usize) -> Result<Self> {
        if ef_search == 0 {
            return Err(Error::invalid_argument());
        }
        self.ef_search = ef_search;
        Ok(self)
    }

    /// Creates one traversal request, rejecting a zero beam.
    pub(crate) fn new(
        routing: &'a [f32],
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
            routing_mode: RoutingMode::Exact,
            ef_search: SearchOptions::DEFAULT_EF_SEARCH,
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
#[cfg(feature = "benchmark")]
type LeafObserver<'a> = Option<&'a mut (dyn FnMut(PartitionKey) + Send)>;

#[cfg(not(feature = "benchmark"))]
type LeafObserver<'a> = std::marker::PhantomData<&'a ()>;

fn empty_leaf_observer<'a>() -> LeafObserver<'a> {
    #[cfg(feature = "benchmark")]
    {
        None
    }
    #[cfg(not(feature = "benchmark"))]
    {
        std::marker::PhantomData
    }
}

/// Traverses every requested tree under one consistent snapshot.
pub(crate) async fn traverse<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    kernel: impl Into<MetricKernel>,
    request: TraversalRequest<'_>,
    execution: &RoutingExecution<'_>,
    coop: &mut CoopBudget,
) -> Result<TraversalOutcome> {
    traverse_inner(
        txn,
        cache,
        kernel,
        request,
        execution,
        coop,
        empty_leaf_observer(),
    )
    .await
}

/// Traverses every requested tree under one consistent snapshot, notifying
/// `on_leaf` after each admitted Leaf Partition is scanned.
#[cfg(feature = "benchmark")]
pub(crate) async fn traverse_with_leaf_observer<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    kernel: impl Into<MetricKernel>,
    request: TraversalRequest<'_>,
    execution: &RoutingExecution<'_>,
    coop: &mut CoopBudget,
    on_leaf: &mut (dyn FnMut(PartitionKey) + Send),
) -> Result<TraversalOutcome> {
    traverse_inner(txn, cache, kernel, request, execution, coop, Some(on_leaf)).await
}

async fn traverse_inner<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    kernel: impl Into<MetricKernel>,
    mut request: TraversalRequest<'_>,
    execution: &RoutingExecution<'_>,
    coop: &mut CoopBudget,
    on_leaf: LeafObserver<'_>,
) -> Result<TraversalOutcome> {
    if let TraversalPredicates::PerTree(per_tree) = request.predicates
        && per_tree.len() != request.trees.len()
    {
        return Err(Error::invalid_argument());
    }
    let prefetched_root_header = request.prefetched_root_header.take();
    let kernel = kernel.into();
    debug_assert!(kernel.validate_routing(request.routing).is_ok());
    let manifest = txn.require_manifest()?;
    let query = RaBitQQuery::from_validated(request.routing, manifest.config().metric());
    // Continuation (`EffectiveLeaves`) is strictly orthogonal to `RoutingMode`:
    // unfiltered searches use top-B, filtered searches use `EffectiveLeaves`
    // (with lazy per-parent Exact fallback when routing via HNSW).
    let enable_continuation = request.predicates.has_any();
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
    state._on_leaf = on_leaf;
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
    request: TraversalRequest<'a>,
}

impl<'a> VisitContext<'a> {
    /// Returns the residual predicate active for `tree`, if any.
    fn predicate_for_tree(&self, tree: u32) -> Option<&'a CompiledPredicate> {
        self.request.predicates.for_tree(tree)
    }

    /// Returns whether `tree` has a residual predicate that can prune via
    /// persisted `PartitionSynopsis` metadata.
    fn uses_synopsis_for_tree(&self, tree: u32) -> bool {
        self.manifest.has_synopsis()
            && self
                .predicate_for_tree(tree)
                .is_some_and(CompiledPredicate::uses_synopsis)
    }
}

/// Coordinates snapshot reads, internal routing, and complete leaf scans.
struct Traversal<'obs> {
    frontier: Frontier,
    partitions: PartitionReader,
    candidates: GlobalCandidatePool,
    visited_leaf_entries: u64,
    prefetched_root_header: Option<PartitionHeader>,
    prefetched_roots: VecDeque<(u32, Result<PrefetchedMetadata>)>,
    eligible_scratch: Vec<usize>,
    sub_batch_counts: SubBatchLeafCounts,
    _on_leaf: LeafObserver<'obs>,
}

impl Traversal<'_> {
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
            sub_batch_counts: SubBatchLeafCounts::new(trees.len() <= 1),
            _on_leaf: empty_leaf_observer(),
        })
    }

    fn remaining_partition_budget(&self, context: &VisitContext<'_>) -> u32 {
        context
            .request
            .budgets
            .visited_partitions()
            .saturating_sub(self.partitions.visited_partitions())
    }

    /// Advances funded work until the forest drains or the partition budget stops it.
    async fn run<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        loop {
            let remaining = self.remaining_partition_budget(context);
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
                    self.visit_roots(txn, context, &[entry], coop).await?;
                }
                VisitBatch::Single(entry) => {
                    self.visit_beam(txn, context, &[entry], false, coop).await?;
                }
                VisitBatch::RootBatch(entries) => {
                    self.visit_roots(txn, context, &entries, coop).await?;
                }
                VisitBatch::Prefetch {
                    entries,
                    allow_early_stop,
                } => {
                    self.visit_beam(txn, context, &entries, allow_early_stop, coop)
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
        let Some(loaded) = wave.load(txn, context).await? else {
            return Ok(());
        };
        for item in loaded {
            let (parent, body) = item?;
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
        let mut wave = PendingWave::new(wave_byte_limit);

        for (parent, hit) in parents.into_iter().zip(cached) {
            context.execution.checkpoint()?;
            if let Some(body) = hit {
                if wave.is_empty() {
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
                    wave.push_hit(parent, body);
                }
            } else {
                let request = BodyRequest {
                    tree_key: &context.request.trees[parent.entry.tree as usize],
                    partition: parent.entry.partition,
                    header: &parent.header,
                };
                let scan = BodyScan::new(context.manifest, &request, PartitionKind::Internal)?;
                let estimated = estimated_body_bytes(&parent.header, dimension);
                if wave.needs_flush_before(estimated) {
                    self.flush_fallback_wave(txn, context, &mut wave, remaining, coop)
                        .await?;
                }
                wave.push_miss(parent, scan, estimated);
                if wave.is_full() {
                    self.flush_fallback_wave(txn, context, &mut wave, remaining, coop)
                        .await?;
                }
            }
        }
        self.flush_fallback_wave(txn, context, &mut wave, remaining, coop)
            .await
    }

    /// Routes a graph-enabled internal partition through `RoutingExecution` so
    /// working-memory admission, inline/blocking dispatch, and cache lookup
    /// accounting stay single-path even when `beam >= n`.
    async fn visit_graph_partition<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        visit: &PreparedVisit<'_>,
        prefetched: Option<GraphRead>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let remaining = self.remaining_partition_budget(context);
        self.frontier
            .visit_graph(
                txn,
                context,
                visit,
                prefetched,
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
    ) -> Result<()> {
        let Some(loaded) = wave.load(txn, context).await? else {
            return Ok(());
        };
        for item in loaded {
            let (visit, body) = item?;
            self.visit_body(context, &visit, &body, coop).await?;
        }
        Ok(())
    }

    /// Executes a batch of metadata-validated visits through batched
    /// `PartitionCache` lookups, coalescing non-graph misses into lockstep
    /// `batch_scan` waves and multi-parent (`>= 2`) local-graph waves through
    /// [`GraphBatch`] while preserving exact deterministic frontier order.
    async fn execute_prepared_wave<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        prepared: Vec<PreparedVisit<'a>>,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        if prepared.is_empty() {
            return Ok(());
        }
        let index = context.manifest.logical_index_id();
        let use_hnsw = context.request.routing_mode == RoutingMode::PartitionLocalHnsw;
        let is_graph_routed = |visit: &PreparedVisit<'_>| {
            use_hnsw && requires_persisted_graph(visit.header.level(), visit.header.entry_count())
        };
        let graph_count = if use_hnsw {
            prepared
                .iter()
                .filter(|visit| is_graph_routed(visit))
                .count()
        } else {
            0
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

        // Multi-parent (`>= 2`) graph waves probe cache once, batch cold
        // `GraphDescriptor` reads, and pipeline cold `(ChildEntry, GraphChunk)`
        // scans within `routing_working_bytes` & `BODY_PREFETCH_MAX_BYTES`;
        // 1-parent waves stay on the lean single-parent fast path.
        let mut graph_positions = Vec::new();
        let mut graph_headers = Vec::new();
        let mut graph_batch = if graph_count >= 2 {
            let mut requests = Vec::with_capacity(graph_count);
            graph_positions.reserve_exact(graph_count);
            graph_headers.reserve_exact(graph_count);
            for (pos, visit) in prepared.iter().enumerate() {
                if is_graph_routed(visit) {
                    graph_positions.push(pos);
                    graph_headers.push(visit.header);
                    requests.push(GraphBatchRequest {
                        tree_key: &context.request.trees[visit.entry.tree as usize],
                        partition: visit.entry.partition,
                        header: visit.header,
                    });
                }
            }
            let base_retained = self
                .frontier
                .base_retained_bytes(context, self.candidates.heap_bytes()?)?;
            let check = || context.execution.checkpoint();
            Some(
                GraphBatch::prepare(
                    txn,
                    context.cache,
                    context.manifest,
                    &requests,
                    context.execution.working_byte_limit(),
                    base_retained,
                    &check,
                )
                .await?,
            )
        } else {
            None
        };
        let mut graph_slot = 0_usize;

        let dimension = context.manifest.config().dimension();
        let wave_byte_limit = BODY_PREFETCH_MAX_BYTES.min(context.execution.working_byte_limit());
        let mut wave = PendingWave::new(wave_byte_limit);

        for visit in prepared {
            if is_graph_routed(&visit) {
                self.flush_wave(txn, context, &mut wave, coop).await?;
                let prefetched = if let Some(batch) = &mut graph_batch {
                    let mut span = 1_usize;
                    while graph_slot + span < graph_positions.len()
                        && graph_positions[graph_slot + span]
                            == graph_positions[graph_slot + span - 1] + 1
                    {
                        span += 1;
                    }
                    let remaining = self.remaining_partition_budget(context);
                    let candidate_bytes = self.candidates.heap_bytes()?;
                    let check = || context.execution.checkpoint();
                    let read = batch
                        .next_read(
                            txn,
                            context.execution.working_byte_limit(),
                            self.frontier.workspace_allocated_bytes(),
                            span,
                            |slot_idx| {
                                self.frontier.graph_subwave_retained_bytes(
                                    context,
                                    &graph_headers[graph_slot..=slot_idx],
                                    remaining,
                                    candidate_bytes,
                                )
                            },
                            &check,
                        )
                        .await?;
                    graph_slot += 1;
                    Some(read)
                } else {
                    None
                };
                self.visit_graph_partition(txn, context, &visit, prefetched, coop)
                    .await?;
                continue;
            }

            if let Some(body) = cached_hits.next().flatten() {
                if wave.is_empty() {
                    self.visit_body(context, &visit, &body, coop).await?;
                } else {
                    wave.push_hit(visit, body);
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
                if wave.needs_flush_before(estimated) {
                    self.flush_wave(txn, context, &mut wave, coop).await?;
                }
                wave.push_miss(visit, scan, estimated);
                if wave.is_full() {
                    self.flush_wave(txn, context, &mut wave, coop).await?;
                }
            }
        }
        self.flush_wave(txn, context, &mut wave, coop).await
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
        let tree_count = context.request.trees.len();
        while metadata.peek().is_some() {
            let mut prepared = Vec::new();
            self.sub_batch_counts.clear();
            while let Some(&(slot, _)) = metadata.peek() {
                let entry = entries[slot];
                if allow_early_stop && self.frontier.is_tree_satisfied(entry.tree) {
                    let _ = metadata.next();
                    continue;
                }
                if allow_early_stop
                    && entry.is_leaf()
                    && self.sub_batch_counts.get(entry.tree)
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
                        self.sub_batch_counts.increment(entry.tree, tree_count);
                    }
                    prepared.push(visit);
                }
            }
            flush_synopses(context.cache, &mut synopses_to_install);
            if !prepared.is_empty() {
                self.execute_prepared_wave(txn, context, prepared, coop)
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
    ) -> Result<()> {
        let already_prefetched = entries
            .iter()
            .zip(self.prefetched_roots.iter())
            .take_while(|(entry, (tree, _))| entry.tree == *tree)
            .count();
        let to_fetch = &entries[already_prefetched..];
        debug_assert!(to_fetch.is_empty() || already_prefetched == self.prefetched_roots.len());
        let mut fetched = if to_fetch.is_empty() {
            Vec::new().into_iter()
        } else {
            let prefetched_header = (to_fetch[0].tree == 0)
                .then(|| self.prefetched_root_header.take())
                .flatten();
            fetch_metadata_wave(txn, context, to_fetch, prefetched_header)
                .await?
                .into_iter()
        };

        let mut prepared = Vec::with_capacity(entries.len());
        let mut synopses_to_install = Vec::new();
        for (idx, &entry) in entries.iter().enumerate() {
            if idx > 0 {
                coop.consume(256, &|| context.execution.checkpoint())
                    .await?;
            }
            let prefetched = if idx < already_prefetched {
                self.prefetched_roots
                    .pop_front()
                    .filter(|(tree, _)| *tree == entry.tree)
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?
                    .1?
            } else {
                fetched
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))??
            };
            let is_draining = prefetched.header.state() == PartitionState::DrainingSplit;
            if is_draining && idx + 1 < entries.len() {
                // Requeue trailing roots BEFORE `prepare` injects this root's
                // split targets so targets sit strictly ahead of later trees,
                // and retain any unconsumed newly fetched metadata.
                self.frontier.requeue_roots(&entries[idx + 1..]);
                let fetched_start = (idx + 1).max(already_prefetched);
                for (trailing, meta) in entries[fetched_start..].iter().zip(&mut fetched) {
                    self.prefetched_roots.push_back((trailing.tree, meta));
                }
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
        self.execute_prepared_wave(txn, context, prepared, coop)
            .await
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
            predicate.validate_leaf_columns(columns)?;
            self.eligible_scratch.clear();
            let mut start = 0_usize;
            while start < entry_count {
                let len = (entry_count - start).min(64);
                let mut mask = predicate.eval_chunk_mask(columns, start, len);
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    self.eligible_scratch.push(start + bit);
                }
                coop.consume(len * 64, &|| context.execution.checkpoint())
                    .await?;
                start += len;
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
            && self.candidates.len() < context.request.rerank_capacity
        {
            self.frontier.check_retained(
                context,
                0,
                0,
                self.candidates.projected_heap_bytes(eligible_count)?,
            )?;
        }
        let eligible = (eligible_count < entry_count).then_some(self.eligible_scratch.as_slice());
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
    use super::{DEFAULT_LEAF_BEAM, SearchBudgets, TraversalRequest};

    #[test]
    fn request_rejects_zero_beam() {
        assert_eq!(DEFAULT_LEAF_BEAM, 384);
        let budgets = SearchBudgets::new(1_024, 8).expect("valid budgets");
        assert!(TraversalRequest::new(&[0.0, 0.0], &[], None, budgets, 0).is_err());
        assert!(
            TraversalRequest::new(&[0.0, 0.0], &[], None, budgets, 1)
                .expect("valid request")
                .with_rerank_capacity(0)
                .is_err()
        );
    }
}

#[cfg(test)]
mod tests;
