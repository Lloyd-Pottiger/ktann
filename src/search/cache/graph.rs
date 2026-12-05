//! Snapshot-bound internal graph bodies for local HNSW routing and shared SoA projections.

use super::*;
use crate::search::local_hnsw::{
    GraphMemoryModel, Parameters, Stats, Workspace,
    body::InternalGraphBody,
    persistence::{
        ChunkAssembler, GraphSource, VerifiedGraphPayload, validate_descriptor_envelope,
    },
};
use crate::search::numeric::MetricKernel;
use crate::storage::keys::{LogicalKey, parse_raw_graph_chunk_key};
use crate::storage::values::{
    GraphChunk, GraphDescriptor, PersistentValue, requires_persisted_graph,
};

/// Query-owned reusable `ef`-sized HNSW scratch and mapped candidate buffer
/// shared across internal graph visits.
///
/// Owned exclusively by one traversal (or grouped write descent) and moved
/// across blocking execution boundaries without locks; reallocated only when a
/// subsequent parent needs a larger node bitset, wider candidate output, or a
/// tighter memory ceiling.
#[derive(Default)]
pub(crate) struct QueryWorkspace {
    inner: Option<Workspace>,
    candidates: Vec<(PartitionKey, f64)>,
}

impl QueryWorkspace {
    /// Returns exact accounted heap and struct bytes currently held by this
    /// reusable workspace (HNSW scratch plus retained candidate buffer).
    #[must_use]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.inner_bytes()
            .saturating_add(self.candidates_allocated_bytes())
    }

    /// Returns the mapped `(PartitionKey, f64)` candidates populated by the
    /// most recent graph routing call.
    #[must_use]
    pub(crate) fn candidates(&self) -> &[(PartitionKey, f64)] {
        &self.candidates
    }

    /// Raw allocation identity of the reusable candidate buffer for
    /// zero-reallocation reuse assertions.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn candidates_ptr(&self) -> usize {
        self.candidates.as_ptr() as usize
    }

    #[inline]
    fn inner_bytes(&self) -> usize {
        self.inner.as_ref().map_or(0, Workspace::allocated_bytes)
    }

    #[inline]
    fn candidates_allocated_bytes(&self) -> usize {
        self.candidates
            .capacity()
            .saturating_mul(size_of::<(PartitionKey, f64)>())
    }

    /// Releases an oversized retained candidate buffer if retaining it alongside
    /// `inner` would exceed `available`, returning `(cand_needed, cand_budget)`.
    fn prepare_candidates_budget(
        &mut self,
        output_cap: usize,
        available: usize,
    ) -> Result<(usize, usize)> {
        self.candidates.clear();
        let cand_needed = output_cap
            .checked_mul(size_of::<(PartitionKey, f64)>())
            .ok_or_else(limit)?;
        if cand_needed > available {
            return Err(limit());
        }
        if self.candidates.capacity() > output_cap
            && self
                .inner_bytes()
                .saturating_add(self.candidates_allocated_bytes())
                > available
        {
            self.candidates = Vec::new();
        }
        let cand_budget = self.candidates_allocated_bytes().max(cand_needed);
        Ok((cand_needed, cand_budget))
    }

    /// Prepares the reusable candidate buffer for an exhaustive `beam >= n`
    /// scan within `available` bytes without allocating an HNSW [`Workspace`],
    /// dropping oversized retained buffers if needed to stay within `available`.
    fn prepare_exhaustive(
        &mut self,
        n: usize,
        available: usize,
    ) -> Result<&mut Vec<(PartitionKey, f64)>> {
        let (_, cand_budget) = self.prepare_candidates_budget(n, available)?;
        if self.inner_bytes().saturating_add(cand_budget) > available {
            self.inner = None;
        }
        Ok(&mut self.candidates)
    }

    /// Prepares both the HNSW [`Workspace`] for `(n, ef)` and the reusable
    /// candidate buffer for `output_cap` results within `available` bytes,
    /// releasing oversized buffers only when retaining them exceeds `available`.
    fn prepare_hnsw(
        &mut self,
        n: usize,
        ef: usize,
        output_cap: usize,
        available: usize,
    ) -> Result<(&mut Workspace, &mut Vec<(PartitionKey, f64)>)> {
        let (cand_needed, cand_budget) = self.prepare_candidates_budget(output_cap, available)?;
        let ws_available = available.checked_sub(cand_budget).ok_or_else(limit)?;
        let Self { inner, candidates } = self;
        match ensure_inner_slot(inner, n, ef, ws_available) {
            Ok(()) => {}
            Err(err)
                if err.kind() == ErrorKind::LimitExceeded && candidates.capacity() > output_cap =>
            {
                *candidates = Vec::new();
                ensure_inner_slot(inner, n, ef, available - cand_needed)?;
            }
            Err(err) => return Err(err),
        }
        let Some(ws) = inner.as_mut() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        Ok((ws, candidates))
    }
}

/// Prepares `slot` in place (or allocates fresh) for `(n, ef)` within `available` bytes.
fn ensure_inner_slot(
    slot: &mut Option<Workspace>,
    n: usize,
    ef: usize,
    available: usize,
) -> Result<()> {
    match slot.as_mut() {
        Some(ws) => ws.prepare(n, ef, available),
        None => {
            let ws = Workspace::new(n, ef)?;
            if ws.allocated_bytes() > available {
                return Err(limit());
            }
            *slot = Some(ws);
            Ok(())
        }
    }
}

/// An admitted complete snapshot read, ready for CPU restoration outside the executor.
pub(crate) enum GraphRead {
    Cached(RoutingGraph),
    Load(Box<GraphLoad>),
}

/// Complete unpublished input. Dropping an interrupted load publishes nothing.
pub(crate) struct GraphLoad {
    key: CacheKey,
    header: PartitionHeader,
    parameters: Parameters,
    kernel: MetricKernel,
    children: Arc<InternalBody>,
    body_bytes: u64,
    descriptor: GraphDescriptor,
    encoded: VerifiedGraphPayload,
    working_bytes: usize,
    restore_phase_bytes: usize,
}

/// One parent's graph held by a query. It is charged even after cache eviction.
/// Consume it before loading another parent; other query-owned state is reserved
/// by the caller through `retained_bytes`, including candidate and identity sets.
pub(crate) struct RoutingGraph {
    body: Arc<CachedBody>,
    working_bytes: usize,
}

impl RoutingGraph {
    /// Complete SoA children, including those the local algorithm will not select.
    pub(crate) fn children(&self) -> &InternalBody {
        self.partition().body()
    }

    /// Configured HNSW upper-layer connectivity `M`.
    pub(crate) fn connectivity(&self) -> usize {
        self.partition().graph().connectivity()
    }

    fn partition(&self) -> &InternalGraphBody {
        let BodyEntries::InternalGraph(partition) = &self.body.entries else {
            unreachable!("validated internal graph body")
        };
        partition
    }

    fn available_workspace_bytes(&self) -> Result<usize> {
        let body_bytes = usize::try_from(self.body.bytes).map_err(|_| limit())?;
        self.working_bytes.checked_sub(body_bytes).ok_or_else(limit)
    }

    /// Pure-Rust CSR query work; reuses `workspace` (both HNSW scratch and the
    /// mapped `(PartitionKey, f64)` candidate buffer) across internal visits,
    /// short-circuits `beam >= entries.len()` without allocating HNSW scratch,
    /// and writes results into `workspace.candidates()`.
    pub(crate) fn search_with_workspace(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        workspace: &mut QueryWorkspace,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Stats> {
        check()?;
        let entries = self.children();
        let n = entries.len();
        #[cfg(feature = "benchmark")]
        ::metrics::histogram!("ktann.routing.search_effective_ef")
            .record(ef.max(beam).min(n) as f64);
        let graph = self.partition();
        let available = self.available_workspace_bytes()?;
        if beam >= n {
            let candidates = workspace.prepare_exhaustive(n, available)?;
            return graph.search_exhaustive_into(query, beam, ef, candidates, check);
        }
        let effective_ef = ef.max(beam).min(n).max(1);
        let (scratch, candidates) = workspace.prepare_hnsw(n, effective_ef, beam, available)?;
        graph.search_into(query, beam, ef, scratch, candidates, check)
    }

    /// Convenience search with a fresh workspace for isolated graph unit tests.
    #[cfg(test)]
    pub(crate) fn search(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<(Vec<(PartitionKey, f64)>, Stats)> {
        let mut workspace = QueryWorkspace::default();
        let stats = self.search_with_workspace(query, beam, ef, &mut workspace, check)?;
        Ok((workspace.candidates, stats))
    }

    /// Foreground write routing using caller-owned [`QueryWorkspace`], writing
    /// mapped `(PartitionKey, f64)` candidates directly into
    /// `workspace.candidates()` without per-parent `Vec` allocations.
    pub(crate) fn write_search_with_workspace(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        workspace: &mut QueryWorkspace,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Stats> {
        let n = self.children().len();
        let effective_ef = ef.max(beam).min(n).max(1);
        let available = self.available_workspace_bytes()?;
        let (scratch, candidates) =
            workspace.prepare_hnsw(n, effective_ef, beam.min(n), available)?;
        self.partition()
            .write_search_into(query, beam, ef, scratch, candidates, check)
    }
}

impl GraphLoad {
    /// Working-memory headroom remaining during [`Self::restore_uninstalled`]
    /// beyond the conservative cold-restore phase footprint.
    ///
    /// Callers retaining a [`QueryWorkspace`] across cold restoration must drop
    /// it whenever `workspace.allocated_bytes() > self.restore_headroom_bytes()`
    /// so peak memory during restoration never exceeds `routing_working_bytes`.
    #[must_use]
    pub(crate) const fn restore_headroom_bytes(&self) -> usize {
        self.working_bytes.saturating_sub(self.restore_phase_bytes)
    }

    /// Restores and validates the graph off the async executor without touching
    /// `PartitionCache`, returning the key and body for post-compute installation.
    pub(crate) fn restore_uninstalled(
        self: Box<Self>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(CacheKey, Arc<CachedBody>, RoutingGraph)> {
        check()?;
        let GraphLoad {
            key,
            header,
            parameters,
            kernel,
            children,
            body_bytes,
            descriptor,
            encoded,
            working_bytes,
            restore_phase_bytes: _,
        } = *self;
        let started = std::time::Instant::now();
        #[cfg(feature = "benchmark")]
        let encoded_bytes = descriptor.bytes;
        let graph = InternalGraphBody::restore_from_bytes(
            children,
            kernel,
            GraphSource {
                index: key.index,
                tree: &key.tree_key,
                parent: key.partition,
                header,
                parameters,
            },
            descriptor,
            &encoded,
            check,
        )?;
        drop(encoded);
        let bytes = body_bytes
            .checked_add(graph.additional_bytes() as u64)
            .ok_or_else(limit)?;
        metrics::routing_graph_restored(started.elapsed());
        #[cfg(feature = "benchmark")]
        {
            ::metrics::counter!("ktann.routing.graph_encoded_bytes").increment(encoded_bytes);
            ::metrics::counter!("ktann.routing.graph_decoded_bytes").increment(bytes);
        }
        let body = Arc::new(CachedBody {
            epoch: header.cache_epoch(),
            bytes,
            entries: BodyEntries::InternalGraph(Box::new(graph)),
        });
        check()?;
        let routing = RoutingGraph {
            body: Arc::clone(&body),
            working_bytes,
        };
        Ok((key, body, routing))
    }

    /// Finishes validation and only then installs the complete body. This consumes
    /// the encoded buffer; no encoding buffer survives in a cache entry.
    #[cfg(test)]
    pub(crate) fn restore(
        self: Box<Self>,
        cache: &PartitionCache,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<RoutingGraph> {
        let (key, body, routing) = self.restore_uninstalled(check)?;
        check()?;
        cache.install(key, body);
        Ok(routing)
    }
}

/// Incremental `ChildEntry` scan state shared by single-graph and batched
/// multi-graph cold loaders.
struct ChildScanState {
    range: LogicalRange,
    cursor: Option<LogicalScanCursor>,
    done: bool,
    builder: InternalBodyBuilder,
}

/// Source of SoA child projections during a cold graph scan: either a cached
/// same-epoch `InternalBody` reused with zero copy, or an active raw scan.
enum ChildSource {
    Cached(Arc<InternalBody>),
    Scanning(Box<ChildScanState>),
}

/// Per-partition lockstep raw scan state for `(ChildEntry, GraphChunk)` ranges.
struct GraphScanState {
    expected_children: usize,
    children: ChildSource,
    chunk_range: LogicalRange,
    chunk_cursor: Option<LogicalScanCursor>,
    chunk_done: bool,
}

impl GraphScanState {
    fn new(
        manifest: &IndexManifest,
        tree: &TreeKey,
        parent: PartitionKey,
        expected_children: usize,
        cached_children: Option<Arc<InternalBody>>,
    ) -> Result<Self> {
        let children = match cached_children {
            Some(cached) => ChildSource::Cached(cached),
            None => ChildSource::Scanning(Box::new(ChildScanState {
                range: LogicalRange::child_entries(manifest, tree, parent)?,
                cursor: None,
                done: false,
                builder: InternalBodyBuilder::try_with_exact_capacity(
                    manifest.config().dimension(),
                    expected_children,
                )?,
            })),
        };
        Ok(Self {
            expected_children,
            children,
            chunk_range: LogicalRange::graph_chunks(manifest, tree, parent)?,
            chunk_cursor: None,
            chunk_done: false,
        })
    }

    fn leg(&self, is_chunk: bool) -> Result<(&LogicalRange, Option<&LogicalScanCursor>)> {
        if is_chunk {
            return Ok((&self.chunk_range, self.chunk_cursor.as_ref()));
        }
        let ChildSource::Scanning(scan) = &self.children else {
            return Err(Error::new(ErrorKind::Backend));
        };
        Ok((&scan.range, scan.cursor.as_ref()))
    }

    fn finish_children(self) -> Result<Arc<InternalBody>> {
        match self.children {
            ChildSource::Cached(cached) => Ok(cached),
            ChildSource::Scanning(scan) => {
                Ok(Arc::new(scan.builder.finish(self.expected_children)?))
            }
        }
    }
}

/// Unified lockstep `(ChildEntry, GraphChunk)` raw range scanner shared by
/// single-graph reads, maintenance transitions, and multi-parent cold batches.
async fn scan_graph_states_lockstep<T: LogicalReader, C: Fn() -> Result<()> + ?Sized>(
    txn: &mut T,
    manifest: &IndexManifest,
    states: &mut [GraphScanState],
    limits: ScanLimits,
    check: &C,
    mut on_chunk: impl FnMut(usize, u32, GraphChunk) -> Result<()>,
) -> Result<()> {
    let codec = ValueCodec::for_index(manifest);
    let mut active: Vec<(usize, bool)> = Vec::with_capacity(states.len() * 2);
    loop {
        active.clear();
        for (idx, state) in states.iter().enumerate() {
            if let ChildSource::Scanning(scan) = &state.children
                && !scan.done
            {
                active.push((idx, false));
            }
            if !state.chunk_done {
                active.push((idx, true));
            }
        }
        if active.is_empty() {
            return Ok(());
        }
        check()?;
        let (pages, resolved_immediately) = match active.as_slice() {
            &[(idx, is_chunk)] => {
                let (range, cursor) = states[idx].leg(is_chunk)?;
                let (page, ready) =
                    await_observing_readiness(txn.scan_raw_validated(range, cursor, limits)).await;
                (vec![page?], ready)
            }
            many => {
                let mut legs = Vec::with_capacity(many.len());
                for &(idx, is_chunk) in many {
                    legs.push(states[idx].leg(is_chunk)?);
                }
                let (pages, ready) =
                    await_observing_readiness(txn.batch_scan_raw_validated(&legs, limits)).await;
                (pages?, ready)
            }
        };
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        let mut any_remaining = false;
        for (&(idx, is_chunk), (items, next)) in active.iter().zip(pages) {
            let has_more = next.is_some();
            any_remaining |= has_more;
            let state = &mut states[idx];
            if is_chunk {
                let prefix = state.chunk_range.prefix();
                for (raw_key, raw_value) in items {
                    let ordinal = parse_raw_graph_chunk_key(prefix, &raw_key)?;
                    on_chunk(idx, ordinal, GraphChunk::decode_raw(raw_value)?)?;
                }
                state.chunk_cursor = next;
                state.chunk_done = !has_more;
            } else if let ChildSource::Scanning(scan) = &mut state.children {
                scan.builder.push_raw_page(
                    scan.range.prefix(),
                    codec,
                    state.expected_children,
                    items,
                )?;
                scan.cursor = next;
                scan.done = !has_more;
            }
        }
        if resolved_immediately && any_remaining {
            check()?;
            tokio::task::yield_now().await;
            check()?;
        }
    }
}

/// Scans an internal partition's `ChildEntry` range (unless `cached_children`
/// is already supplied) and `GraphChunk` range in lockstep via
/// `batch_scan_raw_validated`, streaming each decoded `(ordinal, GraphChunk)`
/// into `on_chunk` without allocating `LogicalKey` or `PersistentValue` wrappers.
#[expect(
    clippy::too_many_arguments,
    reason = "shared raw child+chunk lockstep scanner binds transaction, manifest, partition identity, optional cached body, limits, control check, and chunk sink"
)]
pub(crate) async fn scan_internal_and_graph_chunks<
    T: LogicalReader,
    C: Fn() -> Result<()> + ?Sized,
>(
    txn: &mut T,
    manifest: &IndexManifest,
    tree: &TreeKey,
    parent: PartitionKey,
    expected_children: usize,
    cached_children: Option<Arc<InternalBody>>,
    limits: ScanLimits,
    check: &C,
    mut on_chunk: impl FnMut(u32, GraphChunk) -> Result<()>,
) -> Result<Arc<InternalBody>> {
    let mut state = [GraphScanState::new(
        manifest,
        tree,
        parent,
        expected_children,
        cached_children,
    )?];
    scan_graph_states_lockstep(txn, manifest, &mut state, limits, check, |_, ord, chunk| {
        on_chunk(ord, chunk)
    })
    .await?;
    let [state] = state;
    state.finish_children()
}

/// Outcome of classifying one epoch-matched `PartitionCache` lookup for a
/// graph-enabled internal partition.
enum CachedGraphLookup {
    Warm(Arc<CachedBody>, usize),
    Cold(Option<Arc<InternalBody>>),
}

/// Validated cold graph metadata ready for bounded lockstep `(ChildEntry, GraphChunk)` scanning.
struct ColdGraphSpec<'a> {
    tree: &'a TreeKey,
    parent: PartitionKey,
    header: PartitionHeader,
    cached_projections: Option<Arc<InternalBody>>,
    descriptor: GraphDescriptor,
    restore_phase_bytes: usize,
    cold_restore_bytes: usize,
    buffered_bytes: usize,
}

impl ColdGraphSpec<'_> {
    const fn scan_legs(&self) -> usize {
        if self.cached_projections.is_some() {
            1
        } else {
            2
        }
    }

    const fn nodes(&self) -> usize {
        self.header.entry_count() as usize
    }

    fn encoded_len(&self) -> Result<usize> {
        usize::try_from(self.descriptor.bytes).map_err(|_| corrupt())
    }
}

/// Index-scoped local-graph validation, cache classification, and load assembly
/// shared by [`read_graph`] and [`GraphBatch`].
#[derive(Clone, Copy)]
struct GraphContext {
    index: LogicalIndexId,
    parameters: Parameters,
    dimension: usize,
    max_nodes: u32,
    kernel: MetricKernel,
}

impl GraphContext {
    fn new(manifest: &IndexManifest) -> Result<Self> {
        let parameters = manifest
            .config()
            .local_graph()
            .ok_or_else(Error::invalid_argument)?
            .parameters();
        let dimension = manifest.config().dimension();
        Ok(Self {
            index: manifest.logical_index_id(),
            parameters,
            dimension,
            max_nodes: manifest.config().max_internal_partition_entries() + 2,
            kernel: MetricKernel::new(dimension, manifest.config().metric())?,
        })
    }

    fn descriptor_key(self, tree: &TreeKey, partition: PartitionKey) -> LogicalKey {
        LogicalKey::GraphDescriptor {
            index: self.index,
            tree_key: tree.clone(),
            partition,
        }
    }

    fn validate_header(self, header: PartitionHeader) -> Result<GraphMemoryModel> {
        if !requires_persisted_graph(header.level(), header.entry_count())
            || header.entry_count() > self.max_nodes
        {
            return Err(corrupt());
        }
        GraphMemoryModel::new(
            header.entry_count() as usize,
            self.dimension,
            self.parameters.m,
        )
    }

    fn classify_cached(
        self,
        hit: Option<Arc<CachedBody>>,
        header: PartitionHeader,
        model: GraphMemoryModel,
        tree_bytes: usize,
        available: usize,
    ) -> Result<CachedGraphLookup> {
        match hit {
            Some(body) => match &body.entries {
                BodyEntries::InternalGraph(graph) => {
                    if !graph.matches_header(header) {
                        return Err(corrupt());
                    }
                    let body_bytes = usize::try_from(body.bytes).map_err(|_| limit())?;
                    let warm_search_bytes = model.warm_search(body_bytes, tree_bytes)?;
                    if warm_search_bytes > available {
                        return Err(limit());
                    }
                    Ok(CachedGraphLookup::Warm(body, warm_search_bytes))
                }
                // Exact routing can populate SoA projections before the first graph
                // query; share its `Arc<InternalBody>` with zero centroid copy.
                BodyEntries::Internal(internal) => {
                    if internal.len() != header.entry_count() as usize
                        || internal.dimension() != self.dimension
                    {
                        return Err(corrupt());
                    }
                    if model.cold_preflight(tree_bytes)? > available {
                        return Err(limit());
                    }
                    Ok(CachedGraphLookup::Cold(Some(Arc::clone(internal))))
                }
                BodyEntries::Leaf { .. } => Err(corrupt()),
            },
            None => {
                if model.cold_preflight(tree_bytes)? > available {
                    return Err(limit());
                }
                Ok(CachedGraphLookup::Cold(None))
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared descriptor envelope and cold-restore admission helper binds partition identity, model, cached projections, raw value, and ceiling"
    )]
    fn build_cold_spec<'a>(
        self,
        tree: &'a TreeKey,
        parent: PartitionKey,
        header: PartitionHeader,
        model: GraphMemoryModel,
        cached_projections: Option<Arc<InternalBody>>,
        value: Option<PersistentValue>,
        available: usize,
    ) -> Result<ColdGraphSpec<'a>> {
        let Some(PersistentValue::GraphDescriptor(descriptor)) = value else {
            return Err(corrupt());
        };
        let n = header.entry_count() as usize;
        let tree_bytes = tree.as_bytes().len();
        let source = GraphSource {
            index: self.index,
            tree,
            parent,
            header,
            parameters: self.parameters,
        };
        let encoded_len = validate_descriptor_envelope(source, n, &descriptor)?;
        let projections = model.projections_bytes()?;
        let restore_phase_bytes = model
            .restore_bytes(projections, encoded_len)?
            .checked_add(tree_bytes)
            .and_then(|v| v.checked_add(3072))
            .ok_or_else(limit)?;
        let cold_restore_bytes = model.cold_restore(encoded_len, tree_bytes)?;
        debug_assert!(restore_phase_bytes <= cold_restore_bytes);
        if cold_restore_bytes > available {
            return Err(limit());
        }
        let buffered_bytes = projections
            .checked_add(encoded_len)
            .and_then(|v| v.checked_add(tree_bytes))
            .and_then(|v| v.checked_add(1024))
            .ok_or_else(limit)?;
        Ok(ColdGraphSpec {
            tree,
            parent,
            header,
            cached_projections,
            descriptor,
            restore_phase_bytes,
            cold_restore_bytes,
            buffered_bytes,
        })
    }

    fn build_load(
        self,
        spec: ColdGraphSpec<'_>,
        children: Arc<InternalBody>,
        encoded: VerifiedGraphPayload,
        working_bytes: usize,
    ) -> Box<GraphLoad> {
        let body_bytes =
            (size_of::<CachedBody>() as u64).saturating_add(children.heap_bytes() as u64);
        Box::new(GraphLoad {
            key: CacheKeyRef::new(self.index, spec.tree, spec.parent, PartitionKind::Internal)
                .to_owned(),
            header: spec.header,
            parameters: self.parameters,
            kernel: self.kernel,
            children,
            body_bytes,
            descriptor: spec.descriptor,
            encoded,
            working_bytes,
            restore_phase_bytes: spec.restore_phase_bytes,
        })
    }
}

/// Reads authority and complete input from the caller's existing snapshot.
///
/// Per ADR 0019 and ADR 0029, checks `PartitionCache` by `(partition, cache_epoch)`
/// BEFORE reading `GraphDescriptor`: a warm `InternalGraph` hit returns immediately
/// with zero `GraphDescriptor` KV read and charges only warm resident/query memory
/// via [`GraphMemoryModel::warm_search`]. On cold misses, pipelines `ChildEntry`
/// and `GraphChunk` raw range scans concurrently in lockstep via
/// `batch_scan_raw_validated` (2 RTTs total instead of 3).
pub(crate) async fn read_graph<T: LogicalReader>(
    txn: &mut T,
    cache: &PartitionCache,
    manifest: &IndexManifest,
    request: BodyRequest<'_>,
    working_bytes: usize,
    retained_bytes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<GraphRead> {
    check()?;
    let ctx = GraphContext::new(manifest)?;
    let BodyRequest {
        tree_key: tree,
        partition: parent,
        header,
    } = request;
    let header = *header;
    let model = ctx.validate_header(header)?;
    let working_bytes = working_bytes
        .checked_sub(retained_bytes)
        .ok_or_else(limit)?;

    // ADR 0019 #2d: probe the shared cache by snapshot Header epoch before
    // issuing a GraphDescriptor KV read.
    let key_ref = CacheKeyRef::new(ctx.index, tree, parent, PartitionKind::Internal);
    let cached_projections = match ctx.classify_cached(
        cache.lookup_ref(key_ref, header.cache_epoch()),
        header,
        model,
        tree.as_bytes().len(),
        working_bytes,
    )? {
        CachedGraphLookup::Warm(body, _) => {
            return Ok(GraphRead::Cached(RoutingGraph {
                body,
                working_bytes,
            }));
        }
        CachedGraphLookup::Cold(projections) => projections,
    };

    check()?;
    let value = txn.get(ctx.descriptor_key(tree, parent)).await?;
    let mut spec = ctx.build_cold_spec(
        tree,
        parent,
        header,
        model,
        cached_projections,
        value,
        working_bytes,
    )?;
    let mut assembler = ChunkAssembler::new(&spec.descriptor, spec.encoded_len()?)?;
    let children = scan_internal_and_graph_chunks(
        txn,
        manifest,
        tree,
        parent,
        spec.nodes(),
        spec.cached_projections.take(),
        BODY_SCAN_LIMITS,
        check,
        |ordinal, chunk| assembler.push_bytes(ordinal, chunk.bytes()),
    )
    .await?;
    let encoded = assembler.finish()?;
    check()?;
    Ok(GraphRead::Load(ctx.build_load(
        spec,
        children,
        encoded,
        working_bytes,
    )))
}

/// Per-slot progression inside [`GraphBatch`].
enum PreparedGraphSlot<'a> {
    Warm(Arc<CachedBody>, usize),
    ColdPending(Box<ColdGraphSpec<'a>>),
    ColdReady {
        spec: Box<ColdGraphSpec<'a>>,
        children: Arc<InternalBody>,
        encoded: VerifiedGraphPayload,
    },
    Taken,
}

/// One parent entry passed to [`GraphBatch::prepare`], storing its `Copy`
/// [`PartitionHeader`] by value so the batch borrows only the query's `TreeKey`
/// slice and `IndexManifest`.
#[derive(Clone, Copy)]
pub(crate) struct GraphBatchRequest<'a> {
    pub(crate) tree_key: &'a TreeKey,
    pub(crate) partition: PartitionKey,
    pub(crate) header: PartitionHeader,
}

/// Bounded multi-parent cold graph prefetch batch shared by search traversal
/// and foreground write routing when a wave visits `>= 2` local-graph parents.
///
/// - Step 1 probes `PartitionCache` once via `lookup_payload_batch` (emitting
///   exactly 1 `ktann.cache.lookup{level="internal"}` per visit).
/// - Step 2 fetches all cold `GraphDescriptor`s in one `LogicalReader::batch_get`
///   call (or `get` when only 1 parent missed).
/// - Step 3 pipelines missing `(ChildEntry, GraphChunk)` scans in working-memory-
///   and `BODY_PREFETCH_MAX_BYTES`-bounded lockstep `batch_scan_raw_validated`
///   sub-waves as the caller drains [`Self::next_read`] in deterministic order.
pub(crate) struct GraphBatch<'a> {
    manifest: &'a IndexManifest,
    ctx: GraphContext,
    slots: Vec<PreparedGraphSlot<'a>>,
    next: usize,
    buffered_bytes: usize,
}

impl<'a> GraphBatch<'a> {
    /// Probes `cache` for every parent in `requests` and fetches all missing
    /// `GraphDescriptor` records in one batched read.
    pub(crate) async fn prepare<T: LogicalReader>(
        txn: &mut T,
        cache: &PartitionCache,
        manifest: &'a IndexManifest,
        requests: &[GraphBatchRequest<'a>],
        working_limit: usize,
        base_retained: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Self> {
        check()?;
        let ctx = GraphContext::new(manifest)?;
        let mut models = Vec::with_capacity(requests.len());
        for req in requests {
            models.push(ctx.validate_header(req.header)?);
        }
        let base_available = working_limit.checked_sub(base_retained).ok_or_else(limit)?;

        // Step 1: single batched cache probe (1 internal lookup metric per visit).
        let hits = cache.lookup_payload_batch(
            requests.len(),
            |i| {
                let req = &requests[i];
                (
                    CacheKeyRef::new(
                        ctx.index,
                        req.tree_key,
                        req.partition,
                        PartitionKind::Internal,
                    ),
                    req.header.cache_epoch(),
                )
            },
            CachePayload::as_body,
        );

        let mut slots = Vec::with_capacity(requests.len());
        let mut cold_slots: Vec<(usize, Option<Arc<InternalBody>>)> = Vec::new();
        for (slot_idx, ((req, &model), hit)) in requests.iter().zip(&models).zip(hits).enumerate() {
            match ctx.classify_cached(
                hit,
                req.header,
                model,
                req.tree_key.as_bytes().len(),
                base_available,
            )? {
                CachedGraphLookup::Warm(body, warm_search_bytes) => {
                    slots.push(PreparedGraphSlot::Warm(body, warm_search_bytes));
                }
                CachedGraphLookup::Cold(projections) => {
                    cold_slots.push((slot_idx, projections));
                    slots.push(PreparedGraphSlot::Taken);
                }
            }
        }

        // Step 2: fetch all missing `GraphDescriptor` keys in one batched call.
        if !cold_slots.is_empty() {
            check()?;
            let key_for =
                |idx: usize| ctx.descriptor_key(requests[idx].tree_key, requests[idx].partition);
            let raw_descriptors = match cold_slots.as_slice() {
                [(idx, _)] => vec![txn.get(key_for(*idx)).await?],
                many => {
                    let keys = many.iter().map(|&(idx, _)| key_for(idx)).collect();
                    let values = txn.batch_get(keys).await?;
                    if values.len() != many.len() {
                        return Err(Error::new(ErrorKind::Backend));
                    }
                    values
                }
            };
            for ((slot_idx, cached_projections), value) in
                cold_slots.into_iter().zip(raw_descriptors)
            {
                let req = &requests[slot_idx];
                let spec = ctx.build_cold_spec(
                    req.tree_key,
                    req.partition,
                    req.header,
                    models[slot_idx],
                    cached_projections,
                    value,
                    base_available,
                )?;
                slots[slot_idx] = PreparedGraphSlot::ColdPending(Box::new(spec));
            }
        }

        Ok(Self {
            manifest,
            ctx,
            slots,
            next: 0,
            buffered_bytes: 0,
        })
    }

    /// Yields the next [`GraphRead`] in deterministic order, scanning a bounded
    /// lockstep sub-wave of up to `max_span` contiguous slots whenever the next
    /// slot is an unscanned cold graph.
    ///
    /// `slot_retained(slot_idx)` returns a conservative upper bound on caller
    /// retained bytes when `slot_idx` executes (for `slot_idx == self.next`,
    /// this must be the exact current retained bytes for that visit).
    pub(crate) async fn next_read<T: LogicalReader>(
        &mut self,
        txn: &mut T,
        working_limit: usize,
        workspace_bytes: usize,
        max_span: usize,
        slot_retained: impl Fn(usize) -> Result<usize>,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<GraphRead> {
        let idx = self.next;
        if idx >= self.slots.len() || max_span == 0 {
            return Err(Error::new(ErrorKind::Backend));
        }
        let retained_now = slot_retained(idx)?;

        if matches!(self.slots[idx], PreparedGraphSlot::ColdPending(_)) {
            debug_assert_eq!(self.buffered_bytes, 0);
            let span_end = idx.saturating_add(max_span).min(self.slots.len());
            let subwave = self.select_cold_subwave(
                idx,
                span_end,
                working_limit,
                retained_now,
                workspace_bytes,
                &slot_retained,
            )?;
            self.scan_cold_subwave(txn, &subwave, check).await?;
        }

        let slot = std::mem::replace(&mut self.slots[idx], PreparedGraphSlot::Taken);
        self.next = idx + 1;
        match slot {
            PreparedGraphSlot::Warm(body, warm_search_bytes) => {
                let working_bytes =
                    self.admit_or_reclaim(idx + 1, working_limit, retained_now, warm_search_bytes)?;
                Ok(GraphRead::Cached(RoutingGraph {
                    body,
                    working_bytes,
                }))
            }
            PreparedGraphSlot::ColdReady {
                spec,
                children,
                encoded,
            } => {
                self.buffered_bytes = self.buffered_bytes.saturating_sub(spec.buffered_bytes);
                let working_bytes = self.admit_or_reclaim(
                    idx + 1,
                    working_limit,
                    retained_now,
                    spec.cold_restore_bytes,
                )?;
                Ok(GraphRead::Load(self.ctx.build_load(
                    *spec,
                    children,
                    encoded,
                    working_bytes,
                )))
            }
            PreparedGraphSlot::ColdPending(_) | PreparedGraphSlot::Taken => {
                Err(Error::new(ErrorKind::Backend))
            }
        }
    }

    /// Computes available working bytes for the active slot, reclaiming trailing
    /// speculative `ColdReady` buffers back to `ColdPending` from the back if
    /// caller state grew unexpectedly so batching never causes a spurious
    /// `LimitExceeded` where serial execution succeeds.
    fn admit_or_reclaim(
        &mut self,
        trailing_start: usize,
        working_limit: usize,
        retained_now: usize,
        required: usize,
    ) -> Result<usize> {
        let fits = |buffered: usize| -> Option<usize> {
            let avail = working_limit.checked_sub(retained_now.checked_add(buffered)?)?;
            (required <= avail).then_some(avail)
        };
        if let Some(avail) = fits(self.buffered_bytes) {
            return Ok(avail);
        }
        // Drop trailing speculative `ColdReady` loads from the back so any
        // remaining `ColdReady` stays strictly ahead of `ColdPending` slots.
        for j in (trailing_start..self.slots.len()).rev() {
            if !matches!(self.slots[j], PreparedGraphSlot::ColdReady { .. }) {
                continue;
            }
            let PreparedGraphSlot::ColdReady { spec, .. } =
                std::mem::replace(&mut self.slots[j], PreparedGraphSlot::Taken)
            else {
                continue;
            };
            self.buffered_bytes = self.buffered_bytes.saturating_sub(spec.buffered_bytes);
            self.slots[j] = PreparedGraphSlot::ColdPending(spec);
            if let Some(avail) = fits(self.buffered_bytes) {
                return Ok(avail);
            }
        }
        fits(self.buffered_bytes).ok_or_else(limit)
    }

    /// Scans `subwave`'s cold slots in one lockstep `batch_scan_raw_validated`
    /// wave through the shared [`scan_graph_states_lockstep`] engine and stores
    /// completed [`PreparedGraphSlot::ColdReady`] payloads in place.
    async fn scan_cold_subwave<T: LogicalReader>(
        &mut self,
        txn: &mut T,
        subwave: &[usize],
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        let mut specs = Vec::with_capacity(subwave.len());
        let mut states = Vec::with_capacity(subwave.len());
        let mut assemblers = Vec::with_capacity(subwave.len());
        for &slot_idx in subwave {
            let PreparedGraphSlot::ColdPending(spec) =
                std::mem::replace(&mut self.slots[slot_idx], PreparedGraphSlot::Taken)
            else {
                return Err(Error::new(ErrorKind::Backend));
            };
            states.push(GraphScanState::new(
                self.manifest,
                spec.tree,
                spec.parent,
                spec.nodes(),
                spec.cached_projections.clone(),
            )?);
            assemblers.push(ChunkAssembler::new(&spec.descriptor, spec.encoded_len()?)?);
            specs.push((slot_idx, spec));
        }
        scan_graph_states_lockstep(
            txn,
            self.manifest,
            &mut states,
            BODY_SCAN_LIMITS,
            check,
            |i, ordinal, chunk| assemblers[i].push_bytes(ordinal, chunk.bytes()),
        )
        .await?;
        for (((slot_idx, spec), state), assembler) in specs.into_iter().zip(states).zip(assemblers)
        {
            let children = state.finish_children()?;
            let encoded = assembler.finish()?;
            check()?;
            self.buffered_bytes = self.buffered_bytes.saturating_add(spec.buffered_bytes);
            self.slots[slot_idx] = PreparedGraphSlot::ColdReady {
                spec,
                children,
                encoded,
            };
        }
        Ok(())
    }

    /// Greedily packs `1..` cold slots in `idx..span_end` whose concurrent scan
    /// and staggered restore/query peaks all remain strictly within
    /// `working_limit`, `BODY_PREFETCH_MAX_BYTES`, and `BODY_PREFETCH_BATCH`.
    fn select_cold_subwave(
        &self,
        idx: usize,
        span_end: usize,
        working_limit: usize,
        retained_now: usize,
        workspace_bytes: usize,
        slot_retained: &impl Fn(usize) -> Result<usize>,
    ) -> Result<Vec<usize>> {
        let PreparedGraphSlot::ColdPending(first) = &self.slots[idx] else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let available_0 = working_limit.checked_sub(retained_now).ok_or_else(limit)?;
        if first.cold_restore_bytes > available_0 {
            return Err(limit());
        }
        let mut subwave = vec![idx];
        let mut subwave_legs = first.scan_legs();
        let mut subwave_buffered = first.buffered_bytes;
        // Exact inductive max over `r in idx..j` of
        // `retained(r) + phase_peak(r) + trailing_buffered(r)`: appending cold
        // slot `j` adds `spec.buffered_bytes` uniformly to every earlier slot.
        let mut max_peak = retained_now
            .checked_add(first.cold_restore_bytes)
            .ok_or_else(limit)?;

        for j in (idx + 1)..span_end {
            let Ok(retained_j) = slot_retained(j) else {
                break;
            };
            match &self.slots[j] {
                PreparedGraphSlot::Warm(_, warm_search_bytes) => {
                    let Some(warm_peak) = retained_j
                        .checked_add(*warm_search_bytes)
                        .filter(|&p| p <= working_limit)
                    else {
                        break;
                    };
                    max_peak = max_peak.max(warm_peak);
                }
                PreparedGraphSlot::ColdPending(spec) => {
                    let next_legs = subwave_legs.saturating_add(spec.scan_legs());
                    let next_buffered = subwave_buffered
                        .checked_add(spec.buffered_bytes)
                        .filter(|&b| {
                            b <= BODY_PREFETCH_MAX_BYTES && next_legs <= BODY_PREFETCH_BATCH
                        })
                        .filter(|&b| {
                            retained_now
                                .checked_add(workspace_bytes)
                                .and_then(|v| v.checked_add(b))
                                .is_some_and(|p| p <= working_limit)
                        });
                    let next_peak = next_buffered.and_then(|_| {
                        max_peak
                            .checked_add(spec.buffered_bytes)
                            .zip(retained_j.checked_add(spec.cold_restore_bytes))
                            .map(|(earlier, current)| earlier.max(current))
                            .filter(|&p| p <= working_limit)
                    });
                    let Some((next_buffered, next_peak)) = next_buffered.zip(next_peak) else {
                        break;
                    };
                    subwave.push(j);
                    subwave_legs = next_legs;
                    subwave_buffered = next_buffered;
                    max_peak = next_peak;
                }
                PreparedGraphSlot::ColdReady { .. } | PreparedGraphSlot::Taken => break,
            }
        }
        Ok(subwave)
    }
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

fn limit() -> Error {
    Error::new(ErrorKind::LimitExceeded)
}

#[cfg(test)]
pub(crate) mod tests;

/// Publishes a known-committed graph through the existing capacity and epoch policy.
pub(crate) fn install_prepared(
    cache: &PartitionCache,
    manifest: &IndexManifest,
    tree: TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
    graph: InternalGraphBody,
) {
    let bytes = (size_of::<CachedBody>() as u64).saturating_add(graph.retained_bytes() as u64);
    let key = CacheKey::new(
        manifest.logical_index_id(),
        tree,
        partition,
        PartitionKind::Internal,
    );
    let body = Arc::new(CachedBody {
        epoch: header.cache_epoch(),
        bytes,
        entries: BodyEntries::InternalGraph(Box::new(graph)),
    });
    cache.install(key, body);
}
