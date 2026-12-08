//! Snapshot-bound internal graph bodies for local HNSW routing and shared SoA projections.
//!
//! Coordinates [`PartitionCache`] probes (skipping `GraphDescriptor` KV reads
//! on matching warm epochs), `Internal -> InternalGraph` upgrades sharing
//! `Arc<InternalBody>` without cloning centroids, pipelined cold `ChildEntry` +
//! `GraphChunk` scans, `GraphMemoryModel` working-byte admission, and reusable
//! query-private [`QueryWorkspace`] scratch.

use std::collections::VecDeque;

use super::*;
use crate::search::local_hnsw::{
    GraphMemoryModel, Parameters, Stats, Workspace,
    body::InternalGraphBody,
    persistence::{
        ChunkAssembler, GraphSource, VerifiedGraphPayload, validate_descriptor_envelope,
    },
};
use crate::search::numeric::MetricKernel;
use crate::storage::keys::{GraphBodyKey, parse_raw_graph_body_key};
use crate::storage::values::{
    GraphChunk, GraphDescriptor, graph_encoded_bound, requires_persisted_graph,
};

/// Query-owned reusable `ef`-sized HNSW scratch and mapped candidate buffer
/// shared across internal graph visits without locks.
#[derive(Default)]
pub(crate) struct QueryWorkspace {
    inner: Option<Workspace>,
    candidates: Vec<(PartitionKey, f64)>,
}

impl QueryWorkspace {
    /// Exact accounted heap and struct bytes currently held by this workspace.
    #[must_use]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.inner_bytes().saturating_add(self.candidates_bytes())
    }

    /// Mapped `(PartitionKey, f64)` candidates populated by the latest routing call.
    #[must_use]
    pub(crate) fn candidates(&self) -> &[(PartitionKey, f64)] {
        &self.candidates
    }

    #[inline]
    fn inner_bytes(&self) -> usize {
        self.inner.as_ref().map_or(0, Workspace::allocated_bytes)
    }

    #[inline]
    fn candidates_bytes(&self) -> usize {
        self.candidates
            .capacity()
            .saturating_mul(size_of::<(PartitionKey, f64)>())
    }

    fn prepare_candidates(&mut self, cap: usize, available: usize) -> Result<usize> {
        self.candidates.clear();
        let needed = cap
            .checked_mul(size_of::<(PartitionKey, f64)>())
            .ok_or_else(limit)?;
        if needed > available {
            return Err(limit());
        }
        if self.candidates.capacity() > cap && self.allocated_bytes() > available {
            self.candidates = Vec::new();
        }
        Ok(needed)
    }

    fn prepare_hnsw(
        &mut self,
        n: usize,
        ef: usize,
        output_cap: usize,
        available: usize,
    ) -> Result<(&mut Workspace, &mut Vec<(PartitionKey, f64)>)> {
        let cand_needed = self.prepare_candidates(output_cap, available)?;
        let ws_avail = available
            .checked_sub(self.candidates_bytes().max(cand_needed))
            .ok_or_else(limit)?;
        if let Err(err) = ensure_inner(&mut self.inner, n, ef, ws_avail) {
            if err.kind() == ErrorKind::LimitExceeded && self.candidates.capacity() > output_cap {
                self.candidates = Vec::new();
                ensure_inner(&mut self.inner, n, ef, available - cand_needed)?;
            } else {
                return Err(err);
            }
        }
        self.inner
            .as_mut()
            .map(|ws| (ws, &mut self.candidates))
            .ok_or_else(backend)
    }
}

fn ensure_inner(slot: &mut Option<Workspace>, n: usize, ef: usize, available: usize) -> Result<()> {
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

/// One parent's graph held by a query. Charged even after cache eviction;
/// consume it before loading another parent.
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

    /// Pure-Rust CSR query work; reuses `workspace`, short-circuits `beam >= n`
    /// without allocating HNSW scratch, and writes into `workspace.candidates()`.
    pub(crate) fn search_with_workspace(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        workspace: &mut QueryWorkspace,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Stats> {
        check()?;
        let n = self.children().len();
        #[cfg(feature = "benchmark")]
        ::metrics::histogram!("ktann.routing.search_effective_ef")
            .record(ef.max(beam).min(n) as f64);
        let graph = self.partition();
        let available = self.available_workspace_bytes()?;
        if beam >= n {
            let needed = workspace.prepare_candidates(n, available)?;
            if workspace
                .inner_bytes()
                .saturating_add(workspace.candidates_bytes().max(needed))
                > available
            {
                workspace.inner = None;
            }
            return graph.search_into(query, beam, ef, None, &mut workspace.candidates, check);
        }
        let effective_ef = ef.max(beam).min(n).max(1);
        let (scratch, candidates) = workspace.prepare_hnsw(n, effective_ef, beam, available)?;
        graph.search_into(query, beam, ef, Some(scratch), candidates, check)
    }

    /// Foreground write routing reusing caller-owned [`QueryWorkspace`].
    pub(crate) fn write_search_with_workspace(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        workspace: &mut QueryWorkspace,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Stats> {
        let n = self.children().len();
        let available = self.available_workspace_bytes()?;
        let (scratch, candidates) =
            workspace.prepare_hnsw(n, ef.max(beam).min(n).max(1), beam.min(n), available)?;
        self.partition()
            .write_search_into(query, beam, ef, scratch, candidates, check)
    }
}

impl GraphLoad {
    /// Working-memory headroom remaining during [`Self::restore_uninstalled`]
    /// beyond the conservative cold-restore phase footprint.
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
        let this = *self;
        let started = std::time::Instant::now();
        #[cfg(feature = "benchmark")]
        let encoded_bytes = this.descriptor.bytes;
        let source = GraphSource {
            index: this.key.index,
            tree: &this.key.tree_key,
            parent: this.key.partition,
            header: this.header,
            parameters: this.parameters,
        };
        let graph = InternalGraphBody::restore_from_bytes(
            this.children,
            this.kernel,
            source,
            this.descriptor,
            &this.encoded,
            check,
        )?;
        drop(this.encoded);
        let bytes = this
            .body_bytes
            .checked_add(graph.additional_bytes() as u64)
            .ok_or_else(limit)?;
        metrics::routing_graph_restored(started.elapsed());
        #[cfg(feature = "benchmark")]
        {
            ::metrics::counter!("ktann.routing.graph_encoded_bytes").increment(encoded_bytes);
            ::metrics::counter!("ktann.routing.graph_decoded_bytes").increment(bytes);
        }
        let body = Arc::new(CachedBody {
            epoch: this.header.cache_epoch(),
            bytes,
            entries: BodyEntries::InternalGraph(Box::new(graph)),
        });
        check()?;
        let routing = RoutingGraph {
            body: Arc::clone(&body),
            working_bytes: this.working_bytes,
        };
        Ok((this.key, body, routing))
    }
}

/// Source of SoA child projections during a cold graph body scan.
enum ChildProjections {
    Cached(Arc<InternalBody>),
    Building(InternalBodyBuilder),
}

/// Destination of the `GraphDescriptor` and `GraphChunk`s met by a scan.
enum ChunkSink<'a> {
    /// Cold search/write loads: validate the descriptor envelope against the
    /// snapshot Header and stream chunks into a checksum-fused assembler.
    Assemble {
        source: GraphSource<'a>,
        // Boxed: the XXH3 streaming state dwarfs the `Collect` variant.
        assembler: Option<Box<(GraphDescriptor, ChunkAssembler)>>,
    },
    /// Maintenance transitions: require the descriptor read with the Header
    /// and retain the zero-copy chunks in ordinal order.
    Collect {
        expected: Option<&'a GraphDescriptor>,
        seen_descriptor: bool,
        chunks: Vec<(u32, GraphChunk)>,
    },
}

/// One internal partition's graph body span, read as a single range leg:
/// Child Entries (unless projections are already cached), then the
/// `GraphDescriptor`, then contiguous `GraphChunk`s, in key order.
struct GraphScanState<'a> {
    expected_children: usize,
    children: ChildProjections,
    range: LogicalRange,
    cursor: Option<LogicalScanCursor>,
    done: bool,
    sink: ChunkSink<'a>,
}

impl<'a> GraphScanState<'a> {
    fn new(
        manifest: &IndexManifest,
        tree: &TreeKey,
        parent: PartitionKey,
        expected_children: usize,
        cached_children: Option<Arc<InternalBody>>,
        sink: ChunkSink<'a>,
    ) -> Result<Self> {
        let range = LogicalRange::graph_body(manifest, tree, parent, cached_children.is_none())?;
        let children = match cached_children {
            Some(cached) => ChildProjections::Cached(cached),
            None => ChildProjections::Building(InternalBodyBuilder::try_with_exact_capacity(
                manifest.config().dimension(),
                expected_children,
            )?),
        };
        Ok(Self {
            expected_children,
            children,
            range,
            cursor: None,
            done: false,
            sink,
        })
    }

    fn finish_children(children: ChildProjections, expected: usize) -> Result<Arc<InternalBody>> {
        match children {
            ChildProjections::Cached(body) => Ok(body),
            ChildProjections::Building(builder) => Ok(Arc::new(builder.finish(expected)?)),
        }
    }
}

impl ChunkSink<'_> {
    fn accept_descriptor(&mut self, nodes: usize, descriptor: GraphDescriptor) -> Result<()> {
        match self {
            ChunkSink::Assemble { source, assembler } => {
                if assembler.is_some() {
                    return Err(corrupt());
                }
                let length = validate_descriptor_envelope(*source, nodes, &descriptor)?;
                let chunks = ChunkAssembler::new(&descriptor, length)?;
                *assembler = Some(Box::new((descriptor, chunks)));
            }
            ChunkSink::Collect {
                expected,
                seen_descriptor,
                ..
            } => {
                if *seen_descriptor || *expected != Some(&descriptor) {
                    return Err(corrupt());
                }
                *seen_descriptor = true;
            }
        }
        Ok(())
    }

    fn accept_chunk(&mut self, ordinal: u32, chunk: GraphChunk) -> Result<()> {
        match self {
            ChunkSink::Assemble { assembler, .. } => assembler
                .as_mut()
                .ok_or_else(corrupt)?
                .1
                .push_bytes(ordinal, chunk.bytes()),
            ChunkSink::Collect {
                expected, chunks, ..
            } => {
                let count = expected.map_or(0, GraphDescriptor::chunks);
                if ordinal as usize != chunks.len() || ordinal >= count {
                    return Err(corrupt());
                }
                chunks.try_reserve(1).map_err(|_| limit())?;
                chunks.push((ordinal, chunk));
                Ok(())
            }
        }
    }
}

impl super::LockstepDecoder for GraphScanState<'_> {
    fn next_leg(&self) -> Option<(&LogicalRange, Option<&LogicalScanCursor>)> {
        (!self.done).then_some((&self.range, self.cursor.as_ref()))
    }

    fn push_page(
        &mut self,
        items: Vec<(Bytes, Bytes)>,
        next_cursor: Option<LogicalScanCursor>,
        manifest: &IndexManifest,
    ) -> Result<()> {
        self.done = next_cursor.is_none();
        self.cursor = next_cursor;
        let codec = ValueCodec::for_index(manifest);
        // The range starts at one subkind byte past the partition prefix.
        let start = self.range.prefix();
        let partition_prefix = &start[..start.len() - 1];
        for (raw_key, raw_value) in items {
            match parse_raw_graph_body_key(partition_prefix, &raw_key)? {
                GraphBodyKey::Child(child) => match &mut self.children {
                    ChildProjections::Building(builder) => {
                        builder.push_raw(child, raw_value, codec, self.expected_children)?;
                    }
                    ChildProjections::Cached(_) => return Err(corrupt()),
                },
                GraphBodyKey::Descriptor => {
                    self.sink.accept_descriptor(
                        self.expected_children,
                        GraphDescriptor::decode_raw(raw_value)?,
                    )?;
                }
                GraphBodyKey::Chunk(ordinal) => {
                    self.sink
                        .accept_chunk(ordinal, GraphChunk::decode_raw(raw_value)?)?;
                }
            }
        }
        Ok(())
    }
}

/// Scans an internal partition's graph body span (Child Entries unless
/// `cached_children` is supplied) in one range leg for maintenance
/// transitions, requiring exactly the `expected_descriptor` read alongside its
/// Header and returning the projections with zero-copy chunks in ordinal order.
#[expect(
    clippy::too_many_arguments,
    reason = "binds transaction, manifest, partition identity, expected descriptor, optional cached body, limits, and control check"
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
    expected_descriptor: Option<&GraphDescriptor>,
    cached_children: Option<Arc<InternalBody>>,
    limits: ScanLimits,
    check: &C,
) -> Result<(Arc<InternalBody>, Vec<(u32, GraphChunk)>)> {
    let mut chunks = Vec::new();
    chunks
        .try_reserve_exact(expected_descriptor.map_or(0, GraphDescriptor::chunks) as usize)
        .map_err(|_| limit())?;
    let mut state = [GraphScanState::new(
        manifest,
        tree,
        parent,
        expected_children,
        cached_children,
        ChunkSink::Collect {
            expected: expected_descriptor,
            seen_descriptor: false,
            chunks,
        },
    )?];
    super::scan_lockstep(txn, manifest, &mut state, limits, check).await?;
    let [state] = state;
    let ChunkSink::Collect {
        expected,
        seen_descriptor,
        chunks,
    } = state.sink
    else {
        return Err(backend());
    };
    if seen_descriptor != expected.is_some()
        || chunks.len() != expected.map_or(0, GraphDescriptor::chunks) as usize
    {
        return Err(corrupt());
    }
    let children = GraphScanState::finish_children(state.children, state.expected_children)?;
    Ok((children, chunks))
}

/// Scans `1..` admitted cold graph specs in lockstep, one range leg each, and
/// assembles unpublished [`GraphLoad`]s paired with
/// `(cold_restore_bytes, buffered_bytes)`.
async fn scan_cold_specs<T: LogicalReader>(
    txn: &mut T,
    manifest: &IndexManifest,
    ctx: GraphContext,
    mut specs: Vec<ColdGraphSpec<'_>>,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<(Box<GraphLoad>, usize, usize)>> {
    let mut states = Vec::with_capacity(specs.len());
    for spec in &mut specs {
        states.push(GraphScanState::new(
            manifest,
            spec.tree_key,
            spec.partition,
            spec.header.entry_count() as usize,
            spec.cached_projections.take(),
            ChunkSink::Assemble {
                source: GraphSource {
                    index: ctx.index,
                    tree: spec.tree_key,
                    parent: spec.partition,
                    header: spec.header,
                    parameters: ctx.parameters,
                },
                assembler: None,
            },
        )?);
    }
    super::scan_lockstep(txn, manifest, &mut states, BODY_SCAN_LIMITS, check).await?;
    let mut out = Vec::with_capacity(specs.len());
    for (spec, state) in specs.into_iter().zip(states) {
        let ChunkSink::Assemble {
            assembler: Some(assembled),
            ..
        } = state.sink
        else {
            // A persisted graph is required for this Header shape.
            return Err(corrupt());
        };
        let (descriptor, assembler) = *assembled;
        let children = GraphScanState::finish_children(state.children, state.expected_children)?;
        let encoded = assembler.finish()?;
        check()?;
        let body_bytes =
            (size_of::<CachedBody>() as u64).saturating_add(children.heap_bytes() as u64);
        let key = CacheKeyRef::new(
            ctx.index,
            spec.tree_key,
            spec.partition,
            PartitionKind::Internal,
        )
        .to_owned();
        let load = Box::new(GraphLoad {
            key,
            header: spec.header,
            parameters: ctx.parameters,
            kernel: ctx.kernel,
            children,
            body_bytes,
            descriptor,
            encoded,
            working_bytes: 0,
            restore_phase_bytes: spec.restore_phase_bytes,
        });
        out.push((load, spec.cold_restore_bytes, spec.buffered_bytes));
    }
    Ok(out)
}

enum CachedGraphLookup {
    Warm(Arc<CachedBody>, usize),
    Cold(Option<Arc<InternalBody>>),
}

struct ColdGraphSpec<'a> {
    tree_key: &'a TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
    cached_projections: Option<Arc<InternalBody>>,
    restore_phase_bytes: usize,
    cold_restore_bytes: usize,
    buffered_bytes: usize,
}

/// Index-scoped local-graph validation, cache classification, and load assembly.
#[derive(Clone, Copy)]
struct GraphContext {
    index: LogicalIndexId,
    parameters: Parameters,
    max_nodes: u32,
    kernel: MetricKernel,
}

impl GraphContext {
    fn new(manifest: &IndexManifest) -> Result<Self> {
        let cfg = manifest.config();
        let parameters = cfg
            .local_graph()
            .ok_or_else(Error::invalid_argument)?
            .parameters();
        Ok(Self {
            index: manifest.logical_index_id(),
            parameters,
            max_nodes: cfg.max_internal_partition_entries() + 2,
            kernel: MetricKernel::new(cfg.dimension(), cfg.metric())?,
        })
    }

    fn validate_header(self, header: PartitionHeader) -> Result<GraphMemoryModel> {
        if !requires_persisted_graph(header.level(), header.entry_count())
            || header.entry_count() > self.max_nodes
        {
            return Err(corrupt());
        }
        GraphMemoryModel::new(
            header.entry_count() as usize,
            self.kernel.dimension(),
            self.parameters.m,
        )
    }

    fn classify_cached(
        self,
        hit: Option<Arc<CachedBody>>,
        req: &BodyRequest<'_>,
        model: GraphMemoryModel,
        available: usize,
    ) -> Result<CachedGraphLookup> {
        let tree_bytes = req.tree_key.as_bytes().len();
        let projections = match hit {
            Some(body) => match &body.entries {
                BodyEntries::InternalGraph(graph) => {
                    if !graph.matches_header(*req.header) {
                        return Err(corrupt());
                    }
                    let body_bytes = usize::try_from(body.bytes).map_err(|_| limit())?;
                    let warm_bytes = model.warm_search(body_bytes, tree_bytes)?;
                    if warm_bytes > available {
                        return Err(limit());
                    }
                    return Ok(CachedGraphLookup::Warm(body, warm_bytes));
                }
                // Reuse cached exact-routing SoA projections with zero centroid copy.
                BodyEntries::Internal(internal)
                    if internal.len() == req.header.entry_count() as usize
                        && internal.dimension() == self.kernel.dimension() =>
                {
                    Some(Arc::clone(internal))
                }
                BodyEntries::Internal(_) | BodyEntries::Leaf { .. } => return Err(corrupt()),
            },
            None => None,
        };
        if model.cold_preflight(tree_bytes)? > available {
            return Err(limit());
        }
        Ok(CachedGraphLookup::Cold(projections))
    }

    /// Admits one cold graph from its snapshot Header alone, bounding the
    /// encoded topology by its format maximum for `(n, m)` because the
    /// `GraphDescriptor` arrives within the same body scan.
    fn build_cold_spec<'a>(
        self,
        req: &BodyRequest<'a>,
        model: GraphMemoryModel,
        cached_projections: Option<Arc<InternalBody>>,
        available: usize,
    ) -> Result<ColdGraphSpec<'a>> {
        let header = *req.header;
        let tree_bytes = req.tree_key.as_bytes().len();
        let encoded_len = graph_encoded_bound(header.entry_count() as usize, self.parameters.m)?;
        let projections = model.projections_bytes()?;
        let restore_phase_bytes = checked_sum(&[
            model.restore_bytes(projections, encoded_len)?,
            tree_bytes,
            3072,
        ])?;
        let cold_restore_bytes = model.cold_restore(encoded_len, tree_bytes)?;
        debug_assert!(restore_phase_bytes <= cold_restore_bytes);
        if cold_restore_bytes > available {
            return Err(limit());
        }
        let buffered_bytes = checked_sum(&[projections, encoded_len, tree_bytes, 1024])?;
        Ok(ColdGraphSpec {
            tree_key: req.tree_key,
            partition: req.partition,
            header,
            cached_projections,
            restore_phase_bytes,
            cold_restore_bytes,
            buffered_bytes,
        })
    }
}

/// Working-memory bounds supplied to [`GraphBatch::next_read`] for packing a
/// consecutive cold run safely without rollback.
#[derive(Clone, Copy)]
pub(crate) struct BatchMemory {
    pub(crate) working_limit: usize,
    pub(crate) retained_now: usize,
    pub(crate) batch_base_retained: usize,
    pub(crate) per_parent_growth: usize,
    pub(crate) workspace_bytes: usize,
    pub(crate) max_run: usize,
}

impl BatchMemory {
    /// Bounds for callers whose retained memory stays constant across the wave.
    pub(crate) const fn fixed(
        working_limit: usize,
        retained_now: usize,
        workspace_bytes: usize,
    ) -> Self {
        Self {
            working_limit,
            retained_now,
            batch_base_retained: retained_now,
            per_parent_growth: 0,
            workspace_bytes,
            max_run: usize::MAX,
        }
    }
}

enum GraphSlot<'a> {
    Warm(Arc<CachedBody>, usize),
    Cold(ColdGraphSpec<'a>),
}

/// Bounded local-graph loader shared by search traversal and foreground write
/// routing for single-parent and multi-parent waves.
pub(crate) struct GraphBatch<'a> {
    manifest: &'a IndexManifest,
    ctx: GraphContext,
    slots: VecDeque<GraphSlot<'a>>,
    ready_cold: VecDeque<(Box<GraphLoad>, usize, usize)>,
    buffered_bytes: usize,
}

impl<'a> GraphBatch<'a> {
    /// Probes `cache` once (`lookup_payload_batch`) and admits every cold
    /// graph from its snapshot Header; cold bodies are read by
    /// [`Self::next_read`].
    pub(crate) fn prepare(
        cache: &PartitionCache,
        manifest: &'a IndexManifest,
        requests: &[BodyRequest<'a>],
        working_limit: usize,
        base_retained: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Self> {
        check()?;
        let ctx = GraphContext::new(manifest)?;
        let base_avail = working_limit.checked_sub(base_retained).ok_or_else(limit)?;
        let hits = cache.lookup_payload_batch(
            requests.len(),
            |i| {
                let r = &requests[i];
                (
                    CacheKeyRef::new(ctx.index, r.tree_key, r.partition, PartitionKind::Internal),
                    r.header.cache_epoch(),
                )
            },
            CachePayload::as_body,
        );
        let mut slots = VecDeque::with_capacity(requests.len());
        for (req, hit) in requests.iter().zip(hits) {
            let model = ctx.validate_header(*req.header)?;
            let slot = match ctx.classify_cached(hit, req, model, base_avail)? {
                CachedGraphLookup::Warm(body, warm_bytes) => GraphSlot::Warm(body, warm_bytes),
                CachedGraphLookup::Cold(projections) => {
                    GraphSlot::Cold(ctx.build_cold_spec(req, model, projections, base_avail)?)
                }
            };
            slots.push_back(slot);
        }
        Ok(Self {
            manifest,
            ctx,
            slots,
            ready_cold: VecDeque::new(),
            buffered_bytes: 0,
        })
    }

    /// Yields the next [`GraphRead`] in deterministic order, coalescing
    /// consecutive cold runs that fit remaining headroom with safe growth margin.
    pub(crate) async fn next_read<T: LogicalReader>(
        &mut self,
        txn: &mut T,
        mem: BatchMemory,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<GraphRead> {
        if self.ready_cold.is_empty() {
            debug_assert_eq!(self.buffered_bytes, 0);
            match self.slots.pop_front() {
                Some(GraphSlot::Warm(body, warm_bytes)) => {
                    let working_bytes = mem
                        .working_limit
                        .checked_sub(mem.retained_now)
                        .ok_or_else(limit)?;
                    if warm_bytes > working_bytes {
                        return Err(limit());
                    }
                    return Ok(GraphRead::Cached(RoutingGraph {
                        body,
                        working_bytes,
                    }));
                }
                Some(GraphSlot::Cold(first)) => {
                    let extra = self.cold_run_extra(&first, mem)?;
                    let mut specs = Vec::with_capacity(1 + extra);
                    specs.push(first);
                    for _ in 0..extra {
                        let Some(GraphSlot::Cold(spec)) = self.slots.pop_front() else {
                            return Err(backend());
                        };
                        specs.push(spec);
                    }
                    for item in scan_cold_specs(txn, self.manifest, self.ctx, specs, check).await? {
                        self.buffered_bytes = self.buffered_bytes.saturating_add(item.2);
                        self.ready_cold.push_back(item);
                    }
                }
                None => return Err(backend()),
            }
        }
        let (mut load, cold_restore, buffered) = self.ready_cold.pop_front().ok_or_else(backend)?;
        self.buffered_bytes = self.buffered_bytes.saturating_sub(buffered);
        let reserved = checked_sum(&[mem.retained_now, self.buffered_bytes])?;
        let working_bytes = mem.working_limit.checked_sub(reserved).ok_or_else(limit)?;
        if cold_restore > working_bytes {
            return Err(limit());
        }
        load.working_bytes = working_bytes;
        Ok(GraphRead::Load(load))
    }

    /// Counts additional consecutive cold slots (`0..`) after `first` that fit
    /// scan and worst-case staggered restore/query peaks within `working_limit`.
    fn cold_run_extra(&self, first: &ColdGraphSpec<'_>, mem: BatchMemory) -> Result<usize> {
        if checked_sum(&[mem.retained_now, first.cold_restore_bytes])? > mem.working_limit {
            return Err(limit());
        }
        let mut legs = 1_usize;
        let mut trailing_buf = 0_usize;
        let mut max_restore = first.cold_restore_bytes;
        let mut extra = 0_usize;
        while extra + 1 < mem.max_run {
            let Some(GraphSlot::Cold(spec)) = self.slots.get(extra) else {
                break;
            };
            legs += 1;
            let Ok(next_trailing) = checked_sum(&[trailing_buf, spec.buffered_bytes]) else {
                break;
            };
            let Ok(next_buf) = checked_sum(&[first.buffered_bytes, next_trailing]) else {
                break;
            };
            let next_restore = max_restore.max(spec.cold_restore_bytes);
            let scan_ok = checked_sum(&[mem.retained_now, mem.workspace_bytes, next_buf])
                .is_ok_and(|p| p <= mem.working_limit);
            let restore_ok = (extra + 1)
                .checked_mul(mem.per_parent_growth)
                .and_then(|g| {
                    checked_sum(&[mem.batch_base_retained, g, next_restore, next_trailing]).ok()
                })
                .is_some_and(|p| p <= mem.working_limit);
            if legs > BODY_PREFETCH_BATCH
                || next_buf > BODY_PREFETCH_MAX_BYTES
                || !scan_ok
                || !restore_ok
            {
                break;
            }
            trailing_buf = next_trailing;
            max_restore = next_restore;
            extra += 1;
        }
        Ok(extra)
    }
}

fn checked_sum(values: &[usize]) -> Result<usize> {
    values
        .iter()
        .try_fold(0_usize, |acc, &v| acc.checked_add(v))
        .ok_or_else(limit)
}

fn backend() -> Error {
    Error::new(ErrorKind::Backend)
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
