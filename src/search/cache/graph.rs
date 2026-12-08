//! Decoupled internal graph bodies for local HNSW routing, `ChildDelta` catch-up,
//! and shared SoA projections.
//!
//! Coordinates [`PartitionCache`] probes (`lookup_latest_internal_batch`),
//! skipping `GraphDescriptor` and `GraphChunk` KV reads on exact warm hits AND
//! on `ChildDelta` catch-up at unchanged `graph_epoch` (attaching an updated
//! small overlay over shared `Arc<InternalBody>` + `Arc<Graph>`). When
//! `header.graph_epoch() > cached.graph_epoch()`, compacts projections from the
//! cached body + deltas and fetches only the new `GraphDescriptor` and
//! `GraphChunk`s. Cold loads pipeline `ChildEntry` and `GraphChunk` scans in
//! lockstep while asserting homomorphic `child_digest` fail-closed.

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
use crate::storage::keys::{LogicalKey, parse_raw_graph_chunk_key};
use crate::storage::values::{GraphChunk, GraphDescriptor, PersistentValue};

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
    /// Exact count of live children in this parent's snapshot.
    #[must_use]
    pub(crate) fn live_len(&self) -> usize {
        self.partition().live_len()
    }

    /// Configured HNSW upper-layer connectivity `M`.
    #[must_use]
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

    /// Pure-Rust CSR query work; reuses `workspace`, short-circuits `beam >= live_len`
    /// or `Δ_hard` Exact fallback without allocating HNSW scratch, and writes
    /// into `workspace.candidates()`.
    pub(crate) fn search_with_workspace(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        workspace: &mut QueryWorkspace,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Stats> {
        check()?;
        let graph = self.partition();
        let live_n = graph.live_len();
        if live_n == 0 {
            workspace.candidates.clear();
            return Ok(Stats::default());
        }
        let graph_n = graph.graph().node_count();
        #[cfg(feature = "benchmark")]
        ::metrics::histogram!("ktann.routing.search_effective_ef")
            .record(ef.max(beam).min(live_n) as f64);
        let available = self.available_workspace_bytes()?;
        if beam >= live_n || graph.is_delta_hard_exact() {
            let needed = workspace.prepare_candidates(live_n, available)?;
            if workspace
                .inner_bytes()
                .saturating_add(workspace.candidates_bytes().max(needed))
                > available
            {
                workspace.inner = None;
            }
            return graph.search_into(query, beam, ef, None, &mut workspace.candidates, check);
        }
        let effective_ef = ef.max(beam).min(graph_n).max(1);
        let output_cap = beam.min(live_n).saturating_add(graph.added_live_count());
        let (scratch, candidates) =
            workspace.prepare_hnsw(graph_n, effective_ef, output_cap, available)?;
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
        let graph = self.partition();
        let live_n = graph.live_len();
        if live_n == 0 {
            workspace.candidates.clear();
            return Ok(Stats::default());
        }
        let graph_n = graph.graph().node_count();
        let available = self.available_workspace_bytes()?;
        if beam >= live_n || graph.is_delta_hard_exact() {
            let needed = workspace.prepare_candidates(live_n, available)?;
            if workspace
                .inner_bytes()
                .saturating_add(workspace.candidates_bytes().max(needed))
                > available
            {
                workspace.inner = None;
            }
            return graph.write_search_into(
                query,
                beam,
                ef,
                None,
                &mut workspace.candidates,
                check,
            );
        }
        let effective_ef = ef.max(beam).min(graph_n).max(1);
        let output_cap = beam.min(live_n).saturating_add(graph.added_live_count());
        let (scratch, candidates) =
            workspace.prepare_hnsw(graph_n, effective_ef, output_cap, available)?;
        graph.write_search_into(query, beam, ef, Some(scratch), candidates, check)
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
        let body = Arc::new(CachedBody::from_internal_graph_body(graph));
        metrics::routing_graph_restored(started.elapsed());
        #[cfg(feature = "benchmark")]
        {
            ::metrics::counter!("ktann.routing.graph_encoded_bytes").increment(encoded_bytes);
            ::metrics::counter!("ktann.routing.graph_decoded_bytes").increment(body.bytes);
        }
        check()?;
        let routing = RoutingGraph {
            body: Arc::clone(&body),
            working_bytes: this.working_bytes,
        };
        Ok((this.key, body, routing))
    }
}

/// Source of SoA child projections during a lockstep cold scan.
enum ChildScan {
    Cached(Arc<InternalBody>),
    Scanning(
        Box<(
            LogicalRange,
            Option<LogicalScanCursor>,
            bool,
            InternalBodyBuilder,
        )>,
    ),
}

/// Per-partition lockstep raw scan state for `(ChildEntry, GraphChunk)` ranges.
struct GraphScanState {
    expected_children: usize,
    expected_digest: [u8; 16],
    children: ChildScan,
    chunk_range: LogicalRange,
    chunk_cursor: Option<LogicalScanCursor>,
    chunk_done: bool,
}

impl GraphScanState {
    fn new(
        manifest: &IndexManifest,
        tree: &TreeKey,
        parent: PartitionKey,
        header: PartitionHeader,
        cached_children: Option<Arc<InternalBody>>,
    ) -> Result<Self> {
        let expected_children = header.entry_count() as usize;
        let children = match cached_children {
            Some(cached) => ChildScan::Cached(cached),
            None => ChildScan::Scanning(Box::new((
                LogicalRange::child_entries(manifest, tree, parent)?,
                None,
                false,
                InternalBodyBuilder::try_with_exact_capacity(
                    manifest.config().dimension(),
                    expected_children,
                )?,
            ))),
        };
        Ok(Self {
            expected_children,
            expected_digest: header.child_digest(),
            children,
            chunk_range: LogicalRange::graph_chunks(manifest, tree, parent)?,
            chunk_cursor: None,
            chunk_done: false,
        })
    }

    fn finish_children(self) -> Result<Arc<InternalBody>> {
        match self.children {
            ChildScan::Cached(body) => Ok(body),
            ChildScan::Scanning(scan) => Ok(Arc::new(
                scan.3
                    .finish(self.expected_children, self.expected_digest)?,
            )),
        }
    }
}

/// Unified lockstep `(ChildEntry, GraphChunk)` raw range scanner for cold graph
/// loads.
async fn scan_graph_states_lockstep<T: LogicalReader, C: Fn() -> Result<()> + ?Sized>(
    txn: &mut T,
    manifest: &IndexManifest,
    states: &mut [GraphScanState],
    limits: ScanLimits,
    check: &C,
    mut on_chunk: impl FnMut(usize, u32, GraphChunk) -> Result<()>,
) -> Result<()> {
    let codec = ValueCodec::for_index(manifest);
    let mut active = Vec::with_capacity(states.len() * 2);
    loop {
        active.clear();
        let mut legs = Vec::with_capacity(states.len() * 2);
        for (idx, state) in states.iter().enumerate() {
            if let ChildScan::Scanning(scan) = &state.children
                && !scan.2
            {
                active.push((idx, false));
                legs.push((&scan.0, scan.1.as_ref()));
            }
            if !state.chunk_done {
                active.push((idx, true));
                legs.push((&state.chunk_range, state.chunk_cursor.as_ref()));
            }
        }
        if active.is_empty() {
            return Ok(());
        }
        check()?;
        let (pages, ready) =
            await_observing_readiness(txn.batch_scan_raw_validated(&legs, limits)).await;
        let pages = pages?;
        drop(legs);
        if pages.len() != active.len() {
            return Err(backend());
        }
        let mut any_remaining = false;
        for (&(idx, is_chunk), (items, next)) in active.iter().zip(pages) {
            any_remaining |= next.is_some();
            let state = &mut states[idx];
            if is_chunk {
                let prefix = state.chunk_range.prefix();
                for (raw_key, raw_value) in items {
                    let ordinal = parse_raw_graph_chunk_key(prefix, &raw_key)?;
                    on_chunk(idx, ordinal, GraphChunk::decode_raw(raw_value)?)?;
                }
                state.chunk_done = next.is_none();
                state.chunk_cursor = next;
            } else if let ChildScan::Scanning(scan) = &mut state.children {
                scan.3
                    .push_raw_page(scan.0.prefix(), codec, state.expected_children, items)?;
                scan.2 = next.is_none();
                scan.1 = next;
            }
        }
        if ready && any_remaining {
            check()?;
            tokio::task::yield_now().await;
            check()?;
        }
    }
}

/// Scans `1..` validated cold graph specs in lockstep and assembles unpublished
/// [`GraphLoad`]s paired with `(cold_restore_bytes, buffered_bytes)`.
async fn scan_cold_specs<T: LogicalReader>(
    txn: &mut T,
    manifest: &IndexManifest,
    ctx: GraphContext,
    mut specs: Vec<ColdGraphSpec<'_>>,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<(Box<GraphLoad>, usize, usize)>> {
    let mut states = Vec::with_capacity(specs.len());
    let mut assemblers = Vec::with_capacity(specs.len());
    for spec in &mut specs {
        states.push(GraphScanState::new(
            manifest,
            spec.tree_key,
            spec.partition,
            spec.header,
            spec.cached_projections.take(),
        )?);
        assemblers.push(ChunkAssembler::new(
            &spec.descriptor,
            spec.descriptor.bytes as usize,
        )?);
    }
    scan_graph_states_lockstep(
        txn,
        manifest,
        &mut states,
        BODY_SCAN_LIMITS,
        check,
        |i, ordinal, chunk| assemblers[i].push_bytes(ordinal, chunk.bytes()),
    )
    .await?;
    let mut out = Vec::with_capacity(specs.len());
    for ((spec, state), assembler) in specs.into_iter().zip(states).zip(assemblers) {
        let children = state.finish_children()?;
        let encoded = assembler.finish()?;
        check()?;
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
            descriptor: spec.descriptor,
            encoded,
            working_bytes: 0,
            restore_phase_bytes: spec.restore_phase_bytes,
        });
        out.push((load, spec.cold_restore_bytes, spec.buffered_bytes));
    }
    Ok(out)
}

enum ProbeResolution {
    Warm(Arc<CachedBody>, usize),
    NeedCatchup(Arc<CachedBody>),
    Cold(Option<Arc<InternalBody>>),
}

struct ColdGraphSpec<'a> {
    tree_key: &'a TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
    cached_projections: Option<Arc<InternalBody>>,
    descriptor: GraphDescriptor,
    restore_phase_bytes: usize,
    cold_restore_bytes: usize,
    buffered_bytes: usize,
}

/// Index-scoped local-graph validation, cache classification, and load assembly.
#[derive(Clone, Copy)]
struct GraphContext {
    index: LogicalIndexId,
    parameters: Parameters,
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
            kernel: MetricKernel::new(cfg.dimension(), cfg.metric())?,
        })
    }

    fn descriptor_key(self, req: &BodyRequest<'_>) -> LogicalKey {
        LogicalKey::GraphDescriptor {
            index: self.index,
            tree_key: req.tree_key.clone(),
            partition: req.partition,
        }
    }

    fn validate_header(self, header: PartitionHeader) -> Result<()> {
        if header.level() <= 1 || header.graph_epoch() == 0 {
            return Err(corrupt());
        }
        Ok(())
    }

    fn warm_search_bytes(
        self,
        body: &CachedBody,
        graph: &InternalGraphBody,
        tree_bytes: usize,
    ) -> Result<usize> {
        let model = GraphMemoryModel::new(
            graph.graph().node_count(),
            self.kernel.dimension(),
            self.parameters.m,
        )?;
        let body_bytes = usize::try_from(body.bytes).map_err(|_| limit())?;
        let extra_out = graph
            .added_live_count()
            .checked_mul(size_of::<(PartitionKey, f64)>())
            .ok_or_else(limit)?;
        model
            .warm_search(body_bytes, tree_bytes)?
            .checked_add(extra_out)
            .ok_or_else(limit)
    }

    fn cold_preflight(
        self,
        header: PartitionHeader,
        tree_bytes: usize,
        available: usize,
    ) -> Result<()> {
        let projections =
            InternalBody::checked_bytes(header.entry_count() as usize, self.kernel.dimension())
                .ok_or_else(limit)?;
        let needed = checked_sum(&[projections, tree_bytes, 4096])?;
        if needed > available {
            return Err(limit());
        }
        Ok(())
    }

    fn classify_cached(
        self,
        hit: Option<Arc<CachedBody>>,
        req: &BodyRequest<'_>,
        available: usize,
    ) -> Result<ProbeResolution> {
        let header = *req.header;
        let tree_bytes = req.tree_key.as_bytes().len();
        let Some(body) = hit else {
            self.cold_preflight(header, tree_bytes, available)?;
            return Ok(ProbeResolution::Cold(None));
        };
        if body.epoch() == header.cache_epoch() {
            match &body.entries {
                BodyEntries::InternalGraph(graph) if graph.matches_header(header) => {
                    let warm_bytes = self.warm_search_bytes(&body, graph, tree_bytes)?;
                    if warm_bytes > available {
                        return Err(limit());
                    }
                    return Ok(ProbeResolution::Warm(body, warm_bytes));
                }
                _ if body.matches_internal_header(header) => {
                    // Same membership snapshot, newer/different `graph_epoch` or
                    // plain `Internal` upgrade: reuse live projections without
                    // scanning `ChildEntry`s.
                    let projections = body.compact_internal_body()?;
                    if projections.dimension() != self.kernel.dimension() {
                        return Err(corrupt());
                    }
                    self.cold_preflight(header, tree_bytes, available)?;
                    return Ok(ProbeResolution::Cold(Some(projections)));
                }
                _ => return Err(corrupt()),
            }
        }
        if body.can_catch_up_internal(header) {
            return Ok(ProbeResolution::NeedCatchup(body));
        }
        self.cold_preflight(header, tree_bytes, available)?;
        Ok(ProbeResolution::Cold(None))
    }

    fn build_cold_spec<'a>(
        self,
        req: &BodyRequest<'a>,
        cached_projections: Option<Arc<InternalBody>>,
        value: Option<PersistentValue>,
        available: usize,
    ) -> Result<ColdGraphSpec<'a>> {
        let Some(PersistentValue::GraphDescriptor(descriptor)) = value else {
            return Err(corrupt());
        };
        let header = *req.header;
        let live_n = header.entry_count() as usize;
        let tree_bytes = req.tree_key.as_bytes().len();
        let source = GraphSource {
            index: self.index,
            tree: req.tree_key,
            parent: req.partition,
            header,
            parameters: self.parameters,
        };
        let encoded_len = validate_descriptor_envelope(source, &descriptor)?;
        let model = GraphMemoryModel::new(
            descriptor.nodes as usize,
            self.kernel.dimension(),
            self.parameters.m,
        )?;
        let projections =
            InternalBody::checked_bytes(live_n, self.kernel.dimension()).ok_or_else(limit)?;
        let alignment_bytes = (descriptor.nodes as usize)
            .checked_mul(size_of::<u16>())
            .and_then(|v| v.checked_add(live_n.div_ceil(64) * size_of::<u64>()))
            .and_then(|v| v.checked_add(live_n.checked_mul(size_of::<u32>())?))
            .ok_or_else(limit)?;
        let restore_phase_bytes = checked_sum(&[
            model.restore_bytes(projections, encoded_len)?,
            alignment_bytes,
            tree_bytes,
            3072,
        ])?;
        let cold_restore_bytes = model.cold_restore_for_live(live_n, encoded_len, tree_bytes)?;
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
            descriptor,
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
    /// Probes `cache` once (`lookup_latest_internal_batch`), runs batched
    /// `ChildDelta` catch-up for any stale-warm entries within
    /// `CHILD_DELTA_WINDOW`, and fetches only genuinely missing
    /// `GraphDescriptor` records in one `batch_get`.
    pub(crate) async fn prepare<T: LogicalReader>(
        txn: &mut T,
        cache: &PartitionCache,
        manifest: &'a IndexManifest,
        requests: &[BodyRequest<'a>],
        working_limit: usize,
        base_retained: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Self> {
        check()?;
        let ctx = GraphContext::new(manifest)?;
        for req in requests {
            ctx.validate_header(*req.header)?;
        }
        let base_avail = working_limit.checked_sub(base_retained).ok_or_else(limit)?;
        let hits = cache.lookup_latest_internal_batch(requests.len(), |i| {
            let r = &requests[i];
            (
                CacheKeyRef::new(ctx.index, r.tree_key, r.partition, PartitionKind::Internal),
                r.header.cache_epoch(),
            )
        });

        let mut probed = Vec::with_capacity(requests.len());
        let mut catchup_positions = Vec::new();
        let mut catchup_reqs = Vec::new();
        for (pos, (req, hit)) in requests.iter().zip(hits).enumerate() {
            let res = ctx.classify_cached(hit, req, base_avail)?;
            if let ProbeResolution::NeedCatchup(ref cached) = res {
                catchup_positions.push(pos);
                catchup_reqs.push(DeltaCatchupReq {
                    tree_key: req.tree_key,
                    partition: req.partition,
                    cached_epoch: cached.epoch(),
                    snap_epoch: req.header.cache_epoch(),
                });
            }
            probed.push(res);
        }

        if !catchup_reqs.is_empty() {
            let deltas = fetch_child_deltas_batch(txn, manifest, &catchup_reqs, check).await?;
            let mut warm_installs: Vec<(CacheKey, Arc<CachedBody>)> = Vec::new();
            for (pos, delta) in catchup_positions.into_iter().zip(deltas) {
                let req = &requests[pos];
                let header = *req.header;
                let tree_bytes = req.tree_key.as_bytes().len();
                let prev = std::mem::replace(&mut probed[pos], ProbeResolution::Cold(None));
                let ProbeResolution::NeedCatchup(cached) = prev else {
                    return Err(backend());
                };
                match cached.entries() {
                    BodyEntries::InternalGraph(graph)
                        if graph.graph_epoch() == header.graph_epoch() =>
                    {
                        // Same `graph_epoch`: attach updated small overlay over
                        // shared `Arc<Base>` + `Arc<Graph>` with zero GraphChunk
                        // reads and zero full-body copy!
                        let updated_graph =
                            graph.apply_delta(&delta.net_removed, &delta.fetched_added, header)?;
                        let updated_body =
                            Arc::new(CachedBody::from_internal_graph_body(updated_graph));
                        let BodyEntries::InternalGraph(ref g) = updated_body.entries else {
                            unreachable!("just constructed InternalGraph")
                        };
                        let warm_bytes = ctx.warm_search_bytes(&updated_body, g, tree_bytes)?;
                        if warm_bytes > base_avail {
                            return Err(limit());
                        }
                        warm_installs.push((
                            CacheKey::new(
                                ctx.index,
                                req.tree_key.clone(),
                                req.partition,
                                PartitionKind::Internal,
                            ),
                            Arc::clone(&updated_body),
                        ));
                        probed[pos] = ProbeResolution::Warm(updated_body, warm_bytes);
                    }
                    _ => {
                        // Newer `graph_epoch` (or plain `Internal` cached):
                        // compact `InternalBody` from cached + deltas (zero full
                        // `ChildEntry` scan!) and fetch only the new graph records.
                        let compacted = match cached.entries() {
                            BodyEntries::InternalGraph(graph) => graph.compact_with_delta(
                                &delta.net_removed,
                                &delta.fetched_added,
                                header,
                            )?,
                            BodyEntries::Internal { body, .. } => body.apply_delta(
                                &delta.net_removed,
                                &delta.fetched_added,
                                header.entry_count() as usize,
                                header.child_digest(),
                            )?,
                            BodyEntries::Leaf { .. } => return Err(corrupt()),
                        };
                        ctx.cold_preflight(header, tree_bytes, base_avail)?;
                        probed[pos] = ProbeResolution::Cold(Some(compacted));
                    }
                }
            }
            if !warm_installs.is_empty() {
                check()?;
                cache.install_batch(warm_installs);
            }
        }

        let mut cold_keys = Vec::new();
        for (req, res) in requests.iter().zip(&probed) {
            if matches!(res, ProbeResolution::Cold(_)) {
                cold_keys.push(ctx.descriptor_key(req));
            }
        }
        let mut raw_descs = if cold_keys.is_empty() {
            Vec::new()
        } else {
            check()?;
            txn.batch_get(cold_keys).await?
        }
        .into_iter();
        let mut slots = VecDeque::with_capacity(requests.len());
        for (req, res) in requests.iter().zip(probed) {
            let slot = match res {
                ProbeResolution::Warm(body, warm_bytes) => GraphSlot::Warm(body, warm_bytes),
                ProbeResolution::Cold(projections) => {
                    let value = raw_descs.next().ok_or_else(backend)?;
                    GraphSlot::Cold(ctx.build_cold_spec(req, projections, value, base_avail)?)
                }
                ProbeResolution::NeedCatchup(_) => return Err(backend()),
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
        let mut legs = 1 + usize::from(first.cached_projections.is_none());
        let mut trailing_buf = 0_usize;
        let mut max_restore = first.cold_restore_bytes;
        let mut extra = 0_usize;
        while extra + 1 < mem.max_run {
            let Some(GraphSlot::Cold(spec)) = self.slots.get(extra) else {
                break;
            };
            legs += 1 + usize::from(spec.cached_projections.is_none());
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
    graph: InternalGraphBody,
) {
    let key = CacheKey::new(
        manifest.logical_index_id(),
        tree,
        partition,
        PartitionKind::Internal,
    );
    let body = Arc::new(CachedBody::from_internal_graph_body(graph));
    cache.install(key, body);
}
