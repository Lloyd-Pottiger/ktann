//! Decoupled internal graph bodies for local HNSW routing, `ChildDelta` catch-up,
//! and shared SoA projections.
//!
//! Coordinates [`PartitionCache`] probes (`lookup_batch`),
//! skipping `GraphDescriptor` and `GraphChunk` KV reads on exact warm hits and
//! on `ChildDelta` catch-up at unchanged `graph_epoch` (attaching an updated
//! small overlay over shared `Arc<InternalBody>` + `Arc<Graph>`). When
//! `header.graph_epoch() > cached.graph_epoch()`, compacts projections from the
//! cached body + deltas and scans only the new graph records. Cold loads
//! pipeline the `ChildEntry` scan and the graph record scan (`GraphDescriptor`
//! first, then `GraphChunk`s) in lockstep while asserting homomorphic
//! `child_digest` fail-closed; working memory is admitted from Header-derived
//! [`GraphShapeBound`]s, so no read precedes the first scan wave.

use std::collections::VecDeque;
use std::sync::Arc;

use bytes::Bytes;

use super::*;
use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::observe::metrics;
use crate::search::local_hnsw::{
    ColdRestoreBytes, GraphMemoryModel, Parameters, SearchMode, Stats, Workspace,
    body::InternalGraphBody,
    persistence::{ChunkAssembler, GraphShapeBound, GraphSource, VerifiedGraphPayload},
};
use crate::search::numeric::MetricKernel;
use crate::search::rabitq::CentroidQuery;
use crate::storage::backend::ScanLimits;
use crate::storage::keys::{TreeKey, parse_raw_graph_record_key};
use crate::storage::values::{
    GraphChunk, GraphDescriptor, IndexManifest, PartitionHeader, ValueCodec,
};
use crate::storage::{LogicalRange, LogicalReader, LogicalScanCursor};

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
        let BodyEntries::InternalGraph(partition) = self.body.entries() else {
            unreachable!("validated internal graph body")
        };
        partition
    }

    fn available_workspace_bytes(&self) -> Result<usize> {
        let body_bytes = usize::try_from(self.body.bytes()).map_err(|_| limit())?;
        self.working_bytes.checked_sub(body_bytes).ok_or_else(limit)
    }

    /// Routes `query` over this parent's live children in `mode`, reusing
    /// `workspace` and writing into `workspace.candidates()`.
    ///
    /// The `beam >= live_len` and `Δ_hard` Exact fallbacks allocate no HNSW
    /// scratch.
    pub(crate) fn search_with_workspace(
        &self,
        query: &CentroidQuery,
        beam: usize,
        ef: usize,
        mode: SearchMode,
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
        if mode == SearchMode::Query {
            ::metrics::histogram!("ktann.routing.search_effective_ef")
                .record(ef.max(beam).min(live_n) as f64);
        }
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
            return graph.search_into(
                query,
                beam,
                ef,
                mode,
                None,
                &mut workspace.candidates,
                check,
            );
        }
        let effective_ef = ef.max(beam).min(graph_n).max(1);
        let output_cap = beam.min(live_n).saturating_add(graph.added_live_count());
        let (scratch, candidates) =
            workspace.prepare_hnsw(graph_n, effective_ef, output_cap, available)?;
        graph.search_into(query, beam, ef, mode, Some(scratch), candidates, check)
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
        let encoded_bytes = this.encoded.as_bytes().len() as u64;
        let source = GraphSource {
            index: this.key.index(),
            tree: this.key.tree_key(),
            parent: this.key.partition(),
            header: this.header,
            parameters: this.parameters,
        };
        let graph = InternalGraphBody::restore_from_bytes(
            this.children,
            this.kernel,
            source,
            &this.encoded,
            check,
        )?;
        drop(this.encoded);
        let body = Arc::new(CachedBody::from_internal_graph_body(graph));
        metrics::routing_graph_restored(started.elapsed());
        #[cfg(feature = "benchmark")]
        {
            ::metrics::counter!("ktann.routing.graph_encoded_bytes").increment(encoded_bytes);
            ::metrics::counter!("ktann.routing.graph_decoded_bytes").increment(body.bytes());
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

/// Persisted graph records consumed in key order from one graph record scan.
enum GraphRecords<'a> {
    /// Awaiting the leading `GraphDescriptor`, which must fit the admitted bound.
    Descriptor(GraphSource<'a>, GraphShapeBound),
    /// Assembling the contiguous `GraphChunk`s the descriptor announced.
    Chunks(Box<ChunkAssembler>),
}

impl GraphRecords<'_> {
    /// Consumes one raw record from a scan whose inclusive start is `descriptor_key`.
    fn push(&mut self, descriptor_key: &[u8], raw_key: &[u8], raw_value: Bytes) -> Result<()> {
        match (
            parse_raw_graph_record_key(descriptor_key, raw_key)?,
            &mut *self,
        ) {
            (None, Self::Descriptor(source, bound)) => {
                let chunks = ChunkAssembler::bounded(
                    *source,
                    *bound,
                    GraphDescriptor::decode_raw(raw_value)?,
                )?;
                *self = Self::Chunks(Box::new(chunks));
                Ok(())
            }
            (Some(ordinal), Self::Chunks(chunks)) => {
                chunks.push_bytes(ordinal, GraphChunk::decode_raw(raw_value)?.bytes())
            }
            _ => Err(corrupt()),
        }
    }

    fn finish(self) -> Result<VerifiedGraphPayload> {
        match self {
            Self::Chunks(chunks) => chunks.finish(),
            Self::Descriptor(..) => Err(corrupt()),
        }
    }
}

/// Per-partition lockstep raw scan state for the `ChildEntry` range and the
/// graph record range.
struct GraphScanState<'a> {
    expected_children: usize,
    expected_digest: [u8; 16],
    children: ChildScan,
    graph_range: LogicalRange,
    graph_cursor: Option<LogicalScanCursor>,
    graph_done: bool,
    graph: GraphRecords<'a>,
}

impl<'a> GraphScanState<'a> {
    fn new(
        manifest: &IndexManifest,
        source: GraphSource<'a>,
        cached_children: Option<Arc<InternalBody>>,
        bound: GraphShapeBound,
    ) -> Result<Self> {
        let header = source.header;
        let expected_children = header.entry_count() as usize;
        let children = match cached_children {
            Some(cached) => ChildScan::Cached(cached),
            None => ChildScan::Scanning(Box::new((
                LogicalRange::child_entries(manifest, source.tree, source.parent)?,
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
            graph_range: LogicalRange::graph_records(manifest, source.tree, source.parent)?,
            graph_cursor: None,
            graph_done: false,
            graph: GraphRecords::Descriptor(source, bound),
        })
    }

    /// Completes the scan, returning the validated child projections and the
    /// checksum-verified topology payload.
    fn finish(self) -> Result<(Arc<InternalBody>, VerifiedGraphPayload)> {
        let children = match self.children {
            ChildScan::Cached(body) => body,
            ChildScan::Scanning(scan) => Arc::new(
                scan.3
                    .finish(self.expected_children, self.expected_digest)?,
            ),
        };
        Ok((children, self.graph.finish()?))
    }
}

/// Unified lockstep `ChildEntry` and graph record raw range scanner for cold
/// graph loads.
async fn scan_graph_states_lockstep<T: LogicalReader, C: Fn() -> Result<()> + ?Sized>(
    txn: &mut T,
    manifest: &IndexManifest,
    states: &mut [GraphScanState<'_>],
    limits: ScanLimits,
    check: &C,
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
            if !state.graph_done {
                active.push((idx, true));
                legs.push((&state.graph_range, state.graph_cursor.as_ref()));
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
        for (&(idx, is_graph), (items, next)) in active.iter().zip(pages) {
            any_remaining |= next.is_some();
            let state = &mut states[idx];
            if is_graph {
                let descriptor_key = state.graph_range.prefix();
                for (raw_key, raw_value) in items {
                    state.graph.push(descriptor_key, &raw_key, raw_value)?;
                }
                state.graph_done = next.is_none();
                state.graph_cursor = next;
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
/// [`GraphLoad`]s paired with `(peak cold-restore bytes, buffered bytes)`.
async fn scan_cold_specs<T: LogicalReader>(
    txn: &mut T,
    manifest: &IndexManifest,
    ctx: GraphContext,
    specs: Vec<ColdGraphSpec<'_>>,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<(Box<GraphLoad>, usize, usize)>> {
    let mut states = Vec::with_capacity(specs.len());
    let mut pending = Vec::with_capacity(specs.len());
    for spec in specs {
        let source = GraphSource {
            index: ctx.index,
            tree: spec.tree_key,
            parent: spec.partition,
            header: spec.header,
            parameters: ctx.parameters,
        };
        states.push(GraphScanState::new(
            manifest,
            source,
            spec.cached_projections,
            spec.bound,
        )?);
        let key = CacheKeyRef::new(
            ctx.index,
            spec.tree_key,
            spec.partition,
            PartitionKind::Internal,
        )
        .to_owned();
        pending.push((key, spec.header, spec.restore, spec.buffered_bytes));
    }
    scan_graph_states_lockstep(txn, manifest, &mut states, BODY_SCAN_LIMITS, check).await?;
    let mut out = Vec::with_capacity(states.len());
    for (state, (key, header, restore, buffered_bytes)) in states.into_iter().zip(pending) {
        let (children, encoded) = state.finish()?;
        check()?;
        let load = Box::new(GraphLoad {
            key,
            header,
            parameters: ctx.parameters,
            kernel: ctx.kernel,
            children,
            encoded,
            working_bytes: 0,
            restore_phase_bytes: restore.restore_phase,
        });
        out.push((load, restore.peak, buffered_bytes));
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
    bound: GraphShapeBound,
    restore: ColdRestoreBytes,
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
        let body_bytes = usize::try_from(body.bytes()).map_err(|_| limit())?;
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
            match body.entries() {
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
        available: usize,
    ) -> Result<ColdGraphSpec<'a>> {
        let header = *req.header;
        let live_n = header.entry_count() as usize;
        let tree_bytes = req.tree_key.as_bytes().len();
        let bound = GraphShapeBound::for_header(header, self.parameters.m)?;
        let encoded_len = bound.encoded_len;
        let model = GraphMemoryModel::new(bound.nodes, self.kernel.dimension(), self.parameters.m)?;
        let restore = model.cold_restore_for_live(live_n, encoded_len, tree_bytes)?;
        if restore.peak > available {
            return Err(limit());
        }
        let projections =
            InternalBody::checked_bytes(live_n, self.kernel.dimension()).ok_or_else(limit)?;
        let buffered_bytes = checked_sum(&[projections, encoded_len, tree_bytes, 1024])?;
        Ok(ColdGraphSpec {
            tree_key: req.tree_key,
            partition: req.partition,
            header,
            cached_projections,
            bound,
            restore,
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
    /// Probes `cache` once (`lookup_batch`), runs batched
    /// `ChildDelta` catch-up for any stale-warm entries within
    /// `CHILD_DELTA_WINDOW`, and admits cold loads from Header-derived bounds
    /// without reading any graph record.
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
        let hits = cache.lookup_batch(requests.len(), |i| {
            let r = &requests[i];
            (
                CacheKeyRef::new(ctx.index, r.tree_key, r.partition, PartitionKind::Internal),
                r.header.cache_epoch(),
            )
        });

        let mut probed = Vec::with_capacity(requests.len());
        let mut stale_positions = Vec::new();
        let mut stale = Vec::new();
        for (pos, (req, hit)) in requests.iter().zip(hits).enumerate() {
            let res = ctx.classify_cached(hit, req, base_avail)?;
            if let ProbeResolution::NeedCatchup(cached) = &res {
                stale_positions.push(pos);
                stale.push(CatchUp {
                    tree_key: req.tree_key,
                    partition: req.partition,
                    header: *req.header,
                    cached: Arc::clone(cached),
                });
            }
            probed.push(res);
        }

        if !stale.is_empty() {
            let updated = catch_up_bodies(txn, manifest, &stale, check).await?;
            let mut warm_installs: Vec<(CacheKey, Arc<CachedBody>)> = Vec::new();
            for ((pos, item), body) in stale_positions.into_iter().zip(&stale).zip(updated) {
                let tree_bytes = item.tree_key.as_bytes().len();
                probed[pos] = match body.entries() {
                    // Same `graph_epoch`: the advanced overlay shares the cached
                    // `Arc<InternalBody>` and `Arc<Graph>`, so no GraphChunk is read.
                    BodyEntries::InternalGraph(graph) => {
                        let warm_bytes = ctx.warm_search_bytes(&body, graph, tree_bytes)?;
                        if warm_bytes > base_avail {
                            return Err(limit());
                        }
                        warm_installs.push((
                            CacheKey::new(
                                ctx.index,
                                item.tree_key.clone(),
                                item.partition,
                                PartitionKind::Internal,
                            ),
                            Arc::clone(&body),
                        ));
                        ProbeResolution::Warm(body, warm_bytes)
                    }
                    // Newer `graph_epoch` or a plain `Internal` body: reuse the
                    // advanced projections and fetch only the new graph records.
                    _ => {
                        ctx.cold_preflight(item.header, tree_bytes, base_avail)?;
                        ProbeResolution::Cold(Some(body.compact_internal_body()?))
                    }
                };
            }
            if !warm_installs.is_empty() {
                check()?;
                cache.install_batch(warm_installs);
            }
        }

        let mut slots = VecDeque::with_capacity(requests.len());
        for (req, res) in requests.iter().zip(probed) {
            let slot = match res {
                ProbeResolution::Warm(body, warm_bytes) => GraphSlot::Warm(body, warm_bytes),
                ProbeResolution::Cold(projections) => {
                    GraphSlot::Cold(ctx.build_cold_spec(req, projections, base_avail)?)
                }
                // Every catch-up was resolved in place after its batched wave.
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
        if checked_sum(&[mem.retained_now, first.restore.peak])? > mem.working_limit {
            return Err(limit());
        }
        let mut legs = 1 + usize::from(first.cached_projections.is_none());
        let mut trailing_buf = 0_usize;
        let mut max_restore = first.restore.peak;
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
            let next_restore = max_restore.max(spec.restore.peak);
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
