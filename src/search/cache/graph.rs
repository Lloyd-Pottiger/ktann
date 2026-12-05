//! Snapshot-bound internal graph bodies for local HNSW routing and shared SoA projections.

use super::*;
use crate::search::local_hnsw::{
    GraphMemoryModel, Parameters, Stats, Workspace,
    body::InternalGraphBody,
    persistence::{GraphSource, validate_descriptor_envelope},
};
use crate::search::numeric::MetricKernel;
use crate::storage::keys::{LogicalKey, parse_raw_graph_chunk_key};
use crate::storage::values::{
    GRAPH_CHUNK_BYTES, GraphChunk, GraphDescriptor, PersistentValue, requires_persisted_graph,
};

/// Query-owned reusable `ef`-sized HNSW workspace shared across internal visits.
///
/// Owned exclusively by one traversal and moved across blocking execution
/// boundaries without locks; reallocated only when a subsequent parent needs
/// a larger node bitset or a tighter memory ceiling.
#[derive(Default)]
pub(crate) struct QueryWorkspace {
    inner: Option<Workspace>,
}

impl QueryWorkspace {
    /// Returns a workspace meeting `(n, ef)` within `available` bytes, reusing
    /// the existing allocation whenever it already fits or dropping it before
    /// allocating a fresh one so peak scratch stays within `available`.
    fn get_or_alloc(&mut self, n: usize, ef: usize, available: usize) -> Result<&mut Workspace> {
        let reusable = self
            .inner
            .as_ref()
            .is_some_and(|ws| ws.max_nodes() >= n && ws.allocated_bytes() <= available);
        if !reusable {
            self.inner = None;
            let ws = Workspace::new(n, ef)?;
            if ws.allocated_bytes() > available {
                return Err(limit());
            }
            return Ok(self.inner.insert(ws));
        }
        self.inner.as_mut().ok_or_else(limit)
    }
}

/// Inputs for one snapshot-bound internal HNSW routing step.
pub(crate) struct GraphRoutingRequest<'a> {
    pub(crate) body: BodyRequest<'a>,
    pub(crate) retained_bytes: usize,
    pub(crate) query: Arc<[f32]>,
    pub(crate) beam: usize,
    pub(crate) ef_search: usize,
}

/// Candidates and returned query-owned scratch from one internal graph visit.
pub(crate) struct GraphRoutingOutput {
    pub(crate) candidates: Vec<(PartitionKey, f64)>,
    pub(crate) workspace: QueryWorkspace,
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
    encoded: Vec<u8>,
    working_bytes: usize,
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

    fn prepare_workspace<'a>(
        &self,
        beam: usize,
        ef: usize,
        workspace: &'a mut QueryWorkspace,
    ) -> Result<&'a mut Workspace> {
        let n = self.children().len();
        let effective_ef = ef.max(beam).min(n).max(1);
        let available = self.available_workspace_bytes()?;
        workspace.get_or_alloc(n, effective_ef, available)
    }

    /// Pure-Rust CSR query work; reuses `workspace` across internal visits,
    /// short-circuits `beam >= entries.len()` without allocating scratch, and
    /// writes mapped `(PartitionKey, f64)` candidates directly without an
    /// intermediate `Vec<Candidate>` allocation.
    pub(crate) fn search_with_workspace(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        workspace: &mut QueryWorkspace,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<(Vec<(PartitionKey, f64)>, Stats)> {
        check()?;
        let entries = self.children();
        #[cfg(feature = "benchmark")]
        ::metrics::histogram!("ktann.routing.search_effective_ef")
            .record(ef.max(beam).min(entries.len()) as f64);
        let graph = self.partition();
        let mut candidates = Vec::new();
        if beam >= entries.len() {
            let stats = graph.search_exhaustive_into(query, beam, ef, &mut candidates, check)?;
            return Ok((candidates, stats));
        }
        let scratch = self.prepare_workspace(beam, ef, workspace)?;
        let stats = graph.search_into(query, beam, ef, scratch, &mut candidates, check)?;
        Ok((candidates, stats))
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
        self.search_with_workspace(query, beam, ef, &mut workspace, check)
    }

    /// Foreground write routing using caller-owned [`QueryWorkspace`], writing
    /// candidates directly into `out` without allocating an intermediate
    /// `Vec<Candidate>`.
    pub(crate) fn write_search_with_workspace(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        workspace: &mut QueryWorkspace,
        out: &mut Vec<(PartitionKey, f64)>,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Stats> {
        let scratch = self.prepare_workspace(beam, ef, workspace)?;
        self.partition()
            .write_search_into(query, beam, ef, scratch, out, check)
    }
}

impl GraphLoad {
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
    struct ChildScanState {
        range: LogicalRange,
        cursor: Option<LogicalScanCursor>,
        done: bool,
        builder: InternalBodyBuilder,
    }

    enum ChildSource {
        Cached(Arc<InternalBody>),
        Scanning(Box<ChildScanState>),
    }

    let dim = manifest.config().dimension();
    let codec = ValueCodec::for_index(manifest);
    let mut children = match cached_children {
        Some(cached) => ChildSource::Cached(cached),
        None => ChildSource::Scanning(Box::new(ChildScanState {
            range: LogicalRange::child_entries(manifest, tree, parent)?,
            cursor: None,
            done: false,
            builder: InternalBodyBuilder::new(dim, expected_children.min(limits.item_limit)),
        })),
    };
    let chunk_range = LogicalRange::graph_chunks(manifest, tree, parent)?;
    let mut chunk_cursor = None;
    let mut chunk_done = false;

    loop {
        let child_done = match &children {
            ChildSource::Cached(_) => true,
            ChildSource::Scanning(scan) => scan.done,
        };
        if child_done && chunk_done {
            break;
        }
        check()?;
        let (child_page, chunk_page) = match (&children, chunk_done) {
            (ChildSource::Scanning(scan), false) if !scan.done => {
                let legs = [
                    (&scan.range, scan.cursor.as_ref()),
                    (&chunk_range, chunk_cursor.as_ref()),
                ];
                let mut pages = txn
                    .batch_scan_raw_validated(&legs, limits)
                    .await?
                    .into_iter();
                let child_page = pages.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
                let chunk_page = pages.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
                (Some(child_page), Some(chunk_page))
            }
            (ChildSource::Scanning(scan), true) if !scan.done => {
                let page = txn
                    .scan_raw_validated(&scan.range, scan.cursor.as_ref(), limits)
                    .await?;
                (Some(page), None)
            }
            (_, false) => {
                let page = txn
                    .scan_raw_validated(&chunk_range, chunk_cursor.as_ref(), limits)
                    .await?;
                (None, Some(page))
            }
            (_, true) => break,
        };
        if let (Some((items, next)), ChildSource::Scanning(scan)) = (child_page, &mut children) {
            scan.builder
                .push_raw_page(scan.range.prefix(), codec, expected_children, items)?;
            scan.cursor = next;
            scan.done = scan.cursor.is_none();
        }
        if let Some((items, next)) = chunk_page {
            let prefix = chunk_range.prefix();
            for (raw_key, raw_value) in items {
                let ordinal = parse_raw_graph_chunk_key(prefix, &raw_key)?;
                let chunk = GraphChunk::decode_raw(raw_value)?;
                on_chunk(ordinal, chunk)?;
            }
            chunk_cursor = next;
            chunk_done = chunk_cursor.is_none();
        }
    }

    match children {
        ChildSource::Cached(cached) => Ok(cached),
        ChildSource::Scanning(scan) => Ok(Arc::new(scan.builder.finish(expected_children)?)),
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
    let parameters = manifest
        .config()
        .local_graph()
        .ok_or_else(Error::invalid_argument)?
        .parameters();
    let index = manifest.logical_index_id();
    let BodyRequest {
        tree_key: tree,
        partition: parent,
        header,
    } = request;
    let header = *header;
    if !requires_persisted_graph(header.level(), header.entry_count())
        || header.entry_count() > manifest.config().max_internal_partition_entries() + 2
    {
        return Err(corrupt());
    }
    let n = header.entry_count() as usize;
    let d = manifest.config().dimension();
    let kernel = MetricKernel::new(d, manifest.config().metric())?;
    let working_bytes = working_bytes
        .checked_sub(retained_bytes)
        .ok_or_else(limit)?;
    let tree_bytes = tree.as_bytes().len();
    let model = GraphMemoryModel::new(n, d, parameters.m)?;

    // ADR 0019 #2d: probe the shared cache by snapshot Header epoch before
    // issuing a GraphDescriptor KV read.
    let key_ref = CacheKeyRef::new(index, tree, parent, PartitionKind::Internal);
    let cached_projections = match cache.lookup_ref(key_ref, header.cache_epoch()) {
        Some(body) => match &body.entries {
            BodyEntries::InternalGraph(graph) => {
                if !graph.matches_header(header) {
                    return Err(corrupt());
                }
                let body_bytes = usize::try_from(body.bytes).map_err(|_| limit())?;
                if model.warm_search(body_bytes, tree_bytes)? > working_bytes {
                    return Err(limit());
                }
                return Ok(GraphRead::Cached(RoutingGraph {
                    body,
                    working_bytes,
                }));
            }
            // Exact routing can populate SoA projections before the first
            // graph query. Upgrade that complete body by sharing its Arc<InternalBody>
            // with zero centroid copy and without another ChildEntry scan.
            BodyEntries::Internal(internal) => {
                if internal.len() != n || internal.dimension() != d {
                    return Err(corrupt());
                }
                Some(Arc::clone(internal))
            }
            BodyEntries::Leaf { .. } => return Err(corrupt()),
        },
        None => None,
    };

    if model.cold_preflight(tree_bytes)? > working_bytes {
        return Err(limit());
    }
    check()?;
    let Some(PersistentValue::GraphDescriptor(descriptor)) = txn
        .get(LogicalKey::GraphDescriptor {
            index,
            tree_key: tree.clone(),
            partition: parent,
        })
        .await?
    else {
        return Err(corrupt());
    };
    let source = GraphSource {
        index,
        tree,
        parent,
        header,
        parameters,
    };
    let length = validate_descriptor_envelope(source, n, &descriptor)?;
    if model.cold_restore(length, tree_bytes)? > working_bytes {
        return Err(limit());
    }

    let expected_chunks = descriptor.chunks();
    let mut encoded = Vec::new();
    encoded.try_reserve_exact(length).map_err(|_| limit())?;
    let mut seen_chunks = 0_u32;

    let children = scan_internal_and_graph_chunks(
        txn,
        manifest,
        tree,
        parent,
        n,
        cached_projections,
        BODY_SCAN_LIMITS,
        check,
        |ordinal, chunk| {
            let payload = chunk.bytes();
            let remaining = length.checked_sub(encoded.len()).ok_or_else(corrupt)?;
            let expected = remaining.min(GRAPH_CHUNK_BYTES);
            if ordinal != seen_chunks || seen_chunks >= expected_chunks || payload.len() != expected
            {
                return Err(corrupt());
            }
            encoded.extend_from_slice(payload);
            seen_chunks += 1;
            Ok(())
        },
    )
    .await?;

    if seen_chunks != expected_chunks || encoded.len() != length {
        return Err(corrupt());
    }
    let body_bytes = (size_of::<CachedBody>() as u64).saturating_add(children.heap_bytes() as u64);
    check()?;
    Ok(GraphRead::Load(Box::new(GraphLoad {
        key: key_ref.to_owned(),
        header,
        parameters,
        kernel,
        children,
        body_bytes,
        descriptor,
        encoded,
        working_bytes,
    })))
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
