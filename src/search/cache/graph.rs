//! Snapshot-bound internal graph bodies for local HNSW routing and shared SoA projections.

use super::*;
use crate::search::local_hnsw::{
    GraphMemoryModel, Parameters, Stats, Workspace,
    body::InternalGraphBody,
    persistence::{GraphSource, validate_descriptor_envelope},
};
use crate::search::numeric::MetricKernel;
use crate::storage::keys::LogicalKey;
use crate::storage::values::{
    GRAPH_CHUNK_BYTES, GraphDescriptor, PersistentValue, requires_persisted_graph,
};

/// Canonical persistent wire tag for [`PersistentValue::GraphChunk`] (`0x13`).
const TAG_GRAPH_CHUNK: u8 = 0x13;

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
    /// the existing allocation whenever it already fits.
    fn get_or_alloc(&mut self, n: usize, ef: usize, available: usize) -> Result<&mut Workspace> {
        let reusable = self
            .inner
            .as_ref()
            .is_some_and(|ws| ws.max_nodes() >= n && ws.allocated_bytes() <= available);
        if !reusable {
            // Drop any old workspace before allocating so peak scratch stays bounded.
            self.inner = None;
            let ws = Workspace::new(n, ef)?;
            if ws.allocated_bytes() > available {
                return Err(limit());
            }
            return Ok(self.inner.insert(ws));
        }
        let Some(ws) = self.inner.as_mut() else {
            unreachable!("reusable check guarantees an initialized workspace")
        };
        Ok(ws)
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
        let effective_ef = ef.max(beam).min(entries.len());
        #[cfg(feature = "benchmark")]
        ::metrics::histogram!("ktann.routing.search_effective_ef").record(effective_ef as f64);
        let graph = self.partition();
        let mut candidates = Vec::new();
        if beam >= entries.len() {
            let stats = graph.search_exhaustive_into(query, beam, ef, &mut candidates, check)?;
            return Ok((candidates, stats));
        }
        let available = self
            .working_bytes
            .checked_sub(self.body.bytes as usize)
            .ok_or_else(limit)?;
        let scratch = workspace.get_or_alloc(entries.len(), effective_ef.max(1), available)?;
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

    /// Reusable private `ef`-sized scratch for one foreground routing batch.
    pub(crate) fn write_workspace(&self, beam: usize) -> Result<Workspace> {
        let n = self.children().len();
        let ef = 64_usize.max(beam).min(n).max(1);
        let available = self
            .working_bytes
            .checked_sub(self.body.bytes as usize)
            .ok_or_else(limit)?;
        let ws = Workspace::new(n, ef)?;
        if ws.allocated_bytes() > available {
            return Err(limit());
        }
        Ok(ws)
    }

    /// Ensures `workspace` can serve foreground write routing on this graph
    /// within its remaining working-byte budget, reusing it when possible.
    pub(crate) fn reuse_write_workspace<'a>(
        &self,
        beam: usize,
        slot: &'a mut Option<Workspace>,
    ) -> Result<&'a mut Workspace> {
        let n = self.children().len();
        let ef = 64_usize.max(beam).min(n).max(1);
        let available = self
            .working_bytes
            .checked_sub(self.body.bytes as usize)
            .ok_or_else(limit)?;
        let reusable = slot
            .as_ref()
            .is_some_and(|ws| ws.max_nodes() >= n && ws.allocated_bytes() <= available);
        if !reusable {
            *slot = None;
            let ws = Workspace::new(n, ef)?;
            if ws.allocated_bytes() > available {
                return Err(limit());
            }
            return Ok(slot.insert(ws));
        }
        let Some(ws) = slot.as_mut() else {
            unreachable!("reusable check guarantees an initialized workspace")
        };
        Ok(ws)
    }

    /// Write routing using caller-owned scratch, writing candidates directly
    /// into `out` without allocating an intermediate `Vec<Candidate>`.
    pub(crate) fn write_search_into(
        &self,
        query: &[f32],
        beam: usize,
        scratch: &mut Workspace,
        out: &mut Vec<(PartitionKey, f64)>,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Stats> {
        #[cfg(feature = "benchmark")]
        ::metrics::histogram!("ktann.routing.write_effective_ef")
            .record(64.max(beam).min(self.children().len()) as f64);
        self.partition()
            .write_search_into(query, beam, 64, scratch, out, check)
    }

    /// Write routing returning an owned candidate vector for offloaded batches.
    pub(crate) fn write_search(
        &self,
        query: &[f32],
        beam: usize,
        scratch: &mut Workspace,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<(Vec<(PartitionKey, f64)>, Stats)> {
        let mut out = Vec::new();
        let stats = self.write_search_into(query, beam, scratch, &mut out, check)?;
        Ok((out, stats))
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

/// Validates one raw `GraphChunk` key against its range prefix, returning the
/// big-endian `u32` chunk ordinal without allocating a `LogicalKey`.
fn parse_raw_graph_chunk_key(prefix: &[u8], raw_key: &[u8]) -> Result<u32> {
    let suffix = raw_key.strip_prefix(prefix).ok_or_else(corrupt)?;
    let bytes: [u8; 4] = suffix.try_into().map_err(|_| corrupt())?;
    Ok(u32::from_be_bytes(bytes))
}

/// Validates one raw `GraphChunk` value envelope (`[0x13][len: u32 BE][payload]`)
/// and borrows its payload slice without allocating a `GraphChunk` wrapper.
fn decode_raw_graph_chunk_value(raw_value: &[u8]) -> Result<&[u8]> {
    if raw_value.len() < 5 || raw_value[0] != TAG_GRAPH_CHUNK {
        return Err(corrupt());
    }
    let len_bytes: [u8; 4] = raw_value[1..5].try_into().map_err(|_| corrupt())?;
    let payload_len = u32::from_be_bytes(len_bytes) as usize;
    if payload_len == 0 || payload_len > GRAPH_CHUNK_BYTES || raw_value.len() != 5 + payload_len {
        return Err(corrupt());
    }
    Ok(&raw_value[5..])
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
                Some((Arc::clone(internal), body.bytes))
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

    let chunk_range = LogicalRange::graph_chunks(manifest, tree, parent)?;
    let expected_chunks = descriptor.chunks();
    let mut encoded = Vec::new();
    encoded.try_reserve_exact(length).map_err(|_| limit())?;
    let mut seen_chunks = 0_u32;

    let (children, body_bytes) = match cached_projections {
        Some(projections) => {
            let mut chunk_cursor = None;
            loop {
                check()?;
                let (items, next) = txn
                    .scan_raw_validated(&chunk_range, chunk_cursor.as_ref(), BODY_SCAN_LIMITS)
                    .await?;
                append_raw_chunks(
                    chunk_range.prefix(),
                    items,
                    length,
                    expected_chunks,
                    &mut seen_chunks,
                    &mut encoded,
                )?;
                chunk_cursor = next;
                if chunk_cursor.is_none() {
                    break;
                }
            }
            projections
        }
        None => {
            // Pipeline ChildEntry and GraphChunk raw scans concurrently in
            // lockstep so cold graph loads save an entire KV round-trip.
            let child_range = LogicalRange::child_entries(manifest, tree, parent)?;
            let codec = ValueCodec::for_index(manifest);
            let initial_items = n.min(BODY_SCAN_LIMITS.item_limit);
            let mut child_keys = Vec::with_capacity(initial_items);
            let mut child_centroids = Vec::with_capacity(initial_items.saturating_mul(d));
            let mut child_dispersions = Vec::new();
            let mut child_cursor = None;
            let mut child_done = false;
            let mut chunk_cursor = None;
            let mut chunk_done = false;

            while !child_done || !chunk_done {
                check()?;
                if !child_done && !chunk_done {
                    let legs = [
                        (&child_range, child_cursor.as_ref()),
                        (&chunk_range, chunk_cursor.as_ref()),
                    ];
                    let pages = txn
                        .batch_scan_raw_validated(&legs, BODY_SCAN_LIMITS)
                        .await?;
                    let mut pages = pages.into_iter();
                    let (child_items, next_child) =
                        pages.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
                    let (chunk_items, next_chunk) =
                        pages.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
                    append_raw_children(
                        child_range.prefix(),
                        codec,
                        d,
                        n,
                        child_items,
                        &mut child_keys,
                        &mut child_centroids,
                        &mut child_dispersions,
                    )?;
                    append_raw_chunks(
                        chunk_range.prefix(),
                        chunk_items,
                        length,
                        expected_chunks,
                        &mut seen_chunks,
                        &mut encoded,
                    )?;
                    child_cursor = next_child;
                    child_done = child_cursor.is_none();
                    chunk_cursor = next_chunk;
                    chunk_done = chunk_cursor.is_none();
                } else if !child_done {
                    let (child_items, next_child) = txn
                        .scan_raw_validated(&child_range, child_cursor.as_ref(), BODY_SCAN_LIMITS)
                        .await?;
                    append_raw_children(
                        child_range.prefix(),
                        codec,
                        d,
                        n,
                        child_items,
                        &mut child_keys,
                        &mut child_centroids,
                        &mut child_dispersions,
                    )?;
                    child_cursor = next_child;
                    child_done = child_cursor.is_none();
                } else {
                    let (chunk_items, next_chunk) = txn
                        .scan_raw_validated(&chunk_range, chunk_cursor.as_ref(), BODY_SCAN_LIMITS)
                        .await?;
                    append_raw_chunks(
                        chunk_range.prefix(),
                        chunk_items,
                        length,
                        expected_chunks,
                        &mut seen_chunks,
                        &mut encoded,
                    )?;
                    chunk_cursor = next_chunk;
                    chunk_done = chunk_cursor.is_none();
                }
            }

            if child_keys.len() != n {
                return Err(corrupt());
            }
            let body = InternalBody::from_parts(d, child_keys, child_centroids, child_dispersions);
            let bytes = (size_of::<CachedBody>() as u64).saturating_add(body.heap_bytes() as u64);
            (Arc::new(body), bytes)
        }
    };

    if seen_chunks != expected_chunks || encoded.len() != length {
        return Err(corrupt());
    }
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

#[expect(
    clippy::too_many_arguments,
    reason = "decodes one raw ChildEntry scan page directly into SoA buffers"
)]
fn append_raw_children(
    prefix: &[u8],
    codec: ValueCodec<'_>,
    dimension: usize,
    expected_count: usize,
    items: Vec<(Bytes, Bytes)>,
    keys: &mut Vec<PartitionKey>,
    centroids: &mut Vec<f32>,
    dispersions: &mut Vec<f64>,
) -> Result<()> {
    for (raw_key, raw_value) in items {
        if keys.len() >= expected_count {
            return Err(corrupt());
        }
        let child = parse_raw_child_key(prefix, &raw_key)?;
        let start = centroids.len();
        centroids.resize(start + dimension, 0.0_f32);
        let dispersion = codec.decode_child_entry_into(
            child,
            raw_value,
            &mut centroids[start..start + dimension],
        )?;
        let index = keys.len();
        keys.push(child);
        push_lazy_dispersion(dispersions, index, dispersion);
    }
    Ok(())
}

fn append_raw_chunks(
    prefix: &[u8],
    items: Vec<(Bytes, Bytes)>,
    total_length: usize,
    expected_chunks: u32,
    seen_chunks: &mut u32,
    encoded: &mut Vec<u8>,
) -> Result<()> {
    for (raw_key, raw_value) in items {
        let ordinal = parse_raw_graph_chunk_key(prefix, &raw_key)?;
        let payload = decode_raw_graph_chunk_value(&raw_value)?;
        let expected = (total_length - encoded.len()).min(GRAPH_CHUNK_BYTES);
        if ordinal != *seen_chunks || *seen_chunks >= expected_chunks || payload.len() != expected {
            return Err(corrupt());
        }
        encoded.extend_from_slice(payload);
        *seen_chunks += 1;
    }
    Ok(())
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
