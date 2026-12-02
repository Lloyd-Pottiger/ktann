//! Snapshot-bound graph bodies shared by exact and graph routing.

use super::*;
use crate::search::local_hnsw::{
    Candidate, GraphMemoryModel, Parameters, Workspace,
    body::InternalGraphBody,
    native_error,
    persistence::{GraphSource, validate_descriptor_envelope},
};
use crate::search::numeric::MetricKernel;
use crate::storage::keys::LogicalKey;
use crate::storage::values::{GRAPH_CHUNK_BYTES, GraphDescriptor, PersistentValue};

/// All observed incoming partition references, keyed by query-local tree ordinal.
pub(crate) type PartitionReferences = std::collections::HashSet<(u32, PartitionKey)>;

/// Query-owned reusable native HNSW workspace shared across internal visits.
///
/// Owned exclusively by one traversal and moved across blocking execution
/// boundaries without locks; reallocated only when a subsequent parent needs
/// a larger `(n, m)` capacity or a tighter memory ceiling.
#[derive(Default)]
pub(crate) struct QueryWorkspace {
    inner: Option<(Workspace, usize, usize)>,
}

impl QueryWorkspace {
    /// Returns a workspace meeting `(n, m)` within `available` bytes, reusing
    /// the existing allocation whenever it already fits.
    fn get_or_alloc(&mut self, n: usize, m: usize, available: usize) -> Result<&mut Workspace> {
        let reusable = self.inner.as_ref().is_some_and(|(ws, cap_n, cap_m)| {
            *cap_n >= n && *cap_m >= m && ws.allocated_bytes() <= available
        });
        if !reusable {
            // Drop any old workspace before allocating so peak native memory stays bounded.
            self.inner = None;
            let ws = Workspace::new(n, m, available).map_err(native_error)?;
            return Ok(&mut self.inner.insert((ws, n, m)).0);
        }
        let Some((ws, _, _)) = self.inner.as_mut() else {
            unreachable!("reusable check guarantees an initialized workspace")
        };
        Ok(ws)
    }
}

/// Inputs for one snapshot-bound internal graph routing step.
pub(crate) struct GraphRoutingRequest<'a> {
    pub(crate) body: BodyRequest<'a>,
    pub(crate) retained_bytes: usize,
    pub(crate) query: Arc<[f32]>,
    pub(crate) beam: usize,
    pub(crate) mode: crate::api::RoutingMode,
    pub(crate) tree: u32,
}

/// Candidates and returned query-owned state from one internal graph visit.
pub(crate) struct GraphRoutingOutput {
    pub(crate) candidates: Vec<(PartitionKey, f64)>,
    pub(crate) references: PartitionReferences,
    pub(crate) workspace: QueryWorkspace,
}

/// Runtime execution boundary: one snapshot, bounded owned CPU work and control.
/// Traversal owns candidate selection; the runtime owns admission and dispatch.
pub(crate) trait RoutingExecution: Sync {
    /// Per-query ceiling for retained routing state and graph work.
    fn working_byte_limit(&self) -> usize;

    fn checkpoint(&self) -> Result<()>;

    async fn route_graph<T: ReadOps>(
        &self,
        txn: &mut ReadLogicalTxn<'_, T>,
        manifest: &IndexManifest,
        request: GraphRoutingRequest<'_>,
        references: PartitionReferences,
        workspace: QueryWorkspace,
    ) -> Result<GraphRoutingOutput>;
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
    children: InternalBody,
    body_bytes: u64,
    descriptor: GraphDescriptor,
    encoded: Vec<u8>,
    working_bytes: usize,
    restore_bytes: usize,
}

/// One parent's graph held by a query. It is charged even after cache eviction.
/// Consume it before loading another parent; other query-owned state is reserved
/// by the caller through `retained_bytes`, including candidate and identity sets.
pub(crate) struct RoutingGraph {
    body: Arc<CachedBody>,
    m: usize,
    working_bytes: usize,
}

impl RoutingGraph {
    /// Validates every exposed edge, including children omitted by local top-B.
    /// The caller transfers the query's reference set into admitted CPU work so
    /// wide bodies do not occupy the async executor or require per-batch dispatch.
    pub(crate) fn validate_references(
        &self,
        tree: u32,
        references: &mut PartitionReferences,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let keys = self.children().keys();
        references.try_reserve(keys.len()).map_err(|_| limit())?;
        for (ordinal, &child) in keys.iter().enumerate() {
            if ordinal % 64 == 0 {
                check()?;
            }
            if !references.insert((tree, child)) {
                return Err(corrupt());
            }
        }
        check()
    }

    /// Complete SoA children, including those the local algorithm will not select.
    pub(crate) fn children(&self) -> &InternalBody {
        self.partition().body()
    }

    fn partition(&self) -> &InternalGraphBody {
        let BodyEntries::InternalGraph(partition) = &self.body.entries else {
            unreachable!("validated internal graph body")
        };
        partition
    }

    /// Exact routing still requires the validated graph body, but ignores adjacency.
    pub(crate) fn exact(
        self,
        query: &[f32],
        beam: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<(PartitionKey, f64)>> {
        let hits = self
            .partition()
            .exact(query, beam, self.working_bytes, check)?;
        self.map_candidates(hits, check)
    }

    /// Maps core ordinals without changing their scores or ordering.
    fn map_candidates(
        &self,
        hits: Vec<Candidate>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<(PartitionKey, f64)>> {
        let keys = self.children().keys();
        let mut output = Vec::new();
        output.try_reserve_exact(hits.len()).map_err(|_| limit())?;
        for (ordinal, Candidate { node, distance }) in hits.into_iter().enumerate() {
            if ordinal % 64 == 0 {
                check()?;
            }
            output.push((keys[node as usize], distance));
        }
        check()?;
        Ok(output)
    }

    /// Native query work; reuses `workspace` across internal visits and short-circuits
    /// `beam >= entries.len()` in pure Rust without allocating native scratch.
    pub(crate) fn search_with_workspace(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        workspace: &mut QueryWorkspace,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<(Vec<(PartitionKey, f64)>, ktann_usearch::Stats)> {
        check()?;
        let entries = self.children();
        ::metrics::histogram!("ktann.routing.effective_ef")
            .record(ef.max(beam).min(entries.len()) as f64);
        let graph = self.partition();
        if beam >= entries.len() {
            let (hits, stats) =
                graph.search_exhaustive(query, beam, ef, self.working_bytes, check)?;
            return Ok((self.map_candidates(hits, check)?, stats));
        }
        let admit_ceiling = graph.search_scratch_ceiling(query, beam, ef, self.working_bytes)?;
        let available = self
            .working_bytes
            .checked_sub(self.body.bytes as usize)
            .ok_or_else(limit)?;
        let scratch =
            workspace.get_or_alloc(entries.len(), self.m, available.min(admit_ceiling))?;
        let (hits, stats) = graph.search(query, beam, ef, self.working_bytes, scratch, check)?;
        Ok((self.map_candidates(hits, check)?, stats))
    }

    /// Convenience search with a fresh workspace for isolated graph unit tests.
    #[cfg(test)]
    pub(crate) fn search(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<(Vec<(PartitionKey, f64)>, ktann_usearch::Stats)> {
        let mut workspace = QueryWorkspace::default();
        self.search_with_workspace(query, beam, ef, &mut workspace, check)
    }

    /// Reusable private scratch for one foreground routing batch.
    pub(crate) fn write_workspace(&self) -> Result<Workspace> {
        Workspace::new(
            self.children().len(),
            self.m,
            self.working_bytes
                .checked_sub(self.body.bytes as usize)
                .ok_or_else(limit)?,
        )
        .map_err(native_error)
    }

    /// Write routing scores two to four neighbors using caller-owned scratch.
    pub(crate) fn write_search(
        &self,
        query: &[f32],
        beam: usize,
        scratch: &mut Workspace,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<(Vec<(PartitionKey, f64)>, ktann_usearch::Stats)> {
        ::metrics::histogram!("ktann.routing.effective_ef")
            .record(64.max(beam).min(self.children().len()) as f64);
        let (hits, stats) =
            self.partition()
                .search_batched(query, beam, 64, self.working_bytes, scratch, check)?;
        Ok((self.map_candidates(hits, check)?, stats))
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
            restore_bytes,
        } = *self;
        let started = std::time::Instant::now();
        let encoded_bytes = descriptor.bytes;
        let n = children.len();
        let d = kernel.dimension();
        let tree_bytes = key.tree_key.as_bytes().len();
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
            restore_bytes,
            check,
        )?;
        drop(encoded);
        let bytes = body_bytes
            .checked_add(graph.additional_bytes() as u64)
            .ok_or_else(limit)?;
        metrics::routing_graph_restored(started.elapsed());
        ::metrics::counter!("ktann.routing.graph_encoded_bytes").increment(encoded_bytes);
        ::metrics::counter!("ktann.routing.graph_decoded_bytes").increment(bytes);
        let model = GraphMemoryModel::new(n, d, parameters.m)?;
        let bytes_usize = usize::try_from(bytes).map_err(|_| limit())?;
        if model.warm_query_bytes(bytes_usize, tree_bytes)? > working_bytes {
            return Err(limit());
        }
        let body = Arc::new(CachedBody {
            epoch: header.cache_epoch(),
            bytes,
            entries: BodyEntries::InternalGraph(Box::new(graph)),
        });
        check()?;
        let routing = RoutingGraph {
            body: Arc::clone(&body),
            m: parameters.m,
            working_bytes,
        };
        Ok((key, body, routing))
    }

    /// Finishes validation and only then installs the complete body. This consumes
    /// the encoded buffer; no encoding buffer survives in a cache entry.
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

/// Reads authority and complete input from the caller's existing snapshot.
///
/// Per ADR 0019 and ADR 0029, checks `PartitionCache` by `(partition, cache_epoch)`
/// BEFORE reading `GraphDescriptor`: a warm `InternalGraph` hit returns immediately
/// with zero `GraphDescriptor` KV read and charges only warm resident/query memory
/// via [`GraphMemoryModel`]. Cache misses and projections-only upgrades read and
/// validate `GraphDescriptor` and stream `GraphChunk`s fail-closed.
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
    if header.level() <= 1
        || header.entry_count() == 0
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
                if model.warm_query_bytes(body_bytes, tree_bytes)? > working_bytes {
                    return Err(limit());
                }
                return Ok(GraphRead::Cached(RoutingGraph {
                    body,
                    m: parameters.m,
                    working_bytes,
                }));
            }
            // Exact write routing can populate SoA projections before the first
            // graph query. Upgrade that complete body without another ChildEntry scan.
            BodyEntries::Internal(internal) => {
                if internal.len() != n || internal.dimension() != d {
                    return Err(corrupt());
                }
                Some((internal.clone(), body.bytes))
            }
            BodyEntries::Leaf { .. } => return Err(corrupt()),
        },
        None => None,
    };

    if model.cold_scan_preflight_bytes(tree_bytes)? > working_bytes {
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
    let admission = model.cold_restore_admission(length, tree_bytes)?;
    if admission.total_required > working_bytes {
        return Err(limit());
    }

    let (children, body_bytes) = match cached_projections {
        Some(projections) => projections,
        None => {
            let range = LogicalRange::child_entries(manifest, tree, parent)?;
            let scan = Box::new(BodyScan {
                key: key_ref.to_owned(),
                header,
                range,
                first_page: None,
            });
            let (entries, body_bytes) = scan.read(txn, manifest, check).await?;
            let BodyEntries::Internal(children) = entries else {
                unreachable!("internal source")
            };
            (children, body_bytes)
        }
    };

    let range = LogicalRange::graph_chunks(manifest, tree, parent)?;
    let mut cursor = None;
    let mut encoded = Vec::new();
    encoded.try_reserve_exact(length).map_err(|_| limit())?;
    let mut seen_chunks = 0_u32;
    let expected_chunks = descriptor.chunks();
    loop {
        check()?;
        let page = txn.scan(&range, cursor.as_ref(), BODY_SCAN_LIMITS).await?;
        let (items, next) = page.into_parts();
        for item in items {
            let LogicalKey::GraphChunk { chunk, .. } = item.key() else {
                return Err(corrupt());
            };
            let ordinal = *chunk;
            let PersistentValue::GraphChunk(chunk) = item.into_value() else {
                return Err(corrupt());
            };
            let expected = (length - encoded.len()).min(GRAPH_CHUNK_BYTES);
            if ordinal != seen_chunks
                || seen_chunks >= expected_chunks
                || chunk.bytes().len() != expected
            {
                return Err(corrupt());
            }
            encoded.extend_from_slice(chunk.bytes());
            seen_chunks += 1;
        }
        cursor = next;
        if cursor.is_none() {
            break;
        }
    }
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
        restore_bytes: admission.restore_bytes,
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
    let bytes = CachedBody::internal_bytes(header.entry_count(), manifest.config().dimension())
        .saturating_add(graph.additional_bytes() as u64);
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
