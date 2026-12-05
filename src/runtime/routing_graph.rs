//! Foreground-owned graph loading and flat-CSR HNSW query execution shared by
//! search traversal and foreground write routing.

use std::borrow::Cow;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{AdmissionToken, OperationContext, check_control, compute::controlled_compute};
use crate::api::{Error, ErrorKind, OperationOptions, PartitionKey, Result};
use crate::search::cache::graph::{
    GraphRead, GraphRoutingOutput, GraphRoutingRequest, QueryWorkspace, RoutingGraph, read_graph,
};
use crate::search::cache::{BodyRequest, PartitionCache};
use crate::storage::backend::{Backend, ReadOps};
use crate::storage::values::IndexManifest;
use crate::storage::{LogicalReader, ReadLogicalTxn};

/// Bounds inline float-comparison work on an async worker thread for warm
/// pure-Rust HNSW routing (~1 ms cap at SIMD throughput), eliminating
/// `spawn_blocking` thread hops and child `CancellationToken` allocations on
/// typical 1M-scale serving queries while still offloading pathological high-dim
/// or high-ef searches.
const INLINE_GRAPH_MAX_FLOATS: usize = 8 * 1024 * 1024;

/// Fixed HNSW exploration width used by adaptive foreground write routing.
pub(crate) const WRITE_HNSW_EF: usize = 64;

/// Returns whether warm pure-Rust HNSW routing over a graph of `n` nodes and
/// connectivity `m` fits within the inline async-worker budget, estimating
/// actual HNSW work (`min(n, effective_ef * m) * dim`) rather than exact-scan
/// `n * dim`.
fn should_run_hnsw_inline(
    n: usize,
    m: usize,
    query_dim: usize,
    beam: usize,
    ef_search: usize,
    query_count: usize,
) -> bool {
    let est_distances = if beam >= n {
        n
    } else {
        ef_search.max(beam).saturating_mul(m).min(n)
    };
    est_distances
        .saturating_mul(query_dim)
        .saturating_mul(query_count)
        <= INLINE_GRAPH_MAX_FLOATS
}

/// Foreground admission keep-alive token carried by [`RoutingExecution`].
///
/// Search borrows the context's token with zero `Arc` clone until blocking
/// compute actually offloads; foreground writes hold an owned `'static` clone
/// across `&mut OperationContext` retry attempts.
#[derive(Clone)]
enum AdmissionKeepAlive<'a> {
    None,
    Borrowed(&'a AdmissionToken),
    Owned(AdmissionToken),
}

impl AdmissionKeepAlive<'_> {
    fn clone_token(&self) -> Option<AdmissionToken> {
        match self {
            Self::None => None,
            Self::Borrowed(token) => Some(Arc::clone(token)),
            Self::Owned(token) => Some(Arc::clone(token)),
        }
    }
}

/// Unified execution context for operation control, working-memory admission,
/// and inline-vs-offloaded partition-local HNSW routing across both search
/// traversal and foreground writes.
///
/// Search borrows options and admission directly from [`OperationContext`],
/// avoiding `Arc` clones on inline hits. Foreground writes hold an owned
/// `'static` instance across write retry attempts. Unit tests use
/// [`RoutingExecution::inline_for_tests`] to run the exact same routing logic
/// inline without spawning a runtime.
pub(crate) struct RoutingExecution<'a> {
    options: Cow<'a, OperationOptions>,
    keep_alive: AdmissionKeepAlive<'a>,
    working_bytes: usize,
    offload: bool,
    #[cfg(test)]
    graph_visits: AtomicUsize,
}

impl RoutingExecution<'static> {
    /// Constructs an inline test execution context with no blocking-pool hop.
    #[cfg(test)]
    pub(crate) fn inline_for_tests(working_bytes: usize) -> Self {
        Self {
            options: Cow::Owned(OperationOptions::default()),
            keep_alive: AdmissionKeepAlive::None,
            working_bytes,
            offload: false,
            graph_visits: AtomicUsize::new(0),
        }
    }
}

impl RoutingExecution<'_> {
    /// Returns how many local-graph internal routing visits completed through
    /// this execution context.
    #[cfg(test)]
    pub(crate) fn graph_visits(&self) -> usize {
        self.graph_visits.load(Ordering::Relaxed)
    }

    /// Resets the observed local-graph visit counter between test phases.
    #[cfg(test)]
    pub(crate) fn reset_graph_visits(&self) {
        self.graph_visits.store(0, Ordering::Relaxed);
    }

    /// Per-operation ceiling for retained routing state and graph work.
    pub(crate) const fn working_byte_limit(&self) -> usize {
        self.working_bytes
    }

    /// Checks caller cancellation and deadline before advancing bounded work.
    pub(crate) fn checkpoint(&self) -> Result<()> {
        check_control(self.options.as_ref())
    }

    /// Runs bounded synchronous graph work off the Tokio executor while
    /// retaining foreground admission and cancelling if the caller drops.
    async fn run_compute<T: Send + 'static>(
        &self,
        work: impl FnOnce(&(dyn Fn() -> Result<()> + Sync)) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.checkpoint()?;
        controlled_compute(
            self.options.as_ref().clone(),
            self.keep_alive.clone_token(),
            move |options| {
                let check = || check_control(options);
                work(&check)
            },
        )
        .await
    }

    /// Loads one local graph through the query's snapshot, executing bounded
    /// warm HNSW searches inline on the Tokio worker and fusing cold
    /// restoration + HNSW search into one blocking task before publishing into
    /// `cache`.
    pub(crate) async fn route_graph<T: ReadOps>(
        &self,
        txn: &mut ReadLogicalTxn<'_, T>,
        cache: &PartitionCache,
        manifest: &IndexManifest,
        request: GraphRoutingRequest<'_>,
        workspace: QueryWorkspace,
    ) -> Result<GraphRoutingOutput> {
        let GraphRoutingRequest {
            body,
            retained_bytes,
            query,
            beam,
            ef_search,
        } = request;
        let check = || self.checkpoint();
        let input = read_graph(
            txn,
            cache,
            manifest,
            body,
            self.working_bytes,
            retained_bytes,
            &check,
        )
        .await?;
        let output = match input {
            GraphRead::Cached(graph)
                if !self.offload || can_run_inline(&graph, query.len(), beam, ef_search) =>
            {
                self.checkpoint()?;
                execute_graph_routing(graph, &query, beam, ef_search, workspace, &check)?
            }
            GraphRead::Cached(graph) => {
                self.run_compute(move |check| {
                    execute_graph_routing(graph, &query, beam, ef_search, workspace, check)
                })
                .await?
            }
            GraphRead::Load(load) => {
                // Drop any prior parent's workspace before cold restoration so peak
                // scratch memory stays strictly within `working_byte_limit`.
                drop(workspace);
                let execute = move |check: &(dyn Fn() -> Result<()> + Sync)| {
                    let (key, body, graph) = load.restore_uninstalled(check)?;
                    let output = execute_graph_routing(
                        graph,
                        &query,
                        beam,
                        ef_search,
                        QueryWorkspace::default(),
                        check,
                    )?;
                    Ok((key, body, output))
                };
                let (key, body, output) = if !self.offload {
                    execute(&check)?
                } else {
                    self.run_compute(execute).await?
                };
                self.checkpoint()?;
                cache.install(key, body);
                output
            }
        };
        #[cfg(test)]
        self.graph_visits.fetch_add(1, Ordering::Relaxed);
        Ok(output)
    }

    /// Loads one local graph through a write transaction's snapshot and routes
    /// `members` (`(member_index, repetitions)`) against `routings`, executing
    /// bounded warm batches inline and fusing cold restoration + routing into
    /// one blocking task before publishing into `cache`.
    #[expect(
        clippy::too_many_arguments,
        reason = "grouped write graph routing inputs avoid per-wave wrapper allocation"
    )]
    pub(crate) async fn route_write_graph<R: LogicalReader>(
        &self,
        reader: &mut R,
        cache: &PartitionCache,
        manifest: &IndexManifest,
        body: BodyRequest<'_>,
        retained_bytes: usize,
        routings: &[&[f32]],
        members: &[(usize, usize)],
        beam: usize,
        mut workspace: QueryWorkspace,
        candidate_buf: &mut Vec<(PartitionKey, f64)>,
        mut on_hit: impl FnMut(usize, usize, PartitionKey, f64),
    ) -> Result<(RoutingGraph, QueryWorkspace)> {
        let check = || self.checkpoint();
        let input = read_graph(
            reader,
            cache,
            manifest,
            body,
            self.working_bytes,
            retained_bytes,
            &check,
        )
        .await?;
        let dimension = manifest.config().dimension();
        match input {
            GraphRead::Cached(graph)
                if !self.offload
                    || should_run_hnsw_inline(
                        graph.children().len(),
                        graph.connectivity(),
                        dimension,
                        beam,
                        WRITE_HNSW_EF,
                        members.len(),
                    ) =>
            {
                self.checkpoint()?;
                for &(member, repetitions) in members {
                    graph.write_search_with_workspace(
                        routings[member],
                        beam,
                        WRITE_HNSW_EF,
                        &mut workspace,
                        candidate_buf,
                        &check,
                    )?;
                    for &(child, distance) in candidate_buf.iter() {
                        on_hit(member, repetitions, child, distance);
                    }
                }
                Ok((graph, workspace))
            }
            input => {
                // Drop any prior inline workspace before cold restoration so
                // peak scratch stays strictly within `working_bytes`, while
                // reusing it when offloading a warm cached batch.
                let mut scratch = if matches!(input, GraphRead::Cached(_)) {
                    workspace
                } else {
                    drop(workspace);
                    QueryWorkspace::default()
                };
                let limit = || Error::new(ErrorKind::LimitExceeded);
                let mut packed_queries = Vec::new();
                packed_queries
                    .try_reserve_exact(members.len().checked_mul(dimension).ok_or_else(limit)?)
                    .map_err(|_| limit())?;
                let mut member_specs = Vec::new();
                member_specs
                    .try_reserve_exact(members.len())
                    .map_err(|_| limit())?;
                for &(member, repetitions) in members {
                    packed_queries.extend_from_slice(routings[member]);
                    member_specs.push((member, repetitions));
                }
                let execute = move |check: &(dyn Fn() -> Result<()> + Sync)| {
                    let (installed, graph) = match input {
                        GraphRead::Cached(graph) => (None, graph),
                        GraphRead::Load(load) => {
                            let (key, cached_body, graph) = load.restore_uninstalled(check)?;
                            (Some((key, cached_body)), graph)
                        }
                    };
                    let mut all_hits = Vec::new();
                    all_hits
                        .try_reserve_exact(member_specs.len())
                        .map_err(|_| limit())?;
                    for (slot, &(member, repetitions)) in member_specs.iter().enumerate() {
                        let start = slot * dimension;
                        let query = &packed_queries[start..start + dimension];
                        let mut hits = Vec::new();
                        let _stats = graph.write_search_with_workspace(
                            query,
                            beam,
                            WRITE_HNSW_EF,
                            &mut scratch,
                            &mut hits,
                            check,
                        )?;
                        all_hits.push((member, repetitions, hits));
                    }
                    Ok((installed, graph, scratch, all_hits))
                };
                let (installed, graph, scratch, search_hits) = if !self.offload {
                    execute(&check)?
                } else {
                    self.run_compute(execute).await?
                };
                if let Some((key, cached_body)) = installed {
                    self.checkpoint()?;
                    cache.install(key, cached_body);
                }
                for (member, repetitions, hits) in search_hits {
                    for (child, distance) in hits {
                        on_hit(member, repetitions, child, distance);
                    }
                }
                Ok((graph, scratch))
            }
        }
    }
}

impl<B: Backend> OperationContext<B> {
    /// Builds a borrowed traversal execution context without cloning the
    /// foreground admission token or operation options.
    pub(crate) fn search_execution(&self) -> RoutingExecution<'_> {
        RoutingExecution {
            options: Cow::Borrowed(&self.options),
            keep_alive: self
                .admission
                .as_ref()
                .map_or(AdmissionKeepAlive::None, AdmissionKeepAlive::Borrowed),
            working_bytes: self.routing_working_bytes,
            offload: true,
            #[cfg(test)]
            graph_visits: AtomicUsize::new(0),
        }
    }

    /// Builds an owned routing execution context for foreground writes that
    /// survives across `&mut OperationContext` retry attempts.
    pub(crate) fn write_routing_control(&self) -> RoutingExecution<'static> {
        RoutingExecution {
            options: Cow::Owned(self.options.clone()),
            keep_alive: self
                .admission
                .clone()
                .map_or(AdmissionKeepAlive::None, AdmissionKeepAlive::Owned),
            working_bytes: self.routing_working_bytes,
            offload: true,
            #[cfg(test)]
            graph_visits: AtomicUsize::new(0),
        }
    }
}

fn can_run_inline(graph: &RoutingGraph, query_dim: usize, beam: usize, ef_search: usize) -> bool {
    should_run_hnsw_inline(
        graph.children().len(),
        graph.connectivity(),
        query_dim,
        beam,
        ef_search,
        1,
    )
}

fn execute_graph_routing(
    graph: RoutingGraph,
    query: &[f32],
    beam: usize,
    ef_search: usize,
    mut workspace: QueryWorkspace,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<GraphRoutingOutput> {
    #[cfg(feature = "benchmark")]
    let started = std::time::Instant::now();
    let (candidates, stats) =
        graph.search_with_workspace(query, beam, ef_search, &mut workspace, check)?;
    #[cfg(feature = "benchmark")]
    {
        ::metrics::counter!("ktann.routing.distances").increment(stats.distances as u64);
        ::metrics::counter!("ktann.routing.graph_visits").increment(stats.visits as u64);
        ::metrics::histogram!("ktann.routing.compute_seconds")
            .record(started.elapsed().as_secs_f64());
    }
    #[cfg(not(feature = "benchmark"))]
    let _ = stats;
    Ok(GraphRoutingOutput {
        candidates,
        workspace,
    })
}
