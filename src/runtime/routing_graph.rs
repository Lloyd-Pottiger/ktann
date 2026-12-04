//! Foreground-owned graph loading and flat-CSR HNSW query execution for traversal.

use std::any::Any;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{OperationContext, check_control, compute::controlled_compute};
use crate::api::{OperationOptions, Result};
use crate::search::cache::PartitionCache;
use crate::search::cache::graph::{
    GraphRead, GraphRoutingOutput, GraphRoutingRequest, QueryWorkspace, RoutingGraph, read_graph,
};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{Backend, ReadOps};
use crate::storage::values::IndexManifest;

/// Warm internal bodies strictly below this child count run inline without a
/// `spawn_blocking` hop when total float work also stays within the cap.
const INLINE_GRAPH_MAX_NODES: usize = 256;

/// Bounds inline float-comparison work on an async worker thread (~100 µs cap).
const INLINE_GRAPH_MAX_FLOATS: usize = 256 * 1024;

/// Concrete execution context for traversal control, working-memory admission,
/// and off-executor local-graph HNSW work.
///
/// Production search constructs this from [`OperationContext`], retaining the
/// foreground admission handle through actual blocking-task exit. Unit tests
/// use [`SearchExecution::inline_for_tests`] to execute the exact same routing
/// logic inline without spawning a runtime.
pub(crate) struct SearchExecution {
    options: OperationOptions,
    keep_alive: Option<Arc<dyn Any + Send + Sync>>,
    working_bytes: usize,
    offload: bool,
    #[cfg(test)]
    graph_visits: AtomicUsize,
}

impl SearchExecution {
    /// Constructs an inline test execution context with no blocking-pool hop.
    #[cfg(test)]
    pub(crate) fn inline_for_tests(working_bytes: usize) -> Self {
        Self {
            options: OperationOptions::default(),
            keep_alive: None,
            working_bytes,
            offload: false,
            graph_visits: AtomicUsize::new(0),
        }
    }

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

    /// Per-query ceiling for retained routing state and graph work.
    pub(crate) const fn working_byte_limit(&self) -> usize {
        self.working_bytes
    }

    /// Checks caller cancellation and deadline before advancing bounded work.
    pub(crate) fn checkpoint(&self) -> Result<()> {
        check_control(&self.options)
    }

    /// Loads one local graph through the query's snapshot, executing small warm
    /// parents inline and fusing cold restoration + HNSW search into one
    /// blocking task before publishing into `cache`.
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
        let input = read_graph(
            txn,
            cache,
            manifest,
            body,
            self.working_bytes,
            retained_bytes,
            &|| self.checkpoint(),
        )
        .await?;
        let output = match input {
            GraphRead::Cached(graph) => {
                self.checkpoint()?;
                if !self.offload || can_run_inline(&graph, query.len(), beam) {
                    execute_graph_routing(graph, &query, beam, ef_search, workspace, &|| {
                        self.checkpoint()
                    })?
                } else {
                    controlled_compute(
                        self.options.clone(),
                        self.keep_alive.clone(),
                        move |options| {
                            execute_graph_routing(
                                graph,
                                &query,
                                beam,
                                ef_search,
                                workspace,
                                &|| check_control(options),
                            )
                        },
                    )
                    .await?
                }
            }
            GraphRead::Load(load) => {
                // Drop any prior parent's workspace before cold restoration so peak
                // scratch memory stays strictly within `working_byte_limit`.
                drop(workspace);
                let (key, body, output) = if !self.offload {
                    let check = || self.checkpoint();
                    let (key, body, graph) = load.restore_uninstalled(&check)?;
                    let output = execute_graph_routing(
                        graph,
                        &query,
                        beam,
                        ef_search,
                        QueryWorkspace::default(),
                        &check,
                    )?;
                    (key, body, output)
                } else {
                    controlled_compute(
                        self.options.clone(),
                        self.keep_alive.clone(),
                        move |options| {
                            let check = || check_control(options);
                            let (key, body, graph) = load.restore_uninstalled(&check)?;
                            let output = execute_graph_routing(
                                graph,
                                &query,
                                beam,
                                ef_search,
                                QueryWorkspace::default(),
                                &check,
                            )?;
                            Ok((key, body, output))
                        },
                    )
                    .await?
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
}

impl<B: Backend> OperationContext<B> {
    /// Builds a concrete traversal execution context sharing this operation's
    /// control options, foreground admission keep-alive, and working-byte limit.
    pub(crate) fn search_execution(&self) -> SearchExecution {
        SearchExecution {
            options: self.options.clone(),
            keep_alive: self
                .cpu_admission
                .clone()
                .map(|admission| admission as Arc<dyn Any + Send + Sync>),
            working_bytes: self.routing_working_bytes,
            offload: true,
            #[cfg(test)]
            graph_visits: AtomicUsize::new(0),
        }
    }
}

fn can_run_inline(graph: &RoutingGraph, query_dim: usize, beam: usize) -> bool {
    let n = graph.children().len();
    let floats = n.saturating_mul(query_dim);
    (n < INLINE_GRAPH_MAX_NODES || beam >= n) && floats <= INLINE_GRAPH_MAX_FLOATS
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
