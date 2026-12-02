//! Foreground-owned graph loading and native query execution, ready for traversal.

use super::{OperationContext, check_control, compute::controlled_compute};
use crate::api::{Result, RoutingMode};
use crate::search::cache::graph::{
    GraphRead, GraphRoutingOutput, GraphRoutingRequest, PartitionReferences, QueryWorkspace,
    RoutingGraph, read_graph,
};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{Backend, ReadOps};
use crate::storage::values::IndexManifest;

/// Warm internal bodies strictly below this child count run inline without a
/// `spawn_blocking` hop when total float work also stays within the cap.
const INLINE_GRAPH_MAX_NODES: usize = 256;

/// Bounds inline float-comparison work on an async worker thread (~100 µs cap).
const INLINE_GRAPH_MAX_FLOATS: usize = 256 * 1024;

fn can_run_inline(graph: &RoutingGraph, query_dim: usize, beam: usize) -> bool {
    let n = graph.children().len();
    let floats = n.saturating_mul(query_dim);
    (n < INLINE_GRAPH_MAX_NODES || beam >= n) && floats <= INLINE_GRAPH_MAX_FLOATS
}

#[expect(
    clippy::too_many_arguments,
    reason = "self-contained routing execution shared by inline, offloaded, and fused cold paths"
)]
fn execute_graph_routing(
    graph: RoutingGraph,
    query: &[f32],
    beam: usize,
    mode: RoutingMode,
    tree: u32,
    mut references: PartitionReferences,
    mut workspace: QueryWorkspace,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<GraphRoutingOutput> {
    graph.validate_references(tree, &mut references, check)?;
    let started = std::time::Instant::now();
    let candidates = match mode {
        RoutingMode::PartitionLocalHnsw { ef_search } => {
            let (hits, stats) =
                graph.search_with_workspace(query, beam, ef_search, &mut workspace, check)?;
            ::metrics::counter!("ktann.routing.distances").increment(stats.distances as u64);
            ::metrics::counter!("ktann.routing.graph_visits").increment(stats.visits as u64);
            hits
        }
        RoutingMode::Exact => {
            let count = graph.children().len();
            let hits = graph.exact(query, beam, check)?;
            ::metrics::counter!("ktann.routing.distances").increment(count as u64);
            hits
        }
    };
    ::metrics::histogram!("ktann.routing.compute_seconds").record(started.elapsed().as_secs_f64());
    Ok(GraphRoutingOutput {
        candidates,
        references,
        workspace,
    })
}

impl<B: Backend> crate::search::cache::graph::RoutingExecution for OperationContext<B> {
    fn working_byte_limit(&self) -> usize {
        self.routing_working_bytes
    }

    fn checkpoint(&self) -> Result<()> {
        self.checkpoint()
    }

    /// Loads through the query's snapshot, executing small warm parents inline
    /// and fusing cold restoration + routing into a single blocking task.
    async fn route_graph<T: ReadOps>(
        &self,
        txn: &mut ReadLogicalTxn<'_, T>,
        manifest: &IndexManifest,
        request: GraphRoutingRequest<'_>,
        references: PartitionReferences,
        workspace: QueryWorkspace,
    ) -> Result<GraphRoutingOutput> {
        let admission = self.cpu_admission.as_ref().expect("search CPU admission");
        let GraphRoutingRequest {
            body,
            retained_bytes,
            query,
            beam,
            mode,
            tree,
        } = request;
        let input = read_graph(
            txn,
            &self.partition_cache,
            manifest,
            body,
            admission.inner.config.routing_working_bytes(),
            retained_bytes,
            &|| self.checkpoint(),
        )
        .await?;
        match input {
            GraphRead::Cached(graph) => {
                self.checkpoint()?;
                if can_run_inline(&graph, query.len(), beam) {
                    return execute_graph_routing(
                        graph,
                        &query,
                        beam,
                        mode,
                        tree,
                        references,
                        workspace,
                        &|| self.checkpoint(),
                    );
                }
                controlled_compute(self.options.clone(), admission.clone(), move |options| {
                    execute_graph_routing(
                        graph,
                        &query,
                        beam,
                        mode,
                        tree,
                        references,
                        workspace,
                        &|| check_control(options),
                    )
                })
                .await
            }
            GraphRead::Load(load) => {
                let cache = self.partition_cache();
                // Drop any prior parent's workspace before cold restoration so peak
                // native memory stays strictly within `working_byte_limit`.
                drop(workspace);
                controlled_compute(self.options.clone(), admission.clone(), move |options| {
                    let check = || check_control(options);
                    let graph = load.restore(&cache, &check)?;
                    execute_graph_routing(
                        graph,
                        &query,
                        beam,
                        mode,
                        tree,
                        references,
                        QueryWorkspace::default(),
                        &check,
                    )
                })
                .await
            }
        }
    }
}
