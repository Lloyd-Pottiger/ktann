//! Foreground-owned graph loading and flat-CSR HNSW query execution shared by
//! search traversal and foreground write routing.

use std::borrow::Cow;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{
    AdmissionToken, LazyAdmission, OperationContext, check_control, compute::controlled_compute,
};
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

/// Borrowed read metadata and workspace threaded into [`RoutingExecution::execute_graph_read`].
struct GraphReadContext<'a> {
    cache: &'a PartitionCache,
    manifest: &'a IndexManifest,
    body: BodyRequest<'a>,
    retained_bytes: usize,
    workspace: QueryWorkspace,
}

/// Borrowed wave inputs and reusable scratch for foreground write routing over
/// one local-graph body.
pub(crate) struct WriteGraphWave<'a> {
    pub(crate) body: BodyRequest<'a>,
    pub(crate) retained_bytes: usize,
    pub(crate) routings: &'a [&'a [f32]],
    pub(crate) members: &'a [(usize, usize)],
    pub(crate) beam: usize,
    pub(crate) workspace: QueryWorkspace,
}

/// Borrowed search-routing inputs avoiding `Arc<[f32]>` allocation on inline hits.
pub(crate) struct SearchGraphRequest<'a> {
    pub(crate) body: BodyRequest<'a>,
    pub(crate) retained_bytes: usize,
    pub(crate) query: &'a [f32],
    pub(crate) beam: usize,
    pub(crate) ef_search: usize,
}

/// Foreground admission handoff attached to a [`RoutingExecution`].
enum ExecutionAdmission<'a> {
    None,
    Owned(AdmissionToken),
    Lazy(&'a dyn LazyAdmission),
}

/// Unified execution context for operation control, working-memory admission,
/// and inline-vs-offloaded partition-local HNSW routing across both search
/// traversal and foreground writes.
///
/// Search borrows options and lazily promotes the foreground admission handle
/// only when blocking compute is actually scheduled, avoiding `Arc` clones and
/// heap allocations on inline hits. Foreground writes hold an owned `'static`
/// instance across write retry attempts. Unit tests use
/// [`RoutingExecution::inline_for_tests`] to run the exact same routing logic
/// inline without spawning a runtime.
pub(crate) struct RoutingExecution<'a> {
    options: Cow<'a, OperationOptions>,
    admission: ExecutionAdmission<'a>,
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
            admission: ExecutionAdmission::None,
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
    /// lazily promoting and retaining foreground admission and cancelling if
    /// the caller drops.
    async fn run_compute<T: Send + 'static>(
        &self,
        work: impl FnOnce(&(dyn Fn() -> Result<()> + Sync)) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.checkpoint()?;
        let keep_alive = match &self.admission {
            ExecutionAdmission::None => None,
            ExecutionAdmission::Owned(token) => Some(Arc::clone(token)),
            ExecutionAdmission::Lazy(provider) => provider.promote_admission(),
        };
        controlled_compute(self.options.as_ref().clone(), keep_alive, move |options| {
            let check = || check_control(options);
            work(&check)
        })
        .await
    }

    /// Loads one local graph through `reader` and resolves whether execution
    /// stays inline on the current task (on warm inline-sized hits or when
    /// offloading is disabled) or runs on the blocking pool, publishing any
    /// cold-restored body into `cache` after checking caller control.
    async fn execute_graph_read<R, S, T, F>(
        &self,
        reader: &mut R,
        ctx: GraphReadContext<'_>,
        state: S,
        can_inline: impl FnOnce(&RoutingGraph) -> bool,
        run_inline: impl FnOnce(
            S,
            RoutingGraph,
            QueryWorkspace,
            &(dyn Fn() -> Result<()> + Sync),
        ) -> Result<T>,
        prepare_offload: impl FnOnce(S) -> Result<F>,
    ) -> Result<T>
    where
        R: LogicalReader,
        T: Send + 'static,
        F: FnOnce(RoutingGraph, QueryWorkspace, &(dyn Fn() -> Result<()> + Sync)) -> Result<T>
            + Send
            + 'static,
    {
        let check = || self.checkpoint();
        let input = read_graph(
            reader,
            ctx.cache,
            ctx.manifest,
            ctx.body,
            self.working_bytes,
            ctx.retained_bytes,
            &check,
        )
        .await?;
        match input {
            GraphRead::Cached(graph) if !self.offload || can_inline(&graph) => {
                self.checkpoint()?;
                run_inline(state, graph, ctx.workspace, &check)
            }
            GraphRead::Load(load) if !self.offload => {
                let (key, cached_body, graph) = load.restore_uninstalled(&check)?;
                let output = run_inline(state, graph, ctx.workspace, &check)?;
                self.checkpoint()?;
                ctx.cache.install(key, cached_body);
                Ok(output)
            }
            input => {
                // Keep `ctx.workspace` reusable across cold graph loads;
                // `RoutingGraph::prepare_workspace` enforces `working_bytes`
                // and drops or reallocates only if it no longer fits.
                let scratch = ctx.workspace;
                let work = prepare_offload(state)?;
                let (installed, output) = self
                    .run_compute(move |check| {
                        let (installed, graph) = match input {
                            GraphRead::Cached(graph) => (None, graph),
                            GraphRead::Load(load) => {
                                let (key, cached_body, graph) = load.restore_uninstalled(check)?;
                                (Some((key, cached_body)), graph)
                            }
                        };
                        let output = work(graph, scratch, check)?;
                        Ok((installed, output))
                    })
                    .await?;
                if let Some((key, cached_body)) = installed {
                    self.checkpoint()?;
                    ctx.cache.install(key, cached_body);
                }
                Ok(output)
            }
        }
    }

    /// Loads one local graph through the query's snapshot, borrowing `query`
    /// without allocating `Arc<[f32]>` on inline hits and fusing cold
    /// restoration + HNSW search into one blocking task before publishing into
    /// `cache`.
    pub(crate) async fn route_search_graph<T: ReadOps>(
        &self,
        txn: &mut ReadLogicalTxn<'_, T>,
        cache: &PartitionCache,
        manifest: &IndexManifest,
        request: SearchGraphRequest<'_>,
        workspace: QueryWorkspace,
    ) -> Result<GraphRoutingOutput> {
        let SearchGraphRequest {
            body,
            retained_bytes,
            query,
            beam,
            ef_search,
        } = request;
        let query_dim = query.len();
        let output = self
            .execute_graph_read(
                txn,
                GraphReadContext {
                    cache,
                    manifest,
                    body,
                    retained_bytes,
                    workspace,
                },
                query,
                |graph| {
                    should_run_hnsw_inline(
                        graph.children().len(),
                        graph.connectivity(),
                        query_dim,
                        beam,
                        ef_search,
                        1,
                    )
                },
                |query, graph, workspace, check| {
                    execute_graph_routing(graph, query, beam, ef_search, workspace, check)
                },
                |query| {
                    let query: Arc<[f32]> = Arc::from(query);
                    Ok(
                        move |graph, scratch, check: &(dyn Fn() -> Result<()> + Sync)| {
                            execute_graph_routing(graph, &query, beam, ef_search, scratch, check)
                        },
                    )
                },
            )
            .await?;
        #[cfg(test)]
        self.graph_visits.fetch_add(1, Ordering::Relaxed);
        Ok(output)
    }

    /// Compatibility entry point accepting [`GraphRoutingRequest`] for
    /// `search::cache::graph::tests`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by search::cache::graph::tests until GraphRoutingRequest borrows &[f32]"
        )
    )]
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
        self.route_search_graph(
            txn,
            cache,
            manifest,
            SearchGraphRequest {
                body,
                retained_bytes,
                query: &query,
                beam,
                ef_search,
            },
            workspace,
        )
        .await
    }

    /// Loads one local graph through a write transaction's snapshot and routes
    /// `wave.members` (`(member_index, repetitions)`) against `wave.routings`,
    /// executing bounded warm batches inline and fusing cold restoration +
    /// routing into one blocking task before publishing into `cache`.
    pub(crate) async fn route_write_graph<R: LogicalReader>(
        &self,
        reader: &mut R,
        cache: &PartitionCache,
        manifest: &IndexManifest,
        wave: WriteGraphWave<'_>,
        candidate_buf: &mut Vec<(PartitionKey, f64)>,
        mut on_hit: impl FnMut(usize, usize, PartitionKey, f64),
    ) -> Result<(RoutingGraph, QueryWorkspace)> {
        let WriteGraphWave {
            body,
            retained_bytes,
            routings,
            members,
            beam,
            workspace,
        } = wave;
        let dimension = manifest.config().dimension();
        let (graph, workspace, offloaded_hits) = self
            .execute_graph_read(
                reader,
                GraphReadContext {
                    cache,
                    manifest,
                    body,
                    retained_bytes,
                    workspace,
                },
                (),
                |graph| {
                    should_run_hnsw_inline(
                        graph.children().len(),
                        graph.connectivity(),
                        dimension,
                        beam,
                        WRITE_HNSW_EF,
                        members.len(),
                    )
                },
                |(), graph, mut workspace, check| {
                    for &(member, repetitions) in members {
                        graph.write_search_with_workspace(
                            routings[member],
                            beam,
                            WRITE_HNSW_EF,
                            &mut workspace,
                            candidate_buf,
                            check,
                        )?;
                        for &(child, distance) in candidate_buf.iter() {
                            on_hit(member, repetitions, child, distance);
                        }
                    }
                    Ok((graph, workspace, None))
                },
                |()| {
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
                    Ok(
                        move |graph: RoutingGraph,
                              mut scratch: QueryWorkspace,
                              check: &(dyn Fn() -> Result<()> + Sync)| {
                            let mut flat_hits = Vec::new();
                            let mut hit_counts = Vec::new();
                            hit_counts
                                .try_reserve_exact(member_specs.len())
                                .map_err(|_| limit())?;
                            let mut local_buf = Vec::new();
                            for (slot, &(member, repetitions)) in member_specs.iter().enumerate() {
                                let start = slot * dimension;
                                let query = &packed_queries[start..start + dimension];
                                let _stats = graph.write_search_with_workspace(
                                    query,
                                    beam,
                                    WRITE_HNSW_EF,
                                    &mut scratch,
                                    &mut local_buf,
                                    check,
                                )?;
                                hit_counts.push((member, repetitions, local_buf.len()));
                                flat_hits.extend_from_slice(&local_buf);
                            }
                            Ok((graph, scratch, Some((hit_counts, flat_hits))))
                        },
                    )
                },
            )
            .await?;
        if let Some((hit_counts, flat_hits)) = offloaded_hits {
            let mut cursor = 0_usize;
            for (member, repetitions, count) in hit_counts {
                for &(child, distance) in &flat_hits[cursor..cursor + count] {
                    on_hit(member, repetitions, child, distance);
                }
                cursor += count;
            }
        }
        Ok((graph, workspace))
    }
}

impl<B: Backend> OperationContext<B> {
    /// Builds a borrowed traversal execution context without cloning operation
    /// options or eagerly promoting the stack-resident foreground admission.
    pub(crate) fn search_execution(&self) -> RoutingExecution<'_> {
        RoutingExecution {
            options: Cow::Borrowed(&self.options),
            admission: ExecutionAdmission::Lazy(self),
            working_bytes: self.routing_working_bytes(),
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
            admission: self
                .admission_token()
                .map_or(ExecutionAdmission::None, ExecutionAdmission::Owned),
            working_bytes: self.routing_working_bytes(),
            offload: true,
            #[cfg(test)]
            graph_visits: AtomicUsize::new(0),
        }
    }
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
