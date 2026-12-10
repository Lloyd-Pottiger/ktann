//! Foreground-owned inline/offloaded graph restoration and flat-CSR HNSW query
//! execution shared by search traversal and foreground write routing.
//!
//! Warm pure-Rust HNSW queries whose estimated distance work fits within
//! `INLINE_GRAPH_MAX_FLOATS` run inline on the Tokio worker without
//! `spawn_blocking` hops; larger warm queries and cold graph restorations
//! offload through [`controlled_compute`] while preserving `OwnedAdmission`
//! until exit and reusing query-private `QueryWorkspace` scratch.

use std::borrow::Cow;
use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use super::{
    AdmissionToken, LazyAdmission, OperationContext, check_control, compute::controlled_compute,
};
use crate::api::{Error, ErrorKind, OperationOptions, PartitionKey, Result};
use crate::search::cache::PartitionCache;
use crate::search::cache::graph::{GraphRead, QueryWorkspace, RoutingGraph};
use crate::search::local_hnsw::SearchMode;
use crate::search::rabitq::CentroidQuery;
use crate::storage::backend::Backend;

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
/// instance across write retry attempts.
pub(crate) struct RoutingExecution<'a> {
    options: Cow<'a, OperationOptions>,
    admission: ExecutionAdmission<'a>,
    working_bytes: usize,
}

impl RoutingExecution<'static> {
    /// Builds a maintenance execution context with optional shutdown
    /// cancellation, bounded working-memory budget, and no foreground
    /// admission.
    pub(crate) fn for_maintenance(
        working_bytes: usize,
        cancel: Option<&CancellationToken>,
    ) -> Self {
        let mut options = OperationOptions::default();
        if let Some(token) = cancel {
            options = options.with_cancellation(token.clone());
        }
        Self {
            options: Cow::Owned(options),
            admission: ExecutionAdmission::None,
            working_bytes,
        }
    }

    /// Constructs a test execution context with default operation options and
    /// no foreground admission, running the production inline/offload policy.
    #[cfg(test)]
    pub(crate) fn for_tests(working_bytes: usize) -> Self {
        Self {
            options: Cow::Owned(OperationOptions::default()),
            admission: ExecutionAdmission::None,
            working_bytes,
        }
    }
}

impl RoutingExecution<'_> {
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

    /// Executes one admitted [`GraphRead`] inline (on warm inline-sized hits)
    /// or on the blocking pool, dropping any
    /// retained [`QueryWorkspace`] ahead of cold restoration whenever keeping
    /// it would exceed `load.restore_headroom_bytes()`, and publishing any
    /// restored body into `cache` after checking caller control.
    #[expect(
        clippy::too_many_arguments,
        reason = "unified inline/offload graph execution binds cache, admitted read, workspace, caller state, and dispatch closures"
    )]
    async fn execute_prefetched_graph<S, T, F>(
        &self,
        cache: &PartitionCache,
        input: GraphRead,
        mut workspace: QueryWorkspace,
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
        T: Send + 'static,
        F: FnOnce(RoutingGraph, QueryWorkspace, &(dyn Fn() -> Result<()> + Sync)) -> Result<T>
            + Send
            + 'static,
    {
        let check = || self.checkpoint();
        if let GraphRead::Load(load) = &input
            && workspace.allocated_bytes() > load.restore_headroom_bytes()
        {
            workspace = QueryWorkspace::default();
        }
        match input {
            GraphRead::Cached(graph) if can_inline(&graph) => {
                self.checkpoint()?;
                run_inline(state, graph, workspace, &check)
            }
            input => {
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
                        let output = work(graph, workspace, check)?;
                        Ok((installed, output))
                    })
                    .await?;
                if let Some((key, cached_body)) = installed {
                    self.checkpoint()?;
                    cache.install(key, cached_body);
                }
                Ok(output)
            }
        }
    }

    /// Executes search routing over one already-prefetched [`GraphRead`]
    /// (from [`crate::search::cache::graph::GraphBatch`]), returning the reused
    /// [`QueryWorkspace`] populated with mapped candidates.
    pub(crate) async fn route_search_graph_read(
        &self,
        cache: &PartitionCache,
        read: GraphRead,
        query: &CentroidQuery,
        beam: usize,
        ef_search: usize,
        workspace: QueryWorkspace,
    ) -> Result<QueryWorkspace> {
        let query_dim = query.dimension();
        let workspace = self
            .execute_prefetched_graph(
                cache,
                read,
                workspace,
                query,
                |graph| {
                    should_run_hnsw_inline(
                        graph.live_len(),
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
                    let query = query.clone();
                    Ok(
                        move |graph, scratch, check: &(dyn Fn() -> Result<()> + Sync)| {
                            execute_graph_routing(graph, &query, beam, ef_search, scratch, check)
                        },
                    )
                },
            )
            .await?;
        Ok(workspace)
    }

    /// Executes foreground write routing over one already-prefetched
    /// [`GraphRead`] (from [`crate::search::cache::graph::GraphBatch`]), reusing
    /// `workspace` (HNSW scratch and candidate buffer) across every distinct
    /// member and parent.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched write routing binds cache, dimension, prefetched read, query slices, member indices, beam, workspace, and hit callback"
    )]
    pub(crate) async fn route_write_graph_read(
        &self,
        cache: &PartitionCache,
        dimension: usize,
        read: GraphRead,
        routings: &[&[f32]],
        members: &[usize],
        beam: usize,
        workspace: QueryWorkspace,
        mut on_hit: impl FnMut(usize, PartitionKey, f64),
    ) -> Result<QueryWorkspace> {
        let (workspace, offloaded_hits) = self
            .execute_prefetched_graph(
                cache,
                read,
                workspace,
                (),
                |graph| {
                    should_run_hnsw_inline(
                        graph.live_len(),
                        graph.connectivity(),
                        dimension,
                        beam,
                        WRITE_HNSW_EF,
                        members.len(),
                    )
                },
                |(), graph, mut workspace, check| {
                    for &member in members {
                        let query = CentroidQuery::new(routings[member])?;
                        graph.search_with_workspace(
                            &query,
                            beam,
                            WRITE_HNSW_EF,
                            SearchMode::Write,
                            &mut workspace,
                            check,
                        )?;
                        for &(child, distance) in workspace.candidates() {
                            on_hit(member, child, distance);
                        }
                    }
                    Ok((workspace, None))
                },
                |()| {
                    let limit = || Error::new(ErrorKind::LimitExceeded);
                    let mut packed_queries = Vec::new();
                    packed_queries
                        .try_reserve_exact(members.len().checked_mul(dimension).ok_or_else(limit)?)
                        .map_err(|_| limit())?;
                    for &member in members {
                        packed_queries.extend_from_slice(routings[member]);
                    }
                    let mut member_ids = Vec::new();
                    member_ids
                        .try_reserve_exact(members.len())
                        .map_err(|_| limit())?;
                    member_ids.extend_from_slice(members);
                    Ok(
                        move |graph: RoutingGraph,
                              mut scratch: QueryWorkspace,
                              check: &(dyn Fn() -> Result<()> + Sync)| {
                            let mut flat_hits = Vec::new();
                            let mut hit_counts = Vec::new();
                            hit_counts
                                .try_reserve_exact(member_ids.len())
                                .map_err(|_| limit())?;
                            for (&member, query) in member_ids
                                .iter()
                                .zip(packed_queries.chunks_exact(dimension))
                            {
                                let query = CentroidQuery::new(query)?;
                                let _stats = graph.search_with_workspace(
                                    &query,
                                    beam,
                                    WRITE_HNSW_EF,
                                    SearchMode::Write,
                                    &mut scratch,
                                    check,
                                )?;
                                let hits = scratch.candidates();
                                hit_counts.push((member, hits.len()));
                                flat_hits.extend_from_slice(hits);
                            }
                            Ok((scratch, Some((hit_counts, flat_hits))))
                        },
                    )
                },
            )
            .await?;
        if let Some((hit_counts, flat_hits)) = offloaded_hits {
            let mut cursor = 0_usize;
            for (member, count) in hit_counts {
                for &(child, distance) in &flat_hits[cursor..cursor + count] {
                    on_hit(member, child, distance);
                }
                cursor += count;
            }
        }
        Ok(workspace)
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
        }
    }
}

fn execute_graph_routing(
    graph: RoutingGraph,
    query: &CentroidQuery,
    beam: usize,
    ef_search: usize,
    mut workspace: QueryWorkspace,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<QueryWorkspace> {
    #[cfg(feature = "benchmark")]
    let started = std::time::Instant::now();
    let stats = graph.search_with_workspace(
        query,
        beam,
        ef_search,
        SearchMode::Query,
        &mut workspace,
        check,
    )?;
    #[cfg(feature = "benchmark")]
    {
        ::metrics::counter!("ktann.routing.distances").increment(stats.distances as u64);
        ::metrics::counter!("ktann.routing.graph_visits").increment(stats.visits as u64);
        ::metrics::histogram!("ktann.routing.compute_seconds")
            .record(started.elapsed().as_secs_f64());
    }
    #[cfg(not(feature = "benchmark"))]
    let _ = stats;
    Ok(workspace)
}
