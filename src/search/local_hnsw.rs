//! One internal partition's immutable, canonical local routing graph.
//!
//! This module performs no IO, normalization, or production traversal. It
//! builds encoded flat-CSR records directly from contiguous SoA
//! [`InternalBody`] projections and restores complete internal graph bodies
//! using pure-Rust inlined `f64` metric kernels.

pub(crate) mod body;
pub(crate) mod codec;
pub(crate) mod graph;
pub(crate) mod persistence;

#[cfg(test)]
use std::cmp::Ordering;
#[cfg(test)]
use std::collections::BinaryHeap;
use std::mem::size_of;

use xxhash_rust::xxh3::Xxh3;

use crate::api::{Error, ErrorKind, Metric, PartitionKey, Result};
use crate::search::cache::InternalBody;
use crate::storage::keys::TreeKey;

use super::numeric::{MetricKernel, compare_finite};

/// Domain seed for deterministic per-partition HNSW level-sampler derivation.
const PARTITION_SEED_DOMAIN: u64 = 0x4b54_414e_4e01_6700;

/// An ordinal into the canonical Child Entries and its retained routing score.
#[cfg(test)]
pub(crate) use graph::Candidate;
/// Immutable flat-CSR partition-local HNSW topology.
pub(crate) use graph::Graph;
/// Logical graph work performed during one search.
pub(crate) use graph::Stats;
/// Reusable `ef`-sized query scratch; allocate once and reuse across parent partitions.
pub(crate) use graph::Workspace;

/// Single source of truth for internal partition graph working-memory admission.
///
/// Checked once at each lifecycle boundary using three coarse phase bounds
/// (`warm_search`, `cold_restore`, `build_or_update`) plus a CSR-free
/// `validate_only` bound for offline `Index::verify`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GraphMemoryModel {
    nodes: usize,
    dimension: usize,
    m: usize,
}

impl GraphMemoryModel {
    /// Creates a memory model for one internal partition graph shape.
    pub(crate) fn new(nodes: usize, dimension: usize, m: usize) -> Result<Self> {
        codec::validate_shape(nodes, m)?;
        Ok(Self {
            nodes,
            dimension,
            m,
        })
    }

    /// Exact SoA projection footprint owned by [`InternalBody`].
    pub(crate) fn projections_bytes(self) -> Result<usize> {
        InternalBody::checked_bytes(self.nodes, self.dimension).ok_or_else(limit)
    }

    /// Conservative worst-case query workspace bound for `nodes`.
    fn workspace_bytes(self) -> Result<usize> {
        graph::workspace_bound(self.nodes)
    }

    /// Query vector, worst-case mapped candidate output, and small frame metadata.
    fn query_overhead_bytes(self, tree_bytes: usize) -> Result<usize> {
        let query = self
            .dimension
            .checked_mul(size_of::<f32>())
            .ok_or_else(limit)?;
        let outputs = self
            .nodes
            .checked_mul(size_of::<(PartitionKey, f64)>())
            .ok_or_else(limit)?;
        query
            .checked_add(outputs)
            .and_then(|v| v.checked_add(tree_bytes))
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(limit)
    }

    /// Total working bytes required to query an already-cached `InternalGraph`.
    ///
    /// Never charges cold decode buffers or encoded chunk payloads.
    pub(crate) fn warm_search(
        self,
        resident_body_bytes: usize,
        tree_bytes: usize,
    ) -> Result<usize> {
        let workspace = self.workspace_bytes()?;
        let overhead = self.query_overhead_bytes(tree_bytes)?;
        resident_body_bytes
            .checked_add(workspace)
            .and_then(|v| v.checked_add(overhead))
            .ok_or_else(limit)
    }

    /// Preflight admission required before scanning a cold partition's projections.
    pub(crate) fn cold_preflight(self, tree_bytes: usize) -> Result<usize> {
        self.projections_bytes()?
            .checked_add(tree_bytes)
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(limit)
    }

    /// Working bytes required to restore an encoded graph into resident CSR
    /// slices (without query scratch), shared by cold search restores and
    /// maintenance transitions.
    pub(crate) fn restore_bytes(
        self,
        projections_bytes: usize,
        encoded_bytes: usize,
    ) -> Result<usize> {
        let csr = codec::csr_resident_bound(self.nodes, self.m)?;
        let scratch = codec::validate_scratch_bytes(self.nodes)?;
        projections_bytes
            .checked_add(encoded_bytes)
            .and_then(|v| v.checked_add(scratch.max(csr)))
            .and_then(|v| v.checked_add(1024))
            .ok_or_else(limit)
    }

    /// Total working bytes required to cold-restore a graph from `encoded_bytes`
    /// and subsequently query it, taking the peak across the restore and query
    /// phases without double-counting sequential buffers.
    pub(crate) fn cold_restore(self, encoded_bytes: usize, tree_bytes: usize) -> Result<usize> {
        let projections = self.projections_bytes()?;
        let csr = codec::csr_resident_bound(self.nodes, self.m)?;
        let restore_phase = self
            .restore_bytes(projections, encoded_bytes)?
            .checked_add(tree_bytes)
            .and_then(|v| v.checked_add(3072))
            .ok_or_else(limit)?;
        let resident_body = projections
            .checked_add(size_of::<body::InternalGraphBody>() + 128)
            .and_then(|v| v.checked_add(csr))
            .ok_or_else(limit)?;
        let query_phase = self.warm_search(resident_body, tree_bytes)?;
        Ok(restore_phase.max(query_phase))
    }

    /// Total working bytes required for offline pure-Rust graph validation
    /// (excluding CSR allocation).
    pub(crate) fn validate_only(
        self,
        projections_bytes: usize,
        encoded_bytes: usize,
    ) -> Result<usize> {
        let scratch = codec::validate_scratch_bytes(self.nodes)?;
        projections_bytes
            .checked_add(encoded_bytes)
            .and_then(|v| v.checked_add(scratch))
            .and_then(|v| v.checked_add(1024))
            .ok_or_else(limit)
    }

    /// Total working bytes required to build, insert into, or retain a graph
    /// (including projections, optional `InnerProduct` norm augmentation, and
    /// mutable/CSR builder buffers).
    pub(crate) fn build_or_update(self, projections_bytes: usize, metric: Metric) -> Result<usize> {
        let aug = if metric == Metric::InnerProduct {
            self.nodes.checked_mul(size_of::<f64>()).ok_or_else(limit)?
        } else {
            0
        };
        let build = graph::build_bound(self.nodes, self.m)?;
        projections_bytes
            .checked_add(aug)
            .and_then(|v| v.checked_add(build))
            .ok_or_else(limit)
    }

    /// Total working bytes required to serialize an existing resident graph
    /// alongside its retained projections.
    pub(crate) fn encode_bytes(
        self,
        projections_bytes: usize,
        resident_graph_bytes: usize,
        encoded_len: usize,
    ) -> Result<usize> {
        projections_bytes
            .checked_add(resident_graph_bytes)
            .and_then(|v| v.checked_add(encoded_len))
            .and_then(|v| v.checked_add(1024))
            .ok_or_else(limit)
    }

    /// Conservative total working bytes required to build and encode a graph
    /// from its SoA projections (peak across construction and encoding phases).
    pub(crate) fn build_and_encode(self, metric: Metric) -> Result<usize> {
        let projections = self.projections_bytes()?;
        let build = self.build_or_update(projections, metric)?;
        let encode = self.encode_bytes(
            projections,
            codec::csr_resident_bound(self.nodes, self.m)?,
            codec::encoded_bound(self.nodes, self.m)?,
        )?;
        Ok(build.max(encode))
    }
}

/// Scoring and traversal policy for local graph search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SearchMode {
    /// Serving query routing: uses the index metric (`-dot` for `InnerProduct`)
    /// and Cosine leaf dispersion penalty.
    Query,
    /// Foreground write placement: uses the clustering metric (`L2` for
    /// `InnerProduct`) and no dispersion penalty.
    Write,
}

/// Per-parent geometry used during HNSW graph construction and incremental updates.
///
/// For `Metric::InnerProduct`, maps each child centroid `c_i` onto the upper
/// hemisphere of radius `M_p = max_i ||c_i||_2` via `phi(c_i) = (c_i, z_i)` where
/// `z_i = sqrt(max(0.0, (M_p - ||c_i||) * (M_p + ||c_i||)))`. The induced metric
/// `||c_a - c_b||^2 + (z_a - z_b)^2` is genuine Euclidean squared distance in
/// `R^(d+1)` with every centroid on the convex hull, preventing `-dot` hub
/// pruning and interior norm-shell shadowing while staying strictly rank-identical
/// to `-dot(q, c)` for any lifted query `(q, 0)` without persisting `M_p`.
pub(super) enum BuildGeometry {
    Direct,
    InnerProductAugL2 { z: Vec<f64> },
}

impl BuildGeometry {
    /// Computes per-parent augmentation coordinates in `f64` for `InnerProduct`.
    pub(super) fn prepare(
        kernel: MetricKernel,
        body: &InternalBody,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        if kernel.metric() != Metric::InnerProduct {
            return Ok(Self::Direct);
        }
        let n = body.len();
        let mut norms = Vec::new();
        norms.try_reserve_exact(n).map_err(|_| limit())?;
        let mut max_norm = 0.0_f64;
        for idx in 0..n {
            if idx % 64 == 0 {
                check()?;
            }
            let norm = kernel.norm_validated(body.centroid(idx));
            if norm > max_norm {
                max_norm = norm;
            }
            norms.push(norm);
        }
        Self::from_norms(norms, max_norm, check)
    }

    /// Converts precomputed `f64` Euclidean norms and their parent maximum
    /// `max_norm` into hemisphere augmentation heights `z_i` in place.
    pub(super) fn from_norms(
        mut norms: Vec<f64>,
        max_norm: f64,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        for (idx, norm) in norms.iter_mut().enumerate() {
            if idx % 64 == 0 {
                check()?;
            }
            let r = *norm;
            // Cancellation-free `(M_p - r) * (M_p + r)` with `max(0.0)` guard for ULP rounding.
            *norm = ((max_norm - r) * (max_norm + r)).max(0.0).sqrt();
        }
        Ok(Self::InnerProductAugL2 { z: norms })
    }

    /// Evaluates the symmetric graph-construction distance between child ordinals `a` and `b`.
    #[inline]
    pub(super) fn distance(
        &self,
        kernel: MetricKernel,
        body: &InternalBody,
        a: usize,
        b: usize,
    ) -> f64 {
        let ca = body.centroid(a);
        let cb = body.centroid(b);
        match self {
            Self::Direct => kernel.routing_distance_validated(ca, cb),
            Self::InnerProductAugL2 { z } => {
                let l2 = kernel.placement_distance_validated(ca, cb);
                let dz = z[a] - z[b];
                l2 + dz * dz
            }
        }
    }
}

/// Inlined scalar distance evaluator for `build` and `retain`.
pub(super) struct BuildDistance<'a> {
    pub(super) body: &'a InternalBody,
    pub(super) kernel: MetricKernel,
    pub(super) geometry: &'a BuildGeometry,
}

impl graph::DistanceEval for BuildDistance<'_> {
    #[inline]
    fn distance(&self, a: u32, b: u32) -> f64 {
        self.geometry
            .distance(self.kernel, self.body, a as usize, b as usize)
    }
}

/// Inlined scalar distance evaluator for incremental `insert` using pre-permutation slots.
pub(super) struct MappedBuildDistance<'a> {
    pub(super) body: &'a InternalBody,
    pub(super) kernel: MetricKernel,
    pub(super) geometry: &'a BuildGeometry,
    pub(super) mapping: &'a [u32],
}

impl graph::DistanceEval for MappedBuildDistance<'_> {
    #[inline]
    fn distance(&self, a: u32, b: u32) -> f64 {
        self.geometry.distance(
            self.kernel,
            self.body,
            self.mapping[a as usize] as usize,
            self.mapping[b as usize] as usize,
        )
    }
}

/// Zero-branch serving query distance evaluator over contiguous SoA centroids
/// when no Cosine leaf dispersion correction applies (all L2, InnerProduct, and
/// upper-level Cosine partitions).
struct SoaRoutingDistance<'a> {
    body: &'a InternalBody,
    kernel: MetricKernel,
    query: &'a [f32],
}

impl graph::DistanceEval for SoaRoutingDistance<'_> {
    #[inline]
    fn distance(&self, _a: u32, node: u32) -> f64 {
        self.kernel
            .routing_distance_validated(self.query, self.body.centroid(node as usize))
    }
}

/// Zero-branch serving query distance evaluator for Cosine level-2 partitions
/// carrying non-zero leaf dispersion penalties.
struct SoaCosineLeafDistance<'a> {
    body: &'a InternalBody,
    kernel: MetricKernel,
    query: &'a [f32],
}

impl graph::DistanceEval for SoaCosineLeafDistance<'_> {
    #[inline]
    fn distance(&self, _a: u32, node: u32) -> f64 {
        let idx = node as usize;
        let raw = self
            .kernel
            .routing_distance_validated(self.query, self.body.centroid(idx));
        self.kernel
            .leaf_routing_score(raw, self.body.dispersion(idx))
    }
}

/// Zero-branch foreground write placement distance evaluator over contiguous SoA centroids.
struct SoaWriteDistance<'a> {
    body: &'a InternalBody,
    kernel: MetricKernel,
    query: &'a [f32],
}

impl graph::DistanceEval for SoaWriteDistance<'_> {
    #[inline]
    fn distance(&self, _a: u32, node: u32) -> f64 {
        self.kernel
            .placement_distance_validated(self.query, self.body.centroid(node as usize))
    }
}

/// Immutable construction quality and graph identity parameters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Parameters {
    pub(crate) m: usize,
    pub(crate) ef_construction: usize,
    pub(crate) seed: [u8; 32],
}

/// Validates an [`InternalBody`] against `kernel` and `capacity`.
///
/// Enforces `1 <= capacity <= MAX_ENGINE_NODES`, `body.len() <= capacity`,
/// exact dimension, strictly ascending keys, and (when `validate_coords` is
/// true) finite centroid coordinates.
pub(crate) fn validate_body(
    kernel: MetricKernel,
    body: &InternalBody,
    capacity: usize,
    validate_coords: bool,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    if capacity == 0
        || capacity > graph::MAX_ENGINE_NODES
        || body.len() > capacity
        || body.dimension() != kernel.dimension()
    {
        return Err(Error::invalid_argument());
    }
    check()?;
    let mut previous = None;
    for (index, &key) in body.keys().iter().enumerate() {
        if index % 64 == 0 {
            check()?;
        }
        if previous.is_some_and(|prev| prev >= key) {
            return Err(Error::invalid_argument());
        }
        if validate_coords {
            kernel.validate_routing(body.centroid(index))?;
        } else {
            debug_assert!(body.centroid(index).iter().all(|v| v.is_finite()));
        }
        previous = Some(key);
    }
    Ok(())
}

/// Builds flat-CSR topology over contiguous SoA projections using inlined `f64`
/// scoring, returning `(graph, source_identity, peak_working_bytes)`.
pub(crate) fn build_graph(
    body: &InternalBody,
    kernel: MetricKernel,
    parameters: Parameters,
    tree: &TreeKey,
    parent: PartitionKey,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Graph, [u8; 16], usize)> {
    if parameters.ef_construction < parameters.m || body.dimension() != kernel.dimension() {
        return Err(Error::invalid_argument());
    }
    let model = GraphMemoryModel::new(body.len(), kernel.dimension(), parameters.m)?;
    let projections = model.projections_bytes()?;
    if model.build_or_update(projections, kernel.metric())? > working_bytes {
        return Err(limit());
    }
    let geometry = BuildGeometry::prepare(kernel, body, check)?;
    let seed = partition_seed(parameters.seed, tree, parent);
    let distance = BuildDistance {
        body,
        kernel,
        geometry: &geometry,
    };
    let (graph, peak_bytes) = Graph::build(
        body.len(),
        parameters.m,
        parameters.ef_construction,
        seed,
        &distance,
        check,
    )?;
    drop(geometry);
    let identity = persistence::identity(body, kernel, parameters, tree, parent, check)?;
    Ok((graph, identity, peak_bytes))
}

/// Dispatches an exhaustive or graph-walked SoA search across the three
/// specialized `(SearchMode, has_dispersion)` scorers, mapping `(node, dist)`
/// directly into `out`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal specialized SoA dispatch shared by production and test search entrypoints"
)]
fn dispatch_soa_search<T>(
    body: &InternalBody,
    kernel: MetricKernel,
    has_dispersion: bool,
    graph: &Graph,
    query: &[f32],
    beam: usize,
    ef: usize,
    mode: SearchMode,
    scratch: &mut Workspace,
    out: &mut Vec<T>,
    check: &dyn Fn() -> Result<()>,
    map: impl Fn(u32, f64) -> T + Copy,
) -> Result<Stats> {
    match (mode, has_dispersion) {
        (SearchMode::Query, false) => {
            let distance = SoaRoutingDistance {
                body,
                kernel,
                query,
            };
            graph.search_into(ef, beam, &distance, check, scratch, out, map)
        }
        (SearchMode::Query, true) => {
            let distance = SoaCosineLeafDistance {
                body,
                kernel,
                query,
            };
            graph.search_into(ef, beam, &distance, check, scratch, out, map)
        }
        (SearchMode::Write, _) => {
            let distance = SoaWriteDistance {
                body,
                kernel,
                query,
            };
            graph.search_into(ef, beam, &distance, check, scratch, out, map)
        }
    }
}

/// Exhaustive scalar scoring over contiguous SoA projections when `beam >= n`,
/// writing mapped results directly into `out`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared exhaustive SoA scorer mapping node ordinals directly into caller output"
)]
fn score_soa_exhaustive_into<T>(
    body: &InternalBody,
    kernel: MetricKernel,
    has_dispersion: bool,
    query: &[f32],
    mode: SearchMode,
    out: &mut Vec<T>,
    check: &dyn Fn() -> Result<()>,
    map: impl Fn(u32, f64) -> T,
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering,
) -> Result<Stats> {
    let n = body.len();
    check()?;
    out.clear();
    out.try_reserve_exact(n).map_err(|_| limit())?;
    match (mode, has_dispersion) {
        (SearchMode::Query, false) => {
            for index in 0..n {
                if index % 64 == 0 {
                    check()?;
                }
                let distance = kernel.routing_distance_validated(query, body.centroid(index));
                out.push(map(index as u32, distance));
            }
        }
        (SearchMode::Query, true) => {
            for index in 0..n {
                if index % 64 == 0 {
                    check()?;
                }
                let raw = kernel.routing_distance_validated(query, body.centroid(index));
                let distance = kernel.leaf_routing_score(raw, body.dispersion(index));
                out.push(map(index as u32, distance));
            }
        }
        (SearchMode::Write, _) => {
            for index in 0..n {
                if index % 64 == 0 {
                    check()?;
                }
                let distance = kernel.placement_distance_validated(query, body.centroid(index));
                out.push(map(index as u32, distance));
            }
        }
    }
    check()?;
    out.sort_unstable_by(cmp);
    check()?;
    Ok(Stats {
        distances: n,
        visits: 0,
    })
}

/// Exhaustive scalar scoring over contiguous SoA projections when `beam >= n`,
/// writing mapped `(PartitionKey, f64)` results directly into `out`.
pub(super) fn search_soa_exhaustive_into(
    body: &InternalBody,
    kernel: MetricKernel,
    has_dispersion: bool,
    query: &[f32],
    mode: SearchMode,
    out: &mut Vec<(PartitionKey, f64)>,
    check: &dyn Fn() -> Result<()>,
) -> Result<Stats> {
    let keys = body.keys();
    score_soa_exhaustive_into(
        body,
        kernel,
        has_dispersion,
        query,
        mode,
        out,
        check,
        |node, distance| (keys[node as usize], distance),
        |a, b| compare_finite(a.1, b.1).then_with(|| a.0.cmp(&b.0)),
    )
}

/// Specialized zero-branch graph search directly over contiguous SoA projections,
/// validating `query` once at entry and writing mapped `(PartitionKey, f64)`
/// candidates directly into `out`.
#[expect(
    clippy::too_many_arguments,
    reason = "specialized SoA graph search avoiding enum dispatch and intermediate allocations"
)]
pub(super) fn search_soa_into(
    body: &InternalBody,
    kernel: MetricKernel,
    has_dispersion: bool,
    graph: &Graph,
    query: &[f32],
    beam: usize,
    ef: usize,
    mode: SearchMode,
    scratch: &mut Workspace,
    out: &mut Vec<(PartitionKey, f64)>,
    check: &dyn Fn() -> Result<()>,
) -> Result<Stats> {
    if beam == 0 || ef == 0 || graph.node_count() != body.len() {
        return Err(Error::invalid_argument());
    }
    kernel.validate_routing(query)?;
    let beam = beam.min(body.len());
    if beam == body.len() {
        return search_soa_exhaustive_into(body, kernel, has_dispersion, query, mode, out, check);
    }
    let keys = body.keys();
    dispatch_soa_search(
        body,
        kernel,
        has_dispersion,
        graph,
        query,
        beam,
        ef,
        mode,
        scratch,
        out,
        check,
        |node, distance| (keys[node as usize], distance),
    )
}

/// Exact local top-k baseline over an [`InternalBody`], independent of graph
/// construction, for unit tests.
#[cfg(test)]
pub(crate) fn exact_search(
    body: &InternalBody,
    kernel: MetricKernel,
    query: &[f32],
    beam: usize,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<Candidate>> {
    if beam == 0 || body.dimension() != kernel.dimension() {
        return Err(Error::invalid_argument());
    }
    kernel.validate_routing(query)?;
    let n = body.len();
    let beam = beam.min(n);
    let body_bytes = InternalBody::checked_bytes(n, kernel.dimension()).ok_or_else(limit)?;
    let required = body_bytes
        .checked_add(std::mem::size_of_val(query))
        .and_then(|b| b.checked_add(2 * beam * size_of::<Candidate>()))
        .and_then(|b| b.checked_add(1024))
        .ok_or_else(limit)?;
    if required > working_bytes {
        return Err(limit());
    }
    check()?;
    let has_dispersion = kernel.metric() == Metric::Cosine && body.has_dispersions();
    let mut best = BinaryHeap::new();
    best.try_reserve_exact(beam).map_err(|_| limit())?;
    for index in 0..n {
        if index % 64 == 0 {
            check()?;
        }
        let raw = kernel.routing_distance_validated(query, body.centroid(index));
        let distance = if has_dispersion {
            kernel.leaf_routing_score(raw, body.dispersion(index))
        } else {
            raw
        };
        let hit = Ranked(Candidate {
            node: index as u32,
            distance,
        });
        if best.len() < beam {
            best.push(hit);
        } else if let Some(mut worst) = best.peek_mut()
            && hit < *worst
        {
            *worst = hit;
        }
    }
    let mut output = Vec::new();
    output.try_reserve_exact(beam).map_err(|_| limit())?;
    while let Some(Ranked(hit)) = best.pop() {
        if output.len() % 64 == 0 {
            check()?;
        }
        output.push(hit);
    }
    output.reverse();
    check()?;
    Ok(output)
}

/// Executes graph routing against a validated [`InternalBody`] in unit tests.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test helper wrapping search_graph_scoring in Query mode"
)]
pub(crate) fn search_graph(
    body: &InternalBody,
    kernel: MetricKernel,
    graph: &Graph,
    query: &[f32],
    beam: usize,
    ef: usize,
    working_bytes: usize,
    scratch: &mut Workspace,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Vec<Candidate>, Stats)> {
    search_graph_scoring(
        body,
        kernel,
        graph,
        query,
        beam,
        ef,
        working_bytes,
        scratch,
        check,
        SearchMode::Query,
    )
}

/// Executes graph routing against a validated [`InternalBody`] with explicit
/// `SearchMode` in unit tests.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test helper exercising Query and Write modes over InternalBody"
)]
pub(crate) fn search_graph_scoring(
    body: &InternalBody,
    kernel: MetricKernel,
    graph: &Graph,
    query: &[f32],
    beam: usize,
    ef: usize,
    working_bytes: usize,
    scratch: &mut Workspace,
    check: &dyn Fn() -> Result<()>,
    mode: SearchMode,
) -> Result<(Vec<Candidate>, Stats)> {
    if beam == 0 || ef == 0 || graph.node_count() != body.len() {
        return Err(Error::invalid_argument());
    }
    kernel.validate_routing(query)?;
    let beam = beam.min(body.len());
    let body_bytes =
        InternalBody::checked_bytes(body.len(), kernel.dimension()).ok_or_else(limit)?;
    let required = body_bytes
        .checked_add(std::mem::size_of_val(query))
        .and_then(|b| b.checked_add(beam * size_of::<Candidate>()))
        .and_then(|b| b.checked_add(graph.resident_bytes()))
        .and_then(|b| b.checked_add(scratch.allocated_bytes()))
        .and_then(|b| b.checked_add(1024))
        .ok_or_else(limit)?;
    if required > working_bytes {
        return Err(limit());
    }
    let has_dispersion = kernel.metric() == Metric::Cosine && body.has_dispersions();
    let mut hits = Vec::new();
    let stats = if beam == body.len() {
        score_soa_exhaustive_into(
            body,
            kernel,
            has_dispersion,
            query,
            mode,
            &mut hits,
            check,
            |node, distance| Candidate { node, distance },
            |a, b| compare_finite(a.distance, b.distance).then_with(|| a.node.cmp(&b.node)),
        )?
    } else {
        dispatch_soa_search(
            body,
            kernel,
            has_dispersion,
            graph,
            query,
            beam,
            ef,
            mode,
            scratch,
            &mut hits,
            check,
            |node, distance| Candidate { node, distance },
        )?
    };
    Ok((hits, stats))
}

/// Domain-separated seed framing uses the canonical Tree Key bytes and parent ID.
fn partition_seed(seed: [u8; 32], tree: &TreeKey, parent: PartitionKey) -> u64 {
    let mut hash = Xxh3::with_seed(PARTITION_SEED_DOMAIN);
    hash.update(b"ktann/local-hnsw/v1\0");
    hash.update(&seed);
    hash.update(&(tree.as_bytes().len() as u64).to_le_bytes());
    hash.update(tree.as_bytes());
    hash.update(&parent.get().to_le_bytes());
    hash.digest()
}

pub(super) fn reserved_vec<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| limit())?;
    Ok(values)
}

pub(super) fn limit() -> Error {
    Error::new(ErrorKind::LimitExceeded)
}

/// A max-heap entry using the same finite-distance/key ordering as traversal.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct Ranked(Candidate);

#[cfg(test)]
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_finite(self.0.distance, other.0.distance).then(self.0.node.cmp(&other.0.node))
    }
}

#[cfg(test)]
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

#[cfg(test)]
impl Eq for Ranked {}

#[cfg(test)]
pub(crate) mod tests;
