//! One internal partition's immutable, canonical local routing graph.
//!
//! This module performs no IO or normalization. It builds encoded flat-CSR
//! records directly from contiguous SoA [`InternalBody`] projections, restores
//! complete internal graph bodies, and scores routing queries over them using
//! pure-Rust inlined `f64` metric kernels.

pub(crate) mod body;
pub(crate) mod codec;
pub(crate) mod graph;
pub(crate) mod persistence;

use std::mem::size_of;

use xxhash_rust::xxh3::Xxh3;

use crate::api::{Error, ErrorKind, Metric, PartitionKey, Result};
use crate::search::cache::InternalBody;
use crate::storage::keys::TreeKey;
use crate::storage::values::GRAPH_MIN_NODES;

use super::numeric::{MetricKernel, apply_cosine_dispersion, distance_validated};

/// Domain seed for deterministic per-partition HNSW level-sampler derivation.
const PARTITION_SEED_DOMAIN: u64 = 0x4b54_414e_4e01_6700;

/// Immutable flat-CSR partition-local HNSW topology.
pub(crate) use graph::Graph;
/// Logical graph work performed during one search.
pub(crate) use graph::Stats;
/// Reusable `ef`-sized query scratch; allocate once and reuse across parent partitions.
pub(crate) use graph::Workspace;

/// Single source of truth for internal partition graph working-memory admission.
///
/// Checked once at each lifecycle boundary using three coarse phase bounds
/// (`warm_search`, `cold_restore_for_live`, `build_or_update`) plus a CSR-free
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

    /// Working bytes required to cold-restore a graph of `self.nodes` base
    /// nodes over a live snapshot of `live_children` entries from
    /// `encoded_bytes` and subsequently query it.
    pub(crate) fn cold_restore_for_live(
        self,
        live_children: usize,
        encoded_bytes: usize,
        tree_bytes: usize,
    ) -> Result<ColdRestoreBytes> {
        let projections =
            InternalBody::checked_bytes(live_children, self.dimension).ok_or_else(limit)?;
        let csr = codec::csr_resident_bound(self.nodes, self.m)?;
        let alignment_bytes = self
            .nodes
            .checked_mul(size_of::<u16>())
            .and_then(|v| v.checked_add(live_children.div_ceil(64) * size_of::<u64>()))
            .and_then(|v| v.checked_add(live_children.checked_mul(size_of::<u32>())?))
            .ok_or_else(limit)?;
        let restore_phase = self
            .restore_bytes(projections, encoded_bytes)?
            .checked_add(alignment_bytes)
            .and_then(|v| v.checked_add(tree_bytes))
            .and_then(|v| v.checked_add(3072))
            .ok_or_else(limit)?;
        let resident_body = projections
            .checked_add(size_of::<body::InternalGraphBody>() + 128)
            .and_then(|v| v.checked_add(alignment_bytes))
            .and_then(|v| v.checked_add(csr))
            .ok_or_else(limit)?;
        let added_out_bytes = live_children
            .saturating_sub(self.nodes)
            .checked_mul(size_of::<(PartitionKey, f64)>())
            .ok_or_else(limit)?;
        let query_phase = self
            .warm_search(resident_body, tree_bytes)?
            .checked_add(added_out_bytes)
            .ok_or_else(limit)?;
        Ok(ColdRestoreBytes {
            restore_phase,
            peak: restore_phase.max(query_phase),
        })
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

    /// Conservative total working bytes required to build and directly encode a
    /// graph from sorted [`graph::MutableGraph`] without freezing a throwaway
    /// flat-CSR [`Graph`] (Bulk Build).
    pub(crate) fn build_and_encode_direct(self, metric: Metric) -> Result<usize> {
        let projections = self.projections_bytes()?;
        let aug = if metric == Metric::InnerProduct {
            self.nodes.checked_mul(size_of::<f64>()).ok_or_else(limit)?
        } else {
            0
        };
        let mutable_build = graph::mutable_build_bound(self.nodes, self.m)?;
        let build = projections
            .checked_add(aug)
            .and_then(|v| v.checked_add(mutable_build))
            .ok_or_else(limit)?;
        let encode = self.encode_bytes(
            projections,
            graph::mutable_graph_bound(self.nodes, self.m)?,
            codec::encoded_bound(self.nodes, self.m)?,
        )?;
        Ok(build.max(encode))
    }
}

/// Working-memory bounds of one cold graph restore.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ColdRestoreBytes {
    /// Peak while decoding the payload and aligning it to the live projections.
    pub(crate) restore_phase: usize,
    /// Peak across the restore phase and the first query over the restored body.
    pub(crate) peak: usize,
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

/// Computes per-parent hemisphere augmentation heights `z_i` in `f64` for
/// `Metric::InnerProduct`.
///
/// Maps each child centroid `c_i` onto the upper hemisphere of radius
/// `M_p = max_i ||c_i||_2` via `phi(c_i) = (c_i, z_i)` where
/// `z_i = sqrt(max(0.0, (M_p - ||c_i||) * (M_p + ||c_i||)))`. The induced metric
/// `||c_a - c_b||^2 + (z_a - z_b)^2` is genuine Euclidean squared distance in
/// `R^(d+1)` with every centroid on the convex hull, preventing `-dot` hub
/// pruning and interior norm-shell shadowing while staying strictly rank-identical
/// to `-dot(q, c)` for any lifted query `(q, 0)` without persisting `M_p`.
fn prepare_inner_product_aug_z(
    kernel: MetricKernel,
    body: &InternalBody,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<f64>> {
    let n = body.len();
    let mut z = Vec::new();
    z.try_reserve_exact(n).map_err(|_| limit())?;
    let mut max_norm = 0.0_f64;
    for idx in 0..n {
        if idx % 64 == 0 {
            check()?;
        }
        let norm = kernel.norm_validated(body.centroid(idx));
        if norm > max_norm {
            max_norm = norm;
        }
        z.push(norm);
    }
    for (idx, norm) in z.iter_mut().enumerate() {
        if idx % 64 == 0 {
            check()?;
        }
        let r = *norm;
        // Cancellation-free `(M_p - r) * (M_p + r)` with `max(0.0)` guard for ULP rounding.
        *norm = ((max_norm - r) * (max_norm + r)).max(0.0).sqrt();
    }
    Ok(z)
}

/// Compile-time specialized direct centroid distance evaluator for `L2` and
/// `Cosine` HNSW construction, hoisting metric dispatch outside build loops.
struct BuildDirectDistance<'a, const IS_L2: bool> {
    body: &'a InternalBody,
}

impl<const IS_L2: bool> graph::DistanceEval for BuildDirectDistance<'_, IS_L2> {
    #[inline]
    fn distance(&self, a: u32, b: u32) -> f64 {
        let metric = if IS_L2 { Metric::L2 } else { Metric::Cosine };
        distance_validated(
            metric,
            self.body.centroid(a as usize),
            self.body.centroid(b as usize),
        )
    }
}

/// Compile-time specialized hemisphere-augmented squared-L2 distance evaluator
/// for `Metric::InnerProduct` HNSW construction.
struct BuildAugL2Distance<'a> {
    body: &'a InternalBody,
    z: &'a [f64],
}

impl graph::DistanceEval for BuildAugL2Distance<'_> {
    #[inline]
    fn distance(&self, a: u32, b: u32) -> f64 {
        let (a, b) = (a as usize, b as usize);
        let l2 = distance_validated(Metric::L2, self.body.centroid(a), self.body.centroid(b));
        let dz = self.z[a] - self.z[b];
        l2 + dz * dz
    }
}

/// Returns whether `(kernel, mode)` evaluates squared Euclidean (`L2`) distance
/// rather than negated dot product.
#[inline]
pub(super) const fn uses_l2_kernel(kernel: MetricKernel, mode: SearchMode) -> bool {
    match mode {
        SearchMode::Query => matches!(kernel.metric(), Metric::L2),
        SearchMode::Write => matches!(kernel.clustering_metric(), Metric::L2),
    }
}

/// Evaluates one centroid against `query` using the compile-time specialized
/// `(IS_L2, HAS_DISPERSION)` shared distance kernel.
#[inline]
pub(super) fn eval_centroid_soa<const IS_L2: bool, const HAS_DISPERSION: bool>(
    query: &[f32],
    centroid: &[f32],
    dispersion: f64,
) -> f64 {
    // A constant metric lets the shared kernel fold its dispatch away;
    // `InnerProduct` is the negated dot product used by Cosine routing.
    let metric = if IS_L2 {
        Metric::L2
    } else {
        Metric::InnerProduct
    };
    let raw = distance_validated(metric, query, centroid);
    if HAS_DISPERSION {
        apply_cosine_dispersion(raw, dispersion)
    } else {
        raw
    }
}

/// Compile-time specialized SoA centroid scorer hoisting both `L2`/`NegDot`
/// kernel selection and Cosine leaf dispersion outside HNSW inner loops.
pub(super) struct SoaDistance<'a, const IS_L2: bool, const HAS_DISPERSION: bool> {
    pub(super) body: &'a InternalBody,
    pub(super) query: &'a [f32],
}

impl<const IS_L2: bool, const HAS_DISPERSION: bool> graph::DistanceEval
    for SoaDistance<'_, IS_L2, HAS_DISPERSION>
{
    #[inline]
    fn distance(&self, _a: u32, node: u32) -> f64 {
        let idx = node as usize;
        eval_centroid_soa::<IS_L2, HAS_DISPERSION>(
            self.query,
            self.body.centroid(idx),
            self.body.dispersion(idx),
        )
    }
}

/// Compile-time specialized SoA centroid scorer mapping live graph base
/// ordinals through `base_to_anchor` into the shared anchor body.
pub(super) struct MappedSoaDistance<'a, const IS_L2: bool, const HAS_DISPERSION: bool> {
    pub(super) body: &'a InternalBody,
    pub(super) base_to_anchor: &'a [u16],
    pub(super) query: &'a [f32],
}

impl<const IS_L2: bool, const HAS_DISPERSION: bool> graph::DistanceEval
    for MappedSoaDistance<'_, IS_L2, HAS_DISPERSION>
{
    #[inline]
    fn distance(&self, _a: u32, node: u32) -> f64 {
        let slot = usize::from(self.base_to_anchor[node as usize]);
        debug_assert_ne!(slot, usize::from(u16::MAX));
        eval_centroid_soa::<IS_L2, HAS_DISPERSION>(
            self.query,
            self.body.centroid(slot),
            self.body.dispersion(slot),
        )
    }
}

/// Returns whether search routing over a graph-bearing parent with
/// `live_children` live children runs its local graph rather than Exact scan.
///
/// HNSW explores `max(beam, ef_search)` candidates and pays a per-node
/// overhead (visited set, adjacency, heaps, random centroid reads) that a
/// sequential Exact scan does not, so it is cheaper only when the parent holds
/// a large multiple of that width. Every input is fixed by the request and
/// snapshot Header, so the choice is deterministic and independent of cache
/// warmth.
pub(crate) fn search_routes_by_graph(live_children: u32, beam: u32, ef_search: usize) -> bool {
    let width = (beam as usize).max(ef_search);
    live_children >= GRAPH_MIN_NODES
        && live_children as usize >= width.saturating_mul(GRAPH_ROUTING_MIN_RATIO)
}

/// Minimum ratio of live children to HNSW exploration width at which search
/// routes through a local graph.
const GRAPH_ROUTING_MIN_RATIO: usize = 8;

/// Immutable construction quality and graph identity parameters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Parameters {
    pub(crate) m: usize,
    pub(crate) ef_construction: usize,
    pub(crate) seed: [u8; 32],
}

/// Builds a mutable HNSW topology over contiguous SoA projections using
/// compile-time monomorphized distance evaluators, returning
/// `(mutable_graph, build_peak_bytes)` after releasing construction scratch.
fn build_mutable_for_body(
    body: &InternalBody,
    kernel: MetricKernel,
    parameters: Parameters,
    tree: &TreeKey,
    parent: PartitionKey,
    check: &dyn Fn() -> Result<()>,
) -> Result<(graph::MutableGraph, usize)> {
    let seed = partition_seed(parameters.seed, tree, parent);
    match kernel.metric() {
        Metric::L2 => graph::MutableGraph::build(
            body.len(),
            parameters.m,
            parameters.ef_construction,
            seed,
            &BuildDirectDistance::<true> { body },
            check,
        ),
        Metric::Cosine => graph::MutableGraph::build(
            body.len(),
            parameters.m,
            parameters.ef_construction,
            seed,
            &BuildDirectDistance::<false> { body },
            check,
        ),
        Metric::InnerProduct => {
            let z = prepare_inner_product_aug_z(kernel, body, check)?;
            let built = graph::MutableGraph::build(
                body.len(),
                parameters.m,
                parameters.ef_construction,
                seed,
                &BuildAugL2Distance { body, z: &z },
                check,
            );
            drop(z);
            built
        }
    }
}

/// Builds flat-CSR topology over contiguous SoA projections using monomorphized
/// distance evaluation, returning `(graph, peak_working_bytes)`.
pub(crate) fn build_graph(
    body: &InternalBody,
    kernel: MetricKernel,
    parameters: Parameters,
    tree: &TreeKey,
    parent: PartitionKey,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Graph, usize)> {
    if parameters.ef_construction < parameters.m || body.dimension() != kernel.dimension() {
        return Err(Error::invalid_argument());
    }
    let model = GraphMemoryModel::new(body.len(), kernel.dimension(), parameters.m)?;
    let projections = model.projections_bytes()?;
    if model.build_or_update(projections, kernel.metric())? > working_bytes {
        return Err(limit());
    }
    let (mg, prior_peak) = build_mutable_for_body(body, kernel, parameters, tree, parent, check)?;
    let base_keys = body.keys().to_vec().into_boxed_slice();
    mg.freeze(base_keys, prior_peak, check)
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

#[cfg(test)]
pub(crate) mod tests;
