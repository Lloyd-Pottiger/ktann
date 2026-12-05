//! One internal partition's immutable, canonical local routing graph.
//!
//! This module performs no IO, normalization, or production traversal. It
//! builds encoded flat-CSR records from borrowed Child Entries and restores
//! complete internal graph bodies using pure-Rust inlined `f64` metric kernels.

pub(crate) mod body;
pub(crate) mod codec;
pub(crate) mod graph;
pub(crate) mod persistence;

#[cfg(test)]
use std::cmp::Ordering;
#[cfg(test)]
use std::collections::BinaryHeap;
use std::fmt;
use std::mem::size_of;

use xxhash_rust::xxh3::Xxh3;

use crate::api::{Error, ErrorKind, Metric, PartitionKey, Result};
use crate::search::cache::InternalBody;
use crate::storage::keys::TreeKey;
use crate::storage::values::ChildEntry;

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
        if nodes > crate::api::MAX_PARTITION_ENTRIES as usize {
            return Err(Error::invalid_argument());
        }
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
    pub(crate) fn workspace_bytes(self) -> Result<usize> {
        graph::workspace_bound(self.nodes)
    }

    /// Query vector, worst-case mapped candidate output, and small frame metadata.
    pub(crate) fn query_overhead_bytes(self, tree_bytes: usize) -> Result<usize> {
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
    /// Working-memory charge for per-parent norm augmentation scratch.
    pub(super) fn bytes(centroids: Centroids<'_>) -> Result<usize> {
        if centroids.kernel.metric() == Metric::InnerProduct {
            centroids
                .len()
                .checked_mul(size_of::<f64>())
                .ok_or_else(limit)
        } else {
            Ok(0)
        }
    }

    /// Computes per-parent augmentation coordinates in `f64` for `InnerProduct`.
    pub(super) fn prepare(
        centroids: Centroids<'_>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        if centroids.kernel.metric() != Metric::InnerProduct {
            return Ok(Self::Direct);
        }
        let n = centroids.len();
        let mut z = Vec::new();
        z.try_reserve_exact(n).map_err(|_| limit())?;
        let mut max_norm = 0.0_f64;
        for idx in 0..n {
            if idx % 64 == 0 {
                check()?;
            }
            let norm = centroids.kernel.norm_validated(centroids.centroid(idx));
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
        Ok(Self::InnerProductAugL2 { z })
    }

    /// Evaluates the symmetric graph-construction distance between child ordinals `a` and `b`.
    #[inline]
    pub(super) fn distance(&self, centroids: Centroids<'_>, a: usize, b: usize) -> f64 {
        let ca = centroids.centroid(a);
        let cb = centroids.centroid(b);
        match self {
            Self::Direct => centroids.distance(ca, cb),
            Self::InnerProductAugL2 { z } => {
                let l2 = centroids.kernel.placement_distances_validated([ca], cb)[0];
                let dz = z[a] - z[b];
                l2 + dz * dz
            }
        }
    }
}

/// Inlined scalar distance evaluator for `build` and `retain`.
pub(super) struct BuildDistance<'a> {
    pub(super) centroids: Centroids<'a>,
    pub(super) geometry: &'a BuildGeometry,
}

impl graph::DistanceEval for BuildDistance<'_> {
    #[inline]
    fn distance(&self, a: u32, b: u32) -> f64 {
        self.geometry
            .distance(self.centroids, a as usize, b as usize)
    }
}

/// Inlined scalar distance evaluator for incremental `insert` using pre-permutation slots.
pub(super) struct MappedBuildDistance<'a> {
    pub(super) centroids: Centroids<'a>,
    pub(super) geometry: &'a BuildGeometry,
    pub(super) mapping: &'a [u32],
}

impl graph::DistanceEval for MappedBuildDistance<'_> {
    #[inline]
    fn distance(&self, a: u32, b: u32) -> f64 {
        self.geometry.distance(
            self.centroids,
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
            .routing_distances_validated([self.query], self.body.centroid(node as usize))[0]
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
            .routing_distances_validated([self.query], self.body.centroid(idx))[0];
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
            .placement_distances_validated([self.query], self.body.centroid(node as usize))[0]
    }
}

/// Scalar distance evaluator over borrowed `Centroids` slice for isolated tests.
#[cfg(test)]
struct SliceQueryDistance<'a> {
    centroids: Centroids<'a>,
    query: &'a [f32],
    mode: SearchMode,
}

#[cfg(test)]
impl graph::DistanceEval for SliceQueryDistance<'_> {
    #[inline]
    fn distance(&self, _a: u32, node: u32) -> f64 {
        let idx = node as usize;
        let centroid = self.centroids.centroid(idx);
        match self.mode {
            SearchMode::Query => {
                let raw = self.centroids.distance(self.query, centroid);
                self.centroids.leaf_routing_score(raw, idx)
            }
            SearchMode::Write => self
                .centroids
                .kernel
                .placement_distances_validated([self.query], centroid)[0],
        }
    }
}

/// Immutable construction quality and graph identity parameters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Parameters {
    pub(crate) m: usize,
    pub(crate) ef_construction: usize,
    pub(crate) seed: [u8; 32],
}

/// Backing storage borrowed by [`Centroids`] without copying centroids.
#[derive(Clone, Copy)]
enum CentroidSource<'a> {
    Entries(&'a [ChildEntry]),
    Body(&'a InternalBody),
}

/// Validated canonical child projections, borrowed without copying centroids.
#[derive(Clone, Copy)]
pub(crate) struct Centroids<'a> {
    kernel: MetricKernel,
    source: CentroidSource<'a>,
    bytes: usize,
}

impl fmt::Debug for Centroids<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Centroids")
            .field("children", &self.len())
            .finish()
    }
}

impl<'a> Centroids<'a> {
    /// Validates finite coordinates, dimensions, capacity, and increasing keys.
    ///
    /// Inputs are already in routing space. Zero cosine centroids and ordinary
    /// inner-product magnitudes are valid; neither is normalized here.
    pub(crate) fn new(
        kernel: impl Into<MetricKernel>,
        children: &'a [ChildEntry],
        capacity: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let kernel = kernel.into();
        if capacity == 0
            || capacity > crate::api::MAX_PARTITION_ENTRIES as usize
            || children.len() > capacity
        {
            return Err(Error::invalid_argument());
        }
        check()?;
        let mut previous = None;
        for (index, child) in children.iter().enumerate() {
            if index % 64 == 0 {
                check()?;
            }
            if previous.is_some_and(|key| key >= child.child()) {
                return Err(Error::invalid_argument());
            }
            // Validate once at the borrowed-view boundary, never per graph edge.
            kernel.validate_routing(child.centroid())?;
            previous = Some(child.child());
        }
        let bytes = kernel
            .dimension()
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| bytes.checked_add(size_of::<ChildEntry>() + 64))
            .and_then(|bytes| bytes.checked_mul(children.len()))
            .ok_or_else(limit)?;
        Ok(Self {
            kernel,
            source: CentroidSource::Entries(children),
            bytes,
        })
    }

    /// Creates a borrowed view over `ChildEntry` values already decoded by
    /// canonical storage codecs (`ValueCodec`), skipping redundant per-float
    /// finiteness checks while still validating capacity, dimension, and
    /// strictly ascending child keys.
    pub(crate) fn from_canonical_slice(
        kernel: impl Into<MetricKernel>,
        children: &'a [ChildEntry],
        capacity: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let kernel = kernel.into();
        if capacity == 0
            || capacity > crate::api::MAX_PARTITION_ENTRIES as usize
            || children.len() > capacity
        {
            return Err(Error::invalid_argument());
        }
        check()?;
        let mut previous = None;
        for (index, child) in children.iter().enumerate() {
            if index % 64 == 0 {
                check()?;
            }
            if previous.is_some_and(|key| key >= child.child())
                || child.centroid().len() != kernel.dimension()
            {
                return Err(Error::invalid_argument());
            }
            debug_assert!(child.centroid().iter().all(|v| v.is_finite()));
            previous = Some(child.child());
        }
        let bytes = kernel
            .dimension()
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| bytes.checked_add(size_of::<ChildEntry>() + 64))
            .and_then(|bytes| bytes.checked_mul(children.len()))
            .ok_or_else(limit)?;
        Ok(Self {
            kernel,
            source: CentroidSource::Entries(children),
            bytes,
        })
    }

    /// Creates a borrowed view directly over a contiguous SoA [`InternalBody`]
    /// without materializing `Vec<ChildEntry>`, validating capacity, dimension,
    /// strictly ascending keys, and (when `validate_coords` is true) finite coordinates.
    pub(crate) fn from_internal_body(
        kernel: impl Into<MetricKernel>,
        body: &'a InternalBody,
        capacity: usize,
        validate_coords: bool,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let kernel = kernel.into();
        if capacity == 0
            || capacity > crate::api::MAX_PARTITION_ENTRIES as usize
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
        let bytes =
            InternalBody::checked_bytes(body.len(), kernel.dimension()).ok_or_else(limit)?;
        Ok(Self {
            kernel,
            source: CentroidSource::Body(body),
            bytes,
        })
    }

    /// Number of child entries in this view.
    #[inline]
    pub(super) fn len(self) -> usize {
        match self.source {
            CentroidSource::Entries(children) => children.len(),
            CentroidSource::Body(body) => body.len(),
        }
    }

    /// Returns the child Partition Key at `index`.
    #[inline]
    pub(super) fn child_key(self, index: usize) -> PartitionKey {
        match self.source {
            CentroidSource::Entries(children) => children[index].child(),
            CentroidSource::Body(body) => body.keys()[index],
        }
    }

    /// Returns the centroid slice at `index`.
    #[inline]
    pub(super) fn centroid(self, index: usize) -> &'a [f32] {
        match self.source {
            CentroidSource::Entries(children) => children[index].centroid(),
            CentroidSource::Body(body) => body.centroid(index),
        }
    }

    /// Applies the query-only cosine leaf dispersion penalty for `index`.
    #[cfg(test)]
    #[inline]
    fn leaf_routing_score(self, distance: f64, index: usize) -> f64 {
        let dispersion = match self.source {
            CentroidSource::Entries(children) => children[index].model().dispersion(),
            CentroidSource::Body(body) => body.dispersion(index),
        };
        self.kernel.leaf_routing_score(distance, dispersion)
    }

    /// Maps a result ordinal to the authoritative child Partition Key.
    #[cfg(test)]
    pub(crate) fn child(self, candidate: Candidate) -> PartitionKey {
        self.child_key(candidate.node as usize)
    }

    /// Exact local top-k baseline, independent of graph construction.
    ///
    /// Uses O(min(n, beam)) retained candidates, including the exhaustive case.
    #[cfg(test)]
    pub(crate) fn exact(
        self,
        query: &[f32],
        beam: usize,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<Candidate>> {
        self.validate_query(query, beam)?;
        let n = self.len();
        let beam = beam.min(n);
        let required = self
            .bytes
            .checked_add(std::mem::size_of_val(query))
            .and_then(|b| b.checked_add(2 * beam * size_of::<Candidate>()))
            .and_then(|b| b.checked_add(1024))
            .ok_or_else(limit)?;
        if required > working_bytes {
            return Err(limit());
        }
        check()?;
        let mut best = BinaryHeap::new();
        best.try_reserve_exact(beam).map_err(|_| limit())?;
        for index in 0..n {
            if index % 64 == 0 {
                check()?;
            }
            let hit = Ranked(Candidate {
                node: index as u32,
                distance: self
                    .leaf_routing_score(self.distance(query, self.centroid(index)), index),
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

    #[cfg(test)]
    fn validate_query(self, query: &[f32], beam: usize) -> Result<()> {
        if beam == 0 {
            return Err(Error::invalid_argument());
        }
        self.kernel.validate_routing(query)?;
        Ok(())
    }

    #[inline]
    fn distance(self, a: &[f32], b: &[f32]) -> f64 {
        self.kernel.routing_distances_validated([a], b)[0]
    }
}

/// Builds flat-CSR topology over borrowed projections using inlined `f64` scoring,
/// returning `(graph, source_identity, peak_working_bytes)`.
pub(crate) fn build_graph(
    centroids: Centroids<'_>,
    parameters: Parameters,
    tree: &TreeKey,
    parent: PartitionKey,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Graph, [u8; 16], usize)> {
    if parameters.ef_construction < parameters.m {
        return Err(Error::invalid_argument());
    }
    let model = GraphMemoryModel::new(centroids.len(), centroids.kernel.dimension(), parameters.m)?;
    if model.build_or_update(centroids.bytes, centroids.kernel.metric())? > working_bytes {
        return Err(limit());
    }
    let aug_bytes = BuildGeometry::bytes(centroids)?;
    let overhead = centroids.bytes.checked_add(aug_bytes).ok_or_else(limit)?;
    let geometry = BuildGeometry::prepare(centroids, check)?;
    let seed = partition_seed(parameters.seed, tree, parent);
    let distance = BuildDistance {
        centroids,
        geometry: &geometry,
    };
    let (graph, peak_bytes) = Graph::build(
        centroids.len(),
        parameters.m,
        parameters.ef_construction,
        seed,
        working_bytes - overhead,
        &distance,
        check,
    )?;
    drop(geometry);
    let identity = persistence::identity(centroids, parameters, tree, parent, check)?;
    Ok((graph, identity, peak_bytes))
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
    let n = body.len();
    let keys = body.keys();
    check()?;
    out.clear();
    out.try_reserve_exact(n).map_err(|_| limit())?;
    match (mode, has_dispersion) {
        (SearchMode::Query, false) => {
            for (index, &key) in keys.iter().enumerate() {
                if index % 64 == 0 {
                    check()?;
                }
                let distance = kernel.routing_distances_validated([query], body.centroid(index))[0];
                out.push((key, distance));
            }
        }
        (SearchMode::Query, true) => {
            for (index, &key) in keys.iter().enumerate() {
                if index % 64 == 0 {
                    check()?;
                }
                let raw = kernel.routing_distances_validated([query], body.centroid(index))[0];
                let distance = kernel.leaf_routing_score(raw, body.dispersion(index));
                out.push((key, distance));
            }
        }
        (SearchMode::Write, _) => {
            for (index, &key) in keys.iter().enumerate() {
                if index % 64 == 0 {
                    check()?;
                }
                let distance =
                    kernel.placement_distances_validated([query], body.centroid(index))[0];
                out.push((key, distance));
            }
        }
    }
    check()?;
    out.sort_unstable_by(|a, b| compare_finite(a.1, b.1).then_with(|| a.0.cmp(&b.0)));
    check()?;
    Ok(Stats {
        distances: n,
        visits: 0,
    })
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
    let map = |node: u32, distance: f64| (keys[node as usize], distance);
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

/// Executes graph routing against a validated borrowed slice view in unit tests.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test helper wrapping search_graph_scoring in Query mode"
)]
pub(crate) fn search_graph(
    centroids: Centroids<'_>,
    graph: &Graph,
    query: &[f32],
    beam: usize,
    ef: usize,
    working_bytes: usize,
    scratch: &mut Workspace,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Vec<Candidate>, Stats)> {
    search_graph_scoring(
        centroids,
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

/// Executes graph routing against a validated borrowed slice view with explicit
/// `SearchMode` in unit tests.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test helper exercising Query and Write modes over Centroids slices"
)]
pub(crate) fn search_graph_scoring(
    centroids: Centroids<'_>,
    graph: &Graph,
    query: &[f32],
    beam: usize,
    ef: usize,
    working_bytes: usize,
    scratch: &mut Workspace,
    check: &dyn Fn() -> Result<()>,
    mode: SearchMode,
) -> Result<(Vec<Candidate>, Stats)> {
    centroids.validate_query(query, beam)?;
    if ef == 0 || graph.node_count() != centroids.len() {
        return Err(Error::invalid_argument());
    }
    let beam = beam.min(centroids.len());
    let required = centroids
        .bytes
        .checked_add(std::mem::size_of_val(query))
        .and_then(|b| b.checked_add(beam * size_of::<Candidate>()))
        .and_then(|b| b.checked_add(graph.resident_bytes()))
        .and_then(|b| b.checked_add(scratch.allocated_bytes()))
        .and_then(|b| b.checked_add(1024))
        .ok_or_else(limit)?;
    if required > working_bytes {
        return Err(limit());
    }
    if beam == centroids.len() {
        let n = centroids.len();
        let mut hits = Vec::new();
        hits.try_reserve_exact(n).map_err(|_| limit())?;
        let distance = SliceQueryDistance {
            centroids,
            query,
            mode,
        };
        for index in 0..n {
            if index % 64 == 0 {
                check()?;
            }
            let d = graph::DistanceEval::distance(&distance, n as u32, index as u32);
            hits.push(Candidate {
                node: index as u32,
                distance: d,
            });
        }
        hits.sort_unstable_by(|a, b| {
            compare_finite(a.distance, b.distance).then_with(|| a.node.cmp(&b.node))
        });
        return Ok((
            hits,
            Stats {
                distances: n,
                visits: 0,
            },
        ));
    }
    let mut hits = Vec::new();
    let distance = SliceQueryDistance {
        centroids,
        query,
        mode,
    };
    let stats = graph.search_into(
        ef,
        beam,
        &distance,
        check,
        scratch,
        &mut hits,
        |node, distance| Candidate { node, distance },
    )?;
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

fn limit() -> Error {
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
