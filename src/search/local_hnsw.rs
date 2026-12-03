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
pub(crate) use graph::Candidate;
/// Immutable flat-CSR partition-local HNSW topology.
pub(crate) use graph::Graph;
/// Logical graph work performed during one search.
pub(crate) use graph::Stats;
/// Reusable `ef`-sized query scratch; allocate once and reuse across parent partitions.
pub(crate) use graph::Workspace;

/// Single source of truth for internal partition graph working-memory admission.
///
/// Accounts for distinct lifecycle phases without double-counting centroids,
/// encoded payloads, or workspace scratch:
/// - Warm hits charge only the already-resident cached body, query workspace,
///   query vector, and output buffers — never `decode_bound`.
/// - Cold restores charge the peak across restoration (`projections + decode_bound`)
///   and post-restore query execution without summing sequential phases.
/// - Pure-Rust validation charges only projections plus `validate_bound`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GraphMemoryModel {
    nodes: usize,
    dimension: usize,
    m: usize,
}

/// Admitted cold-restore budget split into the restoration sub-budget passed to
/// `InternalGraphBody::restore_from_bytes` and the total working bytes required.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ColdRestoreAdmission {
    pub(crate) restore_bytes: usize,
    pub(crate) total_required: usize,
}

impl GraphMemoryModel {
    /// Creates a memory model for one internal partition graph shape.
    pub(crate) fn new(nodes: usize, dimension: usize, m: usize) -> Result<Self> {
        if nodes == 0 || nodes > crate::api::MAX_PARTITION_ENTRIES as usize {
            return Err(Error::invalid_argument());
        }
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

    /// Conservative worst-case query workspace bound for `(nodes, m)`.
    pub(crate) fn workspace_bytes(self) -> Result<usize> {
        graph::workspace_bound(self.nodes, self.m)
    }

    /// Query vector, worst-case candidate outputs, and small frame metadata.
    pub(crate) fn query_overhead_bytes(self, tree_bytes: usize) -> Result<usize> {
        let query = self
            .dimension
            .checked_mul(size_of::<f32>())
            .ok_or_else(limit)?;
        let outputs = self
            .nodes
            .checked_mul(size_of::<Candidate>() + size_of::<(PartitionKey, f64)>())
            .ok_or_else(limit)?;
        query
            .checked_add(outputs)
            .and_then(|v| v.checked_add(tree_bytes))
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(limit)
    }

    /// Total working bytes required to query an already-cached `InternalGraph`.
    ///
    /// Never charges `decode_bound` or double-counts `workspace_bound`.
    pub(crate) fn warm_query_bytes(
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

    /// Admission required before reading `GraphDescriptor` on a cache miss:
    /// covers loading the SoA child projections and request metadata.
    pub(crate) fn cold_scan_preflight_bytes(self, tree_bytes: usize) -> Result<usize> {
        self.projections_bytes()?
            .checked_add(tree_bytes)
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(limit)
    }

    /// Admission required to cold-restore a graph from assembled `encoded_bytes`
    /// and subsequently query it, taking the peak of sequential phases without
    /// double-counting `encoded_bytes`, `workspace_bound`, or centroids.
    pub(crate) fn cold_restore_admission(
        self,
        encoded_bytes: usize,
        tree_bytes: usize,
    ) -> Result<ColdRestoreAdmission> {
        let projections = self.projections_bytes()?;
        let decode = codec::decode_bound(self.nodes, self.m, encoded_bytes)?;
        let restore_bytes = projections
            .checked_add(decode)
            .and_then(|v| v.checked_add(1024))
            .ok_or_else(limit)?;
        let restore_phase = restore_bytes
            .checked_add(tree_bytes)
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(limit)?;
        let resident = codec::csr_resident_bound(self.nodes, self.m)?;
        let workspace = self.workspace_bytes()?;
        let query_phase = projections
            .checked_add(size_of::<body::InternalGraphBody>() + 128)
            .and_then(|v| v.checked_add(resident))
            .and_then(|v| v.checked_add(workspace))
            .and_then(|v| v.checked_add(self.query_overhead_bytes(tree_bytes).ok()?))
            .ok_or_else(limit)?;
        Ok(ColdRestoreAdmission {
            restore_bytes,
            total_required: restore_phase.max(query_phase),
        })
    }
}

/// Scoring and traversal policy for local graph search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SearchMode {
    /// Serving query routing: uses the index metric (`-dot` for `InnerProduct`)
    /// and Cosine leaf dispersion penalty.
    Query,
    /// Foreground write placement: uses the clustering metric (`L2` for
    /// `InnerProduct`), no dispersion penalty, and batched 2..=4 neighbor scoring.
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

    /// Evaluates `2..=4` symmetric graph-construction distances from `a` to `bs`
    /// using batched eight-chain `f64` distance kernels.
    #[inline]
    pub(super) fn distance_batch(
        &self,
        centroids: Centroids<'_>,
        a: usize,
        bs: &[usize],
        out: &mut [f64],
    ) {
        let ca = centroids.centroid(a);
        match self {
            Self::Direct => match *bs {
                [b0, b1] => {
                    let raw = centroids.kernel.routing_distances_validated(
                        [centroids.centroid(b0), centroids.centroid(b1)],
                        ca,
                    );
                    out[0] = raw[0];
                    out[1] = raw[1];
                }
                [b0, b1, b2] => {
                    let raw = centroids.kernel.routing_distances_validated(
                        [
                            centroids.centroid(b0),
                            centroids.centroid(b1),
                            centroids.centroid(b2),
                        ],
                        ca,
                    );
                    out[0] = raw[0];
                    out[1] = raw[1];
                    out[2] = raw[2];
                }
                [b0, b1, b2, b3] => {
                    let raw = centroids.kernel.routing_distances_validated(
                        [
                            centroids.centroid(b0),
                            centroids.centroid(b1),
                            centroids.centroid(b2),
                            centroids.centroid(b3),
                        ],
                        ca,
                    );
                    out.copy_from_slice(&raw);
                }
                _ => {
                    for (&b, dst) in bs.iter().zip(out) {
                        *dst = self.distance(centroids, a, b);
                    }
                }
            },
            Self::InnerProductAugL2 { z } => {
                let za = z[a];
                match *bs {
                    [b0, b1] => {
                        let raw = centroids.kernel.placement_distances_validated(
                            [centroids.centroid(b0), centroids.centroid(b1)],
                            ca,
                        );
                        let d0 = za - z[b0];
                        let d1 = za - z[b1];
                        out[0] = raw[0] + d0 * d0;
                        out[1] = raw[1] + d1 * d1;
                    }
                    [b0, b1, b2] => {
                        let raw = centroids.kernel.placement_distances_validated(
                            [
                                centroids.centroid(b0),
                                centroids.centroid(b1),
                                centroids.centroid(b2),
                            ],
                            ca,
                        );
                        for (lane, &b) in [b0, b1, b2].iter().enumerate() {
                            let dz = za - z[b];
                            out[lane] = raw[lane] + dz * dz;
                        }
                    }
                    [b0, b1, b2, b3] => {
                        let raw = centroids.kernel.placement_distances_validated(
                            [
                                centroids.centroid(b0),
                                centroids.centroid(b1),
                                centroids.centroid(b2),
                                centroids.centroid(b3),
                            ],
                            ca,
                        );
                        for (lane, &b) in [b0, b1, b2, b3].iter().enumerate() {
                            let dz = za - z[b];
                            out[lane] = raw[lane] + dz * dz;
                        }
                    }
                    _ => {
                        for (&b, dst) in bs.iter().zip(out) {
                            *dst = self.distance(centroids, a, b);
                        }
                    }
                }
            }
        }
    }
}

/// Inlined distance evaluator for `build` and `retain`.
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

    #[inline]
    fn distance_batch(&self, a: u32, nodes: &[u32], out: &mut [f64]) {
        let mut mapped = [0_usize; 4];
        let count = nodes.len().min(4);
        for (dst, &n) in mapped[..count].iter_mut().zip(&nodes[..count]) {
            *dst = n as usize;
        }
        self.geometry.distance_batch(
            self.centroids,
            a as usize,
            &mapped[..count],
            &mut out[..count],
        );
    }
}

/// Inlined distance evaluator for incremental `insert` using pre-permutation slots.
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

    #[inline]
    fn distance_batch(&self, a: u32, nodes: &[u32], out: &mut [f64]) {
        let mut mapped = [0_usize; 4];
        let count = nodes.len().min(4);
        for (dst, &n) in mapped[..count].iter_mut().zip(&nodes[..count]) {
            *dst = self.mapping[n as usize] as usize;
        }
        self.geometry.distance_batch(
            self.centroids,
            self.mapping[a as usize] as usize,
            &mapped[..count],
            &mut out[..count],
        );
    }
}

/// Inlined distance evaluator for serving queries and foreground write routing.
struct QueryDistance<'a> {
    centroids: Centroids<'a>,
    query: &'a [f32],
    mode: SearchMode,
}

impl graph::DistanceEval for QueryDistance<'_> {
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

    #[inline]
    fn distance_batch(&self, _a: u32, nodes: &[u32], out: &mut [f64]) {
        match self.mode {
            SearchMode::Query => match *nodes {
                [a, b] => {
                    let raw = self.centroids.kernel.routing_distances_validated(
                        [
                            self.centroids.centroid(a as usize),
                            self.centroids.centroid(b as usize),
                        ],
                        self.query,
                    );
                    out[0] = self.centroids.leaf_routing_score(raw[0], a as usize);
                    out[1] = self.centroids.leaf_routing_score(raw[1], b as usize);
                }
                [a, b, c] => {
                    let raw = self.centroids.kernel.routing_distances_validated(
                        [
                            self.centroids.centroid(a as usize),
                            self.centroids.centroid(b as usize),
                            self.centroids.centroid(c as usize),
                        ],
                        self.query,
                    );
                    out[0] = self.centroids.leaf_routing_score(raw[0], a as usize);
                    out[1] = self.centroids.leaf_routing_score(raw[1], b as usize);
                    out[2] = self.centroids.leaf_routing_score(raw[2], c as usize);
                }
                [a, b, c, d] => {
                    let raw = self.centroids.kernel.routing_distances_validated(
                        [
                            self.centroids.centroid(a as usize),
                            self.centroids.centroid(b as usize),
                            self.centroids.centroid(c as usize),
                            self.centroids.centroid(d as usize),
                        ],
                        self.query,
                    );
                    out[0] = self.centroids.leaf_routing_score(raw[0], a as usize);
                    out[1] = self.centroids.leaf_routing_score(raw[1], b as usize);
                    out[2] = self.centroids.leaf_routing_score(raw[2], c as usize);
                    out[3] = self.centroids.leaf_routing_score(raw[3], d as usize);
                }
                _ => {
                    for (&node, dst) in nodes.iter().zip(out) {
                        *dst = self.distance(_a, node);
                    }
                }
            },
            SearchMode::Write => match *nodes {
                [a, b] => {
                    out.copy_from_slice(&self.centroids.kernel.placement_distances_validated(
                        [
                            self.centroids.centroid(a as usize),
                            self.centroids.centroid(b as usize),
                        ],
                        self.query,
                    ))
                }
                [a, b, c] => {
                    out.copy_from_slice(&self.centroids.kernel.placement_distances_validated(
                        [
                            self.centroids.centroid(a as usize),
                            self.centroids.centroid(b as usize),
                            self.centroids.centroid(c as usize),
                        ],
                        self.query,
                    ))
                }
                [a, b, c, d] => {
                    out.copy_from_slice(&self.centroids.kernel.placement_distances_validated(
                        [
                            self.centroids.centroid(a as usize),
                            self.centroids.centroid(b as usize),
                            self.centroids.centroid(c as usize),
                            self.centroids.centroid(d as usize),
                        ],
                        self.query,
                    ))
                }
                _ => {
                    for (&node, dst) in nodes.iter().zip(out) {
                        *dst = self.distance(_a, node);
                    }
                }
            },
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

/// Backing storage borrowed by [`Centroids`] without copying vectors.
#[derive(Clone, Copy)]
enum CentroidStorage<'a> {
    Slice(&'a [ChildEntry]),
    Soa(&'a InternalBody),
}

/// Validated canonical child projections, borrowed without copying centroids.
#[derive(Clone, Copy)]
pub(crate) struct Centroids<'a> {
    kernel: MetricKernel,
    storage: CentroidStorage<'a>,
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
        for child in children {
            check()?;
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
            storage: CentroidStorage::Slice(children),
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
            storage: CentroidStorage::Slice(children),
            bytes,
        })
    }

    /// Creates a borrowed view over an SoA [`InternalBody`] decoded by raw
    /// canonical body decoding (`canonical_f32s_into`), validating capacity,
    /// dimension, and strictly ascending keys without re-checking every float.
    pub(crate) fn from_canonical_soa(
        kernel: impl Into<MetricKernel>,
        body: &'a InternalBody,
        capacity: usize,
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
            debug_assert!(body.centroid(index).iter().all(|v| v.is_finite()));
            previous = Some(key);
        }
        let bytes =
            InternalBody::checked_bytes(body.len(), kernel.dimension()).ok_or_else(limit)?;
        Ok(Self {
            kernel,
            storage: CentroidStorage::Soa(body),
            bytes,
        })
    }

    /// Validates an untrusted SoA [`InternalBody`] view, checking every float.
    #[cfg(test)]
    pub(crate) fn from_soa(
        kernel: impl Into<MetricKernel>,
        body: &'a InternalBody,
        capacity: usize,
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
            kernel.validate_routing(body.centroid(index))?;
            previous = Some(key);
        }
        let bytes =
            InternalBody::checked_bytes(body.len(), kernel.dimension()).ok_or_else(limit)?;
        Ok(Self {
            kernel,
            storage: CentroidStorage::Soa(body),
            bytes,
        })
    }

    /// Creates a borrowed view over an already-validated [`InternalBody`].
    #[inline]
    pub(super) const fn from_validated_soa(
        kernel: MetricKernel,
        body: &'a InternalBody,
        bytes: usize,
    ) -> Self {
        Self {
            kernel,
            storage: CentroidStorage::Soa(body),
            bytes,
        }
    }

    /// Number of child entries in this view.
    #[inline]
    pub(super) fn len(self) -> usize {
        match self.storage {
            CentroidStorage::Slice(children) => children.len(),
            CentroidStorage::Soa(body) => body.len(),
        }
    }

    /// Returns the child Partition Key at `index`.
    #[inline]
    pub(super) fn child_key(self, index: usize) -> PartitionKey {
        match self.storage {
            CentroidStorage::Slice(children) => children[index].child(),
            CentroidStorage::Soa(body) => body.keys()[index],
        }
    }

    /// Returns the centroid slice at `index`.
    #[inline]
    pub(super) fn centroid(self, index: usize) -> &'a [f32] {
        match self.storage {
            CentroidStorage::Slice(children) => children[index].centroid(),
            CentroidStorage::Soa(body) => body.centroid(index),
        }
    }

    /// Returns the training-time cosine dispersion at `index`.
    #[inline]
    fn dispersion(self, index: usize) -> f64 {
        match self.storage {
            CentroidStorage::Slice(children) => children[index].model().dispersion(),
            CentroidStorage::Soa(body) => body.dispersion(index),
        }
    }

    /// Binary-searches the strictly ordered child keys for `target`.
    pub(super) fn binary_search_child(
        self,
        target: PartitionKey,
    ) -> std::result::Result<usize, usize> {
        match self.storage {
            CentroidStorage::Slice(children) => {
                children.binary_search_by_key(&target, ChildEntry::child)
            }
            CentroidStorage::Soa(body) => body.keys().binary_search(&target),
        }
    }

    /// Applies the query-only cosine leaf dispersion penalty for `index`.
    #[inline]
    fn leaf_routing_score(self, distance: f64, index: usize) -> f64 {
        self.kernel
            .leaf_routing_score(distance, self.dispersion(index))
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
        admit(self.bytes, query.len() * 4, 2 * beam, 0, working_bytes)?;
        check()?;
        let mut best = BinaryHeap::new();
        best.try_reserve_exact(beam).map_err(|_| limit())?;
        let mut index = 0;
        while index < n {
            if index % 64 == 0 {
                check()?;
            }
            let remaining = n - index;
            if remaining >= 4 {
                let raw = self.kernel.routing_distances_validated(
                    [
                        self.centroid(index),
                        self.centroid(index + 1),
                        self.centroid(index + 2),
                        self.centroid(index + 3),
                    ],
                    query,
                );
                for (lane, &distance) in raw.iter().enumerate() {
                    let ordinal = index + lane;
                    let hit = Ranked(Candidate {
                        node: ordinal as u32,
                        distance: self.leaf_routing_score(distance, ordinal),
                    });
                    if best.len() < beam {
                        best.push(hit);
                    } else if let Some(mut worst) = best.peek_mut()
                        && hit < *worst
                    {
                        *worst = hit;
                    }
                }
                index += 4;
            } else {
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
                index += 1;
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

    fn validate_query(self, query: &[f32], beam: usize) -> Result<()> {
        if beam == 0 {
            return Err(Error::invalid_argument());
        }
        self.kernel.validate_routing(query)?;
        Ok(())
    }

    fn distance(self, a: &[f32], b: &[f32]) -> f64 {
        self.kernel.routing_distances_validated([a], b)[0]
    }
}

/// Builds flat-CSR topology over borrowed projections using inlined `f64` scoring.
pub(crate) fn build_graph(
    centroids: Centroids<'_>,
    parameters: Parameters,
    tree: &TreeKey,
    parent: PartitionKey,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Graph, [u8; 16])> {
    if parameters.ef_construction < parameters.m {
        return Err(Error::invalid_argument());
    }
    let aug_bytes = BuildGeometry::bytes(centroids)?;
    let bound = graph::build_bound(centroids.len(), parameters.m)?;
    let overhead = centroids.bytes.checked_add(aug_bytes).ok_or_else(limit)?;
    if overhead
        .checked_add(bound)
        .is_none_or(|bytes| bytes > working_bytes)
    {
        return Err(limit());
    }
    let geometry = BuildGeometry::prepare(centroids, check)?;
    let seed = partition_seed(parameters.seed, tree, parent);
    let distance = BuildDistance {
        centroids,
        geometry: &geometry,
    };
    let graph = Graph::build(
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
    Ok((graph, identity))
}

/// Executes graph routing against a validated borrowed view of a complete body.
#[expect(
    clippy::too_many_arguments,
    reason = "the existing search inputs plus the borrowed graph and centroids"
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

/// Exhaustive pure-Rust 4-way batched scoring when `beam >= n`.
///
/// Matches full-coverage ordering (`compare_finite` distance, then node
/// ordinal) and `Stats { distances: n, visits: 0 }` without touching a
/// `Workspace`.
pub(super) fn search_exhaustive_scoring(
    centroids: Centroids<'_>,
    query: &[f32],
    mode: SearchMode,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Vec<Candidate>, Stats)> {
    let n = centroids.len();
    check()?;
    let mut hits = Vec::new();
    hits.try_reserve_exact(n).map_err(|_| limit())?;
    let mut index = 0;
    while index < n {
        if index % 64 == 0 {
            check()?;
        }
        let remaining = n - index;
        if remaining >= 4 {
            let vectors = [
                centroids.centroid(index),
                centroids.centroid(index + 1),
                centroids.centroid(index + 2),
                centroids.centroid(index + 3),
            ];
            let raw = match mode {
                SearchMode::Query => centroids.kernel.routing_distances_validated(vectors, query),
                SearchMode::Write => centroids
                    .kernel
                    .placement_distances_validated(vectors, query),
            };
            for (lane, &raw_distance) in raw.iter().enumerate() {
                let ordinal = index + lane;
                let distance = match mode {
                    SearchMode::Query => centroids.leaf_routing_score(raw_distance, ordinal),
                    SearchMode::Write => raw_distance,
                };
                hits.push(Candidate {
                    node: ordinal as u32,
                    distance,
                });
            }
            index += 4;
        } else {
            let centroid = centroids.centroid(index);
            let distance = match mode {
                SearchMode::Query => {
                    centroids.leaf_routing_score(centroids.distance(query, centroid), index)
                }
                SearchMode::Write => centroids
                    .kernel
                    .placement_distances_validated([query], centroid)[0],
            };
            hits.push(Candidate {
                node: index as u32,
                distance,
            });
            index += 1;
        }
    }
    check()?;
    hits.sort_unstable_by(|a, b| {
        compare_finite(a.distance, b.distance).then_with(|| a.node.cmp(&b.node))
    });
    check()?;
    Ok((
        hits,
        Stats {
            distances: n,
            visits: 0,
        },
    ))
}

/// Shares traversal admission between serving queries and foreground write routing.
#[expect(
    clippy::too_many_arguments,
    reason = "graph search inputs with caller-owned workspace and scoring mode"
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
    admit(
        centroids.bytes,
        query.len() * 4,
        beam,
        graph
            .resident_bytes()
            .checked_add(scratch.allocated_bytes())
            .ok_or_else(limit)?,
        working_bytes,
    )?;
    if beam == centroids.len() {
        return search_exhaustive_scoring(centroids, query, mode, check);
    }
    let fixed = beam
        .checked_mul(size_of::<Candidate>())
        .and_then(|b| b.checked_add(centroids.bytes))
        .and_then(|b| b.checked_add(query.len().checked_mul(size_of::<f32>())?))
        .and_then(|b| b.checked_add(graph.resident_bytes()))
        .and_then(|b| b.checked_add(1024))
        .ok_or_else(limit)?;
    let ws_ceiling = working_bytes.checked_sub(fixed).ok_or_else(limit)?;
    scratch.set_limit(ws_ceiling)?;
    let mut hits = Vec::new();
    hits.try_reserve_exact(beam).map_err(|_| limit())?;
    hits.resize(beam, Candidate::default());
    let distance = QueryDistance {
        centroids,
        query,
        mode,
    };
    let stats = graph.search(ef, &distance, check, scratch, &mut hits)?;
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

/// Charge retained inputs, graph/workspace allocations, and candidate buffers.
fn admit(
    centroids: usize,
    query: usize,
    candidate_slots: usize,
    graph_and_scratch: usize,
    ceiling: usize,
) -> Result<()> {
    let bytes = candidate_slots
        .checked_mul(size_of::<Candidate>())
        .and_then(|bytes| bytes.checked_add(centroids))
        .and_then(|bytes| bytes.checked_add(query))
        .and_then(|bytes| bytes.checked_add(graph_and_scratch))
        .and_then(|bytes| bytes.checked_add(1024));
    if bytes.is_none_or(|bytes| bytes > ceiling) {
        return Err(limit());
    }
    Ok(())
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
