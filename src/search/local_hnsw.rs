//! One internal partition's immutable, canonical local routing graph.
//!
//! This module performs no IO, normalization, or production traversal. It
//! builds encoded records from borrowed Child Entries and restores complete
//! internal graph bodies. The existing numeric kernel supplies native distances.

pub(crate) mod body;
pub(crate) mod persistence;

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;
use std::mem::size_of;

use sha2::{Digest, Sha256};

use crate::api::{Error, ErrorKind, Metric, PartitionKey, Result};
use crate::storage::keys::TreeKey;
use crate::storage::values::ChildEntry;

use super::numeric::{MetricKernel, compare_finite};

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
                .children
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
        let n = centroids.children.len();
        let mut z = Vec::new();
        z.try_reserve_exact(n).map_err(|_| limit())?;
        let mut max_norm = 0.0_f64;
        for (idx, child) in centroids.children.iter().enumerate() {
            if idx % 64 == 0 {
                check()?;
            }
            let norm = centroids.kernel.norm_validated(child.centroid());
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
        let ca = centroids.children[a].centroid();
        let cb = centroids.children[b].centroid();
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

/// An ordinal into the canonical Child Entries and its retained routing score.
pub(crate) use ktann_usearch::Hit as Candidate;
/// Reusable native scratch; allocate once and reuse across parent partitions.
pub(crate) use ktann_usearch::Workspace;

/// Immutable construction quality and graph identity parameters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Parameters {
    pub(crate) m: usize,
    pub(crate) ef_construction: usize,
    pub(crate) seed: [u8; 32],
}

/// Validated canonical child projections, borrowed without copying centroids.
#[derive(Clone, Copy)]
pub(crate) struct Centroids<'a> {
    kernel: MetricKernel,
    children: &'a [ChildEntry],
    bytes: usize,
}

impl fmt::Debug for Centroids<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Centroids")
            .field("children", &self.children.len())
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
            children,
            bytes,
        })
    }

    /// Maps a result ordinal to the authoritative child Partition Key.
    #[cfg(test)]
    pub(crate) fn child(self, candidate: Candidate) -> PartitionKey {
        self.children[candidate.node as usize].child()
    }

    /// Exact local top-k baseline, independent of graph construction.
    ///
    /// Uses O(min(n, beam)) retained candidates, including the exhaustive case.
    pub(crate) fn exact(
        self,
        query: &[f32],
        beam: usize,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<Candidate>> {
        self.validate_query(query, beam)?;
        let n = self.children.len();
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
                let slice = &self.children[index..index + 4];
                let raw = self.kernel.routing_distances_validated(
                    [
                        slice[0].centroid(),
                        slice[1].centroid(),
                        slice[2].centroid(),
                        slice[3].centroid(),
                    ],
                    query,
                );
                for lane in 0..4 {
                    let hit = Ranked(Candidate {
                        node: (index + lane) as u32,
                        distance: self.kernel.leaf_routing_score(raw[lane], &slice[lane]),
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
                let child = &self.children[index];
                let hit = Ranked(Candidate {
                    node: index as u32,
                    distance: self
                        .kernel
                        .leaf_routing_score(self.distance(query, child.centroid()), child),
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

/// Builds topology over borrowed projections; no Rust reference survives native work.
pub(crate) fn build_graph(
    centroids: Centroids<'_>,
    parameters: Parameters,
    tree: &TreeKey,
    parent: PartitionKey,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<(ktann_usearch::Graph, [u8; 32])> {
    if parameters.ef_construction < parameters.m {
        return Err(Error::invalid_argument());
    }
    let aug_bytes = BuildGeometry::bytes(centroids)?;
    let bound =
        ktann_usearch::build_bound(centroids.children.len(), parameters.m).map_err(native_error)?;
    let overhead = centroids.bytes.checked_add(aug_bytes).ok_or_else(limit)?;
    if overhead
        .checked_add(bound)
        .is_none_or(|bytes| bytes > working_bytes)
    {
        return Err(limit());
    }
    let geometry = BuildGeometry::prepare(centroids, check)?;
    let seed = partition_seed(parameters.seed, tree, parent);
    let distance = |a: u32, b: u32| geometry.distance(centroids, a as usize, b as usize);
    let graph = controlled(check, |proceed| {
        ktann_usearch::Graph::build(
            centroids.children.len(),
            parameters.m,
            parameters.ef_construction,
            seed,
            working_bytes - overhead,
            &distance,
            proceed,
        )
    })?;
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
    graph: &ktann_usearch::Graph,
    query: &[f32],
    beam: usize,
    ef: usize,
    working_bytes: usize,
    scratch: &mut Workspace,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Vec<Candidate>, ktann_usearch::Stats)> {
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
/// Matches native full-coverage ordering (`compare_finite` distance, then node
/// ordinal) and `Stats { distances: n, visits: 0 }` without touching a
/// `Workspace` or crossing FFI.
pub(super) fn search_exhaustive_scoring(
    centroids: Centroids<'_>,
    query: &[f32],
    mode: SearchMode,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Vec<Candidate>, ktann_usearch::Stats)> {
    let n = centroids.children.len();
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
            let slice = &centroids.children[index..index + 4];
            let raw = match mode {
                SearchMode::Query => centroids.kernel.routing_distances_validated(
                    [
                        slice[0].centroid(),
                        slice[1].centroid(),
                        slice[2].centroid(),
                        slice[3].centroid(),
                    ],
                    query,
                ),
                SearchMode::Write => centroids.kernel.placement_distances_validated(
                    [
                        slice[0].centroid(),
                        slice[1].centroid(),
                        slice[2].centroid(),
                        slice[3].centroid(),
                    ],
                    query,
                ),
            };
            for lane in 0..4 {
                let distance = match mode {
                    SearchMode::Query => {
                        centroids.kernel.leaf_routing_score(raw[lane], &slice[lane])
                    }
                    SearchMode::Write => raw[lane],
                };
                hits.push(Candidate {
                    node: (index + lane) as u32,
                    distance,
                });
            }
            index += 4;
        } else {
            let child = &centroids.children[index];
            let distance = match mode {
                SearchMode::Query => centroids
                    .kernel
                    .leaf_routing_score(centroids.distance(query, child.centroid()), child),
                SearchMode::Write => centroids
                    .kernel
                    .placement_distances_validated([query], child.centroid())[0],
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
        ktann_usearch::Stats {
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
    graph: &ktann_usearch::Graph,
    query: &[f32],
    beam: usize,
    ef: usize,
    working_bytes: usize,
    scratch: &mut Workspace,
    check: &dyn Fn() -> Result<()>,
    mode: SearchMode,
) -> Result<(Vec<Candidate>, ktann_usearch::Stats)> {
    centroids.validate_query(query, beam)?;
    if ef == 0 {
        return Err(Error::invalid_argument());
    }
    let beam = beam.min(centroids.children.len());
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
    if beam == centroids.children.len() {
        return search_exhaustive_scoring(centroids, query, mode, check);
    }
    let mut hits = Vec::new();
    hits.try_reserve_exact(beam).map_err(|_| limit())?;
    hits.resize(beam, Candidate::default());
    let distance = |_: u32, node: u32| {
        let child = &centroids.children[node as usize];
        match mode {
            SearchMode::Query => {
                let raw = centroids.distance(query, child.centroid());
                centroids.kernel.leaf_routing_score(raw, child)
            }
            SearchMode::Write => centroids
                .kernel
                .placement_distances_validated([query], child.centroid())[0],
        }
    };
    let distance_four = |_: u32, nodes: &[u32], output: &mut [f64]| match mode {
        SearchMode::Query => match *nodes {
            [a, b] => {
                let ca = &centroids.children[a as usize];
                let cb = &centroids.children[b as usize];
                let raw = centroids
                    .kernel
                    .routing_distances_validated([ca.centroid(), cb.centroid()], query);
                output[0] = centroids.kernel.leaf_routing_score(raw[0], ca);
                output[1] = centroids.kernel.leaf_routing_score(raw[1], cb);
            }
            [a, b, c] => {
                let ca = &centroids.children[a as usize];
                let cb = &centroids.children[b as usize];
                let cc = &centroids.children[c as usize];
                let raw = centroids.kernel.routing_distances_validated(
                    [ca.centroid(), cb.centroid(), cc.centroid()],
                    query,
                );
                output[0] = centroids.kernel.leaf_routing_score(raw[0], ca);
                output[1] = centroids.kernel.leaf_routing_score(raw[1], cb);
                output[2] = centroids.kernel.leaf_routing_score(raw[2], cc);
            }
            [a, b, c, d] => {
                let ca = &centroids.children[a as usize];
                let cb = &centroids.children[b as usize];
                let cc = &centroids.children[c as usize];
                let cd = &centroids.children[d as usize];
                let raw = centroids.kernel.routing_distances_validated(
                    [ca.centroid(), cb.centroid(), cc.centroid(), cd.centroid()],
                    query,
                );
                output[0] = centroids.kernel.leaf_routing_score(raw[0], ca);
                output[1] = centroids.kernel.leaf_routing_score(raw[1], cb);
                output[2] = centroids.kernel.leaf_routing_score(raw[2], cc);
                output[3] = centroids.kernel.leaf_routing_score(raw[3], cd);
            }
            _ => unreachable!("native distance batch width"),
        },
        SearchMode::Write => match *nodes {
            [a, b] => output.copy_from_slice(&centroids.kernel.placement_distances_validated(
                [
                    centroids.children[a as usize].centroid(),
                    centroids.children[b as usize].centroid(),
                ],
                query,
            )),
            [a, b, c] => output.copy_from_slice(&centroids.kernel.placement_distances_validated(
                [
                    centroids.children[a as usize].centroid(),
                    centroids.children[b as usize].centroid(),
                    centroids.children[c as usize].centroid(),
                ],
                query,
            )),
            [a, b, c, d] => {
                output.copy_from_slice(&centroids.kernel.placement_distances_validated(
                    [
                        centroids.children[a as usize].centroid(),
                        centroids.children[b as usize].centroid(),
                        centroids.children[c as usize].centroid(),
                        centroids.children[d as usize].centroid(),
                    ],
                    query,
                ))
            }
            _ => unreachable!("native distance batch width"),
        },
    };
    let stats = controlled(check, |proceed| {
        graph.search_batched(ef, &distance, &distance_four, proceed, scratch, &mut hits)
    })?;
    Ok((hits, stats))
}

/// Domain-separated seed framing uses the canonical Tree Key bytes and parent ID.
fn partition_seed(seed: [u8; 32], tree: &TreeKey, parent: PartitionKey) -> u64 {
    let mut hash = Sha256::new();
    hash.update(b"ktann/local-hnsw/v1\0");
    hash.update(seed);
    hash.update((tree.as_bytes().len() as u64).to_le_bytes());
    hash.update(tree.as_bytes());
    hash.update(parent.get().to_le_bytes());
    u64::from_le_bytes(
        hash.finalize()[..8]
            .try_into()
            .expect("eight-byte digest prefix"),
    )
}

fn limit() -> Error {
    Error::new(ErrorKind::LimitExceeded)
}

pub(crate) fn native_error(error: ktann_usearch::Error) -> Error {
    Error::new(match error {
        ktann_usearch::Error::InvalidArgument => ErrorKind::InvalidArgument,
        ktann_usearch::Error::LimitExceeded => ErrorKind::LimitExceeded,
        ktann_usearch::Error::Cancelled => ErrorKind::Cancelled,
        ktann_usearch::Error::Invariant => ErrorKind::Other,
        ktann_usearch::Error::InvalidEncoding => ErrorKind::Corruption,
    })
}

/// Preserve the caller's exact cancellation/deadline error across the C++ ABI.
fn controlled<T>(
    check: &dyn Fn() -> Result<()>,
    work: impl FnOnce(&dyn Fn() -> bool) -> std::result::Result<T, ktann_usearch::Error>,
) -> Result<T> {
    check()?;
    let error = Cell::new(None);
    let proceed = || match check() {
        Ok(()) => true,
        Err(failure) => {
            error.set(Some(failure));
            false
        }
    };
    let result = work(&proceed).map_err(native_error);
    match error.into_inner() {
        Some(error) => Err(error),
        None => result,
    }
}

/// Charge retained inputs, native allocations, and the caller's candidate buffers.
fn admit(
    centroids: usize,
    query: usize,
    candidate_slots: usize,
    native: usize,
    ceiling: usize,
) -> Result<()> {
    let bytes = candidate_slots
        .checked_mul(size_of::<Candidate>())
        .and_then(|bytes| bytes.checked_add(centroids))
        .and_then(|bytes| bytes.checked_add(query))
        .and_then(|bytes| bytes.checked_add(native))
        .and_then(|bytes| bytes.checked_add(1024));
    if bytes.is_none_or(|bytes| bytes > ceiling) {
        return Err(limit());
    }
    Ok(())
}

/// A max-heap entry using the same finite-distance/key ordering as traversal.
#[derive(Clone, Copy, Debug)]
struct Ranked(Candidate);

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_finite(self.0.distance, other.0.distance).then(self.0.node.cmp(&other.0.node))
    }
}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Ranked {}

#[cfg(test)]
pub(crate) mod tests;
