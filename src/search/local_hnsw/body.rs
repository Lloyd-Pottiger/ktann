//! Complete snapshot-bound internal graph partitions, shared as one cached body.

use std::sync::Arc;

use super::persistence::{GraphSource, binding, restore_graph_from_bytes};
use super::*;
use crate::api::Metric;
use crate::search::cache::InternalBody;
use crate::storage::values::{GraphDescriptor, PartitionHeader};

/// One internal graph body: authoritative SoA child projections (shared via
/// `Arc<InternalBody>`), metric kernel, validated flat-CSR topology, and
/// descriptor metadata have a single owner. Each query owns its scratch.
#[derive(Debug)]
pub(crate) struct InternalGraphBody {
    children: Arc<InternalBody>,
    kernel: MetricKernel,
    graph: Graph,
    /// Present when constructed or fully verified by maintenance; `None` when
    /// restored on the fast ADR-0019 cold-search path (which defers 50 MiB
    /// centroid identity hashing and reachability DFS to `Index::verify`).
    verified_identity: Option<[u8; 16]>,
    descriptor: GraphDescriptor,
    level: u32,
    centroid_bytes: usize,
    has_dispersion: bool,
}

impl InternalGraphBody {
    /// Takes the exact topology and projections already validated by preparation.
    pub(crate) fn prepared(
        children: Vec<ChildEntry>,
        kernel: MetricKernel,
        graph: Graph,
        identity: [u8; 16],
        descriptor: GraphDescriptor,
        level: u32,
    ) -> Self {
        let children = Arc::new(InternalBody::from_child_entries(
            &children,
            kernel.dimension(),
        ));
        let centroid_bytes = children.heap_bytes();
        let has_dispersion = has_nonzero_dispersion(kernel, &children);
        Self {
            children,
            kernel,
            graph,
            verified_identity: Some(identity),
            descriptor,
            level,
            centroid_bytes,
            has_dispersion,
        }
    }

    /// Complete owned allocation charge while waiting for commit.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.centroid_bytes + self.additional_bytes()
    }

    /// Restores persisted topology for cold search loading directly from an
    /// assembled encoded buffer and canonically decoded SoA child projections.
    ///
    /// Enforces header/envelope bounds, strictly ascending child keys, payload
    /// XXH3-128 checksum, and all structural CSR bounds fail-closed without
    /// hashing centroid coordinates or running a full reachability DFS (both
    /// audited by `Index::verify` per ADR 0019).
    pub(crate) fn restore_from_bytes(
        children: Arc<InternalBody>,
        kernel: MetricKernel,
        source: GraphSource<'_>,
        descriptor: GraphDescriptor,
        encoded: &[u8],
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        validate_canonical_internal_body(&children, kernel.dimension(), check)?;
        let centroid_bytes = children.heap_bytes();
        let graph = restore_graph_from_bytes(source, children.len(), &descriptor, encoded, check)?;
        let has_dispersion = has_nonzero_dispersion(kernel, &children);
        Ok(Self {
            children,
            kernel,
            graph,
            verified_identity: None,
            descriptor,
            level: source.header.level(),
            centroid_bytes,
            has_dispersion,
        })
    }

    /// Restores and fully verifies persisted topology from `ChildEntry` values
    /// and chunks in unit tests.
    #[cfg(test)]
    pub(crate) fn restore(
        children: Box<[ChildEntry]>,
        kernel: MetricKernel,
        source: GraphSource<'_>,
        descriptor: GraphDescriptor,
        chunks: Vec<(u32, crate::storage::values::GraphChunk)>,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let centroids =
            Centroids::new(kernel, &children, children.len(), check).map_err(|error| {
                if error.kind() == ErrorKind::InvalidArgument {
                    corrupt()
                } else {
                    error
                }
            })?;
        let (graph, identity) = persistence::restore_graph(
            centroids,
            source,
            &descriptor,
            chunks,
            working_bytes,
            check,
        )?;
        let body = Arc::new(InternalBody::from_child_entries(
            &children,
            kernel.dimension(),
        ));
        let centroid_bytes = body.heap_bytes();
        let has_dispersion = has_nonzero_dispersion(kernel, &body);
        Ok(Self {
            children: body,
            kernel,
            graph,
            verified_identity: Some(identity),
            descriptor,
            level: source.header.level(),
            centroid_bytes,
            has_dispersion,
        })
    }

    /// Authoritative SoA child projections used by routing and edge validation.
    pub(crate) fn body(&self) -> &InternalBody {
        &self.children
    }

    /// Shared `Arc<InternalBody>` handle for zero-copy cache upgrades and reuse.
    #[expect(
        dead_code,
        reason = "prepared for Wave 2 zero-copy BodyEntries::Internal(Arc<InternalBody>) upgrades"
    )]
    pub(crate) const fn body_arc(&self) -> &Arc<InternalBody> {
        &self.children
    }

    /// Validated immutable flat-CSR graph topology owned by this body.
    pub(crate) const fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns the verified source identity digest if this body was constructed
    /// by preparation or full verified restoration.
    pub(crate) const fn verified_identity(&self) -> Option<[u8; 16]> {
        self.verified_identity
    }

    /// Fast warm-hit header consistency check under ADR 0019 / ADR 0029:
    /// `PartitionCache` already matched `(index, tree, partition, kind, epoch)`.
    pub(crate) fn matches_header(&self, header: PartitionHeader) -> bool {
        self.level == header.level()
            && self.children.len() == header.entry_count() as usize
            && self.descriptor.nodes == header.entry_count()
            && self.descriptor.epoch == header.cache_epoch()
    }

    /// Validates snapshot level and descriptor metadata against `source` and
    /// `descriptor`. When `verified_identity` is present, also validates the
    /// snapshot binding; when absent (search-restored body), callers must
    /// separately verify centroid binding and reachability before mutating.
    pub(crate) fn matches_descriptor(
        &self,
        source: GraphSource<'_>,
        descriptor: &GraphDescriptor,
    ) -> bool {
        self.level == source.header.level()
            && self.descriptor == *descriptor
            && self
                .verified_identity
                .is_none_or(|id| descriptor.binding == binding(id, source.index, source.header))
    }

    /// Resident ownership in addition to the SoA entries already charged by the reader.
    pub(crate) fn additional_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(32)
            .saturating_add(self.graph.resident_bytes())
    }

    /// Exhaustive query scoring when `beam >= children.len()`, skipping workspace
    /// allocation and writing mapped `(PartitionKey, f64)` results directly into `out`.
    pub(crate) fn search_exhaustive_into(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        out: &mut Vec<(PartitionKey, f64)>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Stats> {
        if beam == 0 || ef == 0 {
            return Err(Error::invalid_argument());
        }
        self.kernel.validate_routing(query)?;
        super::search_soa_exhaustive_into(
            &self.children,
            self.kernel,
            self.has_dispersion,
            query,
            super::SearchMode::Query,
            out,
            check,
        )
    }

    /// Serving query HNSW search writing mapped `(PartitionKey, f64)` directly
    /// into `out` without intermediate `Vec<Candidate>` allocations.
    pub(crate) fn search_into(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        scratch: &mut Workspace,
        out: &mut Vec<(PartitionKey, f64)>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Stats> {
        super::search_soa_into(
            &self.children,
            self.kernel,
            self.has_dispersion,
            &self.graph,
            query,
            beam,
            ef,
            super::SearchMode::Query,
            scratch,
            out,
            check,
        )
    }

    /// Foreground write placement HNSW search writing mapped `(PartitionKey, f64)`
    /// directly into `out` using the clustering metric and no dispersion penalty.
    pub(crate) fn write_search_into(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        scratch: &mut Workspace,
        out: &mut Vec<(PartitionKey, f64)>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Stats> {
        super::search_soa_into(
            &self.children,
            self.kernel,
            false,
            &self.graph,
            query,
            beam,
            ef,
            super::SearchMode::Write,
            scratch,
            out,
            check,
        )
    }
}

fn has_nonzero_dispersion(kernel: MetricKernel, body: &InternalBody) -> bool {
    kernel.metric() == Metric::Cosine && (0..body.len()).any(|i| body.dispersion(i) > 0.0)
}

fn validate_canonical_internal_body(
    body: &InternalBody,
    dimension: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    if body.len() > crate::api::MAX_PARTITION_ENTRIES as usize || body.dimension() != dimension {
        return Err(corrupt());
    }
    check()?;
    let mut previous = None;
    for (index, &key) in body.keys().iter().enumerate() {
        if index % 64 == 0 {
            check()?;
        }
        if previous.is_some_and(|prev| prev >= key) {
            return Err(corrupt());
        }
        debug_assert!(body.centroid(index).iter().all(|v| v.is_finite()));
        previous = Some(key);
    }
    Ok(())
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
