//! Complete snapshot-bound internal graph partitions, shared as one cached body.

use std::sync::Arc;

use super::persistence::{GraphPayload, GraphSource, binding, restore_graph_from_bytes};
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
    graph: Arc<Graph>,
    /// Present when constructed or fully verified by maintenance; `None` when
    /// restored on the fast ADR-0019 cold-search path (which defers 50 MiB
    /// centroid identity hashing and reachability DFS to `Index::verify`).
    verified_identity: Option<[u8; 16]>,
    descriptor: GraphDescriptor,
    level: u32,
    has_dispersion: bool,
}

impl InternalGraphBody {
    /// Takes the exact topology and shared SoA projections already validated by
    /// preparation without copying centroids.
    pub(crate) fn prepared_from_body(
        children: Arc<InternalBody>,
        kernel: MetricKernel,
        graph: Arc<Graph>,
        identity: [u8; 16],
        descriptor: GraphDescriptor,
        level: u32,
    ) -> Self {
        let has_dispersion = kernel.metric() == Metric::Cosine && children.has_dispersions();
        Self {
            children,
            kernel,
            graph,
            verified_identity: Some(identity),
            descriptor,
            level,
            has_dispersion,
        }
    }

    /// Complete owned allocation charge while waiting for commit.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.children
            .heap_bytes()
            .saturating_add(self.additional_bytes())
    }

    /// Restores persisted topology for cold search loading directly from an
    /// assembled encoded buffer (or checksum-verified [`persistence::VerifiedGraphPayload`])
    /// and canonically decoded SoA child projections.
    ///
    /// Enforces header/envelope bounds, payload XXH3-128 checksum, and all
    /// structural CSR bounds fail-closed while relying on `InternalBody`
    /// construction for strictly ascending child keys and deferring centroid
    /// hashing and full reachability DFS to `Index::verify` (ADR 0019).
    pub(crate) fn restore_from_bytes<P: GraphPayload + ?Sized>(
        children: Arc<InternalBody>,
        kernel: MetricKernel,
        source: GraphSource<'_>,
        descriptor: GraphDescriptor,
        encoded: &P,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        if children.len() > graph::MAX_ENGINE_NODES || children.dimension() != kernel.dimension() {
            return Err(corrupt());
        }
        debug_assert!(children.keys().windows(2).all(|pair| pair[0] < pair[1]));
        debug_assert!(
            (0..children.len()).all(|i| children.centroid(i).iter().all(|v| v.is_finite()))
        );
        let graph = restore_graph_from_bytes(source, children.len(), &descriptor, encoded, check)?;
        let has_dispersion = kernel.metric() == Metric::Cosine && children.has_dispersions();
        Ok(Self {
            children,
            kernel,
            graph: Arc::new(graph),
            verified_identity: None,
            descriptor,
            level: source.header.level(),
            has_dispersion,
        })
    }

    /// Restores and fully verifies persisted topology from `ChildEntry` values
    /// and chunks in unit tests.
    #[cfg(test)]
    pub(crate) fn restore(
        children: Box<[crate::storage::values::ChildEntry]>,
        kernel: MetricKernel,
        source: GraphSource<'_>,
        descriptor: GraphDescriptor,
        chunks: Vec<(u32, crate::storage::values::GraphChunk)>,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let body = InternalBody::try_from_child_entries(&children, kernel.dimension(), check)
            .map_err(|error| {
                if error.kind() == ErrorKind::InvalidArgument {
                    corrupt()
                } else {
                    error
                }
            })?;
        let (graph, identity) = persistence::restore_graph(
            &body,
            kernel,
            source,
            &descriptor,
            chunks,
            working_bytes,
            check,
        )?;
        let has_dispersion = kernel.metric() == Metric::Cosine && body.has_dispersions();
        Ok(Self {
            children: Arc::new(body),
            kernel,
            graph: Arc::new(graph),
            verified_identity: Some(identity),
            descriptor,
            level: source.header.level(),
            has_dispersion,
        })
    }

    /// Authoritative SoA child projections used by routing and edge validation.
    pub(crate) fn body(&self) -> &InternalBody {
        &self.children
    }

    /// Shared `Arc<InternalBody>` handle for zero-copy cache upgrades and reuse.
    pub(crate) const fn body_arc(&self) -> &Arc<InternalBody> {
        &self.children
    }

    /// Validated immutable flat-CSR graph topology owned by this body.
    pub(crate) fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Shared `Arc<Graph>` handle for zero-copy reuse on unchanged-topology epochs.
    pub(crate) const fn graph_arc(&self) -> &Arc<Graph> {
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

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
