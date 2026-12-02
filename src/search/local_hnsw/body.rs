//! Complete snapshot-bound internal graph partitions, shared as one cached body.

use super::persistence::{GraphSource, binding, restore_graph_from_bytes};
use super::*;
use crate::search::cache::InternalBody;
use crate::storage::values::{GraphDescriptor, PartitionHeader};

/// One internal graph body: authoritative SoA child projections, metric kernel,
/// validated topology, and source identity have a single owner.
/// No self-reference or native vector copy is needed. Each query owns its scratch.
#[derive(Debug)]
pub(crate) struct InternalGraphBody {
    children: InternalBody,
    kernel: MetricKernel,
    graph: ktann_usearch::Graph,
    identity: [u8; 32],
    descriptor: GraphDescriptor,
    level: u32,
    centroid_bytes: usize,
}

impl InternalGraphBody {
    /// Takes the exact native topology and projections already validated by preparation.
    pub(crate) fn prepared(
        children: Vec<ChildEntry>,
        kernel: MetricKernel,
        graph: ktann_usearch::Graph,
        identity: [u8; 32],
        descriptor: GraphDescriptor,
        level: u32,
    ) -> Self {
        let children = InternalBody::from_child_entries(&children, kernel.dimension());
        let centroid_bytes = children.heap_bytes();
        Self {
            children,
            kernel,
            graph,
            identity,
            descriptor,
            level,
            centroid_bytes,
        }
    }

    /// Complete owned allocation charge while waiting for commit.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.centroid_bytes + self.additional_bytes()
    }

    /// Restores persisted topology directly from an assembled encoded buffer and
    /// SoA child projections without copying centroids or chunks.
    pub(crate) fn restore_from_bytes(
        children: InternalBody,
        kernel: MetricKernel,
        source: GraphSource<'_>,
        descriptor: GraphDescriptor,
        encoded: &[u8],
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let centroids =
            Centroids::from_soa(kernel, &children, children.len(), check).map_err(|error| {
                if error.kind() == ErrorKind::InvalidArgument {
                    corrupt()
                } else {
                    error
                }
            })?;
        let centroid_bytes = centroids.bytes;
        let (graph, identity) = restore_graph_from_bytes(
            centroids,
            source,
            &descriptor,
            encoded,
            working_bytes,
            check,
        )?;
        Ok(Self {
            children,
            kernel,
            graph,
            identity,
            descriptor,
            level: source.header.level(),
            centroid_bytes,
        })
    }

    /// Restores persisted topology from `ChildEntry` values and chunks in tests.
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
        let body = InternalBody::from_child_entries(&children, kernel.dimension());
        let centroids = Centroids::from_soa(kernel, &body, body.len(), check).map_err(|error| {
            if error.kind() == ErrorKind::InvalidArgument {
                corrupt()
            } else {
                error
            }
        })?;
        let centroid_bytes = centroids.bytes;
        let (graph, identity) = persistence::restore_graph(
            centroids,
            source,
            &descriptor,
            chunks,
            working_bytes,
            check,
        )?;
        Ok(Self {
            children: body,
            kernel,
            graph,
            identity,
            descriptor,
            level: source.header.level(),
            centroid_bytes,
        })
    }

    /// Authoritative SoA child projections used by routing and edge validation.
    pub(crate) const fn body(&self) -> &InternalBody {
        &self.children
    }

    /// Validated immutable native graph topology owned by this body.
    pub(crate) const fn graph(&self) -> &ktann_usearch::Graph {
        &self.graph
    }

    /// Fast warm-hit header consistency check under ADR 0019 / ADR 0029:
    /// `PartitionCache` already matched `(index, tree, partition, kind, epoch)`.
    pub(crate) fn matches_header(&self, header: PartitionHeader) -> bool {
        self.level == header.level()
            && self.children.len() == header.entry_count() as usize
            && self.descriptor.nodes == header.entry_count()
            && self.descriptor.epoch == header.cache_epoch()
    }

    /// Validates the full snapshot descriptor binding for maintenance transitions
    /// that already read `GraphDescriptor` for fencing.
    pub(crate) fn matches(&self, source: GraphSource<'_>, descriptor: &GraphDescriptor) -> bool {
        self.level == source.header.level()
            && self.descriptor == *descriptor
            && descriptor.binding == binding(self.identity, source.index, source.header)
    }

    /// Resident ownership in addition to the SoA entries already charged by the reader.
    pub(crate) fn additional_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_sub(size_of::<InternalBody>())
            .saturating_add(32)
            .saturating_add(self.graph.resident_bytes())
    }

    fn centroids(&self) -> Centroids<'_> {
        Centroids::from_validated_soa(self.kernel, &self.children, self.centroid_bytes)
    }

    /// Exact baseline over the same validated centroid allocation.
    pub(crate) fn exact(
        &self,
        query: &[f32],
        beam: usize,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<Candidate>> {
        self.centroids().exact(query, beam, working_bytes, check)
    }

    /// Exhaustive query scoring when `beam >= children.len()`, skipping workspace allocation.
    pub(crate) fn search_exhaustive(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<Candidate>, ktann_usearch::Stats)> {
        let centroids = self.centroids();
        centroids.validate_query(query, beam)?;
        if ef == 0 {
            return Err(Error::invalid_argument());
        }
        admit(
            self.centroid_bytes,
            query.len() * 4,
            self.children.len(),
            self.graph.resident_bytes(),
            working_bytes,
        )?;
        super::search_exhaustive_scoring(centroids, query, super::SearchMode::Query, check)
    }

    /// Maximum native workspace bytes that [`Self::search`] admits under `working_bytes`.
    pub(crate) fn search_scratch_ceiling(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        working_bytes: usize,
    ) -> Result<usize> {
        let centroids = self.centroids();
        centroids.validate_query(query, beam)?;
        if ef == 0 {
            return Err(Error::invalid_argument());
        }
        let fixed = beam
            .min(self.children.len())
            .checked_mul(size_of::<Candidate>())
            .and_then(|bytes| bytes.checked_add(self.centroid_bytes))
            .and_then(|bytes| bytes.checked_add(query.len().checked_mul(size_of::<f32>())?))
            .and_then(|bytes| bytes.checked_add(self.graph.resident_bytes()))
            .and_then(|bytes| bytes.checked_add(1024))
            .ok_or_else(limit)?;
        working_bytes.checked_sub(fixed).ok_or_else(limit)
    }

    /// Admission by the owning reader includes the body and all query state.
    pub(crate) fn search(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        working_bytes: usize,
        scratch: &mut Workspace,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<Candidate>, ktann_usearch::Stats)> {
        search_graph(
            self.centroids(),
            &self.graph,
            query,
            beam,
            ef,
            working_bytes,
            scratch,
            check,
        )
    }

    /// Scores groups of two to four neighbors for foreground write placement without
    /// padding, dispersion, or extra scores.
    pub(crate) fn search_batched(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        working_bytes: usize,
        scratch: &mut Workspace,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<Candidate>, ktann_usearch::Stats)> {
        super::search_graph_scoring(
            self.centroids(),
            &self.graph,
            query,
            beam,
            ef,
            working_bytes,
            scratch,
            check,
            super::SearchMode::Write,
        )
    }
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
