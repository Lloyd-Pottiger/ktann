//! Complete snapshot-bound internal graph partitions, shared as one cached body.

use super::persistence::{GraphSource, binding, restore_graph};
use super::*;
use crate::storage::values::{GraphChunk, GraphDescriptor};

/// One internal graph body: authoritative child projections, metric kernel,
/// validated topology and source identity have a single owner.
/// No self-reference or native vector copy is needed. Each query owns its scratch.
#[derive(Debug)]
pub(crate) struct InternalGraphBody {
    children: Box<[ChildEntry]>,
    kernel: MetricKernel,
    graph: ktann_usearch::Graph,
    identity: [u8; 32],
    descriptor: GraphDescriptor,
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
        centroid_bytes: usize,
    ) -> Self {
        Self {
            children: children.into_boxed_slice(),
            kernel,
            graph,
            identity,
            descriptor,
            centroid_bytes,
        }
    }

    /// Complete owned allocation charge while waiting for commit.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.centroid_bytes + self.additional_bytes()
    }

    /// Restores persisted topology without invoking construction or changing quality parameters.
    pub(crate) fn restore(
        children: Box<[ChildEntry]>,
        kernel: MetricKernel,
        source: GraphSource<'_>,
        descriptor: GraphDescriptor,
        chunks: Vec<(u32, GraphChunk)>,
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
        let centroid_bytes = centroids.bytes;
        let (graph, identity) =
            restore_graph(centroids, source, &descriptor, chunks, working_bytes, check)?;
        Ok(Self {
            children,
            kernel,
            graph,
            identity,
            descriptor,
            centroid_bytes,
        })
    }

    /// Authoritative projections used by both routing modes and edge validation.
    pub(crate) fn children(&self) -> &[ChildEntry] {
        &self.children
    }

    /// Validated immutable native graph topology owned by this body.
    pub(crate) const fn graph(&self) -> &ktann_usearch::Graph {
        &self.graph
    }

    /// Validates the snapshot envelope even on a warm read. Identity includes index,
    /// tree, parent, configuration, metric, canonical children and centroids.
    pub(crate) fn matches(&self, source: GraphSource<'_>, descriptor: &GraphDescriptor) -> bool {
        self.descriptor == *descriptor
            && descriptor.binding == binding(self.identity, source.index, source.header)
    }

    /// Resident ownership in addition to the entries already charged by the reader.
    pub(crate) fn additional_bytes(&self) -> usize {
        size_of::<Self>() + 32 + self.graph.resident_bytes()
    }

    /// Exact baseline over the same validated centroid allocation.
    pub(crate) fn exact(
        &self,
        query: &[f32],
        beam: usize,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<Candidate>> {
        Centroids {
            kernel: self.kernel,
            children: &self.children,
            bytes: self.centroid_bytes,
        }
        .exact(query, beam, working_bytes, check)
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
        let centroids = Centroids {
            kernel: self.kernel,
            children: &self.children,
            bytes: self.centroid_bytes,
        };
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
        let centroids = Centroids {
            kernel: self.kernel,
            children: &self.children,
            bytes: self.centroid_bytes,
        };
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
            Centroids {
                kernel: self.kernel,
                children: &self.children,
                bytes: self.centroid_bytes,
            },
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
            Centroids {
                kernel: self.kernel,
                children: &self.children,
                bytes: self.centroid_bytes,
            },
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
