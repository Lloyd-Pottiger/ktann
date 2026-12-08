//! Decoupled snapshot-bound graph envelopes; callers supply entries from one snapshot.
//!
//! Computes domain-separated XXH3-128 digests (`BASE_KEYS_DIGEST_SEED`,
//! `GRAPH_BINDING_SEED`, `PAYLOAD_CHECKSUM_SEED`), builds `GraphDescriptor`
//! and `GraphChunk` KV records (`<= 100,000` bytes/chunk), and restores or
//! validates chunked topology payloads offline even after subsequent child
//! additions and deletions.

use std::sync::Arc;

use bytes::Bytes;
use xxhash_rust::xxh3::Xxh3;

use super::codec::{self, COMPACT_HEADER_BYTES};
use super::*;
use crate::api::{LogicalIndexId, Metric};
use crate::storage::values::{
    GRAPH_CHUNK_BYTES, GRAPH_MIN_NODES, GraphChunk, GraphDescriptor, MAX_GRAPH_NODES,
    PartitionHeader, eligible_for_persisted_graph,
};

/// Domain seed for `base_keys` digest embedded into `GraphDescriptor.binding`.
const BASE_KEYS_DIGEST_SEED: u64 = 0x4b54_414e_4e01_6701;

/// Domain seed for offline-verifiable descriptor binding.
const GRAPH_BINDING_SEED: u64 = 0x4b54_414e_4e01_6702;

/// Domain seed for chunked topology payload checksum.
const PAYLOAD_CHECKSUM_SEED: u64 = 0x4b54_414e_4e01_6703;

/// Snapshot source of a persisted internal partition graph; parameters come
/// from its Manifest.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GraphSource<'a> {
    pub(crate) index: LogicalIndexId,
    pub(crate) tree: &'a TreeKey,
    pub(crate) parent: PartitionKey,
    pub(crate) header: PartitionHeader,
    pub(crate) parameters: Parameters,
}

/// Encoded graph with cheap, format-sized slices for staged KV writes.
#[derive(Clone, Debug)]
pub(crate) struct GraphRecords {
    pub(crate) descriptor: GraphDescriptor,
    body: Bytes,
}

/// A completed graph build, with both persisted records and resident CSR topology.
#[derive(Debug)]
pub(crate) struct PreparedGraphRecords {
    pub(crate) records: GraphRecords,
    pub(crate) graph: Arc<Graph>,
}

impl GraphRecords {
    /// Yields contiguous ordinals without copying or retaining a second body.
    pub(crate) fn chunks(&self) -> impl Iterator<Item = (u32, GraphChunk)> + '_ {
        (0..self.descriptor.chunks()).map(|ordinal| {
            let start = ordinal as usize * GRAPH_CHUNK_BYTES;
            let end = (start + GRAPH_CHUNK_BYTES).min(self.body.len());
            (ordinal, GraphChunk(self.body.slice(start..end)))
        })
    }
}

/// Computes the domain-separated XXH3-128 digest over strictly ascending `base_keys`.
pub(crate) fn base_keys_digest(
    base_keys: &[PartitionKey],
    check: &dyn Fn() -> Result<()>,
) -> Result<[u8; 16]> {
    let mut hash = Xxh3::with_seed(BASE_KEYS_DIGEST_SEED);
    hash.update(b"ktann/local-hnsw/base-keys/v1\0");
    hash.update(&(base_keys.len() as u64).to_be_bytes());
    let mut buf = [0_u8; 256];
    let mut offset = 0_usize;
    for (idx, &key) in base_keys.iter().enumerate() {
        if idx % 256 == 0 {
            check()?;
        }
        buf[offset..offset + 8].copy_from_slice(&key.get().to_be_bytes());
        offset += 8;
        if offset == buf.len() {
            hash.update(&buf);
            offset = 0;
        }
    }
    if offset > 0 {
        hash.update(&buf[..offset]);
    }
    Ok(hash.digest128().to_le_bytes())
}

/// Computes the offline-verifiable 16-byte `GraphDescriptor.binding`:
/// `XXH3-128(index, tree, partition, M, ef_c, seed, metric, dim, graph_epoch, base_keys_digest)`.
pub(crate) fn descriptor_binding(
    source: GraphSource<'_>,
    kernel: MetricKernel,
    graph_epoch: u64,
    base_keys_digest: [u8; 16],
) -> [u8; 16] {
    let mut hash = Xxh3::with_seed(GRAPH_BINDING_SEED);
    hash.update(b"ktann/local-hnsw/binding/v1\0");
    hash.update(&source.index.get().to_be_bytes());
    hash.update(&(source.tree.as_bytes().len() as u64).to_be_bytes());
    hash.update(source.tree.as_bytes());
    hash.update(&source.parent.get().to_be_bytes());
    hash.update(&(source.parameters.m as u64).to_be_bytes());
    hash.update(&(source.parameters.ef_construction as u64).to_be_bytes());
    hash.update(&source.parameters.seed);
    hash.update(&[match kernel.metric() {
        Metric::L2 => 0,
        Metric::Cosine => 1,
        Metric::InnerProduct => 2,
    }]);
    hash.update(&(kernel.dimension() as u64).to_be_bytes());
    hash.update(&graph_epoch.to_be_bytes());
    hash.update(&base_keys_digest);
    hash.digest128().to_le_bytes()
}

/// Computes the domain-separated XXH3-128 checksum of an encoded graph payload
/// in chunk-sized slices with cancellation checks.
fn payload_checksum(payload: &[u8], check: &dyn Fn() -> Result<()>) -> Result<[u8; 16]> {
    let mut hash = Xxh3::with_seed(PAYLOAD_CHECKSUM_SEED);
    for chunk in payload.chunks(GRAPH_CHUNK_BYTES) {
        check()?;
        hash.update(chunk);
    }
    Ok(hash.digest128().to_le_bytes())
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

/// Builds and encodes one internal partition's graph for `source.header.cache_epoch()`.
///
/// Admission includes borrowed projections, construction, and encoding scratch.
pub(crate) fn build_records(
    body: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    let build_epoch = source.header.cache_epoch();
    if build_epoch == 0
        || !eligible_for_persisted_graph(source.header.level(), source.header.entry_count())
        || body.len() > MAX_GRAPH_NODES as usize
        || source.header.entry_count() as usize != body.len()
        || body.dimension() != kernel.dimension()
    {
        return Err(Error::invalid_argument());
    }
    let (graph, peak_bytes) = build_graph(
        body,
        kernel,
        source.parameters,
        source.tree,
        source.parent,
        working_bytes,
        check,
    )?;
    ::metrics::histogram!("ktann.routing.native_build_peak_bytes").record(peak_bytes as f64);
    let graph = Arc::new(graph);
    let records = persist_graph(
        body,
        kernel,
        &graph,
        source,
        build_epoch,
        working_bytes,
        check,
    )?;
    Ok(PreparedGraphRecords { records, graph })
}

pub(super) fn persist_graph(
    body: &InternalBody,
    kernel: MetricKernel,
    graph: &Graph,
    source: GraphSource<'_>,
    graph_epoch: u64,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<GraphRecords> {
    if graph_epoch == 0
        || !eligible_for_persisted_graph(source.header.level(), body.len() as u32)
        || body.len() > MAX_GRAPH_NODES as usize
        || graph.node_count() != body.len()
        || body.dimension() != kernel.dimension()
    {
        return Err(Error::invalid_argument());
    }
    let model = GraphMemoryModel::new(body.len(), kernel.dimension(), graph.connectivity())?;
    let projections = model.projections_bytes()?;
    if model.encode_bytes(projections, graph.resident_bytes(), graph.encoded_len())? > working_bytes
    {
        return Err(limit());
    }
    let bk_digest = base_keys_digest(graph.base_keys(), check)?;
    let payload = Bytes::from(graph.encode(check)?);
    let checksum = payload_checksum(&payload, check)?;
    let descriptor = GraphDescriptor {
        nodes: body.len() as u32,
        epoch: graph_epoch,
        bytes: payload.len() as u64,
        binding: descriptor_binding(source, kernel, graph_epoch, bk_digest),
        checksum,
    };
    Ok(GraphRecords {
        descriptor,
        body: payload,
    })
}

/// Validates snapshot header, parameter, node-count, and encoded-length bounds
/// for a persisted `descriptor` bound to `source.header.graph_epoch()`.
pub(crate) fn validate_descriptor_envelope(
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
) -> Result<usize> {
    if source.header.level() <= 1
        || source.header.graph_epoch() == 0
        || source.parameters.ef_construction < source.parameters.m
        || descriptor.nodes < GRAPH_MIN_NODES
        || descriptor.nodes > MAX_GRAPH_NODES
        || descriptor.epoch != source.header.graph_epoch()
    {
        return Err(corrupt());
    }
    let nodes = descriptor.nodes as usize;
    let length = usize::try_from(descriptor.bytes).map_err(|_| corrupt())?;
    let min_bytes = COMPACT_HEADER_BYTES
        .checked_add(nodes * size_of::<u64>())
        .ok_or_else(corrupt)?;
    if length < min_bytes
        || length > codec::encoded_bound(nodes, source.parameters.m).map_err(|_| corrupt())?
    {
        return Err(corrupt());
    }
    Ok(length)
}

/// Chunk-assembled graph topology bytes whose exact byte length and XXH3-128
/// payload checksum have already been verified against a [`GraphDescriptor`].
pub(crate) struct VerifiedGraphPayload {
    bytes: Vec<u8>,
    checksum: [u8; 16],
}

impl VerifiedGraphPayload {
    /// Returns the verified canonical topology payload bytes.
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl std::fmt::Debug for VerifiedGraphPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VerifiedGraphPayload")
            .field("bytes", &self.bytes.len())
            .finish()
    }
}

/// Streaming chunk assembler that validates contiguous ordinals and chunk
/// lengths while fusing XXH3-128 payload checksum hashing into each append.
pub(crate) struct ChunkAssembler {
    expected_chunks: u32,
    expected_bytes: usize,
    expected_checksum: [u8; 16],
    seen_chunks: u32,
    payload: Vec<u8>,
    hash: Xxh3,
}

impl ChunkAssembler {
    /// Allocates an exact-capacity payload buffer for a `descriptor` whose
    /// envelope has been validated to `length` bytes.
    pub(crate) fn new(descriptor: &GraphDescriptor, length: usize) -> Result<Self> {
        Ok(Self {
            expected_chunks: descriptor.chunks(),
            expected_bytes: length,
            expected_checksum: descriptor.checksum,
            seen_chunks: 0,
            payload: reserved_vec::<u8>(length)?,
            hash: Xxh3::with_seed(PAYLOAD_CHECKSUM_SEED),
        })
    }

    /// Validates the next contiguous chunk ordinal and payload width, hashing
    /// raw chunk bytes while hot in cache and appending them to the assembled
    /// buffer without requiring a [`GraphChunk`] wrapper.
    pub(crate) fn push_bytes(&mut self, ordinal: u32, bytes: &[u8]) -> Result<()> {
        let remaining = self
            .expected_bytes
            .checked_sub(self.payload.len())
            .ok_or_else(corrupt)?;
        let expected = remaining.min(GRAPH_CHUNK_BYTES);
        if ordinal != self.seen_chunks
            || self.seen_chunks >= self.expected_chunks
            || bytes.len() != expected
        {
            return Err(corrupt());
        }
        self.hash.update(bytes);
        self.payload.extend_from_slice(bytes);
        self.seen_chunks += 1;
        Ok(())
    }

    /// Validates the next contiguous chunk ordinal and payload width, hashing
    /// its bytes while hot in cache and appending them to the assembled buffer.
    #[cfg(test)]
    pub(crate) fn push(&mut self, ordinal: u32, chunk: &GraphChunk) -> Result<()> {
        self.push_bytes(ordinal, chunk.bytes())
    }

    /// Verifies complete chunk coverage, exact total length, and fused
    /// XXH3-128 checksum, returning the verified payload bytes.
    pub(crate) fn finish(self) -> Result<VerifiedGraphPayload> {
        if self.seen_chunks != self.expected_chunks
            || self.payload.len() != self.expected_bytes
            || self.hash.digest128().to_le_bytes() != self.expected_checksum
        {
            return Err(corrupt());
        }
        Ok(VerifiedGraphPayload {
            bytes: self.payload,
            checksum: self.expected_checksum,
        })
    }
}

/// Validates a chunk-assembled persisted graph payload completely in pure Rust
/// without allocating a flat-CSR graph instance (`Index::verify`), returning
/// its validated strictly ascending `base_keys`.
///
/// Enforces descriptor envelope, payload checksum, compact layout, strictly
/// ascending `base_keys`, offline `GraphDescriptor.binding`, strictly ascending
/// adjacency invariants, and directed layer-0 reachability.
pub(crate) fn validate_encoded_payload(
    source: GraphSource<'_>,
    kernel: MetricKernel,
    descriptor: &GraphDescriptor,
    encoded: &VerifiedGraphPayload,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<Box<[PartitionKey]>> {
    check()?;
    let length = validate_descriptor_envelope(source, descriptor)?;
    if encoded.as_bytes().len() != length || encoded.checksum != descriptor.checksum {
        return Err(corrupt());
    }
    let nodes = descriptor.nodes as usize;
    let model = GraphMemoryModel::new(nodes, kernel.dimension(), source.parameters.m)?;
    if model.validate_only(0, length)? > working_bytes {
        return Err(limit());
    }
    let base_keys = codec::validate_encoded(encoded.as_bytes(), nodes, source.parameters.m, check)?;
    let bk_digest = base_keys_digest(&base_keys, check)?;
    if descriptor.binding != descriptor_binding(source, kernel, descriptor.epoch, bk_digest) {
        return Err(corrupt());
    }
    Ok(base_keys)
}

/// Restores a complete graph for search loading from a checksum-verified
/// [`VerifiedGraphPayload`].
///
/// Enforces descriptor envelope, exact length, payload XXH3-128 checksum,
/// offline `GraphDescriptor.binding` over decoded `base_keys`, and all
/// structural CSR invariants fail-closed (panic-free decoding), while deferring
/// full layer-0 reachability DFS to `Index::verify`.
pub(crate) fn restore_graph_from_bytes(
    source: GraphSource<'_>,
    kernel: MetricKernel,
    descriptor: &GraphDescriptor,
    encoded: &VerifiedGraphPayload,
    check: &dyn Fn() -> Result<()>,
) -> Result<Graph> {
    check()?;
    let length = validate_descriptor_envelope(source, descriptor)?;
    let bytes = encoded.as_bytes();
    if bytes.len() != length {
        return Err(corrupt());
    }
    if encoded.checksum != descriptor.checksum {
        return Err(corrupt());
    }
    let nodes = descriptor.nodes as usize;
    let graph = Graph::decode_for_search(bytes, nodes, source.parameters.m, check)?;
    let bk_digest = base_keys_digest(graph.base_keys(), check)?;
    if descriptor.binding != descriptor_binding(source, kernel, descriptor.epoch, bk_digest) {
        return Err(corrupt());
    }
    Ok(graph)
}
