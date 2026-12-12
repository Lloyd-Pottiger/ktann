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

use super::codec;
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

/// Builds and directly encodes one internal partition's graph records for
/// `source.header.cache_epoch()` from sorted [`graph::MutableGraph`], without
/// freezing a throwaway flat-CSR [`Arc<Graph>`] (Bulk Build).
pub(crate) fn build_records_direct(
    body: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<GraphRecords> {
    let build_epoch = source.header.cache_epoch();
    if build_epoch == 0
        || !eligible_for_persisted_graph(source.header.level(), source.header.entry_count())
        || body.len() > MAX_GRAPH_NODES as usize
        || source.header.entry_count() as usize != body.len()
        || body.dimension() != kernel.dimension()
        || source.parameters.ef_construction < source.parameters.m
    {
        return Err(Error::invalid_argument());
    }
    let model = GraphMemoryModel::new(body.len(), kernel.dimension(), source.parameters.m)?;
    if model.build_and_encode_direct(kernel.metric())? > working_bytes {
        return Err(limit());
    }
    let (mut mg, prior_peak) = build_mutable_for_body(
        body,
        kernel,
        source.parameters,
        source.tree,
        source.parent,
        check,
    )?;
    let (payload, encode_peak) = mg.encode_canonical(body.keys(), check)?;
    let peak_bytes = prior_peak.max(encode_peak);
    drop(mg);
    ::metrics::histogram!("ktann.routing.native_build_peak_bytes").record(peak_bytes as f64);
    finalize_records(body.keys(), payload, kernel, source, build_epoch, check)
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
    let payload = graph.encode(check)?;
    finalize_records(
        graph.base_keys(),
        payload,
        kernel,
        source,
        graph_epoch,
        check,
    )
}

/// Computes offline binding and payload checksum for already-encoded compact
/// topology bytes, wrapping them into [`GraphRecords`].
fn finalize_records(
    base_keys: &[PartitionKey],
    payload: Vec<u8>,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    graph_epoch: u64,
    check: &dyn Fn() -> Result<()>,
) -> Result<GraphRecords> {
    let bk_digest = base_keys_digest(base_keys, check)?;
    let payload = Bytes::from(payload);
    let checksum = payload_checksum(&payload, check)?;
    let descriptor = GraphDescriptor {
        nodes: base_keys.len() as u32,
        bytes: payload.len() as u64,
        binding: descriptor_binding(source, kernel, graph_epoch, bk_digest),
        checksum,
    };
    Ok(GraphRecords {
        descriptor,
        body: payload,
    })
}

/// Upper bounds on one persisted graph's base node count and encoded length,
/// derived from its snapshot Header alone so cold loads admit working memory
/// before the descriptor arrives in the same scan as the chunks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GraphShapeBound {
    pub(crate) nodes: usize,
    pub(crate) encoded_len: usize,
}

impl GraphShapeBound {
    /// Bounds the graph published at `header.graph_epoch()` under connectivity `m`.
    ///
    /// The graph was built over the `entry_count` children present when
    /// `child_edits == graph_edits`; each later membership edit adds one to
    /// `child_edits` and changes `entry_count` by one, so the base node count
    /// is at most `entry_count + (child_edits - graph_edits)`.
    pub(crate) fn for_header(header: PartitionHeader, m: usize) -> Result<Self> {
        let drift = header
            .child_edits()
            .checked_sub(header.graph_edits())
            .ok_or_else(corrupt)?;
        let nodes = u64::from(header.entry_count())
            .saturating_add(drift)
            .min(u64::from(MAX_GRAPH_NODES)) as usize;
        if header.level() <= 1 || header.graph_epoch() == 0 || nodes < GRAPH_MIN_NODES as usize {
            return Err(corrupt());
        }
        Ok(Self {
            nodes,
            encoded_len: codec::encoded_bound(nodes, m).map_err(|_| corrupt())?,
        })
    }
}

/// A persisted [`GraphDescriptor`] whose envelope has been validated against
/// one snapshot [`GraphSource`] by [`validate_descriptor_envelope`].
#[derive(Debug)]
pub(crate) struct GraphEnvelope {
    descriptor: GraphDescriptor,
    encoded_len: usize,
}

impl GraphEnvelope {
    /// Returns the persisted graph's base node count.
    pub(crate) const fn node_count(&self) -> usize {
        self.descriptor.nodes as usize
    }

    /// Returns the exact encoded topology payload length in bytes.
    pub(crate) const fn encoded_len(&self) -> usize {
        self.encoded_len
    }
}

/// Validates a decoded `descriptor` against its snapshot `source`: internal
/// level, a published `graph_epoch`, and an encoded length within the
/// Manifest connectivity bound.
///
/// Node-count and minimum-length bounds are enforced by the canonical
/// `GraphDescriptor` codec.
pub(crate) fn validate_descriptor_envelope(
    source: GraphSource<'_>,
    descriptor: GraphDescriptor,
) -> Result<GraphEnvelope> {
    if source.header.level() <= 1
        || source.header.graph_epoch() == 0
        || source.parameters.ef_construction < source.parameters.m
    {
        return Err(corrupt());
    }
    let encoded_len = usize::try_from(descriptor.bytes).map_err(|_| corrupt())?;
    if encoded_len
        > codec::encoded_bound(descriptor.nodes as usize, source.parameters.m)
            .map_err(|_| corrupt())?
    {
        return Err(corrupt());
    }
    Ok(GraphEnvelope {
        descriptor,
        encoded_len,
    })
}

/// Chunk-assembled graph topology bytes whose exact byte length and XXH3-128
/// payload checksum have been verified against their envelope-validated
/// [`GraphDescriptor`].
pub(crate) struct VerifiedGraphPayload {
    bytes: Vec<u8>,
    descriptor: GraphDescriptor,
}

impl VerifiedGraphPayload {
    /// Returns the verified canonical topology payload bytes.
    #[cfg(feature = "benchmark")]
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
    envelope: GraphEnvelope,
    seen_chunks: u32,
    payload: Vec<u8>,
    hash: Xxh3,
}

impl ChunkAssembler {
    /// Validates `descriptor` against `source` and the Header-derived `bound`
    /// already admitted for it, then allocates its payload buffer.
    pub(crate) fn bounded(
        source: GraphSource<'_>,
        bound: GraphShapeBound,
        descriptor: GraphDescriptor,
    ) -> Result<Self> {
        let envelope = validate_descriptor_envelope(source, descriptor)?;
        if envelope.node_count() > bound.nodes || envelope.encoded_len > bound.encoded_len {
            return Err(corrupt());
        }
        Self::new(envelope)
    }

    /// Allocates an exact-capacity payload buffer for a validated `envelope`.
    pub(crate) fn new(envelope: GraphEnvelope) -> Result<Self> {
        Ok(Self {
            payload: reserved_vec::<u8>(envelope.encoded_len)?,
            envelope,
            seen_chunks: 0,
            hash: Xxh3::with_seed(PAYLOAD_CHECKSUM_SEED),
        })
    }

    /// Validates the next contiguous chunk ordinal and payload width, hashing
    /// raw chunk bytes while hot in cache and appending them to the assembled
    /// buffer.
    pub(crate) fn push_bytes(&mut self, ordinal: u32, bytes: &[u8]) -> Result<()> {
        let remaining = self
            .envelope
            .encoded_len
            .checked_sub(self.payload.len())
            .ok_or_else(corrupt)?;
        let expected = remaining.min(GRAPH_CHUNK_BYTES);
        if ordinal != self.seen_chunks
            || self.seen_chunks >= self.envelope.descriptor.chunks()
            || bytes.len() != expected
        {
            return Err(corrupt());
        }
        self.hash.update(bytes);
        self.payload.extend_from_slice(bytes);
        self.seen_chunks += 1;
        Ok(())
    }

    /// Verifies complete chunk coverage, exact total length, and fused
    /// XXH3-128 checksum, returning the verified payload bytes.
    pub(crate) fn finish(self) -> Result<VerifiedGraphPayload> {
        let descriptor = self.envelope.descriptor;
        if self.seen_chunks != descriptor.chunks()
            || self.payload.len() != self.envelope.encoded_len
            || self.hash.digest128().to_le_bytes() != descriptor.checksum
        {
            return Err(corrupt());
        }
        Ok(VerifiedGraphPayload {
            bytes: self.payload,
            descriptor,
        })
    }
}

/// Validates a chunk-assembled persisted graph payload completely in pure Rust
/// without allocating a flat-CSR graph instance (`Index::verify`), returning
/// its validated strictly ascending `base_keys`.
///
/// Enforces compact layout, strictly ascending `base_keys`, offline
/// `GraphDescriptor.binding`, strictly ascending adjacency invariants, and
/// directed layer-0 reachability.
pub(crate) fn validate_encoded_payload(
    source: GraphSource<'_>,
    kernel: MetricKernel,
    encoded: &VerifiedGraphPayload,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<Box<[PartitionKey]>> {
    check()?;
    let descriptor = &encoded.descriptor;
    let nodes = descriptor.nodes as usize;
    let model = GraphMemoryModel::new(nodes, kernel.dimension(), source.parameters.m)?;
    if model.validate_only(0, encoded.bytes.len())? > working_bytes {
        return Err(limit());
    }
    let base_keys = codec::validate_encoded(&encoded.bytes, nodes, source.parameters.m, check)?;
    verify_binding(source, kernel, descriptor, &base_keys, check)?;
    Ok(base_keys)
}

/// Restores a complete graph for search loading from a verified payload.
///
/// Enforces offline `GraphDescriptor.binding` over decoded `base_keys` and all
/// structural CSR invariants fail-closed (panic-free decoding), while
/// deferring full layer-0 reachability DFS to `Index::verify`.
pub(crate) fn restore_graph_from_bytes(
    source: GraphSource<'_>,
    kernel: MetricKernel,
    encoded: &VerifiedGraphPayload,
    check: &dyn Fn() -> Result<()>,
) -> Result<Graph> {
    check()?;
    let descriptor = &encoded.descriptor;
    let graph = Graph::decode_for_search(
        &encoded.bytes,
        descriptor.nodes as usize,
        source.parameters.m,
        check,
    )?;
    verify_binding(source, kernel, descriptor, graph.base_keys(), check)?;
    Ok(graph)
}

/// Fails closed unless `descriptor.binding` matches `source` (including its
/// Header's `graph_epoch`), `kernel`, and the decoded `base_keys`.
fn verify_binding(
    source: GraphSource<'_>,
    kernel: MetricKernel,
    descriptor: &GraphDescriptor,
    base_keys: &[PartitionKey],
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let bk_digest = base_keys_digest(base_keys, check)?;
    let expected = descriptor_binding(source, kernel, source.header.graph_epoch(), bk_digest);
    if descriptor.binding != expected {
        return Err(corrupt());
    }
    Ok(())
}

#[cfg(test)]
mod direct_encode_tests {
    use super::*;
    use crate::api::LogicalIndexId;
    use crate::search::numeric::VectorKernel;
    use crate::storage::values::{ChildEntry, PartitionTransition};

    fn fixture_body(metric: Metric, n: usize, dim: usize) -> (InternalBody, MetricKernel) {
        let kernel = VectorKernel::new(dim, metric, [5; 32]).unwrap();
        let mut state = 0x51a7_9b23_u64;
        let rows: Vec<(PartitionKey, ChildEntry)> = (0..n)
            .map(|i| {
                let mut v: Vec<f32> = (0..dim)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        ((state >> 40) as f32 / (1_u32 << 24) as f32) * 2.0 - 1.0
                    })
                    .collect();
                if metric == Metric::Cosine {
                    kernel.normalize_centroid_in_place(&mut v).unwrap();
                }
                let key = PartitionKey::new(i as u64 * 7 + 11).unwrap();
                (key, ChildEntry::new(v))
            })
            .collect();
        let body = InternalBody::try_from_child_entries(&rows, dim, &|| Ok(())).unwrap();
        (body, kernel.metric_kernel())
    }

    #[test]
    fn direct_mutable_graph_encode_is_bit_identical_to_csr_encode() {
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let parent = PartitionKey::new(42).unwrap();
        let index = LogicalIndexId::new(9).unwrap();
        let params = Parameters {
            m: 12,
            ef_construction: 64,
            seed: [19; 32],
        };
        let n = crate::storage::values::GRAPH_MIN_NODES as usize;
        let dim = 16;

        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let (body, kernel) = fixture_body(metric, n, dim);
            let header = PartitionHeader::new_internal(
                2,
                n as u32,
                5,
                None,
                PartitionTransition::Ready,
                n as u64,
                0,
                0,
                body.child_digest(),
            )
            .unwrap();
            let source = GraphSource {
                index,
                tree: &tree,
                parent,
                header,
                parameters: params,
            };

            let model = GraphMemoryModel::new(n, dim, params.m).unwrap();
            let direct_need = model.build_and_encode_direct(metric).unwrap();
            let projections = model.projections_bytes().unwrap();
            let csr_build_need = model.build_or_update(projections, metric).unwrap();
            assert!(
                direct_need < csr_build_need,
                "direct encode bound ({direct_need}) must save the CSR allocation vs {csr_build_need}"
            );

            // Tight budget fails closed before graph work.
            assert_eq!(
                build_records_direct(&body, kernel, source, direct_need - 1, &|| {
                    panic!("must reject before build work")
                })
                .unwrap_err()
                .kind(),
                ErrorKind::LimitExceeded
            );

            let via_csr =
                build_records(&body, kernel, source, 64 * 1024 * 1024, &|| Ok(())).unwrap();
            let direct =
                build_records_direct(&body, kernel, source, direct_need, &|| Ok(())).unwrap();

            assert_eq!(direct.descriptor, via_csr.records.descriptor);
            assert_eq!(direct.body, via_csr.records.body);
            let direct_chunks: Vec<_> = direct.chunks().collect();
            let csr_chunks: Vec<_> = via_csr.records.chunks().collect();
            assert_eq!(direct_chunks, csr_chunks);
        }
    }
}
