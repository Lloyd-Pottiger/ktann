//! Snapshot-bound graph envelopes; callers supply entries from one snapshot.

use std::cmp::Ordering;
use std::sync::Arc;

use bytes::Bytes;
use xxhash_rust::xxh3::Xxh3;

use super::codec::{self, COMPACT_HEADER_BYTES};
use super::*;
use crate::api::{LogicalIndexId, Metric};
use crate::storage::values::{
    GRAPH_CHUNK_BYTES, GraphChunk, GraphDescriptor, MAX_GRAPH_NODES, PartitionHeader,
    requires_persisted_graph,
};

/// Domain seed for source identity (child keys, centroids, and graph parameters).
const SOURCE_IDENTITY_SEED: u64 = 0x4b54_414e_4e01_6701;

/// Domain seed for snapshot-bound descriptor binding.
const SNAPSHOT_BINDING_SEED: u64 = 0x4b54_414e_4e01_6702;

/// Domain seed for chunked topology payload checksum.
const PAYLOAD_CHECKSUM_SEED: u64 = 0x4b54_414e_4e01_6703;

/// Snapshot source of a persisted internal body; parameters come from its Manifest.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GraphSource<'a> {
    pub(crate) index: LogicalIndexId,
    pub(crate) tree: &'a TreeKey,
    pub(crate) parent: PartitionKey,
    pub(crate) header: PartitionHeader,
    pub(crate) parameters: Parameters,
}

/// Encoded graph with cheap, format-sized slices for staged KV writes.
#[derive(Debug)]
pub(crate) struct GraphRecords {
    pub(crate) descriptor: GraphDescriptor,
    body: Bytes,
}

/// A completed graph preparation, with both persisted records and CSR topology.
#[derive(Debug)]
pub(crate) struct PreparedGraphRecords {
    pub(crate) records: GraphRecords,
    pub(crate) graph: Arc<Graph>,
    pub(crate) identity: [u8; 16],
}

/// Existing source topology passed into [`apply_graph_update`].
///
/// Uncached updates own a freshly restored `Graph` that is dropped as soon as
/// its adjacency is copied into a `MutableGraph`; cached updates borrow the
/// resident `Arc<Graph>` directly with zero cloning and O(1) sharing on
/// unchanged-topology epoch bumps.
enum SourceGraph<'a> {
    Owned(Graph),
    Cached(&'a Arc<Graph>),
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

/// Binds all source coordinates and configuration using domain-separated XXH3-128.
/// Signed zero uses the canonical persistent positive-zero spelling.
pub(super) fn identity(
    body: &InternalBody,
    kernel: MetricKernel,
    parameters: Parameters,
    tree: &TreeKey,
    parent: PartitionKey,
    check: &dyn Fn() -> Result<()>,
) -> Result<[u8; 16]> {
    let mut hash = Xxh3::with_seed(SOURCE_IDENTITY_SEED);
    hash.update(b"ktann/local-hnsw/source/v1\0");
    hash.update(&(tree.as_bytes().len() as u64).to_be_bytes());
    hash.update(tree.as_bytes());
    hash.update(&parent.get().to_be_bytes());
    hash.update(&(parameters.m as u64).to_be_bytes());
    hash.update(&(parameters.ef_construction as u64).to_be_bytes());
    hash.update(&parameters.seed);
    hash.update(&[match kernel.metric() {
        Metric::L2 => 0,
        Metric::Cosine => 1,
        Metric::InnerProduct => 2,
    }]);
    hash.update(&(kernel.dimension() as u64).to_be_bytes());
    hash.update(&(body.len() as u64).to_be_bytes());
    // Topology depends only on geometric coordinates. Query dispersion is carried
    // by the authoritative body and its cache epoch, not by geometric edge construction.
    let keys = body.keys();
    for (idx, &child_key) in keys.iter().enumerate() {
        if idx % 64 == 0 {
            check()?;
        }
        hash.update(&child_key.get().to_be_bytes());
        hash_canonical_f32_slice(&mut hash, body.centroid(idx));
    }
    Ok(hash.digest128().to_le_bytes())
}

/// Feeds `values` into `hash` as canonical little-endian `f32` words
/// (normalizing `-0.0` to `+0.0`).
pub(crate) fn hash_canonical_f32_slice(hash: &mut Xxh3, values: &[f32]) {
    let mut coordinates = [0_u8; 4096];
    for chunk in values.chunks(coordinates.len() / size_of::<f32>()) {
        for (value, encoded) in chunk.iter().zip(coordinates.as_chunks_mut::<4>().0) {
            let bits = value.to_bits();
            let canonical = if bits == 0x8000_0000 { 0 } else { bits };
            encoded.copy_from_slice(&canonical.to_le_bytes());
        }
        hash.update(&coordinates[..std::mem::size_of_val(chunk)]);
    }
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
pub(super) fn binding(
    identity: [u8; 16],
    index: LogicalIndexId,
    header: PartitionHeader,
) -> [u8; 16] {
    let mut hash = Xxh3::with_seed(SNAPSHOT_BINDING_SEED);
    hash.update(b"ktann/local-hnsw/snapshot/v1\0");
    hash.update(&identity);
    hash.update(&index.get().to_be_bytes());
    hash.update(&header.level().to_be_bytes());
    hash.update(&header.entry_count().to_be_bytes());
    hash.update(&header.cache_epoch().to_be_bytes());
    hash.digest128().to_le_bytes()
}

fn header_matches(header: PartitionHeader, nodes: usize) -> bool {
    // State-only transitions preserve the body epoch. A searchable draining or
    // receiving partition has the same graph contract as a Ready partition;
    // topology authority validates which transitions are legal. Persisted graphs
    // exist if and only if `entry_count >= GRAPH_MIN_NODES`.
    requires_persisted_graph(header.level(), header.entry_count())
        && nodes <= MAX_GRAPH_NODES as usize
        && header.entry_count() as usize == nodes
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

/// Builds and encodes one final partition without exposing an intermediate graph.
/// Admission includes borrowed projections, construction, and encoding scratch.
pub(crate) fn build_records(
    body: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    if !header_matches(source.header, body.len()) {
        return Err(Error::invalid_argument());
    }
    let (graph, identity, peak_bytes) = build_graph(
        body,
        kernel,
        source.parameters,
        source.tree,
        source.parent,
        working_bytes,
        check,
    )?;
    ::metrics::histogram!("ktann.routing.native_build_peak_bytes").record(peak_bytes as f64);
    finish_records(
        body,
        kernel,
        Arc::new(graph),
        identity,
        source.index,
        source.header,
        working_bytes,
        check,
    )
}

/// Prepares one complete replacement for inserted or removed Child Entries.
/// Existing children keep their centroids; each topology step only adds or removes.
#[expect(
    clippy::too_many_arguments,
    reason = "snapshot-bound source and proposed body with operation admission"
)]
pub(crate) fn update_records(
    old: &InternalBody,
    next: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
    next_header: PartitionHeader,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    check()?;
    let (length, old_proj) = admit_update(
        old,
        next,
        kernel,
        source,
        descriptor,
        next_header,
        false,
        working_bytes,
    )?;
    let (graph, old_identity) =
        restore_graph_admitted(old, kernel, source, descriptor, length, chunks, check)?;
    apply_graph_update(
        old,
        next,
        kernel,
        source,
        SourceGraph::Owned(graph),
        old_identity,
        next_header,
        old_proj,
        working_bytes,
        check,
    )
}

/// Prepares one complete replacement from a snapshot-validated cached internal
/// graph body by borrowing its flat-CSR topology directly with zero cloning.
#[expect(
    clippy::too_many_arguments,
    reason = "snapshot-bound source and proposed body with operation admission"
)]
pub(crate) fn update_cached_records(
    old: &InternalBody,
    next: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    body: &super::body::InternalGraphBody,
    next_header: PartitionHeader,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    check()?;
    let (_, old_proj) = admit_update(
        old,
        next,
        kernel,
        source,
        descriptor,
        next_header,
        true,
        working_bytes,
    )?;
    if !body.matches_descriptor(source, descriptor) {
        return Err(corrupt());
    }
    let old_identity = verify_cached_body(old, kernel, source, descriptor, body, check)?;
    apply_graph_update(
        old,
        next,
        kernel,
        source,
        SourceGraph::Cached(body.graph_arc()),
        old_identity,
        next_header,
        old_proj,
        working_bytes,
        check,
    )
}

/// Validates snapshot metadata, descriptor binding, reachability (for
/// search-restored entries), and pure-Rust validation admission for a cached
/// internal graph body when no clone or restore is needed (removal/rebuild).
pub(crate) fn admit_cached_validation(
    old: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    body: &super::body::InternalGraphBody,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    if old.dimension() != kernel.dimension() {
        return Err(corrupt());
    }
    let length = validate_descriptor_envelope(source, old.len(), descriptor)?;
    if !body.matches_descriptor(source, descriptor) {
        return Err(corrupt());
    }
    let model = GraphMemoryModel::new(old.len(), kernel.dimension(), source.parameters.m)?;
    let projections = model.projections_bytes()?;
    if model.validate_only(projections, length)? > working_bytes {
        return Err(limit());
    }
    let _ = verify_cached_body(old, kernel, source, descriptor, body, check)?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "single upfront GraphMemoryModel admission across restore/validate, update, and encode phases"
)]
fn admit_update(
    old: &InternalBody,
    next: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    next_header: PartitionHeader,
    cached: bool,
    working_bytes: usize,
) -> Result<(usize, usize)> {
    if next_header.level() != source.header.level()
        || source.header.cache_epoch() >= next_header.cache_epoch()
        || !header_matches(next_header, next.len())
        || old.dimension() != kernel.dimension()
        || next.dimension() != kernel.dimension()
    {
        return Err(Error::invalid_argument());
    }
    let length = validate_descriptor_envelope(source, old.len(), descriptor)?;
    let old_model = GraphMemoryModel::new(old.len(), kernel.dimension(), source.parameters.m)?;
    let next_model = GraphMemoryModel::new(next.len(), kernel.dimension(), source.parameters.m)?;
    let old_proj = old_model.projections_bytes()?;
    let next_proj = next_model.projections_bytes()?;
    let both_proj = old_proj.checked_add(next_proj).ok_or_else(limit)?;
    let source_phase = if cached {
        old_model.validate_only(old_proj, length)?
    } else {
        old_model.restore_bytes(old_proj, length)?
    }
    .checked_add(next_proj)
    .ok_or_else(limit)?;
    let update_phase = if old_model == next_model {
        next_model.encode_bytes(
            both_proj,
            codec::csr_resident_bound(next_model.nodes, next_model.m)?,
            length,
        )?
    } else {
        let mapping_bytes = next
            .len()
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(128))
            .ok_or_else(limit)?;
        let peak_model = if old_model.nodes >= next_model.nodes {
            old_model
        } else {
            next_model
        };
        let update_proj = both_proj.checked_add(mapping_bytes).ok_or_else(limit)?;
        peak_model.build_or_update(update_proj, kernel.metric())?
    };
    if source_phase.max(update_phase) > working_bytes {
        return Err(limit());
    }
    Ok((length, old_proj))
}

/// Ensures a cached [`InternalGraphBody`] has verified source identity,
/// snapshot binding, and full layer-0 reachability before maintenance reuses
/// or removes it (ADR 0019).
fn verify_cached_body(
    old: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    body: &super::body::InternalGraphBody,
    check: &dyn Fn() -> Result<()>,
) -> Result<[u8; 16]> {
    if let Some(id) = body.verified_identity() {
        return Ok(id);
    }
    let id = identity(
        old,
        kernel,
        source.parameters,
        source.tree,
        source.parent,
        check,
    )?;
    if descriptor.binding != binding(id, source.index, source.header) {
        return Err(corrupt());
    }
    if !body.graph().is_fully_reachable(check)? {
        return Err(corrupt());
    }
    Ok(id)
}

#[expect(
    clippy::too_many_arguments,
    reason = "restored or borrowed source topology and admitted replacement buffers"
)]
fn apply_graph_update(
    old: &InternalBody,
    next: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    source_graph: SourceGraph<'_>,
    old_identity: [u8; 16],
    next_header: PartitionHeader,
    old_proj: usize,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    let encode_budget = working_bytes.checked_sub(old_proj).ok_or_else(limit)?;
    let old_keys = old.keys();
    let next_keys = next.keys();

    // Pure deletion, 0-delta no-op, or pure insertion; produce the next
    // `(Arc<Graph>, source_identity)` and encode once at the bottom.
    let (graph, identity) = if next.len() < old.len() {
        let mut survivors = Vec::new();
        survivors
            .try_reserve_exact(next.len())
            .map_err(|_| limit())?;
        let mut old_idx = 0_usize;
        for (next_idx, &target_key) in next_keys.iter().enumerate() {
            if next_idx % 64 == 0 {
                check()?;
            }
            while old_idx < old_keys.len() && old_keys[old_idx] < target_key {
                old_idx += 1;
            }
            if old_idx >= old_keys.len()
                || old_keys[old_idx] != target_key
                || old.centroid(old_idx) != next.centroid(next_idx)
            {
                return Err(Error::invalid_argument());
            }
            survivors.push(old_idx as u32);
            old_idx += 1;
        }
        let geometry = BuildGeometry::prepare(kernel, next, check)?;
        let distance = BuildDistance {
            body: next,
            kernel,
            geometry: &geometry,
        };
        let ef = source.parameters.ef_construction;
        let (graph, _) = match source_graph {
            SourceGraph::Owned(owned) => {
                let pending = owned.start_retain(&survivors, ef, check)?;
                drop(owned);
                pending.finish(ef, &distance, check)?
            }
            SourceGraph::Cached(cached) => cached.retain(&survivors, ef, &distance, check)?,
        };
        drop(geometry);
        let id = identity(
            next,
            kernel,
            source.parameters,
            source.tree,
            source.parent,
            check,
        )?;
        (Arc::new(graph), id)
    } else if next.len() == old.len() {
        // 0-delta no-op (e.g., epoch advance with identical child set and centroids):
        // verify exact equality and reuse existing topology and source identity.
        for (idx, (&old_key, &next_key)) in old_keys.iter().zip(next_keys).enumerate() {
            if idx % 64 == 0 {
                check()?;
            }
            if old_key != next_key || old.centroid(idx) != next.centroid(idx) {
                return Err(Error::invalid_argument());
            }
        }
        let graph = match source_graph {
            SourceGraph::Owned(owned) => Arc::new(owned),
            SourceGraph::Cached(cached) => Arc::clone(cached),
        };
        (graph, old_identity)
    } else {
        // Pure insertion: single O(next_n) two-pointer merge over strictly sorted keys.
        let mut mapping = Vec::new();
        mapping.try_reserve_exact(next.len()).map_err(|_| limit())?;
        let mut inserted = Vec::new();
        inserted
            .try_reserve_exact(next.len() - old.len())
            .map_err(|_| limit())?;
        let mut old_idx = 0_usize;
        for (next_idx, &next_key) in next_keys.iter().enumerate() {
            if next_idx % 64 == 0 {
                check()?;
            }
            if old_idx < old_keys.len() {
                match old_keys[old_idx].cmp(&next_key) {
                    Ordering::Equal => {
                        if old.centroid(old_idx) != next.centroid(next_idx) {
                            return Err(Error::invalid_argument());
                        }
                        mapping.push(next_idx as u32);
                        old_idx += 1;
                    }
                    Ordering::Greater => inserted.push(next_idx as u32),
                    Ordering::Less => return Err(Error::invalid_argument()),
                }
            } else {
                inserted.push(next_idx as u32);
            }
        }
        if old_idx != old_keys.len() {
            return Err(Error::invalid_argument());
        }
        mapping.extend_from_slice(&inserted);
        drop(inserted);

        // For InnerProduct, incremental `insert` relies on the existing parent's
        // Local-M_p sphere radius. Compute all `next` norms in a single pass: if
        // any newly inserted child exceeds old M_p, rebuild cleanly at the new M_p;
        // otherwise reuse those exact norms for `BuildGeometry` without rescanning.
        let geometry = if kernel.metric() == Metric::InnerProduct {
            let mut norms = Vec::new();
            norms.try_reserve_exact(next.len()).map_err(|_| limit())?;
            norms.resize(next.len(), 0.0_f64);
            let mut old_max_norm = 0.0_f64;
            for (slot, &target) in mapping[..old.len()].iter().enumerate() {
                if slot % 64 == 0 {
                    check()?;
                }
                let idx = target as usize;
                let norm = kernel.norm_validated(next.centroid(idx));
                norms[idx] = norm;
                if norm > old_max_norm {
                    old_max_norm = norm;
                }
            }
            let mut max_norm_grew = false;
            for (slot, &target) in mapping[old.len()..].iter().enumerate() {
                if slot % 64 == 0 {
                    check()?;
                }
                let idx = target as usize;
                let norm = kernel.norm_validated(next.centroid(idx));
                if norm > old_max_norm {
                    max_norm_grew = true;
                    break;
                }
                norms[idx] = norm;
            }
            if max_norm_grew {
                None
            } else {
                Some(BuildGeometry::from_norms(norms, old_max_norm, check)?)
            }
        } else {
            Some(BuildGeometry::Direct)
        };

        if let Some(geometry) = geometry {
            let distance = MappedBuildDistance {
                body: next,
                kernel,
                geometry: &geometry,
                mapping: &mapping,
            };
            let ef = source.parameters.ef_construction;
            let seed = partition_seed(source.parameters.seed, source.tree, source.parent)
                ^ next_header.cache_epoch();
            let (graph, _) = match source_graph {
                SourceGraph::Owned(owned) => {
                    let pending = owned.start_insert(&mapping, ef, seed, check)?;
                    drop(owned);
                    pending.finish(&mapping, ef, &distance, check)?
                }
                SourceGraph::Cached(cached) => {
                    cached.insert(&mapping, ef, seed, &distance, check)?
                }
            };
            drop(geometry);
            let id = identity(
                next,
                kernel,
                source.parameters,
                source.tree,
                source.parent,
                check,
            )?;
            (Arc::new(graph), id)
        } else {
            drop(source_graph);
            drop(mapping);
            let (graph, id, _) = build_graph(
                next,
                kernel,
                source.parameters,
                source.tree,
                source.parent,
                encode_budget,
                check,
            )?;
            (Arc::new(graph), id)
        }
    };
    finish_records(
        next,
        kernel,
        graph,
        identity,
        source.index,
        next_header,
        encode_budget,
        check,
    )
}

/// Retains prepared immutable topology for bounded cache publication after commit.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper pairing encoded records with prepared Arc<Graph> and identity"
)]
fn finish_records(
    body: &InternalBody,
    kernel: MetricKernel,
    graph: Arc<Graph>,
    identity: [u8; 16],
    index: LogicalIndexId,
    header: PartitionHeader,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    let records = persist_graph(
        body,
        kernel,
        &graph,
        identity,
        index,
        header,
        working_bytes,
        check,
    )?;
    Ok(PreparedGraphRecords {
        records,
        graph,
        identity,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "snapshot-bound encoding with GraphMemoryModel admission"
)]
pub(super) fn persist_graph(
    body: &InternalBody,
    kernel: MetricKernel,
    graph: &Graph,
    identity: [u8; 16],
    index: LogicalIndexId,
    header: PartitionHeader,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<GraphRecords> {
    if !header_matches(header, body.len()) || body.dimension() != kernel.dimension() {
        return Err(Error::invalid_argument());
    }
    let model = GraphMemoryModel::new(body.len(), kernel.dimension(), graph.connectivity())?;
    let projections = model.projections_bytes()?;
    if model.encode_bytes(projections, graph.resident_bytes(), graph.encoded_len())? > working_bytes
    {
        return Err(limit());
    }
    let payload = Bytes::from(graph.encode(check)?);
    let checksum = payload_checksum(&payload, check)?;
    let descriptor = GraphDescriptor {
        nodes: body.len() as u32,
        epoch: header.cache_epoch(),
        bytes: payload.len() as u64,
        binding: binding(identity, index, header),
        checksum,
    };
    Ok(GraphRecords {
        descriptor,
        body: payload,
    })
}

/// Validates snapshot header, parameter, and encoded-length bounds for `descriptor`.
pub(crate) fn validate_descriptor_envelope(
    source: GraphSource<'_>,
    nodes: usize,
    descriptor: &GraphDescriptor,
) -> Result<usize> {
    if !header_matches(source.header, nodes)
        || source.parameters.ef_construction < source.parameters.m
        || descriptor.nodes as usize != nodes
        || descriptor.epoch != source.header.cache_epoch()
    {
        return Err(corrupt());
    }
    let length = usize::try_from(descriptor.bytes).map_err(|_| corrupt())?;
    if length < COMPACT_HEADER_BYTES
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
        let mut payload = Vec::new();
        payload.try_reserve_exact(length).map_err(|_| limit())?;
        Ok(Self {
            expected_chunks: descriptor.chunks(),
            expected_bytes: length,
            expected_checksum: descriptor.checksum,
            seen_chunks: 0,
            payload,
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

/// Encoded graph topology input accepted by [`restore_graph_from_bytes`].
///
/// Raw slices compute XXH3-128 before decoding; [`VerifiedGraphPayload`] reuses
/// the checksum already fused during [`ChunkAssembler::push`] after verifying
/// descriptor agreement fail-closed.
pub(crate) trait GraphPayload {
    /// Verifies length and checksum against `descriptor` bounds and returns the
    /// encoded byte slice ready for single-pass CSR decoding.
    fn verify_and_bytes(
        &self,
        expected_len: usize,
        expected_checksum: [u8; 16],
        check: &dyn Fn() -> Result<()>,
    ) -> Result<&[u8]>;
}

impl GraphPayload for [u8] {
    fn verify_and_bytes(
        &self,
        expected_len: usize,
        expected_checksum: [u8; 16],
        check: &dyn Fn() -> Result<()>,
    ) -> Result<&[u8]> {
        if self.len() != expected_len || payload_checksum(self, check)? != expected_checksum {
            return Err(corrupt());
        }
        Ok(self)
    }
}

impl GraphPayload for Vec<u8> {
    fn verify_and_bytes(
        &self,
        expected_len: usize,
        expected_checksum: [u8; 16],
        check: &dyn Fn() -> Result<()>,
    ) -> Result<&[u8]> {
        self.as_slice()
            .verify_and_bytes(expected_len, expected_checksum, check)
    }
}

impl GraphPayload for VerifiedGraphPayload {
    fn verify_and_bytes(
        &self,
        expected_len: usize,
        expected_checksum: [u8; 16],
        _check: &dyn Fn() -> Result<()>,
    ) -> Result<&[u8]> {
        if self.bytes.len() != expected_len || self.checksum != expected_checksum {
            return Err(corrupt());
        }
        Ok(&self.bytes)
    }
}

/// Assembles ordered graph chunks, verifying ordinals, chunk lengths, exact
/// total length, and XXH3-128 checksum against `descriptor`.
fn assemble_verified_chunks(
    descriptor: &GraphDescriptor,
    length: usize,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
    check: &dyn Fn() -> Result<()>,
) -> Result<VerifiedGraphPayload> {
    let mut assembler = ChunkAssembler::new(descriptor, length)?;
    for (ordinal, chunk) in chunks {
        check()?;
        assembler.push(ordinal, &chunk)?;
    }
    assembler.finish()
}

/// Validates persisted graph bytes completely in pure Rust without allocating a
/// flat-CSR graph instance (`Index::verify` and graph-removal transitions).
///
/// Enforces full source identity (all centroid coordinates), snapshot binding,
/// chunk ordinal/length coverage, XXH3-128 payload checksum, compact layout,
/// strictly ascending adjacency invariants, and directed layer-0 reachability.
pub(crate) fn validate_encoded(
    body: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<[u8; 16]> {
    check()?;
    if body.dimension() != kernel.dimension() {
        return Err(corrupt());
    }
    let length = validate_descriptor_envelope(source, body.len(), descriptor)?;
    let model = GraphMemoryModel::new(body.len(), kernel.dimension(), source.parameters.m)?;
    let projections = model.projections_bytes()?;
    if model.validate_only(projections, length)? > working_bytes {
        return Err(limit());
    }
    let identity = identity(
        body,
        kernel,
        source.parameters,
        source.tree,
        source.parent,
        check,
    )?;
    if descriptor.binding != binding(identity, source.index, source.header) {
        return Err(corrupt());
    }
    let encoded = assemble_verified_chunks(descriptor, length, chunks, check)?;
    codec::validate_encoded(encoded.as_bytes(), body.len(), source.parameters.m, check)?;
    Ok(identity)
}

/// Restores a complete graph for cold search loading directly from an assembled
/// encoded buffer or checksum-verified [`VerifiedGraphPayload`] under ADR 0019.
///
/// Enforces descriptor envelope, exact length, payload XXH3-128 checksum, and
/// all structural CSR invariants fail-closed (panic-free decoding), while
/// deferring 50 MiB centroid identity hashing and full layer-0 reachability DFS
/// to `Index::verify`.
pub(crate) fn restore_graph_from_bytes<P: GraphPayload + ?Sized>(
    source: GraphSource<'_>,
    nodes: usize,
    descriptor: &GraphDescriptor,
    encoded: &P,
    check: &dyn Fn() -> Result<()>,
) -> Result<Graph> {
    check()?;
    let length = validate_descriptor_envelope(source, nodes, descriptor)?;
    let bytes = encoded.verify_and_bytes(length, descriptor.checksum, check)?;
    Graph::decode_for_search(bytes, nodes, source.parameters.m, check)
}

/// Loads and fully verifies an ordered chunk stream in unit tests, checking
/// centroid source identity, snapshot binding, payload checksum, structural
/// CSR invariants, and full layer-0 reachability.
#[cfg(test)]
pub(crate) fn restore_graph(
    body: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Graph, [u8; 16])> {
    check()?;
    if body.dimension() != kernel.dimension() {
        return Err(corrupt());
    }
    let length = validate_descriptor_envelope(source, body.len(), descriptor)?;
    let model = GraphMemoryModel::new(body.len(), kernel.dimension(), source.parameters.m)?;
    let projections = model.projections_bytes()?;
    if model.restore_bytes(projections, length)? > working_bytes {
        return Err(limit());
    }
    restore_graph_admitted(body, kernel, source, descriptor, length, chunks, check)
}

fn restore_graph_admitted(
    body: &InternalBody,
    kernel: MetricKernel,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    length: usize,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Graph, [u8; 16])> {
    let identity = identity(
        body,
        kernel,
        source.parameters,
        source.tree,
        source.parent,
        check,
    )?;
    if descriptor.binding != binding(identity, source.index, source.header) {
        return Err(corrupt());
    }
    let encoded = assemble_verified_chunks(descriptor, length, chunks, check)?;
    let graph = Graph::decode_verified(encoded.as_bytes(), body.len(), source.parameters.m, check)?;
    Ok((graph, identity))
}
