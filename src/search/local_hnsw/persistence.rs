//! Snapshot-bound graph envelopes; callers supply entries from one snapshot.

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
    pub(crate) graph: Graph,
    pub(crate) identity: [u8; 16],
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
    centroids: Centroids<'_>,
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
    hash.update(&[match centroids.kernel.metric() {
        Metric::L2 => 0,
        Metric::Cosine => 1,
        Metric::InnerProduct => 2,
    }]);
    hash.update(&(centroids.kernel.dimension() as u64).to_be_bytes());
    hash.update(&(centroids.len() as u64).to_be_bytes());
    // Topology depends only on geometric coordinates. Query dispersion is carried
    // by the authoritative body and its cache epoch, not by geometric edge construction.
    let mut coordinates = [0_u8; 1024];
    for idx in 0..centroids.len() {
        check()?;
        hash.update(&centroids.child_key(idx).get().to_be_bytes());
        for chunk in centroids
            .centroid(idx)
            .chunks(coordinates.len() / size_of::<f32>())
        {
            for (value, encoded) in chunk.iter().zip(coordinates.as_chunks_mut::<4>().0) {
                encoded.copy_from_slice(
                    &(if *value == 0.0 { 0 } else { value.to_bits() }).to_le_bytes(),
                );
            }
            hash.update(&coordinates[..std::mem::size_of_val(chunk)]);
        }
    }
    Ok(hash.digest128().to_le_bytes())
}

/// Combines source identity with the owning Logical Index ID and Header authority.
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
    centroids: Centroids<'_>,
    source: GraphSource<'_>,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    if !header_matches(source.header, centroids.len()) {
        return Err(Error::invalid_argument());
    }
    let (graph, identity) = build_graph(
        centroids,
        source.parameters,
        source.tree,
        source.parent,
        working_bytes,
        check,
    )?;
    ::metrics::histogram!("ktann.routing.native_build_peak_bytes")
        .record(graph.peak_bytes() as f64);
    finish_records(
        centroids,
        graph,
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
    old: Centroids<'_>,
    next: Centroids<'_>,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
    next_header: PartitionHeader,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    let (mapping_bytes, restore_budget) =
        prepare_update_budget(source, next, next_header, working_bytes)?;
    let (graph, _) = restore_graph(old, source, descriptor, chunks, restore_budget, check)?;
    apply_graph_update(
        old,
        next,
        source,
        graph,
        next_header,
        mapping_bytes,
        working_bytes,
        check,
    )
}

/// Prepares one complete replacement from a snapshot-validated cached internal
/// graph body under identical working-memory admission as [`update_records`].
#[expect(
    clippy::too_many_arguments,
    reason = "snapshot-bound source and proposed body with operation admission"
)]
pub(crate) fn update_cached_records(
    old: Centroids<'_>,
    next: Centroids<'_>,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    body: &super::body::InternalGraphBody,
    next_header: PartitionHeader,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    let (mapping_bytes, restore_budget) =
        prepare_update_budget(source, next, next_header, working_bytes)?;
    let available = admit_cached_source(old, source, descriptor, body, restore_budget, check)?;
    let graph = body.graph().try_clone(available, check)?;
    apply_graph_update(
        old,
        next,
        source,
        graph,
        next_header,
        mapping_bytes,
        working_bytes,
        check,
    )
}

fn prepare_update_budget(
    source: GraphSource<'_>,
    next: Centroids<'_>,
    next_header: PartitionHeader,
    working_bytes: usize,
) -> Result<(usize, usize)> {
    if next_header.level() != source.header.level()
        || source.header.cache_epoch() >= next_header.cache_epoch()
        || !header_matches(next_header, next.len())
    {
        return Err(Error::invalid_argument());
    }
    let mapping_bytes = next
        .len()
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(128))
        .ok_or_else(limit)?;
    let restore_budget = working_bytes
        .checked_sub(next.bytes + mapping_bytes)
        .ok_or_else(limit)?;
    Ok((mapping_bytes, restore_budget))
}

#[expect(
    clippy::too_many_arguments,
    reason = "restored source topology and admitted replacement buffers"
)]
fn apply_graph_update(
    old: Centroids<'_>,
    next: Centroids<'_>,
    source: GraphSource<'_>,
    graph: Graph,
    next_header: PartitionHeader,
    mapping_bytes: usize,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    // Maintenance removes old child edges without changing surviving centroids.
    if next.len() < old.len() {
        let mut survivors = Vec::new();
        survivors
            .try_reserve_exact(next.len())
            .map_err(|_| limit())?;
        for idx in 0..next.len() {
            check()?;
            let slot = old
                .binary_search_child(next.child_key(idx))
                .map_err(|_| Error::invalid_argument())?;
            if old.centroid(slot) != next.centroid(idx) {
                return Err(Error::invalid_argument());
            }
            survivors.push(slot as u32);
        }
        let aug_bytes = BuildGeometry::bytes(next)?;
        let retained = old
            .bytes
            .checked_add(next.bytes)
            .and_then(|v| v.checked_add(mapping_bytes))
            .and_then(|v| v.checked_add(aug_bytes))
            .ok_or_else(limit)?;
        let available = working_bytes.checked_sub(retained).ok_or_else(limit)?;
        let geometry = BuildGeometry::prepare(next, check)?;
        let distance = BuildDistance {
            centroids: next,
            geometry: &geometry,
        };
        let graph = graph.retain(
            &survivors,
            source.parameters.ef_construction,
            available,
            &distance,
            check,
        )?;
        drop(geometry);
        let identity = identity(next, source.parameters, source.tree, source.parent, check)?;
        return finish_records(
            next,
            graph,
            identity,
            source.index,
            next_header,
            working_bytes
                .checked_sub(old.bytes + mapping_bytes)
                .ok_or_else(limit)?,
            check,
        );
    }
    let mut mapping = Vec::new();
    mapping.try_reserve_exact(next.len()).map_err(|_| limit())?;
    for idx in 0..old.len() {
        check()?;
        let target = next
            .binary_search_child(old.child_key(idx))
            .map_err(|_| Error::invalid_argument())?;
        if old.centroid(idx) != next.centroid(target) {
            return Err(Error::invalid_argument());
        }
        mapping.push(target as u32);
    }
    for target in 0..next.len() {
        check()?;
        if old.binary_search_child(next.child_key(target)).is_err() {
            mapping.push(target as u32);
        }
    }
    // For InnerProduct, incremental `insert` relies on the existing parent's
    // Local-M_p sphere radius. If any newly inserted child exceeds old M_p,
    // rebuild this single parent partition cleanly at the new M_p.
    if next.kernel.metric() == Metric::InnerProduct {
        let mut old_max_norm = 0.0_f64;
        for idx in 0..old.len() {
            if idx % 64 == 0 {
                check()?;
            }
            let norm = next.kernel.norm_validated(old.centroid(idx));
            if norm > old_max_norm {
                old_max_norm = norm;
            }
        }
        let mut max_norm_grew = false;
        for (idx, &target) in mapping[old.len()..].iter().enumerate() {
            if idx % 64 == 0 {
                check()?;
            }
            let norm = next.kernel.norm_validated(next.centroid(target as usize));
            if norm > old_max_norm {
                max_norm_grew = true;
                break;
            }
        }
        if max_norm_grew {
            drop(graph);
            drop(mapping);
            let build_budget = working_bytes.checked_sub(old.bytes).ok_or_else(limit)?;
            let (graph, identity) = build_graph(
                next,
                source.parameters,
                source.tree,
                source.parent,
                build_budget,
                check,
            )?;
            return finish_records(
                next,
                graph,
                identity,
                source.index,
                next_header,
                build_budget,
                check,
            );
        }
    }
    let aug_bytes = BuildGeometry::bytes(next)?;
    let retained = old
        .bytes
        .checked_add(next.bytes)
        .and_then(|v| v.checked_add(mapping_bytes))
        .and_then(|v| v.checked_add(aug_bytes))
        .ok_or_else(limit)?;
    let available = working_bytes.checked_sub(retained).ok_or_else(limit)?;
    let geometry = BuildGeometry::prepare(next, check)?;
    let distance = MappedBuildDistance {
        centroids: next,
        geometry: &geometry,
        mapping: &mapping,
    };
    let graph = graph.insert(
        &mapping,
        source.parameters.ef_construction,
        partition_seed(source.parameters.seed, source.tree, source.parent)
            ^ next_header.cache_epoch(),
        available,
        &distance,
        check,
    )?;
    drop(geometry);
    let identity = identity(next, source.parameters, source.tree, source.parent, check)?;
    finish_records(
        next,
        graph,
        identity,
        source.index,
        next_header,
        working_bytes
            .checked_sub(old.bytes + mapping_bytes)
            .ok_or_else(limit)?,
        check,
    )
}

/// Retains prepared immutable topology for bounded cache publication after commit.
fn finish_records(
    centroids: Centroids<'_>,
    graph: Graph,
    identity: [u8; 16],
    index: LogicalIndexId,
    header: PartitionHeader,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<PreparedGraphRecords> {
    let records = persist_graph(
        centroids,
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

pub(super) fn persist_graph(
    centroids: Centroids<'_>,
    graph: &Graph,
    identity: [u8; 16],
    index: LogicalIndexId,
    header: PartitionHeader,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<GraphRecords> {
    if !header_matches(header, centroids.len()) {
        return Err(Error::invalid_argument());
    }
    let available = working_bytes
        .checked_sub(centroids.bytes + 1024)
        .ok_or_else(limit)?;
    let body = Bytes::from(graph.encode(available, check)?);
    let mut hash = Xxh3::with_seed(PAYLOAD_CHECKSUM_SEED);
    for chunk in body.chunks(GRAPH_CHUNK_BYTES) {
        check()?;
        hash.update(chunk);
    }
    let descriptor = GraphDescriptor {
        nodes: centroids.len() as u32,
        epoch: header.cache_epoch(),
        bytes: body.len() as u64,
        binding: binding(identity, index, header),
        checksum: hash.digest128().to_le_bytes(),
    };
    Ok(GraphRecords { descriptor, body })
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

fn admit_restore_budget(
    centroids: Centroids<'_>,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    working_bytes: usize,
    charge_input_copy: bool,
) -> Result<(usize, usize)> {
    let length = validate_descriptor_envelope(source, centroids.len(), descriptor)?;
    let extra = if charge_input_copy {
        length.checked_add(1024).ok_or_else(limit)?
    } else {
        1024
    };
    let available = working_bytes
        .checked_sub(centroids.bytes)
        .and_then(|v| v.checked_sub(extra))
        .ok_or_else(limit)?;
    if codec::decode_bound(centroids.len(), source.parameters.m, length)? > available {
        return Err(limit());
    }
    Ok((length, available))
}

fn admit_validate_budget(
    centroids: Centroids<'_>,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    working_bytes: usize,
) -> Result<(usize, usize)> {
    let length = validate_descriptor_envelope(source, centroids.len(), descriptor)?;
    let extra = length.checked_add(1024).ok_or_else(limit)?;
    let available = working_bytes
        .checked_sub(centroids.bytes)
        .and_then(|v| v.checked_sub(extra))
        .ok_or_else(limit)?;
    if codec::validate_bound(centroids.len(), source.parameters.m, length)? > available {
        return Err(limit());
    }
    Ok((length, available))
}

/// Validates snapshot metadata, descriptor binding, and the exact `restore_graph`
/// working-memory envelope for an already-validated cached internal graph body.
pub(crate) fn admit_cached_source(
    centroids: Centroids<'_>,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    body: &super::body::InternalGraphBody,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<usize> {
    check()?;
    if !body.matches(source, descriptor) {
        return Err(corrupt());
    }
    Ok(admit_restore_budget(centroids, source, descriptor, working_bytes, true)?.1)
}

/// Validates snapshot metadata, descriptor binding, and pure-Rust validation
/// admission for an already-validated cached internal graph body when no clone
/// or restore is needed (e.g. graph removal or full rebuild).
pub(crate) fn admit_cached_validation(
    centroids: Centroids<'_>,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    body: &super::body::InternalGraphBody,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    if !body.matches(source, descriptor) {
        return Err(corrupt());
    }
    let _ = admit_validate_budget(centroids, source, descriptor, working_bytes)?;
    Ok(())
}

/// Assembles ordered graph chunks, verifying ordinals, chunk lengths, exact
/// total length, and XXH3-128 checksum against `descriptor`.
fn assemble_verified_chunks(
    descriptor: &GraphDescriptor,
    length: usize,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    body.try_reserve_exact(length).map_err(|_| limit())?;
    let mut hash = Xxh3::with_seed(PAYLOAD_CHECKSUM_SEED);
    for (count, (ordinal, chunk)) in chunks.into_iter().enumerate() {
        check()?;
        if ordinal as usize != count || count >= descriptor.chunks() as usize {
            return Err(corrupt());
        }
        let expected = (length - body.len()).min(GRAPH_CHUNK_BYTES);
        if chunk.bytes().len() != expected {
            return Err(corrupt());
        }
        hash.update(chunk.bytes());
        body.extend_from_slice(chunk.bytes());
    }
    if body.len() != length || hash.digest128().to_le_bytes() != descriptor.checksum {
        return Err(corrupt());
    }
    Ok(body)
}

/// Validates persisted graph bytes completely in pure Rust without allocating a
/// flat-CSR graph instance.
///
/// Enforces the exact same source identity, snapshot binding, chunk ordinal and
/// length coverage, XXH3-128 checksum, compact layout, strictly ascending
/// adjacency invariants, and reachability checks as [`restore_graph`], under the
/// smaller pure-Rust validation memory bound.
pub(crate) fn validate_encoded(
    centroids: Centroids<'_>,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<[u8; 16]> {
    check()?;
    let (length, available) = admit_validate_budget(centroids, source, descriptor, working_bytes)?;
    let identity = identity(
        centroids,
        source.parameters,
        source.tree,
        source.parent,
        check,
    )?;
    if descriptor.binding != binding(identity, source.index, source.header) {
        return Err(corrupt());
    }
    let body = assemble_verified_chunks(descriptor, length, chunks, check)?;
    codec::validate_encoded(
        &body,
        centroids.len(),
        source.parameters.m,
        available,
        check,
    )?;
    Ok(identity)
}

/// Restores a complete graph directly from an already-assembled encoded buffer
/// without duplicating chunk storage or double-counting `encoded.len()`.
pub(crate) fn restore_graph_from_bytes(
    centroids: Centroids<'_>,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    encoded: &[u8],
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Graph, [u8; 16])> {
    check()?;
    let (length, available) =
        admit_restore_budget(centroids, source, descriptor, working_bytes, false)?;
    if encoded.len() != length {
        return Err(corrupt());
    }
    let identity = identity(
        centroids,
        source.parameters,
        source.tree,
        source.parent,
        check,
    )?;
    if descriptor.binding != binding(identity, source.index, source.header) {
        return Err(corrupt());
    }
    let mut hash = Xxh3::with_seed(PAYLOAD_CHECKSUM_SEED);
    for chunk in encoded.chunks(GRAPH_CHUNK_BYTES) {
        check()?;
        hash.update(chunk);
    }
    if hash.digest128().to_le_bytes() != descriptor.checksum {
        return Err(corrupt());
    }
    let graph = Graph::decode(
        encoded,
        centroids.len(),
        source.parameters.m,
        available,
        check,
    )?;
    Ok((graph, identity))
}

/// Loads a complete ordered chunk stream. The caller must use the same
/// snapshot for Header, Child Entries, descriptor, and chunks, and scan the
/// entire chunk range so extra keys cannot be hidden by a point-read list.
///
/// Budget charges both retained chunk input and the assembled buffer, child
/// projections, validation scratch, and CSR restore allocations. Encoding
/// corruption is never repaired or routed through an exact fallback.
pub(crate) fn restore_graph(
    centroids: Centroids<'_>,
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
    working_bytes: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Graph, [u8; 16])> {
    check()?;
    let (length, available) =
        admit_restore_budget(centroids, source, descriptor, working_bytes, true)?;
    let identity = identity(
        centroids,
        source.parameters,
        source.tree,
        source.parent,
        check,
    )?;
    if descriptor.binding != binding(identity, source.index, source.header) {
        return Err(corrupt());
    }
    let body = assemble_verified_chunks(descriptor, length, chunks, check)?;
    let graph = Graph::decode(
        &body,
        centroids.len(),
        source.parameters.m,
        available,
        check,
    )?;
    Ok((graph, identity))
}
