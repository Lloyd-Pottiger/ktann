//! Partition-local graph envelopes. Topology and source validation are performed
//! when the complete, ordered graph body is assembled by `local_hnsw`.

use super::{
    ValueKind, corrupt,
    wire::{Decoder, Encoder},
};
use crate::api::{Error, Result};
use crate::search::local_hnsw::codec::{COMPACT_HEADER_BYTES, encoded_bound};
use crate::search::local_hnsw::graph::MAX_CONNECTIVITY;
use bytes::Bytes;

/// Maximum complete graph value, including its type tag and length prefix.
pub const MAX_GRAPH_VALUE_BYTES: usize = 100_000;

/// Fixed payload width of every nonfinal chunk.
pub const GRAPH_CHUNK_BYTES: usize = MAX_GRAPH_VALUE_BYTES - 5;

/// Minimum Child Entry count for an internal partition to persist a local HNSW
/// graph.
///
/// For a Local Graph Index, internal partitions with `entry_count < GRAPH_MIN_NODES`
/// route via exact scan and drop any stale persisted graph asynchronously;
/// internal partitions with `entry_count >= GRAPH_MIN_NODES` build and refresh
/// a decoupled persisted graph asynchronously. Foreground write routing uses
/// the persisted graph at the same threshold. Below it, end-to-end HNSW
/// routing saves no CPU at the default leaf beam, so a graph would only add
/// build, storage, and cold-load cost.
pub const GRAPH_MIN_NODES: u32 = 1_024;

/// Maximum Child Entry count permitted in one persisted partition-local HNSW graph.
pub const MAX_GRAPH_NODES: u32 = 16_386;

/// Returns whether a partition at `level` with `entry_count` entries is eligible
/// to hold a persisted partition-local HNSW graph in a Local Graph Index.
#[must_use]
pub const fn eligible_for_persisted_graph(level: u32, entry_count: u32) -> bool {
    level > 1 && entry_count >= GRAPH_MIN_NODES
}

/// Returns the soft drift edit threshold `(entry_count / 32).max(64)` at which
/// an internal partition with an existing persisted graph becomes actionable
/// for an asynchronous rebuild.
#[must_use]
pub const fn graph_drift_soft(entry_count: u32) -> u64 {
    let scaled = (entry_count as u64) / 32;
    if scaled > 64 { scaled } else { 64 }
}

/// Integrity envelope for one internal partition's immutable topology.
///
/// The Header's `graph_epoch` is the persisted-graph existence and version
/// authority; the descriptor is written atomically with it and does not
/// repeat it, but `binding` covers it so a stale descriptor fails closed.
/// Entry, `base_keys`, levels, and adjacency exist only in the
/// compact little-endian chunked topology payload; centroid projections remain
/// exclusively in Child Entries. Both `binding` and `checksum` use
/// domain-separated 128-bit XXH3 digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphDescriptor {
    pub(crate) nodes: u32,
    pub(crate) bytes: u64,
    pub(crate) binding: [u8; 16],
    pub(crate) checksum: [u8; 16],
}

impl GraphDescriptor {
    /// Returns the format-defined number of contiguous chunks.
    pub fn chunks(&self) -> u32 {
        self.bytes.div_ceil(GRAPH_CHUNK_BYTES as u64) as u32
    }

    /// Decodes one raw persisted `GraphDescriptor` value read by a raw range
    /// scan, rejecting every noncanonical byte.
    pub(crate) fn decode_raw(raw_value: Bytes) -> Result<Self> {
        let mut decoder = Decoder::framed(ValueKind::GraphDescriptor, raw_value)?;
        let value = decode_descriptor(&mut decoder)?;
        decoder.finish()?;
        Ok(value)
    }

    fn validate(&self) -> Result<()> {
        let min_bytes = (COMPACT_HEADER_BYTES as u64)
            .checked_add(u64::from(self.nodes) * 8)
            .ok_or_else(corrupt)?;
        if self.nodes < GRAPH_MIN_NODES
            || self.nodes > MAX_GRAPH_NODES
            || self.bytes < min_bytes
            || self.bytes
                > encoded_bound(self.nodes as usize, MAX_CONNECTIVITY).map_err(|_| corrupt())?
                    as u64
        {
            return Err(corrupt());
        }
        Ok(())
    }
}

/// A nonempty slice of topology bytes. Chunk ordinals belong to Logical Keys.
#[derive(Clone, PartialEq, Eq)]
pub struct GraphChunk(pub(crate) Bytes);

impl GraphChunk {
    /// Creates one bounded chunk; full-size and final-chunk rules are checked
    /// against the descriptor when assembling the body.
    pub fn new(bytes: Bytes) -> Result<Self> {
        if bytes.is_empty() || bytes.len() > GRAPH_CHUNK_BYTES {
            return Err(Error::invalid_argument());
        }
        Ok(Self(bytes))
    }

    /// Returns the topology payload without its value envelope.
    pub fn bytes(&self) -> &Bytes {
        &self.0
    }

    /// Validates one raw persisted `GraphChunk` value envelope
    /// (`[TAG_GRAPH_CHUNK][len: u32 BE][payload]`) and returns a zero-copy
    /// [`GraphChunk`] without allocating a `PersistentValue` wrapper.
    pub(crate) fn decode_raw(raw_value: Bytes) -> Result<Self> {
        if raw_value.len() < 5 || raw_value[0] != super::TAG_GRAPH_CHUNK {
            return Err(corrupt());
        }
        let len_bytes: [u8; 4] = raw_value[1..5].try_into().map_err(|_| corrupt())?;
        let payload_len = u32::from_be_bytes(len_bytes) as usize;
        if payload_len == 0 || payload_len > GRAPH_CHUNK_BYTES || raw_value.len() != 5 + payload_len
        {
            return Err(corrupt());
        }
        Ok(Self(raw_value.slice(5..)))
    }
}

pub(super) fn encode_descriptor(encoder: &mut Encoder, value: &GraphDescriptor) -> Result<()> {
    value.validate().map_err(|_| Error::invalid_argument())?;
    encoder.u32(value.nodes);
    encoder.u64(value.bytes);
    encoder.bytes(&value.binding);
    encoder.bytes(&value.checksum);
    Ok(())
}

pub(super) fn decode_descriptor(decoder: &mut Decoder) -> Result<GraphDescriptor> {
    let value = GraphDescriptor {
        nodes: decoder.u32()?,
        bytes: decoder.u64()?,
        binding: decoder.array()?,
        checksum: decoder.array()?,
    };
    value.validate()?;
    Ok(value)
}

pub(super) fn encode_chunk(encoder: &mut Encoder, chunk: &GraphChunk) -> Result<()> {
    encoder.sized_bytes(&chunk.0, GRAPH_CHUNK_BYTES)
}

pub(super) fn decode_chunk(decoder: &mut Decoder) -> Result<GraphChunk> {
    GraphChunk::new(decoder.sized_bytes(GRAPH_CHUNK_BYTES)?).map_err(|_| corrupt())
}

impl std::fmt::Debug for GraphChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphChunk")
            .field("bytes", &self.0.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persisted_graph_obeys_threshold_and_internal_capacity_bounds() {
        let min_bytes = COMPACT_HEADER_BYTES as u64 + u64::from(GRAPH_MIN_NODES) * 8;
        let mut descriptor = GraphDescriptor {
            nodes: GRAPH_MIN_NODES,
            bytes: min_bytes,
            binding: [0; 16],
            checksum: [0; 16],
        };
        descriptor.validate().unwrap();

        descriptor.bytes = min_bytes - 1;
        assert_eq!(
            descriptor.validate().unwrap_err().kind(),
            crate::api::ErrorKind::Corruption
        );
        descriptor.bytes = min_bytes;

        descriptor.nodes = GRAPH_MIN_NODES - 1;
        assert_eq!(
            descriptor.validate().unwrap_err().kind(),
            crate::api::ErrorKind::Corruption
        );

        descriptor.nodes = MAX_GRAPH_NODES;
        descriptor.bytes = COMPACT_HEADER_BYTES as u64 + u64::from(MAX_GRAPH_NODES) * 8;
        descriptor.validate().unwrap();

        descriptor.nodes = MAX_GRAPH_NODES + 1;
        assert_eq!(
            descriptor.validate().unwrap_err().kind(),
            crate::api::ErrorKind::Corruption
        );
    }
}
