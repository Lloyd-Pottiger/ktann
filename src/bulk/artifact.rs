//! Opaque, versioned, checksummed Stage Artifacts exchanged between Bulk Build primitives.
//!
//! Every artifact, Writer Grant, and Unit Receipt shares one frame:
//! `KTANNBF | u16 FORMAT_VERSION | u8 kind | u64 build id | body | u64 xxh3_64(everything
//! before)`. The build id fingerprints the KTANN source (see `build.rs`): Build Units are
//! byte-deterministic only within one build, so frames of another build are rejected with
//! `InvalidArgument`.
//! An artifact body starts with the 32-byte digest of the Build Plan that produced it (zeros
//! for the Build Plan itself) and its routing key; the payload after it is internal and
//! changes freely with `FORMAT_VERSION`. A version mismatch is `UnsupportedFormat`; a bad
//! checksum, unknown kind, truncation, or trailing bytes are `Corruption`.

use std::fmt;

use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_64;

use crate::api::{Error, ErrorKind, Result};
use crate::storage::FORMAT_VERSION;

const MAGIC: &[u8; 7] = b"KTANNBF";
const PREFIX_BYTES: usize = 18;

/// Fingerprint of this KTANN build, bound into every frame.
fn build_id() -> u64 {
    u64::from_str_radix(env!("KTANN_BUILD_ID"), 16).expect("build.rs emits 16 hex digits")
}
const CHECKSUM_BYTES: usize = 8;

pub(crate) const KIND_RECEIPT: u8 = 16;
pub(crate) const KIND_GRANT: u8 = 17;

/// Public routing key of one Stage Artifact.
///
/// Engines route artifacts to the calls that consume them with
/// [`ShardMap::route`](super::ShardMap::route) and
/// [`UnitPlan::consumers`](super::UnitPlan::consumers); the content behind a key is opaque.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum ArtifactKey {
    /// The Build Plan.
    BuildPlan,
    /// Rows one scatter unit routed to one Coarse Shard.
    ScatterRows {
        /// Producing scatter unit.
        scatter: u32,
        /// Coarse Shard the rows were routed to before remapping.
        shard: u32,
    },
    /// `(Record ID, source frame)` references one scatter unit read for one Record-ID bucket.
    ScatterIds {
        /// Producing scatter unit.
        scatter: u32,
        /// Record-ID bucket.
        bucket: u32,
    },
    /// Mergeable per-shard row and per-bucket ID counts of a set of scatter units.
    ScatterSummary,
    /// The Shard Map.
    ShardMap,
    /// One built Coarse Shard's rows and final leaves.
    ShardState {
        /// Destination Coarse Shard.
        shard: u32,
    },
    /// One built Coarse Shard's per-leaf Tree Keys and centroids.
    ShardCenters {
        /// Destination Coarse Shard.
        shard: u32,
    },
    /// One built Coarse Shard's leaf ordinal for every Record ID of one bucket.
    ShardLocations {
        /// Destination Coarse Shard.
        shard: u32,
        /// Record-ID bucket.
        bucket: u32,
    },
    /// Mergeable per-shard `(Tree Key, leaf count)` runs of a set of built shards.
    ShardSummary,
    /// The Unit Plan.
    UnitPlan,
    /// Exact `parent_hint` of every leaf of one Coarse Shard.
    LeafParents {
        /// Destination Coarse Shard.
        shard: u32,
    },
    /// Level-2 nodes planned over one group of a grouped heavy tree.
    Level2 {
        /// Tree index in the Unit Plan.
        tree: u32,
        /// Group index within the tree.
        group: u32,
    },
    /// Parent of every level-2 node of one grouped heavy tree.
    Level2Parents {
        /// Tree index in the Unit Plan.
        tree: u32,
    },
}

impl ArtifactKey {
    const fn kind(self) -> u8 {
        match self {
            Self::BuildPlan => 3,
            Self::ScatterRows { .. } => 4,
            Self::ScatterIds { .. } => 5,
            Self::ScatterSummary => 6,
            Self::ShardMap => 7,
            Self::ShardState { .. } => 8,
            Self::ShardCenters { .. } => 9,
            Self::ShardLocations { .. } => 10,
            Self::ShardSummary => 11,
            Self::UnitPlan => 12,
            Self::LeafParents { .. } => 13,
            Self::Level2 { .. } => 14,
            Self::Level2Parents { .. } => 15,
        }
    }

    const fn fields(self) -> [Option<u32>; 2] {
        match self {
            Self::BuildPlan
            | Self::ScatterSummary
            | Self::ShardMap
            | Self::ShardSummary
            | Self::UnitPlan => [None, None],
            Self::ShardState { shard }
            | Self::ShardCenters { shard }
            | Self::LeafParents { shard } => [Some(shard), None],
            Self::Level2Parents { tree } => [Some(tree), None],
            Self::ScatterRows {
                scatter: a,
                shard: b,
            }
            | Self::ScatterIds {
                scatter: a,
                bucket: b,
            }
            | Self::ShardLocations {
                shard: a,
                bucket: b,
            }
            | Self::Level2 { tree: a, group: b } => [Some(a), Some(b)],
        }
    }

    fn decode(kind: u8, r: &mut FrameReader<'_>) -> Result<Self> {
        let key = match kind {
            3 => Self::BuildPlan,
            4 => Self::ScatterRows {
                scatter: r.u32()?,
                shard: r.u32()?,
            },
            5 => Self::ScatterIds {
                scatter: r.u32()?,
                bucket: r.u32()?,
            },
            6 => Self::ScatterSummary,
            7 => Self::ShardMap,
            8 => Self::ShardState { shard: r.u32()? },
            9 => Self::ShardCenters { shard: r.u32()? },
            10 => Self::ShardLocations {
                shard: r.u32()?,
                bucket: r.u32()?,
            },
            11 => Self::ShardSummary,
            12 => Self::UnitPlan,
            13 => Self::LeafParents { shard: r.u32()? },
            14 => Self::Level2 {
                tree: r.u32()?,
                group: r.u32()?,
            },
            15 => Self::Level2Parents { tree: r.u32()? },
            _ => return Err(corrupt()),
        };
        Ok(key)
    }
}

/// Opaque, versioned, checksummed bytes plus their public routing key.
///
/// Artifacts are byte-deterministic: every producer attempt of one key under one Build Plan
/// yields identical bytes, so consumers keep one copy of exact duplicates and reject two
/// different artifacts with one key as `Corruption`.
#[derive(Clone, Eq, PartialEq)]
pub struct StageArtifact {
    key: ArtifactKey,
    plan: [u8; 32],
    bytes: Bytes,
    payload_start: usize,
}

impl StageArtifact {
    /// Encodes `payload` under `plan` and `key`.
    pub(crate) fn new(plan: [u8; 32], key: ArtifactKey, payload: &[u8]) -> Self {
        let mut w = FrameWriter::new(key.kind());
        w.raw(&plan);
        for field in key.fields().into_iter().flatten() {
            w.u32(field);
        }
        let payload_start = w.len();
        w.raw(payload);
        Self {
            key,
            plan,
            bytes: w.finish(),
            payload_start,
        }
    }

    /// Validates the frame header, checksum, and routing key without decoding the payload.
    ///
    /// # Errors
    /// `UnsupportedFormat` for another format version; `Corruption` for a bad checksum,
    /// unknown kind, or truncation.
    pub fn from_bytes(bytes: Bytes) -> Result<Self> {
        let (kind, body) = decode_frame(&bytes)?;
        let mut r = FrameReader::new(body);
        let plan = r.array::<32>()?;
        let key = ArtifactKey::decode(kind, &mut r)?;
        let payload_start = bytes.len() - CHECKSUM_BYTES - r.remaining();
        Ok(Self {
            key,
            plan,
            bytes,
            payload_start,
        })
    }

    /// The routing key.
    #[must_use]
    pub const fn key(&self) -> ArtifactKey {
        self.key
    }

    /// The complete encoded artifact.
    #[must_use]
    pub const fn as_bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// Digest of the Build Plan that produced this artifact (zeros for the plan itself).
    pub(crate) const fn plan(&self) -> [u8; 32] {
        self.plan
    }

    /// The internal payload after the routing key.
    pub(crate) fn payload(&self) -> &[u8] {
        &self.bytes[self.payload_start..self.bytes.len() - CHECKSUM_BYTES]
    }
}

impl fmt::Debug for StageArtifact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageArtifact")
            .field("key", &self.key)
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

/// Builds one checksummed frame.
pub(crate) struct FrameWriter {
    buf: Vec<u8>,
}

impl FrameWriter {
    pub(crate) fn new(kind: u8) -> Self {
        let mut buf = Vec::with_capacity(64);
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&FORMAT_VERSION.to_be_bytes());
        buf.push(kind);
        buf.extend_from_slice(&build_id().to_be_bytes());
        Self { buf }
    }

    pub(crate) fn len(&self) -> usize {
        self.buf.len()
    }

    pub(crate) fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub(crate) fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub(crate) fn u32(&mut self, v: u32) {
        self.raw(&v.to_be_bytes());
    }

    pub(crate) fn u64(&mut self, v: u64) {
        self.raw(&v.to_be_bytes());
    }

    pub(crate) fn len_u32(&mut self, len: usize) -> Result<()> {
        self.u32(u32::try_from(len).map_err(|_| Error::new(ErrorKind::LimitExceeded))?);
        Ok(())
    }

    pub(crate) fn sized(&mut self, bytes: &[u8]) -> Result<()> {
        self.len_u32(bytes.len())?;
        self.raw(bytes);
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Bytes {
        let sum = xxh3_64(&self.buf);
        self.buf.extend_from_slice(&sum.to_be_bytes());
        Bytes::from(self.buf)
    }
}

/// Checks a frame's magic, version, and checksum, returning its kind and body.
pub(crate) fn decode_frame(bytes: &[u8]) -> Result<(u8, &[u8])> {
    if bytes.len() < PREFIX_BYTES + CHECKSUM_BYTES || &bytes[..7] != MAGIC {
        return Err(corrupt());
    }
    if u16::from_be_bytes([bytes[7], bytes[8]]) != FORMAT_VERSION {
        return Err(Error::new(ErrorKind::UnsupportedFormat));
    }
    let (framed, sum) = bytes.split_at(bytes.len() - CHECKSUM_BYTES);
    if xxh3_64(framed).to_be_bytes() != sum {
        return Err(corrupt());
    }
    if framed[10..PREFIX_BYTES] != build_id().to_be_bytes() {
        return Err(Error::invalid_argument());
    }
    Ok((bytes[9], &framed[PREFIX_BYTES..]))
}

/// Big-endian cursor over a verified frame body; every shortfall is `Corruption`.
pub(crate) struct FrameReader<'a> {
    buf: &'a [u8],
}

impl<'a> FrameReader<'a> {
    pub(crate) const fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    pub(crate) const fn remaining(&self) -> usize {
        self.buf.len()
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.buf.len() < n {
            return Err(corrupt());
        }
        let (head, tail) = self.buf.split_at(n);
        self.buf = tail;
        Ok(head)
    }

    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| corrupt())
    }

    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    pub(crate) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.array()?))
    }

    /// Reads a count whose items take at least `min_item_bytes` each, so a forged count
    /// cannot drive a huge allocation.
    pub(crate) fn count(&mut self, min_item_bytes: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(min_item_bytes.max(1)) > self.buf.len() {
            return Err(corrupt());
        }
        Ok(n)
    }

    pub(crate) fn sized(&mut self, max: usize) -> Result<&'a [u8]> {
        let n = self.u32()? as usize;
        if n > max {
            return Err(corrupt());
        }
        self.take(n)
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.buf.is_empty() {
            Ok(())
        } else {
            Err(corrupt())
        }
    }
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_round_trips_and_rejects_tampering() {
        let key = ArtifactKey::ShardLocations {
            shard: 7,
            bucket: 9,
        };
        let art = StageArtifact::new([3; 32], key, b"payload");
        let back = StageArtifact::from_bytes(art.as_bytes().clone()).unwrap();
        assert_eq!(back, art);
        assert_eq!(back.key(), key);
        assert_eq!(back.plan(), [3; 32]);
        assert_eq!(back.payload(), b"payload");

        let mut raw = art.as_bytes().to_vec();
        let mid = raw.len() / 2;
        raw[mid] ^= 1;
        assert_eq!(
            StageArtifact::from_bytes(raw.into()).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        let mut raw = art.as_bytes().to_vec();
        raw[8] ^= 0x7f;
        assert_eq!(
            StageArtifact::from_bytes(raw.into()).unwrap_err().kind(),
            ErrorKind::UnsupportedFormat
        );
        // A frame of another KTANN build (re-checksummed) is rejected.
        let mut other = art.as_bytes()[..art.as_bytes().len() - CHECKSUM_BYTES].to_vec();
        other[10] ^= 1;
        let sum = xxh3_64(&other);
        other.extend_from_slice(&sum.to_be_bytes());
        assert_eq!(
            StageArtifact::from_bytes(other.into()).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        let raw = art.as_bytes().slice(..art.as_bytes().len() - 1);
        assert_eq!(
            StageArtifact::from_bytes(raw).unwrap_err().kind(),
            ErrorKind::Corruption
        );
    }
}
