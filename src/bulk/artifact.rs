//! Shared `FORMAT_VERSION`-tagged, `xxh3_64`-checksummed `KTANNBF` framing for
//! Bulk Build descriptors, barriers, upper centroids, grants, and receipts.
//!
//! Every framed boundary token (`BuildSpec`, `CoarsePlan`, `PlanBucket`, `BuildPlan`,
//! `ScatterSummary`, `ShardMap`, `ShardUpper`, `WriterGrant`, and `UnitReceipt`) shares one
//! header and trailing checksum (see `docs/design/storage.md` §6.3): a version mismatch
//! is `UnsupportedFormat`, and a bad checksum, unknown or wrong kind, truncation,
//! or trailing bytes are `Corruption`.

use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_64;

use crate::api::{Error, ErrorKind, Result};
use crate::storage::FORMAT_VERSION;
use crate::storage::values::IndexManifest;
use crate::storage::values::wire::Encoder;

use super::{corrupt, invalid};

const MAGIC: &[u8; 7] = b"KTANNBF";
const PREFIX_BYTES: usize = 10;
const CHECKSUM_BYTES: usize = 8;

pub(crate) const KIND_BUILD_SPEC: u8 = 1;
pub(crate) const KIND_BUILD_PLAN: u8 = 2;
pub(crate) const KIND_SCATTER_SUMMARY: u8 = 3;
pub(crate) const KIND_SHARD_MAP: u8 = 4;
pub(crate) const KIND_SHARD_UPPER: u8 = 5;
pub(crate) const KIND_GRANT: u8 = 6;
pub(crate) const KIND_RECEIPT: u8 = 7;
pub(crate) const KIND_COARSE_PLAN: u8 = 8;
pub(crate) const KIND_PLAN_BUCKET: u8 = 9;

/// Starts a checksummed frame of `kind`; the writer already holds the frame prefix.
pub(crate) fn frame_writer(kind: u8) -> Encoder {
    let mut w = Encoder::with_capacity(64);
    w.bytes(MAGIC);
    w.u16(FORMAT_VERSION);
    w.u8(kind);
    w
}

/// Encodes one framed value of `kind`, appending the trailing `xxh3_64` checksum.
pub(crate) fn build_frame(
    kind: u8,
    encode: impl FnOnce(&mut Encoder) -> Result<()>,
) -> Result<Bytes> {
    let mut w = frame_writer(kind);
    encode(&mut w)?;
    Ok(finish_frame(w))
}

/// Appends the frame checksum.
pub(crate) fn finish_frame(w: Encoder) -> Bytes {
    let mut buf = w.into_bytes();
    let sum = xxh3_64(&buf);
    buf.reserve_exact(CHECKSUM_BYTES);
    buf.extend_from_slice(&sum.to_be_bytes());
    Bytes::from(buf)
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
    Ok((bytes[9], &framed[PREFIX_BYTES..]))
}

/// Checks magic, version, checksum, and exact `expected_kind`, returning the body slice.
pub(crate) fn decode_frame_kind(bytes: &[u8], expected_kind: u8) -> Result<&[u8]> {
    let (kind, body) = decode_frame(bytes)?;
    if kind != expected_kind {
        return Err(corrupt());
    }
    Ok(body)
}

/// Checks magic, version, checksum, and exact `expected_kind`, returning a zero-copy
/// [`Bytes`] body slice.
pub(crate) fn decode_frame_bytes(bytes: &Bytes, expected_kind: u8) -> Result<Bytes> {
    decode_frame_kind(bytes, expected_kind)?;
    Ok(validated_frame_body(bytes))
}

/// Returns the zero-copy body slice of a `KTANNBF` frame already validated by
/// [`decode_frame_bytes`] or [`build_frame`], without recomputing `xxh3_64`.
pub(crate) fn validated_frame_body(bytes: &Bytes) -> Bytes {
    debug_assert!(bytes.len() >= PREFIX_BYTES + CHECKSUM_BYTES);
    bytes.slice(PREFIX_BYTES..bytes.len() - CHECKSUM_BYTES)
}

/// Lazily caches one manifest-bound decoded artifact alongside its owning [`IndexManifest`],
/// rejecting foreign manifests on subsequent binds.
pub(crate) struct BoundCache<T> {
    inner: OnceLock<(IndexManifest, Arc<T>)>,
}

impl<T> Clone for BoundCache<T> {
    fn clone(&self) -> Self {
        let inner = OnceLock::new();
        if let Some((manifest, value)) = self.inner.get() {
            let _ = inner.set((manifest.clone(), Arc::clone(value)));
        }
        Self { inner }
    }
}

impl<T> BoundCache<T> {
    /// Creates an empty unbound cache.
    pub(crate) const fn new() -> Self {
        Self {
            inner: OnceLock::new(),
        }
    }

    /// Creates a cache already bound to `manifest` and `value`.
    pub(crate) fn primed(manifest: &IndexManifest, value: T) -> Self {
        let inner = OnceLock::new();
        let _ = inner.set((manifest.clone(), Arc::new(value)));
        Self { inner }
    }

    /// Validates `expected_index_id` against `manifest`, returning the cached value (after
    /// verifying immutable identity) or decoding and caching it once via `decode`.
    pub(crate) fn get_or_try_bind(
        &self,
        expected_index_id: u64,
        manifest: &IndexManifest,
        decode: impl FnOnce() -> Result<T>,
    ) -> Result<Arc<T>> {
        if expected_index_id != manifest.logical_index_id().get() {
            return Err(invalid());
        }
        if let Some((bound_manifest, value)) = self.inner.get() {
            if !bound_manifest.has_same_immutable_identity(manifest) {
                return Err(invalid());
            }
            return Ok(Arc::clone(value));
        }
        let decoded = Arc::new(decode()?);
        let (bound_manifest, cached) = self.inner.get_or_init(|| (manifest.clone(), decoded));
        if !bound_manifest.has_same_immutable_identity(manifest) {
            return Err(invalid());
        }
        Ok(Arc::clone(cached))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_round_trips_and_rejects_tampering_version_and_wrong_kind() {
        let encoded = build_frame(KIND_SHARD_UPPER, |w| {
            w.bytes(b"payload");
            Ok(())
        })
        .unwrap();
        let body = decode_frame_bytes(&encoded, KIND_SHARD_UPPER).unwrap();
        assert_eq!(body.as_ref(), b"payload");
        assert_eq!(
            decode_frame_bytes(&encoded, KIND_SHARD_MAP)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        let mut tampered = encoded.to_vec();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 1;
        assert_eq!(
            decode_frame(&tampered).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        let mut version = encoded.to_vec();
        version[8] ^= 0x7f;
        assert_eq!(
            decode_frame(&version).unwrap_err().kind(),
            ErrorKind::UnsupportedFormat
        );

        let truncated = encoded.slice(..encoded.len() - 1);
        assert_eq!(
            decode_frame(&truncated).unwrap_err().kind(),
            ErrorKind::Corruption
        );
    }
}
