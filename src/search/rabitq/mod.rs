//! Canonical contiguous `i8` RaBitQ encoding and integer approximate scoring.
//!
//! This module is the single seam for the persistent signed `i8`
//! (`[-127, 127]`) code and its exact-`i32` approximate dot scoring. Callers
//! do not need to know the wire layout or query quantization details.

mod codec;
mod score;

#[cfg(test)]
mod tests;

use std::fmt;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

pub(crate) use score::{RaBitQQuery, score_rough, score_rough_batch4};

// ValidatedRaBitQ packs the proven vector dimension in a compact u16.
const _: () = assert!(MAX_DIMENSION <= u16::MAX as usize);

/// Canonical RaBitQ bytes already proven valid for one vector dimension.
///
/// Values can only be minted inside this module by [`RaBitQ::quantize_validated`]
/// or after full wire validation via [`RaBitQ::validate_bytes`], letting trusted
/// `LeafEntry` producers avoid re-validating bytes they just quantized or decoded.
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct ValidatedRaBitQ {
    dimension: u16,
    bytes: Bytes,
}

impl ValidatedRaBitQ {
    /// Returns the dimension for which these RaBitQ bytes are canonically valid.
    pub(crate) const fn dimension(&self) -> usize {
        self.dimension as usize
    }

    /// Borrows the canonical RaBitQ bytes.
    pub(crate) const fn as_bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// Consumes the wrapper and returns the canonical RaBitQ bytes.
    pub(crate) fn into_bytes(self) -> Bytes {
        self.bytes
    }
}

impl fmt::Debug for ValidatedRaBitQ {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ValidatedRaBitQ")
            .field("dimension", &self.dimension)
            .field("bytes", &"[REDACTED]")
            .finish()
    }
}

/// One borrowed canonical absolute RaBitQ payload.
///
/// Layout: 8-byte little-endian header (`scale: f32`, `code_norm_squared: u32`)
/// followed by `dimension` contiguous signed `i8` codes in `[-127, 127]`
/// (`-128` is rejected fail-closed on decode).
pub(crate) struct RaBitQ<'a> {
    header: CodeHeader,
    codes: &'a [u8],
}

/// Numeric metadata shared by persistent storage and the decoded cache form.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CodeHeader {
    pub(crate) scale: f32,
    pub(crate) code_norm_squared: u32,
}

impl CodeHeader {
    /// Precomputed `f64` reconstructed squared norm (`scale^2 * code_norm_squared`)
    /// used by L2 rough scoring to avoid recomputing it per query.
    #[inline]
    pub(crate) fn recon_norm_sq(self) -> f64 {
        let scale = f64::from(self.scale);
        scale * scale * f64::from(self.code_norm_squared)
    }
}

/// Validates a persistent RaBitQ payload and appends its signed `i8` codes
/// directly into `codes_out` in a single fused pass.
pub(crate) fn decode_into(
    encoded: &[u8],
    dimension: usize,
    codes_out: &mut Vec<i8>,
) -> Result<CodeHeader> {
    codec::decode_into(encoded, dimension, codes_out)
}

/// Appends a payload already validated for `dimension` into `codes_out`.
#[cfg(test)]
pub(crate) fn append_validated_leaf_bytes(
    encoded: &[u8],
    dimension: usize,
    codes_out: &mut Vec<i8>,
) -> CodeHeader {
    let decoded = RaBitQ::from_validated_leaf_bytes(encoded, dimension);
    codes_out.extend(decoded.codes.iter().map(|&byte| byte as i8));
    decoded.header
}

impl<'a> RaBitQ<'a> {
    /// Returns the exact payload length (`8 + dimension`) for a dimension.
    pub(crate) fn encoded_len(dimension: usize) -> Result<usize> {
        codec::encoded_len(dimension)
    }

    /// Quantizes one finite, metric-preprocessed, rotated vector.
    #[cfg(test)]
    pub(crate) fn quantize(vector: &[f32]) -> Result<Bytes> {
        Self::quantize_validated(vector).map(ValidatedRaBitQ::into_bytes)
    }

    /// Quantizes one finite, metric-preprocessed, rotated vector and tags the
    /// resulting canonical payload with its validated dimension.
    pub(crate) fn quantize_validated(vector: &[f32]) -> Result<ValidatedRaBitQ> {
        let bytes = codec::quantize(vector)?;
        let dimension = u16::try_from(vector.len()).map_err(|_| Error::invalid_argument())?;
        Ok(ValidatedRaBitQ { dimension, bytes })
    }

    /// Borrows and validates one persistent payload without copying its codes.
    pub(crate) fn decode(encoded: &'a [u8], dimension: usize) -> Result<Self> {
        codec::decode(encoded, dimension)
    }

    /// Validates a persistent payload without allocating or retaining a view.
    pub(crate) fn validate(encoded: &'a [u8], dimension: usize) -> Result<()> {
        Self::decode(encoded, dimension).map(|_| ())
    }

    /// Validates an owned persistent payload for `dimension` and wraps it as
    /// canonically valid for trusted re-encoding.
    pub(crate) fn validate_bytes(encoded: Bytes, dimension: usize) -> Result<ValidatedRaBitQ> {
        codec::decode(&encoded, dimension)?;
        let dimension = u16::try_from(dimension).map_err(|_| Error::new(ErrorKind::Corruption))?;
        Ok(ValidatedRaBitQ {
            dimension,
            bytes: encoded,
        })
    }

    /// Borrows bytes validated by the Leaf Entry decoder for this Manifest dimension.
    /// A general `LeafEntry::new` does not establish that invariant.
    #[cfg(test)]
    pub(super) fn from_validated_leaf_bytes(encoded: &'a [u8], dimension: usize) -> Self {
        codec::from_validated_bytes(encoded, dimension)
    }

    /// Computes the integer-dot rough distance directly on a borrowed payload.
    #[cfg(test)]
    pub(crate) fn approximate_distance(&self, query: &RaBitQQuery) -> f64 {
        score::approximate_distance(self, query)
    }
}

impl fmt::Debug for RaBitQ<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RaBitQ([REDACTED])")
    }
}
