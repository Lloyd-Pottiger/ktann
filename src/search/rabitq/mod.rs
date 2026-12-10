//! RaBitQ codes: center-relative 1-bit Leaf Entry codes, absolute `i8`
//! centroid codes (routing centroids and leaf encoding centers), and their
//! query-side distances and bounds.
//!
//! This module is the single seam for both persistent formats. Every Leaf
//! Entry code ([`ValidatedRaBitQ`]) is relative to its leaf's immutable
//! [`LeafCenter`]; routing compares preprocessed vectors with centroid codes
//! through [`CentroidQuery`]. Callers do not need to know either wire layout
//! or the query quantization details.

mod centroid;
mod codec;
#[cfg_attr(
    target_arch = "x86_64",
    expect(unsafe_code, reason = "runtime-dispatched x86 SIMD integer kernels")
)]
mod dot;
mod score;
mod sign;

#[cfg(test)]
mod tests;

use std::fmt;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

pub(crate) use centroid::{CentroidQuery, CodeRef, code_distance};
pub(crate) use score::{DistanceBounds, RaBitQQuery, bounds4};
pub(crate) use sign::{CenterView, SignFactors};

// Validated codes pack the proven vector dimension in a compact u16.
const _: () = assert!(MAX_DIMENSION <= u16::MAX as usize);

/// A canonical center-relative 1-bit Leaf Entry code proven valid for one
/// vector dimension.
///
/// Values are minted only by [`Self::encode`] or after full wire validation
/// via [`Self::validate_bytes`], letting trusted `LeafEntry` producers avoid
/// re-validating bytes they just encoded or decoded.
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct ValidatedRaBitQ {
    dimension: u16,
    bytes: Bytes,
}

impl ValidatedRaBitQ {
    /// Encodes one finite, metric-preprocessed, rotated vector against the
    /// encoding center of the leaf that will hold it.
    pub(crate) fn encode(vector: &[f32], center: &LeafCenter) -> Result<Self> {
        if vector.len() != center.dimension() {
            return Err(Error::invalid_argument());
        }
        let bytes = sign::encode(vector, center.view())?;
        let dimension = u16::try_from(vector.len()).map_err(|_| Error::invalid_argument())?;
        Ok(Self { dimension, bytes })
    }

    /// Encodes `vector` against the origin center, for fixtures whose leaf
    /// center is the all-zero code.
    #[cfg(test)]
    pub(crate) fn encode_origin(vector: &[f32]) -> Result<Self> {
        Self::encode(vector, &LeafCenter::origin(vector.len())?)
    }

    /// Validates an owned persistent payload for `dimension` and wraps it as
    /// canonically valid for trusted re-encoding.
    pub(crate) fn validate_bytes(encoded: Bytes, dimension: usize) -> Result<Self> {
        sign::validate(&encoded, dimension)?;
        let dimension = u16::try_from(dimension).map_err(|_| Error::new(ErrorKind::Corruption))?;
        Ok(Self {
            dimension,
            bytes: encoded,
        })
    }

    /// Returns the dimension for which these bytes are canonically valid.
    pub(crate) const fn dimension(&self) -> usize {
        self.dimension as usize
    }

    /// Borrows the canonical code bytes.
    pub(crate) const fn as_bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// Consumes the wrapper and returns the canonical code bytes.
    #[cfg(any(test, feature = "test-support"))]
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

/// An absolute `i8` RaBitQ code `ĉ_i = scale * code_i` of one routing-space
/// point: a persisted routing centroid or a leaf's encoding center.
///
/// A leaf's encoding center anchors every Leaf Entry code of the leaf. It
/// only has to lie near the leaf's vectors: estimates stay valid for any
/// center, and a distant one merely widens the bounds.
#[derive(Clone, PartialEq)]
pub(crate) struct CentroidCode {
    bytes: Bytes,
    scale: f32,
    code_norm_squared: u32,
    codes: Box<[i8]>,
    norm_sq: f64,
}

/// A leaf's immutable encoding center.
pub(crate) type LeafCenter = CentroidCode;

impl CentroidCode {
    /// Quantizes a finite preprocessed rotated vector (a centroid or the
    /// first vector of a new leaf).
    pub(crate) fn quantize(vector: &[f32]) -> Result<Self> {
        let bytes = codec::quantize(vector)?;
        Self::decode(bytes, vector.len()).map_err(|_| Error::invalid_argument())
    }

    /// The all-zero center at the origin, for fixtures.
    #[cfg(test)]
    pub(crate) fn origin(dimension: usize) -> Result<Self> {
        Self::quantize(&vec![0.0; dimension])
    }

    /// Validates and decodes persistent code bytes for `dimension`.
    pub(crate) fn decode(bytes: Bytes, dimension: usize) -> Result<Self> {
        let mut codes = Vec::new();
        let header = codec::decode_into(&bytes, dimension, &mut codes)?;
        let scale = f64::from(header.scale);
        Ok(Self {
            bytes,
            scale: header.scale,
            code_norm_squared: header.code_norm_squared,
            codes: codes.into_boxed_slice(),
            norm_sq: scale * scale * f64::from(header.code_norm_squared),
        })
    }

    /// Returns the center dimension.
    pub(crate) fn dimension(&self) -> usize {
        self.codes.len()
    }

    /// Borrows the canonical persistent bytes.
    pub(crate) const fn as_bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// Borrows the dequantization view used by encoding and search.
    pub(crate) fn view(&self) -> CenterView<'_> {
        CenterView {
            scale: self.scale,
            codes: &self.codes,
        }
    }

    /// Exact `||ĉ||^2`.
    pub(crate) const fn norm_sq(&self) -> f64 {
        self.norm_sq
    }

    /// Dequantization scale.
    pub(crate) const fn scale(&self) -> f32 {
        self.scale
    }

    /// Signed codes in `[-127, 127]`.
    pub(crate) fn codes(&self) -> &[i8] {
        &self.codes
    }

    /// Borrows the code and its norm for routing distances.
    pub(crate) fn code_ref(&self) -> CodeRef<'_> {
        CodeRef {
            scale: self.scale,
            code_norm_squared: self.code_norm_squared,
            codes: &self.codes,
        }
    }

    /// Dequantized components `scale * code_i` as `f32`, for training over
    /// persisted centroids.
    pub(crate) fn dequantize(&self) -> Box<[f32]> {
        self.codes
            .iter()
            .map(|&c| (f64::from(self.scale) * f64::from(c)) as f32)
            .collect()
    }

    /// Heap bytes owned by this decoded center.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.bytes.len() + self.codes.len()
    }
}

impl fmt::Debug for CentroidCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("CentroidCode([REDACTED])")
    }
}

/// Returns the exact Leaf Entry code length for a dimension.
pub(crate) fn encoded_len(dimension: usize) -> Result<usize> {
    sign::encoded_len(dimension)
}

/// Returns the exact [`CentroidCode`] payload length for a dimension.
pub(crate) fn center_encoded_len(dimension: usize) -> Result<usize> {
    codec::encoded_len(dimension)
}

/// Validates a persistent Leaf Entry code without allocating.
pub(crate) fn validate(encoded: &[u8], dimension: usize) -> Result<()> {
    sign::validate(encoded, dimension).map(|_| ())
}

/// Validates a persistent Leaf Entry code and appends its sign words to
/// `bits_out`, returning its factors.
pub(crate) fn decode_into(
    encoded: &[u8],
    dimension: usize,
    bits_out: &mut Vec<u64>,
) -> Result<SignFactors> {
    sign::decode_into(encoded, dimension, bits_out)
}

/// Validates a persistent [`CentroidCode`] payload and appends its codes to
/// `codes_out`, returning its `(scale, code_norm_squared)`. `codes_out` is
/// untouched on corruption.
pub(crate) fn decode_code_into(
    encoded: &[u8],
    dimension: usize,
    codes_out: &mut Vec<i8>,
) -> Result<(f32, u32)> {
    let header = codec::decode_into(encoded, dimension, codes_out)?;
    Ok((header.scale, header.code_norm_squared))
}
