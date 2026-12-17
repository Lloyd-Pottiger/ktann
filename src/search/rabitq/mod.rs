//! RaBitQ codes: center-relative dimension-adaptive 1/2-bit Leaf Entry codes,
//! absolute `i8` leaf encoding centers, level- and dimension-adaptive `i8`/`u4`
//! routing centroids, and their query-side distances and bounds.
//!
//! This module is the single seam for all persistent code formats. Every Leaf
//! Entry code ([`ValidatedRaBitQ`]) is relative to its leaf's immutable `i8`
//! [`LeafCenter`]; routing compares preprocessed vectors with [`CentroidCode`]
//! projections (`U4` for level-2 Child Entries when `D > 256`, `I8` otherwise)
//! through [`CentroidQuery`].

mod blocks;
mod centroid;
mod codec;
#[cfg_attr(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    expect(
        unsafe_code,
        reason = "runtime-dispatched x86/ARM64 SIMD integer and leaf-scan kernels"
    )
)]
mod dot;
mod score;
mod sign;

#[cfg(test)]
mod tests;

use std::fmt;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

pub(crate) use blocks::{BLOCK, SignBlocks, SignBlocksBuilder};
pub(crate) use centroid::{
    CentroidDot, CentroidQuery, CentroidQueryBuf, CodeData, CodeRef, I8CodeRef,
};
pub(crate) use codec::CentroidFormat;
#[cfg(test)]
pub(crate) use codec::FOUR_BIT_CENTROID_MIN_DIMENSION;
pub(crate) use score::{BlockBounds, DistanceBounds, RaBitQQuery};
pub(crate) use sign::SignFactors;

// Validated codes pack the proven vector dimension in a compact u16.
const _: () = assert!(MAX_DIMENSION <= u16::MAX as usize);

/// A canonical center-relative Leaf Entry RaBitQ code (2-bit for `D <= 256`,
/// 1-bit for `D > 256`) proven valid for one vector dimension.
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
        let bytes = sign::encode(vector, center.i8_ref())?;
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

/// A leaf's persistent immutable encoding center: an absolute `i8` RaBitQ code
/// `ĉ_i = scale * code_i` anchoring every Leaf Entry code of the leaf.
///
/// Kept strictly in `i8` across all dimensions so center-relative RaBitQ
/// residuals never inflate.
#[derive(Clone, PartialEq)]
pub(crate) struct LeafCenter {
    scale: f32,
    code_norm_squared: u32,
    codes: Box<[i8]>,
}

impl LeafCenter {
    /// Quantizes a finite preprocessed rotated vector into an `i8` leaf center.
    pub(crate) fn quantize(vector: &[f32]) -> Result<Self> {
        let (header, codes) = codec::quantize_i8(vector)?;
        Ok(Self {
            scale: header.scale,
            code_norm_squared: header.code_norm_squared,
            codes,
        })
    }

    /// Quantizes `vector` and returns both the center and its exact `sum(code_i)`
    /// in a single pass.
    pub(super) fn quantize_with_sum(vector: &[f32]) -> Result<(Self, i32)> {
        let (header, codes, code_sum) = codec::quantize_i8_with_sum(vector)?;
        Ok((
            Self {
                scale: header.scale,
                code_norm_squared: header.code_norm_squared,
                codes,
            },
            code_sum,
        ))
    }

    /// The all-zero center at the origin, for fixtures.
    #[cfg(test)]
    pub(crate) fn origin(dimension: usize) -> Result<Self> {
        Self::quantize(&vec![0.0; dimension])
    }

    /// Validates and decodes persistent `i8` `LeafCenter` bytes for `dimension`.
    pub(crate) fn decode(bytes: &[u8], dimension: usize) -> Result<Self> {
        let mut codes = Vec::new();
        let header = codec::decode_i8_into(bytes, dimension, &mut codes)?;
        Ok(Self {
            scale: header.scale,
            code_norm_squared: header.code_norm_squared,
            codes: codes.into_boxed_slice(),
        })
    }

    /// Returns the center dimension.
    pub(crate) fn dimension(&self) -> usize {
        self.codes.len()
    }

    /// Borrows the typed `i8` code for leaf RaBitQ encoding and probing.
    #[inline]
    pub(crate) fn i8_ref(&self) -> I8CodeRef<'_> {
        I8CodeRef {
            scale: self.scale,
            code_norm_squared: self.code_norm_squared,
            codes: &self.codes,
        }
    }

    /// Borrows the generic code view for draining-leaf write routing and wire
    /// encoding.
    #[inline]
    pub(crate) fn code_ref(&self) -> CodeRef<'_> {
        self.i8_ref().as_code_ref()
    }

    /// Dequantized components `scale * code_i` as `f32`.
    pub(crate) fn dequantize(&self) -> Box<[f32]> {
        let mut out = Vec::with_capacity(self.codes.len());
        self.code_ref().dequantize_into(&mut out);
        out.into_boxed_slice()
    }

    /// Heap bytes owned by this decoded center.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.codes.len()
    }
}

impl fmt::Debug for LeafCenter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LeafCenter([REDACTED])")
    }
}

/// Owned code payload of one persisted [`CentroidCode`].
#[derive(Clone, PartialEq)]
enum CentroidPayload {
    I8(Box<[i8]>),
    U4(Box<[u8]>),
}

/// An absolute routing centroid code persisted in `ChildEntry` and inline
/// `ChildDelta` payloads: `U4` for level-2 children when `D > 256`, `I8`
/// otherwise.
#[derive(Clone, PartialEq)]
pub(crate) struct CentroidCode {
    scale: f32,
    code_norm_squared: u32,
    dimension: u16,
    payload: CentroidPayload,
}

impl CentroidCode {
    /// Quantizes a finite preprocessed rotated vector into an `I8` centroid code.
    pub(crate) fn quantize_i8(vector: &[f32]) -> Result<Self> {
        let (header, codes) = codec::quantize_i8(vector)?;
        let dimension = u16::try_from(vector.len()).map_err(|_| Error::invalid_argument())?;
        Ok(Self {
            scale: header.scale,
            code_norm_squared: header.code_norm_squared,
            dimension,
            payload: CentroidPayload::I8(codes),
        })
    }

    /// Quantizes a finite preprocessed rotated vector into an optimal-clipped
    /// 16-level symmetric odd `U4` centroid code.
    pub(crate) fn quantize_u4(vector: &[f32]) -> Result<Self> {
        let (header, packed) = codec::quantize_u4(vector)?;
        let dimension = u16::try_from(vector.len()).map_err(|_| Error::invalid_argument())?;
        Ok(Self {
            scale: header.scale,
            code_norm_squared: header.code_norm_squared,
            dimension,
            payload: CentroidPayload::U4(packed),
        })
    }

    /// Quantizes a finite preprocessed rotated vector in the canonical format
    /// required by `format`.
    pub(crate) fn quantize_with_format(vector: &[f32], format: CentroidFormat) -> Result<Self> {
        match format {
            CentroidFormat::I8 => Self::quantize_i8(vector),
            CentroidFormat::U4 => Self::quantize_u4(vector),
        }
    }

    /// Quantizes a finite preprocessed rotated vector for a `ChildEntry` stored
    /// inside an internal partition at `parent_level`.
    pub(crate) fn quantize_for_parent_level(vector: &[f32], parent_level: u32) -> Result<Self> {
        Self::quantize_with_format(
            vector,
            CentroidFormat::for_child_level(vector.len(), parent_level),
        )
    }

    /// Validates and decodes persistent centroid bytes under an explicit
    /// `format`.
    pub(crate) fn decode_format(
        bytes: &[u8],
        dimension: usize,
        format: CentroidFormat,
    ) -> Result<Self> {
        let dim = u16::try_from(dimension).map_err(|_| Error::new(ErrorKind::Corruption))?;
        match format {
            CentroidFormat::I8 => {
                let mut codes = Vec::new();
                let header = codec::decode_i8_into(bytes, dimension, &mut codes)?;
                Ok(Self {
                    scale: header.scale,
                    code_norm_squared: header.code_norm_squared,
                    dimension: dim,
                    payload: CentroidPayload::I8(codes.into_boxed_slice()),
                })
            }
            CentroidFormat::U4 => {
                let mut packed = Vec::new();
                let header = codec::decode_u4_into(bytes, dimension, &mut packed)?;
                Ok(Self {
                    scale: header.scale,
                    code_norm_squared: header.code_norm_squared,
                    dimension: dim,
                    payload: CentroidPayload::U4(packed.into_boxed_slice()),
                })
            }
        }
    }

    /// Returns this code's persistent format (`I8` or `U4`).
    #[inline]
    pub(crate) const fn format(&self) -> CentroidFormat {
        match self.payload {
            CentroidPayload::I8(_) => CentroidFormat::I8,
            CentroidPayload::U4(_) => CentroidFormat::U4,
        }
    }

    /// Returns the centroid dimension.
    #[inline]
    pub(crate) const fn dimension(&self) -> usize {
        self.dimension as usize
    }

    /// Borrows the code for routing distances, digests, and wire encoding.
    #[inline]
    pub(crate) fn code_ref(&self) -> CodeRef<'_> {
        let data = match &self.payload {
            CentroidPayload::I8(codes) => CodeData::I8(codes),
            CentroidPayload::U4(packed) => CodeData::U4(packed),
        };
        CodeRef {
            scale: self.scale,
            code_norm_squared: self.code_norm_squared,
            dimension: self.dimension as usize,
            data,
        }
    }

    /// Dequantized components as `f32`, for training over persisted centroids.
    pub(crate) fn dequantize(&self) -> Box<[f32]> {
        let mut out = Vec::with_capacity(self.dimension());
        self.code_ref().dequantize_into(&mut out);
        out.into_boxed_slice()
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

/// Returns the exact `i8` [`LeafCenter`] payload length (`8 + dimension`).
pub(crate) fn center_encoded_len(dimension: usize) -> Result<usize> {
    codec::encoded_len(dimension)
}

/// Returns the exact [`CentroidCode`] payload length for `format` and `dimension`.
pub(crate) fn centroid_encoded_len(dimension: usize, format: CentroidFormat) -> Result<usize> {
    format.encoded_len(dimension)
}

/// Validates a persistent Leaf Entry code without allocating and returns
/// its factors.
pub(crate) fn validate(encoded: &[u8], dimension: usize) -> Result<SignFactors> {
    sign::validate(encoded, dimension)
}

/// Quantizes a finite vector directly into `codes_out` (`codes_out.len() == vector.len()`)
/// without allocating, returning `(scale, code_norm_squared)`.
pub(crate) fn quantize_i8_code_into(vector: &[f32], codes_out: &mut [i8]) -> Result<(f32, u32)> {
    let (header, _) = codec::quantize_i8_into(vector, codes_out)?;
    Ok((header.scale, header.code_norm_squared))
}

/// Validates a persistent `I8` [`CentroidCode`] payload and appends its signed
/// codes to `codes_out`, returning `(scale, code_norm_squared)`. Leaves
/// `codes_out` untouched on corruption.
pub(crate) fn decode_i8_code_into(
    encoded: &[u8],
    dimension: usize,
    codes_out: &mut Vec<i8>,
) -> Result<(f32, u32)> {
    let header = codec::decode_i8_into(encoded, dimension, codes_out)?;
    Ok((header.scale, header.code_norm_squared))
}

/// Validates a persistent `U4` [`CentroidCode`] payload and appends its packed
/// nibble bytes to `packed_out`, returning `(scale, code_norm_squared)`. Leaves
/// `packed_out` untouched on corruption.
pub(crate) fn decode_u4_code_into(
    encoded: &[u8],
    dimension: usize,
    packed_out: &mut Vec<u8>,
) -> Result<(f32, u32)> {
    let header = codec::decode_u4_into(encoded, dimension, packed_out)?;
    Ok((header.scale, header.code_norm_squared))
}
