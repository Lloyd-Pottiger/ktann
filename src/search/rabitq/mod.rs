//! Canonical contiguous `i8` RaBitQ encoding, approximate scores, and conservative bounds.
//!
//! This module is the single seam for the persistent Format v2 signed `i8`
//! (`[-127, 127]`) code, integer approximate scoring, and conservative
//! intervals. Callers do not need to know the wire layout or the
//! directed-rounding rules that keep its intervals conservative.

mod codec;
mod interval;
mod rounding;

#[cfg(test)]
mod tests;

use std::fmt;
use std::ops::Range;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

pub(crate) use interval::{IntervalParams, RaBitQQuery, RoughScore, score_rough_batch4};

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

/// One borrowed canonical absolute Format v2 RaBitQ payload.
///
/// Layout: 12-byte little-endian header (`scale: f32`, `code_norm_squared: u32`,
/// `reconstruction_error_upper: f32`) followed by `dimension` contiguous signed
/// `i8` codes in `[-127, 127]` (`-128` is rejected fail-closed on decode).
pub(crate) struct RaBitQ<'a> {
    header: CodeHeader,
    codes: &'a [u8],
}

/// Numeric metadata shared by persistent storage and the decoded cache form.
#[derive(Clone, Copy)]
struct CodeHeader {
    scale: f32,
    code_norm_squared: u32,
    reconstruction_error_upper: f32,
}

/// A validated code stored in an immutable cached leaf body's shared `i8` slab.
pub(crate) struct DecodedRaBitQ<C> {
    header: CodeHeader,
    codes: C,
}

impl DecodedRaBitQ<Range<usize>> {
    /// Validates a persistent Format v2 payload and appends its signed `i8`
    /// components directly into `codes_out`.
    pub(crate) fn decode_and_append(
        encoded: &[u8],
        dimension: usize,
        codes_out: &mut Vec<i8>,
    ) -> Result<Self> {
        let decoded = codec::decode(encoded, dimension)?;
        let start = codes_out.len();
        codes_out.extend(decoded.codes.iter().map(|&byte| byte as i8));
        Ok(Self {
            header: decoded.header,
            codes: start..codes_out.len(),
        })
    }

    /// Appends a payload already validated for `dimension` into `codes_out`.
    #[cfg(test)]
    pub(crate) fn append_validated_leaf_bytes(
        encoded: &[u8],
        dimension: usize,
        codes_out: &mut Vec<i8>,
    ) -> Self {
        let decoded = RaBitQ::from_validated_leaf_bytes(encoded, dimension);
        let start = codes_out.len();
        codes_out.extend(decoded.codes.iter().map(|&byte| byte as i8));
        Self {
            header: decoded.header,
            codes: start..codes_out.len(),
        }
    }

    /// Borrows this entry's components from the owning immutable leaf body.
    pub(crate) fn view<'a>(&self, codes: &'a [i8]) -> DecodedRaBitQ<&'a [i8]> {
        DecodedRaBitQ {
            header: self.header,
            codes: &codes[self.codes.clone()],
        }
    }

    /// Computes conservative interval bounds from a previously computed rough score.
    pub(crate) fn finish_interval(
        &self,
        params: &IntervalParams,
        score: RoughScore,
    ) -> Result<ApproximateDistance> {
        interval::finish_interval(&self.header, params, score)
    }
}

impl DecodedRaBitQ<&[i8]> {
    /// Scores one code, skipping interval construction above a full pool's cutoff.
    #[cfg(test)]
    pub(crate) fn score(
        &self,
        query: &RaBitQQuery,
        cutoff: Option<f64>,
    ) -> Result<Option<ApproximateDistance>> {
        interval::score(self, query, cutoff)
    }

    /// Computes only the rough distance and scaled dot for deferred interval pruning.
    pub(crate) fn score_rough(&self, query: &RaBitQQuery) -> Result<RoughScore> {
        interval::score_rough(self, query)
    }
}

impl<'a> RaBitQ<'a> {
    /// Returns the exact payload length (`12 + dimension`) for a dimension.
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

    /// Computes an integer-dot rough distance and conservative interval.
    #[cfg(test)]
    pub(crate) fn approximate_distance(&self, query: &RaBitQQuery) -> Result<ApproximateDistance> {
        interval::approximate_distance(self, query)
    }
}

impl fmt::Debug for RaBitQ<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RaBitQ([REDACTED])")
    }
}

/// A rough ranking value and a conservative interval around the exact value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ApproximateDistance {
    rough: f64,
    lower: f64,
    upper: f64,
}

impl ApproximateDistance {
    fn from_conservative_bounds(rough: f64, lower: f64, upper: f64) -> Result<Self> {
        interval::validate_distance(rough, lower, upper)?;
        Ok(Self {
            rough,
            lower,
            upper,
        })
    }

    /// Returns the rough ranking value.
    #[cfg(test)]
    pub(crate) const fn rough(self) -> f64 {
        self.rough
    }

    /// Returns the conservative lower endpoint.
    pub(crate) const fn lower(self) -> f64 {
        self.lower
    }

    /// Returns the conservative upper endpoint.
    pub(crate) const fn upper(self) -> f64 {
        self.upper
    }
}

/// Builds a degenerate conservative interval for tests outside this module.
#[cfg(test)]
pub(crate) fn test_approximate_distance(rough: f64) -> ApproximateDistance {
    ApproximateDistance::from_conservative_bounds(rough, rough, rough)
        .expect("a finite rough value forms a valid degenerate interval")
}
