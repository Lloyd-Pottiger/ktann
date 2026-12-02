//! Canonical Format v2 absolute contiguous `i8` RaBitQ encoding.
//!
//! Layout:
//! - bytes `0..4`: `scale` (`f32` little-endian, finite, non-negative, `+0.0` canonical)
//! - bytes `4..8`: `code_norm_squared` (`u32` little-endian, exact `sum(c_i^2)`)
//! - bytes `8..12`: `reconstruction_error_upper` (`f32` little-endian, finite, non-negative)
//! - bytes `12..12 + dimension`: contiguous two's-complement `i8` codes in `[-127, 127]`
//!
//! Raw code byte `0x80` (`i8::MIN = -128`) is rejected fail-closed on decode,
//! preserving symmetric signed magnitudes `0..=127` and overflow-free `i32`
//! dot accumulation up to [`MAX_DIMENSION`].

use bytes::Bytes;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

use super::{CodeHeader, RaBitQ};

const HEADER_BYTES: usize = 12;
const MAX_MAGNITUDE: u8 = 127;
const FORBIDDEN_CODE_BYTE: u8 = i8::MIN as u8;
/// Analytical safety multiplier covering the deterministic 8-lane `f64` SSE
/// rounding error (`<= 2053 * 2^-53 ≈ 2.28e-13` at `MAX_DIMENSION = 16,384`)
/// by more than three orders of magnitude.
const ERROR_SAFETY_MARGIN: f64 = 1.0 + 1e-9;

// Exact integer squared norm fits in both i32 and u32 up to MAX_DIMENSION = 16,384.
// Even if a corrupt payload contained -128 in every slot, 128^2 * 16,384 = 268,435,456 < u32::MAX,
// so the single-pass decode norm accumulation cannot overflow u32 before checking has_forbidden.
const _: () = assert!(127_u64 * 127 * MAX_DIMENSION as u64 <= i32::MAX as u64);
const _: () = assert!(128_u64 * 128 * MAX_DIMENSION as u64 <= u32::MAX as u64);

/// Encodes a finite vector as canonical contiguous `i8` RaBitQ codes with scale
/// and conservative reconstruction-error bounds.
pub(super) fn quantize(vector: &[f32]) -> Result<Bytes> {
    let dimension = vector.len();
    let encoded_len = encoded_len(dimension)?;

    let mut max_abs = 0.0_f32;
    for &component in vector {
        if !component.is_finite() {
            return Err(Error::invalid_argument());
        }
        max_abs = max_abs.max(component.abs());
    }
    if max_abs == 0.0 {
        return zero_code(encoded_len);
    }

    let step = f64::from(max_abs) / f64::from(MAX_MAGNITUDE);
    let mut signed_codes = allocate_codes(dimension)?;
    let mut code_norm_squared = 0_u32;
    let mut numerator = 0.0_f64;
    for &component in vector {
        let magnitude = (f64::from(component.abs()) / step)
            .round()
            .clamp(0.0, f64::from(MAX_MAGNITUDE)) as u8;
        let code = if component.is_sign_negative() {
            -(magnitude as i8)
        } else {
            magnitude as i8
        };
        signed_codes.push(code);
        numerator += f64::from(component) * f64::from(code);
        code_norm_squared = code_norm_squared
            .checked_add(u32::from(magnitude).pow(2))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    }

    if code_norm_squared == 0 {
        return zero_code(encoded_len);
    }

    let exact_scale = (numerator / f64::from(code_norm_squared)).max(0.0);
    let raw_scale = exact_scale as f32;
    if !raw_scale.is_finite() || raw_scale.is_sign_negative() {
        return Err(Error::invalid_argument());
    }
    let scale = if raw_scale == 0.0 { 0.0 } else { raw_scale };

    let reconstruction_error_upper = reconstruction_error_upper(vector, &signed_codes, scale)?;
    encode_payload(
        encoded_len,
        scale,
        code_norm_squared,
        reconstruction_error_upper,
        &signed_codes,
    )
}

/// Validates the complete contiguous `i8` RaBitQ encoding in a single
/// auto-vectorizable pass before exposing the decoded header and borrowed codes.
pub(super) fn decode(encoded: &[u8], dimension: usize) -> Result<RaBitQ<'_>> {
    let expected_len = encoded_len(dimension).map_err(|_| corrupt())?;
    if encoded.len() != expected_len {
        return Err(corrupt());
    }

    let code = from_validated_bytes(encoded, dimension);
    if !canonical_nonnegative(code.header.scale)
        || !canonical_nonnegative(code.header.reconstruction_error_upper)
    {
        return Err(corrupt());
    }

    // Validate every code byte is in [-127, 127] (rejecting -128 / 0x80) and
    // verify the exact integer squared norm in one branchless chunked pass.
    let mut has_forbidden = false;
    let mut actual_norm = 0_u32;
    let (chunks, tail) = code.codes.as_chunks::<16>();
    for chunk in chunks {
        let mut block_norm = 0_u32;
        for &byte in chunk {
            has_forbidden |= byte == FORBIDDEN_CODE_BYTE;
            let signed = i32::from(byte as i8);
            block_norm += (signed * signed) as u32;
        }
        actual_norm += block_norm;
    }
    for &byte in tail {
        has_forbidden |= byte == FORBIDDEN_CODE_BYTE;
        let signed = i32::from(byte as i8);
        actual_norm += (signed * signed) as u32;
    }

    if has_forbidden || actual_norm != code.header.code_norm_squared {
        return Err(corrupt());
    }
    if code.header.code_norm_squared == 0
        && (code.header.scale.to_bits() != 0
            || code.header.reconstruction_error_upper.to_bits() != 0)
    {
        return Err(corrupt());
    }

    Ok(code)
}

/// Reads metadata and borrows contiguous code bytes after layout validation.
pub(super) fn from_validated_bytes(encoded: &[u8], dimension: usize) -> RaBitQ<'_> {
    debug_assert_eq!(encoded.len(), HEADER_BYTES + dimension);
    RaBitQ {
        header: CodeHeader {
            scale: f32::from_bits(read_u32_le(encoded, 0)),
            code_norm_squared: read_u32_le(encoded, 4),
            reconstruction_error_upper: f32::from_bits(read_u32_le(encoded, 8)),
        },
        codes: &encoded[HEADER_BYTES..],
    }
}

impl RaBitQ<'_> {
    /// Iterates signed `i8` codes in dimension order.
    #[cfg(test)]
    pub(super) fn signed_codes(&self) -> impl ExactSizeIterator<Item = i8> + '_ {
        self.codes.iter().map(|&byte| byte as i8)
    }
}

fn zero_code(encoded_len: usize) -> Result<Bytes> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(encoded_len)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    bytes.resize(encoded_len, 0);
    Ok(Bytes::from(bytes))
}

fn allocate_codes(dimension: usize) -> Result<Vec<i8>> {
    let mut codes = Vec::new();
    codes
        .try_reserve_exact(dimension)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    Ok(codes)
}

/// Computes a conservative `f32` upper bound on `||vector - scale * codes||_2`
/// using deterministic 8-lane auto-vectorized `f64` accumulation and an
/// analytical `(1 + 1e-9)` safety factor.
///
/// Because `scale` is `f32` (24-bit significand) and `|code| <= 127` (7 bits),
/// `f64::from(scale) * f64::from(code)` is exact in `f64`. Every nonzero term
/// `difference^2` is at least `2^-298` (well inside normal `f64` range) and the
/// 8-lane sum depth is at most `2051` at `MAX_DIMENSION = 16,384`, so relative
/// `f64` rounding error is strictly below `1e-12`. Scaling by `1 + 1e-9` and
/// rounding `sqrt` upward to `f32` guarantees `stored^2 >= exact_sse` for every
/// finite `f32` vector while preserving zero error on exact reconstructions.
fn reconstruction_error_upper(vector: &[f32], codes: &[i8], scale: f32) -> Result<f32> {
    let scale = f64::from(scale);
    let mut sums = [0.0_f64; 8];
    let (v_chunks, v_tail) = vector.as_chunks::<8>();
    let (c_chunks, c_tail) = codes.as_chunks::<8>();
    let blocks = v_chunks.len().min(c_chunks.len());
    let tail = v_tail.len().min(c_tail.len());
    let (v_chunks, c_chunks) = (&v_chunks[..blocks], &c_chunks[..blocks]);
    let (v_tail, c_tail) = (&v_tail[..tail], &c_tail[..tail]);
    for blk in 0..blocks {
        let vb = &v_chunks[blk];
        let cb = &c_chunks[blk];
        for offset in 0..8 {
            let difference = f64::from(vb[offset]) - scale * f64::from(cb[offset]);
            sums[offset] += difference * difference;
        }
    }
    for offset in 0..tail {
        let difference = f64::from(v_tail[offset]) - scale * f64::from(c_tail[offset]);
        sums[offset] += difference * difference;
    }
    let squared_error =
        ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    if !squared_error.is_finite() || squared_error < 0.0 {
        return Err(Error::invalid_argument());
    }
    let squared_error_upper = squared_error * ERROR_SAFETY_MARGIN;
    ceil_sqrt_f32(squared_error_upper).ok_or_else(Error::invalid_argument)
}

fn ceil_sqrt_f32(squared_upper: f64) -> Option<f32> {
    let mut candidate = ceil_f32(squared_upper.sqrt())?;
    if f64::from(candidate) * f64::from(candidate) < squared_upper {
        candidate = f32::from_bits(candidate.to_bits().checked_add(1)?);
    }
    candidate.is_finite().then_some(candidate)
}

fn ceil_f32(value: f64) -> Option<f32> {
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    let rounded = value as f32;
    if !rounded.is_finite() {
        return None;
    }
    if f64::from(rounded) >= value {
        return Some(rounded);
    }
    let next = f32::from_bits(rounded.to_bits().checked_add(1)?);
    next.is_finite().then_some(next)
}

fn encode_payload(
    encoded_len: usize,
    scale: f32,
    code_norm_squared: u32,
    reconstruction_error_upper: f32,
    signed_codes: &[i8],
) -> Result<Bytes> {
    let mut encoded = Vec::new();
    encoded
        .try_reserve_exact(encoded_len)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    encoded.extend_from_slice(&scale.to_bits().to_le_bytes());
    encoded.extend_from_slice(&code_norm_squared.to_le_bytes());
    encoded.extend_from_slice(&reconstruction_error_upper.to_bits().to_le_bytes());
    encoded.extend(signed_codes.iter().map(|&code| code as u8));
    Ok(Bytes::from(encoded))
}

fn canonical_nonnegative(value: f32) -> bool {
    value.is_finite() && !value.is_sign_negative()
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

pub(super) fn encoded_len(dimension: usize) -> Result<usize> {
    if !(1..=MAX_DIMENSION).contains(&dimension) {
        return Err(Error::invalid_argument());
    }
    HEADER_BYTES
        .checked_add(dimension)
        .ok_or_else(Error::invalid_argument)
}

const fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
