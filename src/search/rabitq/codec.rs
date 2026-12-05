//! Canonical absolute contiguous `i8` RaBitQ encoding.
//!
//! Layout:
//! - bytes `0..4`: `scale` (`f32` little-endian, finite, non-negative, `+0.0` canonical)
//! - bytes `4..8`: `code_norm_squared` (`u32` little-endian, exact `sum(c_i^2)`)
//! - bytes `8..8 + dimension`: contiguous two's-complement `i8` codes in `[-127, 127]`
//!
//! Raw code byte `0x80` (`i8::MIN = -128`) is rejected fail-closed on decode,
//! preserving symmetric signed magnitudes `0..=127` and overflow-free `i32`
//! dot accumulation up to [`MAX_DIMENSION`].

use bytes::Bytes;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

use super::{CodeHeader, RaBitQ};

const HEADER_BYTES: usize = 8;
const MAX_MAGNITUDE: u8 = 127;
const FORBIDDEN_CODE_BYTE: u8 = i8::MIN as u8;

// Exact integer squared norm fits in both i32 and u32 up to MAX_DIMENSION = 16,384:
// 127^2 * 16,384 = 264,257,536 < i32::MAX.
const _: () = assert!(127_u64 * 127 * MAX_DIMENSION as u64 <= i32::MAX as u64);

/// Encodes a finite vector into a single buffer as canonical contiguous `i8`
/// RaBitQ codes with least-squares scale and exact integer squared norm.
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
    let mut encoded = Vec::new();
    encoded
        .try_reserve_exact(encoded_len)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    encoded.resize(HEADER_BYTES, 0);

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
        encoded.push(code as u8);
        numerator += f64::from(component) * f64::from(code);
        let mag = u32::from(magnitude);
        code_norm_squared += mag * mag;
    }

    if code_norm_squared == 0 {
        return Ok(Bytes::from(encoded));
    }

    let exact_scale = (numerator / f64::from(code_norm_squared)).max(0.0);
    let raw_scale = exact_scale as f32;
    if !raw_scale.is_finite() || raw_scale.is_sign_negative() {
        return Err(Error::invalid_argument());
    }
    let scale = if raw_scale == 0.0 { 0.0 } else { raw_scale };

    encoded[0..4].copy_from_slice(&scale.to_bits().to_le_bytes());
    encoded[4..8].copy_from_slice(&code_norm_squared.to_le_bytes());
    Ok(Bytes::from(encoded))
}

/// Validates a persistent contiguous `i8` RaBitQ payload and appends its
/// signed `i8` codes directly into `codes_out` in a single fused pass.
///
/// On corruption `codes_out` is truncated back to its original length so no
/// partial or unvalidated codes remain.
pub(super) fn decode_into(
    encoded: &[u8],
    dimension: usize,
    codes_out: &mut Vec<i8>,
) -> Result<CodeHeader> {
    let expected_len = encoded_len(dimension).map_err(|_| corrupt())?;
    if encoded.len() != expected_len {
        return Err(corrupt());
    }

    let header = CodeHeader {
        scale: f32::from_bits(read_u32_le(encoded, 0)),
        code_norm_squared: read_u32_le(encoded, 4),
    };
    if !canonical_nonnegative(header.scale) {
        return Err(corrupt());
    }
    if header.code_norm_squared == 0 && header.scale.to_bits() != 0 {
        return Err(corrupt());
    }

    let raw_codes = &encoded[HEADER_BYTES..];
    let start = codes_out.len();
    codes_out.resize(start + dimension, 0);
    let dst = &mut codes_out[start..start + dimension];

    let mut forbidden = false;
    let mut norm_acc = [0_i32; 8];
    let (src_chunks, src_tail) = raw_codes.as_chunks::<8>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<8>();
    for (src_blk, dst_blk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        for k in 0..8 {
            let byte = src_blk[k];
            forbidden |= byte == FORBIDDEN_CODE_BYTE;
            let signed = byte as i8;
            dst_blk[k] = signed;
            let widened = i32::from(signed);
            norm_acc[k] += widened * widened;
        }
    }
    let mut actual_norm = ((norm_acc[0] + norm_acc[1]) + (norm_acc[2] + norm_acc[3]))
        + ((norm_acc[4] + norm_acc[5]) + (norm_acc[6] + norm_acc[7]));
    for (&byte, dst_slot) in src_tail.iter().zip(dst_tail.iter_mut()) {
        forbidden |= byte == FORBIDDEN_CODE_BYTE;
        let signed = byte as i8;
        *dst_slot = signed;
        let widened = i32::from(signed);
        actual_norm += widened * widened;
    }

    if forbidden || actual_norm as u32 != header.code_norm_squared {
        codes_out.truncate(start);
        return Err(corrupt());
    }
    Ok(header)
}

/// Validates the complete contiguous `i8` RaBitQ encoding using flat
/// SIMD-friendly scans before exposing the decoded header and borrowed codes.
pub(super) fn decode(encoded: &[u8], dimension: usize) -> Result<RaBitQ<'_>> {
    let expected_len = encoded_len(dimension).map_err(|_| corrupt())?;
    if encoded.len() != expected_len {
        return Err(corrupt());
    }

    let code = from_validated_bytes(encoded, dimension);
    if !canonical_nonnegative(code.header.scale) {
        return Err(corrupt());
    }

    // Reject -128 (0x80) via flat `memchr`-lowered scan, then verify the exact
    // squared norm with a flat signed `i32` sum (auto-vectorizes to NEON `sdot.4s`
    // and avoids outer-loop vectorization into strided scalar gathers).
    if code.codes.contains(&FORBIDDEN_CODE_BYTE) {
        return Err(corrupt());
    }
    let actual_norm: i32 = code
        .codes
        .iter()
        .map(|&byte| {
            let signed = i32::from(byte as i8);
            signed * signed
        })
        .sum();
    if actual_norm as u32 != code.header.code_norm_squared {
        return Err(corrupt());
    }
    if code.header.code_norm_squared == 0 && code.header.scale.to_bits() != 0 {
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
