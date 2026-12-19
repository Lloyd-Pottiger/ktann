//! Canonical absolute `i8` and 4-bit (`u4`) centroid codes for routing
//! centroids (`ChildEntry`) and leaf encoding centers (`LeafCenter`).
//!
//! Two wire formats exist, selected deterministically by `(dimension, parent_level)`:
//! - **`I8`** (`LeafCenter`, `D <= 256` Child Entries, and `level >= 3` Child
//!   Entries): `8 + D` bytes — little-endian `scale: f32` (finite, non-negative,
//!   `+0.0` canonical), `code_norm_squared: u32`, followed by `D` signed `i8`
//!   codes in `[-127, 127]` (`-128` / `0x80` rejected fail-closed).
//! - **`U4`** (`level == 2` Child Entries when `D > 256`): `8 + ceil(D / 2)`
//!   bytes — little-endian `scale: f32`, `code_norm_squared: u32`, followed by
//!   `D` unsigned 4-bit nibbles `u_i ∈ 0..=15` mapping to 16 symmetric odd
//!   levels `g_i = 2 u_i - 15 ∈ {-15, -13, ..., -1, +1, ..., +15}`, packed in
//!   SIMD-native block-128 / 64 / 32 / sequential-pair layout with zero upper
//!   padding nibble when `D` is odd. The all-zero vector stores
//!   `scale = 0.0`, `code_norm_squared = 0`, and all-zero packed bytes.

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

use super::sign::TWO_BIT_MAX_DIMENSION;

/// Minimum vector dimension whose level-2 `ChildEntry` routing centroids use
/// compact 4-bit (`U4`) quantization (`D > 256`, matching `LeafEntry`'s 1-bit
/// vs 2-bit dimension boundary).
pub(crate) const FOUR_BIT_CENTROID_MIN_DIMENSION: usize = TWO_BIT_MAX_DIMENSION + 1;

/// Persistent encoding format of one routing centroid code.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CentroidFormat {
    /// Absolute signed `i8` codes (`[-127, 127]`, `8 + D` bytes).
    I8,
    /// Optimal-clipped 16-level symmetric odd 4-bit codes (`g_i = 2 u_i - 15`,
    /// `8 + ceil(D / 2)` bytes).
    U4,
}

impl CentroidFormat {
    /// Selects the canonical `ChildEntry` centroid format for `dimension`
    /// under a parent internal partition at `parent_level`.
    ///
    /// Level-2 internal partitions (`parent_level == 2`, whose children are
    /// leaves) hold ~99.97% of internal routing entries at 10B scale and use
    /// compact 4-bit codes when `dimension > 256`; upper internal levels
    /// (`parent_level >= 3`) and low dimensions (`dimension <= 256`) retain
    /// `I8` to eliminate multi-level error compounding and low-D variance.
    #[inline]
    #[must_use]
    pub(crate) const fn for_child_level(dimension: usize, parent_level: u32) -> Self {
        if parent_level == 2 && dimension >= FOUR_BIT_CENTROID_MIN_DIMENSION {
            Self::U4
        } else {
            Self::I8
        }
    }

    /// Returns whether this format is legal for any `ChildEntry` at `dimension`.
    #[inline]
    #[must_use]
    pub(crate) const fn is_valid_for_dimension(self, dimension: usize) -> bool {
        match self {
            Self::I8 => true,
            Self::U4 => dimension >= FOUR_BIT_CENTROID_MIN_DIMENSION,
        }
    }

    /// Returns the packed code payload byte length (excluding the 8-byte header).
    #[inline]
    pub(crate) const fn code_bytes(self, dimension: usize) -> usize {
        match self {
            Self::I8 => dimension,
            Self::U4 => dimension.div_ceil(2),
        }
    }

    /// Returns the full canonical wire byte length (`8 + code_bytes`) for `dimension`.
    pub(crate) fn encoded_len(self, dimension: usize) -> Result<usize> {
        if !(1..=MAX_DIMENSION).contains(&dimension) {
            return Err(Error::invalid_argument());
        }
        HEADER_BYTES
            .checked_add(self.code_bytes(dimension))
            .ok_or_else(Error::invalid_argument)
    }
}

/// Numeric header of one centroid code (`I8` or `U4`).
#[derive(Clone, Copy, Debug)]
pub(super) struct CodeHeader {
    pub(super) scale: f32,
    pub(super) code_norm_squared: u32,
}

const HEADER_BYTES: usize = 8;
const MAX_I8_MAGNITUDE: u8 = 127;
const FORBIDDEN_I8_BYTE: u8 = i8::MIN as u8;
/// Largest `f64` strictly below `0.5` (`0.5 - 2^-54`).
///
/// For every finite `x >= 0.0` in `[0.0, 127.0 + 1e-12]`,
/// `((x + HALF_DOWN) as u8).min(127)` is bit-identical to
/// `x.round().clamp(0.0, 127.0) as u8` without calling `libm::round`.
pub(super) const HALF_DOWN: f64 = f64::from_bits(0x3fdf_ffff_ffff_ffff);

/// Squared odd-level values `(2 * u - 15)^2` indexed by `u ∈ 0..=15`.
const U4_ODD_SQUARED: [u32; 16] = [
    225, 169, 121, 81, 49, 25, 9, 1, 1, 9, 25, 49, 81, 121, 169, 225,
];

/// Number of deterministic RMS clipping multipliers evaluated during `U4`
/// quantization (spanning `[1.80, 3.60]` in steps of `0.12`, plus unclipped
/// `max_abs / 7.5`).
const U4_CLIP_GRID_STEPS: usize = 16;
const U4_CLIP_ALPHA_START: f64 = 1.80;
const U4_CLIP_ALPHA_STEP: f64 = 0.12;

// Exact integer squared norms fit in both i32 and u32 up to MAX_DIMENSION = 16,384:
// - I8: 127^2 * 16,384 = 264,257,536 < i32::MAX.
// - U4: 15^2 * 16,384 = 3,686,400 < i32::MAX, and 2 * 15 * 127 * 16,384 < i32::MAX.
const _: () = assert!(127_u64 * 127 * MAX_DIMENSION as u64 <= i32::MAX as u64);
const _: () = assert!(15_u64 * 15 * MAX_DIMENSION as u64 <= i32::MAX as u64);
const _: () = assert!(2_u64 * 15 * 127 * MAX_DIMENSION as u64 <= i32::MAX as u64);
// For every D >= FOUR_BIT_CENTROID_MIN_DIMENSION, I8 and U4 encoded lengths are
// strictly distinct (`D > ceil(D / 2)`), so ChildEntry payloads are unambiguous.
const _: () =
    assert!(FOUR_BIT_CENTROID_MIN_DIMENSION > FOUR_BIT_CENTROID_MIN_DIMENSION.div_ceil(2));

/// Validates every component of `vector` is finite and returns its maximum
/// absolute magnitude.
fn validate_finite_max_abs(vector: &[f32]) -> Result<f32> {
    let mut max_abs = 0.0_f32;
    for &component in vector {
        if !component.is_finite() {
            return Err(Error::invalid_argument());
        }
        max_abs = max_abs.max(component.abs());
    }
    Ok(max_abs)
}

/// Core `i8` quantization into pre-allocated `codes_out` after dimension and
/// finiteness have already been validated.
fn quantize_i8_validated(
    vector: &[f32],
    max_abs: f32,
    codes_out: &mut [i8],
) -> Result<(CodeHeader, i32)> {
    debug_assert_eq!(vector.len(), codes_out.len());
    let zero = CodeHeader {
        scale: 0.0,
        code_norm_squared: 0,
    };
    if max_abs == 0.0 {
        codes_out.fill(0);
        return Ok((zero, 0));
    }

    let step = f64::from(max_abs) / f64::from(MAX_I8_MAGNITUDE);
    let mut code_norm_squared = 0_u32;
    let mut numerator = 0.0_f64;
    let mut code_sum = 0_i32;
    for (&component, slot) in vector.iter().zip(codes_out.iter_mut()) {
        let magnitude =
            ((f64::from(component.abs()) / step + HALF_DOWN) as u8).min(MAX_I8_MAGNITUDE);
        let code = if component.is_sign_negative() {
            -(magnitude as i8)
        } else {
            magnitude as i8
        };
        *slot = code;
        code_sum += i32::from(code);
        numerator += f64::from(component) * f64::from(code);
        let mag = u32::from(magnitude);
        code_norm_squared += mag * mag;
    }

    if code_norm_squared == 0 {
        return Ok((zero, 0));
    }

    let exact_scale = (numerator / f64::from(code_norm_squared)).max(0.0);
    let raw_scale = exact_scale as f32;
    if !raw_scale.is_finite() || raw_scale.is_sign_negative() {
        return Err(Error::invalid_argument());
    }
    let scale = if raw_scale == 0.0 { 0.0 } else { raw_scale };
    Ok((
        CodeHeader {
            scale,
            code_norm_squared,
        },
        code_sum,
    ))
}

/// Quantizes a finite vector directly into caller-owned `codes_out`
/// (`codes_out.len() == vector.len()`) without allocating, returning its
/// canonical header and exact `sum(code_i)`.
pub(super) fn quantize_i8_into(vector: &[f32], codes_out: &mut [i8]) -> Result<(CodeHeader, i32)> {
    CentroidFormat::I8.encoded_len(vector.len())?;
    if codes_out.len() != vector.len() {
        return Err(Error::invalid_argument());
    }
    let max_abs = validate_finite_max_abs(vector)?;
    quantize_i8_validated(vector, max_abs, codes_out)
}

/// Quantizes a finite vector into canonical contiguous `i8` codes with
/// least-squares scale, exact integer squared norm, and exact `sum(code_i)`,
/// validating finiteness before allocating.
pub(super) fn quantize_i8_with_sum(vector: &[f32]) -> Result<(CodeHeader, Box<[i8]>, i32)> {
    CentroidFormat::I8.encoded_len(vector.len())?;
    let max_abs = validate_finite_max_abs(vector)?;
    let mut codes = Vec::new();
    codes
        .try_reserve_exact(vector.len())
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    codes.resize(vector.len(), 0);
    let (header, code_sum) = quantize_i8_validated(vector, max_abs, &mut codes)?;
    Ok((header, codes.into_boxed_slice(), code_sum))
}

/// Quantizes a finite vector into canonical contiguous `i8` codes with
/// least-squares scale and exact integer squared norm.
pub(super) fn quantize_i8(vector: &[f32]) -> Result<(CodeHeader, Box<[i8]>)> {
    let (header, codes, _) = quantize_i8_with_sum(vector)?;
    Ok((header, codes))
}

/// Validates a persistent contiguous `i8` payload and appends its signed `i8`
/// codes directly into `codes_out`, leaving `codes_out` untouched on error.
pub(super) fn decode_i8_into(
    encoded: &[u8],
    dimension: usize,
    codes_out: &mut Vec<i8>,
) -> Result<CodeHeader> {
    let header = validate_i8(encoded, dimension)?;
    let codes = &encoded[HEADER_BYTES..];
    codes_out
        .try_reserve(codes.len())
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    codes_out.extend(codes.iter().map(|&byte| byte as i8));
    Ok(header)
}

/// Validates a persistent contiguous `i8` payload and returns its header.
pub(super) fn validate_i8(encoded: &[u8], dimension: usize) -> Result<CodeHeader> {
    let expected_len = CentroidFormat::I8
        .encoded_len(dimension)
        .map_err(|_| corrupt())?;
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

    let codes = &encoded[HEADER_BYTES..];
    // Reject -128 (0x80) via flat `memchr`-lowered scan, then verify the exact
    // squared norm with a flat signed `i32` sum (auto-vectorizes to NEON `sdot.4s`
    // and avoids outer-loop vectorization into strided scalar gathers).
    if codes.contains(&FORBIDDEN_I8_BYTE) {
        return Err(corrupt());
    }
    let actual_norm: i32 = codes
        .iter()
        .map(|&byte| {
            let signed = i32::from(byte as i8);
            signed * signed
        })
        .sum();
    if actual_norm as u32 != header.code_norm_squared {
        return Err(corrupt());
    }

    Ok(header)
}

/// Quantizes a finite vector into optimal-clipped 16-level symmetric odd 4-bit
/// codes (`g_i = 2 u_i - 15`, `u_i ∈ 0..=15`) packed in canonical SIMD-native
/// block-128 / 64 / 32 / sequential-pair layout.
///
/// Deterministic across x86 and ARM: evaluates 17 fixed `f64` candidate
/// clipping steps (16 RMS multipliers in `[1.80, 3.60]` plus unclipped
/// `max_abs / 7.5`) in strict coordinate order, picks the step maximizing
/// `<v, g>^2 / ||g||^2`, and fits the least-squares scale `max(0, <v, g> / ||g||^2)`.
pub(super) fn quantize_u4(vector: &[f32]) -> Result<(CodeHeader, Box<[u8]>)> {
    let dim = vector.len();
    CentroidFormat::U4.encoded_len(dim)?;
    let row_bytes = CentroidFormat::U4.code_bytes(dim);

    let mut max_abs = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    for &component in vector {
        if !component.is_finite() {
            return Err(Error::invalid_argument());
        }
        max_abs = max_abs.max(component.abs());
        let x = f64::from(component);
        sum_sq += x * x;
    }

    let mut packed = Vec::new();
    packed
        .try_reserve_exact(row_bytes)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    let zero = CodeHeader {
        scale: 0.0,
        code_norm_squared: 0,
    };
    if max_abs == 0.0 {
        packed.resize(row_bytes, 0);
        return Ok((zero, packed.into_boxed_slice()));
    }

    let rms = (sum_sq / (dim as f64)).sqrt();
    let mut best_step = 0.0_f64;
    let mut best_obj_sq = -1.0_f64;
    let mut best_dot = 0.0_f64;
    let mut best_norm_sq = 0_u32;

    for idx in 0..=U4_CLIP_GRID_STEPS {
        let step = if idx < U4_CLIP_GRID_STEPS {
            rms * (U4_CLIP_ALPHA_START + U4_CLIP_ALPHA_STEP * (idx as f64)) / 7.5
        } else {
            f64::from(max_abs) / 7.5
        };
        if !(step > 0.0 && step.is_finite()) {
            continue;
        }
        let mut dot = 0.0_f64;
        let mut norm_sq = 0_u32;
        for &component in vector {
            let u = quantize_u4_nibble(component, step);
            let g = 2 * i32::from(u) - 15;
            dot += f64::from(component) * f64::from(g);
            norm_sq += U4_ODD_SQUARED[usize::from(u)];
        }
        if dot > 0.0 && norm_sq > 0 {
            let obj_sq = (dot * dot) / f64::from(norm_sq);
            if obj_sq > best_obj_sq {
                best_obj_sq = obj_sq;
                best_step = step;
                best_dot = dot;
                best_norm_sq = norm_sq;
            }
        }
    }

    if best_step <= 0.0 || !best_step.is_finite() {
        packed.resize(row_bytes, 0);
        return Ok((zero, packed.into_boxed_slice()));
    }

    let exact_scale = (best_dot / f64::from(best_norm_sq)).max(0.0);
    let raw_scale = exact_scale as f32;
    if !raw_scale.is_finite() || raw_scale.is_sign_negative() {
        return Err(Error::invalid_argument());
    }
    if raw_scale == 0.0 {
        packed.resize(row_bytes, 0);
        return Ok((zero, packed.into_boxed_slice()));
    }

    pack_u4_quantized(vector, best_step, &mut packed);
    debug_assert_eq!(packed.len(), row_bytes);
    Ok((
        CodeHeader {
            scale: raw_scale,
            code_norm_squared: best_norm_sq,
        },
        packed.into_boxed_slice(),
    ))
}

#[inline]
fn quantize_u4_nibble(component: f32, step: f64) -> u8 {
    ((f64::from(component) / step) + 8.0)
        .floor()
        .clamp(0.0, 15.0) as u8
}

/// Quantizes `vector` at `step` and packs nibbles `u_i ∈ 0..=15` directly into
/// canonical SIMD-native block-128 / 64 / 32 / sequential-pair bytes
/// (`dim.div_ceil(2)` bytes total, zero upper padding nibble on odd `dim`).
fn pack_u4_quantized(vector: &[f32], step: f64, out: &mut Vec<u8>) {
    let dim = vector.len();
    let mut d = 0_usize;
    while d + 128 <= dim {
        for j in 0..64 {
            let lo = quantize_u4_nibble(vector[d + j], step);
            let hi = quantize_u4_nibble(vector[d + 64 + j], step);
            out.push(lo | (hi << 4));
        }
        d += 128;
    }
    if d + 64 <= dim {
        for j in 0..32 {
            let lo = quantize_u4_nibble(vector[d + j], step);
            let hi = quantize_u4_nibble(vector[d + 32 + j], step);
            out.push(lo | (hi << 4));
        }
        d += 64;
    }
    if d + 32 <= dim {
        for j in 0..16 {
            let lo = quantize_u4_nibble(vector[d + j], step);
            let hi = quantize_u4_nibble(vector[d + 16 + j], step);
            out.push(lo | (hi << 4));
        }
        d += 32;
    }
    while d + 2 <= dim {
        let lo = quantize_u4_nibble(vector[d], step);
        let hi = quantize_u4_nibble(vector[d + 1], step);
        out.push(lo | (hi << 4));
        d += 2;
    }
    if d < dim {
        out.push(quantize_u4_nibble(vector[d], step));
    }
}

/// Unpacks one nibble `u_i ∈ 0..=15` at logical coordinate `i < dimension` from
/// canonical block-128 / 64 / 32 / sequential-pair packed bytes.
#[cfg(test)]
#[inline]
pub(super) fn unpack_u4_nibble(packed: &[u8], dimension: usize, i: usize) -> u8 {
    debug_assert!(i < dimension);
    let full_128 = (dimension / 128) * 128;
    if i < full_128 {
        let block = i / 128;
        let rem = i % 128;
        let byte = packed[block * 64 + (rem & 63)];
        return if rem < 64 { byte & 0x0f } else { byte >> 4 };
    }
    let mut d = full_128;
    let mut b = (full_128 / 128) * 64;
    if d + 64 <= dimension {
        if i < d + 64 {
            let rem = i - d;
            let byte = packed[b + (rem & 31)];
            return if rem < 32 { byte & 0x0f } else { byte >> 4 };
        }
        d += 64;
        b += 32;
    }
    if d + 32 <= dimension {
        if i < d + 32 {
            let rem = i - d;
            let byte = packed[b + (rem & 15)];
            return if rem < 16 { byte & 0x0f } else { byte >> 4 };
        }
        d += 32;
        b += 16;
    }
    let rem = i - d;
    let byte = packed[b + (rem / 2)];
    if rem & 1 == 0 { byte & 0x0f } else { byte >> 4 }
}

/// Unpacks a nonzero canonical `U4` centroid code's symmetric odd levels
/// `g_i = 2 * u_i - 15 ∈ {-15, -13, ..., +15}` into `out` in logical coordinate
/// order `0..out.len()`, returning the exact `sum(g_i)`.
pub(super) fn unpack_u4_to_i8(packed: &[u8], out: &mut [i8]) -> i32 {
    let dimension = out.len();
    let mut sum = 0_i32;
    let mut d = 0_usize;
    let mut b = 0_usize;
    while d + 128 <= dimension {
        for j in 0..64 {
            let byte = packed[b + j];
            let lo = 2 * i32::from(byte & 0x0f) - 15;
            let hi = 2 * i32::from(byte >> 4) - 15;
            out[d + j] = lo as i8;
            out[d + 64 + j] = hi as i8;
            sum += lo + hi;
        }
        d += 128;
        b += 64;
    }
    if d + 64 <= dimension {
        for j in 0..32 {
            let byte = packed[b + j];
            let lo = 2 * i32::from(byte & 0x0f) - 15;
            let hi = 2 * i32::from(byte >> 4) - 15;
            out[d + j] = lo as i8;
            out[d + 32 + j] = hi as i8;
            sum += lo + hi;
        }
        d += 64;
        b += 32;
    }
    if d + 32 <= dimension {
        for j in 0..16 {
            let byte = packed[b + j];
            let lo = 2 * i32::from(byte & 0x0f) - 15;
            let hi = 2 * i32::from(byte >> 4) - 15;
            out[d + j] = lo as i8;
            out[d + 16 + j] = hi as i8;
            sum += lo + hi;
        }
        d += 32;
        b += 16;
    }
    while d + 2 <= dimension {
        let byte = packed[b];
        let lo = 2 * i32::from(byte & 0x0f) - 15;
        let hi = 2 * i32::from(byte >> 4) - 15;
        out[d] = lo as i8;
        out[d + 1] = hi as i8;
        sum += lo + hi;
        d += 2;
        b += 1;
    }
    if d < dimension {
        let lo = 2 * i32::from(packed[b] & 0x0f) - 15;
        out[d] = lo as i8;
        sum += lo;
    }
    sum
}

/// Appends the `dimension` dequantized `f32` components of a canonical `U4`
/// centroid code to `out` in logical coordinate order `0..dimension`.
pub(super) fn dequantize_u4_into(
    scale: f32,
    code_norm_squared: u32,
    packed: &[u8],
    dimension: usize,
    out: &mut Vec<f32>,
) {
    let base = out.len();
    out.resize(base + dimension, 0.0_f32);
    if code_norm_squared == 0 {
        return;
    }
    let dst = &mut out[base..base + dimension];
    let scale = f64::from(scale);
    let mut lut = [0.0_f32; 16];
    for (u, slot) in lut.iter_mut().enumerate() {
        *slot = (scale * f64::from(2 * (u as i32) - 15)) as f32;
    }

    let mut d = 0_usize;
    let mut b = 0_usize;
    while d + 128 <= dimension {
        for j in 0..64 {
            let byte = packed[b + j];
            dst[d + j] = lut[usize::from(byte & 0x0f)];
            dst[d + 64 + j] = lut[usize::from(byte >> 4)];
        }
        d += 128;
        b += 64;
    }
    if d + 64 <= dimension {
        for j in 0..32 {
            let byte = packed[b + j];
            dst[d + j] = lut[usize::from(byte & 0x0f)];
            dst[d + 32 + j] = lut[usize::from(byte >> 4)];
        }
        d += 64;
        b += 32;
    }
    if d + 32 <= dimension {
        for j in 0..16 {
            let byte = packed[b + j];
            dst[d + j] = lut[usize::from(byte & 0x0f)];
            dst[d + 16 + j] = lut[usize::from(byte >> 4)];
        }
        d += 32;
        b += 16;
    }
    while d + 2 <= dimension {
        let byte = packed[b];
        dst[d] = lut[usize::from(byte & 0x0f)];
        dst[d + 1] = lut[usize::from(byte >> 4)];
        d += 2;
        b += 1;
    }
    if d < dimension {
        dst[d] = lut[usize::from(packed[b] & 0x0f)];
    }
}

/// Validates a persistent `U4` centroid payload and appends its canonical
/// packed nibble bytes directly into `packed_out`, leaving `packed_out`
/// untouched on error.
pub(super) fn decode_u4_into(
    encoded: &[u8],
    dimension: usize,
    packed_out: &mut Vec<u8>,
) -> Result<CodeHeader> {
    let header = validate_u4(encoded, dimension)?;
    let packed = &encoded[HEADER_BYTES..];
    packed_out
        .try_reserve(packed.len())
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    packed_out.extend_from_slice(packed);
    Ok(header)
}

/// Validates a persistent canonical `U4` centroid payload and returns its header.
pub(super) fn validate_u4(encoded: &[u8], dimension: usize) -> Result<CodeHeader> {
    let expected_len = CentroidFormat::U4
        .encoded_len(dimension)
        .map_err(|_| corrupt())?;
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

    let packed = &encoded[HEADER_BYTES..];
    if header.code_norm_squared == 0 {
        if header.scale.to_bits() != 0 || packed.iter().any(|&b| b != 0) {
            return Err(corrupt());
        }
        return Ok(header);
    }
    if header.scale.to_bits() == 0 {
        return Err(corrupt());
    }

    let full_bytes = dimension / 2;
    let mut actual_norm = 0_u32;
    for &byte in &packed[..full_bytes] {
        actual_norm += U4_ODD_SQUARED[usize::from(byte & 0x0f)];
        actual_norm += U4_ODD_SQUARED[usize::from(byte >> 4)];
    }
    if dimension & 1 == 1 {
        let last = packed[full_bytes];
        if last >> 4 != 0 {
            return Err(corrupt());
        }
        actual_norm += U4_ODD_SQUARED[usize::from(last & 0x0f)];
    }
    if actual_norm != header.code_norm_squared {
        return Err(corrupt());
    }
    Ok(header)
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

const fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
