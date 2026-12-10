//! Center-relative 1-bit RaBitQ codes: the persistent Leaf Entry code.
//!
//! Every Leaf Entry of one leaf is encoded against that leaf's immutable
//! encoding center `ĉ` (an `i8` RaBitQ code of a nearby point, stored once per
//! leaf). For the preprocessed rotated vector `x` and residual `r = x - ĉ`,
//! the code keeps the sign bits `b_i = [r_i >= 0]` plus five `f32` factors, so
//! a 768-dimensional entry costs 116 bytes instead of a full `i8` code.
//!
//! For a query `q` (and its `i8` quantization `q̂ = s * a`), the RaBitQ
//! estimator (Gao & Long, SIGMOD 2024) gives
//! `<q, x> = <q, ĉ> + <ĉ, r> + <q - ĉ, r>`, estimating the last term by
//! `alpha * (<q̂, 2b - 1> - <ĉ, 2b - 1>)` with `alpha = ||r||^2 / sum(|r_i|)`.
//! With `f = sum(|r_i|) / (sqrt(D) * ||r||)`, its error is at most
//! `eps * ||q - ĉ|| * ||r|| * sqrt(1 - f^2) / (f * sqrt(D - 1))` with high
//! probability, and replacing `q` by `q̂` adds at most `||q - q̂|| * ||r||`.
//! Search turns these into optimistic and pessimistic distances.
//!
//! Layout (`SIGN_FACTOR_BYTES + 8 * ceil(D / 64)` bytes, little-endian):
//! `center_residual = <ĉ, r>`, `residual_norm = ||r||`, `alpha`,
//! `center_signs = <ĉ, 2b - 1>`, `error_unit = ||r|| sqrt(1 - f^2) / (f
//! sqrt(D - 1))` as `f32`, then the sign words (bit `i` of word `w` is
//! dimension `64 w + i`; padding bits are zero). The estimate is exact
//! (`error_unit = 0`) when `r = 0` or every `|r_i|` is equal (`f >= 1`,
//! including `D = 1`). An entry whose factors lose `f32` precision stores
//! zeros and `error_unit = +inf`, so search always scores it exactly.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

/// Bytes of the five `f32` factors preceding the sign words.
pub(crate) const SIGN_FACTOR_BYTES: usize = 20;

/// Decoded per-entry factors of one sign code.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SignFactors {
    /// `<ĉ, r>`.
    pub(crate) center_residual: f32,
    /// `||r||`.
    pub(crate) residual_norm: f32,
    /// `||r||^2 / sum(|r_i|)`; zero for unscreenable entries.
    pub(crate) alpha: f32,
    /// `<ĉ, 2b - 1>`; zero for unscreenable entries.
    pub(crate) center_signs: f32,
    /// Estimator error per unit `||q - ĉ||` before `eps`; `+inf` when the
    /// entry must always be scored exactly.
    pub(crate) error_unit: f32,
}

/// A leaf's dequantized encoding center `ĉ_i = scale * code_i`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CenterView<'a> {
    pub(crate) scale: f32,
    pub(crate) codes: &'a [i8],
}

impl CenterView<'_> {
    /// Component `i` of `ĉ` in `f64`, exactly as encoding and search use it.
    #[inline]
    pub(crate) fn component(&self, i: usize) -> f64 {
        f64::from(self.scale) * f64::from(self.codes[i])
    }
}

/// Returns the encoded sign-code length for `dimension`.
pub(crate) fn encoded_len(dimension: usize) -> Result<usize> {
    if !(1..=MAX_DIMENSION).contains(&dimension) {
        return Err(Error::invalid_argument());
    }
    Ok(SIGN_FACTOR_BYTES + 8 * dimension.div_ceil(64))
}

/// Encodes a finite preprocessed rotated `vector` against `center`.
pub(crate) fn encode(vector: &[f32], center: CenterView<'_>) -> Result<Bytes> {
    let dimension = vector.len();
    let len = encoded_len(dimension)?;
    if center.codes.len() != dimension || vector.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid_argument());
    }
    let words = dimension.div_ceil(64);
    let mut bits = vec![0_u64; words];
    let (mut abs_sum, mut norm_sq, mut center_residual, mut center_signs) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &component) in vector.iter().enumerate() {
        let c = center.component(i);
        let r = f64::from(component) - c;
        abs_sum += r.abs();
        norm_sq += r * r;
        center_residual += c * r;
        if r.is_sign_negative() {
            center_signs -= c;
        } else {
            bits[i / 64] |= 1 << (i % 64);
            center_signs += c;
        }
    }
    let norm = norm_sq.sqrt();
    // The estimator is exact (up to query quantization) when `r = 0` or when
    // every `|r_i|` is equal (`f >= 1`, always so at `D = 1`): then
    // `r = alpha * (2b - 1)` and the error term vanishes.
    let exact = if norm_sq == 0.0 {
        [center_residual, 0.0, 0.0, 0.0, 0.0]
    } else {
        let f = abs_sum / (norm * (dimension as f64).sqrt());
        let error_unit = if dimension == 1 || f >= 1.0 {
            0.0
        } else {
            norm * (1.0 - f * f).sqrt() / (f * ((dimension - 1) as f64).sqrt())
        };
        [
            center_residual,
            norm,
            norm_sq / abs_sum,
            center_signs,
            error_unit,
        ]
    };
    let stored = exact.map(|value| canonical(value as f32));
    // Bounds assume every factor kept `f32` relative precision. A factor that
    // overflowed, or underflowed into the subnormal range or to zero from a
    // nonzero value, makes the entry unscreenable: search then always scores
    // it exactly, so its remaining factors are stored as zero.
    let faithful = exact
        .iter()
        .zip(stored)
        .all(|(&value, rounded)| rounded.is_normal() || (value == 0.0 && rounded == 0.0));
    let factors = if faithful {
        SignFactors {
            center_residual: stored[0],
            residual_norm: stored[1],
            alpha: stored[2],
            center_signs: stored[3],
            error_unit: stored[4],
        }
    } else {
        SignFactors {
            error_unit: f32::INFINITY,
            ..SignFactors::default()
        }
    };

    let mut encoded = Vec::new();
    encoded
        .try_reserve_exact(len)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    for factor in [
        factors.center_residual,
        factors.residual_norm,
        factors.alpha,
        factors.center_signs,
        factors.error_unit,
    ] {
        encoded.extend_from_slice(&factor.to_le_bytes());
    }
    for word in bits {
        encoded.extend_from_slice(&word.to_le_bytes());
    }
    Ok(Bytes::from(encoded))
}

/// Validates a persistent sign code and returns its factors.
///
/// Rejects wrong lengths, NaN, `-0.0`, negative norms or `alpha`, infinite
/// factors other than an unscreenable `error_unit`, inconsistent unscreenable
/// markers, and nonzero padding bits as `Corruption`.
pub(crate) fn validate(encoded: &[u8], dimension: usize) -> Result<SignFactors> {
    let expected = encoded_len(dimension).map_err(|_| corrupt())?;
    if encoded.len() != expected {
        return Err(corrupt());
    }
    let factor = |index: usize| {
        let start = index * 4;
        f32::from_le_bytes([
            encoded[start],
            encoded[start + 1],
            encoded[start + 2],
            encoded[start + 3],
        ])
    };
    let factors = SignFactors {
        center_residual: factor(0),
        residual_norm: factor(1),
        alpha: factor(2),
        center_signs: factor(3),
        error_unit: factor(4),
    };
    if !canonical_factors(factors) {
        return Err(corrupt());
    }
    let tail = dimension % 64;
    if tail != 0 {
        let last = &encoded[expected - 8..];
        let word = u64::from_le_bytes(last.try_into().map_err(|_| corrupt())?);
        if word >> tail != 0 {
            return Err(corrupt());
        }
    }
    Ok(factors)
}

/// Validates `encoded`, then appends its sign words to `bits_out` and returns
/// its factors. `bits_out` is untouched on corruption.
pub(crate) fn decode_into(
    encoded: &[u8],
    dimension: usize,
    bits_out: &mut Vec<u64>,
) -> Result<SignFactors> {
    let factors = validate(encoded, dimension)?;
    let words = &encoded[SIGN_FACTOR_BYTES..];
    bits_out
        .try_reserve(words.len() / 8)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    bits_out.extend(
        words
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&bytes| u64::from_le_bytes(bytes)),
    );
    Ok(factors)
}

/// Whether decoded factors are in a state [`encode`] produces: no NaN, `-0.0`,
/// or subnormal values; finite factors except an unscreenable `error_unit`;
/// an unscreenable entry with every other factor zero; a zero residual with
/// zero `alpha`, `center_signs`, `center_residual`, and error; and a nonzero
/// residual with positive `alpha`.
fn canonical_factors(factors: SignFactors) -> bool {
    let all = [
        factors.center_residual,
        factors.residual_norm,
        factors.alpha,
        factors.center_signs,
        factors.error_unit,
    ];
    if all
        .iter()
        .any(|v| v.is_nan() || v.is_subnormal() || v.to_bits() == (-0.0_f32).to_bits())
        || all[..4].iter().any(|v| !v.is_finite())
        || factors.residual_norm < 0.0
        || factors.alpha < 0.0
        || factors.error_unit < 0.0
    {
        return false;
    }
    if factors.error_unit.is_infinite() {
        return all[..4].iter().all(|&v| v == 0.0);
    }
    if factors.residual_norm == 0.0 {
        return factors.alpha == 0.0
            && factors.center_signs == 0.0
            && factors.center_residual == 0.0
            && factors.error_unit == 0.0;
    }
    factors.alpha > 0.0
}

/// Maps `-0.0` to `+0.0` so every encoded zero is canonical.
fn canonical(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

const fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
