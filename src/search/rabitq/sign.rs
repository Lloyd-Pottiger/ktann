//! Center-relative dimension-adaptive 1/2-bit RaBitQ codes: the persistent Leaf
//! Entry code.
//!
//! Every Leaf Entry of one leaf is encoded against that leaf's immutable
//! encoding center `ĉ` (an `i8` RaBitQ code of a nearby point, stored once per
//! leaf). For the preprocessed rotated vector `x` and residual `r = x - ĉ`,
//! the code keeps `B` bit-planes per coordinate (`B = 2` for `D <= 256`,
//! `B = 1` for `D > 256`) plus five `f32` factors:
//!
//! - **High dimensions (`D > 256`, `B = 1`)**: 1-bit sign codes `c_i ∈ {0, 1}`
//!   mapping to symmetric levels `g_i = 2 c_i - 1 ∈ {-1, +1}` (116 bytes at
//!   `D = 768`).
//! - **Low dimensions (`D <= 256`, `B = 2`)**: Extended RaBitQ 2-bit codes
//!   `c_i ∈ {0, 1, 2, 3}` mapping to symmetric odd levels
//!   `g_i = 2 c_i - 3 ∈ {-3, -1, +1, +3}` (52 bytes at `D = 128`). Each
//!   vector's magnitude assignment `|g_i| ∈ {1, 3}` is chosen via an exact
//!   deterministic `O(D log D)` sweep maximizing `<r, g> / ||g||`, cutting the
//!   `1 / sqrt(D - 1)` statistical error more than twofold where 1-bit bounds
//!   otherwise amplify random `VectorRecord` reads.
//!
//! A coordinate with `r_i = 0` takes a positive level whatever the sign of zero
//! (`B = 2` stores zero planes when all of `r` is zero), so vectors that compare
//! equal encode to equal bytes. Rotation and raw caller input carry zeros of both
//! signs, while persisted records and spilled rows store only `+0.0`.
//!
//! For a query `q` (and its `i8` quantization `q̂ = s * a`), the RaBitQ
//! estimator (Gao & Long, SIGMOD 2024/2025) gives
//! `<q, x> = <q, ĉ> + <ĉ, r> + <q - ĉ, r>`, estimating the last term by
//! `alpha * (<q̂, g> - <ĉ, g>)` with `alpha = ||r||^2 / <r, g>`.
//! With `f = <r, g> / (||r|| * ||g||)`, its error is at most
//! `eps * ||q - ĉ|| * ||r|| * sqrt(1 - f^2) / (f * sqrt(D - 1))` with high
//! probability, and replacing `q` by `q̂` adds at most `||q - q̂|| * ||r||`.
//! Search turns these into optimistic and pessimistic distances.
//!
//! Layout (`SIGN_FACTOR_BYTES + B * 8 * ceil(D / 64)` bytes, little-endian):
//! `center_residual = <ĉ, r>`, `residual_norm = ||r||`, `alpha`,
//! `center_signs = <ĉ, g>`, `error_unit = ||r|| sqrt(1 - f^2) / (f
//! sqrt(D - 1))` as `f32`, followed by `B` contiguous bit-planes in LSB-first
//! order (plane `p` holds bit `p` of `c_i` at bit `i % 64` of word `i / 64`;
//! padding bits above `D` are zero in every plane). The estimate is exact
//! (`error_unit = 0`) when `r = 0` or every `|r_i|` is equal (`f >= 1`,
//! including `D = 1`). An entry whose factors lose `f32` precision stores
//! zeros and `error_unit = +inf`, so search always scores it exactly.

use std::array;

use bytes::Bytes;

use super::I8CodeRef;
use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

/// Bytes of the five `f32` factors preceding the bit-plane words.
pub(crate) const SIGN_FACTOR_BYTES: usize = 20;

/// Maximum vector dimension using 2-bit Extended RaBitQ leaf codes; higher
/// dimensions use 1-bit sign codes to minimize sequential leaf-scan bytes.
pub(crate) const TWO_BIT_MAX_DIMENSION: usize = 256;

/// Returns the Leaf Entry RaBitQ bit-width (`2` for `D <= 256`, `1` for
/// `D > 256`) determined purely by vector dimension.
pub(crate) const fn bits_for_dimension(dimension: usize) -> u8 {
    if dimension <= TWO_BIT_MAX_DIMENSION {
        2
    } else {
        1
    }
}

/// Decoded per-entry factors of one Leaf Entry RaBitQ code.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SignFactors {
    /// `<ĉ, r>`.
    pub(crate) center_residual: f32,
    /// `||r||`.
    pub(crate) residual_norm: f32,
    /// `||r||^2 / <r, g>`; zero for unscreenable entries.
    pub(crate) alpha: f32,
    /// `<ĉ, g>`; zero for unscreenable entries.
    pub(crate) center_signs: f32,
    /// Estimator error per unit `||q - ĉ||` before `eps`; `+inf` when the
    /// entry must always be scored exactly.
    pub(crate) error_unit: f32,
}

/// Returns the encoded Leaf Entry code length for `dimension`.
pub(crate) fn encoded_len(dimension: usize) -> Result<usize> {
    if !(1..=MAX_DIMENSION).contains(&dimension) {
        return Err(Error::invalid_argument());
    }
    let bits = usize::from(bits_for_dimension(dimension));
    Ok(SIGN_FACTOR_BYTES + bits * 8 * dimension.div_ceil(64))
}

/// Encodes a finite preprocessed rotated `vector` against `center`.
pub(crate) fn encode(vector: &[f32], center: I8CodeRef<'_>) -> Result<Bytes> {
    let dimension = vector.len();
    let len = encoded_len(dimension)?;
    if center.codes.len() != dimension || vector.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid_argument());
    }
    match bits_for_dimension(dimension) {
        1 => encode_1bit(vector, center, len),
        2 => encode_2bit(vector, center, len),
        _ => unreachable!("bits_for_dimension returns only 1 or 2"),
    }
}

/// Maximum number of 64-bit words per bit-plane (`MAX_DIMENSION / 64`).
const MAX_WORDS: usize = MAX_DIMENSION.div_ceil(64);

/// Maximum number of 64-bit words per bit-plane in 2-bit mode.
const TWO_BIT_MAX_WORDS: usize = TWO_BIT_MAX_DIMENSION.div_ceil(64);

const _: () = assert!(MAX_DIMENSION <= MAX_WORDS * 64);
const _: () = assert!(TWO_BIT_MAX_DIMENSION <= TWO_BIT_MAX_WORDS * 64);
const _: () = assert!(TWO_BIT_MAX_DIMENSION <= u16::MAX as usize);

/// Returns the residual `r_i = x_i - ĉ_i`, whose sign bit selects the sign of
/// `g_i`. Adding `+0.0` turns a `-0.0` difference into `+0.0` and changes no
/// other value.
#[inline(always)]
fn residual(component: f32, center: f64) -> f64 {
    f64::from(component) - center + 0.0
}

/// Encodes a 1-bit sign code (`g_i ∈ {-1, +1}`) for `D > 256`.
fn encode_1bit(vector: &[f32], center: I8CodeRef<'_>, len: usize) -> Result<Bytes> {
    let dimension = vector.len();
    let words = dimension.div_ceil(64);
    let mut bits = [0_u64; MAX_WORDS];
    let scale = f64::from(center.scale);
    let (mut abs_sum, mut norm_sq, mut center_residual, mut center_signs) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (vec_blocks, vec_tail) = vector.as_chunks::<64>();
    let (code_blocks, code_tail) = center.codes.as_chunks::<64>();
    for (word_idx, (vb, cb)) in vec_blocks.iter().zip(code_blocks).enumerate() {
        // Residuals are independent per coordinate, so computing a block of them
        // first vectorizes; the sums below must keep their sequential order.
        let centers = cb.map(|code| scale * f64::from(code));
        let residuals: [f64; 64] = array::from_fn(|i| residual(vb[i], centers[i]));
        let mut word = 0_u64;
        for (bit_idx, (c, r)) in centers.into_iter().zip(residuals).enumerate() {
            abs_sum += r.abs();
            norm_sq += r * r;
            center_residual += c * r;
            // Branchless equivalent of `if r.is_sign_negative() { -= c } else { set bit; += c }`,
            // avoiding 50%-mispredicted branches on rotated residuals while staying bit-identical.
            let sign_bit = r.to_bits() >> 63;
            word |= (sign_bit ^ 1) << bit_idx;
            center_signs += f64::from_bits(c.to_bits() ^ (sign_bit << 63));
        }
        bits[word_idx] = word;
    }
    if !vec_tail.is_empty() {
        let mut word = 0_u64;
        for (bit_idx, (&component, &code)) in vec_tail.iter().zip(code_tail).enumerate() {
            let c = scale * f64::from(code);
            let r = residual(component, c);
            abs_sum += r.abs();
            norm_sq += r * r;
            center_residual += c * r;
            let sign_bit = r.to_bits() >> 63;
            word |= (sign_bit ^ 1) << bit_idx;
            center_signs += f64::from_bits(c.to_bits() ^ (sign_bit << 63));
        }
        bits[vec_blocks.len()] = word;
    }
    let norm = norm_sq.sqrt();
    // The estimator is exact (up to query quantization) when `r = 0` or when
    // every `|r_i|` is equal (`f >= 1`): then `r = alpha * (2b - 1)` and the
    // error term vanishes.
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
    pack_encoded(exact, &bits[..words], len)
}

/// Encodes a 2-bit Extended RaBitQ code (`g_i ∈ {-3, -1, +1, +3}`) for
/// `D <= 256`.
///
/// Finds the exact global maximum of `<r, g> / ||g||` over all threshold-cut
/// magnitude assignments `|g_i| ∈ {1, 3}` in `O(D log D)` by sorting
/// coordinates by descending `|r_i| / ||r||` (breaking ties by ascending
/// coordinate index for cross-process determinism).
fn encode_2bit(vector: &[f32], center: I8CodeRef<'_>, len: usize) -> Result<Bytes> {
    let dimension = vector.len();
    debug_assert!(dimension <= TWO_BIT_MAX_DIMENSION);
    let words = dimension.div_ceil(64);
    let mut planes = [0_u64; 2 * TWO_BIT_MAX_WORDS];
    let mut residuals = [0.0_f64; TWO_BIT_MAX_DIMENSION];
    let (mut norm_sq, mut center_residual) = (0.0_f64, 0.0_f64);
    for (i, &component) in vector.iter().enumerate() {
        let c = center.component(i);
        let r = residual(component, c);
        residuals[i] = r;
        norm_sq += r * r;
        center_residual += c * r;
    }
    if norm_sq == 0.0 {
        return pack_encoded(
            [center_residual, 0.0, 0.0, 0.0, 0.0],
            &planes[..2 * words],
            len,
        );
    }

    let norm = norm_sq.sqrt();
    let mut order_buf = [(0.0_f64, 0_u16); TWO_BIT_MAX_DIMENSION];
    for (i, &r) in residuals[..dimension].iter().enumerate() {
        order_buf[i] = (r.abs() / norm, i as u16);
    }
    let order = &mut order_buf[..dimension];
    order.sort_unstable_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.1.cmp(&right.1))
    });

    // Evaluating prefixes `0..dimension` skips the all-3 assignment, which is
    // collinear with all-1 and would only scale `g` by 3 without raising `f`.
    let mut ip: f64 = order.iter().map(|&(a, _)| a).sum();
    let mut g_sq = dimension as f64;
    let mut best_score = ip / g_sq.sqrt();
    let mut best_k = 0_usize;
    for (k, &(a, _)) in order[..dimension - 1].iter().enumerate() {
        ip += 2.0 * a;
        g_sq += 8.0; // 3^2 - 1^2
        let score = ip / g_sq.sqrt();
        if score > best_score {
            best_score = score;
            best_k = k + 1;
        }
    }

    let mut magnitudes = [1_i8; TWO_BIT_MAX_DIMENSION];
    for &(_, idx) in &order[..best_k] {
        magnitudes[usize::from(idx)] = 3;
    }

    let (mut rg_dot, mut g_norm_sq, mut center_signs) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &r) in residuals[..dimension].iter().enumerate() {
        let c = center.component(i);
        let mag = i32::from(magnitudes[i]);
        let g = if r.is_sign_negative() { -mag } else { mag };
        // Bijection `{-3, -1, +1, +3} -> {0, 1, 2, 3}` packed into 2 bit-planes.
        let code_val = ((g + 3) / 2) as u8;
        let word = i / 64;
        let bit = 1_u64 << (i % 64);
        if code_val & 1 != 0 {
            planes[word] |= bit;
        }
        if code_val & 2 != 0 {
            planes[words + word] |= bit;
        }
        let gf = f64::from(g);
        rg_dot += r * gf;
        g_norm_sq += gf * gf;
        center_signs += c * gf;
    }

    let f = rg_dot / (norm * g_norm_sq.sqrt());
    let error_unit = if dimension == 1 || f >= 1.0 {
        0.0
    } else {
        norm * (1.0 - f * f).sqrt() / (f * ((dimension - 1) as f64).sqrt())
    };
    pack_encoded(
        [
            center_residual,
            norm,
            norm_sq / rg_dot,
            center_signs,
            error_unit,
        ],
        &planes[..2 * words],
        len,
    )
}

/// Rounds the five exact `f64` factors canonically (or marks the entry
/// unscreenable on overflow/subnormal loss) and serializes factors plus
/// little-endian bit-plane words.
fn pack_encoded(exact: [f64; 5], words: &[u64], len: usize) -> Result<Bytes> {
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
    for &word in words {
        encoded.extend_from_slice(&word.to_le_bytes());
    }
    Ok(Bytes::from(encoded))
}

/// Validates a persistent Leaf Entry code and returns its factors.
///
/// Rejects wrong lengths, NaN, `-0.0`, negative norms or `alpha`, infinite
/// factors other than an unscreenable `error_unit`, inconsistent unscreenable
/// markers, and nonzero padding bits in any bit-plane as `Corruption`.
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
        let bits = usize::from(bits_for_dimension(dimension));
        let plane_bytes = 8 * dimension.div_ceil(64);
        for plane in 0..bits {
            let end = SIGN_FACTOR_BYTES + (plane + 1) * plane_bytes;
            let last = &encoded[end - 8..end];
            let word = u64::from_le_bytes(last.try_into().map_err(|_| corrupt())?);
            if word >> tail != 0 {
                return Err(corrupt());
            }
        }
    }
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
