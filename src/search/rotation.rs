//! Format-fixed seeded orthogonal dyadic FWHT rotation and minimal ChaCha8 stream.
//!
//! These steps are part of the Persistent Format: changing their round count,
//! dyadic decomposition, butterfly stage order, scaling constants, or
//! random-word consumption changes stored RaBitQ codes and routing centroids.

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

/// Dimensions at or above this threshold run two randomized FWHT rounds; small
/// dimensions (`2..32`) run three rounds so tiny sign spaces (notably `d = 2`
/// and `d = 4`) cannot collapse to a signed permutation.
const SMALL_DIM_THRESHOLD: usize = 32;
/// Randomized FWHT round count for small dimensions (`2 <= d < 32`).
const SMALL_DIM_ROUNDS: usize = 3;
/// Randomized FWHT round count for standard dimensions (`d >= 32`).
const STANDARD_ROUNDS: usize = 2;
/// Sign bits are drawn from ChaCha8 in 64-bit little-endian words.
const SIGN_WORD_BITS: usize = u64::BITS as usize;
/// Format-fixed IEEE-754 `f32` bit pattern for nearest `1 / sqrt(2)`.
const INV_SQRT2_BITS: u32 = 0x3f35_04f3;
/// Format-fixed nearest `f32` representation of `1 / sqrt(2)`.
const INV_SQRT2: f32 = f32::from_bits(INV_SQRT2_BITS);
/// IEEE-754 `f32` exponent mask used by the branchless finiteness check.
const F32_EXP_MASK: u32 = 0x7f80_0000;
/// Stored byte marker (`0x80 << 24 == 0x8000_0000`) for a `-1` sign flip.
const SIGN_FLIP_BYTE: u8 = 0x80;
/// One ChaCha block contains sixteen little-endian 32-bit output words.
const CHACHA_WORDS_PER_BLOCK: usize = 16;
/// The standard ChaCha "expand 32-byte k" state prefix.
const CHACHA_CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];

// Every power-of-2 block up to MAX_DIMENSION fits inside normal f32 exponent
// shifts when computing `inv_sqrt_pow2`.
const _: () = assert!(MAX_DIMENSION <= (1 << 20));

/// A reusable schedule for the seeded orthogonal Fast Walsh-Hadamard Transform.
///
/// Stores contiguous per-round `±1` sign-flip bytes (`0x00` or `0x80`, shifted
/// left by 24 bits into the IEEE-754 sign bit during SIMD butterflies; zero
/// bytes when `dimension == 1`, where rotation is the exact identity).
///
/// Dimensions `d >= 32` execute two rounds (`2 * d` bytes — 3x smaller than
/// three-round `u16` Givens pair tables); small dimensions `2 <= d < 32`
/// execute three rounds (`3 * d` bytes) so tiny sign spaces never collapse to
/// a signed permutation.
///
/// For power-of-2 dimensions `d >= 2`, each round fuses sign flips with a
/// normalized `d`-point Walsh-Hadamard transform (`H_d · D_r`). For arbitrary
/// non-power-of-2 dimensions `d >= 3`, each round fuses sign flips with an
/// exact orthogonal half-butterfly pairing `[0..floor(d/2)]` with
/// `[ceil(d/2)..d]` (leaving an odd middle coordinate unchanged in magnitude),
/// followed by normalized power-of-2 WHT blocks across the binary (dyadic)
/// decomposition of `d` — anchored at index `0` (left-to-right) in even rounds
/// and anchored at `d` (right-to-left) in odd rounds.
#[derive(Clone, Debug)]
pub(crate) struct Rotation {
    dimension: usize,
    rounds: usize,
    sign_masks: Box<[u8]>,
}

impl Rotation {
    /// Generates the deterministic FWHT sign schedule from `seed`.
    ///
    /// Returns `InvalidArgument` if `dimension` is outside `1..=MAX_DIMENSION`,
    /// or `LimitExceeded` if allocating the sign schedule fails.
    pub(crate) fn new(dimension: usize, seed: [u8; 32]) -> Result<Self> {
        if !(1..=MAX_DIMENSION).contains(&dimension) {
            return Err(Error::invalid_argument());
        }
        let rounds = rounds_for_dimension(dimension);
        if rounds == 0 {
            return Ok(Self {
                dimension,
                rounds: 0,
                sign_masks: Box::new([]),
            });
        }

        let total_bytes = dimension
            .checked_mul(rounds)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let words_per_round = dimension.div_ceil(SIGN_WORD_BITS);

        let mut random = ChaCha8::new(seed);
        let mut sign_masks = allocate_vec(total_bytes)?;
        for _ in 0..rounds {
            for word_index in 0..words_per_round {
                let low = u64::from(random.next_u32()?);
                let high = u64::from(random.next_u32()?);
                let word = low | (high << u32::BITS);
                let count = (dimension - word_index * SIGN_WORD_BITS).min(SIGN_WORD_BITS);
                for bit in 0..count {
                    sign_masks.push(if ((word >> bit) & 1) != 0 {
                        SIGN_FLIP_BYTE
                    } else {
                        0
                    });
                }
            }
        }

        Ok(Self {
            dimension,
            rounds,
            sign_masks: sign_masks.into_boxed_slice(),
        })
    }

    /// Applies the orthogonal FWHT rounds in place, returning `on_error` if
    /// the length disagrees or any rotated component becomes non-finite.
    ///
    /// Dimension 1 is the exact identity on finite components. All arithmetic
    /// uses strictly separate IEEE-754 `f32` `+`, `-`, and `*` steps (no fused
    /// multiply-add) so outputs are bit-identical across architectures.
    pub(crate) fn apply_in_place(
        &self,
        vector: &mut [f32],
        on_error: impl Fn() -> Error,
    ) -> Result<()> {
        if vector.len() != self.dimension {
            return Err(on_error());
        }
        if self.dimension == 1 {
            return if vector[0].is_finite() {
                Ok(())
            } else {
                Err(on_error())
            };
        }

        if self.dimension.is_power_of_two() {
            for round in 0..self.rounds {
                fwht_pow2(vector, Some(self.round_masks(round)));
            }
        } else {
            for round in 0..self.rounds {
                signed_half_butterfly(vector, self.round_masks(round));
                if round % 2 == 1 {
                    dyadic_wht_right_to_left(vector);
                } else {
                    dyadic_wht_left_to_right(vector);
                }
            }
        }

        // Non-finite IEEE-754 values (NaN or ±Inf from invalid input or
        // butterfly overflow) cannot become finite under subsequent `+`, `-`,
        // sign-bit XOR, or multiplication by strictly positive `inv_sqrt_pow2`.
        // One branchless exponent-mask reduction therefore fails closed without
        // branching inside the butterfly loops.
        if !all_finite(vector) {
            return Err(on_error());
        }
        Ok(())
    }

    #[inline]
    fn round_masks(&self, round: usize) -> &[u8] {
        let start = round * self.dimension;
        &self.sign_masks[start..start + self.dimension]
    }
}

/// Returns the format-fixed round count for `dimension`.
#[inline]
const fn rounds_for_dimension(dimension: usize) -> usize {
    if dimension <= 1 {
        0
    } else if dimension < SMALL_DIM_THRESHOLD {
        SMALL_DIM_ROUNDS
    } else {
        STANDARD_ROUNDS
    }
}

fn allocate_vec<T>(capacity: usize) -> Result<Vec<T>> {
    let mut vector = Vec::new();
    vector
        .try_reserve_exact(capacity)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    Ok(vector)
}

/// Returns the format-fixed `f32` normalization factor `1 / sqrt(len)` for any
/// power-of-2 `len >= 2`.
///
/// Even powers of two (`4, 16, 64, 256, ...`) produce an exact power-of-2
/// `f32` with zero mantissa rounding error; odd powers of two (`2, 8, 32, ...`)
/// shift the exponent of `INV_SQRT2` (`0x3f35_04f3`) identically across ISAs.
#[inline]
const fn inv_sqrt_pow2(len: usize) -> f32 {
    debug_assert!(len >= 2 && len.is_power_of_two());
    let log2 = len.trailing_zeros();
    let shift = log2 / 2;
    if log2.is_multiple_of(2) {
        f32::from_bits((127 - shift) << 23)
    } else {
        f32::from_bits(INV_SQRT2_BITS - (shift << 23))
    }
}

/// Branchless check that every IEEE-754 `f32` component is finite.
#[inline]
fn all_finite(vector: &[f32]) -> bool {
    let mut nonfinite = 0_u32;
    for &component in vector {
        nonfinite |= u32::from((component.to_bits() & F32_EXP_MASK) == F32_EXP_MASK);
    }
    nonfinite == 0
}

#[inline(always)]
fn flip_sign(value: f32, mask_byte: u8) -> f32 {
    f32::from_bits(value.to_bits() ^ (u32::from(mask_byte) << 24))
}

/// Fuses per-coordinate sign flips with an exact orthogonal half-butterfly
/// pairing `[0..floor(n/2)]` against `[ceil(n/2)..n]`.
///
/// When `n` is odd, the single middle element at `n / 2` receives only its
/// sign flip. This guarantees every coordinate across both halves of any
/// non-power-of-2 dimension (including `2^k - 1` boundary sizes such as 7, 15,
/// 63, and 127) mixes symmetrically before dyadic WHT blocks execute.
#[inline]
fn signed_half_butterfly(vector: &mut [f32], masks: &[u8]) {
    let len = vector.len();
    let half = len / 2;
    let right_start = len - half;
    let (left_part, right) = vector.split_at_mut(right_start);
    let left = &mut left_part[..half];
    let left_masks = &masks[..half];
    let right_masks = &masks[right_start..];

    for (((a, b), &ma), &mb) in left
        .iter_mut()
        .zip(right.iter_mut())
        .zip(left_masks.iter())
        .zip(right_masks.iter())
    {
        let x = flip_sign(*a, ma);
        let y = flip_sign(*b, mb);
        *a = (x + y) * INV_SQRT2;
        *b = (x - y) * INV_SQRT2;
    }

    if half < right_start {
        left_part[half] = flip_sign(left_part[half], masks[half]);
    }
}

/// Applies normalized power-of-2 WHT blocks across the binary decomposition of
/// `vector.len()`, largest block first anchored at index `0`.
fn dyadic_wht_left_to_right(vector: &mut [f32]) {
    let len = vector.len();
    let mut offset = 0;
    while offset < len {
        let remaining = len - offset;
        let block_len = 1_usize << (usize::BITS - 1 - remaining.leading_zeros());
        if block_len >= 2 {
            fwht_pow2(&mut vector[offset..offset + block_len], None);
        }
        offset += block_len;
    }
}

/// Applies normalized power-of-2 WHT blocks across the binary decomposition of
/// `vector.len()`, largest block first anchored at the right end.
fn dyadic_wht_right_to_left(vector: &mut [f32]) {
    let mut end = vector.len();
    while end > 0 {
        let block_len = 1_usize << (usize::BITS - 1 - end.leading_zeros());
        let start = end - block_len;
        if block_len >= 2 {
            fwht_pow2(&mut vector[start..end], None);
        }
        end = start;
    }
}

/// Applies optional sign flips and the canonical normalized Walsh-Hadamard
/// Transform in place to a power-of-2 slice (`len >= 2`).
///
/// Pairing adjacent radix-2 stages `(1, 2), (4, 8), (16, 32), ...` into
/// radix-4 passes cuts memory traffic in half and auto-vectorizes to 4-lane
/// SIMD (`ld4`/`st4` + `fadd.4s`/`fsub.4s` on ARM64 NEON, AVX2 on x86) while
/// preserving the exact IEEE-754 rounding order of ascending radix-2 stages
/// `half = 1, 2, 4, ..., len / 2` followed by a single `* inv_sqrt_pow2(len)`.
fn fwht_pow2(slice: &mut [f32], sign_masks: Option<&[u8]>) {
    let len = slice.len();
    debug_assert!(len >= 2 && len.is_power_of_two());
    let scale = inv_sqrt_pow2(len);

    if len == 2 {
        let (mut x, mut y) = (slice[0], slice[1]);
        if let Some(masks) = sign_masks {
            x = flip_sign(x, masks[0]);
            y = flip_sign(y, masks[1]);
        }
        slice[0] = (x + y) * scale;
        slice[1] = (x - y) * scale;
        return;
    }
    if len == 4 {
        let (mut x0, mut x1, mut x2, mut x3) = (slice[0], slice[1], slice[2], slice[3]);
        if let Some(masks) = sign_masks {
            x0 = flip_sign(x0, masks[0]);
            x1 = flip_sign(x1, masks[1]);
            x2 = flip_sign(x2, masks[2]);
            x3 = flip_sign(x3, masks[3]);
        }
        let a0 = x0 + x1;
        let a1 = x0 - x1;
        let a2 = x2 + x3;
        let a3 = x2 - x3;
        slice[0] = (a0 + a2) * scale;
        slice[1] = (a1 + a3) * scale;
        slice[2] = (a0 - a2) * scale;
        slice[3] = (a1 - a3) * scale;
        return;
    }

    // Stages 1 and 2 fused as a radix-4 pass over contiguous 4-element chunks,
    // folding sign flips into the load when present so power-of-2 rounds pay
    // zero extra sign-flip memory pass.
    if let Some(masks) = sign_masks {
        for (chunk, mask) in slice
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(masks.as_chunks::<4>().0.iter())
        {
            let x0 = flip_sign(chunk[0], mask[0]);
            let x1 = flip_sign(chunk[1], mask[1]);
            let x2 = flip_sign(chunk[2], mask[2]);
            let x3 = flip_sign(chunk[3], mask[3]);
            let a0 = x0 + x1;
            let a1 = x0 - x1;
            let a2 = x2 + x3;
            let a3 = x2 - x3;
            chunk[0] = a0 + a2;
            chunk[1] = a1 + a3;
            chunk[2] = a0 - a2;
            chunk[3] = a1 - a3;
        }
    } else {
        for chunk in slice.as_chunks_mut::<4>().0 {
            let a0 = chunk[0] + chunk[1];
            let a1 = chunk[0] - chunk[1];
            let a2 = chunk[2] + chunk[3];
            let a3 = chunk[2] - chunk[3];
            chunk[0] = a0 + a2;
            chunk[1] = a1 + a3;
            chunk[2] = a0 - a2;
            chunk[3] = a1 - a3;
        }
    }

    // Middle paired stages (4 & 8), (16 & 32), (64 & 128), ...
    let mut stride = 4;
    while stride * 4 < len {
        radix4_stage(slice, stride);
        stride *= 4;
    }

    // Final stage with fused normalization so scaling adds zero memory passes.
    if stride * 4 == len {
        radix4_stage_scaled(slice, stride, scale);
    } else {
        debug_assert_eq!(stride * 2, len);
        radix2_stage_scaled(slice, stride, scale);
    }
}

/// Executes two consecutive radix-2 WHT stages (`stride` and `2 * stride`) in
/// one contiguous SIMD pass with exact ascending-stage IEEE-754 rounding order.
#[inline]
fn radix4_stage(slice: &mut [f32], stride: usize) {
    let span = stride * 4;
    for block in slice.chunks_exact_mut(span) {
        let (p01, p23) = block.split_at_mut(stride * 2);
        let (p0, p1) = p01.split_at_mut(stride);
        let (p2, p3) = p23.split_at_mut(stride);
        for (((c0, c1), c2), c3) in p0.iter_mut().zip(p1).zip(p2).zip(p3) {
            let x0 = *c0;
            let x1 = *c1;
            let x2 = *c2;
            let x3 = *c3;
            let a0 = x0 + x1;
            let a1 = x0 - x1;
            let a2 = x2 + x3;
            let a3 = x2 - x3;
            *c0 = a0 + a2;
            *c1 = a1 + a3;
            *c2 = a0 - a2;
            *c3 = a1 - a3;
        }
    }
}

/// Executes the final paired stages (`len / 4` and `len / 2`) of an
/// even-power-of-2 WHT with fused multiplication by `scale`.
#[inline]
fn radix4_stage_scaled(slice: &mut [f32], stride: usize, scale: f32) {
    let (p01, p23) = slice.split_at_mut(stride * 2);
    let (p0, p1) = p01.split_at_mut(stride);
    let (p2, p3) = p23.split_at_mut(stride);
    for (((c0, c1), c2), c3) in p0.iter_mut().zip(p1).zip(p2).zip(p3) {
        let x0 = *c0;
        let x1 = *c1;
        let x2 = *c2;
        let x3 = *c3;
        let a0 = x0 + x1;
        let a1 = x0 - x1;
        let a2 = x2 + x3;
        let a3 = x2 - x3;
        *c0 = (a0 + a2) * scale;
        *c1 = (a1 + a3) * scale;
        *c2 = (a0 - a2) * scale;
        *c3 = (a1 - a3) * scale;
    }
}

/// Executes the final `len / 2` stage of an odd-power-of-2 WHT with fused
/// multiplication by `scale`.
#[inline]
fn radix2_stage_scaled(slice: &mut [f32], half: usize, scale: f32) {
    let (lo, hi) = slice.split_at_mut(half);
    for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
        let x = *a;
        let y = *b;
        *a = (x + y) * scale;
        *b = (x - y) * scale;
    }
}

/// Minimal ChaCha8 word stream.
///
/// ChaCha8 is the eight-round variant of the ChaCha stream cipher. KTANN uses
/// it only as a deterministic pseudorandom generator: the persisted 32-byte
/// seed is the key, the 64-bit block counter starts at zero, and the 64-bit
/// stream identifier is zero. Implementing the small word stream here makes
/// persistent output independent of an external RNG crate's API or defaults.
#[derive(Clone)]
pub(super) struct ChaCha8 {
    key: [u32; 8],
    block_counter: u64,
    words: [u32; CHACHA_WORDS_PER_BLOCK],
    next_word: usize,
}

impl ChaCha8 {
    pub(super) fn new(seed: [u8; 32]) -> Self {
        // The format interprets each consecutive key word as little-endian.
        let mut key = [0; 8];
        for (word, bytes) in key.iter_mut().zip(seed.as_chunks::<4>().0.iter()) {
            *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        Self {
            key,
            block_counter: 0,
            words: [0; CHACHA_WORDS_PER_BLOCK],
            next_word: CHACHA_WORDS_PER_BLOCK,
        }
    }

    pub(super) fn next_u32(&mut self) -> Result<u32> {
        if self.next_word == CHACHA_WORDS_PER_BLOCK {
            self.refill()?;
        }
        let word = self.words[self.next_word];
        self.next_word += 1;
        Ok(word)
    }

    fn refill(&mut self) -> Result<()> {
        // State words 12..=13 are the little-endian 64-bit block counter;
        // 14..=15 are the fixed-zero 64-bit stream identifier.
        let mut state = [0; CHACHA_WORDS_PER_BLOCK];
        state[..4].copy_from_slice(&CHACHA_CONSTANTS);
        state[4..12].copy_from_slice(&self.key);
        state[12] = self.block_counter as u32;
        state[13] = (self.block_counter >> u32::BITS) as u32;

        let mut working = state;
        // Four double rounds are eight ChaCha rounds. Each double round applies
        // the four column quarter-rounds followed by four diagonal ones.
        for _ in 0..4 {
            quarter_round(&mut working, 0, 4, 8, 12);
            quarter_round(&mut working, 1, 5, 9, 13);
            quarter_round(&mut working, 2, 6, 10, 14);
            quarter_round(&mut working, 3, 7, 11, 15);
            quarter_round(&mut working, 0, 5, 10, 15);
            quarter_round(&mut working, 1, 6, 11, 12);
            quarter_round(&mut working, 2, 7, 8, 13);
            quarter_round(&mut working, 3, 4, 9, 14);
        }
        for index in 0..CHACHA_WORDS_PER_BLOCK {
            self.words[index] = working[index].wrapping_add(state[index]);
        }
        self.next_word = 0;
        self.block_counter = self
            .block_counter
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        Ok(())
    }
}

fn quarter_round(
    state: &mut [u32; CHACHA_WORDS_PER_BLOCK],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
) {
    // ChaCha's ARX primitive: wrapping addition, XOR, then fixed rotation.
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: [u8; 32] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d,
        0x1e, 0x1f,
    ];

    /// Textbook scalar ascending-radix-2 reference implementation of the
    /// format-fixed FWHT protocol, used to verify bit-for-bit parity against
    /// the SIMD radix-4 production path across every boundary dimension.
    fn reference_fwht_apply(vector: &mut [f32], seed: [u8; 32]) {
        let dim = vector.len();
        let rounds = rounds_for_dimension(dim);
        if rounds == 0 {
            return;
        }
        let mut rng = ChaCha8::new(seed);
        let words_per_round = dim.div_ceil(64);
        let signs: Vec<Vec<u64>> = (0..rounds)
            .map(|_| {
                (0..words_per_round)
                    .map(|_| {
                        let lo = u64::from(rng.next_u32().unwrap());
                        let hi = u64::from(rng.next_u32().unwrap());
                        lo | (hi << 32)
                    })
                    .collect()
            })
            .collect();

        fn ref_signs(v: &mut [f32], words: &[u64]) {
            for (idx, x) in v.iter_mut().enumerate() {
                let bit = (words[idx / 64] >> (idx % 64)) & 1;
                if bit != 0 {
                    *x = f32::from_bits(x.to_bits() ^ 0x8000_0000);
                }
            }
        }

        fn ref_wht_pow2(s: &mut [f32]) {
            let n = s.len();
            if n < 2 {
                return;
            }
            let mut half = 1;
            while half < n {
                for start in (0..n).step_by(half * 2) {
                    for i in 0..half {
                        let a = s[start + i];
                        let b = s[start + i + half];
                        s[start + i] = a + b;
                        s[start + i + half] = a - b;
                    }
                }
                half *= 2;
            }
            let scale = inv_sqrt_pow2(n);
            for x in s.iter_mut() {
                *x *= scale;
            }
        }

        fn ref_half_butterfly(v: &mut [f32]) {
            let n = v.len();
            let half = n / 2;
            let right_start = n - half;
            for i in 0..half {
                let x = v[i];
                let y = v[right_start + i];
                v[i] = (x + y) * INV_SQRT2;
                v[right_start + i] = (x - y) * INV_SQRT2;
            }
        }

        fn ref_dyadic_lr(v: &mut [f32]) {
            let mut off = 0;
            while off < v.len() {
                let rem = v.len() - off;
                let blk = 1_usize << (usize::BITS - 1 - rem.leading_zeros());
                ref_wht_pow2(&mut v[off..off + blk]);
                off += blk;
            }
        }

        fn ref_dyadic_rl(v: &mut [f32]) {
            let mut end = v.len();
            while end > 0 {
                let blk = 1_usize << (usize::BITS - 1 - end.leading_zeros());
                let start = end - blk;
                ref_wht_pow2(&mut v[start..end]);
                end = start;
            }
        }

        if dim.is_power_of_two() {
            for round in &signs {
                ref_signs(vector, round);
                ref_wht_pow2(vector);
            }
        } else {
            for (r, round) in signs.iter().enumerate() {
                ref_signs(vector, round);
                ref_half_butterfly(vector);
                if r % 2 == 1 {
                    ref_dyadic_rl(vector);
                } else {
                    ref_dyadic_lr(vector);
                }
            }
        }
    }

    fn fnv1a_f32s(values: &[f32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for &component in values {
            for byte in component.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    #[test]
    fn dimension_one_is_exact_identity_and_allocates_no_schedule() {
        let rotation = Rotation::new(1, SEED).unwrap();
        assert!(rotation.sign_masks.is_empty());
        for value in [0.0_f32, -0.0, 1.0, -42.5, f32::MAX, f32::MIN_POSITIVE] {
            let mut vector = [value];
            rotation
                .apply_in_place(&mut vector, Error::invalid_argument)
                .unwrap();
            assert_eq!(vector[0].to_bits(), value.to_bits());
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut vector = [bad];
            assert_eq!(
                rotation
                    .apply_in_place(&mut vector, Error::invalid_argument)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
        }
    }

    #[test]
    fn constructor_rejects_out_of_bounds_dimensions() {
        assert_eq!(
            Rotation::new(0, SEED).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            Rotation::new(MAX_DIMENSION + 1, SEED).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn fast_radix4_matches_scalar_reference_bit_for_bit_across_dimensions() {
        let dims = [
            1,
            2,
            3,
            4,
            5,
            7,
            8,
            9,
            15,
            16,
            17,
            31,
            32,
            33,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            256,
            384,
            512,
            768,
            1024,
            1536,
            MAX_DIMENSION,
        ];
        for dim in dims {
            let rotation = Rotation::new(dim, SEED).unwrap();
            let input: Vec<f32> = (0..dim)
                .map(|index| ((index * 37 % 257) as f32 - 128.0) / 8.0)
                .collect();
            let mut actual = input.clone();
            let mut expected = input;
            rotation
                .apply_in_place(&mut actual, Error::invalid_argument)
                .unwrap();
            reference_fwht_apply(&mut expected, SEED);
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "bit mismatch at dim={dim}"
            );
        }
    }

    #[test]
    fn rotation_preserves_norms_and_inner_products_across_dimensions() {
        let dims = [
            1,
            2,
            3,
            5,
            7,
            15,
            31,
            32,
            63,
            64,
            65,
            127,
            128,
            768,
            1536,
            MAX_DIMENSION,
        ];
        for dim in dims {
            let rotation = Rotation::new(dim, SEED).unwrap();
            let a: Vec<f32> = (0..dim)
                .map(|i| ((i * 19 % 101) as f32 - 50.0) / 16.0)
                .collect();
            let b: Vec<f32> = (0..dim)
                .map(|i| ((i * 29 % 89) as f32 - 44.0) / 16.0)
                .collect();
            let mut ra = a.clone();
            let mut rb = b.clone();
            rotation
                .apply_in_place(&mut ra, Error::invalid_argument)
                .unwrap();
            rotation
                .apply_in_place(&mut rb, Error::invalid_argument)
                .unwrap();

            let norm_a = a.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
            let norm_b = b.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
            let norm_ra = ra.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
            let orig_ip: f64 = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            let rot_ip: f64 = ra
                .iter()
                .zip(&rb)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();

            let norm_err = (norm_ra - norm_a).abs() / norm_a.max(1.0);
            let ip_err = (rot_ip - orig_ip).abs() / (norm_a * norm_b).max(1.0);
            assert!(norm_err < 5.0e-7, "dim={dim} norm_err={norm_err}");
            assert!(ip_err < 5.0e-7, "dim={dim} ip_err={ip_err}");
        }
    }

    #[test]
    fn rotation_flattens_unit_spikes_and_bounds_table_memory() {
        for (dim, max_peak) in [
            (128, 0.35),
            (768, 0.20),
            (1536, 0.15),
            (MAX_DIMENSION, 0.05),
        ] {
            let rotation = Rotation::new(dim, SEED).unwrap();
            assert_eq!(rotation.sign_masks.len(), rounds_for_dimension(dim) * dim);
            for pos in [0, dim / 2, dim - 1] {
                let mut spike = vec![0.0_f32; dim];
                spike[pos] = 1.0;
                rotation
                    .apply_in_place(&mut spike, Error::invalid_argument)
                    .unwrap();
                let peak = spike.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                assert!(
                    peak < max_peak,
                    "dim={dim} pos={pos} peak={peak} >= {max_peak}"
                );
            }
        }
    }

    #[test]
    fn overflow_and_wrong_length_fail_closed() {
        for dim in [2, 3, 31, 32, 64, 128, 768] {
            let rotation = Rotation::new(dim, SEED).unwrap();
            let mut short = vec![0.0_f32; dim - 1];
            assert_eq!(
                rotation
                    .apply_in_place(&mut short, Error::invalid_argument)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );

            let mut overflow = vec![f32::MAX; dim];
            assert_eq!(
                rotation
                    .apply_in_place(&mut overflow, Error::invalid_argument)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );

            let mut nan_vec = vec![1.0_f32; dim];
            nan_vec[dim - 1] = f32::NAN;
            assert_eq!(
                rotation
                    .apply_in_place(&mut nan_vec, Error::invalid_argument)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
        }
    }

    #[test]
    fn inv_sqrt_pow2_matches_exact_f64_rounded_to_f32() {
        for exp in 1..=14_u32 {
            let len = 1_usize << exp;
            let expected = (1.0_f64 / (len as f64).sqrt()) as f32;
            assert_eq!(
                inv_sqrt_pow2(len).to_bits(),
                expected.to_bits(),
                "mismatch at len={len}"
            );
        }
    }

    #[test]
    fn rotation_has_cross_process_golden_vectors() {
        // Odd small non-power-of-2 dimension (d = 7, 3 rounds) golden components.
        let rot7 = Rotation::new(7, SEED).unwrap();
        let mut v7 = [1.0, -2.0, 3.5, 0.25, -4.0, 8.0, -0.5];
        rot7.apply_in_place(&mut v7, Error::invalid_argument)
            .unwrap();
        let mut ref7 = [1.0, -2.0, 3.5, 0.25, -4.0, 8.0, -0.5];
        reference_fwht_apply(&mut ref7, SEED);
        assert_eq!(v7.map(f32::to_bits), ref7.map(f32::to_bits));

        // Compact FNV-1a goldens over d = 128, d = 768, and MAX_DIMENSION (2 rounds).
        let mut seed_max = [0; 32];
        seed_max[..8].copy_from_slice(&6_u64.to_le_bytes());

        let rot128 = Rotation::new(128, SEED).unwrap();
        let mut v128: Vec<f32> = (0..128).map(|i| (i as f32) - 63.5).collect();
        rot128
            .apply_in_place(&mut v128, Error::invalid_argument)
            .unwrap();

        let rot768 = Rotation::new(768, SEED).unwrap();
        let mut v768: Vec<f32> = (0..768).map(|i| ((i % 257) as f32) - 128.0).collect();
        rot768
            .apply_in_place(&mut v768, Error::invalid_argument)
            .unwrap();

        let rot_max = Rotation::new(MAX_DIMENSION, seed_max).unwrap();
        let mut v_max: Vec<f32> = (0..MAX_DIMENSION)
            .map(|i| ((i % 257) as f32) - 128.0)
            .collect();
        rot_max
            .apply_in_place(&mut v_max, Error::invalid_argument)
            .unwrap();

        let expected_v7 = [
            f32::from_bits(0xc0e2_d68e),
            f32::from_bits(0xbfbc_bec0),
            f32::from_bits(0x406f_0c7d),
            f32::from_bits(0x4097_7eb5),
            f32::from_bits(0x3f70_31ef),
            f32::from_bits(0xbf3b_09b2),
            f32::from_bits(0x402d_a1e8),
        ];
        assert_eq!(v7.map(f32::to_bits), expected_v7.map(f32::to_bits));
        assert_eq!(fnv1a_f32s(&v128), 0x6a6a_1d3e_4fce_957a);
        assert_eq!(fnv1a_f32s(&v768), 0x476c_f3ab_d8de_08a6);
        assert_eq!(fnv1a_f32s(&v_max), 0xe8ca_12b3_0615_e7fb);
    }
}
