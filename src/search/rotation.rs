//! Format-fixed seeded orthogonal Givens rotation and minimal ChaCha8 stream.
//!
//! These steps are part of the Persistent Format: changing their order,
//! precision, constants, or random-word consumption changes stored RaBitQ codes
//! and routing centroids.

use std::mem::size_of;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

/// Givens rotations make exactly three independent pairing passes.
const ROTATION_ROUNDS: usize = 3;
// Compact u16 pair indices require every dimension index to fit in u16.
const _: () = assert!(MAX_DIMENSION <= u16::MAX as usize);
/// The format-fixed nearest f32 representation of `1 / sqrt(2)`.
const ROTATION_COEFFICIENT: f32 = f32::from_bits(0x3f35_04f3);
/// One ChaCha block contains sixteen little-endian 32-bit output words.
const CHACHA_WORDS_PER_BLOCK: usize = 16;
/// The standard ChaCha "expand 32-byte k" state prefix.
const CHACHA_CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];

/// A reusable schedule for the seeded orthogonal transformation.
///
/// Each round stores disjoint pairs from one Fisher-Yates permutation using
/// compact `u16` indices (`MAX_DIMENSION <= u16::MAX`). An odd final index is
/// absent from the pair list and therefore unchanged in that round. Keeping the
/// schedule avoids regenerating it per vector.
#[derive(Clone, Debug)]
pub(crate) struct Rotation {
    dimension: usize,
    rounds: [Box<[[u16; 2]]>; ROTATION_ROUNDS],
}

impl Rotation {
    /// Generates the deterministic three-round pair schedule from `seed`.
    pub(crate) fn new(dimension: usize, seed: [u8; 32]) -> Result<Self> {
        let pairs_per_round = dimension / 2;
        pairs_per_round
            .checked_mul(ROTATION_ROUNDS)
            .and_then(|pairs| pairs.checked_mul(size_of::<[u16; 2]>()))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;

        let mut random = ChaCha8::new(seed);
        let first = generate_pairs(dimension, &mut random)?;
        let second = generate_pairs(dimension, &mut random)?;
        let third = generate_pairs(dimension, &mut random)?;
        Ok(Self {
            dimension,
            rounds: [first, second, third],
        })
    }

    /// Applies the three Givens rotation rounds in place, returning `on_error`
    /// if the length disagrees or any rotated component becomes non-finite.
    pub(crate) fn apply_in_place(
        &self,
        vector: &mut [f32],
        on_error: impl Fn() -> Error,
    ) -> Result<()> {
        if vector.len() != self.dimension {
            return Err(on_error());
        }

        for round in &self.rounds {
            for &[left, right] in round.iter() {
                let left = usize::from(left);
                let right = usize::from(right);
                let x = vector[left];
                let y = vector[right];
                // Keep addition/subtraction and multiplication as distinct f32
                // steps. Their IEEE-754 rounding order is persistent format.
                let sum = x + y;
                let difference = x - y;
                let rotated_left = sum * ROTATION_COEFFICIENT;
                let rotated_right = difference * ROTATION_COEFFICIENT;
                if !rotated_left.is_finite() || !rotated_right.is_finite() {
                    return Err(on_error());
                }
                vector[left] = rotated_left;
                vector[right] = rotated_right;
            }
        }
        Ok(())
    }
}

fn allocate_vec<T>(capacity: usize) -> Result<Vec<T>> {
    let mut vector = Vec::new();
    vector
        .try_reserve_exact(capacity)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    Ok(vector)
}

fn generate_pairs(dimension: usize, random: &mut ChaCha8) -> Result<Box<[[u16; 2]]>> {
    let limit = u16::try_from(dimension).map_err(|_| Error::invalid_argument())?;
    let mut permutation: Vec<u16> = allocate_vec(dimension)?;
    permutation.extend(0..limit);

    // Descending Fisher-Yates consumes one unbiased bounded draw per suffix.
    // A fresh identity permutation is generated for every rotation round,
    // while the ChaCha stream itself continues across rounds.
    for bound in (2..=dimension).rev() {
        let selected = random.bounded(bound)?;
        permutation.swap(bound - 1, selected);
    }

    let pair_count = dimension / 2;
    let mut pairs = allocate_vec(pair_count)?;
    for pair in permutation.as_chunks::<2>().0 {
        pairs.push([pair[0], pair[1]]);
    }
    Ok(pairs.into_boxed_slice())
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

    fn bounded(&mut self, bound: usize) -> Result<usize> {
        let bound = u32::try_from(bound).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        // Rejection sampling avoids the modulo bias from 2^32 not being evenly
        // divisible by every Fisher-Yates bound.
        let zone = (1_u64 << u32::BITS) / u64::from(bound) * u64::from(bound);
        loop {
            let value = u64::from(self.next_u32()?);
            if value < zone {
                return usize::try_from(value % u64::from(bound))
                    .map_err(|_| Error::new(ErrorKind::LimitExceeded));
            }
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

    #[test]
    fn rotation_has_a_cross_process_golden_vector() {
        let rotation = Rotation::new(7, SEED).unwrap();
        let mut rotated = [1.0, -2.0, 3.5, 0.25, -4.0, 8.0, -0.5];
        rotation
            .apply_in_place(&mut rotated, Error::invalid_argument)
            .unwrap();
        let expected = [
            f32::from_bits(0x404b_a591),
            f32::from_bits(0x4078_e6ce),
            f32::from_bits(0xc0cb_a590),
            f32::from_bits(0xc043_a591),
            f32::from_bits(0x3fff_876d),
            f32::from_bits(0x4080_7367),
            f32::from_bits(0xbfc5_04f4),
        ];
        assert_eq!(rotated, expected);
    }

    #[test]
    fn rotation_approximately_preserves_norm_for_bounded_vectors() {
        let rotation = Rotation::new(64, SEED).unwrap();
        let vector: Vec<f32> = (0..64).map(|index| index as f32 - 31.5).collect();
        let mut rotated = vector.clone();
        rotation
            .apply_in_place(&mut rotated, Error::invalid_argument)
            .unwrap();
        let original_norm = vector
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>();
        let rotated_norm = rotated
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>();
        let relative_error = (original_norm - rotated_norm).abs() / original_norm;
        assert!(
            relative_error < 5.0e-7,
            "relative error was {relative_error}"
        );
    }

    #[test]
    fn odd_dimensions_leave_one_component_unpaired_each_round() {
        let rotation = Rotation::new(5, SEED).unwrap();
        assert!(rotation.rounds.iter().all(|round| round.len() == 2));
        for round in &rotation.rounds {
            let mut indexes: Vec<u16> = round.iter().flatten().copied().collect();
            indexes.sort_unstable();
            indexes.dedup();
            assert_eq!(indexes.len(), 4);
        }
    }

    #[test]
    fn rejection_sampling_has_a_rotation_golden() {
        // This seed makes round 3 reject word 4_294_961_629 at bound 13_451.
        // Hashing the full maximum-dimension result keeps the golden compact
        // while detecting a failure to discard that out-of-zone word.
        let mut seed = [0; 32];
        seed[..8].copy_from_slice(&6_u64.to_le_bytes());
        let rotation = Rotation::new(MAX_DIMENSION, seed).unwrap();
        let mut rotated: Vec<f32> = (0..MAX_DIMENSION)
            .map(|index| (index % 257) as f32 - 128.0)
            .collect();
        rotation
            .apply_in_place(&mut rotated, Error::invalid_argument)
            .unwrap();

        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for component in rotated {
            for byte in component.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        assert_eq!(hash, 0x2398_08d9_e8ca_5477);
    }
}
