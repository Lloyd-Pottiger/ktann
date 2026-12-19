//! FastScan block layout of one leaf's RaBitQ codes.
//!
//! The layout is derived when a leaf body is decoded into the cache; the
//! persistent Leaf Entry codes stay one value per entry. Entries are grouped
//! into blocks of [`BLOCK`] (the last block is zero-padded). Each block stores
//! its `bits` bit-planes contiguously (`bits` = 2 for `D <= 256`, 1 for
//! `D > 256`), each plane transposed by byte: row byte `p` of entry `j`
//! (bits of dimensions `8p..8p + 8`) lives at
//! `64 * (p / 4) + 16 * (p % 4) + j`, so one 64-byte unit holds four row bytes
//! of all sixteen entries. Every byte then carries two 4-dimension nibbles for
//! table-lookup kernels, and the per-entry factors are stored as columns so
//! bounds vectorize across the block.

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};
use crate::search::grow_within;

use super::sign::{self, SIGN_FACTOR_BYTES, SignFactors};

/// Entries per FastScan block.
pub(crate) const BLOCK: usize = 16;

/// Row bytes per 64-byte unit of a block.
pub(super) const UNIT_ROW_BYTES: usize = 4;

/// Bytes per unit: [`UNIT_ROW_BYTES`] row bytes of every block entry.
pub(super) const UNIT_BYTES: usize = UNIT_ROW_BYTES * BLOCK;

/// Factor columns of one block; padding lanes are zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct BlockFactors {
    pub(crate) center_residual: [f32; BLOCK],
    pub(crate) residual_norm: [f32; BLOCK],
    pub(crate) alpha: [f32; BLOCK],
    pub(crate) center_signs: [f32; BLOCK],
    pub(crate) error_unit: [f32; BLOCK],
    /// Weighted set bit counts `sum_p (1 << p) * ones_p` of each entry
    /// (at most `3 * MAX_DIMENSION`).
    pub(crate) ones: [u32; BLOCK],
}

/// One borrowed block: `bits * row_bytes * BLOCK` transposed code bytes and
/// its factor columns.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SignBlock<'a> {
    pub(crate) codes: &'a [u8],
    pub(crate) factors: &'a BlockFactors,
    pub(crate) bits: u8,
}

/// Every RaBitQ code of one leaf in FastScan blocks.
pub(crate) struct SignBlocks {
    /// Bytes of one entry's single bit-plane (`8 * ceil(D / 64)`).
    row_bytes: usize,
    /// Bit-planes per coordinate (`1` or `2`).
    bits: u8,
    len: usize,
    codes: Box<[u8]>,
    factors: Box<[BlockFactors]>,
}

impl SignBlocks {
    /// Transposes `factors.len()` single-plane rows of `words` sign words each,
    /// without validating them, for 1-bit kernel tests.
    #[cfg(test)]
    pub(crate) fn from_rows(words: usize, bits: &[u64], factors: &[SignFactors]) -> Result<Self> {
        Self::from_plane_rows(words, 1, bits, factors)
    }

    /// Transposes `factors.len()` rows of `planes * words` bit-plane words
    /// each, without validating them, for 1-bit and 2-bit kernel tests.
    #[cfg(test)]
    pub(crate) fn from_plane_rows(
        words: usize,
        planes: u8,
        bits: &[u64],
        factors: &[SignFactors],
    ) -> Result<Self> {
        let mut builder = SignBlocksBuilder::with_bits(words * 64, planes, factors.len());
        let row_words = usize::from(planes) * words;
        for (row, &factor) in bits.chunks_exact(row_words).zip(factors) {
            let bytes: Vec<u8> = row.iter().flat_map(|word| word.to_le_bytes()).collect();
            builder.push_parts(&bytes, factor)?;
        }
        Ok(builder.finish())
    }

    /// Number of entries.
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Number of blocks, `ceil(len / BLOCK)`.
    pub(crate) fn block_count(&self) -> usize {
        self.factors.len()
    }

    /// Borrows block `index`.
    #[inline]
    pub(crate) fn block(&self, index: usize) -> SignBlock<'_> {
        let block_bytes = usize::from(self.bits) * self.row_bytes * BLOCK;
        SignBlock {
            codes: &self.codes[index * block_bytes..(index + 1) * block_bytes],
            factors: &self.factors[index],
            bits: self.bits,
        }
    }

    /// Heap bytes owned by the layout.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.codes.len() + size_of_val(self.factors.as_ref())
    }

    /// Exact byte footprint of a [`SignBlocks`] holding `count` entries of
    /// `dimension`.
    pub(crate) fn estimated_bytes(dimension: usize, count: usize) -> usize {
        let bits = usize::from(sign::bits_for_dimension(dimension));
        let row_bytes = 8 * dimension.div_ceil(64);
        let blocks = count.div_ceil(BLOCK);
        let block_bytes = bits
            .saturating_mul(row_bytes)
            .saturating_mul(BLOCK)
            .saturating_add(size_of::<BlockFactors>());
        blocks.saturating_mul(block_bytes)
    }

    /// Reassembles the bit-plane words of `entry` across all planes.
    #[cfg(test)]
    pub(crate) fn row(&self, entry: usize) -> Vec<u64> {
        let block = self.block(entry / BLOCK);
        let plane_block_bytes = self.row_bytes * BLOCK;
        let words_per_plane = self.row_bytes / 8;
        let mut out = Vec::with_capacity(usize::from(self.bits) * words_per_plane);
        for plane in 0..usize::from(self.bits) {
            let plane_codes =
                &block.codes[plane * plane_block_bytes..(plane + 1) * plane_block_bytes];
            for word in 0..words_per_plane {
                out.push(u64::from_le_bytes(std::array::from_fn(|byte| {
                    plane_codes[byte_offset(word * 8 + byte) + entry % BLOCK]
                })));
            }
        }
        out
    }
}

/// Decodes persistent Leaf Entry codes directly into FastScan blocks.
pub(crate) struct SignBlocksBuilder {
    dimension: usize,
    row_bytes: usize,
    bits: u8,
    len: usize,
    codes: Vec<u8>,
    factors: Vec<BlockFactors>,
}

impl SignBlocksBuilder {
    /// Starts a leaf of `dimension`-wide codes, expecting about `capacity`
    /// entries.
    pub(crate) fn new(dimension: usize, capacity: usize) -> Self {
        Self::with_bits(dimension, sign::bits_for_dimension(dimension), capacity)
    }

    fn with_bits(dimension: usize, bits: u8, capacity: usize) -> Self {
        let row_bytes = 8 * dimension.div_ceil(64);
        let blocks = capacity.div_ceil(BLOCK);
        Self {
            dimension,
            row_bytes,
            bits,
            len: 0,
            codes: Vec::with_capacity(blocks.saturating_mul(usize::from(bits) * row_bytes * BLOCK)),
            factors: Vec::with_capacity(blocks),
        }
    }

    /// Number of entries pushed so far.
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Makes room for the blocks `additional` more entries need, growing
    /// geometrically but never past the blocks of `limit` entries
    /// ([`grow_within`]).
    pub(crate) fn reserve(&mut self, additional: usize, limit: usize) -> Result<()> {
        let blocks = self
            .len
            .checked_add(additional)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?
            .div_ceil(BLOCK)
            .saturating_sub(self.factors.len());
        let block_bytes = usize::from(self.bits) * self.row_bytes * BLOCK;
        let limit_blocks = limit.div_ceil(BLOCK);
        let bytes = |blocks: usize| {
            blocks
                .checked_mul(block_bytes)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
        };
        grow_within(&mut self.codes, bytes(blocks)?, bytes(limit_blocks)?)?;
        grow_within(&mut self.factors, blocks, limit_blocks)
    }

    /// Validates one persistent Leaf Entry code and appends it; corruption
    /// leaves the builder unchanged.
    pub(crate) fn push(&mut self, encoded: &[u8]) -> Result<()> {
        let factors = sign::validate(encoded, self.dimension)?;
        // Little-endian sign words are exactly the row bytes in order.
        self.push_parts(&encoded[SIGN_FACTOR_BYTES..], factors)
    }

    /// Appends one entry from its `bits * row_bytes` bit-plane bytes and factors.
    fn push_parts(&mut self, row: &[u8], factors: SignFactors) -> Result<()> {
        let bits = usize::from(self.bits);
        debug_assert_eq!(row.len(), bits * self.row_bytes);
        let (block, lane) = (self.len / BLOCK, self.len % BLOCK);
        let plane_block_bytes = self.row_bytes * BLOCK;
        let block_bytes = bits * plane_block_bytes;
        if lane == 0 {
            let limit = |error| Error::with_source(ErrorKind::LimitExceeded, error);
            self.codes.try_reserve(block_bytes).map_err(limit)?;
            self.factors.try_reserve(1).map_err(limit)?;
            self.codes.resize(self.codes.len() + block_bytes, 0);
            self.factors.push(BlockFactors::default());
        }
        let out = &mut self.codes[block * block_bytes..(block + 1) * block_bytes];
        let mut weighted_ones = 0_u32;
        for plane in 0..bits {
            let plane_row = &row[plane * self.row_bytes..(plane + 1) * self.row_bytes];
            let plane_out = &mut out[plane * plane_block_bytes..(plane + 1) * plane_block_bytes];
            let mut ones = 0_u32;
            for (p, &byte) in plane_row.iter().enumerate() {
                plane_out[byte_offset(p) + lane] = byte;
                ones += byte.count_ones();
            }
            weighted_ones += ones << plane;
        }
        let column = &mut self.factors[block];
        column.center_residual[lane] = factors.center_residual;
        column.residual_norm[lane] = factors.residual_norm;
        column.alpha[lane] = factors.alpha;
        column.center_signs[lane] = factors.center_signs;
        column.error_unit[lane] = factors.error_unit;
        column.ones[lane] = weighted_ones;
        self.len += 1;
        Ok(())
    }

    /// Freezes the blocks.
    pub(crate) fn finish(self) -> SignBlocks {
        SignBlocks {
            row_bytes: self.row_bytes,
            bits: self.bits,
            len: self.len,
            codes: self.codes.into_boxed_slice(),
            factors: self.factors.into_boxed_slice(),
        }
    }
}

// Weighted set-bit counts (`<= 3 * MAX_DIMENSION`) fit comfortably in `u32`
// and `128 * weighted_ones` fits in `i32`.
const _: () = assert!(128 * 3 * MAX_DIMENSION <= i32::MAX as usize);

/// Offset of lane 0's row byte `p` within a block.
#[inline]
const fn byte_offset(p: usize) -> usize {
    UNIT_BYTES * (p / UNIT_ROW_BYTES) + BLOCK * (p % UNIT_ROW_BYTES)
}
