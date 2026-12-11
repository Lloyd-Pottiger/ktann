//! FastScan block layout of one leaf's sign codes.
//!
//! The layout is derived when a leaf body is decoded into the cache; the
//! persistent Leaf Entry codes stay one value per entry. Entries are grouped
//! into blocks of [`BLOCK`] (the last block is zero-padded). A block stores
//! its sign codes transposed by byte: row byte `p` of entry `j` (sign bits of
//! dimensions `8p..8p + 8`) lives at `64 * (p / 4) + 16 * (p % 4) + j`, so one
//! 64-byte unit holds four row bytes of all sixteen entries. Every byte then
//! carries two 4-dimension nibbles for table-lookup kernels, and the per-entry
//! factors are stored as columns so bounds vectorize across the block.

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Result};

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
    /// Set sign bits of each entry (at most `MAX_DIMENSION`).
    pub(crate) ones: [u16; BLOCK],
}

/// One borrowed block: `row_bytes * BLOCK` transposed code bytes and its
/// factor columns.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SignBlock<'a> {
    pub(crate) codes: &'a [u8],
    pub(crate) factors: &'a BlockFactors,
}

/// Every sign code of one leaf in FastScan blocks.
pub(crate) struct SignBlocks {
    /// Bytes of one entry's sign words (`8 * ceil(D / 64)`).
    row_bytes: usize,
    len: usize,
    codes: Box<[u8]>,
    factors: Box<[BlockFactors]>,
}

impl SignBlocks {
    /// Transposes `factors.len()` rows of `words` sign words each, without
    /// validating them, for kernel tests.
    #[cfg(test)]
    pub(crate) fn from_rows(words: usize, bits: &[u64], factors: &[SignFactors]) -> Result<Self> {
        let mut builder = SignBlocksBuilder::new(words * 64, factors.len());
        for (row, &factor) in bits.chunks_exact(words).zip(factors) {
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
        let block_bytes = self.row_bytes * BLOCK;
        SignBlock {
            codes: &self.codes[index * block_bytes..(index + 1) * block_bytes],
            factors: &self.factors[index],
        }
    }

    /// Heap bytes owned by the layout.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.codes.len() + size_of_val(self.factors.as_ref())
    }

    /// Reassembles the sign words of `entry`.
    #[cfg(test)]
    pub(crate) fn row(&self, entry: usize) -> Vec<u64> {
        let block = self.block(entry / BLOCK);
        (0..self.row_bytes / 8)
            .map(|word| {
                u64::from_le_bytes(std::array::from_fn(|byte| {
                    block.codes[byte_offset(word * 8 + byte) + entry % BLOCK]
                }))
            })
            .collect()
    }
}

/// Decodes persistent Leaf Entry codes directly into FastScan blocks.
pub(crate) struct SignBlocksBuilder {
    dimension: usize,
    row_bytes: usize,
    len: usize,
    codes: Vec<u8>,
    factors: Vec<BlockFactors>,
}

impl SignBlocksBuilder {
    /// Starts a leaf of `dimension`-wide codes, expecting about `capacity`
    /// entries.
    pub(crate) fn new(dimension: usize, capacity: usize) -> Self {
        let row_bytes = 8 * dimension.div_ceil(64);
        let blocks = capacity.div_ceil(BLOCK);
        Self {
            dimension,
            row_bytes,
            len: 0,
            codes: Vec::with_capacity(blocks.saturating_mul(row_bytes * BLOCK)),
            factors: Vec::with_capacity(blocks),
        }
    }

    /// Number of entries pushed so far.
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Validates one persistent Leaf Entry code and appends it; corruption
    /// leaves the builder unchanged.
    pub(crate) fn push(&mut self, encoded: &[u8]) -> Result<()> {
        let factors = sign::validate(encoded, self.dimension)?;
        // Little-endian sign words are exactly the row bytes in order.
        self.push_parts(&encoded[SIGN_FACTOR_BYTES..], factors)
    }

    /// Appends one entry from its `row_bytes` sign bytes and factors.
    fn push_parts(&mut self, row: &[u8], factors: SignFactors) -> Result<()> {
        debug_assert_eq!(row.len(), self.row_bytes);
        let (block, lane) = (self.len / BLOCK, self.len % BLOCK);
        let block_bytes = self.row_bytes * BLOCK;
        if lane == 0 {
            let limit = |error| Error::with_source(ErrorKind::LimitExceeded, error);
            self.codes.try_reserve(block_bytes).map_err(limit)?;
            self.factors.try_reserve(1).map_err(limit)?;
            self.codes.resize(self.codes.len() + block_bytes, 0);
            self.factors.push(BlockFactors::default());
        }
        let out = &mut self.codes[block * block_bytes..(block + 1) * block_bytes];
        let mut ones = 0_u32;
        for (p, &byte) in row.iter().enumerate() {
            out[byte_offset(p) + lane] = byte;
            ones += byte.count_ones();
        }
        let column = &mut self.factors[block];
        column.center_residual[lane] = factors.center_residual;
        column.residual_norm[lane] = factors.residual_norm;
        column.alpha[lane] = factors.alpha;
        column.center_signs[lane] = factors.center_signs;
        column.error_unit[lane] = factors.error_unit;
        // At most `MAX_DIMENSION <= u16::MAX` bits are set.
        column.ones[lane] = ones as u16;
        self.len += 1;
        Ok(())
    }

    /// Freezes the blocks.
    pub(crate) fn finish(self) -> SignBlocks {
        SignBlocks {
            row_bytes: self.row_bytes,
            len: self.len,
            codes: self.codes.into_boxed_slice(),
            factors: self.factors.into_boxed_slice(),
        }
    }
}

// Set-bit counts fit the per-lane `u16`.
const _: () = assert!(MAX_DIMENSION <= u16::MAX as usize);

/// Offset of lane 0's row byte `p` within a block.
#[inline]
const fn byte_offset(p: usize) -> usize {
    UNIT_BYTES * (p / UNIT_ROW_BYTES) + BLOCK * (p % UNIT_ROW_BYTES)
}
