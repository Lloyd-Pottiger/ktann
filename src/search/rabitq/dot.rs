//! Exact integer kernels: FastScan sign-code bit sums and leaf-scan entry
//! points for leaf scanning, and `i8 x i8` dots for centroid-code routing
//! ([`CodeDot`]).
//!
//! A bit sum is `sum(a_i)` over the set bits of one sign row for the `i8`
//! query `a`, i.e. an integer dot with a 0/1 vector. Kernels compute the bit
//! sums of a whole [`BLOCK`](super::blocks::BLOCK) of entries from the
//! transposed block layout and return the exact `i32`s, so bounds are
//! bit-identical across kernels and hosts; only throughput differs.
//! [`DotKernel::detect`] selects the fastest kernel the running CPU supports
//! once per prepared query.
//!
//! Every kernel works on `u_i = a_i + 128` (`1..=255`), recovering
//! `sum(a_i) = sum(u_i) - 128 * ones`:
//! - The portable kernel is safe Rust over byte planes of `u`, whose
//!   per-byte popcounts auto-vectorize (ARM64 NEON `cnt`).
//! - The x86 and ARM64 NEON kernels split `u_i = 16 h_i + l_i` and look up,
//!   per 4-dimension nibble, 16-entry tables of `sum(l)` and `sum(h)` (each at
//!   most 60) with `vpshufb` / `vqtbl1q_u8`, summing bytes before widening to
//!   exact `u16` lanes that are flushed to `u32` well before they could wrap.
//!
//! On `x86_64` and `aarch64` this module also holds runtime-dispatched SIMD
//! kernels: the x86 AVX2 / AVX-512BW and ARM64 NEON bit-sum kernels, the
//! leaf-scan entry points compiled with those target features so the shared
//! bound arithmetic vectorizes, and the AVX2 / AVX-512 VNNI / ARM64 NEON
//! `sdot` centroid-code dots (single-vector and 4-way tiled batch). Bound and
//! probe arithmetic is the same safe Rust on every path (IEEE element-wise
//! operations, no FMA contraction, fixed reduction order), so results stay
//! bit-identical to the portable kernel.

use super::I8CodeRef;
use super::blocks::{BLOCK, SignBlock, UNIT_BYTES, UNIT_ROW_BYTES};
use super::score::{self, BlockBounds, LeafProbe, RaBitQQuery};

/// One leaf-scan implementation, selected once per prepared query.
///
/// The variant is private so that a SIMD kernel can only be obtained after
/// runtime detection proves the CPU supports it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct DotKernel(Isa);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Isa {
    /// Safe byte-plane popcounts for every target.
    Portable,
    /// 128-bit ARM64 NEON `vqtbl1q_u8` table lookups.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// 256-bit `vpshufb` table lookups.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// 512-bit `vpshufb` table lookups.
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Isa {
    /// Every kernel in ascending preference.
    const ALL: &[Self] = &[
        Self::Portable,
        #[cfg(target_arch = "aarch64")]
        Self::Neon,
        #[cfg(target_arch = "x86_64")]
        Self::Avx2,
        #[cfg(target_arch = "x86_64")]
        Self::Avx512,
    ];

    /// Whether the running CPU supports this kernel; `std` caches detection.
    fn is_supported(self) -> bool {
        match self {
            Self::Portable => true,
            #[cfg(target_arch = "aarch64")]
            Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => {
                std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
            }
        }
    }
}

impl DotKernel {
    /// Returns the fastest kernel supported by the running CPU.
    pub(super) fn detect() -> Self {
        let isa = Isa::ALL
            .iter()
            .rev()
            .copied()
            .find(|isa| isa.is_supported());
        Self(isa.unwrap_or(Isa::Portable))
    }

    /// Returns every kernel the running CPU supports, for parity tests.
    #[cfg(test)]
    pub(super) fn supported() -> Vec<Self> {
        Isa::ALL
            .iter()
            .copied()
            .filter(|isa| isa.is_supported())
            .map(Self)
            .collect()
    }

    /// Builds this kernel's lookup tables for a query zero-padded to whole
    /// 64-bit sign words.
    pub(super) fn tables(self, query: &[i8]) -> Vec<u8> {
        debug_assert_eq!(query.len() % 64, 0);
        match self.0 {
            Isa::Portable => portable::byte_planes(query),
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => lut::nibble_tables(query),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::Avx512 => lut::nibble_tables(query),
        }
    }

    /// Returns the exact bit sum of every lane of `block` (padding lanes sum
    /// to zero) for `tables` built by [`Self::tables`].
    #[cfg(test)]
    pub(super) fn block_sums(self, tables: &[u8], block: SignBlock<'_>) -> [i32; BLOCK] {
        match self.0 {
            Isa::Portable => portable::block_sums(tables, block),
            // SAFETY: `detect` or `supported` confirmed NEON.
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => unsafe { aarch64::block_sums_neon(tables, block) },
            // SAFETY: `detect` or `supported` confirmed the target features.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { x86::block_sums_avx2(tables, block) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => unsafe { x86::block_sums_avx512(tables, block) },
        }
    }

    /// Writes the distance bounds of every lane of `block`.
    #[inline]
    pub(super) fn block_bounds(
        self,
        query: &RaBitQQuery,
        probe: LeafProbe,
        block: SignBlock<'_>,
        out: &mut BlockBounds,
    ) {
        match self.0 {
            Isa::Portable => {
                let sums = portable::block_sums(query.tables(), block);
                score::block_bounds(query, probe, &sums, block.factors, block.bits, out);
            }
            // SAFETY: `detect` or `supported` confirmed NEON.
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => unsafe { aarch64::block_bounds_neon(query, probe, block, out) },
            // SAFETY: `detect` or `supported` confirmed the target features.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { x86::block_bounds_avx2(query, probe, block, out) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => unsafe { x86::block_bounds_avx512(query, probe, block, out) },
        }
    }

    /// Computes the per-leaf query terms.
    #[inline]
    pub(super) fn probe(self, query: &RaBitQQuery, center: I8CodeRef<'_>) -> LeafProbe {
        match self.0 {
            Isa::Portable => score::probe(query, center),
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => score::probe(query, center),
            // SAFETY: `detect` or `supported` confirmed the target features.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { x86::probe_avx2(query, center) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => unsafe { x86::probe_avx512(query, center) },
        }
    }
}

mod portable {
    use super::{BLOCK, SignBlock, UNIT_BYTES, UNIT_ROW_BYTES};

    /// Units summed in `u8` counters before widening: each row byte adds at
    /// most 8 per plane, so 7 units (28 bytes) stay below 256.
    const UNITS_PER_FLUSH: usize = 7;

    /// Packs the eight bit planes of `u_i = query[i] + 128` by row byte:
    /// byte `p` of plane `m` holds bit `m` of `u_{8p..8p + 8}`.
    pub(super) fn byte_planes(query: &[i8]) -> Vec<u8> {
        let row_bytes = query.len() / 8;
        let mut planes = vec![0_u8; 8 * row_bytes];
        for (i, &q) in query.iter().enumerate() {
            let biased = (i32::from(q) + 128) as u32;
            for plane in 0..8 {
                planes[plane * row_bytes + i / 8] |= (((biased >> plane) & 1) as u8) << (i % 8);
            }
        }
        planes
    }

    /// Byte-plane popcounts across all bit-planes:
    /// `sum_p 2^p sum(u * b_p) - 128 * weighted_ones`.
    #[inline(always)]
    pub(super) fn block_sums(planes: &[u8], block: SignBlock<'_>) -> [i32; BLOCK] {
        let row_bytes = planes.len() / 8;
        let units = row_bytes / UNIT_ROW_BYTES;
        let plane_block_bytes = row_bytes * BLOCK;
        let mut grand = [0_u32; BLOCK];
        for bit_plane in (0..usize::from(block.bits)).rev() {
            let plane_codes =
                &block.codes[bit_plane * plane_block_bytes..(bit_plane + 1) * plane_block_bytes];
            let mut totals = [0_u32; BLOCK];
            for first in (0..units).step_by(UNITS_PER_FLUSH) {
                let mut counts = [[0_u8; BLOCK]; 8];
                for unit in first..(first + UNITS_PER_FLUSH).min(units) {
                    let codes = &plane_codes[unit * UNIT_BYTES..(unit + 1) * UNIT_BYTES];
                    for (k, lanes) in codes.as_chunks::<BLOCK>().0.iter().enumerate() {
                        let p = unit * UNIT_ROW_BYTES + k;
                        for (plane, counts) in counts.iter_mut().enumerate() {
                            let mask = planes[plane * row_bytes + p];
                            for (count, &byte) in counts.iter_mut().zip(lanes) {
                                *count += (byte & mask).count_ones() as u8;
                            }
                        }
                    }
                }
                for (plane, counts) in counts.iter().enumerate() {
                    for (total, &count) in totals.iter_mut().zip(counts) {
                        *total += u32::from(count) << plane;
                    }
                }
            }
            for (g, &t) in grand.iter_mut().zip(&totals) {
                *g = (*g << 1) + t;
            }
        }
        let mut sums = [0_i32; BLOCK];
        for ((sum, &total), &ones) in sums.iter_mut().zip(&grand).zip(&block.factors.ones) {
            *sum = total as i32 - 128 * (ones as i32);
        }
        sums
    }
}

/// Shared 4-bit nibble lookup tables for x86 (`vpshufb`) and ARM64 NEON
/// (`vqtbl1q_u8`) FastScan kernels.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod lut {
    use super::{BLOCK, UNIT_BYTES, UNIT_ROW_BYTES};

    /// Table bytes per unit: `sum(l)` and `sum(h)` tables for the low- and
    /// high-nibble group of each of the unit's four row bytes.
    pub(super) const TABLE_UNIT_BYTES: usize = 4 * UNIT_BYTES;

    /// Builds per-unit nibble tables. For unit `u` and row byte `k`, the
    /// low-nibble group is `g = 8u + 2k` and the high-nibble group `g + 1`;
    /// `[0, 64)` holds `sum(l)` tables of the low-nibble groups (16 bytes per
    /// `k`), `[64, 128)` their `sum(h)` tables, and `[128, 256)` the same for
    /// the high-nibble groups, matching the 128-bit lanes of the block codes.
    pub(super) fn nibble_tables(query: &[i8]) -> Vec<u8> {
        let units = query.len() / (8 * UNIT_ROW_BYTES);
        let mut tables = vec![0_u8; units * TABLE_UNIT_BYTES];
        for (group, dims) in query.as_chunks::<4>().0.iter().enumerate() {
            let (unit, slot) = (group / 8, group % 8);
            let low = unit * TABLE_UNIT_BYTES + (slot % 2) * 2 * UNIT_BYTES + (slot / 2) * BLOCK;
            let high = low + UNIT_BYTES;
            for nibble in 0..16 {
                let (mut l, mut h) = (0_u8, 0_u8);
                for (bit, &q) in dims.iter().enumerate() {
                    if nibble >> bit & 1 == 1 {
                        let biased = (i16::from(q) + 128) as u8;
                        l += biased & 0x0f;
                        h += biased >> 4;
                    }
                }
                tables[low + nibble] = l;
                tables[high + nibble] = h;
            }
        }
        tables
    }
}

/// ARM64 NEON FastScan kernels; each requires NEON at runtime (callers must
/// check) and reads only within `block.codes` and the query tables.
#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::{
        uint16x8_t, uint32x4_t, vaddq_u8, vaddq_u32, vaddw_high_u8, vaddw_u8, vandq_u8, vdupq_n_u8,
        vdupq_n_u16, vdupq_n_u32, vget_low_u8, vget_low_u16, vld1q_u8, vld1q_u32, vmovl_high_u16,
        vmovl_u16, vqtbl1q_u8, vreinterpretq_s32_u32, vshlq_n_u32, vshrq_n_u8, vst1q_s32,
        vsubq_u32,
    };

    use super::lut::TABLE_UNIT_BYTES;
    use super::{BLOCK, BlockBounds, LeafProbe, RaBitQQuery, SignBlock, UNIT_BYTES};
    use crate::search::rabitq::score;

    /// Units summed in `u16` lanes between `u32` flushes. Each unit holds 4 row
    /// bytes (8 nibbles), adding at most `8 * 60 = 480` per entry, so 136 units
    /// (`65,280`) stay strictly below `u16::MAX`.
    const UNITS_PER_FLUSH: usize = 136;

    /// Folds one flush of `u16` accumulators (`low_lo/low_hi` for entries
    /// `0..8`/`8..16` low nibble sums, `high_lo/high_hi` for high nibble sums)
    /// into `u32` totals `total += low + 16 * high`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn fold_u16(
        total: &mut [uint32x4_t; 4],
        low_lo: uint16x8_t,
        low_hi: uint16x8_t,
        high_lo: uint16x8_t,
        high_hi: uint16x8_t,
    ) {
        let combine = |acc: uint32x4_t, lo: uint32x4_t, hi: uint32x4_t| {
            vaddq_u32(acc, vaddq_u32(lo, vshlq_n_u32::<4>(hi)))
        };
        total[0] = combine(
            total[0],
            vmovl_u16(vget_low_u16(low_lo)),
            vmovl_u16(vget_low_u16(high_lo)),
        );
        total[1] = combine(total[1], vmovl_high_u16(low_lo), vmovl_high_u16(high_lo));
        total[2] = combine(
            total[2],
            vmovl_u16(vget_low_u16(low_hi)),
            vmovl_u16(vget_low_u16(high_hi)),
        );
        total[3] = combine(total[3], vmovl_high_u16(low_hi), vmovl_high_u16(high_hi));
    }

    /// # Safety
    ///
    /// The CPU must support ARM64 NEON. Sums are exact when `tables` come from
    /// [`super::lut::nibble_tables`] for the block's padded dimension; reads
    /// stay within both slices for any lengths.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn block_sums_neon(tables: &[u8], block: SignBlock<'_>) -> [i32; BLOCK] {
        let bits = usize::from(block.bits);
        let plane_bytes = block.codes.len() / bits;
        debug_assert_eq!(tables.len(), 4 * plane_bytes);
        let units = (plane_bytes / UNIT_BYTES).min(tables.len() / TABLE_UNIT_BYTES);
        let tables_ptr = tables.as_ptr();
        let nibble = vdupq_n_u8(0x0f);
        let zero16 = vdupq_n_u16(0);
        let zero32 = vdupq_n_u32(0);
        let mut grand = [zero32; 4];

        for bit_plane in (0..bits).rev() {
            // SAFETY: `bit_plane < bits` and `bits * plane_bytes <= block.codes.len()`.
            let codes = unsafe { block.codes.as_ptr().add(bit_plane * plane_bytes) };
            let mut total = [zero32; 4];
            for first in (0..units).step_by(UNITS_PER_FLUSH) {
                let (mut low_lo, mut low_hi, mut high_lo, mut high_hi) =
                    (zero16, zero16, zero16, zero16);
                for unit in first..(first + UNITS_PER_FLUSH).min(units) {
                    let code_base = unit * UNIT_BYTES;
                    let table_base = unit * TABLE_UNIT_BYTES;
                    // Accumulate pairs of row bytes in `u8` (max `4 * 60 = 240 <= 255`)
                    // before widening into `u16` accumulators.
                    let mut pair_l = [vdupq_n_u8(0); 2];
                    let mut pair_h = [vdupq_n_u8(0); 2];
                    for half in 0..2 {
                        let k0 = half * 2;
                        let k1 = k0 + 1;
                        // SAFETY: `unit < units` bounds every `code_base + k * 16`
                        // within `plane_bytes` and every `table_base + offset`
                        // within `tables.len()`.
                        let (c0, tl0, th0, tl0_hi, th0_hi, c1, tl1, th1, tl1_hi, th1_hi) = unsafe {
                            let c0 = vld1q_u8(codes.add(code_base + k0 * BLOCK));
                            let t0 = tables_ptr.add(table_base + k0 * BLOCK);
                            let c1 = vld1q_u8(codes.add(code_base + k1 * BLOCK));
                            let t1 = tables_ptr.add(table_base + k1 * BLOCK);
                            (
                                c0,
                                vld1q_u8(t0),
                                vld1q_u8(t0.add(64)),
                                vld1q_u8(t0.add(128)),
                                vld1q_u8(t0.add(192)),
                                c1,
                                vld1q_u8(t1),
                                vld1q_u8(t1.add(64)),
                                vld1q_u8(t1.add(128)),
                                vld1q_u8(t1.add(192)),
                            )
                        };
                        let lo0 = vandq_u8(c0, nibble);
                        let hi0 = vshrq_n_u8::<4>(c0);
                        let lo1 = vandq_u8(c1, nibble);
                        let hi1 = vshrq_n_u8::<4>(c1);
                        pair_l[half] = vaddq_u8(
                            vaddq_u8(vqtbl1q_u8(tl0, lo0), vqtbl1q_u8(tl0_hi, hi0)),
                            vaddq_u8(vqtbl1q_u8(tl1, lo1), vqtbl1q_u8(tl1_hi, hi1)),
                        );
                        pair_h[half] = vaddq_u8(
                            vaddq_u8(vqtbl1q_u8(th0, lo0), vqtbl1q_u8(th0_hi, hi0)),
                            vaddq_u8(vqtbl1q_u8(th1, lo1), vqtbl1q_u8(th1_hi, hi1)),
                        );
                    }
                    low_lo = vaddw_u8(low_lo, vget_low_u8(pair_l[0]));
                    low_lo = vaddw_u8(low_lo, vget_low_u8(pair_l[1]));
                    low_hi = vaddw_high_u8(low_hi, pair_l[0]);
                    low_hi = vaddw_high_u8(low_hi, pair_l[1]);
                    high_lo = vaddw_u8(high_lo, vget_low_u8(pair_h[0]));
                    high_lo = vaddw_u8(high_lo, vget_low_u8(pair_h[1]));
                    high_hi = vaddw_high_u8(high_hi, pair_h[0]);
                    high_hi = vaddw_high_u8(high_hi, pair_h[1]);
                }
                fold_u16(&mut total, low_lo, low_hi, high_lo, high_hi);
            }
            for (g, t) in grand.iter_mut().zip(total) {
                *g = vaddq_u32(vshlq_n_u32::<1>(*g), t);
            }
        }

        let mut sums = [0_i32; BLOCK];
        for (i, &g) in grand.iter().enumerate() {
            // SAFETY: `i < 4` keeps 4-element `u32`/`i32` vector loads and
            // stores inside the 16-element `ones` and `sums` arrays.
            unsafe {
                let ones = vld1q_u32(block.factors.ones.as_ptr().add(4 * i));
                let diff = vsubq_u32(g, vshlq_n_u32::<7>(ones));
                vst1q_s32(sums.as_mut_ptr().add(4 * i), vreinterpretq_s32_u32(diff));
            }
        }
        sums
    }

    /// Leaf-scan entry point compiled with ARM64 NEON.
    ///
    /// # Safety
    ///
    /// The CPU must support ARM64 NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn block_bounds_neon(
        query: &RaBitQQuery,
        probe: LeafProbe,
        block: SignBlock<'_>,
        out: &mut BlockBounds,
    ) {
        // SAFETY: this function's contract.
        let sums = unsafe { block_sums_neon(query.tables(), block) };
        score::block_bounds(query, probe, &sums, block.factors, block.bits, out);
    }
}

/// x86 SIMD kernels; each requires its target features at runtime (callers
/// must check) and reads only within `block.codes` and the query tables.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::{
        __m256i, __m512i, _mm256_add_epi8, _mm256_add_epi16, _mm256_add_epi32, _mm256_and_si256,
        _mm256_castsi256_si128, _mm256_cvtepu16_epi32, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_set1_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_slli_epi16, _mm256_slli_epi32, _mm256_srli_epi16,
        _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_epi32, _mm256_unpackhi_epi32,
        _mm256_unpacklo_epi32, _mm512_add_epi8, _mm512_add_epi16, _mm512_add_epi32,
        _mm512_and_si512, _mm512_castsi512_si256, _mm512_cvtepu16_epi32, _mm512_extracti64x4_epi64,
        _mm512_loadu_si512, _mm512_set1_epi8, _mm512_setzero_si512, _mm512_shuffle_epi8,
        _mm512_slli_epi16, _mm512_srli_epi16, _mm512_sub_epi16,
    };

    use super::lut::TABLE_UNIT_BYTES;
    use super::{BLOCK, BlockBounds, I8CodeRef, LeafProbe, RaBitQQuery, SignBlock, UNIT_BYTES};
    use crate::search::rabitq::score;

    /// Byte sums added per `u16` lane between flushes. Each step adds at most
    /// `4 * 60 = 240` to a byte, so 256 steps stay below `u16::MAX`.
    const STEPS_PER_FLUSH: usize = 256;

    /// Folds one flush of `u16` byte-pair accumulators of a 256-bit register
    /// into `u32` totals. `even` holds `sum(byte 2i) + 256 * sum(byte 2i + 1)`
    /// modulo `2^16` and `odd` holds `sum(byte 2i + 1)`; byte `b` of each
    /// 128-bit lane is entry `b`, so `u16` lane `i` of a 128-bit lane covers
    /// entries `2i` and `2i + 1`. Returns the even- and odd-entry totals with
    /// both 128-bit lanes added together.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn fold256(even: __m256i, odd: __m256i) -> (__m256i, __m256i) {
        let even = _mm256_sub_epi16(even, _mm256_slli_epi16::<8>(odd));
        let widen = |value: __m256i| {
            _mm256_add_epi32(
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(value)),
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(value)),
            )
        };
        (widen(even), widen(odd))
    }

    /// [`fold256`] for a 512-bit register, whose four 128-bit lanes cover the
    /// same entries.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn fold512(even: __m512i, odd: __m512i) -> (__m256i, __m256i) {
        let even = _mm512_sub_epi16(even, _mm512_slli_epi16::<8>(odd));
        let widen = |value: __m512i| {
            let halves = _mm512_add_epi32(
                _mm512_cvtepu16_epi32(_mm512_castsi512_si256(value)),
                _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(value)),
            );
            _mm256_add_epi32(
                _mm512_castsi512_si256(halves),
                _mm512_extracti64x4_epi64::<1>(halves),
            )
        };
        (widen(even), widen(odd))
    }

    /// Adds `16 * high + low` to `total`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn combine(total: __m256i, low: __m256i, high: __m256i) -> __m256i {
        _mm256_add_epi32(total, _mm256_add_epi32(low, _mm256_slli_epi32::<4>(high)))
    }

    /// Interleaves even- and odd-entry totals of `sum(u * c)` into entry
    /// order and subtracts `128 * weighted_ones`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn finish256(even: __m256i, odd: __m256i, ones: &[u32; BLOCK]) -> [i32; BLOCK] {
        let first = _mm256_unpacklo_epi32(even, odd);
        let second = _mm256_unpackhi_epi32(even, odd);
        // SAFETY: the two 32-byte loads read exactly `ones`.
        let (ones_lo, ones_hi) = unsafe {
            (
                _mm256_loadu_si256(ones.as_ptr().cast::<__m256i>()),
                _mm256_loadu_si256(ones.as_ptr().add(8).cast::<__m256i>()),
            )
        };
        let low = _mm256_sub_epi32(
            _mm256_permute2x128_si256::<0x20>(first, second),
            _mm256_slli_epi32::<7>(ones_lo),
        );
        let high = _mm256_sub_epi32(
            _mm256_permute2x128_si256::<0x31>(first, second),
            _mm256_slli_epi32::<7>(ones_hi),
        );
        let mut sums = [0_i32; BLOCK];
        // SAFETY: the two 32-byte stores fill exactly `sums`.
        unsafe {
            _mm256_storeu_si256(sums.as_mut_ptr().cast::<__m256i>(), low);
            _mm256_storeu_si256(sums.as_mut_ptr().add(8).cast::<__m256i>(), high);
        }
        sums
    }

    /// # Safety
    ///
    /// The CPU must support AVX2. Sums are exact when `tables` come from
    /// [`super::lut::nibble_tables`] for the block's padded dimension; reads stay within
    /// both slices for any lengths.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn block_sums_avx2(tables: &[u8], block: SignBlock<'_>) -> [i32; BLOCK] {
        let bits = usize::from(block.bits);
        let plane_bytes = block.codes.len() / bits;
        debug_assert_eq!(tables.len(), 4 * plane_bytes);
        let units = (plane_bytes / UNIT_BYTES).min(tables.len() / TABLE_UNIT_BYTES);
        let tables_ptr = tables.as_ptr();
        let nibble = _mm256_set1_epi8(0x0f);
        let zero = _mm256_setzero_si256();
        let (mut grand_even, mut grand_odd) = (zero, zero);
        for bit_plane in (0..bits).rev() {
            // SAFETY: `bit_plane < bits` and `bits * plane_bytes <= block.codes.len()`.
            let codes = unsafe { block.codes.as_ptr().add(bit_plane * plane_bytes) };
            let (mut total_even, mut total_odd) = (zero, zero);
            for first in (0..units).step_by(STEPS_PER_FLUSH) {
                let (mut low_even, mut low_odd, mut high_even, mut high_odd) =
                    (zero, zero, zero, zero);
                for unit in first..(first + STEPS_PER_FLUSH).min(units) {
                    let (mut l, mut h) = (zero, zero);
                    for half in 0..2 {
                        let offset = unit * UNIT_BYTES + half * 32;
                        let table = unit * TABLE_UNIT_BYTES + half * 32;
                        // SAFETY: `unit < units` bounds the unit by both
                        // `plane_bytes / 64` and `tables.len() / 256`, so
                        // every 32-byte read stays inside its slice.
                        let (c, tl, th, tl_hi, th_hi) = unsafe {
                            (
                                _mm256_loadu_si256(codes.add(offset).cast::<__m256i>()),
                                _mm256_loadu_si256(tables_ptr.add(table).cast::<__m256i>()),
                                _mm256_loadu_si256(tables_ptr.add(table + 64).cast::<__m256i>()),
                                _mm256_loadu_si256(tables_ptr.add(table + 128).cast::<__m256i>()),
                                _mm256_loadu_si256(tables_ptr.add(table + 192).cast::<__m256i>()),
                            )
                        };
                        let lo = _mm256_and_si256(c, nibble);
                        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(c), nibble);
                        l = _mm256_add_epi8(
                            l,
                            _mm256_add_epi8(
                                _mm256_shuffle_epi8(tl, lo),
                                _mm256_shuffle_epi8(tl_hi, hi),
                            ),
                        );
                        h = _mm256_add_epi8(
                            h,
                            _mm256_add_epi8(
                                _mm256_shuffle_epi8(th, lo),
                                _mm256_shuffle_epi8(th_hi, hi),
                            ),
                        );
                    }
                    low_even = _mm256_add_epi16(low_even, l);
                    low_odd = _mm256_add_epi16(low_odd, _mm256_srli_epi16::<8>(l));
                    high_even = _mm256_add_epi16(high_even, h);
                    high_odd = _mm256_add_epi16(high_odd, _mm256_srli_epi16::<8>(h));
                }
                let (low_even, low_odd) = fold256(low_even, low_odd);
                let (high_even, high_odd) = fold256(high_even, high_odd);
                total_even = combine(total_even, low_even, high_even);
                total_odd = combine(total_odd, low_odd, high_odd);
            }
            grand_even = _mm256_add_epi32(_mm256_slli_epi32::<1>(grand_even), total_even);
            grand_odd = _mm256_add_epi32(_mm256_slli_epi32::<1>(grand_odd), total_odd);
        }
        finish256(grand_even, grand_odd, &block.factors.ones)
    }

    /// # Safety
    ///
    /// The CPU must support AVX-512F and AVX-512BW. Sums are exact when
    /// `tables` come from [`super::lut::nibble_tables`] for the block's padded dimension
    /// (always a whole number of unit pairs); reads stay within both slices
    /// for any lengths.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn block_sums_avx512(tables: &[u8], block: SignBlock<'_>) -> [i32; BLOCK] {
        let bits = usize::from(block.bits);
        let plane_bytes = block.codes.len() / bits;
        debug_assert_eq!(tables.len(), 4 * plane_bytes);
        let units = (plane_bytes / UNIT_BYTES).min(tables.len() / TABLE_UNIT_BYTES);
        debug_assert_eq!(units % 2, 0);
        let tables_ptr = tables.as_ptr();
        let nibble = _mm512_set1_epi8(0x0f);
        let pairs = units / 2;
        let zero = _mm512_setzero_si512();
        let (mut grand_even, mut grand_odd) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for bit_plane in (0..bits).rev() {
            // SAFETY: `bit_plane < bits` and `bits * plane_bytes <= block.codes.len()`.
            let codes = unsafe { block.codes.as_ptr().add(bit_plane * plane_bytes) };
            let (mut total_even, mut total_odd) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for first in (0..pairs).step_by(STEPS_PER_FLUSH) {
                let (mut low_even, mut low_odd, mut high_even, mut high_odd) =
                    (zero, zero, zero, zero);
                for pair in first..(first + STEPS_PER_FLUSH).min(pairs) {
                    let (mut l, mut h) = (zero, zero);
                    for unit in [2 * pair, 2 * pair + 1] {
                        let table = unit * TABLE_UNIT_BYTES;
                        // SAFETY: `unit < 2 * pairs <= units` bounds the unit by
                        // both `plane_bytes / 64` and `tables.len() / 256`,
                        // so every 64-byte read stays inside its slice.
                        let (c, tl, th, tl_hi, th_hi) = unsafe {
                            (
                                _mm512_loadu_si512(codes.add(unit * UNIT_BYTES).cast::<__m512i>()),
                                _mm512_loadu_si512(tables_ptr.add(table).cast::<__m512i>()),
                                _mm512_loadu_si512(tables_ptr.add(table + 64).cast::<__m512i>()),
                                _mm512_loadu_si512(tables_ptr.add(table + 128).cast::<__m512i>()),
                                _mm512_loadu_si512(tables_ptr.add(table + 192).cast::<__m512i>()),
                            )
                        };
                        let lo = _mm512_and_si512(c, nibble);
                        let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(c), nibble);
                        l = _mm512_add_epi8(
                            l,
                            _mm512_add_epi8(
                                _mm512_shuffle_epi8(tl, lo),
                                _mm512_shuffle_epi8(tl_hi, hi),
                            ),
                        );
                        h = _mm512_add_epi8(
                            h,
                            _mm512_add_epi8(
                                _mm512_shuffle_epi8(th, lo),
                                _mm512_shuffle_epi8(th_hi, hi),
                            ),
                        );
                    }
                    low_even = _mm512_add_epi16(low_even, l);
                    low_odd = _mm512_add_epi16(low_odd, _mm512_srli_epi16::<8>(l));
                    high_even = _mm512_add_epi16(high_even, h);
                    high_odd = _mm512_add_epi16(high_odd, _mm512_srli_epi16::<8>(h));
                }
                let (low_even, low_odd) = fold512(low_even, low_odd);
                let (high_even, high_odd) = fold512(high_even, high_odd);
                total_even = combine(total_even, low_even, high_even);
                total_odd = combine(total_odd, low_odd, high_odd);
            }
            grand_even = _mm256_add_epi32(_mm256_slli_epi32::<1>(grand_even), total_even);
            grand_odd = _mm256_add_epi32(_mm256_slli_epi32::<1>(grand_odd), total_odd);
        }
        finish256(grand_even, grand_odd, &block.factors.ones)
    }

    /// Leaf-scan entry point compiled with AVX2 so the shared bound
    /// arithmetic runs on 256-bit vectors.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn block_bounds_avx2(
        query: &RaBitQQuery,
        probe: LeafProbe,
        block: SignBlock<'_>,
        out: &mut BlockBounds,
    ) {
        // SAFETY: this function's contract.
        let sums = unsafe { block_sums_avx2(query.tables(), block) };
        score::block_bounds(query, probe, &sums, block.factors, block.bits, out);
    }

    /// Leaf-scan entry point compiled with AVX-512 so the shared bound
    /// arithmetic runs on 512-bit vectors.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F and AVX-512BW.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn block_bounds_avx512(
        query: &RaBitQQuery,
        probe: LeafProbe,
        block: SignBlock<'_>,
        out: &mut BlockBounds,
    ) {
        // SAFETY: this function's contract.
        let sums = unsafe { block_sums_avx512(query.tables(), block) };
        score::block_bounds(query, probe, &sums, block.factors, block.bits, out);
    }

    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn probe_avx2(query: &RaBitQQuery, center: I8CodeRef<'_>) -> LeafProbe {
        score::probe(query, center)
    }

    /// # Safety
    ///
    /// The CPU must support AVX-512F.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn probe_avx512(query: &RaBitQQuery, center: I8CodeRef<'_>) -> LeafProbe {
        score::probe(query, center)
    }
}

/// Exact `i8 × i8 -> i32` dots for centroid codes, selected once per prepared
/// [`CentroidQuery`](super::centroid::CentroidQuery).
///
/// Every kernel returns the exact integer dot of two codes with components in
/// `[-127, 127]`, so routing distances are bit-identical across kernels and
/// hosts. Runtime detection dispatches to x86 AVX2 (`vpmaddubsw`), x86
/// AVX-512 VNNI (`vpdpbusd`), ARM64 NEON `dotprod` (`sdot`), or the portable
/// scalar fallback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct CodeDot(CodeIsa);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CodeIsa {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "aarch64")]
    NeonDotprod,
}

impl CodeIsa {
    /// Every kernel in ascending preference.
    const ALL: &[Self] = &[
        Self::Portable,
        #[cfg(target_arch = "x86_64")]
        Self::Avx2,
        #[cfg(target_arch = "x86_64")]
        Self::Avx512Vnni,
        #[cfg(target_arch = "aarch64")]
        Self::NeonDotprod,
    ];

    fn is_supported(self) -> bool {
        match self {
            Self::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => {
                std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vnni")
            }
            #[cfg(target_arch = "aarch64")]
            Self::NeonDotprod => std::arch::is_aarch64_feature_detected!("dotprod"),
        }
    }
}

impl CodeDot {
    /// Returns the fastest kernel supported by the running CPU.
    pub(super) fn detect() -> Self {
        let isa = CodeIsa::ALL
            .iter()
            .rev()
            .copied()
            .find(|isa| isa.is_supported());
        Self(isa.unwrap_or(CodeIsa::Portable))
    }

    /// Returns every kernel the running CPU supports, for parity tests.
    #[cfg(test)]
    pub(super) fn supported() -> Vec<Self> {
        CodeIsa::ALL
            .iter()
            .copied()
            .filter(|isa| isa.is_supported())
            .map(Self)
            .collect()
    }

    /// Returns the exact dot of `left` (whose element sum is precomputed in
    /// `left_sum`) with `right`, avoiding the per-call `sum(left)` pass on
    /// AVX-512 VNNI.
    #[inline(always)]
    pub(super) fn dot_with_left_sum(self, left: &[i8], left_sum: i32, right: &[i8]) -> i32 {
        debug_assert_eq!(left.len(), right.len());
        #[cfg(not(target_arch = "x86_64"))]
        let _ = left_sum;
        match self.0 {
            CodeIsa::Portable => dot_scalar(left, right),
            // SAFETY: `detect` or `supported` confirmed AVX2.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx2 => unsafe { code_x86::dot_avx2(left, right) },
            // SAFETY: `detect` or `supported` confirmed AVX-512F/BW/VNNI.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx512Vnni => unsafe {
                code_x86::dot_avx512_vnni_biased(left, 128 * left_sum, right)
            },
            // SAFETY: `detect` or `supported` confirmed ARM64 `dotprod`.
            #[cfg(target_arch = "aarch64")]
            CodeIsa::NeonDotprod => unsafe { code_aarch64::dot_neon_dotprod(left, right) },
        }
    }

    /// Computes exact integer dots of `left` against `out.len()` contiguous
    /// centroid codes packed in `rights` (`rights.len() == out.len() * left.len()`),
    /// using 4-way tiled SIMD loops that amortize query loads across four
    /// centroids.
    #[inline]
    pub(super) fn dot_batch(self, left: &[i8], left_sum: i32, rights: &[i8], out: &mut [i32]) {
        let dim = left.len();
        let n = out.len();
        debug_assert_eq!(rights.len(), n.saturating_mul(dim));
        if n == 0 {
            return;
        }
        if dim == 0 {
            out.fill(0);
            return;
        }
        let n = n.min(rights.len() / dim);
        let out = &mut out[..n];
        let rights = &rights[..n * dim];
        #[cfg(not(target_arch = "x86_64"))]
        let _ = left_sum;
        match self.0 {
            CodeIsa::Portable => dot_batch_scalar(left, rights, out),
            // SAFETY: `detect` or `supported` confirmed AVX2.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx2 => unsafe { code_x86::dot_batch_avx2(left, rights, out) },
            // SAFETY: `detect` or `supported` confirmed AVX-512F/BW/VNNI.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx512Vnni => unsafe {
                code_x86::dot_batch_avx512_vnni(left, 128 * left_sum, rights, out)
            },
            // SAFETY: `detect` or `supported` confirmed ARM64 `dotprod`.
            #[cfg(target_arch = "aarch64")]
            CodeIsa::NeonDotprod => unsafe {
                code_aarch64::dot_batch_neon_dotprod(left, rights, out)
            },
        }
    }

    /// Computes exact integer dots of `left` against `indices.len()` centroid
    /// codes selected from row-major `rights` (`rows * left.len()`), using
    /// 4-way tiled SIMD loops that amortize query loads across four indexed
    /// centroids.
    ///
    /// # Panics
    ///
    /// Panics if any index in `indices[..out.len().min(indices.len())]` is out
    /// of bounds for `rights.len() / left.len()` (when `left.len() > 0`).
    #[inline]
    pub(super) fn dot_batch_indexed(
        self,
        left: &[i8],
        left_sum: i32,
        rights: &[i8],
        indices: &[u32],
        out: &mut [i32],
    ) {
        let dim = left.len();
        let n = out.len().min(indices.len());
        if n == 0 {
            return;
        }
        if dim == 0 {
            out[..n].fill(0);
            return;
        }
        let rows = rights.len() / dim;
        let indices = &indices[..n];
        let out = &mut out[..n];
        assert!(
            indices.iter().all(|&idx| (idx as usize) < rows),
            "dot_batch_indexed index out of bounds"
        );
        #[cfg(not(target_arch = "x86_64"))]
        let _ = left_sum;
        match self.0 {
            CodeIsa::Portable => dot_batch_indexed_scalar(left, rights, indices, out),
            // SAFETY: `detect` or `supported` confirmed AVX2 and every index is
            // verified `< rights.len() / dim` above.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx2 => unsafe {
                code_x86::dot_batch_indexed_avx2(left, rights, indices, out)
            },
            // SAFETY: `detect` or `supported` confirmed AVX-512F/BW/VNNI and
            // every index is verified `< rights.len() / dim` above.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx512Vnni => unsafe {
                code_x86::dot_batch_indexed_avx512_vnni(left, 128 * left_sum, rights, indices, out)
            },
            // SAFETY: `detect` or `supported` confirmed ARM64 `dotprod` and
            // every index is verified `< rights.len() / dim` above.
            #[cfg(target_arch = "aarch64")]
            CodeIsa::NeonDotprod => unsafe {
                code_aarch64::dot_batch_indexed_neon_dotprod(left, rights, indices, out)
            },
        }
    }

    /// Returns the kernel for `U4` codes of `dim` dimensions. The SIMD kernels
    /// need one full block per row, which every persistent code (`D > 256`) has.
    #[inline(always)]
    const fn u4_isa(self, dim: usize) -> CodeIsa {
        if dim < 128 { CodeIsa::Portable } else { self.0 }
    }

    /// Returns the exact integer dot `sum(left_i * g_i)` against one canonical
    /// `U4` packed centroid (`g_i = 2 u_i - 15`, or all-zero when
    /// `right_code_norm_squared == 0`).
    #[inline(always)]
    pub(super) fn dot_u4_with_left_sum(
        self,
        left: &[i8],
        left_sum: i32,
        right_packed: &[u8],
        right_code_norm_squared: u32,
    ) -> i32 {
        assert_eq!(
            right_packed.len(),
            left.len().div_ceil(2),
            "U4 packed length must match left.len().div_ceil(2)"
        );
        if right_code_norm_squared == 0 {
            return 0;
        }
        let raw = match self.u4_isa(left.len()) {
            CodeIsa::Portable => dot_u4_raw_scalar(left, right_packed),
            // SAFETY: `detect` or `supported` confirmed AVX2 and
            // `right_packed.len() == left.len().div_ceil(2)` is asserted above.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx2 => unsafe {
                code_x86::dot_u4_raw_avx2(&U4Query::new(left), right_packed)
            },
            // SAFETY: `detect` or `supported` confirmed AVX-512F/BW/VNNI and
            // `right_packed.len() == left.len().div_ceil(2)` is asserted above.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx512Vnni => unsafe {
                code_x86::dot_u4_raw_avx512_vnni(&U4Query::new(left), right_packed)
            },
            // SAFETY: `detect` or `supported` confirmed ARM64 `dotprod` and
            // `right_packed.len() == left.len().div_ceil(2)` is asserted above.
            #[cfg(target_arch = "aarch64")]
            CodeIsa::NeonDotprod => unsafe {
                code_aarch64::dot_u4_raw_neon_dotprod(&U4Query::new(left), right_packed)
            },
        };
        finish_u4_dot(raw, left_sum, right_code_norm_squared)
    }

    /// Computes exact integer dots `sum(left_i * g_i)` against `out.len()`
    /// contiguous canonical `U4` packed centroids (`rights_packed.len() ==
    /// out.len() * left.len().div_ceil(2)`), using 4-way tiled SIMD loops.
    #[inline]
    pub(super) fn dot_batch_u4(
        self,
        left: &[i8],
        left_sum: i32,
        rights_packed: &[u8],
        code_norms: &[u32],
        out: &mut [i32],
    ) {
        let dim = left.len();
        let row_bytes = dim.div_ceil(2);
        let n = out.len();
        debug_assert_eq!(rights_packed.len(), n.saturating_mul(row_bytes));
        debug_assert_eq!(code_norms.len(), n);
        if n == 0 {
            return;
        }
        if dim == 0 {
            out.fill(0);
            return;
        }
        let n = n.min(rights_packed.len() / row_bytes).min(code_norms.len());
        let out = &mut out[..n];
        let rights_packed = &rights_packed[..n * row_bytes];
        let code_norms = &code_norms[..n];
        match self.u4_isa(dim) {
            CodeIsa::Portable => {
                dot_batch_u4_scalar(left, left_sum, rights_packed, code_norms, out);
            }
            // SAFETY: `detect` or `supported` confirmed AVX2.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx2 => unsafe {
                code_x86::dot_batch_u4_avx2(left, left_sum, rights_packed, code_norms, out);
            },
            // SAFETY: `detect` or `supported` confirmed AVX-512F/BW/VNNI.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx512Vnni => unsafe {
                code_x86::dot_batch_u4_avx512_vnni(left, left_sum, rights_packed, code_norms, out);
            },
            // SAFETY: `detect` or `supported` confirmed ARM64 `dotprod`.
            #[cfg(target_arch = "aarch64")]
            CodeIsa::NeonDotprod => unsafe {
                code_aarch64::dot_batch_u4_neon_dotprod(
                    left,
                    left_sum,
                    rights_packed,
                    code_norms,
                    out,
                );
            },
        }
    }
}

#[inline(always)]
const fn finish_u4_dot(raw_unsigned_dot: i32, left_sum: i32, right_code_norm_squared: u32) -> i32 {
    if right_code_norm_squared == 0 {
        0
    } else {
        2 * raw_unsigned_dot - 15 * left_sum
    }
}

#[inline(always)]
fn dot_scalar(left: &[i8], right: &[i8]) -> i32 {
    left.iter()
        .zip(right)
        .map(|(&l, &r)| i32::from(l) * i32::from(r))
        .sum()
}

fn dot_batch_scalar(left: &[i8], rights: &[i8], out: &mut [i32]) {
    let dim = left.len();
    for (slot, right) in out.iter_mut().zip(rights.chunks_exact(dim)) {
        *slot = dot_scalar(left, right);
    }
}

fn dot_batch_indexed_scalar(left: &[i8], rights: &[i8], indices: &[u32], out: &mut [i32]) {
    let dim = left.len();
    for (slot, &idx) in out.iter_mut().zip(indices) {
        let start = idx as usize * dim;
        *slot = dot_scalar(left, &rights[start..start + dim]);
    }
}

/// Query dimensions scored against one 64-byte block of a packed `U4` row: the
/// first half meets the low nibbles, the second half the high nibbles.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
type U4QueryBlock = [i8; 128];

/// An `i8` query arranged for the SIMD `U4` kernels, prepared once per call.
///
/// A row stores its trailing `dim % 128` dimensions as sequential pairs. The
/// kernels score them as one more block over the *last* 64 bytes of the row,
/// so every load stays inside the row without masking. That block overlaps the
/// preceding one, whose dimensions `tail` cancels with zeros.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct U4Query<'a> {
    blocks: &'a [U4QueryBlock],
    tail: Option<U4QueryBlock>,
    /// Packed bytes per row, at least 64.
    row_bytes: usize,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl<'a> U4Query<'a> {
    /// Requires `left.len() >= 128`, so that a row holds a whole block.
    #[inline(always)]
    fn new(left: &'a [i8]) -> Self {
        let (blocks, rest) = left.as_chunks();
        assert!(!blocks.is_empty(), "SIMD U4 kernels need one full block");
        let tail = (!rest.is_empty()).then(|| {
            // Right-align the pairs to the row end; an odd dimension leaves a
            // zero against the padding nibble.
            let mut pairs = [[0_i8; 2]; 64];
            let start = 128 - rest.len().next_multiple_of(2);
            pairs.as_flattened_mut()[start..][..rest.len()].copy_from_slice(rest);
            let mut tail = [0_i8; 128];
            let (low, high) = tail.split_at_mut(64);
            for ((low, high), pair) in low.iter_mut().zip(high).zip(pairs) {
                [*low, *high] = pair;
            }
            tail
        });
        Self {
            blocks,
            tail,
            row_bytes: left.len().div_ceil(2),
        }
    }

    /// Calls `step` with every query block and the offset of its 64 packed
    /// bytes, which end at or before `row_bytes`.
    #[inline(always)]
    fn for_each_block(&self, mut step: impl FnMut(&U4QueryBlock, usize)) {
        for (index, block) in self.blocks.iter().enumerate() {
            step(block, index * 64);
        }
        if let Some(tail) = &self.tail {
            step(tail, self.row_bytes - 64);
        }
    }
}

/// Exact `sum(left_i * u_i)` over a complete canonical `U4` code.
fn dot_u4_raw_scalar(left: &[i8], packed: &[u8]) -> i32 {
    let mut sum = 0_i32;
    super::codec::for_each_u4_nibble(packed, left.len(), |coord, u| {
        sum += i32::from(left[coord]) * i32::from(u);
    });
    sum
}

fn dot_batch_u4_scalar(
    left: &[i8],
    left_sum: i32,
    rights_packed: &[u8],
    code_norms: &[u32],
    out: &mut [i32],
) {
    let row_bytes = left.len().div_ceil(2);
    for ((slot, right), &norm) in out
        .iter_mut()
        .zip(rights_packed.chunks_exact(row_bytes))
        .zip(code_norms)
    {
        *slot = if norm == 0 {
            0
        } else {
            finish_u4_dot(dot_u4_raw_scalar(left, right), left_sum, norm)
        };
    }
}

/// 4-way tiled `i8` batch driver expanded inside each `#[target_feature]`
/// wrapper so SIMD calls keep exact target-feature boundaries.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! tile4_i8 {
    (contiguous, $left:expr, $rights:expr, $out:expr, $dot4:path, $dot1:path $(, $extra:expr)*) => {{
        let dim = $left.len();
        let n = $out.len();
        debug_assert!($rights.len() >= n * dim);
        let mut i = 0;
        while i + 4 <= n {
            // SAFETY: caller guarantees target features and `rights.len() >= n * dim`.
            let res = unsafe {
                $dot4(
                    $left,
                    $($extra,)*
                    &$rights[i * dim..(i + 1) * dim],
                    &$rights[(i + 1) * dim..(i + 2) * dim],
                    &$rights[(i + 2) * dim..(i + 3) * dim],
                    &$rights[(i + 3) * dim..(i + 4) * dim],
                )
            };
            $out[i..i + 4].copy_from_slice(&res);
            i += 4;
        }
        while i < n {
            // SAFETY: caller guarantees target features and `rights.len() >= n * dim`.
            $out[i] = unsafe { $dot1($left, $($extra,)* &$rights[i * dim..(i + 1) * dim]) };
            i += 1;
        }
    }};
    (indexed, $left:expr, $rights:expr, $indices:expr, $out:expr, $dot4:path, $dot1:path $(, $extra:expr)*) => {{
        let dim = $left.len();
        let n = $out.len();
        debug_assert_eq!($indices.len(), n);
        let mut i = 0;
        while i + 4 <= n {
            let r0 = $indices[i] as usize;
            let r1 = $indices[i + 1] as usize;
            let r2 = $indices[i + 2] as usize;
            let r3 = $indices[i + 3] as usize;
            // SAFETY: caller guarantees target features and in-bounds indices.
            let res = unsafe {
                $dot4(
                    $left,
                    $($extra,)*
                    &$rights[r0 * dim..(r0 + 1) * dim],
                    &$rights[r1 * dim..(r1 + 1) * dim],
                    &$rights[r2 * dim..(r2 + 1) * dim],
                    &$rights[r3 * dim..(r3 + 1) * dim],
                )
            };
            $out[i..i + 4].copy_from_slice(&res);
            i += 4;
        }
        while i < n {
            let r_idx = $indices[i] as usize;
            // SAFETY: caller guarantees target features and in-bounds index.
            $out[i] = unsafe {
                $dot1($left, $($extra,)* &$rights[r_idx * dim..(r_idx + 1) * dim])
            };
            i += 1;
        }
    }};
}

/// 4-way tiled `u4` batch driver expanded inside each `#[target_feature]`
/// wrapper so SIMD calls keep exact target-feature boundaries.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! tile4_u4 {
    ($left:expr, $left_sum:expr, $rights_packed:expr, $code_norms:expr, $out:expr, $dot4_raw:path, $dot1_raw:path) => {{
        let query = super::U4Query::new($left);
        let row_bytes = query.row_bytes;
        let n = $out.len();
        debug_assert!($rights_packed.len() >= n * row_bytes);
        debug_assert!($code_norms.len() >= n);
        let mut i = 0;
        while i + 4 <= n {
            // SAFETY: caller guarantees target features and `rights_packed.len() >= n * row_bytes`.
            let raw = unsafe {
                $dot4_raw(
                    &query,
                    &$rights_packed[i * row_bytes..(i + 1) * row_bytes],
                    &$rights_packed[(i + 1) * row_bytes..(i + 2) * row_bytes],
                    &$rights_packed[(i + 2) * row_bytes..(i + 3) * row_bytes],
                    &$rights_packed[(i + 3) * row_bytes..(i + 4) * row_bytes],
                )
            };
            for (k, raw_dot) in raw.into_iter().enumerate() {
                let row = i + k;
                $out[row] = super::finish_u4_dot(raw_dot, $left_sum, $code_norms[row]);
            }
            i += 4;
        }
        while i < n {
            let norm = $code_norms[i];
            $out[i] = if norm == 0 {
                0
            } else {
                // SAFETY: caller guarantees target features and `rights_packed.len() >= n * row_bytes`.
                let raw = unsafe {
                    $dot1_raw(&query, &$rights_packed[i * row_bytes..(i + 1) * row_bytes])
                };
                super::finish_u4_dot(raw, $left_sum, norm)
            };
            i += 1;
        }
    }};
}

/// x86 centroid-code kernels; each requires its target features at runtime
/// (callers must check) and reads only within the caller's slices.
#[cfg(target_arch = "x86_64")]
mod code_x86 {
    use super::U4Query;
    use std::arch::x86_64::{
        __m256i, __m512i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_abs_epi8,
        _mm256_add_epi16, _mm256_add_epi32, _mm256_and_si256, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_sign_epi8,
        _mm256_srli_epi16, _mm512_and_si512, _mm512_dpbusd_epi32, _mm512_loadu_si512,
        _mm512_maskz_loadu_epi8, _mm512_reduce_add_epi32, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_srli_epi16, _mm512_xor_si512,
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum256_i32(acc: __m256i) -> i32 {
        let half = _mm_add_epi32(
            _mm256_castsi256_si128(acc),
            _mm256_extracti128_si256::<1>(acc),
        );
        let quad = _mm_add_epi32(half, _mm_shuffle_epi32::<0b01_00_11_10>(half));
        let pair = _mm_add_epi32(quad, _mm_shuffle_epi32::<0b10_11_00_01>(quad));
        _mm_cvtsi128_si32(pair)
    }

    /// Computes `sum(l_i * r_i)` for `l_i, r_i ∈ [-127, 127]` using 32-byte
    /// `vpabsb + vpsignb + vpmaddubsw + vpmaddwd`: since `|l_i| <= 127` and
    /// `|r_i| <= 127`, every adjacent pair sum stays in `[-32_258, 32_258]`,
    /// strictly inside `i16::MIN..=i16::MAX` so `vpmaddubsw` never saturates.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_avx2(left: &[i8], right: &[i8]) -> i32 {
        const LANES: usize = 32;
        let len = left.len().min(right.len());
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        let mut offset = 0;
        while offset + LANES <= len {
            // SAFETY: `offset + 32 <= len` keeps both 32-byte reads in bounds.
            let (l, r) = unsafe {
                (
                    _mm256_loadu_si256(left.as_ptr().add(offset).cast::<__m256i>()),
                    _mm256_loadu_si256(right.as_ptr().add(offset).cast::<__m256i>()),
                )
            };
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(l), _mm256_sign_epi8(r, l));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
            offset += LANES;
        }
        hsum256_i32(acc) + super::dot_scalar(&left[offset..len], &right[offset..len])
    }

    /// Computes four exact `i8 × i8 -> i32` dots sharing one AVX2 load and
    /// `abs(left)` per 32-byte chunk.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, and every `r0..=r3` must have length `>= left.len()`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot4_avx2(left: &[i8], r0: &[i8], r1: &[i8], r2: &[i8], r3: &[i8]) -> [i32; 4] {
        const LANES: usize = 32;
        let dim = left.len();
        debug_assert!(r0.len() >= dim && r1.len() >= dim && r2.len() >= dim && r3.len() >= dim);
        let ones = _mm256_set1_epi16(1);
        let (lp, p0, p1, p2, p3) = (
            left.as_ptr(),
            r0.as_ptr(),
            r1.as_ptr(),
            r2.as_ptr(),
            r3.as_ptr(),
        );
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        let mut offset = 0;
        while offset + LANES <= dim {
            // SAFETY: `offset + 32 <= dim` and caller guarantees all four rows have len >= dim.
            let (l, v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_si256(lp.add(offset).cast::<__m256i>()),
                    _mm256_loadu_si256(p0.add(offset).cast::<__m256i>()),
                    _mm256_loadu_si256(p1.add(offset).cast::<__m256i>()),
                    _mm256_loadu_si256(p2.add(offset).cast::<__m256i>()),
                    _mm256_loadu_si256(p3.add(offset).cast::<__m256i>()),
                )
            };
            let abs_l = _mm256_abs_epi8(l);
            let p = _mm256_maddubs_epi16(abs_l, _mm256_sign_epi8(v0, l));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p, ones));
            let p = _mm256_maddubs_epi16(abs_l, _mm256_sign_epi8(v1, l));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p, ones));
            let p = _mm256_maddubs_epi16(abs_l, _mm256_sign_epi8(v2, l));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(p, ones));
            let p = _mm256_maddubs_epi16(abs_l, _mm256_sign_epi8(v3, l));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(p, ones));
            offset += LANES;
        }
        let tail_l = &left[offset..dim];
        [
            hsum256_i32(a0) + super::dot_scalar(tail_l, &r0[offset..dim]),
            hsum256_i32(a1) + super::dot_scalar(tail_l, &r1[offset..dim]),
            hsum256_i32(a2) + super::dot_scalar(tail_l, &r2[offset..dim]),
            hsum256_i32(a3) + super::dot_scalar(tail_l, &r3[offset..dim]),
        ]
    }

    /// 4-way tiled AVX2 batch dot over packed `rights` (`out.len() * left.len()`),
    /// loading `left` and computing `abs(left)` once per 32-byte chunk across
    /// four centroids.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 and `rights.len() >= out.len() * left.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_batch_avx2(left: &[i8], rights: &[i8], out: &mut [i32]) {
        tile4_i8!(contiguous, left, rights, out, dot4_avx2, dot_avx2);
    }

    /// 4-way tiled AVX2 batch dot over indexed centroid rows in `rights`.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, `indices.len() == out.len()`, and every
    /// `idx` in `indices` must satisfy `(idx as usize + 1) * left.len() <= rights.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_batch_indexed_avx2(
        left: &[i8],
        rights: &[i8],
        indices: &[u32],
        out: &mut [i32],
    ) {
        tile4_i8!(indexed, left, rights, indices, out, dot4_avx2, dot_avx2);
    }

    /// Single-dot AVX-512 VNNI using precomputed `bias = 128 * sum(left)`,
    /// halving VNNI instructions per centroid.
    ///
    /// `vpdpbusd` multiplies unsigned by signed bytes, so `right` is biased to
    /// `r + 128 ∈ [1, 255]` by flipping the sign bit, and the exact dot is
    /// `sum((r + 128) * l) - 128 * sum(l)`. Partial sums stay below
    /// `255 * 127 * MAX_DIMENSION < i32::MAX`. The tail uses zero-masked
    /// loads: a zeroed `left` byte contributes nothing to the sum.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_avx512_vnni_biased(left: &[i8], bias: i32, right: &[i8]) -> i32 {
        const LANES: usize = 64;
        let len = left.len().min(right.len());
        let sign_bit = _mm512_set1_epi8(i8::MIN);
        let mut acc = _mm512_setzero_si512();
        let mut offset = 0;
        while offset < len {
            let (l, r) = if offset + LANES <= len {
                // SAFETY: `offset + 64 <= len` keeps both 64-byte reads in bounds.
                unsafe {
                    (
                        _mm512_loadu_si512(left.as_ptr().add(offset).cast::<__m512i>()),
                        _mm512_loadu_si512(right.as_ptr().add(offset).cast::<__m512i>()),
                    )
                }
            } else {
                let mask = u64::MAX >> (LANES - (len - offset));
                // SAFETY: masked-off bytes are neither read nor faulted; the
                // mask covers exactly `offset..len`.
                unsafe {
                    (
                        _mm512_maskz_loadu_epi8(mask, left.as_ptr().add(offset)),
                        _mm512_maskz_loadu_epi8(mask, right.as_ptr().add(offset)),
                    )
                }
            };
            acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(r, sign_bit), l);
            offset += LANES;
        }
        _mm512_reduce_add_epi32(acc) - bias
    }

    /// Computes four exact `i8 × i8 -> i32` dots sharing one AVX-512 VNNI load
    /// of `left` per 64-byte chunk and subtracting precomputed `bias = 128 * sum(left)`.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI, and every
    /// `r0..=r3` must have length `>= left.len()`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn dot4_avx512_vnni(
        left: &[i8],
        bias: i32,
        r0: &[i8],
        r1: &[i8],
        r2: &[i8],
        r3: &[i8],
    ) -> [i32; 4] {
        const LANES: usize = 64;
        let dim = left.len();
        debug_assert!(r0.len() >= dim && r1.len() >= dim && r2.len() >= dim && r3.len() >= dim);
        let sign_bit = _mm512_set1_epi8(i8::MIN);
        let (lp, p0, p1, p2, p3) = (
            left.as_ptr(),
            r0.as_ptr(),
            r1.as_ptr(),
            r2.as_ptr(),
            r3.as_ptr(),
        );
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        let mut offset = 0;
        while offset + LANES <= dim {
            // SAFETY: `offset + 64 <= dim` and caller guarantees all four rows have len >= dim.
            let (l, v0, v1, v2, v3) = unsafe {
                (
                    _mm512_loadu_si512(lp.add(offset).cast::<__m512i>()),
                    _mm512_loadu_si512(p0.add(offset).cast::<__m512i>()),
                    _mm512_loadu_si512(p1.add(offset).cast::<__m512i>()),
                    _mm512_loadu_si512(p2.add(offset).cast::<__m512i>()),
                    _mm512_loadu_si512(p3.add(offset).cast::<__m512i>()),
                )
            };
            a0 = _mm512_dpbusd_epi32(a0, _mm512_xor_si512(v0, sign_bit), l);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_xor_si512(v1, sign_bit), l);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_xor_si512(v2, sign_bit), l);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_xor_si512(v3, sign_bit), l);
            offset += LANES;
        }
        if offset < dim {
            let mask = u64::MAX >> (LANES - (dim - offset));
            // SAFETY: masked-off bytes are neither read nor faulted; the
            // mask covers exactly `offset..dim`, and zeroed `l` bytes
            // contribute zero to each accumulator.
            let (l, v0, v1, v2, v3) = unsafe {
                (
                    _mm512_maskz_loadu_epi8(mask, lp.add(offset)),
                    _mm512_maskz_loadu_epi8(mask, p0.add(offset)),
                    _mm512_maskz_loadu_epi8(mask, p1.add(offset)),
                    _mm512_maskz_loadu_epi8(mask, p2.add(offset)),
                    _mm512_maskz_loadu_epi8(mask, p3.add(offset)),
                )
            };
            a0 = _mm512_dpbusd_epi32(a0, _mm512_xor_si512(v0, sign_bit), l);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_xor_si512(v1, sign_bit), l);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_xor_si512(v2, sign_bit), l);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_xor_si512(v3, sign_bit), l);
        }
        [
            _mm512_reduce_add_epi32(a0) - bias,
            _mm512_reduce_add_epi32(a1) - bias,
            _mm512_reduce_add_epi32(a2) - bias,
            _mm512_reduce_add_epi32(a3) - bias,
        ]
    }

    /// 4-way tiled AVX-512 VNNI batch dot over packed `rights`
    /// (`out.len() * left.len()`), loading `left` once per 64-byte chunk across
    /// four centroids and subtracting precomputed `bias = 128 * sum(left)`.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI, and
    /// `rights.len() >= out.len() * left.len()`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_batch_avx512_vnni(
        left: &[i8],
        bias: i32,
        rights: &[i8],
        out: &mut [i32],
    ) {
        tile4_i8!(
            contiguous,
            left,
            rights,
            out,
            dot4_avx512_vnni,
            dot_avx512_vnni_biased,
            bias
        );
    }

    /// 4-way tiled AVX-512 VNNI batch dot over indexed centroid rows in `rights`,
    /// subtracting precomputed `bias = 128 * sum(left)`.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI,
    /// `indices.len() == out.len()`, and every `idx` in `indices` must satisfy
    /// `(idx as usize + 1) * left.len() <= rights.len()`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_batch_indexed_avx512_vnni(
        left: &[i8],
        bias: i32,
        rights: &[i8],
        indices: &[u32],
        out: &mut [i32],
    ) {
        tile4_i8!(
            indexed,
            left,
            rights,
            indices,
            out,
            dot4_avx512_vnni,
            dot_avx512_vnni_biased,
            bias
        );
    }

    /// Exact `sum(left_i * u_i)` over one canonical `U4` code using AVX2
    /// `vpmaddubs_epi16` on unsigned nibbles `u_i ∈ [0, 15]` × signed `i8`
    /// `left_i ∈ [-127, 127]`.
    ///
    /// Four `vpmaddubs_epi16` pair sums stay in `[-15_240, 15_240]`, strictly
    /// inside `i16::MIN..=i16::MAX`, so one `vpmaddwd` reduces every 128 dims
    /// without saturation.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, and `packed.len() >= query.row_bytes`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_u4_raw_avx2(query: &U4Query<'_>, packed: &[u8]) -> i32 {
        debug_assert!(packed.len() >= query.row_bytes);
        let mask0f = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let rp = packed.as_ptr();
        let mut acc = _mm256_setzero_si256();
        query.for_each_block(|left, b_off| {
            let lp = left.as_ptr();
            // SAFETY: `left` holds 128 bytes and `b_off + 64 <= row_bytes <= packed.len()`.
            let (l0, l1, l2, l3, ra, rb) = unsafe {
                (
                    _mm256_loadu_si256(lp.cast::<__m256i>()),
                    _mm256_loadu_si256(lp.add(32).cast::<__m256i>()),
                    _mm256_loadu_si256(lp.add(64).cast::<__m256i>()),
                    _mm256_loadu_si256(lp.add(96).cast::<__m256i>()),
                    _mm256_loadu_si256(rp.add(b_off).cast::<__m256i>()),
                    _mm256_loadu_si256(rp.add(b_off + 32).cast::<__m256i>()),
                )
            };
            let s_lo = _mm256_add_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(ra, mask0f), l0),
                _mm256_maddubs_epi16(_mm256_and_si256(rb, mask0f), l1),
            );
            let s_hi = _mm256_add_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(ra), mask0f), l2),
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(rb), mask0f), l3),
            );
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_add_epi16(s_lo, s_hi), ones));
        });
        hsum256_i32(acc)
    }

    /// Computes four exact `sum(left_i * u_i)` sums over canonical `U4` codes
    /// sharing one AVX2 load of `left` per 128-dimension block.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, and every `r0..=r3` must have length
    /// `>= query.row_bytes`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot4_u4_avx2(
        query: &U4Query<'_>,
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
    ) -> [i32; 4] {
        let row_bytes = query.row_bytes;
        debug_assert!(
            r0.len() >= row_bytes
                && r1.len() >= row_bytes
                && r2.len() >= row_bytes
                && r3.len() >= row_bytes
        );
        let mask0f = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let (p0, p1, p2, p3) = (r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr());
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        query.for_each_block(|left, b_off| {
            let lp = left.as_ptr();
            // SAFETY: `left` holds 128 bytes.
            let (l0, l1, l2, l3) = unsafe {
                (
                    _mm256_loadu_si256(lp.cast::<__m256i>()),
                    _mm256_loadu_si256(lp.add(32).cast::<__m256i>()),
                    _mm256_loadu_si256(lp.add(64).cast::<__m256i>()),
                    _mm256_loadu_si256(lp.add(96).cast::<__m256i>()),
                )
            };
            macro_rules! step_row {
                ($acc:ident, $ptr:expr) => {{
                    // SAFETY: `b_off + 64 <= row_bytes`, the least length of every row.
                    let (ra, rb) = unsafe {
                        (
                            _mm256_loadu_si256($ptr.add(b_off).cast::<__m256i>()),
                            _mm256_loadu_si256($ptr.add(b_off + 32).cast::<__m256i>()),
                        )
                    };
                    let s_lo = _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(ra, mask0f), l0),
                        _mm256_maddubs_epi16(_mm256_and_si256(rb, mask0f), l1),
                    );
                    let s_hi = _mm256_add_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ra), mask0f),
                            l2,
                        ),
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(rb), mask0f),
                            l3,
                        ),
                    );
                    $acc = _mm256_add_epi32(
                        $acc,
                        _mm256_madd_epi16(_mm256_add_epi16(s_lo, s_hi), ones),
                    );
                }};
            }
            step_row!(a0, p0);
            step_row!(a1, p1);
            step_row!(a2, p2);
            step_row!(a3, p3);
        });
        [
            hsum256_i32(a0),
            hsum256_i32(a1),
            hsum256_i32(a2),
            hsum256_i32(a3),
        ]
    }

    /// 4-way tiled AVX2 batch dot over packed canonical `U4` centroids.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, `rights_packed.len() >= out.len() * left.len().div_ceil(2)`,
    /// and `code_norms.len() >= out.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_batch_u4_avx2(
        left: &[i8],
        left_sum: i32,
        rights_packed: &[u8],
        code_norms: &[u32],
        out: &mut [i32],
    ) {
        tile4_u4!(
            left,
            left_sum,
            rights_packed,
            code_norms,
            out,
            dot4_u4_avx2,
            dot_u4_raw_avx2
        );
    }

    /// Exact `sum(left_i * u_i)` over one canonical `U4` code using AVX-512
    /// VNNI `vpdpbusd` (64 packed bytes = 128 dimensions per load).
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI, and
    /// `packed.len() >= query.row_bytes`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_u4_raw_avx512_vnni(query: &U4Query<'_>, packed: &[u8]) -> i32 {
        debug_assert!(packed.len() >= query.row_bytes);
        let mask0f = _mm512_set1_epi8(0x0f);
        let rp = packed.as_ptr();
        let mut acc = _mm512_setzero_si512();
        query.for_each_block(|left, b_off| {
            let lp = left.as_ptr();
            // SAFETY: `left` holds 128 bytes and `b_off + 64 <= row_bytes <= packed.len()`.
            let (l_lo, l_hi, r) = unsafe {
                (
                    _mm512_loadu_si512(lp.cast::<__m512i>()),
                    _mm512_loadu_si512(lp.add(64).cast::<__m512i>()),
                    _mm512_loadu_si512(rp.add(b_off).cast::<__m512i>()),
                )
            };
            acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(r, mask0f), l_lo);
            acc = _mm512_dpbusd_epi32(
                acc,
                _mm512_and_si512(_mm512_srli_epi16::<4>(r), mask0f),
                l_hi,
            );
        });
        _mm512_reduce_add_epi32(acc)
    }

    /// Computes four exact `sum(left_i * u_i)` sums over canonical `U4` codes
    /// sharing one AVX-512 VNNI load of `left` per 128-dimension block.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI, and every
    /// `r0..=r3` must have length `>= query.row_bytes`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn dot4_u4_avx512_vnni(
        query: &U4Query<'_>,
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
    ) -> [i32; 4] {
        let row_bytes = query.row_bytes;
        debug_assert!(
            r0.len() >= row_bytes
                && r1.len() >= row_bytes
                && r2.len() >= row_bytes
                && r3.len() >= row_bytes
        );
        let mask0f = _mm512_set1_epi8(0x0f);
        let (p0, p1, p2, p3) = (r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr());
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        query.for_each_block(|left, b_off| {
            let lp = left.as_ptr();
            // SAFETY: `left` holds 128 bytes and `b_off + 64 <= row_bytes`, the
            // least length of every row.
            let (l_lo, l_hi, v0, v1, v2, v3) = unsafe {
                (
                    _mm512_loadu_si512(lp.cast::<__m512i>()),
                    _mm512_loadu_si512(lp.add(64).cast::<__m512i>()),
                    _mm512_loadu_si512(p0.add(b_off).cast::<__m512i>()),
                    _mm512_loadu_si512(p1.add(b_off).cast::<__m512i>()),
                    _mm512_loadu_si512(p2.add(b_off).cast::<__m512i>()),
                    _mm512_loadu_si512(p3.add(b_off).cast::<__m512i>()),
                )
            };
            a0 = _mm512_dpbusd_epi32(a0, _mm512_and_si512(v0, mask0f), l_lo);
            a0 = _mm512_dpbusd_epi32(
                a0,
                _mm512_and_si512(_mm512_srli_epi16::<4>(v0), mask0f),
                l_hi,
            );
            a1 = _mm512_dpbusd_epi32(a1, _mm512_and_si512(v1, mask0f), l_lo);
            a1 = _mm512_dpbusd_epi32(
                a1,
                _mm512_and_si512(_mm512_srli_epi16::<4>(v1), mask0f),
                l_hi,
            );
            a2 = _mm512_dpbusd_epi32(a2, _mm512_and_si512(v2, mask0f), l_lo);
            a2 = _mm512_dpbusd_epi32(
                a2,
                _mm512_and_si512(_mm512_srli_epi16::<4>(v2), mask0f),
                l_hi,
            );
            a3 = _mm512_dpbusd_epi32(a3, _mm512_and_si512(v3, mask0f), l_lo);
            a3 = _mm512_dpbusd_epi32(
                a3,
                _mm512_and_si512(_mm512_srli_epi16::<4>(v3), mask0f),
                l_hi,
            );
        });
        [
            _mm512_reduce_add_epi32(a0),
            _mm512_reduce_add_epi32(a1),
            _mm512_reduce_add_epi32(a2),
            _mm512_reduce_add_epi32(a3),
        ]
    }

    /// 4-way tiled AVX-512 VNNI batch dot over packed canonical `U4` centroids.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI,
    /// `rights_packed.len() >= out.len() * left.len().div_ceil(2)`, and
    /// `code_norms.len() >= out.len()`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_batch_u4_avx512_vnni(
        left: &[i8],
        left_sum: i32,
        rights_packed: &[u8],
        code_norms: &[u32],
        out: &mut [i32],
    ) {
        tile4_u4!(
            left,
            left_sum,
            rights_packed,
            code_norms,
            out,
            dot4_u4_avx512_vnni,
            dot_u4_raw_avx512_vnni
        );
    }
}

/// ARM64 NEON `dotprod` (`sdot`) centroid-code kernels; each requires
/// `dotprod` at runtime (callers must check) and reads only within caller slices.
#[cfg(target_arch = "aarch64")]
mod code_aarch64 {
    use super::U4Query;
    use std::arch::aarch64::{
        vaddvq_s32, vandq_u8, vdotq_s32, vdupq_n_s32, vdupq_n_u8, vld1q_s8, vld1q_u8,
        vreinterpretq_s8_u8, vshrq_n_u8,
    };

    /// Exact signed `i8 × i8 -> i32` dot using 128-bit NEON `sdot`.
    ///
    /// # Safety
    ///
    /// The CPU must support ARM64 `dotprod`.
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn dot_neon_dotprod(left: &[i8], right: &[i8]) -> i32 {
        const LANES: usize = 16;
        let len = left.len().min(right.len());
        let mut acc = vdupq_n_s32(0);
        let mut offset = 0;
        while offset + LANES <= len {
            // SAFETY: `offset + 16 <= len` keeps both 16-byte loads in bounds.
            let (l, r) = unsafe {
                (
                    vld1q_s8(left.as_ptr().add(offset)),
                    vld1q_s8(right.as_ptr().add(offset)),
                )
            };
            acc = vdotq_s32(acc, l, r);
            offset += LANES;
        }
        vaddvq_s32(acc) + super::dot_scalar(&left[offset..len], &right[offset..len])
    }

    /// Computes four exact `i8 × i8 -> i32` dots sharing one ARM64 NEON load
    /// of `left` per 16-byte chunk.
    ///
    /// # Safety
    ///
    /// The CPU must support ARM64 `dotprod`, and every `r0..=r3` must have
    /// length `>= left.len()`.
    #[inline]
    #[target_feature(enable = "dotprod")]
    unsafe fn dot4_neon_dotprod(
        left: &[i8],
        r0: &[i8],
        r1: &[i8],
        r2: &[i8],
        r3: &[i8],
    ) -> [i32; 4] {
        const LANES: usize = 16;
        let dim = left.len();
        debug_assert!(r0.len() >= dim && r1.len() >= dim && r2.len() >= dim && r3.len() >= dim);
        let (lp, p0, p1, p2, p3) = (
            left.as_ptr(),
            r0.as_ptr(),
            r1.as_ptr(),
            r2.as_ptr(),
            r3.as_ptr(),
        );
        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut a2 = vdupq_n_s32(0);
        let mut a3 = vdupq_n_s32(0);
        let mut offset = 0;
        while offset + LANES <= dim {
            // SAFETY: `offset + 16 <= dim` and caller guarantees all four rows have len >= dim.
            let (l, v0, v1, v2, v3) = unsafe {
                (
                    vld1q_s8(lp.add(offset)),
                    vld1q_s8(p0.add(offset)),
                    vld1q_s8(p1.add(offset)),
                    vld1q_s8(p2.add(offset)),
                    vld1q_s8(p3.add(offset)),
                )
            };
            a0 = vdotq_s32(a0, l, v0);
            a1 = vdotq_s32(a1, l, v1);
            a2 = vdotq_s32(a2, l, v2);
            a3 = vdotq_s32(a3, l, v3);
            offset += LANES;
        }
        let tail_l = &left[offset..dim];
        [
            vaddvq_s32(a0) + super::dot_scalar(tail_l, &r0[offset..dim]),
            vaddvq_s32(a1) + super::dot_scalar(tail_l, &r1[offset..dim]),
            vaddvq_s32(a2) + super::dot_scalar(tail_l, &r2[offset..dim]),
            vaddvq_s32(a3) + super::dot_scalar(tail_l, &r3[offset..dim]),
        ]
    }

    /// 4-way tiled ARM64 NEON `sdot` batch dot over packed `rights`
    /// (`out.len() * left.len()`), loading `left` once per 16-byte chunk across
    /// four centroids.
    ///
    /// # Safety
    ///
    /// The CPU must support ARM64 `dotprod` and `rights.len() >= out.len() * left.len()`.
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn dot_batch_neon_dotprod(left: &[i8], rights: &[i8], out: &mut [i32]) {
        tile4_i8!(
            contiguous,
            left,
            rights,
            out,
            dot4_neon_dotprod,
            dot_neon_dotprod
        );
    }

    /// 4-way tiled ARM64 NEON `sdot` batch dot over indexed centroid rows in
    /// `rights`.
    ///
    /// # Safety
    ///
    /// The CPU must support ARM64 `dotprod`, `indices.len() == out.len()`, and
    /// every `idx` in `indices` must satisfy `(idx as usize + 1) * left.len() <= rights.len()`.
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn dot_batch_indexed_neon_dotprod(
        left: &[i8],
        rights: &[i8],
        indices: &[u32],
        out: &mut [i32],
    ) {
        tile4_i8!(
            indexed,
            left,
            rights,
            indices,
            out,
            dot4_neon_dotprod,
            dot_neon_dotprod
        );
    }

    /// Exact `sum(left_i * u_i)` over one canonical `U4` code using ARM64 NEON
    /// `sdot` (nibbles `0..=15` have zero sign bit and reinterpret directly as `i8`).
    ///
    /// # Safety
    ///
    /// The CPU must support ARM64 `dotprod`, and `packed.len() >= query.row_bytes`.
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn dot_u4_raw_neon_dotprod(query: &U4Query<'_>, packed: &[u8]) -> i32 {
        debug_assert!(packed.len() >= query.row_bytes);
        let mask0f = vdupq_n_u8(0x0f);
        let rp = packed.as_ptr();
        let mut acc = vdupq_n_s32(0);
        query.for_each_block(|left, b_off| {
            let lp = left.as_ptr();
            for k in 0..4 {
                // SAFETY: `left` holds 128 bytes and `b_off + 64 <= row_bytes <= packed.len()`.
                let (l_lo, l_hi, r) = unsafe {
                    (
                        vld1q_s8(lp.add(k * 16)),
                        vld1q_s8(lp.add(64 + k * 16)),
                        vld1q_u8(rp.add(b_off + k * 16)),
                    )
                };
                acc = vdotq_s32(acc, l_lo, vreinterpretq_s8_u8(vandq_u8(r, mask0f)));
                acc = vdotq_s32(acc, l_hi, vreinterpretq_s8_u8(vshrq_n_u8::<4>(r)));
            }
        });
        vaddvq_s32(acc)
    }

    /// Computes four exact `sum(left_i * u_i)` sums over canonical `U4` codes
    /// sharing one ARM64 NEON load of `left` per 128-dimension block.
    ///
    /// # Safety
    ///
    /// The CPU must support ARM64 `dotprod`, and every `r0..=r3` must have
    /// length `>= query.row_bytes`.
    #[inline]
    #[target_feature(enable = "dotprod")]
    unsafe fn dot4_u4_neon_dotprod(
        query: &U4Query<'_>,
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
    ) -> [i32; 4] {
        let row_bytes = query.row_bytes;
        debug_assert!(
            r0.len() >= row_bytes
                && r1.len() >= row_bytes
                && r2.len() >= row_bytes
                && r3.len() >= row_bytes
        );
        let mask0f = vdupq_n_u8(0x0f);
        let (p0, p1, p2, p3) = (r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr());
        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut a2 = vdupq_n_s32(0);
        let mut a3 = vdupq_n_s32(0);
        query.for_each_block(|left, b_off| {
            let lp = left.as_ptr();
            for k in 0..4 {
                // SAFETY: `left` holds 128 bytes and `b_off + 64 <= row_bytes`,
                // the least length of every row.
                let (l_lo, l_hi, v0, v1, v2, v3) = unsafe {
                    (
                        vld1q_s8(lp.add(k * 16)),
                        vld1q_s8(lp.add(64 + k * 16)),
                        vld1q_u8(p0.add(b_off + k * 16)),
                        vld1q_u8(p1.add(b_off + k * 16)),
                        vld1q_u8(p2.add(b_off + k * 16)),
                        vld1q_u8(p3.add(b_off + k * 16)),
                    )
                };
                a0 = vdotq_s32(a0, l_lo, vreinterpretq_s8_u8(vandq_u8(v0, mask0f)));
                a0 = vdotq_s32(a0, l_hi, vreinterpretq_s8_u8(vshrq_n_u8::<4>(v0)));
                a1 = vdotq_s32(a1, l_lo, vreinterpretq_s8_u8(vandq_u8(v1, mask0f)));
                a1 = vdotq_s32(a1, l_hi, vreinterpretq_s8_u8(vshrq_n_u8::<4>(v1)));
                a2 = vdotq_s32(a2, l_lo, vreinterpretq_s8_u8(vandq_u8(v2, mask0f)));
                a2 = vdotq_s32(a2, l_hi, vreinterpretq_s8_u8(vshrq_n_u8::<4>(v2)));
                a3 = vdotq_s32(a3, l_lo, vreinterpretq_s8_u8(vandq_u8(v3, mask0f)));
                a3 = vdotq_s32(a3, l_hi, vreinterpretq_s8_u8(vshrq_n_u8::<4>(v3)));
            }
        });
        [
            vaddvq_s32(a0),
            vaddvq_s32(a1),
            vaddvq_s32(a2),
            vaddvq_s32(a3),
        ]
    }

    /// 4-way tiled ARM64 NEON `sdot` batch dot over packed canonical `U4` centroids.
    ///
    /// # Safety
    ///
    /// The CPU must support ARM64 `dotprod`,
    /// `rights_packed.len() >= out.len() * left.len().div_ceil(2)`, and
    /// `code_norms.len() >= out.len()`.
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn dot_batch_u4_neon_dotprod(
        left: &[i8],
        left_sum: i32,
        rights_packed: &[u8],
        code_norms: &[u32],
        out: &mut [i32],
    ) {
        tile4_u4!(
            left,
            left_sum,
            rights_packed,
            code_norms,
            out,
            dot4_u4_neon_dotprod,
            dot_u4_raw_neon_dotprod
        );
    }
}

#[cfg(test)]
mod tests {
    use super::CodeDot;

    #[test]
    #[should_panic(expected = "U4 packed length must match left.len().div_ceil(2)")]
    fn dot_u4_with_left_sum_rejects_short_packed_slice_at_runtime() {
        let left = vec![1_i8; 256];
        let short_packed = vec![0x11_u8; 64];
        let _ = CodeDot::detect().dot_u4_with_left_sum(&left, 256, &short_packed, 1);
    }

    /// The SIMD kernels' packed loads are in bounds exactly when every block
    /// offset leaves 64 bytes in the row.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn u4_query_blocks_stay_inside_the_row() {
        for dim in (128..=512).chain([crate::api::MAX_DIMENSION]) {
            let mut blocks = 0;
            super::U4Query::new(&vec![1_i8; dim]).for_each_block(|_, b_off| {
                assert!(b_off + 64 <= dim.div_ceil(2), "dim={dim} b_off={b_off}");
                blocks += 1;
            });
            assert_eq!(blocks, dim.div_ceil(128), "dim={dim}");
        }
    }

    /// Every kernel matches the portable one for every tail length, on both
    /// the tiled and the single-row path. Random neighboring rows expose a
    /// tail that picks up bytes of another block or row.
    #[test]
    fn every_u4_kernel_matches_portable_for_every_tail_length() {
        const ROWS: usize = 5;
        let portable = CodeDot(super::CodeIsa::Portable);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for dim in 1..=512_usize {
            let row_bytes = dim.div_ceil(2);
            let mut packed: Vec<u8> = (0..ROWS * row_bytes).map(|_| random() as u8).collect();
            packed[..row_bytes].fill(0xff);
            if dim % 2 == 1 {
                for row in packed.chunks_exact_mut(row_bytes) {
                    row[row_bytes - 1] &= 0x0f;
                }
            }
            let mixed = (0..dim).map(|_| (random() % 255) as i16 - 127);
            for left in [
                mixed.map(|a| a as i8).collect(),
                vec![127_i8; dim],
                vec![-127_i8; dim],
            ] {
                let left_sum = left.iter().map(|&a| i32::from(a)).sum();
                let mut want = [0; ROWS];
                portable.dot_batch_u4(&left, left_sum, &packed, &[1; ROWS], &mut want);
                for kernel in CodeDot::supported() {
                    let mut got = [0; ROWS];
                    kernel.dot_batch_u4(&left, left_sum, &packed, &[1; ROWS], &mut got);
                    assert_eq!(got, want, "{kernel:?} dim={dim} batch");
                    for (row, want) in packed.chunks_exact(row_bytes).zip(want) {
                        let got = kernel.dot_u4_with_left_sum(&left, left_sum, row, 1);
                        assert_eq!(got, want, "{kernel:?} dim={dim} single");
                    }
                }
            }
        }
    }
}
