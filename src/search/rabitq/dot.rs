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
//! - The x86 kernels split `u_i = 16 h_i + l_i` and look up, per 4-dimension
//!   nibble, 16-entry tables of `sum(l)` and `sum(h)` (each at most 60) with
//!   `vpshufb`, summing bytes before widening to exact `u16` lanes that are
//!   flushed to `u32` well before they could wrap.
//!
//! On `x86_64` this module also holds the crate's only `unsafe` code: the
//! AVX2 and AVX-512BW bit-sum kernels, the leaf-scan entry points compiled
//! with those target features so the shared bound arithmetic vectorizes, and
//! the AVX2 / AVX-512 VNNI centroid-code dots. Bound and
//! probe arithmetic is the same safe Rust on every path (IEEE element-wise
//! operations, no FMA contraction, fixed reduction order), so results stay
//! bit-identical to the portable kernel.

use super::blocks::{BLOCK, SignBlock, UNIT_BYTES, UNIT_ROW_BYTES};
use super::score::{self, BlockBounds, LeafProbe, RaBitQQuery};
use super::sign::CenterView;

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
        #[cfg(target_arch = "x86_64")]
        Self::Avx2,
        #[cfg(target_arch = "x86_64")]
        Self::Avx512,
    ];

    /// Whether the running CPU supports this kernel; `std` caches detection.
    fn is_supported(self) -> bool {
        match self {
            Self::Portable => true,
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
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::Avx512 => x86::nibble_tables(query),
        }
    }

    /// Returns the exact bit sum of every lane of `block` (padding lanes sum
    /// to zero) for `tables` built by [`Self::tables`].
    #[cfg(test)]
    pub(super) fn block_sums(self, tables: &[u8], block: SignBlock<'_>) -> [i32; BLOCK] {
        match self.0 {
            Isa::Portable => portable::block_sums(tables, block),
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
                score::block_bounds(query, probe, &sums, block.factors, out);
            }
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
    pub(super) fn probe(
        self,
        query: &RaBitQQuery,
        center: CenterView<'_>,
        center_norm_sq: f64,
    ) -> LeafProbe {
        match self.0 {
            Isa::Portable => score::probe(query, center, center_norm_sq),
            // SAFETY: `detect` or `supported` confirmed the target features.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { x86::probe_avx2(query, center, center_norm_sq) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => unsafe { x86::probe_avx512(query, center, center_norm_sq) },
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

    /// Byte-plane popcounts: `sum(u * b) = sum_m 2^m popcount(P_m & b)`.
    #[inline(always)]
    pub(super) fn block_sums(planes: &[u8], block: SignBlock<'_>) -> [i32; BLOCK] {
        let row_bytes = planes.len() / 8;
        let units = row_bytes / UNIT_ROW_BYTES;
        let mut totals = [0_u32; BLOCK];
        for first in (0..units).step_by(UNITS_PER_FLUSH) {
            let mut counts = [[0_u8; BLOCK]; 8];
            for unit in first..(first + UNITS_PER_FLUSH).min(units) {
                let codes = &block.codes[unit * UNIT_BYTES..(unit + 1) * UNIT_BYTES];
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
        let mut sums = [0_i32; BLOCK];
        for ((sum, &total), &ones) in sums.iter_mut().zip(&totals).zip(&block.factors.ones) {
            *sum = total as i32 - 128 * i32::from(ones);
        }
        sums
    }
}

/// x86 SIMD kernels; each requires its target features at runtime (callers
/// must check) and reads only within `block.codes` and the query tables.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::{
        __m128i, __m256i, __m512i, _mm256_add_epi8, _mm256_add_epi16, _mm256_add_epi32,
        _mm256_and_si256, _mm256_castsi256_si128, _mm256_cvtepu16_epi32, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_set1_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_slli_epi16, _mm256_slli_epi32, _mm256_srli_epi16,
        _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_epi32, _mm256_unpackhi_epi32,
        _mm256_unpacklo_epi32, _mm512_add_epi8, _mm512_add_epi16, _mm512_add_epi32,
        _mm512_and_si512, _mm512_castsi512_si256, _mm512_cvtepu16_epi32, _mm512_extracti64x4_epi64,
        _mm512_loadu_si512, _mm512_set1_epi8, _mm512_setzero_si512, _mm512_shuffle_epi8,
        _mm512_slli_epi16, _mm512_srli_epi16, _mm512_sub_epi16,
    };

    use super::{BLOCK, BlockBounds, CenterView, LeafProbe, RaBitQQuery, SignBlock, UNIT_BYTES};
    use crate::search::rabitq::score;

    /// Table bytes per unit: `sum(l)` and `sum(h)` tables for the low- and
    /// high-nibble group of each of the unit's four row bytes.
    const TABLE_UNIT_BYTES: usize = 4 * UNIT_BYTES;

    /// Byte sums added per `u16` lane between flushes. Each step adds at most
    /// `4 * 60 = 240` to a byte, so 256 steps stay below `u16::MAX`.
    const STEPS_PER_FLUSH: usize = 256;

    /// Builds per-unit nibble tables. For unit `u` and row byte `k`, the
    /// low-nibble group is `g = 8u + 2k` and the high-nibble group `g + 1`;
    /// `[0, 64)` holds `sum(l)` tables of the low-nibble groups (16 bytes per
    /// `k`), `[64, 128)` their `sum(h)` tables, and `[128, 256)` the same for
    /// the high-nibble groups, matching the 128-bit lanes of the block codes.
    pub(super) fn nibble_tables(query: &[i8]) -> Vec<u8> {
        let units = query.len() / (8 * super::UNIT_ROW_BYTES);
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

    /// Interleaves even- and odd-entry totals of `sum(u * b)` into entry
    /// order and subtracts `128 * ones`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn finish256(even: __m256i, odd: __m256i, ones: &[u16; BLOCK]) -> [i32; BLOCK] {
        let first = _mm256_unpacklo_epi32(even, odd);
        let second = _mm256_unpackhi_epi32(even, odd);
        // SAFETY: the 32-byte load reads exactly `ones`.
        let ones = unsafe { _mm256_loadu_si256(ones.as_ptr().cast::<__m256i>()) };
        let bias = |ones: __m128i| _mm256_slli_epi32::<7>(_mm256_cvtepu16_epi32(ones));
        let low = _mm256_sub_epi32(
            _mm256_permute2x128_si256::<0x20>(first, second),
            bias(_mm256_castsi256_si128(ones)),
        );
        let high = _mm256_sub_epi32(
            _mm256_permute2x128_si256::<0x31>(first, second),
            bias(_mm256_extracti128_si256::<1>(ones)),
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
    /// [`nibble_tables`] for the block's padded dimension; reads stay within
    /// both slices for any lengths.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn block_sums_avx2(tables: &[u8], block: SignBlock<'_>) -> [i32; BLOCK] {
        debug_assert_eq!(tables.len(), 4 * block.codes.len());
        let units = (block.codes.len() / UNIT_BYTES).min(tables.len() / TABLE_UNIT_BYTES);
        let codes = block.codes.as_ptr();
        let tables = tables.as_ptr();
        let nibble = _mm256_set1_epi8(0x0f);
        let zero = _mm256_setzero_si256();
        let (mut total_even, mut total_odd) = (zero, zero);
        for first in (0..units).step_by(STEPS_PER_FLUSH) {
            let (mut low_even, mut low_odd, mut high_even, mut high_odd) = (zero, zero, zero, zero);
            for unit in first..(first + STEPS_PER_FLUSH).min(units) {
                let (mut l, mut h) = (zero, zero);
                for half in 0..2 {
                    let offset = unit * UNIT_BYTES + half * 32;
                    let table = unit * TABLE_UNIT_BYTES + half * 32;
                    // SAFETY: `unit < units` bounds the unit by both
                    // `block.codes.len() / 64` and `tables.len() / 256`, so
                    // every 32-byte read stays inside its slice.
                    let (c, tl, th, tl_hi, th_hi) = unsafe {
                        (
                            _mm256_loadu_si256(codes.add(offset).cast::<__m256i>()),
                            _mm256_loadu_si256(tables.add(table).cast::<__m256i>()),
                            _mm256_loadu_si256(tables.add(table + 64).cast::<__m256i>()),
                            _mm256_loadu_si256(tables.add(table + 128).cast::<__m256i>()),
                            _mm256_loadu_si256(tables.add(table + 192).cast::<__m256i>()),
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
        finish256(total_even, total_odd, &block.factors.ones)
    }

    /// # Safety
    ///
    /// The CPU must support AVX-512F and AVX-512BW. Sums are exact when
    /// `tables` come from [`nibble_tables`] for the block's padded dimension
    /// (always a whole number of unit pairs); reads stay within both slices
    /// for any lengths.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn block_sums_avx512(tables: &[u8], block: SignBlock<'_>) -> [i32; BLOCK] {
        debug_assert_eq!(tables.len(), 4 * block.codes.len());
        let units = (block.codes.len() / UNIT_BYTES).min(tables.len() / TABLE_UNIT_BYTES);
        debug_assert_eq!(units % 2, 0);
        let codes = block.codes.as_ptr();
        let tables = tables.as_ptr();
        let nibble = _mm512_set1_epi8(0x0f);
        let pairs = units / 2;
        let zero = _mm512_setzero_si512();
        let (mut total_even, mut total_odd) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for first in (0..pairs).step_by(STEPS_PER_FLUSH) {
            let (mut low_even, mut low_odd, mut high_even, mut high_odd) = (zero, zero, zero, zero);
            for pair in first..(first + STEPS_PER_FLUSH).min(pairs) {
                let (mut l, mut h) = (zero, zero);
                for unit in [2 * pair, 2 * pair + 1] {
                    let table = unit * TABLE_UNIT_BYTES;
                    // SAFETY: `unit < 2 * pairs <= units` bounds the unit by
                    // both `block.codes.len() / 64` and `tables.len() / 256`,
                    // so every 64-byte read stays inside its slice.
                    let (c, tl, th, tl_hi, th_hi) = unsafe {
                        (
                            _mm512_loadu_si512(codes.add(unit * UNIT_BYTES).cast::<__m512i>()),
                            _mm512_loadu_si512(tables.add(table).cast::<__m512i>()),
                            _mm512_loadu_si512(tables.add(table + 64).cast::<__m512i>()),
                            _mm512_loadu_si512(tables.add(table + 128).cast::<__m512i>()),
                            _mm512_loadu_si512(tables.add(table + 192).cast::<__m512i>()),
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
        finish256(total_even, total_odd, &block.factors.ones)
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
        score::block_bounds(query, probe, &sums, block.factors, out);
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
        score::block_bounds(query, probe, &sums, block.factors, out);
    }

    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn probe_avx2(
        query: &RaBitQQuery,
        center: CenterView<'_>,
        center_norm_sq: f64,
    ) -> LeafProbe {
        score::probe(query, center, center_norm_sq)
    }

    /// # Safety
    ///
    /// The CPU must support AVX-512F.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn probe_avx512(
        query: &RaBitQQuery,
        center: CenterView<'_>,
        center_norm_sq: f64,
    ) -> LeafProbe {
        score::probe(query, center, center_norm_sq)
    }
}

/// Exact `i8 × i8 -> i32` dots for centroid codes, selected once per prepared
/// [`CentroidQuery`](super::centroid::CentroidQuery).
///
/// Every kernel returns the exact integer dot of two codes with components in
/// `[-127, 127]`, so routing distances are bit-identical across kernels and
/// hosts. The portable kernel auto-vectorizes (ARM64 NEON `sdot`); x86 adds
/// AVX2 `vpmaddwd` and AVX-512 VNNI `vpdpbusd` kernels behind runtime
/// detection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct CodeDot(CodeIsa);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CodeIsa {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
}

impl CodeIsa {
    /// Every kernel in ascending preference.
    const ALL: &[Self] = &[
        Self::Portable,
        #[cfg(target_arch = "x86_64")]
        Self::Avx2,
        #[cfg(target_arch = "x86_64")]
        Self::Avx512Vnni,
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

    /// Returns the exact dot of two codes of equal length (kernels stay
    /// memory-safe for unequal lengths, reading only the shorter prefix).
    #[inline(always)]
    pub(super) fn dot(self, left: &[i8], right: &[i8]) -> i32 {
        debug_assert_eq!(left.len(), right.len());
        match self.0 {
            CodeIsa::Portable => left
                .iter()
                .zip(right)
                .map(|(&l, &r)| i32::from(l) * i32::from(r))
                .sum(),
            // SAFETY: `detect` or `supported` confirmed AVX2.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx2 => unsafe { code_x86::dot_avx2(left, right) },
            // SAFETY: `detect` or `supported` confirmed AVX-512F/BW/VNNI.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx512Vnni => unsafe { code_x86::dot_avx512_vnni(left, right) },
        }
    }
}

/// x86 centroid-code kernels; each requires its target features at runtime
/// (callers must check) and reads only within the shorter slice.
#[cfg(target_arch = "x86_64")]
mod code_x86 {
    use std::arch::x86_64::{
        __m256i, __m512i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_add_epi32,
        _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_setzero_si256, _mm512_dpbusd_epi32, _mm512_loadu_si512,
        _mm512_maskz_loadu_epi8, _mm512_reduce_add_epi32, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_xor_si512,
    };

    /// Sign-extends to `i16` and multiply-adds adjacent pairs (each pair sum
    /// is at most `2 * 127 * 127`, so `vpmaddwd` is exact); a scalar tail
    /// covers `len % 32`.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_avx2(left: &[i8], right: &[i8]) -> i32 {
        const LANES: usize = 32;
        let len = left.len().min(right.len());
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
            let products = [
                (_mm256_castsi256_si128(l), _mm256_castsi256_si128(r)),
                (
                    _mm256_extracti128_si256::<1>(l),
                    _mm256_extracti128_si256::<1>(r),
                ),
            ];
            for (l, r) in products {
                acc = _mm256_add_epi32(
                    acc,
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(l), _mm256_cvtepi8_epi16(r)),
                );
            }
            offset += LANES;
        }
        let half = _mm_add_epi32(
            _mm256_castsi256_si128(acc),
            _mm256_extracti128_si256::<1>(acc),
        );
        let quad = _mm_add_epi32(half, _mm_shuffle_epi32::<0b01_00_11_10>(half));
        let pair = _mm_add_epi32(quad, _mm_shuffle_epi32::<0b10_11_00_01>(quad));
        let tail: i32 = left[offset..len]
            .iter()
            .zip(&right[offset..len])
            .map(|(&l, &r)| i32::from(l) * i32::from(r))
            .sum();
        _mm_cvtsi128_si32(pair) + tail
    }

    /// `vpdpbusd` multiplies unsigned by signed bytes, so `right` is biased to
    /// `r + 128 ∈ [1, 255]` by flipping the sign bit; a second `vpdpbusd`
    /// against all-ones accumulates `sum(left)`, and the exact dot is
    /// `sum((r + 128) * l) - 128 * sum(l)`. Partial sums stay below
    /// `255 * 127 * MAX_DIMENSION < i32::MAX`. The tail uses zero-masked
    /// loads: a zeroed `left` byte contributes nothing to either sum.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_avx512_vnni(left: &[i8], right: &[i8]) -> i32 {
        const LANES: usize = 64;
        let len = left.len().min(right.len());
        let sign_bit = _mm512_set1_epi8(i8::MIN);
        let ones = _mm512_set1_epi8(1);
        let mut acc = _mm512_setzero_si512();
        let mut sum = _mm512_setzero_si512();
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
            sum = _mm512_dpbusd_epi32(sum, ones, l);
            offset += LANES;
        }
        _mm512_reduce_add_epi32(acc) - 128 * _mm512_reduce_add_epi32(sum)
    }
}
