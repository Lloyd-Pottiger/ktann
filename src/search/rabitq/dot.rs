//! Exact integer kernels: sign-code bit sums for leaf scanning and
//! `i8 x i8` dots for centroid-code routing ([`CodeDot`]).
//!
//! A bit sum is `sum(a_i)` over the set bits of one sign row for the `i8`
//! query `a`, i.e. an integer dot with a 0/1 vector. Every kernel returns the
//! exact `i32`, so bounds are bit-identical across kernels and hosts; only
//! throughput differs. [`DotKernel::detect`] selects the fastest kernel the
//! running CPU supports once per prepared query.
//!
//! The portable kernel is safe Rust over bit planes of `a + 128` whose
//! popcounts auto-vectorize (ARM64 NEON `cnt`; on x86 it measured faster than
//! hardware `popcnt` loops). On `x86_64` this module also holds the crate's
//! only `unsafe` code: AVX-512 VNNI and AVX2 kernels behind runtime
//! detection.

/// One bit-sum implementation, selected once per prepared query.
///
/// The variant is private so that a SIMD kernel can only be obtained after
/// runtime detection proves the CPU supports it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct DotKernel(Isa);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Isa {
    /// Safe bit-plane popcounts for every target.
    Portable,
    /// 512-bit zero-masked `vpdpbusd`.
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
}

impl Isa {
    /// Every kernel in ascending preference.
    const ALL: &[Self] = &[
        Self::Portable,
        #[cfg(target_arch = "x86_64")]
        Self::Avx512Vnni,
    ];

    /// Whether the running CPU supports this kernel; `std` caches detection.
    fn is_supported(self) -> bool {
        match self {
            Self::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => {
                std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vnni")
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

    /// Whether [`Self::bit_sums`] reads query bit planes instead of bytes.
    pub(super) fn bit_sums_use_planes(self) -> bool {
        self.0 == Isa::Portable
    }

    /// Returns `sum(query[i] for every set bit i)` for each of the `N` (1 or
    /// 4) packed sign rows.
    ///
    /// `query` is zero-padded to `64 * row.len()` components and `planes`
    /// holds its bit planes (see [`bit_planes`]) when
    /// [`Self::bit_sums_use_planes`]. Results are exact.
    #[inline(always)]
    pub(super) fn bit_sums<const N: usize>(
        self,
        query: &[i8],
        planes: &[u64],
        bits: [&[u64]; N],
    ) -> [i32; N] {
        debug_assert!(bits.iter().all(|row| query.len() == row.len() * 64));
        debug_assert!(!self.bit_sums_use_planes() || planes.len() == 8 * query.len() / 64);
        match self.0 {
            Isa::Portable => bits.map(|row| portable::bit_sum(planes, row)),
            // SAFETY: `detect` or `supported` confirmed AVX-512F/BW/VNNI.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512Vnni => unsafe { x86::bit_sums_avx512_vnni(query, bits) },
        }
    }
}

/// Packs the eight bit planes of `query[i] + 128` (`0..=254`) into
/// `planes[plane * words + word]`, `words = query.len() / 64`.
pub(super) fn bit_planes(query: &[i8]) -> Vec<u64> {
    debug_assert_eq!(query.len() % 64, 0);
    let words = query.len() / 64;
    let mut planes = vec![0_u64; 8 * words];
    for (i, &q) in query.iter().enumerate() {
        let biased = (i32::from(q) + 128) as u32;
        for plane in 0..8 {
            planes[plane * words + i / 64] |= u64::from((biased >> plane) & 1) << (i % 64);
        }
    }
    planes
}

mod portable {
    /// Bit-plane popcounts: `sum((a + 128) * b) = sum_j 2^j popcount(P_j & b)`,
    /// minus `128 * popcount(b)`.
    #[inline(always)]
    pub(super) fn bit_sum(planes: &[u64], row: &[u64]) -> i32 {
        let words = row.len();
        let ones: u32 = row.iter().map(|word| word.count_ones()).sum();
        let mut biased = 0_u32;
        for (plane, plane_words) in planes.chunks_exact(words).enumerate() {
            let count: u32 = plane_words
                .iter()
                .zip(row)
                .map(|(p, b)| (p & b).count_ones())
                .sum();
            biased += count << plane;
        }
        biased as i32 - 128 * ones as i32
    }
}

/// x86 SIMD kernel; requires its target features at runtime (callers must
/// check) and reads only whole 64-byte query blocks within `query`.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::{
        __m512i, _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_maskz_mov_epi8,
        _mm512_reduce_add_epi32, _mm512_set1_epi8, _mm512_setzero_si512,
    };

    /// Expands each 64-bit sign word into a zero-masked byte vector of ones
    /// and accumulates `vpdpbusd(ones & mask, query)`, i.e. the sum of the
    /// selected signed query bytes. Partial sums are bounded by
    /// `127 * MAX_DIMENSION`, so accumulation is exact.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn bit_sums_avx512_vnni<const N: usize>(
        query: &[i8],
        bits: [&[u64]; N],
    ) -> [i32; N] {
        let words = bits
            .iter()
            .fold(query.len() / 64, |words, row| words.min(row.len()));
        let ones = _mm512_set1_epi8(1);
        let mut acc = [_mm512_setzero_si512(); N];
        for word in 0..words {
            // SAFETY: `word < query.len() / 64` keeps the 64-byte read in bounds.
            let q = unsafe { _mm512_loadu_si512(query.as_ptr().add(word * 64).cast::<__m512i>()) };
            for (acc, row) in acc.iter_mut().zip(bits) {
                let selected = _mm512_maskz_mov_epi8(row[word], ones);
                *acc = _mm512_dpbusd_epi32(*acc, selected, q);
            }
        }
        acc.map(|acc| _mm512_reduce_add_epi32(acc))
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
