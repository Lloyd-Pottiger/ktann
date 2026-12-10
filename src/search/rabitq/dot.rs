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

    /// Returns the exact dot of `query` with each of the `N` (1 or 4) codes.
    ///
    /// `query_sum` must equal `sum(query)`, and every code must have
    /// `query.len()` components (kernels stay memory-safe for shorter codes,
    /// but the result is then unspecified).
    #[inline(always)]
    pub(super) fn dot<const N: usize>(
        self,
        query: &[i8],
        query_sum: i32,
        codes: [&[i8]; N],
    ) -> [i32; N] {
        debug_assert!(codes.iter().all(|code| code.len() == query.len()));
        debug_assert_eq!(query_sum, query.iter().map(|&q| i32::from(q)).sum::<i32>());
        match self.0 {
            CodeIsa::Portable => code_portable::dot(query, codes),
            // SAFETY: `detect` or `supported` confirmed AVX2.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx2 => unsafe { code_x86::dot_avx2(query, codes) },
            // SAFETY: `detect` or `supported` confirmed AVX-512F/BW/VNNI.
            #[cfg(target_arch = "x86_64")]
            CodeIsa::Avx512Vnni => unsafe { code_x86::dot_avx512_vnni(query, query_sum, codes) },
        }
    }
}

mod code_portable {
    /// Dispatches to the one- and four-code shapes LLVM vectorizes well.
    #[inline(always)]
    pub(super) fn dot<const N: usize>(query: &[i8], codes: [&[i8]; N]) -> [i32; N] {
        if let Ok(codes) = <[&[i8]; 4]>::try_from(codes.as_slice()) {
            let sums = dot4(query, codes);
            return std::array::from_fn(|lane| sums[lane]);
        }
        codes.map(|code| dot1(query, code))
    }

    /// One contiguous reduction so LLVM vectorizes it without inner-loop
    /// horizontal reductions.
    #[inline]
    fn dot1(query: &[i8], code: &[i8]) -> i32 {
        query
            .iter()
            .zip(code)
            .map(|(&q, &c)| i32::from(q) * i32::from(c))
            .sum()
    }

    /// Four independent reductions sharing query loads.
    #[inline]
    fn dot4(query: &[i8], codes: [&[i8]; 4]) -> [i32; 4] {
        let len = codes
            .iter()
            .fold(query.len(), |len, code| len.min(code.len()));
        let query = &query[..len];
        let [c0, c1, c2, c3] = codes.map(|code| &code[..len]);
        let mut sums = [0_i32; 4];
        for i in 0..len {
            let q = i32::from(query[i]);
            sums[0] += q * i32::from(c0[i]);
            sums[1] += q * i32::from(c1[i]);
            sums[2] += q * i32::from(c2[i]);
            sums[3] += q * i32::from(c3[i]);
        }
        sums
    }
}

/// x86 centroid-code kernels; each requires its target features at runtime
/// (callers must check) and reads only within the shortest slice.
#[cfg(target_arch = "x86_64")]
mod code_x86 {
    use std::arch::x86_64::{
        __m256i, __m512i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_add_epi32,
        _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_setzero_si256, _mm512_dpbusd_epi32, _mm512_loadu_si512,
        _mm512_maskz_loadu_epi8, _mm512_reduce_add_epi32, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_xor_si512,
    };

    #[inline(always)]
    fn common_len<const N: usize>(query: &[i8], codes: &[&[i8]; N]) -> usize {
        codes
            .iter()
            .fold(query.len(), |len, code| len.min(code.len()))
    }

    /// Sign-extends to `i16` and multiply-adds adjacent pairs (each pair sum
    /// is at most `2 * 127 * 127`, so `vpmaddwd` is exact); a scalar tail
    /// covers `len % 32`.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_avx2<const N: usize>(query: &[i8], codes: [&[i8]; N]) -> [i32; N] {
        const LANES: usize = 32;
        let len = common_len(query, &codes);
        let mut acc = [_mm256_setzero_si256(); N];
        let mut offset = 0;
        while offset + LANES <= len {
            // SAFETY: `offset + 32 <= len` keeps both 32-byte reads in bounds.
            let q = unsafe { _mm256_loadu_si256(query.as_ptr().add(offset).cast::<__m256i>()) };
            let q_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q));
            let q_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q));
            for (acc, code) in acc.iter_mut().zip(codes) {
                // SAFETY: as above.
                let c = unsafe { _mm256_loadu_si256(code.as_ptr().add(offset).cast::<__m256i>()) };
                let c_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(c));
                let c_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(c));
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(q_lo, c_lo));
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(q_hi, c_hi));
            }
            offset += LANES;
        }
        std::array::from_fn(|lane| {
            let acc = acc[lane];
            let half = _mm_add_epi32(
                _mm256_castsi256_si128(acc),
                _mm256_extracti128_si256::<1>(acc),
            );
            let quad = _mm_add_epi32(half, _mm_shuffle_epi32::<0b01_00_11_10>(half));
            let pair = _mm_add_epi32(quad, _mm_shuffle_epi32::<0b10_11_00_01>(quad));
            let tail: i32 = query[offset..len]
                .iter()
                .zip(&codes[lane][offset..len])
                .map(|(&q, &c)| i32::from(q) * i32::from(c))
                .sum();
            _mm_cvtsi128_si32(pair) + tail
        })
    }

    /// `vpdpbusd` multiplies unsigned by signed bytes, so codes are biased to
    /// `c + 128 ∈ [1, 255]` by flipping the sign bit and the exact dot is
    /// `sum((c + 128) * q) - 128 * sum(q)`. Partial sums stay below
    /// `255 * 127 * MAX_DIMENSION < i32::MAX`. The tail uses zero-masked
    /// loads: a zeroed query byte contributes nothing.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F, AVX-512BW, and AVX-512 VNNI.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_avx512_vnni<const N: usize>(
        query: &[i8],
        query_sum: i32,
        codes: [&[i8]; N],
    ) -> [i32; N] {
        const LANES: usize = 64;
        let len = common_len(query, &codes);
        let sign_bit = _mm512_set1_epi8(i8::MIN);
        let mut acc = [_mm512_setzero_si512(); N];
        let mut offset = 0;
        while offset + LANES <= len {
            // SAFETY: `offset + 64 <= len` keeps both 64-byte reads in bounds.
            let q = unsafe { _mm512_loadu_si512(query.as_ptr().add(offset).cast::<__m512i>()) };
            for (acc, code) in acc.iter_mut().zip(codes) {
                // SAFETY: as above.
                let c = unsafe { _mm512_loadu_si512(code.as_ptr().add(offset).cast::<__m512i>()) };
                *acc = _mm512_dpbusd_epi32(*acc, _mm512_xor_si512(c, sign_bit), q);
            }
            offset += LANES;
        }
        if offset < len {
            let mask = u64::MAX >> (LANES - (len - offset));
            // SAFETY: masked-off bytes are neither read nor faulted; the mask
            // covers exactly `offset..len`.
            let q = unsafe { _mm512_maskz_loadu_epi8(mask, query.as_ptr().add(offset)) };
            for (acc, code) in acc.iter_mut().zip(codes) {
                // SAFETY: as above.
                let c = unsafe { _mm512_maskz_loadu_epi8(mask, code.as_ptr().add(offset)) };
                *acc = _mm512_dpbusd_epi32(*acc, _mm512_xor_si512(c, sign_bit), q);
            }
        }
        let bias = 128 * query_sum;
        acc.map(|acc| _mm512_reduce_add_epi32(acc) - bias)
    }
}
