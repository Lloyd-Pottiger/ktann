//! Integer query/code dots for approximate RaBitQ leaf scoring.
//!
//! Quantizes rotated queries once per search into signed `i8` components in
//! `[-127, 127]` (`RaBitQQuery`) and evaluates exact, overflow-free `i32` dots
//! over contiguous stored `i8` codes up to `MAX_DIMENSION = 16,384` with the
//! fastest [`DotKernel`] the CPU supports.

use std::fmt;

use super::dot::{DotKernel, bit_planes};

#[cfg(test)]
use crate::api::{Error, Result};
use crate::api::{MAX_DIMENSION, Metric};

// Integer coarse dots remain exact and overflow-free in `i32` over the public
// dimension limit for signed `i8` query and stored codes in [-127, 127]:
// `127 * 127 * 16_384 = 264_257_536 <= i32::MAX` (2_147_483_647).
const _: () = assert!(127 * 127 * MAX_DIMENSION <= i32::MAX as usize);
// The AVX-512 VNNI kernel accumulates codes biased into `[1, 255]`.
const _: () = assert!(255 * 127 * MAX_DIMENSION <= i32::MAX as usize);

/// Symmetric signed `i8` quantization bound matching stored RaBitQ codes.
const QUERY_QUANT_MAX: f64 = 127.0;

/// One validated, metric-specific query prepared once per Search.
pub(crate) struct RaBitQQuery {
    metric: Metric,
    norm_squared: f64,
    dimension: usize,
    /// Quantized components zero-padded to a multiple of 64 so sketch bit
    /// sums read whole words; dots use the first `dimension`.
    components: Vec<i8>,
    /// Exact `sum(components)`, consumed by biased dot kernels.
    component_sum: i32,
    scale: f64,
    /// `||q̂||²` of the dequantized query `scale * components`.
    quantized_norm_sq: f64,
    /// Bit planes of `components` when the kernel computes sketch bit sums
    /// by popcount; empty otherwise.
    planes: Vec<u64>,
    kernel: DotKernel,
}

impl RaBitQQuery {
    /// Query-owned components charged to routing working memory.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.components.capacity() * size_of::<i8>() + self.planes.capacity() * size_of::<u64>()
    }

    /// Returns the configured query vector dimension.
    pub(crate) fn dimension(&self) -> usize {
        self.dimension
    }

    /// Returns the metric configured for this query.
    #[inline]
    pub(crate) const fn metric(&self) -> Metric {
        self.metric
    }

    /// Quantizes a rotated query after validating its dimension and finiteness.
    #[cfg(test)]
    pub(crate) fn new(components: &[f32], metric: Metric) -> Result<Self> {
        if !(1..=MAX_DIMENSION).contains(&components.len())
            || components.iter().any(|component| !component.is_finite())
        {
            return Err(Error::invalid_argument());
        }
        Ok(Self::from_validated(components, metric))
    }

    /// Quantizes a rotated query whose dimension and finiteness were already
    /// established during search preprocessing.
    pub(crate) fn from_validated(components: &[f32], metric: Metric) -> Self {
        debug_assert!((1..=MAX_DIMENSION).contains(&components.len()));
        debug_assert!(components.iter().all(|component| component.is_finite()));

        let mut norm_squared = 0.0_f64;
        let mut max_component = 0.0_f64;
        for &component in components {
            let component = f64::from(component);
            max_component = max_component.max(component.abs());
            norm_squared += component * component;
        }
        // Symmetric signed `i8` quantization in [-127, 127] keeps every partial
        // and final `i32` dot sum exact up to `MAX_DIMENSION` while enabling
        // 4-way `i8 × i8 -> i32` SIMD dot instructions (e.g. NEON `sdot.4s`).
        let scale = if max_component == 0.0 {
            1.0
        } else {
            max_component / QUERY_QUANT_MAX
        };
        let mut quantized_components = Vec::with_capacity(components.len().div_ceil(64) * 64);
        let mut component_sum = 0_i32;
        for &component in components {
            let quantized = (f64::from(component) / scale)
                .round()
                .clamp(-QUERY_QUANT_MAX, QUERY_QUANT_MAX) as i8;
            quantized_components.push(quantized);
            component_sum += i32::from(quantized);
        }
        let quantized_norm_sq = scale
            * scale
            * quantized_components
                .iter()
                .map(|&a| f64::from(i32::from(a) * i32::from(a)))
                .sum::<f64>();
        quantized_components.resize(components.len().div_ceil(64) * 64, 0);
        let kernel = DotKernel::detect();
        let planes = if kernel.bit_sums_use_planes() {
            bit_planes(&quantized_components)
        } else {
            Vec::new()
        };
        Self {
            metric,
            norm_squared,
            dimension: components.len(),
            components: quantized_components,
            component_sum,
            scale,
            quantized_norm_sq,
            planes,
            kernel,
        }
    }

    /// Quantized `i8` components `a` (`q̂ = scale * a`).
    pub(super) fn components(&self) -> &[i8] {
        &self.components[..self.dimension]
    }

    /// Exact `sum(a)`.
    pub(super) const fn component_sum(&self) -> i32 {
        self.component_sum
    }

    /// Dequantization scale of `components`.
    pub(super) const fn scale(&self) -> f64 {
        self.scale
    }

    /// `||q||²` of the unquantized rotated query.
    pub(super) const fn norm_squared(&self) -> f64 {
        self.norm_squared
    }

    /// `||q̂||²` of the dequantized query.
    pub(super) const fn quantized_norm_sq(&self) -> f64 {
        self.quantized_norm_sq
    }

    /// Exact `sum(a_i)` over the set bits of each sketch row.
    #[inline(always)]
    pub(super) fn bit_sums<const N: usize>(&self, bits: [&[u64]; N]) -> [i32; N] {
        self.kernel.bit_sums(&self.components, &self.planes, bits)
    }

    /// Replaces the detected dot kernel, for cross-kernel parity tests.
    #[cfg(test)]
    pub(super) fn with_kernel(mut self, kernel: DotKernel) -> Self {
        self.kernel = kernel;
        self.planes = if kernel.bit_sums_use_planes() {
            bit_planes(&self.components)
        } else {
            Vec::new()
        };
        self
    }

    /// Exact integer dots of the quantized query with `N` codes.
    #[inline(always)]
    fn dot<const N: usize>(&self, codes: [&[i8]; N]) -> [i32; N] {
        self.kernel.dot(
            &self.components[..self.dimension],
            self.component_sum,
            codes,
        )
    }
}

impl fmt::Debug for RaBitQQuery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RaBitQQuery([REDACTED])")
    }
}

/// Computes one rough score for a validated contiguous `i8` code matching
/// `query.dimension()`.
///
/// For any validated finite `f32` query and decoded `CodeHeader`, every
/// intermediate product stays below `3.1e85 << f64::MAX`, so the result is
/// guaranteed finite.
#[inline]
pub(crate) fn score_rough(scale: f32, recon_norm_sq: f64, code: &[i8], query: &RaBitQQuery) -> f64 {
    debug_assert_eq!(code.len(), query.dimension);
    let [sum] = query.dot([code]);
    let dot = f64::from(sum) * query.scale * f64::from(scale);
    rough_distance(query.metric, query.norm_squared, recon_norm_sq, dot)
}

/// Scores four contiguous leaf codes together under a caller-hoisted `metric`,
/// loading each query chunk once.
///
/// Passing `metric` separately lets leaf scoring loops dispatch `query.metric()`
/// once per leaf so the per-chunk match folds away when inlined. Callers must
/// verify that `metric == query.metric()` and every code slice matches
/// `query.dimension()` before invoking this hot-path kernel.
#[inline(always)]
pub(crate) fn score_rough_batch4(
    metric: Metric,
    scales: [f32; 4],
    recon_norm_sq: [f64; 4],
    codes: [&[i8]; 4],
    query: &RaBitQQuery,
) -> [f64; 4] {
    debug_assert_eq!(metric, query.metric);
    debug_assert!(codes.iter().all(|code| code.len() == query.dimension));
    let sums = query.dot(codes);
    let query_scale = query.scale;
    let norm_sq = query.norm_squared;
    std::array::from_fn(|lane| {
        let dot = f64::from(sums[lane]) * query_scale * f64::from(scales[lane]);
        rough_distance(metric, norm_sq, recon_norm_sq[lane], dot)
    })
}

/// Metric-specific rough score shared by single-code and 4-way batch scoring.
#[inline(always)]
pub(super) fn rough_distance(
    metric: Metric,
    query_norm_sq: f64,
    recon_norm_sq: f64,
    dot: f64,
) -> f64 {
    match metric {
        Metric::InnerProduct => -dot,
        Metric::Cosine => 1.0 - dot,
        Metric::L2 => (query_norm_sq + recon_norm_sq - 2.0 * dot).max(0.0),
    }
}
