//! Integer query/code dots for approximate RaBitQ leaf scoring.

use std::fmt;

#[cfg(test)]
use crate::api::{Error, Result};
use crate::api::{MAX_DIMENSION, Metric};

#[cfg(test)]
use super::RaBitQ;

// Integer coarse dots remain exact and overflow-free in `i32` over the public
// dimension limit for signed `i8` query and stored codes in [-127, 127]:
// `127 * 127 * 16_384 = 264_257_536 <= i32::MAX` (2_147_483_647).
const _: () = assert!(127 * 127 * MAX_DIMENSION <= i32::MAX as usize);

/// Symmetric signed `i8` quantization bound matching stored RaBitQ codes.
const QUERY_QUANT_MAX: f64 = 127.0;

/// One validated, metric-specific query prepared once per Search.
pub(crate) struct RaBitQQuery {
    metric: Metric,
    norm_squared: f64,
    components: Vec<i8>,
    scale: f64,
}

impl RaBitQQuery {
    /// Query-owned components charged to routing working memory.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.components.capacity() * size_of::<i8>()
    }

    /// Returns the configured query vector dimension.
    pub(crate) fn dimension(&self) -> usize {
        self.components.len()
    }

    /// Returns the metric configured for this query.
    #[inline]
    pub(crate) const fn metric(&self) -> Metric {
        self.metric
    }

    /// Returns the symmetric signed `i8` quantized query components (`[-127, 127]`).
    #[cfg(test)]
    pub(super) fn components(&self) -> &[i8] {
        &self.components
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
        let mut quantized_components = Vec::with_capacity(components.len());
        for &component in components {
            let quantized = (f64::from(component) / scale)
                .round()
                .clamp(-QUERY_QUANT_MAX, QUERY_QUANT_MAX) as i8;
            quantized_components.push(quantized);
        }
        Self {
            metric,
            norm_squared,
            components: quantized_components,
            scale,
        }
    }
}

impl fmt::Debug for RaBitQQuery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RaBitQQuery([REDACTED])")
    }
}

#[cfg(test)]
pub(super) fn approximate_distance(code: &RaBitQ<'_>, query: &RaBitQQuery) -> f64 {
    debug_assert_eq!(query.components.len(), code.codes.len());
    let sum: i32 = query
        .components
        .iter()
        .zip(code.signed_codes())
        .map(|(&query, code)| i32::from(query) * i32::from(code))
        .sum();
    let dot = f64::from(sum) * query.scale * f64::from(code.header.scale);
    rough_distance(code.header.recon_norm_sq(), query, dot)
}

/// Computes one rough score for a validated contiguous `i8` code matching
/// `query.dimension()`.
///
/// For any validated finite `f32` query and decoded `CodeHeader`, every
/// intermediate product stays below `3.1e85 << f64::MAX`, so the result is
/// guaranteed finite.
#[inline]
pub(crate) fn score_rough(scale: f32, recon_norm_sq: f64, code: &[i8], query: &RaBitQQuery) -> f64 {
    debug_assert_eq!(code.len(), query.components.len());
    let sum = dot_i8_i8(&query.components, code);
    let dot = f64::from(sum) * query.scale * f64::from(scale);
    rough_distance(recon_norm_sq, query, dot)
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
    debug_assert!(
        codes
            .iter()
            .all(|code| code.len() == query.components.len())
    );
    let sums = dot_i8_i8_4(&query.components, codes);
    let query_scale = query.scale;
    let dots = [
        f64::from(sums[0]) * query_scale * f64::from(scales[0]),
        f64::from(sums[1]) * query_scale * f64::from(scales[1]),
        f64::from(sums[2]) * query_scale * f64::from(scales[2]),
        f64::from(sums[3]) * query_scale * f64::from(scales[3]),
    ];
    match metric {
        Metric::InnerProduct => [-dots[0], -dots[1], -dots[2], -dots[3]],
        Metric::Cosine => [1.0 - dots[0], 1.0 - dots[1], 1.0 - dots[2], 1.0 - dots[3]],
        Metric::L2 => {
            let norm_sq = query.norm_squared;
            std::array::from_fn(|lane| (norm_sq + recon_norm_sq[lane] - 2.0 * dots[lane]).max(0.0))
        }
    }
}

/// Exact `i8 × i8 -> i32` dot product structured as a single contiguous
/// reduction loop so LLVM auto-vectorizes directly to unrolled NEON `sdot.4s`
/// (with `sdot.2s` tail) / x86 SIMD dot instructions with zero inner-loop
/// horizontal reductions or register spills.
#[inline]
fn dot_i8_i8(query: &[i8], code: &[i8]) -> i32 {
    query
        .iter()
        .zip(code)
        .map(|(&q, &c)| i32::from(q) * i32::from(c))
        .sum()
}

/// Exact 4-way `i8 × i8 -> i32` dot product sharing query loads across four
/// independent scalar reductions so LLVM auto-vectorizes to 4-way interleaved
/// NEON `sdot.4s` (64 dimensions × 4 vectors per loop iteration) with zero
/// inner-loop horizontal reductions or stack spills.
#[inline]
fn dot_i8_i8_4(query: &[i8], codes: [&[i8]; 4]) -> [i32; 4] {
    let len = query
        .len()
        .min(codes[0].len())
        .min(codes[1].len())
        .min(codes[2].len())
        .min(codes[3].len());
    let query = &query[..len];
    let c0 = &codes[0][..len];
    let c1 = &codes[1][..len];
    let c2 = &codes[2][..len];
    let c3 = &codes[3][..len];
    let mut s0 = 0_i32;
    let mut s1 = 0_i32;
    let mut s2 = 0_i32;
    let mut s3 = 0_i32;
    for i in 0..len {
        let qv = i32::from(query[i]);
        s0 += qv * i32::from(c0[i]);
        s1 += qv * i32::from(c1[i]);
        s2 += qv * i32::from(c2[i]);
        s3 += qv * i32::from(c3[i]);
    }
    [s0, s1, s2, s3]
}

/// Metric-specific rough score shared by single-code scoring and tests.
#[inline]
fn rough_distance(recon_norm_sq: f64, query: &RaBitQQuery, dot: f64) -> f64 {
    match query.metric {
        Metric::InnerProduct => -dot,
        Metric::Cosine => 1.0 - dot,
        Metric::L2 => (query.norm_squared + recon_norm_sq - 2.0 * dot).max(0.0),
    }
}
