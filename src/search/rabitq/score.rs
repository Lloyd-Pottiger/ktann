//! Query preparation and distance bounds for center-relative sign codes.
//!
//! A [`RaBitQQuery`] is prepared once per Search: it keeps the rotated query
//! `q` for exact per-leaf center terms and its symmetric `i8` quantization
//! `q̂ = s * a` (zero-padded to whole 64-bit words) for exact integer sign
//! sums. [`LeafProbe`] holds the per-leaf terms, and [`bounds4`] returns
//! optimistic and pessimistic distances for four entries of one leaf.

use std::fmt;

use super::dot::{DotKernel, bit_planes};
use super::sign::{CenterView, SignFactors};

#[cfg(test)]
use crate::api::{Error, Result};
use crate::api::{MAX_DIMENSION, Metric};

// Masked sums of `i8` query components stay exact in `i32`.
const _: () = assert!(127 * MAX_DIMENSION <= i32::MAX as usize);

/// Symmetric signed `i8` query quantization bound.
const QUERY_QUANT_MAX: f64 = 127.0;

/// Confidence multiplier `eps` on the RaBitQ estimator error.
///
/// In an offline Cohere 1M simulation (k = 100, M = 125, beam 384), the
/// two-phase certified set at `eps = 2.0` held 1.8% of scanned entries and
/// lost no Recall@100 (`eps = 1.5`: 1.1%, -0.0001).
const BOUND_EPSILON: f64 = 2.0;

/// Relative slack covering `f32` rounding of the stored factors.
const ROUNDING_SLACK: f64 = 4.0 * f32::EPSILON as f64;

/// One validated, metric-specific query prepared once per Search.
pub(crate) struct RaBitQQuery {
    metric: Metric,
    /// Rotated query components `q`.
    query: Box<[f64]>,
    /// `||q||^2`.
    norm_squared: f64,
    /// `i8` components `a`, zero-padded to a multiple of 64.
    components: Vec<i8>,
    /// Exact `sum(a)`.
    component_sum: i32,
    /// Dequantization scale `s` (`q̂ = s * a`).
    scale: f64,
    /// `||q - q̂||`, the worst-case slope of replacing `q` by `q̂`.
    quantization_error: f64,
    /// Bit planes of `components` for popcount kernels; empty otherwise.
    planes: Vec<u64>,
    kernel: DotKernel,
}

/// Per-leaf query terms: `<q, ĉ>`, `||ĉ||^2`, and `||q - ĉ||`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LeafProbe {
    query_center: f64,
    center_norm_sq: f64,
    distance: f64,
}

impl RaBitQQuery {
    /// Query-owned buffers charged to routing working memory.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.query.len() * size_of::<f64>()
            + self.components.capacity() * size_of::<i8>()
            + self.planes.capacity() * size_of::<u64>()
    }

    /// Returns the configured query vector dimension.
    pub(crate) fn dimension(&self) -> usize {
        self.query.len()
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

    /// Prepares a rotated query whose dimension and finiteness were already
    /// established during search preprocessing.
    pub(crate) fn from_validated(components: &[f32], metric: Metric) -> Self {
        debug_assert!((1..=MAX_DIMENSION).contains(&components.len()));
        debug_assert!(components.iter().all(|component| component.is_finite()));
        let query: Box<[f64]> = components.iter().map(|&c| f64::from(c)).collect();
        let norm_squared = query.iter().map(|q| q * q).sum();
        let max_component = query.iter().fold(0.0_f64, |max, q| max.max(q.abs()));
        let scale = if max_component == 0.0 {
            1.0
        } else {
            max_component / QUERY_QUANT_MAX
        };
        let mut quantized = Vec::with_capacity(components.len().div_ceil(64) * 64);
        let mut component_sum = 0_i32;
        let mut error_sq = 0.0_f64;
        for &q in &query {
            let a = (q / scale).round().clamp(-QUERY_QUANT_MAX, QUERY_QUANT_MAX) as i8;
            quantized.push(a);
            component_sum += i32::from(a);
            let residual = q - scale * f64::from(a);
            error_sq += residual * residual;
        }
        quantized.resize(components.len().div_ceil(64) * 64, 0);
        let kernel = DotKernel::detect();
        let planes = if kernel.bit_sums_use_planes() {
            bit_planes(&quantized)
        } else {
            Vec::new()
        };
        Self {
            metric,
            query,
            norm_squared,
            components: quantized,
            component_sum,
            scale,
            quantization_error: error_sq.sqrt(),
            planes,
            kernel,
        }
    }

    /// Replaces the detected kernel, for cross-kernel parity tests.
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

    /// Computes the per-leaf terms once before scanning the leaf's entries.
    pub(crate) fn probe(&self, center: CenterView<'_>, center_norm_sq: f64) -> LeafProbe {
        debug_assert_eq!(center.codes.len(), self.query.len());
        // Eight independent `f64` lanes let the loop vectorize; the reduction
        // order is fixed, so the result is deterministic.
        let (query_blocks, query_tail) = self.query.as_chunks::<8>();
        let (code_blocks, code_tail) = center.codes.as_chunks::<8>();
        let mut lanes = [0.0_f64; 8];
        for (q, c) in query_blocks.iter().zip(code_blocks) {
            for lane in 0..8 {
                lanes[lane] += q[lane] * f64::from(c[lane]);
            }
        }
        let tail: f64 = query_tail
            .iter()
            .zip(code_tail)
            .map(|(&q, &c)| q * f64::from(c))
            .sum();
        let integer = lanes.iter().sum::<f64>() + tail;
        let query_center = f64::from(center.scale) * integer;
        let distance_sq = self.norm_squared - 2.0 * query_center + center_norm_sq;
        LeafProbe {
            query_center,
            center_norm_sq,
            distance: distance_sq.max(0.0).sqrt(),
        }
    }

    /// Exact `sum(a_i)` over the set bits of each sign row.
    #[inline(always)]
    fn bit_sums<const N: usize>(&self, bits: [&[u64]; N]) -> [i32; N] {
        self.kernel.bit_sums(&self.components, &self.planes, bits)
    }
}

impl fmt::Debug for RaBitQQuery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RaBitQQuery([REDACTED])")
    }
}

/// Optimistic (lower) and pessimistic (upper) distance bounds of one entry.
///
/// Both are finite for screenable entries; an unscreenable entry yields
/// `(-inf, +inf)` so it always enters the certified set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DistanceBounds {
    pub(crate) optimistic: f64,
    pub(crate) pessimistic: f64,
}

/// Returns distance bounds for four entries of one leaf.
///
/// `metric` must equal `query.metric()` (hoisted so callers can dispatch
/// once per leaf), and every `bits` row holds `query`'s padded word count.
#[inline(always)]
pub(crate) fn bounds4(
    metric: Metric,
    query: &RaBitQQuery,
    probe: LeafProbe,
    bits: [&[u64]; 4],
    factors: [SignFactors; 4],
) -> [DistanceBounds; 4] {
    debug_assert_eq!(metric, query.metric);
    let sums = query.bit_sums(bits);
    std::array::from_fn(|lane| {
        let entry = factors[lane];
        if entry.error_unit.is_infinite() {
            return DistanceBounds {
                optimistic: f64::NEG_INFINITY,
                pessimistic: f64::INFINITY,
            };
        }
        let sign_dot = query.scale * f64::from(2 * sums[lane] - query.component_sum);
        let center_residual = f64::from(entry.center_residual);
        let residual_norm = f64::from(entry.residual_norm);
        let correction = f64::from(entry.alpha) * (sign_dot - f64::from(entry.center_signs));
        let estimate = probe.query_center + center_residual + correction;
        // Statistical error, the `q -> q̂` substitution bound, and slack for
        // the `f32` rounding of stored factors.
        let statistical = probe.distance * f64::from(entry.error_unit);
        let deterministic = query.quantization_error * residual_norm
            + ROUNDING_SLACK
                * (probe.query_center.abs() + center_residual.abs() + correction.abs());
        // `||x||^2 = ||ĉ||^2 + 2 <ĉ, r> + ||r||^2`, needed only for L2.
        let vector_norm_sq =
            probe.center_norm_sq + 2.0 * center_residual + residual_norm * residual_norm;
        DistanceBounds {
            optimistic: distance(
                metric,
                query.norm_squared,
                vector_norm_sq,
                estimate + BOUND_EPSILON * statistical + deterministic,
            ),
            pessimistic: distance(
                metric,
                query.norm_squared,
                vector_norm_sq,
                estimate - BOUND_EPSILON * statistical - deterministic,
            ),
        }
    })
}

/// Ranking distance for inner product `dot`: smaller is better and
/// decreasing in `dot` for every metric.
#[inline(always)]
fn distance(metric: Metric, query_norm_sq: f64, vector_norm_sq: f64, dot: f64) -> f64 {
    match metric {
        Metric::InnerProduct => -dot,
        Metric::Cosine => 1.0 - dot,
        Metric::L2 => (query_norm_sq + vector_norm_sq - 2.0 * dot).max(0.0),
    }
}
