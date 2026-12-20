//! Query preparation and distance bounds for center-relative sign codes.
//!
//! A [`RaBitQQuery`] is prepared once per Search: it keeps the rotated query
//! `q` for exact per-leaf center terms and its symmetric `i8` quantization
//! `q̂ = s * a` (zero-padded to whole 64-bit words), encoded as the lookup
//! tables of the detected kernel for exact integer bit sums. [`LeafProbe`]
//! holds the per-leaf terms, and [`RaBitQQuery::block_bounds`] returns
//! optimistic and pessimistic distances for one FastScan block of a leaf.

use std::fmt;

use super::I8CodeRef;
use super::blocks::{BLOCK, BlockFactors, SignBlock};
use super::dot::DotKernel;

#[cfg(test)]
use crate::api::{Error, Result};
use crate::api::{MAX_DIMENSION, Metric};

// Weighted integer dots `sum(a_i * c_i)` (with `|a_i| <= 127`, `c_i <= 3`)
// and bias terms `3 * sum(a_i)` stay exact in `i32`.
const _: () = assert!(127 * 3 * MAX_DIMENSION <= i32::MAX as usize);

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
    /// Exact `sum(a)` of the `i8` components `a`.
    component_sum: i32,
    /// Dequantization scale `s` (`q̂ = s * a`).
    scale: f64,
    /// `||q - q̂||`, the worst-case slope of replacing `q` by `q̂`.
    quantization_error: f64,
    /// Lookup tables of `a`, zero-padded to whole 64-bit sign words, in
    /// `kernel`'s layout.
    tables: Vec<u8>,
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
        self.query.len() * size_of::<f64>() + self.tables.capacity()
    }

    /// Returns the configured query vector dimension.
    pub(crate) fn dimension(&self) -> usize {
        self.query.len()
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
        Self::prepare(components, metric, DotKernel::detect())
    }

    /// Prepares a valid rotated query for a specific kernel, for cross-kernel
    /// parity tests.
    #[cfg(test)]
    pub(super) fn with_kernel(components: &[f32], metric: Metric, kernel: DotKernel) -> Self {
        Self::prepare(components, metric, kernel)
    }

    fn prepare(components: &[f32], metric: Metric, kernel: DotKernel) -> Self {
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
        Self {
            metric,
            query,
            norm_squared,
            tables: kernel.tables(&quantized),
            component_sum,
            scale,
            quantization_error: error_sq.sqrt(),
            kernel,
        }
    }

    /// Lookup tables in the prepared kernel's layout.
    #[inline]
    pub(super) fn tables(&self) -> &[u8] {
        &self.tables
    }

    /// Computes the per-leaf terms once before scanning the leaf's entries.
    pub(crate) fn probe(&self, center: I8CodeRef<'_>) -> LeafProbe {
        debug_assert_eq!(center.codes.len(), self.query.len());
        self.kernel.probe(self, center)
    }

    /// Writes the distance bounds of every lane of `block`, a block of a leaf
    /// probed by `probe` whose rows hold this query's padded word count.
    /// Padding lanes receive unspecified bounds.
    #[inline]
    pub(crate) fn block_bounds(
        &self,
        probe: LeafProbe,
        block: SignBlock<'_>,
        out: &mut BlockBounds,
    ) {
        self.kernel.block_bounds(self, probe, block, out);
    }
}

impl fmt::Debug for RaBitQQuery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RaBitQQuery([REDACTED])")
    }
}

/// Exact `<q, ĉ>` and the derived per-leaf terms, shared by every kernel.
///
/// Eight independent `f64` lanes let the loop vectorize; the reduction order
/// is fixed, so the result is deterministic.
#[inline(always)]
pub(super) fn probe(query: &RaBitQQuery, center: I8CodeRef<'_>) -> LeafProbe {
    let (query_blocks, query_tail) = query.query.as_chunks::<8>();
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
    let center_norm_sq = center.norm_sq();
    let distance_sq = query.norm_squared - 2.0 * query_center + center_norm_sq;
    LeafProbe {
        query_center,
        center_norm_sq,
        distance: distance_sq.max(0.0).sqrt(),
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

/// Distance bounds of every lane of one block, as columns.
#[derive(Clone, Debug)]
pub(crate) struct BlockBounds {
    pub(crate) optimistic: [f64; BLOCK],
    pub(crate) pessimistic: [f64; BLOCK],
}

impl Default for BlockBounds {
    fn default() -> Self {
        Self {
            optimistic: [0.0; BLOCK],
            pessimistic: [0.0; BLOCK],
        }
    }
}

impl BlockBounds {
    /// Bit `lane` is set for each lane that may change a candidate pool
    /// whose certification threshold is `threshold`: its optimistic bound
    /// reaches the threshold or its pessimistic bound is below it.
    ///
    /// Lanes are independent and branch-free, so the comparisons vectorize.
    #[inline]
    #[expect(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "`!(optimistic > threshold)` keeps a NaN bound admitted exactly like the scalar certification test, without relying on bounds never being NaN"
    )]
    pub(crate) fn admission_mask(&self, threshold: f64) -> u32 {
        self.optimistic
            .iter()
            .zip(&self.pessimistic)
            .enumerate()
            .fold(0, |mask, (lane, (&optimistic, &pessimistic))| {
                let keep = !(optimistic > threshold) | (pessimistic < threshold);
                mask | (u32::from(keep) << lane)
            })
    }

    /// Bounds of `lane`.
    #[inline]
    pub(crate) fn lane(&self, lane: usize) -> DistanceBounds {
        DistanceBounds {
            optimistic: self.optimistic[lane],
            pessimistic: self.pessimistic[lane],
        }
    }
}

/// Ranking distance for inner product `dot`: smaller is better and
/// decreasing in `dot` for every metric.
trait Ranking {
    fn distance(query_norm_sq: f64, vector_norm_sq: f64, dot: f64) -> f64;
}

struct InnerProduct;
struct Cosine;
struct L2;

impl Ranking for InnerProduct {
    #[inline(always)]
    fn distance(_: f64, _: f64, dot: f64) -> f64 {
        -dot
    }
}

impl Ranking for Cosine {
    #[inline(always)]
    fn distance(_: f64, _: f64, dot: f64) -> f64 {
        1.0 - dot
    }
}

impl Ranking for L2 {
    #[inline(always)]
    fn distance(query_norm_sq: f64, vector_norm_sq: f64, dot: f64) -> f64 {
        (query_norm_sq + vector_norm_sq - 2.0 * dot).max(0.0)
    }
}

/// Turns exact bit-plane sums into the bounds of every lane, shared by every
/// kernel (and compiled with its target features).
#[inline(always)]
pub(super) fn block_bounds(
    query: &RaBitQQuery,
    probe: LeafProbe,
    sums: &[i32; BLOCK],
    factors: &BlockFactors,
    bits: u8,
    out: &mut BlockBounds,
) {
    let max_level = (1_i32 << bits) - 1;
    match query.metric {
        Metric::InnerProduct => lanes::<InnerProduct>(query, probe, sums, factors, max_level, out),
        Metric::Cosine => lanes::<Cosine>(query, probe, sums, factors, max_level, out),
        Metric::L2 => lanes::<L2>(query, probe, sums, factors, max_level, out),
    }
}

/// The RaBitQ estimate `<q, ĉ> + <ĉ, r> + alpha (<q̂, g> - <ĉ, g>)`
/// widened by `eps` times the statistical error plus the deterministic
/// `q -> q̂` and `f32`-rounding slack. Each lane is independent, so the loop
/// vectorizes without changing any result.
#[inline(always)]
#[expect(
    clippy::needless_range_loop,
    reason = "indexes eight parallel fixed-size block arrays for SIMD auto-vectorization"
)]
fn lanes<R: Ranking>(
    query: &RaBitQQuery,
    probe: LeafProbe,
    sums: &[i32; BLOCK],
    factors: &BlockFactors,
    max_level: i32,
    out: &mut BlockBounds,
) {
    let bias = max_level * query.component_sum;
    for lane in 0..BLOCK {
        let sign_dot = query.scale * f64::from(2 * sums[lane] - bias);
        let center_residual = f64::from(factors.center_residual[lane]);
        let residual_norm = f64::from(factors.residual_norm[lane]);
        let correction =
            f64::from(factors.alpha[lane]) * (sign_dot - f64::from(factors.center_signs[lane]));
        let estimate = probe.query_center + center_residual + correction;
        let statistical = probe.distance * f64::from(factors.error_unit[lane]);
        let deterministic = query.quantization_error * residual_norm
            + ROUNDING_SLACK
                * (probe.query_center.abs() + center_residual.abs() + correction.abs());
        // `||x||^2 = ||ĉ||^2 + 2 <ĉ, r> + ||r||^2`, needed only for L2.
        let vector_norm_sq =
            probe.center_norm_sq + 2.0 * center_residual + residual_norm * residual_norm;
        let optimistic = R::distance(
            query.norm_squared,
            vector_norm_sq,
            estimate + BOUND_EPSILON * statistical + deterministic,
        );
        let pessimistic = R::distance(
            query.norm_squared,
            vector_norm_sq,
            estimate - BOUND_EPSILON * statistical - deterministic,
        );
        let unscreenable = factors.error_unit[lane] == f32::INFINITY;
        out.optimistic[lane] = if unscreenable {
            f64::NEG_INFINITY
        } else {
            optimistic
        };
        out.pessimistic[lane] = if unscreenable {
            f64::INFINITY
        } else {
            pessimistic
        };
    }
}
