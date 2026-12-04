//! Integer query/code dots for approximate RaBitQ leaf scoring.

use std::fmt;

#[cfg(test)]
use crate::api::{Error, Result};
use crate::api::{MAX_DIMENSION, Metric};

#[cfg(test)]
use super::RaBitQ;
use super::{CodeHeader, DecodedRaBitQ};

// Integer coarse dots remain exact over the public dimension limit for signed
// codes in [-127, 127].
const _: () = assert!(MAX_DIMENSION <= i32::MAX as usize / 127);

/// One validated, metric-specific query prepared once per Search.
pub(crate) struct RaBitQQuery {
    metric: Metric,
    norm_squared: f64,
    components: Vec<i16>,
    scale: f64,
}

impl RaBitQQuery {
    /// Query-owned components charged to routing working memory.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.components.capacity() * size_of::<i16>()
    }

    /// Returns the configured query vector dimension.
    pub(crate) fn dimension(&self) -> usize {
        self.components.len()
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
        // Use the most precise i16 query that keeps every partial sum in i32
        // for signed i8 codes in [-127, 127].
        let query_limit =
            f64::from(i16::MAX).min((i32::MAX as usize / (127 * components.len())) as f64);
        let scale = if max_component == 0.0 {
            1.0
        } else {
            max_component / query_limit
        };
        let mut quantized_components = Vec::with_capacity(components.len());
        for &component in components {
            let quantized = (f64::from(component) / scale)
                .round()
                .clamp(-query_limit, query_limit) as i16;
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
    rough_distance(&code.header, query, dot)
}

/// Computes one rough score for a validated code matching `query.dimension()`.
///
/// For any validated finite `f32` query and decoded `CodeHeader`, every
/// intermediate product stays below `3.1e85 << f64::MAX`, so the result is
/// guaranteed finite.
pub(super) fn score_rough(code: &DecodedRaBitQ<&[i8]>, query: &RaBitQQuery) -> f64 {
    debug_assert_eq!(code.codes.len(), query.components.len());
    let sum = dot_i16_i8(&query.components, code.codes);
    let dot = f64::from(sum) * query.scale * f64::from(code.header.scale);
    rough_distance(&code.header, query, dot)
}

/// Scores four contiguous leaf codes together, loading each query chunk once.
///
/// Callers must verify that every code slice matches `query.dimension()` before
/// invoking this hot-path kernel.
pub(crate) fn score_rough_batch4(
    codes: [DecodedRaBitQ<&[i8]>; 4],
    query: &RaBitQQuery,
) -> [f64; 4] {
    debug_assert!(
        codes
            .iter()
            .all(|code| code.codes.len() == query.components.len())
    );
    let sums = dot_i16_i8_4(
        &query.components,
        [
            codes[0].codes,
            codes[1].codes,
            codes[2].codes,
            codes[3].codes,
        ],
    );
    let query_scale = query.scale;
    let dots = [
        f64::from(sums[0]) * query_scale * f64::from(codes[0].header.scale),
        f64::from(sums[1]) * query_scale * f64::from(codes[1].header.scale),
        f64::from(sums[2]) * query_scale * f64::from(codes[2].header.scale),
        f64::from(sums[3]) * query_scale * f64::from(codes[3].header.scale),
    ];
    match query.metric {
        Metric::InnerProduct => [-dots[0], -dots[1], -dots[2], -dots[3]],
        Metric::Cosine => [1.0 - dots[0], 1.0 - dots[1], 1.0 - dots[2], 1.0 - dots[3]],
        Metric::L2 => {
            let norm_sq = query.norm_squared;
            std::array::from_fn(|lane| {
                let scale = f64::from(codes[lane].header.scale);
                (norm_sq + scale * scale * f64::from(codes[lane].header.code_norm_squared)
                    - 2.0 * dots[lane])
                    .max(0.0)
            })
        }
    }
}

#[inline(always)]
fn reduce_i32_8(acc: [i32; 8]) -> i32 {
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// Exact `i16 × i8 -> i32` dot product keeping 8 vector lanes live across blocks
/// so LLVM emits widening MACs without per-block horizontal reductions.
#[inline]
fn dot_i16_i8(query: &[i16], code: &[i8]) -> i32 {
    let (q_chunks, q_tail) = query.as_chunks::<8>();
    let (c_chunks, c_tail) = code.as_chunks::<8>();
    let blocks = q_chunks.len().min(c_chunks.len());
    let tail = q_tail.len().min(c_tail.len());
    let (q_chunks, c_chunks) = (&q_chunks[..blocks], &c_chunks[..blocks]);
    let (q_tail, c_tail) = (&q_tail[..tail], &c_tail[..tail]);
    let mut acc = [0_i32; 8];
    for blk in 0..blocks {
        let qb = &q_chunks[blk];
        let cb = &c_chunks[blk];
        for k in 0..8 {
            acc[k] += i32::from(qb[k]) * i32::from(cb[k]);
        }
    }
    let mut sum = reduce_i32_8(acc);
    for k in 0..tail {
        sum += i32::from(q_tail[k]) * i32::from(c_tail[k]);
    }
    sum
}

/// Exact 4-way `i16 × i8 -> i32` dot product sharing query loads while holding
/// four `[i32; 8]` vector accumulators across blocks (zero inner-loop horizontal
/// reductions or SIMD-to-GPR domain crossings).
#[inline]
fn dot_i16_i8_4(query: &[i16], codes: [&[i8]; 4]) -> [i32; 4] {
    let (q_chunks, q_tail) = query.as_chunks::<8>();
    let (c0_chunks, c0_tail) = codes[0].as_chunks::<8>();
    let (c1_chunks, c1_tail) = codes[1].as_chunks::<8>();
    let (c2_chunks, c2_tail) = codes[2].as_chunks::<8>();
    let (c3_chunks, c3_tail) = codes[3].as_chunks::<8>();
    let blocks = q_chunks
        .len()
        .min(c0_chunks.len())
        .min(c1_chunks.len())
        .min(c2_chunks.len())
        .min(c3_chunks.len());
    let tail = q_tail
        .len()
        .min(c0_tail.len())
        .min(c1_tail.len())
        .min(c2_tail.len())
        .min(c3_tail.len());
    let (q_chunks, c0_chunks, c1_chunks, c2_chunks, c3_chunks) = (
        &q_chunks[..blocks],
        &c0_chunks[..blocks],
        &c1_chunks[..blocks],
        &c2_chunks[..blocks],
        &c3_chunks[..blocks],
    );
    let (q_tail, c0_tail, c1_tail, c2_tail, c3_tail) = (
        &q_tail[..tail],
        &c0_tail[..tail],
        &c1_tail[..tail],
        &c2_tail[..tail],
        &c3_tail[..tail],
    );
    let mut acc0 = [0_i32; 8];
    let mut acc1 = [0_i32; 8];
    let mut acc2 = [0_i32; 8];
    let mut acc3 = [0_i32; 8];
    for blk in 0..blocks {
        let qb = &q_chunks[blk];
        let b0 = &c0_chunks[blk];
        let b1 = &c1_chunks[blk];
        let b2 = &c2_chunks[blk];
        let b3 = &c3_chunks[blk];
        for k in 0..8 {
            let qv = i32::from(qb[k]);
            acc0[k] += qv * i32::from(b0[k]);
            acc1[k] += qv * i32::from(b1[k]);
            acc2[k] += qv * i32::from(b2[k]);
            acc3[k] += qv * i32::from(b3[k]);
        }
    }
    let mut s0 = reduce_i32_8(acc0);
    let mut s1 = reduce_i32_8(acc1);
    let mut s2 = reduce_i32_8(acc2);
    let mut s3 = reduce_i32_8(acc3);
    for k in 0..tail {
        let qv = i32::from(q_tail[k]);
        s0 += qv * i32::from(c0_tail[k]);
        s1 += qv * i32::from(c1_tail[k]);
        s2 += qv * i32::from(c2_tail[k]);
        s3 += qv * i32::from(c3_tail[k]);
    }
    [s0, s1, s2, s3]
}

/// Metric-specific rough score shared by single-code scoring and tests.
fn rough_distance(header: &CodeHeader, query: &RaBitQQuery, dot: f64) -> f64 {
    match query.metric {
        Metric::InnerProduct => -dot,
        Metric::Cosine => 1.0 - dot,
        Metric::L2 => {
            let scale = f64::from(header.scale);
            (query.norm_squared + scale * scale * f64::from(header.code_norm_squared) - 2.0 * dot)
                .max(0.0)
        }
    }
}
