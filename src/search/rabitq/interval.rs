//! Integer query/code dots with conservative directed-rounding intervals.

use std::fmt;

use crate::api::{Error, MAX_DIMENSION, Metric, Result};

#[cfg(test)]
use super::RaBitQ;
use super::rounding::{add_down, add_up, multiply_down, multiply_up, sqrt_up};
use super::{ApproximateDistance, CodeHeader, DecodedRaBitQ};

// Integer coarse dots remain exact over the public dimension limit for signed
// codes in [-127, 127].
const _: () = assert!(MAX_DIMENSION <= i32::MAX as usize / 127);

/// Scalar query bounds retained for deferred conservative interval calculation.
#[derive(Clone, Copy)]
pub(crate) struct IntervalParams {
    metric: Metric,
    norm_squared_lower: f64,
    norm_squared_upper: f64,
    norm_upper: f64,
    dot_error_factor: f64,
}

/// Rough ranking score and raw scaled dot needed to defer interval construction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RoughScore {
    rough: f64,
    dot: f64,
}

impl RoughScore {
    /// Returns the rough ranking value.
    pub(crate) const fn rough(self) -> f64 {
        self.rough
    }
}

/// One validated, metric-specific query prepared once per Search.
pub(crate) struct RaBitQQuery {
    metric: Metric,
    norm_squared: f64,
    norm_squared_lower: f64,
    norm_squared_upper: f64,
    norm_upper: f64,
    /// Quantized query components, scale, and an upper bound on dot error.
    components: Vec<i16>,
    scale: f64,
    dot_error_factor: f64,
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

    /// Copies the scalar query bounds needed for deferred interval calculation.
    pub(crate) const fn interval_params(&self) -> IntervalParams {
        IntervalParams {
            metric: self.metric,
            norm_squared_lower: self.norm_squared_lower,
            norm_squared_upper: self.norm_squared_upper,
            norm_upper: self.norm_upper,
            dot_error_factor: self.dot_error_factor,
        }
    }

    /// Quantizes a rotated query and bounds its norm and quantization error.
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
        let mut norm_squared_lower = 0.0_f64;
        let mut norm_squared_upper = 0.0_f64;
        let mut max_component = 0.0_f64;
        for &component in components {
            let component = f64::from(component);
            max_component = max_component.max(component.abs());
            norm_squared += component * component;
            norm_squared_lower = add_down(norm_squared_lower, multiply_down(component, component));
            norm_squared_upper = add_up(norm_squared_upper, multiply_up(component, component));
        }
        let norm_upper = sqrt_up(norm_squared_upper);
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
        let mut quantization_error_squared = 0.0;
        for &component in components {
            let component = f64::from(component);
            let quantized = (component / scale).round().clamp(-query_limit, query_limit) as i16;
            quantized_components.push(quantized);
            let lower = add_down(component, -multiply_up(scale, f64::from(quantized)));
            let upper = add_up(component, -multiply_down(scale, f64::from(quantized)));
            let error = lower.abs().max(upper.abs());
            quantization_error_squared =
                add_up(quantization_error_squared, multiply_up(error, error));
        }
        let quantization_error = sqrt_up(quantization_error_squared);
        Self {
            components: quantized_components,
            metric,
            norm_squared,
            norm_squared_lower,
            norm_squared_upper,
            norm_upper,
            scale,
            dot_error_factor: add_up(
                quantization_error,
                multiply_up(2.0 * f64::EPSILON, add_up(norm_upper, quantization_error)),
            ),
        }
    }
}

impl fmt::Debug for RaBitQQuery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RaBitQQuery([REDACTED])")
    }
}

#[cfg(test)]
pub(super) fn approximate_distance(
    code: &RaBitQ<'_>,
    query: &RaBitQQuery,
) -> Result<ApproximateDistance> {
    if query.components.len() != code.codes.len() {
        return Err(Error::invalid_argument());
    }

    let sum: i32 = query
        .components
        .iter()
        .zip(code.signed_codes())
        .map(|(&query, code)| i32::from(query) * i32::from(code))
        .sum();
    let dot = f64::from(sum) * query.scale * f64::from(code.header.scale);
    let rough = rough_distance(&code.header, query, dot);
    finish_interval(
        &code.header,
        &query.interval_params(),
        RoughScore { rough, dot },
    )
}

/// Computes one exact integer dot; only competitive rough scores need an interval.
/// Equality remains eligible so the candidate pool can break ties by Record ID.
#[cfg(test)]
pub(super) fn score(
    code: &DecodedRaBitQ<&[i8]>,
    query: &RaBitQQuery,
    cutoff: Option<f64>,
) -> Result<Option<ApproximateDistance>> {
    let rough = score_rough(code, query)?;
    if cutoff.is_some_and(|cutoff| rough.rough > cutoff) {
        return Ok(None);
    }
    finish_interval(&code.header, &query.interval_params(), rough).map(Some)
}

/// Computes one rough score and raw scaled dot without building conservative bounds.
pub(super) fn score_rough(code: &DecodedRaBitQ<&[i8]>, query: &RaBitQQuery) -> Result<RoughScore> {
    let dim = query.components.len();
    if code.codes.len() != dim {
        return Err(Error::invalid_argument());
    }
    let sum = dot_i16_i8(&query.components, code.codes);
    let dot = f64::from(sum) * query.scale * f64::from(code.header.scale);
    let rough = rough_distance(&code.header, query, dot);
    if !rough.is_finite() || !dot.is_finite() {
        return Err(Error::invalid_argument());
    }
    Ok(RoughScore { rough, dot })
}

/// Scores four contiguous leaf codes together, loading each query chunk once.
pub(crate) fn score_rough_batch4(
    codes: [DecodedRaBitQ<&[i8]>; 4],
    query: &RaBitQQuery,
) -> Result<[RoughScore; 4]> {
    let dim = query.components.len();
    if codes.iter().any(|code| code.codes.len() != dim) {
        return Err(Error::invalid_argument());
    }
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
    let roughs = match query.metric {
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
    };
    for lane in 0..4 {
        if !roughs[lane].is_finite() || !dots[lane].is_finite() {
            return Err(Error::invalid_argument());
        }
    }
    Ok(std::array::from_fn(|lane| RoughScore {
        rough: roughs[lane],
        dot: dots[lane],
    }))
}

#[inline]
fn dot_i16_i8(query: &[i16], code: &[i8]) -> i32 {
    let (q_chunks, q_tail) = query.as_chunks::<16>();
    let (c_chunks, c_tail) = code.as_chunks::<16>();
    let blocks = q_chunks.len().min(c_chunks.len());
    let tail = q_tail.len().min(c_tail.len());
    let (q_chunks, c_chunks) = (&q_chunks[..blocks], &c_chunks[..blocks]);
    let (q_tail, c_tail) = (&q_tail[..tail], &c_tail[..tail]);
    let mut sum = 0_i32;
    for blk in 0..blocks {
        let qb = &q_chunks[blk];
        let cb = &c_chunks[blk];
        for k in 0..16 {
            sum += i32::from(qb[k]) * i32::from(cb[k]);
        }
    }
    for k in 0..tail {
        sum += i32::from(q_tail[k]) * i32::from(c_tail[k]);
    }
    sum
}

#[inline]
fn dot_i16_i8_4(query: &[i16], codes: [&[i8]; 4]) -> [i32; 4] {
    let (q_chunks, q_tail) = query.as_chunks::<16>();
    let (c0_chunks, c0_tail) = codes[0].as_chunks::<16>();
    let (c1_chunks, c1_tail) = codes[1].as_chunks::<16>();
    let (c2_chunks, c2_tail) = codes[2].as_chunks::<16>();
    let (c3_chunks, c3_tail) = codes[3].as_chunks::<16>();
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
    let mut s0 = 0_i32;
    let mut s1 = 0_i32;
    let mut s2 = 0_i32;
    let mut s3 = 0_i32;
    for blk in 0..blocks {
        let qb = &q_chunks[blk];
        let b0 = &c0_chunks[blk];
        let b1 = &c1_chunks[blk];
        let b2 = &c2_chunks[blk];
        let b3 = &c3_chunks[blk];
        for k in 0..16 {
            let qv = i32::from(qb[k]);
            s0 += qv * i32::from(b0[k]);
            s1 += qv * i32::from(b1[k]);
            s2 += qv * i32::from(b2[k]);
            s3 += qv * i32::from(b3[k]);
        }
    }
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

/// Converts a previously computed rough score and scaled dot into conservative bounds.
pub(super) fn finish_interval(
    header: &CodeHeader,
    params: &IntervalParams,
    score: RoughScore,
) -> Result<ApproximateDistance> {
    let scale = f64::from(header.scale);
    let error_upper = f64::from(header.reconstruction_error_upper);
    // Cauchy–Schwarz bounds query quantization error by E * ||reconstruction||.
    // The query's error factor also covers the two final f64 multiplications.
    // Directed arithmetic keeps both this bound and reconstruction error outward.
    let reconstruction_norm_upper =
        multiply_up(scale, sqrt_up(f64::from(header.code_norm_squared)));
    let dot_error = multiply_up(params.dot_error_factor, reconstruction_norm_upper);
    let dot_lower = add_down(score.dot, -dot_error);
    let dot_upper = add_up(score.dot, dot_error);
    let (center_lower, center_upper, radius_upper, clamp_lower) = match params.metric {
        Metric::InnerProduct => {
            let radius = multiply_up(params.norm_upper, error_upper);
            (-dot_upper, -dot_lower, radius, false)
        }
        Metric::Cosine => {
            let radius = multiply_up(params.norm_upper, error_upper);
            (
                add_down(1.0, -dot_upper),
                add_up(1.0, -dot_lower),
                radius,
                false,
            )
        }
        Metric::L2 => {
            let reconstruction_norm_squared_lower = multiply_down(
                multiply_down(scale, scale),
                f64::from(header.code_norm_squared),
            );
            let reconstruction_norm_squared_upper = multiply_up(
                multiply_up(scale, scale),
                f64::from(header.code_norm_squared),
            );
            let lower = add_down(
                add_down(params.norm_squared_lower, reconstruction_norm_squared_lower),
                -multiply_up(2.0, dot_upper),
            )
            .max(0.0);
            let upper = add_up(
                add_up(params.norm_squared_upper, reconstruction_norm_squared_upper),
                -multiply_down(2.0, dot_lower),
            )
            .max(0.0);
            let root_distance_upper = sqrt_up(upper);
            let linear_error = multiply_up(multiply_up(2.0, root_distance_upper), error_upper);
            let squared_error = multiply_up(error_upper, error_upper);
            let radius = add_up(linear_error, squared_error);
            (lower, upper, radius, true)
        }
    };

    let mut lower = add_down(center_lower, -radius_upper);
    if clamp_lower {
        lower = lower.max(0.0);
    }
    let upper = add_up(center_upper, radius_upper);
    ApproximateDistance::from_conservative_bounds(score.rough, lower, upper)
}

pub(super) fn validate_distance(rough: f64, lower: f64, upper: f64) -> Result<()> {
    if !rough.is_finite()
        || !lower.is_finite()
        || !upper.is_finite()
        || lower > rough
        || rough > upper
    {
        return Err(Error::invalid_argument());
    }
    Ok(())
}
