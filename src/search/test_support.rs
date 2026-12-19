//! Independent numeric reference and query fixtures shared by core tests.

use crate::api::{Metric, VectorPrecision};

use super::numeric::{ExactQuery, MetricKernel};

/// The independent brute-force numeric oracle over original f32 vectors.
pub(crate) fn exact_distance(metric: Metric, query: &[f32], record: &[f32]) -> f64 {
    let dot = |left: &[f32], right: &[f32]| {
        left.iter()
            .zip(right)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>()
    };
    match metric {
        Metric::L2 => query
            .iter()
            .zip(record)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            .sqrt(),
        Metric::InnerProduct => -dot(query, record),
        Metric::Cosine => {
            let norm = |vector: &[f32]| {
                vector
                    .iter()
                    .map(|&component| f64::from(component).powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            1.0 - dot(query, record) / (norm(query) * norm(record))
        }
    }
}

/// Independent ADR 0031 8-lane `f32` reduction reference shared by numeric and
/// bulk-clustering unit tests.
pub(crate) fn reference_f32_8(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0_f32; 8];
    for (idx, (&x, &y)) in a.iter().zip(b).enumerate() {
        let lane = idx % 8;
        match metric {
            Metric::L2 => {
                let d = x - y;
                sums[lane] += d * d;
            }
            Metric::Cosine | Metric::InnerProduct => {
                sums[lane] += x * y;
            }
        }
    }
    let total =
        ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    match metric {
        Metric::L2 => total,
        Metric::Cosine | Metric::InnerProduct => -total,
    }
}

/// Builds an [`ExactQuery`] for `F32` storage the way search preparation does
/// for an already validated caller vector.
pub(crate) fn exact_query(kernel: MetricKernel, query: &[f32]) -> ExactQuery<'_> {
    exact_query_with_precision(kernel, query, VectorPrecision::F32)
}

/// Builds an [`ExactQuery`] for `precision` the way search preparation does
/// for an already validated caller vector.
pub(crate) fn exact_query_with_precision(
    kernel: MetricKernel,
    query: &[f32],
    precision: VectorPrecision,
) -> ExactQuery<'_> {
    let norm = if kernel.metric() == Metric::Cosine {
        kernel.norm_validated(query)
    } else {
        0.0
    };
    kernel.exact_query_from_validated(query, norm, precision)
}
