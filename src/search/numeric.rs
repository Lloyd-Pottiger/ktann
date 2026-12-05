//! Search vector validation, distance, normalization, and centroid math.
//!
//! Approximate routing and placement use ADR 0031's bit-deterministic fixed
//! eight-chain non-FMA `f32` reduction (structured as two contiguous `[f32; 4]`
//! vectors so LLVM emits full 4-lane SIMD without scalar splitting), falling
//! back fail-closed to the fixed eight-chain `f64` reduction on overflow or
//! subnormal-risk magnitudes. Exact reranking and Cosine normalization remain
//! strictly in fixed eight-chain `f64`.

use std::cmp::Ordering;
use std::mem::size_of;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Metric, Result};
use crate::storage::values::PartitionCentroid;

use super::rotation::Rotation;

// Prove the simultaneous preprocessing vector and Fisher-Yates workspace fit usize.
const _: () = assert!(
    MAX_DIMENSION
        .checked_mul(size_of::<f32>() + size_of::<u16>())
        .is_some()
);

/// Lightweight, rotation-free numeric kernel for routing, graphs, and exact reranking.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MetricKernel {
    dimension: usize,
    metric: Metric,
}

impl MetricKernel {
    /// Creates a validated metric kernel without constructing a rotation schedule.
    pub(crate) fn new(dimension: usize, metric: Metric) -> Result<Self> {
        validate_dimension(dimension)?;
        Ok(Self { dimension, metric })
    }

    /// Returns the routing metric for persisted graph source binding.
    pub(crate) const fn metric(self) -> Metric {
        self.metric
    }

    /// Returns the metric used for clustering, split training, and placement.
    ///
    /// Inner-product indexes cluster and place vectors by squared Euclidean
    /// distance (`L2`) over unnormalized routing vectors while keeping negated
    /// dot product for query routing and exact reranking. Minimizing
    /// within-cluster `L2` distortion around arithmetic means maximizes
    /// within-cluster inner product without hub collapse or empty clusters.
    pub(crate) const fn clustering_metric(self) -> Metric {
        match self.metric {
            Metric::L2 | Metric::InnerProduct => Metric::L2,
            Metric::Cosine => Metric::Cosine,
        }
    }

    /// Returns the configured vector dimension.
    pub(crate) const fn dimension(self) -> usize {
        self.dimension
    }

    /// Dispersion of unit vectors from their unnormalized mean, before centroid normalization.
    fn leaf_dispersion(self, mean: &[f32]) -> f64 {
        if self.is_cosine() {
            (1.0 - squared_norm_8(mean)).clamp(0.0, 1.0).sqrt()
        } else {
            0.0
        }
    }

    /// Query-only leaf preference, not a distance bound for pruning or reranking.
    /// The fixed cosine weight penalizes diffuse leaves; build and write distances stay geometric.
    #[inline]
    pub(crate) fn leaf_routing_score(self, distance: f64, dispersion: f64) -> f64 {
        if self.is_cosine() && dispersion > 0.0 {
            distance + 0.1 * dispersion
        } else {
            distance
        }
    }

    /// Returns whether this kernel uses cosine routing semantics.
    const fn is_cosine(self) -> bool {
        matches!(self.metric, Metric::Cosine)
    }

    /// Validates a caller's routing-space vector without normalization or scoring.
    ///
    /// Wrong dimensions and nonfinite components are `InvalidArgument`;
    /// zero vectors and unnormalized inner-product magnitudes are valid.
    pub(crate) fn validate_routing(self, vector: &[f32]) -> Result<()> {
        validate_vector(vector, self.dimension, VectorSource::Caller)
    }

    /// Scores one finite vector pair of this kernel's dimension without revalidating
    /// each component for every distance. Callers must establish those input
    /// invariants through preprocessing, persistent decoding, or validation.
    ///
    /// Uses ADR 0031's bit-deterministic fixed eight-chain non-FMA `f32`
    /// reduction when the result is guaranteed free of overflow and material
    /// subnormal precision loss, falling back to fixed eight-chain `f64`
    /// otherwise. Bit-identical across ISAs.
    #[inline]
    pub(crate) fn routing_distance_validated(self, routing: &[f32], centroid: &[f32]) -> f64 {
        distance_validated(self.metric, routing, centroid)
    }

    /// Scores one validated finite vector pair under [`Self::clustering_metric`]
    /// using the same fixed eight-chain reduction as
    /// [`Self::routing_distance_validated`].
    #[inline]
    pub(crate) fn placement_distance_validated(self, routing: &[f32], centroid: &[f32]) -> f64 {
        distance_validated(self.clustering_metric(), routing, centroid)
    }

    /// Scores one validated finite vector pair directly in fixed eight-chain
    /// non-FMA `f64` order under [`Self::clustering_metric`], without running
    /// the `f32` fast path first.
    ///
    /// Used by bulk `!use_f32` overflow/subnormal fallback paths, underfull
    /// shard remapping, and exact `f64` Lloyd mover verification (ADR 0031).
    #[inline]
    pub(crate) fn placement_distance_f64(self, routing: &[f32], centroid: &[f32]) -> f64 {
        distance_validated_f64(self.clustering_metric(), routing, centroid)
    }

    /// Computes the deterministic `f64` Euclidean norm of a validated finite vector.
    ///
    /// Because every component is a finite `f32` and `dimension <= MAX_DIMENSION`,
    /// the squared sum stays below `2e81 << f64::MAX` and cannot overflow.
    pub(crate) fn norm_validated(self, vector: &[f32]) -> f64 {
        debug_assert_eq!(vector.len(), self.dimension);
        squared_norm_8(vector).sqrt()
    }

    /// Constructs an [`ExactQuery`] from a caller vector whose finiteness,
    /// dimension, and Cosine norm were already validated during search
    /// preparation.
    pub(crate) fn exact_query_from_validated<'a>(
        self,
        query: &'a [f32],
        norm: f64,
    ) -> ExactQuery<'a> {
        debug_assert_eq!(query.len(), self.dimension);
        debug_assert!(query.iter().all(|component| component.is_finite()));
        debug_assert!(self.metric != Metric::Cosine || (norm.is_finite() && norm > 0.0));
        ExactQuery {
            components: query,
            metric: self.metric,
            norm,
        }
    }

    /// Validates one caller query and prepares its invariant exact-score data.
    #[cfg(test)]
    pub(crate) fn prepare_exact_query<'a>(self, query: &'a [f32]) -> Result<ExactQuery<'a>> {
        validate_vector(query, self.dimension, VectorSource::Caller)?;
        let norm = if self.metric == Metric::Cosine {
            let norm = self.norm_validated(query);
            if !norm.is_finite() || norm == 0.0 {
                return Err(vector_error(VectorSource::Caller));
            }
            norm
        } else {
            0.0
        };
        Ok(ExactQuery {
            components: query,
            metric: self.metric,
            norm,
        })
    }
}

impl From<&VectorKernel> for MetricKernel {
    fn from(kernel: &VectorKernel) -> Self {
        kernel.metric_kernel()
    }
}

/// The vector kernel and seeded rotation schedule for one Logical Index.
#[derive(Clone, Debug)]
pub(crate) struct VectorKernel {
    metric: MetricKernel,
    rotation: Rotation,
}

impl VectorKernel {
    /// Builds the kernel and its deterministic rotation schedule.
    pub(crate) fn new(dimension: usize, metric: Metric, rotation_seed: [u8; 32]) -> Result<Self> {
        let metric = MetricKernel::new(dimension, metric)?;
        Ok(Self {
            metric,
            rotation: Rotation::new(dimension, rotation_seed)?,
        })
    }

    /// Returns the lightweight rotation-free metric kernel.
    pub(crate) const fn metric_kernel(&self) -> MetricKernel {
        self.metric
    }

    /// Returns the routing metric for persisted graph source binding.
    pub(crate) const fn metric(&self) -> Metric {
        self.metric.metric()
    }

    /// Returns the metric used for clustering, split training, and placement.
    pub(crate) const fn clustering_metric(&self) -> Metric {
        self.metric.clustering_metric()
    }

    /// Returns the configured vector dimension.
    pub(crate) const fn dimension(&self) -> usize {
        self.metric.dimension()
    }

    /// Returns whether this kernel uses cosine routing semantics.
    pub(crate) const fn is_cosine(&self) -> bool {
        self.metric.is_cosine()
    }

    /// Finalizes a canonical `f64`-accumulated centroid sum into a persistent
    /// [`PartitionCentroid`], computing leaf dispersion only for level-1 leaves
    /// and normalizing Cosine centroids.
    pub(crate) fn finish_centroid_mean(
        &self,
        sum: &[f64],
        count: usize,
        level: u32,
    ) -> Result<PartitionCentroid> {
        let center = finish_centroid_mean_raw(sum, count)?;
        let dispersion = if level == 1 {
            self.metric.leaf_dispersion(&center)
        } else {
            0.0
        };
        PartitionCentroid::with_dispersion(self.normalize_centroid(&center)?, dispersion)
    }

    /// Computes a [`PartitionCentroid`] with canonical `f64` component
    /// accumulation in member order; only level-1 leaves compute dispersion.
    pub(crate) fn centroid_mean<'a>(
        &self,
        members: impl Iterator<Item = &'a [f32]>,
        level: u32,
    ) -> Result<PartitionCentroid> {
        let mut sum = vec![0.0_f64; self.dimension()];
        let mut count = 0_usize;
        for vector in members {
            add_to_centroid_sum(&mut sum, vector);
            count += 1;
        }
        self.finish_centroid_mean(&sum, count, level)
    }

    /// Normalizes a finite routing-space centroid for cosine routing.
    ///
    /// Leaf records are normalized by [`Self::preprocess`], but a split
    /// centroid is their arithmetic mean and therefore needs this second
    /// normalization step. Zero centroids remain zero so degenerate internal
    /// partitions retain a deterministic neutral route.
    pub(crate) fn normalize_centroid(&self, centroid: &[f32]) -> Result<Box<[f32]>> {
        let dimension = self.dimension();
        validate_vector(centroid, dimension, VectorSource::Persistent)?;
        if !self.is_cosine() {
            return Ok(centroid.to_vec().into_boxed_slice());
        }
        let norm = self.metric.norm_validated(centroid);
        if !norm.is_finite() {
            return Err(vector_error(VectorSource::Persistent));
        }
        if norm == 0.0 {
            return Ok(centroid.to_vec().into_boxed_slice());
        }
        let mut normalized = vec![0.0_f32; dimension];
        normalize_into(centroid, norm, &mut normalized, VectorSource::Persistent)?;
        Ok(normalized.into_boxed_slice())
    }

    /// Validates, metric-preprocesses, and rotates a caller vector into caller-reused `out`.
    ///
    /// Cosine is normalized using the deterministic eight-chain `f64` norm
    /// before conversion back to `f32`. L2 and inner product retain their
    /// original scale. Rotation then applies format-fixed `f32` Givens passes.
    pub(crate) fn preprocess_into(&self, vector: &[f32], out: &mut [f32]) -> Result<()> {
        let dimension = self.dimension();
        validate_vector(vector, dimension, VectorSource::Caller)?;
        if out.len() != dimension {
            return Err(vector_error(VectorSource::Caller));
        }
        self.preprocess_validated_into(vector, out)?;
        Ok(())
    }

    /// Validates, metric-preprocesses, and rotates a caller vector.
    pub(crate) fn preprocess(&self, vector: &[f32]) -> Result<Box<[f32]>> {
        let mut processed = vec![0.0_f32; self.dimension()];
        self.preprocess_into(vector, &mut processed)?;
        Ok(processed.into_boxed_slice())
    }

    /// Metric-preprocesses and rotates a caller query whose finiteness and
    /// exact dimension were already validated, returning both the rotated
    /// routing vector and the Cosine `f64` norm reused by exact reranking.
    pub(crate) fn preprocess_validated_query(&self, vector: &[f32]) -> Result<(Box<[f32]>, f64)> {
        let dimension = self.dimension();
        debug_assert_eq!(vector.len(), dimension);
        debug_assert!(vector.iter().all(|component| component.is_finite()));
        let mut out = vec![0.0_f32; dimension];
        let norm = self.preprocess_validated_into(vector, &mut out)?;
        Ok((out.into_boxed_slice(), norm))
    }

    fn preprocess_validated_into(&self, vector: &[f32], out: &mut [f32]) -> Result<f64> {
        let norm = match self.metric() {
            Metric::Cosine => {
                let norm = self.metric.norm_validated(vector);
                if !norm.is_finite() || norm == 0.0 {
                    return Err(vector_error(VectorSource::Caller));
                }
                normalize_into(vector, norm, out, VectorSource::Caller)?;
                norm
            }
            Metric::L2 | Metric::InnerProduct => {
                out.copy_from_slice(vector);
                0.0
            }
        };
        self.rotation
            .apply_in_place(out, || vector_error(VectorSource::Caller))?;
        Ok(norm)
    }

    /// Scores one validated finite vector pair under [`Self::clustering_metric`]
    /// using the same fixed eight-chain reduction as
    /// [`MetricKernel::routing_distance_validated`].
    #[inline]
    pub(crate) fn placement_distance_validated(&self, routing: &[f32], centroid: &[f32]) -> f64 {
        self.metric.placement_distance_validated(routing, centroid)
    }

    /// Scores one validated finite vector pair directly in fixed eight-chain
    /// non-FMA `f64` order under [`Self::clustering_metric`].
    #[inline]
    pub(crate) fn placement_distance_f64(&self, routing: &[f32], centroid: &[f32]) -> f64 {
        self.metric.placement_distance_f64(routing, centroid)
    }
}

/// Minimum absolute `f32` distance magnitude accepted without falling back to
/// exact `f64` accumulation.
///
/// With `f32::MIN_POSITIVE ~= 1.175e-38` and `MAX_DIMENSION = 16_384`, the sum
/// of all potentially subnormal products or squared differences is strictly
/// below `1.93e-34`, which is `< 0.002 * f32::EPSILON` relative to `1.0e-24`.
/// Combined with finiteness (`< f32::INFINITY`), any `f32` result whose
/// cleared-sign bit pattern lies in `[F32_MIN_SAFE_RESULT_BITS, F32_INFINITY_BITS)`
/// is guaranteed free of intermediate overflow and material subnormal loss.
const F32_MIN_SAFE_RESULT_BITS: u32 = 1.0e-24_f32.to_bits();
const F32_INFINITY_BITS: u32 = f32::INFINITY.to_bits();

#[inline(always)]
fn reduce_f32_8(s0: [f32; 4], s1: [f32; 4]) -> f32 {
    ((s0[0] + s0[1]) + (s0[2] + s0[3])) + ((s1[0] + s1[1]) + (s1[2] + s1[3]))
}

#[inline(always)]
fn reduce_f64_8(sums: [f64; 8]) -> f64 {
    ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]))
}

/// Scores one validated pair under `metric` in ADR 0031's fixed eight-chain
/// non-FMA `f32` order (structured as two contiguous `[f32; 4]` accumulators
/// so LLVM emits clean 4-lane SIMD for both L2 and dot products), falling back
/// to [`distance_validated_f64`] on non-finite overflow or subnormal-risk
/// magnitudes (`|result| < 1e-24`).
#[inline]
fn distance_validated(metric: Metric, routing: &[f32], centroid: &[f32]) -> f64 {
    let approx = distance_f32_8(metric, routing, centroid);
    let mag_bits = approx.to_bits() & 0x7fff_ffff;
    if (F32_MIN_SAFE_RESULT_BITS..F32_INFINITY_BITS).contains(&mag_bits) {
        f64::from(approx)
    } else {
        distance_validated_f64_fallback(metric, routing, centroid)
    }
}

/// Fixed eight-chain non-FMA `f32` squared Euclidean distance matching ADR 0031's
/// exact pairwise reduction order across x86 and ARM ISAs.
///
/// Uses two contiguous `[f32; 4]` accumulators so LLVM emits 4-lane SIMD
/// without cross-vector transposes. Callers must ensure finite inputs within
/// overflow/subnormal-safe magnitude bounds or use
/// [`MetricKernel::routing_distance_validated`]'s `f64` fallback gate.
#[inline]
pub(crate) fn distance_f32_8_l2(routing: &[f32], centroid: &[f32]) -> f32 {
    let mut s0 = [0.0_f32; 4];
    let mut s1 = [0.0_f32; 4];
    let (r_blocks, r_tail) = routing.as_chunks::<8>();
    let (c_blocks, c_tail) = centroid.as_chunks::<8>();
    let blocks = r_blocks.len().min(c_blocks.len());
    let tail = r_tail.len().min(c_tail.len());
    let (r_blocks, c_blocks) = (&r_blocks[..blocks], &c_blocks[..blocks]);
    let (r_tail, c_tail) = (&r_tail[..tail], &c_tail[..tail]);
    for (a, b) in r_blocks.iter().zip(c_blocks) {
        for k in 0..4 {
            let d = a[k] - b[k];
            s0[k] += d * d;
        }
        for k in 0..4 {
            let d = a[k + 4] - b[k + 4];
            s1[k] += d * d;
        }
    }
    if tail != 0 {
        let mut sums = [s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]];
        for k in 0..tail {
            let d = r_tail[k] - c_tail[k];
            sums[k] += d * d;
        }
        reduce_f32_8(
            [sums[0], sums[1], sums[2], sums[3]],
            [sums[4], sums[5], sums[6], sums[7]],
        )
    } else {
        reduce_f32_8(s0, s1)
    }
}

/// Fixed eight-chain non-FMA `f32` negated dot product matching ADR 0031's
/// exact pairwise reduction order across x86 and ARM ISAs.
///
/// Uses two contiguous `[f32; 4]` accumulators so LLVM emits 4-lane SIMD
/// without cross-vector transposes. Callers must ensure finite inputs within
/// overflow/subnormal-safe magnitude bounds or use
/// [`MetricKernel::routing_distance_validated`]'s `f64` fallback gate.
#[inline]
pub(crate) fn distance_f32_8_neg_dot(routing: &[f32], centroid: &[f32]) -> f32 {
    let mut s0 = [0.0_f32; 4];
    let mut s1 = [0.0_f32; 4];
    let (r_blocks, r_tail) = routing.as_chunks::<8>();
    let (c_blocks, c_tail) = centroid.as_chunks::<8>();
    let blocks = r_blocks.len().min(c_blocks.len());
    let tail = r_tail.len().min(c_tail.len());
    let (r_blocks, c_blocks) = (&r_blocks[..blocks], &c_blocks[..blocks]);
    let (r_tail, c_tail) = (&r_tail[..tail], &c_tail[..tail]);
    for (a, b) in r_blocks.iter().zip(c_blocks) {
        for k in 0..4 {
            s0[k] += a[k] * b[k];
        }
        for k in 0..4 {
            s1[k] += a[k + 4] * b[k + 4];
        }
    }
    let dot = if tail != 0 {
        let mut sums = [s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]];
        for k in 0..tail {
            sums[k] += r_tail[k] * c_tail[k];
        }
        reduce_f32_8(
            [sums[0], sums[1], sums[2], sums[3]],
            [sums[4], sums[5], sums[6], sums[7]],
        )
    } else {
        reduce_f32_8(s0, s1)
    };
    -dot
}

/// Fixed eight-chain non-FMA `f32` distance kernel matching ADR 0031's exact
/// pairwise reduction order across x86 and ARM ISAs.
#[inline]
pub(crate) fn distance_f32_8(metric: Metric, routing: &[f32], centroid: &[f32]) -> f32 {
    match metric {
        Metric::L2 => distance_f32_8_l2(routing, centroid),
        Metric::Cosine | Metric::InnerProduct => distance_f32_8_neg_dot(routing, centroid),
    }
}

#[cold]
#[inline(never)]
fn distance_validated_f64_fallback(metric: Metric, routing: &[f32], centroid: &[f32]) -> f64 {
    distance_validated_f64(metric, routing, centroid)
}

/// Scores one validated pair under `metric` using four contiguous `[f64; 2]`
/// accumulators (fixed eight-chain non-FMA `f64` reduction).
fn distance_validated_f64(metric: Metric, routing: &[f32], centroid: &[f32]) -> f64 {
    let mut s0 = [0.0_f64; 2];
    let mut s1 = [0.0_f64; 2];
    let mut s2 = [0.0_f64; 2];
    let mut s3 = [0.0_f64; 2];
    let (routing_blocks, routing_tail) = routing.as_chunks::<8>();
    let (centroid_blocks, centroid_tail) = centroid.as_chunks::<8>();
    match metric {
        Metric::L2 => {
            for (a, b) in routing_blocks.iter().zip(centroid_blocks) {
                let d0 = f64::from(a[0]) - f64::from(b[0]);
                let d1 = f64::from(a[1]) - f64::from(b[1]);
                s0[0] += d0 * d0;
                s0[1] += d1 * d1;
                let d2 = f64::from(a[2]) - f64::from(b[2]);
                let d3 = f64::from(a[3]) - f64::from(b[3]);
                s1[0] += d2 * d2;
                s1[1] += d3 * d3;
                let d4 = f64::from(a[4]) - f64::from(b[4]);
                let d5 = f64::from(a[5]) - f64::from(b[5]);
                s2[0] += d4 * d4;
                s2[1] += d5 * d5;
                let d6 = f64::from(a[6]) - f64::from(b[6]);
                let d7 = f64::from(a[7]) - f64::from(b[7]);
                s3[0] += d6 * d6;
                s3[1] += d7 * d7;
            }
            let mut sums = [s0[0], s0[1], s1[0], s1[1], s2[0], s2[1], s3[0], s3[1]];
            for (offset, (&a, &b)) in routing_tail.iter().zip(centroid_tail).enumerate() {
                let difference = f64::from(a) - f64::from(b);
                sums[offset] += difference * difference;
            }
            reduce_f64_8(sums)
        }
        Metric::Cosine | Metric::InnerProduct => {
            for (a, b) in routing_blocks.iter().zip(centroid_blocks) {
                s0[0] += f64::from(a[0]) * f64::from(b[0]);
                s0[1] += f64::from(a[1]) * f64::from(b[1]);
                s1[0] += f64::from(a[2]) * f64::from(b[2]);
                s1[1] += f64::from(a[3]) * f64::from(b[3]);
                s2[0] += f64::from(a[4]) * f64::from(b[4]);
                s2[1] += f64::from(a[5]) * f64::from(b[5]);
                s3[0] += f64::from(a[6]) * f64::from(b[6]);
                s3[1] += f64::from(a[7]) * f64::from(b[7]);
            }
            let mut sums = [s0[0], s0[1], s1[0], s1[1], s2[0], s2[1], s3[0], s3[1]];
            for (offset, (&a, &b)) in routing_tail.iter().zip(centroid_tail).enumerate() {
                sums[offset] += f64::from(a) * f64::from(b);
            }
            -reduce_f64_8(sums)
        }
    }
}

/// Computes the deterministic eight-chain `f64` squared norm using four
/// contiguous `[f64; 2]` accumulators.
fn squared_norm_8(vector: &[f32]) -> f64 {
    let mut s0 = [0.0_f64; 2];
    let mut s1 = [0.0_f64; 2];
    let mut s2 = [0.0_f64; 2];
    let mut s3 = [0.0_f64; 2];
    let (blocks, tail) = vector.as_chunks::<8>();
    for block in blocks {
        let v0 = f64::from(block[0]);
        let v1 = f64::from(block[1]);
        s0[0] += v0 * v0;
        s0[1] += v1 * v1;
        let v2 = f64::from(block[2]);
        let v3 = f64::from(block[3]);
        s1[0] += v2 * v2;
        s1[1] += v3 * v3;
        let v4 = f64::from(block[4]);
        let v5 = f64::from(block[5]);
        s2[0] += v4 * v4;
        s2[1] += v5 * v5;
        let v6 = f64::from(block[6]);
        let v7 = f64::from(block[7]);
        s3[0] += v6 * v6;
        s3[1] += v7 * v7;
    }
    let mut sums = [s0[0], s0[1], s1[0], s1[1], s2[0], s2[1], s3[0], s3[1]];
    for (offset, &value) in tail.iter().enumerate() {
        let value = f64::from(value);
        sums[offset] += value * value;
    }
    reduce_f64_8(sums)
}

/// A validated exact query reused across all candidates in one rerank operation.
///
/// Uses a fixed eight-chain `f64` reduction over original unrotated vectors,
/// returning ranking values (squared Euclidean for L2, negated dot for Inner
/// Product, and `1 - cos` for Cosine) so L2 `.sqrt()` runs only on the final
/// `<= k` winners via [`Self::public_distance`].
pub(crate) struct ExactQuery<'a> {
    components: &'a [f32],
    metric: Metric,
    norm: f64,
}

impl ExactQuery<'_> {
    /// Converts a final winner's ranking value into its caller-visible exact
    /// distance (taking the Euclidean square root only for `Metric::L2`).
    #[inline]
    pub(crate) fn public_distance(&self, ranking: f64) -> f64 {
        match self.metric {
            Metric::L2 => ranking.sqrt(),
            Metric::InnerProduct | Metric::Cosine => ranking,
        }
    }

    /// Scores a validated finite record of the query dimension, returning its
    /// deterministic exact ranking value.
    #[cfg(test)]
    pub(crate) fn distance_validated(&self, record: &[f32]) -> Result<f64> {
        debug_assert_eq!(record.len(), self.components.len());
        match self.metric {
            Metric::L2 => Ok(distance_validated_f64(Metric::L2, self.components, record)),
            Metric::InnerProduct => Ok(distance_validated_f64(
                Metric::InnerProduct,
                self.components,
                record,
            )),
            Metric::Cosine => {
                let (dot, record_norm_sq) = cosine_dot_and_norm_sq_8(self.components, record);
                finish_cosine_exact(dot, self.norm, record_norm_sq)
            }
        }
    }

    /// Fuses canonical little-endian `f32` validation (rejecting NaN, +/-Inf,
    /// and `-0.0` fail-closed as `Corruption`) with exact eight-chain `f64`
    /// ranking in a single pass directly over raw persistent vector bytes.
    pub(crate) fn distance_le_bytes(&self, raw_vector: &[u8]) -> Result<f64> {
        let dim = self.components.len();
        if raw_vector.len() != dim.saturating_mul(4) {
            return Err(Error::new(ErrorKind::Corruption));
        }

        let (q_blocks, q_tail) = self.components.as_chunks::<8>();
        let (r_blocks, r_tail_bytes) = raw_vector.as_chunks::<32>();
        let r_tail = r_tail_bytes.as_chunks::<4>().0;
        let mut invalid = false;

        match self.metric {
            Metric::L2 => {
                let mut s0 = [0.0_f64; 2];
                let mut s1 = [0.0_f64; 2];
                let mut s2 = [0.0_f64; 2];
                let mut s3 = [0.0_f64; 2];
                for (q, raw) in q_blocks.iter().zip(r_blocks) {
                    let b0 = decode_canonical_le_f32(raw, 0, &mut invalid);
                    let b1 = decode_canonical_le_f32(raw, 4, &mut invalid);
                    let d0 = f64::from(q[0]) - f64::from(b0);
                    let d1 = f64::from(q[1]) - f64::from(b1);
                    s0[0] += d0 * d0;
                    s0[1] += d1 * d1;
                    let b2 = decode_canonical_le_f32(raw, 8, &mut invalid);
                    let b3 = decode_canonical_le_f32(raw, 12, &mut invalid);
                    let d2 = f64::from(q[2]) - f64::from(b2);
                    let d3 = f64::from(q[3]) - f64::from(b3);
                    s1[0] += d2 * d2;
                    s1[1] += d3 * d3;
                    let b4 = decode_canonical_le_f32(raw, 16, &mut invalid);
                    let b5 = decode_canonical_le_f32(raw, 20, &mut invalid);
                    let d4 = f64::from(q[4]) - f64::from(b4);
                    let d5 = f64::from(q[5]) - f64::from(b5);
                    s2[0] += d4 * d4;
                    s2[1] += d5 * d5;
                    let b6 = decode_canonical_le_f32(raw, 24, &mut invalid);
                    let b7 = decode_canonical_le_f32(raw, 28, &mut invalid);
                    let d6 = f64::from(q[6]) - f64::from(b6);
                    let d7 = f64::from(q[7]) - f64::from(b7);
                    s3[0] += d6 * d6;
                    s3[1] += d7 * d7;
                }
                let mut sums = [s0[0], s0[1], s1[0], s1[1], s2[0], s2[1], s3[0], s3[1]];
                for (offset, (&q, bytes)) in q_tail.iter().zip(r_tail).enumerate() {
                    let b = decode_canonical_le_f32_bytes(*bytes, &mut invalid);
                    let difference = f64::from(q) - f64::from(b);
                    sums[offset] += difference * difference;
                }
                if invalid {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                Ok(reduce_f64_8(sums))
            }
            Metric::InnerProduct => {
                let mut s0 = [0.0_f64; 2];
                let mut s1 = [0.0_f64; 2];
                let mut s2 = [0.0_f64; 2];
                let mut s3 = [0.0_f64; 2];
                for (q, raw) in q_blocks.iter().zip(r_blocks) {
                    let b0 = decode_canonical_le_f32(raw, 0, &mut invalid);
                    let b1 = decode_canonical_le_f32(raw, 4, &mut invalid);
                    s0[0] += f64::from(q[0]) * f64::from(b0);
                    s0[1] += f64::from(q[1]) * f64::from(b1);
                    let b2 = decode_canonical_le_f32(raw, 8, &mut invalid);
                    let b3 = decode_canonical_le_f32(raw, 12, &mut invalid);
                    s1[0] += f64::from(q[2]) * f64::from(b2);
                    s1[1] += f64::from(q[3]) * f64::from(b3);
                    let b4 = decode_canonical_le_f32(raw, 16, &mut invalid);
                    let b5 = decode_canonical_le_f32(raw, 20, &mut invalid);
                    s2[0] += f64::from(q[4]) * f64::from(b4);
                    s2[1] += f64::from(q[5]) * f64::from(b5);
                    let b6 = decode_canonical_le_f32(raw, 24, &mut invalid);
                    let b7 = decode_canonical_le_f32(raw, 28, &mut invalid);
                    s3[0] += f64::from(q[6]) * f64::from(b6);
                    s3[1] += f64::from(q[7]) * f64::from(b7);
                }
                let mut sums = [s0[0], s0[1], s1[0], s1[1], s2[0], s2[1], s3[0], s3[1]];
                for (offset, (&q, bytes)) in q_tail.iter().zip(r_tail).enumerate() {
                    let b = decode_canonical_le_f32_bytes(*bytes, &mut invalid);
                    sums[offset] += f64::from(q) * f64::from(b);
                }
                if invalid {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                Ok(-reduce_f64_8(sums))
            }
            Metric::Cosine => {
                let mut d0 = [0.0_f64; 2];
                let mut d1 = [0.0_f64; 2];
                let mut d2 = [0.0_f64; 2];
                let mut d3 = [0.0_f64; 2];
                let mut n0 = [0.0_f64; 2];
                let mut n1 = [0.0_f64; 2];
                let mut n2 = [0.0_f64; 2];
                let mut n3 = [0.0_f64; 2];
                for (q, raw) in q_blocks.iter().zip(r_blocks) {
                    let b0 = f64::from(decode_canonical_le_f32(raw, 0, &mut invalid));
                    let b1 = f64::from(decode_canonical_le_f32(raw, 4, &mut invalid));
                    d0[0] += f64::from(q[0]) * b0;
                    d0[1] += f64::from(q[1]) * b1;
                    n0[0] += b0 * b0;
                    n0[1] += b1 * b1;
                    let b2 = f64::from(decode_canonical_le_f32(raw, 8, &mut invalid));
                    let b3 = f64::from(decode_canonical_le_f32(raw, 12, &mut invalid));
                    d1[0] += f64::from(q[2]) * b2;
                    d1[1] += f64::from(q[3]) * b3;
                    n1[0] += b2 * b2;
                    n1[1] += b3 * b3;
                    let b4 = f64::from(decode_canonical_le_f32(raw, 16, &mut invalid));
                    let b5 = f64::from(decode_canonical_le_f32(raw, 20, &mut invalid));
                    d2[0] += f64::from(q[4]) * b4;
                    d2[1] += f64::from(q[5]) * b5;
                    n2[0] += b4 * b4;
                    n2[1] += b5 * b5;
                    let b6 = f64::from(decode_canonical_le_f32(raw, 24, &mut invalid));
                    let b7 = f64::from(decode_canonical_le_f32(raw, 28, &mut invalid));
                    d3[0] += f64::from(q[6]) * b6;
                    d3[1] += f64::from(q[7]) * b7;
                    n3[0] += b6 * b6;
                    n3[1] += b7 * b7;
                }
                let mut dot_sums = [d0[0], d0[1], d1[0], d1[1], d2[0], d2[1], d3[0], d3[1]];
                let mut norm_sums = [n0[0], n0[1], n1[0], n1[1], n2[0], n2[1], n3[0], n3[1]];
                for (offset, (&q, bytes)) in q_tail.iter().zip(r_tail).enumerate() {
                    let b = f64::from(decode_canonical_le_f32_bytes(*bytes, &mut invalid));
                    dot_sums[offset] += f64::from(q) * b;
                    norm_sums[offset] += b * b;
                }
                if invalid {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                finish_cosine_exact(reduce_f64_8(dot_sums), self.norm, reduce_f64_8(norm_sums))
            }
        }
    }
}

#[inline(always)]
fn decode_canonical_le_f32(block: &[u8; 32], offset: usize, invalid: &mut bool) -> f32 {
    decode_canonical_le_f32_bytes(
        [
            block[offset],
            block[offset + 1],
            block[offset + 2],
            block[offset + 3],
        ],
        invalid,
    )
}

#[inline(always)]
fn decode_canonical_le_f32_bytes(bytes: [u8; 4], invalid: &mut bool) -> f32 {
    let bits = u32::from_le_bytes(bytes);
    let value = f32::from_bits(bits);
    *invalid |= !value.is_finite() | (bits == 0x8000_0000);
    value
}

#[inline]
fn finish_cosine_exact(dot: f64, query_norm: f64, record_norm_sq: f64) -> Result<f64> {
    let record_norm = record_norm_sq.sqrt();
    if !record_norm.is_finite() || record_norm == 0.0 {
        return Err(vector_error(VectorSource::Persistent));
    }
    let distance = 1.0 - dot / (query_norm * record_norm);
    if !distance.is_finite() {
        return Err(Error::invalid_argument());
    }
    Ok(distance)
}

#[cfg(test)]
fn cosine_dot_and_norm_sq_8(left: &[f32], right: &[f32]) -> (f64, f64) {
    let mut d0 = [0.0_f64; 2];
    let mut d1 = [0.0_f64; 2];
    let mut d2 = [0.0_f64; 2];
    let mut d3 = [0.0_f64; 2];
    let mut n0 = [0.0_f64; 2];
    let mut n1 = [0.0_f64; 2];
    let mut n2 = [0.0_f64; 2];
    let mut n3 = [0.0_f64; 2];
    let (lc, lt) = left.as_chunks::<8>();
    let (rc, rt) = right.as_chunks::<8>();
    for (a, b) in lc.iter().zip(rc) {
        let b0 = f64::from(b[0]);
        let b1 = f64::from(b[1]);
        d0[0] += f64::from(a[0]) * b0;
        d0[1] += f64::from(a[1]) * b1;
        n0[0] += b0 * b0;
        n0[1] += b1 * b1;
        let b2 = f64::from(b[2]);
        let b3 = f64::from(b[3]);
        d1[0] += f64::from(a[2]) * b2;
        d1[1] += f64::from(a[3]) * b3;
        n1[0] += b2 * b2;
        n1[1] += b3 * b3;
        let b4 = f64::from(b[4]);
        let b5 = f64::from(b[5]);
        d2[0] += f64::from(a[4]) * b4;
        d2[1] += f64::from(a[5]) * b5;
        n2[0] += b4 * b4;
        n2[1] += b5 * b5;
        let b6 = f64::from(b[6]);
        let b7 = f64::from(b[7]);
        d3[0] += f64::from(a[6]) * b6;
        d3[1] += f64::from(a[7]) * b7;
        n3[0] += b6 * b6;
        n3[1] += b7 * b7;
    }
    let mut dot_sums = [d0[0], d0[1], d1[0], d1[1], d2[0], d2[1], d3[0], d3[1]];
    let mut norm_sums = [n0[0], n0[1], n1[0], n1[1], n2[0], n2[1], n3[0], n3[1]];
    for (offset, (&a, &b)) in lt.iter().zip(rt).enumerate() {
        let bv = f64::from(b);
        dot_sums[offset] += f64::from(a) * bv;
        norm_sums[offset] += bv * bv;
    }
    (reduce_f64_8(dot_sums), reduce_f64_8(norm_sums))
}

/// Identifies which contract owns a vector so failures are classified safely.
#[derive(Clone, Copy)]
enum VectorSource {
    Caller,
    Persistent,
}

fn validate_dimension(dimension: usize) -> Result<()> {
    if !(1..=MAX_DIMENSION).contains(&dimension) {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

fn validate_vector(vector: &[f32], dimension: usize, source: VectorSource) -> Result<()> {
    // A bitwise reduction lets the compiler check multiple components at
    // once, without a short-circuit branch for every finite component.
    if vector.len() != dimension
        || !vector
            .iter()
            .fold(true, |finite, component| finite & component.is_finite())
    {
        return Err(vector_error(source));
    }
    Ok(())
}

fn vector_error(source: VectorSource) -> Error {
    match source {
        VectorSource::Caller => Error::invalid_argument(),
        VectorSource::Persistent => Error::new(ErrorKind::Corruption),
    }
}

/// Writes each component divided by `norm` into `out`, converting back to `f32`
/// per component and failing closed by `source` if any output is non-finite.
fn normalize_into(vector: &[f32], norm: f64, out: &mut [f32], source: VectorSource) -> Result<()> {
    for (dst, &component) in out.iter_mut().zip(vector) {
        let normalized = (f64::from(component) / norm) as f32;
        if !normalized.is_finite() {
            return Err(vector_error(source));
        }
        *dst = normalized;
    }
    Ok(())
}

/// Accumulates one finite vector into an `f64` centroid sum buffer in fixed
/// component order.
pub(crate) fn add_to_centroid_sum(sum: &mut [f64], vector: &[f32]) {
    for (acc, &component) in sum.iter_mut().zip(vector) {
        *acc += f64::from(component);
    }
}

/// Converts an `f64` component sum over `count` members into a finite `f32`
/// arithmetic mean, failing closed with `Corruption` on empty or non-finite output.
fn finish_centroid_mean_raw(sum: &[f64], count: usize) -> Result<Box<[f32]>> {
    if count == 0 {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let denom = count as f64;
    let mut centroid = Vec::with_capacity(sum.len());
    for &total in sum {
        let component = (total / denom) as f32;
        if !component.is_finite() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        centroid.push(component);
    }
    Ok(centroid.into_boxed_slice())
}

/// Computes the unnormalized component-wise arithmetic mean of `members` with
/// canonical `f64` accumulation, returning `Corruption` on empty or non-finite output.
pub(crate) fn centroid_mean_raw<'a>(
    dimension: usize,
    members: impl Iterator<Item = &'a [f32]>,
) -> Result<Box<[f32]>> {
    let mut sum = vec![0.0_f64; dimension];
    let mut count = 0_usize;
    for vector in members {
        add_to_centroid_sum(&mut sum, vector);
        count += 1;
    }
    finish_centroid_mean_raw(&sum, count)
}

/// Orders two finite ranking values so `-0.0` and `0.0` tie and fall through
/// to the deterministic Record ID tie-breaker.
pub(crate) fn compare_finite(left: f64, right: f64) -> Ordering {
    if left < right {
        Ordering::Less
    } else if left > right {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

#[cfg(test)]
mod tests {
    use super::super::rotation::ChaCha8;
    use super::*;

    const SEED: [u8; 32] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d,
        0x1e, 0x1f,
    ];

    fn assert_kind<T>(result: Result<T>, expected: ErrorKind) {
        assert_eq!(result.err().map(|error| error.kind()), Some(expected));
    }

    #[test]
    fn kernel_rejects_dimensions_outside_the_format_bounds() {
        assert_kind(
            VectorKernel::new(0, Metric::L2, SEED),
            ErrorKind::InvalidArgument,
        );
        assert_kind(
            VectorKernel::new(MAX_DIMENSION + 1, Metric::L2, SEED),
            ErrorKind::InvalidArgument,
        );
    }

    #[test]
    fn preprocessing_rejects_bad_caller_vectors() {
        let kernel = VectorKernel::new(2, Metric::L2, SEED).unwrap();
        assert_kind(kernel.preprocess(&[1.0]), ErrorKind::InvalidArgument);
        assert_kind(
            kernel.preprocess(&[1.0, f32::INFINITY]),
            ErrorKind::InvalidArgument,
        );
        assert_kind(
            kernel.preprocess(&[f32::MAX, f32::MAX]),
            ErrorKind::InvalidArgument,
        );
    }

    #[test]
    fn cosine_preprocessing_normalizes_before_rotation() {
        let kernel = VectorKernel::new(3, Metric::Cosine, SEED).unwrap();
        let processed = kernel.preprocess(&[3.0, 4.0, 0.0]).unwrap();
        let norm = processed
            .iter()
            .map(|&component| f64::from(component).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 2.0e-7, "norm was {norm}");
        assert_kind(kernel.preprocess(&[0.0; 3]), ErrorKind::InvalidArgument);

        // Record and query preprocessing share the exact same eight-chain norm.
        let (query_rotated, query_norm) =
            kernel.preprocess_validated_query(&[3.0, 4.0, 0.0]).unwrap();
        assert_eq!(processed, query_rotated);
        assert_eq!(query_norm, 5.0);
    }

    #[test]
    fn exact_l2_uses_squared_ranking_and_euclidean_output() {
        let kernel = MetricKernel::new(3, Metric::L2).unwrap();
        let exact_query = kernel.prepare_exact_query(&[1.0, 2.0, 3.0]).unwrap();
        let ranking = exact_query.distance_validated(&[4.0, 6.0, 3.0]).unwrap();
        assert_eq!(ranking, 25.0);
        assert_eq!(exact_query.public_distance(ranking), 5.0);
    }

    #[test]
    fn exact_inner_product_is_negated() {
        let kernel = MetricKernel::new(3, Metric::InnerProduct).unwrap();
        let exact_query = kernel.prepare_exact_query(&[1.0, -2.0, 3.0]).unwrap();
        let ranking = exact_query.distance_validated(&[4.0, 5.0, -6.0]).unwrap();
        assert_eq!(ranking, 24.0);
        assert_eq!(exact_query.public_distance(ranking), 24.0);
    }

    #[test]
    fn exact_cosine_recomputes_f64_norms_without_clamping() {
        let kernel = MetricKernel::new(2, Metric::Cosine).unwrap();
        let query = kernel.prepare_exact_query(&[3.0, 4.0]).unwrap();
        let same = query.distance_validated(&[6.0, 8.0]).unwrap();
        assert_eq!(query.public_distance(same), 0.0);

        let opposite = query.distance_validated(&[-6.0, -8.0]).unwrap();
        assert_eq!(query.public_distance(opposite), 2.0);
    }

    #[test]
    fn exact_query_and_record_reject_zero_cosine_norms() {
        let kernel = MetricKernel::new(2, Metric::Cosine).unwrap();
        assert_kind(
            kernel.prepare_exact_query(&[0.0, 0.0]),
            ErrorKind::InvalidArgument,
        );
        let query = kernel.prepare_exact_query(&[1.0, 0.0]).unwrap();
        assert_kind(query.distance_validated(&[0.0, 0.0]), ErrorKind::Corruption);
        let zero_le: Vec<u8> = [0.0_f32, 0.0_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_kind(query.distance_le_bytes(&zero_le), ErrorKind::Corruption);
    }

    #[test]
    fn exact_distances_match_independent_numeric_oracles_and_fused_le_bytes() {
        let mut state = 0x8f3a_2b19_u32;
        for dimension in (1..=32).chain([128, 768]) {
            let mut query = Vec::with_capacity(dimension);
            let mut record = Vec::with_capacity(dimension);
            let mut record_le = Vec::with_capacity(dimension * 4);
            for _ in 0..dimension {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                query.push((state as i32 % 20_001) as f32 / 100.0);
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let val = (state as i32 % 20_001) as f32 / 100.0;
                let canonical = if val == 0.0 { 0.0 } else { val };
                record.push(canonical);
                record_le.extend_from_slice(&canonical.to_le_bytes());
            }

            for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
                let kernel = MetricKernel::new(dimension, metric).unwrap();
                let prepared = kernel.prepare_exact_query(&query).unwrap();
                let ranking = prepared.distance_validated(&record).unwrap();
                let fused = prepared.distance_le_bytes(&record_le).unwrap();
                assert_eq!(ranking.to_bits(), fused.to_bits());
                let distance = prepared.public_distance(ranking);
                let oracle = crate::search::test_support::exact_distance(metric, &query, &record);
                let scale = oracle.abs().max(1.0);
                let tolerance = (dimension + 4) as f64 * f64::EPSILON * scale;
                assert!(
                    (distance - oracle).abs() <= tolerance,
                    "metric={metric:?} dim={dimension} exact={distance} oracle={oracle} diff={}",
                    (distance - oracle).abs()
                );
            }
            let cosine = MetricKernel::new(dimension, Metric::Cosine).unwrap();
            let prepared = cosine.prepare_exact_query(&query).unwrap();
            let self_dist = prepared.distance_validated(&query).unwrap();
            assert!(prepared.public_distance(self_dist).abs() <= 4.0 * f64::EPSILON);
        }
    }

    #[test]
    fn fused_le_bytes_rejects_noncanonical_bits_and_wrong_length() {
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            for dim in [1, 7, 8, 9, 17] {
                let query_vec = vec![1.0_f32; dim];
                let kernel = MetricKernel::new(dim, metric).unwrap();
                let query = kernel.prepare_exact_query(&query_vec).unwrap();
                let valid: Vec<u8> = vec![1.0_f32; dim]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                assert!(query.distance_le_bytes(&valid).is_ok());
                assert_kind(
                    query.distance_le_bytes(&valid[..valid.len() - 1]),
                    ErrorKind::Corruption,
                );
                for pos in [0, dim / 2, dim - 1] {
                    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0_f32] {
                        let mut mutated = valid.clone();
                        mutated[pos * 4..(pos + 1) * 4]
                            .copy_from_slice(&bad.to_bits().to_le_bytes());
                        assert_kind(query.distance_le_bytes(&mutated), ErrorKind::Corruption);
                    }
                }
            }
        }
    }

    #[test]
    fn routing_and_placement_preserve_symmetry_and_numerical_accuracy() {
        let mut random = ChaCha8::new(SEED);
        let extremes = [
            0.0,
            -0.0,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            1.0,
            -1.0,
        ];
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            for dimension in [1, 2, 3, 7, 8, 9, 16, 17, 128, 768, MAX_DIMENSION] {
                let kernel = VectorKernel::new(dimension, metric, SEED).unwrap();
                for trial in 0..12 {
                    let mut component = || {
                        let bits = random.next_u32().unwrap();
                        if trial == 0 {
                            0.0
                        } else if trial == 1 {
                            extremes[bits as usize % extremes.len()]
                        } else {
                            // Clear one exponent bit to keep arbitrary signs,
                            // mantissas and broad finite magnitudes.
                            f32::from_bits(bits & 0xfeff_ffff)
                        }
                    };
                    let centroid: Vec<_> = (0..dimension).map(|_| component()).collect();
                    let vectors: [Vec<f32>; 4] =
                        std::array::from_fn(|_| (0..dimension).map(|_| component()).collect());
                    for vector in &vectors {
                        let distance = kernel
                            .metric_kernel()
                            .routing_distance_validated(vector, &centroid);
                        let placement = kernel.placement_distance_validated(vector, &centroid);
                        if metric != Metric::InnerProduct {
                            assert_eq!(placement.to_bits(), distance.to_bits());
                        }
                        // An independent compensated sum checks numerical accuracy;
                        // kernel parity alone would share the same mistakes.
                        let mut sum = 0.0_f64;
                        let mut correction = 0.0_f64;
                        let mut magnitude = 0.0_f64;
                        for (&a, &b) in vector.iter().zip(&centroid) {
                            let (a, b) = (f64::from(a), f64::from(b));
                            let term = match metric {
                                Metric::L2 => (a - b) * (a - b),
                                Metric::Cosine | Metric::InnerProduct => -(a * b),
                            };
                            let next = sum + term;
                            correction += if sum.abs() >= term.abs() {
                                (sum - next) + term
                            } else {
                                (term - next) + sum
                            };
                            sum = next;
                            magnitude += term.abs();
                        }
                        // Normal-range distances use fixed-order f32 accumulation;
                        // overflow and subnormal-risk results (< 1e-24) fall back
                        // to fixed-order f64.
                        let approx = distance_f32_8(metric, vector, &centroid);
                        let mag_bits = approx.to_bits() & 0x7fff_ffff;
                        let used_f32 =
                            (F32_MIN_SAFE_RESULT_BITS..F32_INFINITY_BITS).contains(&mag_bits);
                        let epsilon = if used_f32 {
                            f64::from(f32::EPSILON)
                        } else {
                            f64::EPSILON
                        };
                        let tolerance = (dimension + 4) as f64 * epsilon * magnitude;
                        assert!(
                            (distance - (sum + correction)).abs() <= tolerance,
                            "routing accuracy metric={metric:?} dimension={dimension} trial={trial} used_f32={used_f32} distance={distance} expected={} diff={} tol={tolerance}",
                            sum + correction,
                            (distance - (sum + correction)).abs()
                        );
                        if used_f32 {
                            assert_eq!(distance.to_bits(), f64::from(approx).to_bits());
                        } else {
                            assert_eq!(
                                distance.to_bits(),
                                distance_validated_f64(metric, vector, &centroid).to_bits(),
                                "f64 fallback parity metric={metric:?} dimension={dimension} trial={trial}"
                            );
                        }
                        assert_eq!(
                            kernel
                                .metric_kernel()
                                .routing_distance_validated(&centroid, vector)
                                .to_bits(),
                            distance.to_bits(),
                            "symmetric metric={metric:?} dimension={dimension} trial={trial}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn routing_distance_uses_squared_l2_ranking() {
        let kernel = MetricKernel::new(3, Metric::L2).unwrap();
        let distance = kernel.routing_distance_validated(&[1.0, 2.0, 3.0], &[4.0, 6.0, 3.0]);
        assert_eq!(distance, 25.0);
    }

    #[test]
    fn routing_distance_negates_dot_product_for_inner_product() {
        let kernel = MetricKernel::new(3, Metric::InnerProduct).unwrap();
        let distance = kernel.routing_distance_validated(&[1.0, -2.0, 3.0], &[4.0, 5.0, -6.0]);
        assert_eq!(distance, 24.0);
        // Clustering/placement separates geometry from query routing: IP uses L2.
        assert_eq!(kernel.clustering_metric(), Metric::L2);
        let placement = kernel.placement_distance_validated(&[1.0, -2.0, 3.0], &[4.0, 5.0, -6.0]);
        assert_eq!(placement, 9.0 + 49.0 + 81.0);
        assert_eq!(kernel.norm_validated(&[3.0, 4.0, 0.0]), 5.0);
    }

    #[test]
    fn cosine_centroid_normalization_is_scale_invariant() {
        let kernel = VectorKernel::new(2, Metric::Cosine, SEED).unwrap();
        let normalized = kernel.normalize_centroid(&[6.0, 8.0]).unwrap();
        assert_eq!(&*normalized, &[0.6, 0.8]);

        let opposite = kernel.normalize_centroid(&[-6.0, -8.0]).unwrap();
        assert_eq!(&*opposite, &[-0.6, -0.8]);
    }

    #[test]
    fn cosine_routing_accepts_a_zero_centroid() {
        let kernel = MetricKernel::new(2, Metric::Cosine).unwrap();
        let distance = kernel.routing_distance_validated(&[0.6, 0.8], &[0.0, 0.0]);
        assert_eq!(distance, 0.0);
    }

    #[test]
    fn vector_validation_covers_finite_extremes_and_nonfinite_chunk_tails() {
        let finite = [
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MAX,
            f32::MIN,
        ];
        for dimension in [1, 7, 8, 9, 767, 768, 769, MAX_DIMENSION] {
            let mut vector: Vec<_> = finite.into_iter().cycle().take(dimension).collect();
            for source in [VectorSource::Caller, VectorSource::Persistent] {
                validate_vector(&vector, dimension, source).unwrap();
                let expected = vector_error(source).kind();
                for position in [0, dimension / 2, dimension - 1] {
                    let original = vector[position];
                    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                        vector[position] = invalid;
                        assert_kind(validate_vector(&vector, dimension, source), expected);
                    }
                    vector[position] = original;
                }
            }
        }
    }

    #[test]
    fn routing_f32_falls_back_to_f64_on_overflow_subnormals_and_cancellation() {
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let kernel = MetricKernel::new(2, metric).unwrap();
            let cases: &[([f32; 2], [f32; 2])] = &[
                // Overflow to +inf / NaN in f32
                ([1.0e20, 1.0e20], [1.0e20, -1.0e20]),
                ([f32::MAX, 0.0], [-f32::MAX, 0.0]),
                ([f32::MAX, f32::MAX], [f32::MAX, -f32::MAX]),
                // Subnormal / underflow-risk tiny vectors
                ([1.0e-20, 0.0], [2.0e-20, 0.0]),
                ([f32::MIN_POSITIVE, 0.0], [0.0, 0.0]),
                ([f32::from_bits(1), 0.0], [f32::from_bits(2), 0.0]),
                // Mixed-scale near-identical vectors where f32 L2 collapses to 0
                ([1.0, 1.0e-25], [1.0, 0.0]),
                // Exact zeros / duplicates
                ([0.0, -0.0], [0.0, 0.0]),
                ([1.5, -2.5], [1.5, -2.5]),
            ];
            for (a, b) in cases {
                let got = kernel.routing_distance_validated(a, b);
                let exact_f64 = distance_validated_f64(metric, a, b);
                assert!(got.is_finite(), "metric={metric:?} a={a:?} b={b:?}");
                // When the f32 path is unsafe, the result must be bit-identical to f64.
                let approx = distance_f32_8(metric, a, b);
                let mag_bits = approx.to_bits() & 0x7fff_ffff;
                if !(F32_MIN_SAFE_RESULT_BITS..F32_INFINITY_BITS).contains(&mag_bits) {
                    assert_eq!(
                        got.to_bits(),
                        exact_f64.to_bits(),
                        "expected exact f64 fallback for metric={metric:?} a={a:?} b={b:?}"
                    );
                }
                // Symmetry holds across both f32 and f64 paths.
                let rev = kernel.routing_distance_validated(b, a);
                assert_eq!(got.to_bits(), rev.to_bits());
            }
        }
        // High-dimensional sum overflow (individually finite products summing > f32::MAX).
        let big = vec![1.0e19_f32; 128];
        let neg_big = vec![-1.0e19_f32; 128];
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let kernel = MetricKernel::new(128, metric).unwrap();
            let got = kernel.routing_distance_validated(&big, &neg_big);
            let expected = distance_validated_f64(metric, &big, &neg_big);
            assert!(got.is_finite());
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn f32_eight_chain_helpers_match_adr_0031_reference_and_kernels() {
        fn reference_f32_8(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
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
            let total = ((sums[0] + sums[1]) + (sums[2] + sums[3]))
                + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
            match metric {
                Metric::L2 => total,
                Metric::Cosine | Metric::InnerProduct => -total,
            }
        }

        let mut state = 0x71ab_45cd_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as i32 % 4001 - 2000) as f32 / 128.0
        };
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            for dim in (0..=16).chain([17, 128, 768]) {
                let shared: Vec<f32> = (0..dim).map(|_| next()).collect();
                let lane: Vec<f32> = (0..dim).map(|_| next()).collect();

                let expected_f32 = reference_f32_8(metric, &lane, &shared);
                let dispatched = distance_f32_8(metric, &lane, &shared);
                let direct = match metric {
                    Metric::L2 => distance_f32_8_l2(&lane, &shared),
                    Metric::Cosine | Metric::InnerProduct => distance_f32_8_neg_dot(&lane, &shared),
                };
                assert_eq!(dispatched.to_bits(), expected_f32.to_bits());
                assert_eq!(direct.to_bits(), expected_f32.to_bits());
                assert_eq!(
                    distance_f32_8(metric, &shared, &lane).to_bits(),
                    expected_f32.to_bits()
                );

                if dim == 0 {
                    continue;
                }

                let vk = VectorKernel::new(dim, metric, SEED).unwrap();
                let mk = MetricKernel::new(dim, metric).unwrap();
                assert_eq!(MetricKernel::from(&vk), mk);
                assert_eq!(mk.dimension(), dim);
                assert_eq!(mk.metric(), metric);

                let routing = mk.routing_distance_validated(&lane, &shared);
                assert_eq!(
                    routing.to_bits(),
                    distance_validated(metric, &lane, &shared).to_bits()
                );
                assert_eq!(
                    vk.placement_distance_validated(&lane, &shared).to_bits(),
                    mk.placement_distance_validated(&lane, &shared).to_bits()
                );
            }
        }
    }

    mod proptests {
        use proptest::prelude::*;

        use super::*;

        fn finite_f32() -> impl Strategy<Value = f32> {
            prop_oneof![
                3 => -1.0e4_f32..=1.0e4_f32,
                2 => any::<u32>().prop_map(|bits| f32::from_bits(bits & 0xfeff_ffff)),
                1 => prop::sample::select(vec![
                    0.0_f32,
                    -0.0_f32,
                    f32::MIN_POSITIVE,
                    -f32::MIN_POSITIVE,
                    f32::from_bits(1),
                    f32::MAX,
                    -f32::MAX,
                    1.0e-20_f32,
                    1.0e20_f32,
                ]),
            ]
        }

        fn vec_pair() -> impl Strategy<Value = (Vec<f32>, Vec<f32>)> {
            (1_usize..=64).prop_flat_map(|dim| {
                (
                    prop::collection::vec(finite_f32(), dim),
                    prop::collection::vec(finite_f32(), dim),
                )
            })
        }

        proptest! {
            #[test]
            fn routing_f32_and_f64_fallback_preserve_finiteness_symmetry_and_accuracy(
                (a, b) in vec_pair(),
            ) {
                let dim = a.len();
                for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
                    let kernel = MetricKernel::new(dim, metric).unwrap();
                    let d_ab = kernel.routing_distance_validated(&a, &b);
                    let d_ba = kernel.routing_distance_validated(&b, &a);
                    prop_assert!(d_ab.is_finite());
                    prop_assert_eq!(d_ab.to_bits(), d_ba.to_bits());

                    let approx = distance_f32_8(metric, &a, &b);
                    let mag_bits = approx.to_bits() & 0x7fff_ffff;
                    let used_f32 =
                        (F32_MIN_SAFE_RESULT_BITS..F32_INFINITY_BITS).contains(&mag_bits);
                    if used_f32 {
                        prop_assert_eq!(d_ab.to_bits(), f64::from(approx).to_bits());
                    } else {
                        prop_assert_eq!(
                            d_ab.to_bits(),
                            distance_validated_f64(metric, &a, &b).to_bits()
                        );
                    }

                    let mut sum = 0.0_f64;
                    let mut corr = 0.0_f64;
                    let mut magnitude = 0.0_f64;
                    for (&x, &y) in a.iter().zip(&b) {
                        let (x, y) = (f64::from(x), f64::from(y));
                        let term = match metric {
                            Metric::L2 => (x - y) * (x - y),
                            Metric::Cosine | Metric::InnerProduct => -(x * y),
                        };
                        let next = sum + term;
                        corr += if sum.abs() >= term.abs() {
                            (sum - next) + term
                        } else {
                            (term - next) + sum
                        };
                        sum = next;
                        magnitude += term.abs();
                    }
                    let eps = if used_f32 {
                        f64::from(f32::EPSILON)
                    } else {
                        f64::EPSILON
                    };
                    let tol = (dim + 4) as f64 * eps * magnitude;
                    prop_assert!((d_ab - (sum + corr)).abs() <= tol);
                }
            }
        }
    }
}
