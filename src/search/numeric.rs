//! Search vector validation, distance, normalization, and centroid math.
//!
//! Search and write routing over persisted `i8` / `u4` centroid codes uses
//! exact integer SIMD dot products ([`CentroidQuery`]). Split training and Bulk
//! Build clustering over `f32` centroids use ADR 0031's bit-deterministic fixed
//! eight-chain non-FMA `f32` reduction (structured as two contiguous `[f32; 4]`
//! vectors so LLVM emits full 4-lane SIMD without scalar splitting), falling
//! back fail-closed to the fixed eight-chain `f64` reduction on overflow or
//! subnormal-risk magnitudes. Exact reranking and Cosine normalization remain
//! strictly in fixed eight-chain `f64`.

use std::cmp::Ordering;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Metric, Result, VectorPrecision};
use crate::storage::values::PartitionCentroid;
use crate::storage::values::wire::{
    f16_bits_to_f32_finite, quantize_f16_widened_into, validate_canonical_le_f16s,
    validate_canonical_le_f32s,
};

use super::cache::CachedRecord;
use super::rabitq::{CentroidQuery, CodeRef, LeafCenter};
use super::rotation::Rotation;

/// Lightweight, rotation-free numeric kernel for routing, placement, and exact reranking.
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

    /// Returns the index distance metric.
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

    /// Query-only leaf preference, not a distance bound for pruning or reranking.
    /// The fixed cosine weight penalizes diffuse leaves; build and write distances stay geometric.
    #[inline]
    pub(crate) fn leaf_routing_score(self, distance: f64, dispersion: f64) -> f64 {
        if self.is_cosine() {
            apply_cosine_dispersion(distance, dispersion)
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
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn validate_routing(self, vector: &[f32]) -> Result<()> {
        validate_vector(vector, self.dimension, VectorSource::Caller)
    }

    /// Converts one exact integer dot from [`CentroidQuery::dot_batch_i8`] or
    /// [`CentroidQuery::dot_batch_u4`] into the routing distance under the
    /// routing metric (squared Euclidean for `L2`, negated dot product
    /// otherwise). Exact integer arithmetic makes it bit-identical across ISAs.
    #[inline(always)]
    pub(crate) fn routing_distance_from_dot(
        self,
        query: &CentroidQuery,
        scale: f32,
        code_norm_squared: u32,
        dot: i32,
    ) -> f64 {
        query.distance_from_dot(
            matches!(self.metric, Metric::L2),
            scale,
            code_norm_squared,
            dot,
        )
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
        precision: VectorPrecision,
    ) -> ExactQuery<'a> {
        debug_assert_eq!(query.len(), self.dimension);
        debug_assert!(query.iter().all(|component| component.is_finite()));
        debug_assert!(self.metric != Metric::Cosine || (norm.is_finite() && norm > 0.0));
        ExactQuery {
            components: query,
            metric: self.metric,
            precision,
            norm,
            #[cfg(target_arch = "x86_64")]
            isa: WideIsa::detect(),
        }
    }
}

/// A training-time routing model in full `f32`: the arithmetic member mean
/// (normalized for cosine) and the training snapshot's leaf dispersion.
///
/// Bulk Build and split training iterate on these; only the quantized
/// [`PartitionCentroid`] is persisted.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TrainedCentroid {
    components: Box<[f32]>,
    dispersion: f64,
}

impl TrainedCentroid {
    /// Wraps finite components and a dispersion in `[0, 1]`.
    pub(crate) fn new(components: impl Into<Box<[f32]>>, dispersion: f64) -> Result<Self> {
        let components = components.into();
        if components.iter().any(|c| !c.is_finite())
            || !dispersion.is_finite()
            || !(0.0..=1.0).contains(&dispersion)
        {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            components,
            dispersion: if dispersion == 0.0 { 0.0 } else { dispersion },
        })
    }

    /// The `f32` centroid components.
    #[must_use]
    pub(crate) fn components(&self) -> &[f32] {
        &self.components
    }

    /// The training-time leaf dispersion (zero for uncorrected models).
    #[must_use]
    pub const fn dispersion(&self) -> f64 {
        self.dispersion
    }

    /// Quantizes this model into its persistent `i8` leaf encoding center.
    pub(crate) fn quantize_leaf_center(&self) -> Result<LeafCenter> {
        LeafCenter::quantize(&self.components)
    }

    /// Quantizes this model into a persistent routing projection for a
    /// `ChildEntry` stored inside an internal partition at `parent_level`.
    pub(crate) fn quantize_for_parent_level(&self, parent_level: u32) -> Result<PartitionCentroid> {
        PartitionCentroid::with_dispersion_for_level(
            &self.components,
            self.dispersion,
            parent_level,
        )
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

    /// Returns the index distance metric.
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

    /// Finalizes a canonical `f64`-accumulated centroid sum into a
    /// [`TrainedCentroid`], computing leaf dispersion only for level-1 leaves
    /// and normalizing Cosine centroids in place.
    pub(crate) fn finish_centroid_mean(
        &self,
        sum: &[f64],
        count: usize,
        level: u32,
    ) -> Result<TrainedCentroid> {
        if sum.len() != self.dimension() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let mut center = finish_centroid_mean_raw(sum, count)?;
        let dispersion = if self.is_cosine() {
            let norm_sq = squared_norm_8(&center);
            let dispersion = if level == 1 {
                (1.0 - norm_sq).clamp(0.0, 1.0).sqrt()
            } else {
                0.0
            };
            normalize_in_place(&mut center, norm_sq.sqrt(), VectorSource::Persistent)?;
            dispersion
        } else {
            0.0
        };
        TrainedCentroid::new(center, dispersion)
    }

    /// Computes a [`TrainedCentroid`] with canonical `f64` component
    /// accumulation in member order; only level-1 leaves compute dispersion.
    pub(crate) fn centroid_mean<'a>(
        &self,
        members: impl Iterator<Item = &'a [f32]>,
        level: u32,
    ) -> Result<TrainedCentroid> {
        let mut sum = vec![0.0_f64; self.dimension()];
        let mut count = 0_usize;
        for vector in members {
            add_to_centroid_sum(&mut sum, vector);
            count += 1;
        }
        self.finish_centroid_mean(&sum, count, level)
    }

    /// Normalizes a finite routing-space centroid for cosine routing in place.
    ///
    /// Zero centroids remain zero so degenerate internal partitions retain a
    /// deterministic neutral route.
    pub(crate) fn normalize_centroid_in_place(&self, centroid: &mut [f32]) -> Result<()> {
        validate_vector(centroid, self.dimension(), VectorSource::Persistent)?;
        if self.is_cosine() {
            let norm = self.metric.norm_validated(centroid);
            normalize_in_place(centroid, norm, VectorSource::Persistent)?;
        }
        Ok(())
    }

    /// Validates, metric-preprocesses, and rotates a caller vector into caller-reused `out`.
    ///
    /// Cosine is normalized using the deterministic eight-chain `f64` norm
    /// before conversion back to `f32`. L2 and inner product retain their
    /// original scale. Rotation then applies format-fixed `f32` FWHT rounds.
    pub(crate) fn preprocess_into(&self, vector: &[f32], out: &mut [f32]) -> Result<()> {
        let dimension = self.dimension();
        validate_vector(vector, dimension, VectorSource::Caller)?;
        if out.len() != dimension {
            return Err(vector_error(VectorSource::Caller));
        }
        self.preprocess_validated_into(vector, out)?;
        Ok(())
    }

    /// Quantizes (when `precision == F16`), validates, metric-preprocesses, and
    /// rotates a caller vector into caller-reused `out`, guaranteeing routing
    /// and RaBitQ encoding observe the exact persisted element values.
    pub(crate) fn preprocess_for_precision_into(
        &self,
        precision: VectorPrecision,
        vector: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        match precision {
            VectorPrecision::F32 => self.preprocess_into(vector, out),
            VectorPrecision::F16 => {
                if out.len() != self.dimension() {
                    return Err(vector_error(VectorSource::Caller));
                }
                quantize_f16_widened_into(vector, out)?;
                self.preprocess_in_place(out)
            }
        }
    }

    /// Metric-preprocesses and rotates a finite caller vector in place.
    pub(crate) fn preprocess_in_place(&self, buf: &mut [f32]) -> Result<()> {
        validate_vector(buf, self.dimension(), VectorSource::Caller)?;
        if matches!(self.metric(), Metric::Cosine) {
            let norm = self.metric.norm_validated(buf);
            if !norm.is_finite() || norm == 0.0 {
                return Err(vector_error(VectorSource::Caller));
            }
            normalize_in_place(buf, norm, VectorSource::Caller)?;
        }
        self.rotation
            .apply_in_place(buf, || vector_error(VectorSource::Caller))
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
    /// in ADR 0031's bit-deterministic fixed eight-chain non-FMA `f32`
    /// reduction, falling back to fixed eight-chain `f64` when the result
    /// risks overflow or material subnormal loss. Used by split training over
    /// `f32` centroids.
    #[inline]
    pub(crate) fn placement_distance_validated(&self, routing: &[f32], centroid: &[f32]) -> f64 {
        distance_validated(self.clustering_metric(), routing, centroid)
    }

    /// Scores one validated finite vector pair directly in fixed eight-chain
    /// non-FMA `f64` order under [`Self::clustering_metric`], without running
    /// the `f32` fast path first.
    ///
    /// Used by bulk `!use_f32` overflow/subnormal fallback paths and exact `f64`
    /// Lloyd mover verification (ADR 0031).
    #[inline]
    pub(crate) fn placement_distance_f64(&self, routing: &[f32], centroid: &[f32]) -> f64 {
        distance_validated_f64(self.clustering_metric(), routing, centroid)
    }

    /// Scores one quantized query against a persisted `i8` or `u4` centroid
    /// code under [`Self::clustering_metric`], for write routing and placement
    /// (matching [`MetricKernel::routing_distance_from_dot`] on integer dot
    /// conversion).
    #[inline]
    pub(crate) fn placement_distance_code(&self, query: &CentroidQuery, code: CodeRef<'_>) -> f64 {
        query.distance(matches!(self.clustering_metric(), Metric::L2), code)
    }
}

/// Fixed Cosine leaf-dispersion routing penalty weight.
const COSINE_DISPERSION_WEIGHT: f64 = 0.1;

/// Applies the Cosine leaf-dispersion routing penalty to a raw distance.
#[inline]
fn apply_cosine_dispersion(distance: f64, dispersion: f64) -> f64 {
    if dispersion > 0.0 {
        distance + COSINE_DISPERSION_WEIGHT * dispersion
    } else {
        distance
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

/// Fixed eight-chain non-FMA `f32` distance kernel (`L2 = true` for squared
/// Euclidean, `L2 = false` for negated dot product) matching ADR 0031's exact
/// pairwise reduction order across x86 and ARM ISAs.
///
/// Uses two contiguous `[f32; 4]` accumulators with the tail isolated into a
/// cold register-passed helper so LLVM emits a leaf `2 x 4`-lane SIMD loop
/// with zero stack spills and no scalarization of the upper four lanes.
#[inline]
fn distance_f32_8_impl<const L2: bool>(routing: &[f32], centroid: &[f32]) -> f32 {
    let mut s0 = [0.0_f32; 4];
    let mut s1 = [0.0_f32; 4];
    let (r_blocks, r_tail) = routing.as_chunks::<8>();
    let (c_blocks, c_tail) = centroid.as_chunks::<8>();
    let blocks = r_blocks.len().min(c_blocks.len());
    let tail = r_tail.len().min(c_tail.len());
    let (r_blocks, c_blocks) = (&r_blocks[..blocks], &c_blocks[..blocks]);
    for (a, b) in r_blocks.iter().zip(c_blocks) {
        for k in 0..4 {
            s0[k] += if L2 {
                let d = a[k] - b[k];
                d * d
            } else {
                a[k] * b[k]
            };
        }
        for k in 0..4 {
            s1[k] += if L2 {
                let d = a[k + 4] - b[k + 4];
                d * d
            } else {
                a[k + 4] * b[k + 4]
            };
        }
    }
    if tail == 0 {
        let sum = reduce_f32_8(s0, s1);
        if L2 { sum } else { -sum }
    } else {
        finish_f32_8_tail::<L2>(
            s0[0],
            s0[1],
            s0[2],
            s0[3],
            s1[0],
            s1[1],
            s1[2],
            s1[3],
            &r_tail[..tail],
            &c_tail[..tail],
        )
    }
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "pass eight scalar accumulators in FP registers so the hot kernel remains a stackless leaf"
)]
fn finish_f32_8_tail<const L2: bool>(
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    r_tail: &[f32],
    c_tail: &[f32],
) -> f32 {
    let mut sums = [a0, a1, a2, a3, b0, b1, b2, b3];
    for ((dst, &a), &b) in sums.iter_mut().zip(r_tail).zip(c_tail) {
        *dst += if L2 {
            let d = a - b;
            d * d
        } else {
            a * b
        };
    }
    let sum = reduce_f32_8(
        [sums[0], sums[1], sums[2], sums[3]],
        [sums[4], sums[5], sums[6], sums[7]],
    );
    if L2 { sum } else { -sum }
}

/// Fixed eight-chain non-FMA `f32` squared Euclidean distance matching ADR 0031's
/// exact pairwise reduction order across x86 and ARM ISAs.
#[inline]
pub(crate) fn distance_f32_8_l2(routing: &[f32], centroid: &[f32]) -> f32 {
    distance_f32_8_impl::<true>(routing, centroid)
}

/// Fixed eight-chain non-FMA `f32` negated dot product matching ADR 0031's
/// exact pairwise reduction order across x86 and ARM ISAs.
#[inline]
pub(crate) fn distance_f32_8_neg_dot(routing: &[f32], centroid: &[f32]) -> f32 {
    distance_f32_8_impl::<false>(routing, centroid)
}

/// Fixed eight-chain non-FMA `f32` distance kernel matching ADR 0031's exact
/// pairwise reduction order across x86 and ARM ISAs.
#[inline]
fn distance_f32_8(metric: Metric, routing: &[f32], centroid: &[f32]) -> f32 {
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

/// Fixed eight-chain non-FMA `f64` reduction: lane `k` accumulates terms
/// `k, k + 8, ...` (the tail continues lanes `0..len % 8`), then the lanes
/// reduce as `((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))`.
///
/// One `[f64; 8]` accumulator over whole-block conversions keeps every step
/// element-wise, so LLVM emits straight `f64` vector code (2/4/8 lanes by
/// target) without per-lane shuffles, and the result is identical on every
/// path.
#[inline(always)]
fn sum_f64_8(
    left: &[f32],
    right_blocks: impl Iterator<Item = [f32; 8]>,
    right_tail: impl Iterator<Item = f32>,
    term: impl Fn(f64, f64) -> f64,
) -> f64 {
    let mut lanes = [0.0_f64; 8];
    let (l_blocks, l_tail) = left.as_chunks::<8>();
    for (a, b) in l_blocks.iter().zip(right_blocks) {
        let a = a.map(f64::from);
        let b = b.map(f64::from);
        for k in 0..8 {
            lanes[k] += term(a[k], b[k]);
        }
    }
    for (lane, (&a, b)) in lanes.iter_mut().zip(l_tail.iter().zip(right_tail)) {
        *lane += term(f64::from(a), f64::from(b));
    }
    reduce_lanes(lanes)
}

/// Dual fixed eight-chain non-FMA `f64` `(dot, right_norm_sq)` reduction
/// with the same lane assignment and reduction order as [`sum_f64_8`].
#[inline(always)]
fn cosine_f64_8(
    left: &[f32],
    right_blocks: impl Iterator<Item = [f32; 8]>,
    right_tail: impl Iterator<Item = f32>,
) -> (f64, f64) {
    let mut dot = [0.0_f64; 8];
    let mut norm = [0.0_f64; 8];
    let (l_blocks, l_tail) = left.as_chunks::<8>();
    for (a, b) in l_blocks.iter().zip(right_blocks) {
        let a = a.map(f64::from);
        let b = b.map(f64::from);
        for k in 0..8 {
            dot[k] += a[k] * b[k];
            norm[k] += b[k] * b[k];
        }
    }
    for (k, (&a, b)) in l_tail.iter().zip(right_tail).enumerate() {
        let b = f64::from(b);
        dot[k] += f64::from(a) * b;
        norm[k] += b * b;
    }
    (reduce_lanes(dot), reduce_lanes(norm))
}

/// Two-way interleaved fixed eight-chain non-FMA `f64` reduction over one
/// query and two equal-length records.
///
/// Executes the exact same per-lane operations and reduction order as two
/// independent [`sum_f64_8`] calls; on `x86_64` with AVX2 (and F16C for
/// binary16), `wide` provides explicit 4-wide non-FMA `f64` kernels so LLVM
/// never emits cross-accumulator SLP shuffles.
#[inline(always)]
fn sum_pair_f64_8(
    query: &[f32],
    a_blocks: impl Iterator<Item = [f32; 8]>,
    a_tail: impl Iterator<Item = f32>,
    b_blocks: impl Iterator<Item = [f32; 8]>,
    b_tail: impl Iterator<Item = f32>,
    term: impl Fn(f64, f64) -> f64,
) -> (f64, f64) {
    let mut lanes_a = [0.0_f64; 8];
    let mut lanes_b = [0.0_f64; 8];
    let (q_blocks, q_tail) = query.as_chunks::<8>();
    for ((q, a), b) in q_blocks.iter().zip(a_blocks).zip(b_blocks) {
        let q = q.map(f64::from);
        let a = a.map(f64::from);
        let b = b.map(f64::from);
        for k in 0..8 {
            lanes_a[k] += term(q[k], a[k]);
            lanes_b[k] += term(q[k], b[k]);
        }
    }
    for (k, ((&q, a), b)) in q_tail.iter().zip(a_tail).zip(b_tail).enumerate() {
        let q = f64::from(q);
        lanes_a[k] += term(q, f64::from(a));
        lanes_b[k] += term(q, f64::from(b));
    }
    (reduce_lanes(lanes_a), reduce_lanes(lanes_b))
}

#[inline(always)]
fn f32_le_blocks(
    raw: &[u8],
) -> (
    impl Iterator<Item = [f32; 8]> + '_,
    impl Iterator<Item = f32> + '_,
) {
    let (blocks, tail) = raw.as_chunks::<32>();
    (
        blocks.iter().map(|block| {
            let words = block.as_chunks::<4>().0;
            std::array::from_fn(|i| f32::from_le_bytes(words[i]))
        }),
        tail.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes),
    )
}

#[inline(always)]
fn f16_le_blocks(
    raw: &[u8],
) -> (
    impl Iterator<Item = [f32; 8]> + '_,
    impl Iterator<Item = f32> + '_,
) {
    let (blocks, tail) = raw.as_chunks::<16>();
    (
        blocks.iter().map(|block| {
            let words = block.as_chunks::<2>().0;
            std::array::from_fn(|i| f16_bits_to_f32_finite(u16::from_le_bytes(words[i])))
        }),
        tail.as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|bytes| f16_bits_to_f32_finite(u16::from_le_bytes(bytes))),
    )
}

#[inline(always)]
fn reduce_lanes(l: [f64; 8]) -> f64 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// Scores one validated pair under `metric` using fixed eight-chain non-FMA
/// `f64` reduction.
fn distance_validated_f64(metric: Metric, routing: &[f32], centroid: &[f32]) -> f64 {
    let (c_blocks, c_tail) = centroid.as_chunks::<8>();
    match metric {
        Metric::L2 => sum_f64_8(
            routing,
            c_blocks.iter().copied(),
            c_tail.iter().copied(),
            |a, b| {
                let d = a - b;
                d * d
            },
        ),
        Metric::Cosine | Metric::InnerProduct => -sum_f64_8(
            routing,
            c_blocks.iter().copied(),
            c_tail.iter().copied(),
            |a, b| a * b,
        ),
    }
}

/// Computes the deterministic fixed eight-chain `f64` squared norm.
fn squared_norm_8(vector: &[f32]) -> f64 {
    let (blocks, tail) = vector.as_chunks::<8>();
    sum_f64_8(
        vector,
        blocks.iter().copied(),
        tail.iter().copied(),
        |a, _| a * a,
    )
}

/// A validated exact query reused across all candidates in one rerank operation.
///
/// Uses a fixed eight-chain `f64` reduction over original unrotated vectors,
/// returning ranking values (squared Euclidean for L2, negated dot for Inner
/// Product, and `1 - cos` for Cosine) so L2 `.sqrt()` runs only on the final
/// `<= k` winners via [`Self::public_distance`].
///
/// Single-accumulator paths run the same safe Rust on every path (compiled
/// under AVX2 on `x86_64` via `WideIsa`); dual-accumulator paths (paired
/// cached scoring and cold Cosine `(dot, norm_sq)`) use explicit 4-wide
/// non-FMA AVX2 `f64` intrinsics on `x86_64` (plus F16C `_mm256_cvtph_ps`
/// widening when `precision == VectorPrecision::F16`). IEEE element-wise
/// operations without FMA contraction and the fixed reduction order keep
/// rankings bit-identical across paths.
pub(crate) struct ExactQuery<'a> {
    components: &'a [f32],
    metric: Metric,
    precision: VectorPrecision,
    norm: f64,
    #[cfg(target_arch = "x86_64")]
    isa: WideIsa,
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

    /// Scores a validated finite `f32` record of the query dimension, returning
    /// its deterministic exact ranking value.
    #[cfg(test)]
    pub(crate) fn distance_validated(&self, record: &[f32]) -> Result<f64> {
        #[cfg(target_arch = "x86_64")]
        return wide::distance_validated(self, record);
        #[cfg(not(target_arch = "x86_64"))]
        return self.distance_validated_portable(record);
    }

    /// Scores a cached record reusing its precomputed exact `f64` norm on
    /// `Metric::Cosine` (halving exact-rerank FLOPs while remaining bit-identical
    /// to [`Self::distance_le_bytes_with_norm`]).
    pub(crate) fn distance_cached(&self, record: &CachedRecord) -> Result<f64> {
        #[cfg(target_arch = "x86_64")]
        return wide::distance_cached(self, record);
        #[cfg(not(target_arch = "x86_64"))]
        return self.distance_cached_portable(record);
    }

    /// Scores two cached records in one two-way interleaved pass sharing query
    /// loads and breaking `vaddpd` add-latency chains, returning bit-identical
    /// rankings to `(distance_cached(left)?, distance_cached(right)?)`.
    pub(crate) fn distance_pair_cached(
        &self,
        left: &CachedRecord,
        right: &CachedRecord,
    ) -> Result<(f64, f64)> {
        #[cfg(target_arch = "x86_64")]
        return wide::distance_pair_cached(self, left, right);
        #[cfg(not(target_arch = "x86_64"))]
        return self.distance_pair_cached_portable(left, right);
    }

    /// Hints the CPU to fetch the leading cache lines of an upcoming cached
    /// record vector (up to 4 lines = 256 bytes) so hardware stream prefetchers
    /// engage without saturating Line Fill Buffers.
    #[inline]
    pub(crate) fn prefetch_head(&self, raw_vector: &[u8]) {
        #[cfg(target_arch = "x86_64")]
        wide::prefetch_head(self, raw_vector);
        #[cfg(not(target_arch = "x86_64"))]
        let _ = raw_vector;
    }

    /// Validates canonical little-endian vector bytes for this query's
    /// `VectorPrecision` (rejecting `NaN`, `±Inf`, and `-0.0` fail-closed as
    /// `Corruption`) and computes exact eight-chain `f64` ranking directly over
    /// raw persistent vector bytes.
    pub(crate) fn distance_le_bytes(&self, raw_vector: &[u8]) -> Result<f64> {
        self.distance_le_bytes_with_norm(raw_vector)
            .map(|(ranking, _)| ranking)
    }

    /// Validates canonical little-endian vector bytes and returns
    /// `(ranking, exact_norm)`, where `exact_norm` is the validated fixed
    /// eight-chain `f64` Euclidean norm for `Metric::Cosine` (`0.0` for
    /// `L2`/`InnerProduct`).
    pub(crate) fn distance_le_bytes_with_norm(&self, raw_vector: &[u8]) -> Result<(f64, f64)> {
        #[cfg(target_arch = "x86_64")]
        return wide::distance_le_bytes_with_norm(self, raw_vector);
        #[cfg(not(target_arch = "x86_64"))]
        return self.distance_le_bytes_with_norm_portable(raw_vector);
    }

    /// Replaces the detected path, for cross-path parity tests.
    #[cfg(test)]
    fn with_isa(self, isa: WideIsa) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self { isa, ..self }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let WideIsa::Portable = isa;
            self
        }
    }

    #[inline(always)]
    fn expected_byte_len(&self) -> usize {
        self.components
            .len()
            .saturating_mul(self.precision.element_bytes())
    }

    #[inline(always)]
    fn validate_raw_bytes(&self, raw_vector: &[u8]) -> Result<()> {
        match self.precision {
            VectorPrecision::F32 => validate_canonical_le_f32s(raw_vector, self.components.len()),
            VectorPrecision::F16 => validate_canonical_le_f16s(raw_vector, self.components.len()),
        }
    }

    #[cfg(test)]
    #[inline(always)]
    fn distance_validated_portable(&self, record: &[f32]) -> Result<f64> {
        self.distance_validated_with_norm_portable(record)
            .map(|(ranking, _)| ranking)
    }

    #[cfg(test)]
    #[inline(always)]
    fn distance_validated_with_norm_portable(&self, record: &[f32]) -> Result<(f64, f64)> {
        if record.len() != self.components.len() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let (r_blocks, r_tail) = record.as_chunks::<8>();
        self.score_blocks(r_blocks.iter().copied(), r_tail.iter().copied())
    }

    #[inline(always)]
    fn distance_cached_portable(&self, record: &CachedRecord) -> Result<f64> {
        let raw = record.bytes();
        if raw.len() != self.expected_byte_len() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match self.precision {
            VectorPrecision::F32 => {
                let (blocks, tail) = f32_le_blocks(raw);
                self.score_cached_blocks(blocks, tail, record.norm())
            }
            VectorPrecision::F16 => {
                let (blocks, tail) = f16_le_blocks(raw);
                self.score_cached_blocks(blocks, tail, record.norm())
            }
        }
    }

    #[inline(always)]
    fn score_cached_blocks(
        &self,
        blocks: impl Iterator<Item = [f32; 8]>,
        tail: impl Iterator<Item = f32>,
        record_norm: f64,
    ) -> Result<f64> {
        if matches!(self.metric, Metric::Cosine) {
            let dot = sum_f64_8(self.components, blocks, tail, |q, b| q * b);
            return finish_cosine_with_norm(dot, self.norm, record_norm);
        }
        self.score_blocks(blocks, tail).map(|(ranking, _)| ranking)
    }

    #[inline(always)]
    fn distance_pair_cached_portable(
        &self,
        left: &CachedRecord,
        right: &CachedRecord,
    ) -> Result<(f64, f64)> {
        let a = left.bytes();
        let b = right.bytes();
        let expected = self.expected_byte_len();
        if a.len() != expected || b.len() != expected {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match self.precision {
            VectorPrecision::F32 => {
                let (ab, at) = f32_le_blocks(a);
                let (bb, bt) = f32_le_blocks(b);
                self.score_pair_blocks(ab, at, bb, bt, left.norm(), right.norm())
            }
            VectorPrecision::F16 => {
                let (ab, at) = f16_le_blocks(a);
                let (bb, bt) = f16_le_blocks(b);
                self.score_pair_blocks(ab, at, bb, bt, left.norm(), right.norm())
            }
        }
    }

    #[inline(always)]
    fn score_pair_blocks(
        &self,
        a_blocks: impl Iterator<Item = [f32; 8]>,
        a_tail: impl Iterator<Item = f32>,
        b_blocks: impl Iterator<Item = [f32; 8]>,
        b_tail: impl Iterator<Item = f32>,
        left_norm: f64,
        right_norm: f64,
    ) -> Result<(f64, f64)> {
        match self.metric {
            Metric::L2 => Ok(sum_pair_f64_8(
                self.components,
                a_blocks,
                a_tail,
                b_blocks,
                b_tail,
                |q, v| {
                    let d = q - v;
                    d * d
                },
            )),
            Metric::InnerProduct => {
                let (da, db) = sum_pair_f64_8(
                    self.components,
                    a_blocks,
                    a_tail,
                    b_blocks,
                    b_tail,
                    |q, v| q * v,
                );
                Ok((-da, -db))
            }
            Metric::Cosine => {
                let (da, db) = sum_pair_f64_8(
                    self.components,
                    a_blocks,
                    a_tail,
                    b_blocks,
                    b_tail,
                    |q, v| q * v,
                );
                Ok((
                    finish_cosine_with_norm(da, self.norm, left_norm)?,
                    finish_cosine_with_norm(db, self.norm, right_norm)?,
                ))
            }
        }
    }

    #[inline(always)]
    fn distance_le_bytes_with_norm_portable(&self, raw_vector: &[u8]) -> Result<(f64, f64)> {
        self.validate_raw_bytes(raw_vector)?;
        self.score_validated_le_bytes_portable(raw_vector)
    }

    #[inline(always)]
    fn score_validated_le_bytes_portable(&self, raw_vector: &[u8]) -> Result<(f64, f64)> {
        match self.precision {
            VectorPrecision::F32 => {
                let (blocks, tail) = f32_le_blocks(raw_vector);
                self.score_blocks(blocks, tail)
            }
            VectorPrecision::F16 => {
                let (blocks, tail) = f16_le_blocks(raw_vector);
                self.score_blocks(blocks, tail)
            }
        }
    }

    #[inline(always)]
    fn score_blocks(
        &self,
        blocks: impl Iterator<Item = [f32; 8]>,
        tail: impl Iterator<Item = f32>,
    ) -> Result<(f64, f64)> {
        match self.metric {
            Metric::L2 => Ok((
                sum_f64_8(self.components, blocks, tail, |q, b| {
                    let d = q - b;
                    d * d
                }),
                0.0,
            )),
            Metric::InnerProduct => {
                Ok((-sum_f64_8(self.components, blocks, tail, |q, b| q * b), 0.0))
            }
            Metric::Cosine => {
                let (dot, record_norm_sq) = cosine_f64_8(self.components, blocks, tail);
                let record_norm = record_norm_sq.sqrt();
                let distance = finish_cosine_with_norm(dot, self.norm, record_norm)?;
                Ok((distance, record_norm))
            }
        }
    }
}

/// The target features exact reranking is compiled for, detected once per
/// [`ExactQuery`].
///
/// AVX2 only: an AVX-512 build of the same eight-chain reduction measured
/// slower than AVX2 (the chains are add-latency bound, so wider vectors do
/// not help). The variant is private to this module so the AVX2 path is only
/// selected after runtime detection.
#[cfg(any(test, target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WideIsa {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx2F16c,
}

#[cfg(any(test, target_arch = "x86_64"))]
impl WideIsa {
    /// Returns the widest supported non-FMA path; `std` caches detection.
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            if std::arch::is_x86_feature_detected!("f16c") {
                return Self::Avx2F16c;
            }
            return Self::Avx2;
        }
        Self::Portable
    }

    /// Every path the running CPU supports, for parity tests.
    #[cfg(test)]
    fn supported() -> Vec<Self> {
        let mut all = vec![Self::Portable];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            all.push(Self::Avx2);
            if std::arch::is_x86_feature_detected!("f16c") {
                all.push(Self::Avx2F16c);
            }
        }
        all
    }
}

/// Exact reranking entry points compiled with AVX2 (and F16C for binary16
/// widening). Single-accumulator paths inline safe Rust under AVX2;
/// dual-accumulator paths (paired cached scoring and cold Cosine
/// `(dot, norm_sq)`) use explicit 4-wide non-FMA AVX2 `f64` intrinsics so LLVM
/// never emits cross-accumulator SLP shuffles, while preserving exact per-lane
/// IEEE order and bit-identity with portable. `prefetch_head_avx2` only issues
/// cache hints and produces no output.
#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "runtime-dispatched x86 AVX2+F16C target-feature entry points and non-FMA f64 kernels for exact reranking"
)]
mod wide {
    use std::arch::x86_64::{
        __m256d, _MM_HINT_T0, _mm_loadu_ps, _mm_loadu_si128, _mm_prefetch, _mm256_add_pd,
        _mm256_castps256_ps128, _mm256_cvtph_ps, _mm256_cvtps_pd, _mm256_extractf128_ps,
        _mm256_mul_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    use crate::api::{Error, ErrorKind, Metric, VectorPrecision};

    use super::{
        CachedRecord, ExactQuery, Result, WideIsa, f16_bits_to_f32_finite, finish_cosine_with_norm,
        reduce_lanes,
    };

    /// Dispatches [`ExactQuery::distance_validated`] to the detected path.
    #[cfg(test)]
    #[inline]
    pub(super) fn distance_validated(q: &ExactQuery<'_>, record: &[f32]) -> Result<f64> {
        match q.isa {
            WideIsa::Portable => q.distance_validated_portable(record),
            // SAFETY: `WideIsa::detect` confirmed AVX2.
            WideIsa::Avx2 | WideIsa::Avx2F16c => unsafe { distance_validated_avx2(q, record) },
        }
    }

    /// Dispatches [`ExactQuery::distance_cached`] to the detected path.
    #[inline]
    pub(super) fn distance_cached(q: &ExactQuery<'_>, record: &CachedRecord) -> Result<f64> {
        match (q.isa, q.precision) {
            (WideIsa::Portable, _) => q.distance_cached_portable(record),
            // SAFETY: `WideIsa::detect` confirmed AVX2 and F16C.
            (WideIsa::Avx2F16c, VectorPrecision::F16) => unsafe {
                distance_cached_f16_avx2_f16c(q, record)
            },
            // SAFETY: `WideIsa::detect` confirmed AVX2.
            (WideIsa::Avx2 | WideIsa::Avx2F16c, _) => unsafe { distance_cached_avx2(q, record) },
        }
    }

    /// Dispatches [`ExactQuery::distance_pair_cached`] to the detected path.
    #[inline]
    pub(super) fn distance_pair_cached(
        q: &ExactQuery<'_>,
        left: &CachedRecord,
        right: &CachedRecord,
    ) -> Result<(f64, f64)> {
        match (q.isa, q.precision) {
            (WideIsa::Portable, _) => q.distance_pair_cached_portable(left, right),
            // SAFETY: `WideIsa::detect` confirmed AVX2 and F16C.
            (WideIsa::Avx2F16c, VectorPrecision::F16) => unsafe {
                distance_pair_cached_f16_avx2_f16c(q, left, right)
            },
            // SAFETY: `WideIsa::detect` confirmed AVX2.
            (WideIsa::Avx2 | WideIsa::Avx2F16c, _) => unsafe {
                distance_pair_cached_avx2(q, left, right)
            },
        }
    }

    /// Dispatches [`ExactQuery::distance_le_bytes_with_norm`] to the detected path.
    #[inline]
    pub(super) fn distance_le_bytes_with_norm(
        q: &ExactQuery<'_>,
        raw: &[u8],
    ) -> Result<(f64, f64)> {
        match (q.isa, q.precision) {
            (WideIsa::Portable, _) => q.distance_le_bytes_with_norm_portable(raw),
            // SAFETY: `WideIsa::detect` confirmed AVX2 and F16C.
            (WideIsa::Avx2F16c, VectorPrecision::F16) => unsafe {
                distance_le_f16_bytes_with_norm_avx2_f16c(q, raw)
            },
            // SAFETY: `WideIsa::detect` confirmed AVX2.
            (WideIsa::Avx2 | WideIsa::Avx2F16c, _) => unsafe {
                distance_le_bytes_with_norm_avx2(q, raw)
            },
        }
    }

    /// Dispatches [`ExactQuery::prefetch_head`] to the detected path.
    #[inline]
    pub(super) fn prefetch_head(q: &ExactQuery<'_>, raw_vector: &[u8]) {
        match q.isa {
            WideIsa::Portable => {}
            // SAFETY: `WideIsa::detect` confirmed AVX2.
            WideIsa::Avx2 | WideIsa::Avx2F16c => unsafe { prefetch_head_avx2(raw_vector) },
        }
    }

    /// Issues `prefetcht0` on the leading 4 cache lines (256 bytes) of
    /// `raw_vector`, priming hardware L2 stream prefetchers without overflowing LFBs.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 (which implies SSE).
    #[target_feature(enable = "avx2")]
    unsafe fn prefetch_head_avx2(raw_vector: &[u8]) {
        for line in raw_vector.chunks(64).take(4) {
            _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
        }
    }

    /// Loads 8 canonical little-endian binary16 elements and widens them
    /// losslessly to two 4-wide `f64` AVX2 registers via hardware F16C.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 and F16C, and `ptr` must be valid for reading
    /// 16 bytes of finite canonical little-endian binary16 values.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn load_f16x8_pd(ptr: *const u8) -> (__m256d, __m256d) {
        // SAFETY: caller guarantees AVX2+F16C and 16 readable bytes at `ptr`.
        let half = unsafe { _mm_loadu_si128(ptr.cast()) };
        let widened = _mm256_cvtph_ps(half);
        (
            _mm256_cvtps_pd(_mm256_castps256_ps128(widened)),
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(widened)),
        )
    }

    /// Explicit 4-wide non-FMA AVX2 `(dot, right_norm_sq)` matching
    /// [`super::cosine_f64_8`] bit-for-bit over validated canonical
    /// little-endian `f32` bytes (unaligned loads supported).
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, and `b_ptr` must be valid for reading
    /// `q.len() * 4` bytes of valid canonical little-endian `f32` values.
    #[target_feature(enable = "avx2")]
    unsafe fn cosine_f32_ptrs_avx2(q: &[f32], b_ptr: *const u8) -> (f64, f64) {
        let mut dot0 = _mm256_setzero_pd();
        let mut dot1 = _mm256_setzero_pd();
        let mut norm0 = _mm256_setzero_pd();
        let mut norm1 = _mm256_setzero_pd();
        let (q_blocks, q_tail) = q.as_chunks::<8>();
        let mut b_cur = b_ptr;
        for qb in q_blocks {
            // SAFETY: `qb` holds 8 `f32`s and `b_cur` has at least 32 readable
            // bytes of LE `f32` values remaining; `_mm_loadu_ps` supports unaligned pointers.
            let (q0, q1, b0, b1) = unsafe {
                let b0 = _mm256_cvtps_pd(_mm_loadu_ps(b_cur.cast()));
                let b1 = _mm256_cvtps_pd(_mm_loadu_ps(b_cur.add(16).cast()));
                b_cur = b_cur.add(32);
                (
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr())),
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr().add(4))),
                    b0,
                    b1,
                )
            };
            dot0 = _mm256_add_pd(dot0, _mm256_mul_pd(q0, b0));
            dot1 = _mm256_add_pd(dot1, _mm256_mul_pd(q1, b1));
            norm0 = _mm256_add_pd(norm0, _mm256_mul_pd(b0, b0));
            norm1 = _mm256_add_pd(norm1, _mm256_mul_pd(b1, b1));
        }
        let mut dot = [0.0_f64; 8];
        let mut norm = [0.0_f64; 8];
        // SAFETY: `dot` and `norm` have 8 `f64` elements; offsets 0 and 4 hold 4 each.
        unsafe {
            _mm256_storeu_pd(dot.as_mut_ptr(), dot0);
            _mm256_storeu_pd(dot.as_mut_ptr().add(4), dot1);
            _mm256_storeu_pd(norm.as_mut_ptr(), norm0);
            _mm256_storeu_pd(norm.as_mut_ptr().add(4), norm1);
        }
        for (k, &qv) in q_tail.iter().enumerate() {
            // SAFETY: `b_cur.add(k * 4)` lies within the `q.len() * 4` readable bytes.
            let bv = f64::from(unsafe { b_cur.add(k * 4).cast::<f32>().read_unaligned() });
            dot[k] += f64::from(qv) * bv;
            norm[k] += bv * bv;
        }
        (reduce_lanes(dot), reduce_lanes(norm))
    }

    /// Explicit 4-wide non-FMA AVX2+F16C `(dot, right_norm_sq)` matching
    /// [`super::cosine_f64_8`] bit-for-bit over validated canonical
    /// little-endian binary16 bytes.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 and F16C, and `raw` must hold `q.len() * 2`
    /// bytes of valid canonical little-endian binary16 values.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn cosine_f16_bytes_avx2_f16c(q: &[f32], raw: &[u8]) -> (f64, f64) {
        let mut dot0 = _mm256_setzero_pd();
        let mut dot1 = _mm256_setzero_pd();
        let mut norm0 = _mm256_setzero_pd();
        let mut norm1 = _mm256_setzero_pd();
        let (q_blocks, q_tail) = q.as_chunks::<8>();
        let mut b_cur = raw.as_ptr();
        for qb in q_blocks {
            // SAFETY: `raw.len() == q.len() * 2`, so at least 16 bytes remain.
            let (q0, q1, b0, b1) = unsafe {
                let (b0, b1) = load_f16x8_pd(b_cur);
                b_cur = b_cur.add(16);
                (
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr())),
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr().add(4))),
                    b0,
                    b1,
                )
            };
            dot0 = _mm256_add_pd(dot0, _mm256_mul_pd(q0, b0));
            dot1 = _mm256_add_pd(dot1, _mm256_mul_pd(q1, b1));
            norm0 = _mm256_add_pd(norm0, _mm256_mul_pd(b0, b0));
            norm1 = _mm256_add_pd(norm1, _mm256_mul_pd(b1, b1));
        }
        let mut dot = [0.0_f64; 8];
        let mut norm = [0.0_f64; 8];
        // SAFETY: `dot` and `norm` have 8 `f64` elements; offsets 0 and 4 hold 4 each.
        unsafe {
            _mm256_storeu_pd(dot.as_mut_ptr(), dot0);
            _mm256_storeu_pd(dot.as_mut_ptr().add(4), dot1);
            _mm256_storeu_pd(norm.as_mut_ptr(), norm0);
            _mm256_storeu_pd(norm.as_mut_ptr().add(4), norm1);
        }
        for (k, &qv) in q_tail.iter().enumerate() {
            // SAFETY: `b_cur.add(k * 2)` lies within `raw`.
            let bits = unsafe { b_cur.add(k * 2).cast::<u16>().read_unaligned() };
            let bv = f64::from(f16_bits_to_f32_finite(bits));
            dot[k] += f64::from(qv) * bv;
            norm[k] += bv * bv;
        }
        (reduce_lanes(dot), reduce_lanes(norm))
    }

    /// Explicit 4-wide non-FMA AVX2+F16C single-record dot or squared-L2 sum
    /// matching [`super::sum_f64_8`] bit-for-bit over validated canonical
    /// little-endian binary16 bytes.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 and F16C, and `raw` must hold `q.len() * 2`
    /// bytes of valid canonical little-endian binary16 values.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn sum_f16_bytes_avx2_f16c<const L2: bool>(q: &[f32], raw: &[u8]) -> f64 {
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let (q_blocks, q_tail) = q.as_chunks::<8>();
        let mut b_cur = raw.as_ptr();
        for qb in q_blocks {
            // SAFETY: `raw.len() == q.len() * 2`, so at least 16 bytes remain.
            let (q0, q1, b0, b1) = unsafe {
                let (b0, b1) = load_f16x8_pd(b_cur);
                b_cur = b_cur.add(16);
                (
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr())),
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr().add(4))),
                    b0,
                    b1,
                )
            };
            if L2 {
                let d0 = _mm256_sub_pd(q0, b0);
                let d1 = _mm256_sub_pd(q1, b1);
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(d0, d0));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(d1, d1));
            } else {
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(q0, b0));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(q1, b1));
            }
        }
        let mut lanes = [0.0_f64; 8];
        // SAFETY: `lanes` holds 8 `f64` elements.
        unsafe {
            _mm256_storeu_pd(lanes.as_mut_ptr(), s0);
            _mm256_storeu_pd(lanes.as_mut_ptr().add(4), s1);
        }
        for (k, &qv) in q_tail.iter().enumerate() {
            // SAFETY: `b_cur.add(k * 2)` lies within `raw`.
            let bits = unsafe { b_cur.add(k * 2).cast::<u16>().read_unaligned() };
            let qv = f64::from(qv);
            let bv = f64::from(f16_bits_to_f32_finite(bits));
            lanes[k] += if L2 {
                let d = qv - bv;
                d * d
            } else {
                qv * bv
            };
        }
        reduce_lanes(lanes)
    }

    /// Two-way interleaved 4-wide non-FMA AVX2 dot products sharing query loads
    /// and matching two independent [`super::sum_f64_8`] dot calls bit-for-bit.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, and `a.len() == b.len() == q.len() * 4`.
    #[target_feature(enable = "avx2")]
    unsafe fn dot_pair_f32_bytes_avx2(q: &[f32], a: &[u8], b: &[u8]) -> (f64, f64) {
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        let mut b0 = _mm256_setzero_pd();
        let mut b1 = _mm256_setzero_pd();
        let (q_blocks, q_tail) = q.as_chunks::<8>();
        let (a_blocks, a_tail) = a.as_chunks::<32>();
        let (b_blocks, b_tail) = b.as_chunks::<32>();
        for ((qb, ab), bb) in q_blocks.iter().zip(a_blocks).zip(b_blocks) {
            // SAFETY: `qb` holds 8 `f32`s and `ab`/`bb` hold 32 bytes each.
            let (q0, q1, av0, av1, bv0, bv1) = unsafe {
                (
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr())),
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr().add(4))),
                    _mm256_cvtps_pd(_mm_loadu_ps(ab.as_ptr().cast())),
                    _mm256_cvtps_pd(_mm_loadu_ps(ab.as_ptr().add(16).cast())),
                    _mm256_cvtps_pd(_mm_loadu_ps(bb.as_ptr().cast())),
                    _mm256_cvtps_pd(_mm_loadu_ps(bb.as_ptr().add(16).cast())),
                )
            };
            a0 = _mm256_add_pd(a0, _mm256_mul_pd(q0, av0));
            a1 = _mm256_add_pd(a1, _mm256_mul_pd(q1, av1));
            b0 = _mm256_add_pd(b0, _mm256_mul_pd(q0, bv0));
            b1 = _mm256_add_pd(b1, _mm256_mul_pd(q1, bv1));
        }
        let mut lanes_a = [0.0_f64; 8];
        let mut lanes_b = [0.0_f64; 8];
        // SAFETY: `lanes_a` and `lanes_b` have 8 `f64` elements; offsets 0 and 4 hold 4 each.
        unsafe {
            _mm256_storeu_pd(lanes_a.as_mut_ptr(), a0);
            _mm256_storeu_pd(lanes_a.as_mut_ptr().add(4), a1);
            _mm256_storeu_pd(lanes_b.as_mut_ptr(), b0);
            _mm256_storeu_pd(lanes_b.as_mut_ptr().add(4), b1);
        }
        let a_tail = a_tail.as_chunks::<4>().0;
        let b_tail = b_tail.as_chunks::<4>().0;
        for (k, ((&qv, &av), &bv)) in q_tail.iter().zip(a_tail).zip(b_tail).enumerate() {
            let qv = f64::from(qv);
            lanes_a[k] += qv * f64::from(f32::from_le_bytes(av));
            lanes_b[k] += qv * f64::from(f32::from_le_bytes(bv));
        }
        (reduce_lanes(lanes_a), reduce_lanes(lanes_b))
    }

    /// Two-way interleaved 4-wide non-FMA AVX2 squared L2 distances sharing
    /// query loads and matching two independent [`super::sum_f64_8`] L2 calls
    /// bit-for-bit.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2, and `a.len() == b.len() == q.len() * 4`.
    #[target_feature(enable = "avx2")]
    unsafe fn l2_pair_f32_bytes_avx2(q: &[f32], a: &[u8], b: &[u8]) -> (f64, f64) {
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        let mut b0 = _mm256_setzero_pd();
        let mut b1 = _mm256_setzero_pd();
        let (q_blocks, q_tail) = q.as_chunks::<8>();
        let (a_blocks, a_tail) = a.as_chunks::<32>();
        let (b_blocks, b_tail) = b.as_chunks::<32>();
        for ((qb, ab), bb) in q_blocks.iter().zip(a_blocks).zip(b_blocks) {
            // SAFETY: `qb` holds 8 `f32`s and `ab`/`bb` hold 32 bytes each.
            let (q0, q1, av0, av1, bv0, bv1) = unsafe {
                (
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr())),
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr().add(4))),
                    _mm256_cvtps_pd(_mm_loadu_ps(ab.as_ptr().cast())),
                    _mm256_cvtps_pd(_mm_loadu_ps(ab.as_ptr().add(16).cast())),
                    _mm256_cvtps_pd(_mm_loadu_ps(bb.as_ptr().cast())),
                    _mm256_cvtps_pd(_mm_loadu_ps(bb.as_ptr().add(16).cast())),
                )
            };
            let da0 = _mm256_sub_pd(q0, av0);
            let da1 = _mm256_sub_pd(q1, av1);
            let db0 = _mm256_sub_pd(q0, bv0);
            let db1 = _mm256_sub_pd(q1, bv1);
            a0 = _mm256_add_pd(a0, _mm256_mul_pd(da0, da0));
            a1 = _mm256_add_pd(a1, _mm256_mul_pd(da1, da1));
            b0 = _mm256_add_pd(b0, _mm256_mul_pd(db0, db0));
            b1 = _mm256_add_pd(b1, _mm256_mul_pd(db1, db1));
        }
        let mut lanes_a = [0.0_f64; 8];
        let mut lanes_b = [0.0_f64; 8];
        // SAFETY: `lanes_a` and `lanes_b` have 8 `f64` elements; offsets 0 and 4 hold 4 each.
        unsafe {
            _mm256_storeu_pd(lanes_a.as_mut_ptr(), a0);
            _mm256_storeu_pd(lanes_a.as_mut_ptr().add(4), a1);
            _mm256_storeu_pd(lanes_b.as_mut_ptr(), b0);
            _mm256_storeu_pd(lanes_b.as_mut_ptr().add(4), b1);
        }
        let a_tail = a_tail.as_chunks::<4>().0;
        let b_tail = b_tail.as_chunks::<4>().0;
        for (k, ((&qv, &av), &bv)) in q_tail.iter().zip(a_tail).zip(b_tail).enumerate() {
            let qv = f64::from(qv);
            let da = qv - f64::from(f32::from_le_bytes(av));
            let db = qv - f64::from(f32::from_le_bytes(bv));
            lanes_a[k] += da * da;
            lanes_b[k] += db * db;
        }
        (reduce_lanes(lanes_a), reduce_lanes(lanes_b))
    }

    /// Two-way interleaved 4-wide non-FMA AVX2+F16C dot or squared-L2 sums over
    /// validated canonical little-endian binary16 bytes.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 and F16C, and `a.len() == b.len() == q.len() * 2`.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn pair_f16_bytes_avx2_f16c<const L2: bool>(
        q: &[f32],
        a: &[u8],
        b: &[u8],
    ) -> (f64, f64) {
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        let mut b0 = _mm256_setzero_pd();
        let mut b1 = _mm256_setzero_pd();
        let (q_blocks, q_tail) = q.as_chunks::<8>();
        let (a_blocks, a_tail) = a.as_chunks::<16>();
        let (b_blocks, b_tail) = b.as_chunks::<16>();
        for ((qb, ab), bb) in q_blocks.iter().zip(a_blocks).zip(b_blocks) {
            // SAFETY: `qb` holds 8 `f32`s and `ab`/`bb` hold 16 bytes each.
            let (q0, q1, (av0, av1), (bv0, bv1)) = unsafe {
                (
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr())),
                    _mm256_cvtps_pd(_mm_loadu_ps(qb.as_ptr().add(4))),
                    load_f16x8_pd(ab.as_ptr()),
                    load_f16x8_pd(bb.as_ptr()),
                )
            };
            if L2 {
                let da0 = _mm256_sub_pd(q0, av0);
                let da1 = _mm256_sub_pd(q1, av1);
                let db0 = _mm256_sub_pd(q0, bv0);
                let db1 = _mm256_sub_pd(q1, bv1);
                a0 = _mm256_add_pd(a0, _mm256_mul_pd(da0, da0));
                a1 = _mm256_add_pd(a1, _mm256_mul_pd(da1, da1));
                b0 = _mm256_add_pd(b0, _mm256_mul_pd(db0, db0));
                b1 = _mm256_add_pd(b1, _mm256_mul_pd(db1, db1));
            } else {
                a0 = _mm256_add_pd(a0, _mm256_mul_pd(q0, av0));
                a1 = _mm256_add_pd(a1, _mm256_mul_pd(q1, av1));
                b0 = _mm256_add_pd(b0, _mm256_mul_pd(q0, bv0));
                b1 = _mm256_add_pd(b1, _mm256_mul_pd(q1, bv1));
            }
        }
        let mut lanes_a = [0.0_f64; 8];
        let mut lanes_b = [0.0_f64; 8];
        // SAFETY: `lanes_a` and `lanes_b` have 8 `f64` elements; offsets 0 and 4 hold 4 each.
        unsafe {
            _mm256_storeu_pd(lanes_a.as_mut_ptr(), a0);
            _mm256_storeu_pd(lanes_a.as_mut_ptr().add(4), a1);
            _mm256_storeu_pd(lanes_b.as_mut_ptr(), b0);
            _mm256_storeu_pd(lanes_b.as_mut_ptr().add(4), b1);
        }
        let a_tail = a_tail.as_chunks::<2>().0;
        let b_tail = b_tail.as_chunks::<2>().0;
        for (k, ((&qv, &av), &bv)) in q_tail.iter().zip(a_tail).zip(b_tail).enumerate() {
            let qv = f64::from(qv);
            let av = f64::from(f16_bits_to_f32_finite(u16::from_le_bytes(av)));
            let bv = f64::from(f16_bits_to_f32_finite(u16::from_le_bytes(bv)));
            if L2 {
                let da = qv - av;
                let db = qv - bv;
                lanes_a[k] += da * da;
                lanes_b[k] += db * db;
            } else {
                lanes_a[k] += qv * av;
                lanes_b[k] += qv * bv;
            }
        }
        (reduce_lanes(lanes_a), reduce_lanes(lanes_b))
    }

    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    unsafe fn distance_validated_avx2(q: &ExactQuery<'_>, record: &[f32]) -> Result<f64> {
        if record.len() != q.components.len() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        if matches!(q.metric, Metric::Cosine) {
            // SAFETY: caller guarantees AVX2 and lengths match above.
            let (dot, record_norm_sq) =
                unsafe { cosine_f32_ptrs_avx2(q.components, record.as_ptr().cast()) };
            return finish_cosine_with_norm(dot, q.norm, record_norm_sq.sqrt());
        }
        q.distance_validated_portable(record)
    }

    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn distance_cached_avx2(q: &ExactQuery<'_>, record: &CachedRecord) -> Result<f64> {
        q.distance_cached_portable(record)
    }

    /// # Safety
    ///
    /// The CPU must support AVX2 and F16C.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn distance_cached_f16_avx2_f16c(
        q: &ExactQuery<'_>,
        record: &CachedRecord,
    ) -> Result<f64> {
        let raw = record.bytes();
        if raw.len() != q.expected_byte_len() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match q.metric {
            // SAFETY: caller guarantees AVX2+F16C and length matches above.
            Metric::L2 => Ok(unsafe { sum_f16_bytes_avx2_f16c::<true>(q.components, raw) }),
            // SAFETY: caller guarantees AVX2+F16C and length matches above.
            Metric::InnerProduct => {
                Ok(-unsafe { sum_f16_bytes_avx2_f16c::<false>(q.components, raw) })
            }
            Metric::Cosine => {
                // SAFETY: caller guarantees AVX2+F16C and length matches above.
                let dot = unsafe { sum_f16_bytes_avx2_f16c::<false>(q.components, raw) };
                finish_cosine_with_norm(dot, q.norm, record.norm())
            }
        }
    }

    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn distance_pair_cached_avx2(
        q: &ExactQuery<'_>,
        left: &CachedRecord,
        right: &CachedRecord,
    ) -> Result<(f64, f64)> {
        if matches!(q.precision, VectorPrecision::F16) {
            return q.distance_pair_cached_portable(left, right);
        }
        let a = left.bytes();
        let b = right.bytes();
        let expected = q.expected_byte_len();
        if a.len() != expected || b.len() != expected {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match q.metric {
            // SAFETY: caller guarantees AVX2 and all three lengths match above.
            Metric::L2 => Ok(unsafe { l2_pair_f32_bytes_avx2(q.components, a, b) }),
            Metric::InnerProduct => {
                // SAFETY: caller guarantees AVX2 and all three lengths match above.
                let (da, db) = unsafe { dot_pair_f32_bytes_avx2(q.components, a, b) };
                Ok((-da, -db))
            }
            Metric::Cosine => {
                // SAFETY: caller guarantees AVX2 and all three lengths match above.
                let (da, db) = unsafe { dot_pair_f32_bytes_avx2(q.components, a, b) };
                Ok((
                    finish_cosine_with_norm(da, q.norm, left.norm())?,
                    finish_cosine_with_norm(db, q.norm, right.norm())?,
                ))
            }
        }
    }

    /// # Safety
    ///
    /// The CPU must support AVX2 and F16C.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn distance_pair_cached_f16_avx2_f16c(
        q: &ExactQuery<'_>,
        left: &CachedRecord,
        right: &CachedRecord,
    ) -> Result<(f64, f64)> {
        let a = left.bytes();
        let b = right.bytes();
        let expected = q.expected_byte_len();
        if a.len() != expected || b.len() != expected {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match q.metric {
            // SAFETY: caller guarantees AVX2+F16C and lengths match above.
            Metric::L2 => Ok(unsafe { pair_f16_bytes_avx2_f16c::<true>(q.components, a, b) }),
            Metric::InnerProduct => {
                // SAFETY: caller guarantees AVX2+F16C and lengths match above.
                let (da, db) = unsafe { pair_f16_bytes_avx2_f16c::<false>(q.components, a, b) };
                Ok((-da, -db))
            }
            Metric::Cosine => {
                // SAFETY: caller guarantees AVX2+F16C and lengths match above.
                let (da, db) = unsafe { pair_f16_bytes_avx2_f16c::<false>(q.components, a, b) };
                Ok((
                    finish_cosine_with_norm(da, q.norm, left.norm())?,
                    finish_cosine_with_norm(db, q.norm, right.norm())?,
                ))
            }
        }
    }

    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn distance_le_bytes_with_norm_avx2(
        q: &ExactQuery<'_>,
        raw: &[u8],
    ) -> Result<(f64, f64)> {
        q.validate_raw_bytes(raw)?;
        if matches!(q.precision, VectorPrecision::F32) && matches!(q.metric, Metric::Cosine) {
            // SAFETY: caller guarantees AVX2 and `validate_raw_bytes` verified
            // `raw.len() == q.components.len() * 4`.
            let (dot, record_norm_sq) = unsafe { cosine_f32_ptrs_avx2(q.components, raw.as_ptr()) };
            let record_norm = record_norm_sq.sqrt();
            let distance = finish_cosine_with_norm(dot, q.norm, record_norm)?;
            return Ok((distance, record_norm));
        }
        q.score_validated_le_bytes_portable(raw)
    }

    /// # Safety
    ///
    /// The CPU must support AVX2 and F16C.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn distance_le_f16_bytes_with_norm_avx2_f16c(
        q: &ExactQuery<'_>,
        raw: &[u8],
    ) -> Result<(f64, f64)> {
        q.validate_raw_bytes(raw)?;
        match q.metric {
            // SAFETY: caller guarantees AVX2+F16C and `validate_raw_bytes` checked length.
            Metric::L2 => Ok((
                unsafe { sum_f16_bytes_avx2_f16c::<true>(q.components, raw) },
                0.0,
            )),
            // SAFETY: caller guarantees AVX2+F16C and `validate_raw_bytes` checked length.
            Metric::InnerProduct => Ok((
                -unsafe { sum_f16_bytes_avx2_f16c::<false>(q.components, raw) },
                0.0,
            )),
            Metric::Cosine => {
                // SAFETY: caller guarantees AVX2+F16C and `validate_raw_bytes` checked length.
                let (dot, record_norm_sq) =
                    unsafe { cosine_f16_bytes_avx2_f16c(q.components, raw) };
                let record_norm = record_norm_sq.sqrt();
                let distance = finish_cosine_with_norm(dot, q.norm, record_norm)?;
                Ok((distance, record_norm))
            }
        }
    }
}

/// Validates that `raw_vector` holds `dst.len()` canonical little-endian vector
/// elements for `precision` (rejecting `NaN`, `±Inf`, and `-0.0` fail-closed as
/// `Corruption`) and decodes/widens them directly into `dst` without allocating.
pub(crate) fn decode_canonical_le_vector_into(
    precision: VectorPrecision,
    raw_vector: &[u8],
    dst: &mut [f32],
) -> Result<()> {
    match precision {
        VectorPrecision::F32 => {
            validate_canonical_le_f32s(raw_vector, dst.len())?;
            let (chunks, _) = raw_vector.as_chunks::<4>();
            for (out, &bytes) in dst.iter_mut().zip(chunks) {
                *out = f32::from_le_bytes(bytes);
            }
        }
        VectorPrecision::F16 => {
            validate_canonical_le_f16s(raw_vector, dst.len())?;
            let (chunks, _) = raw_vector.as_chunks::<2>();
            for (out, &bytes) in dst.iter_mut().zip(chunks) {
                *out = f16_bits_to_f32_finite(u16::from_le_bytes(bytes));
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn finish_cosine_with_norm(dot: f64, query_norm: f64, record_norm: f64) -> Result<f64> {
    if !record_norm.is_finite() || record_norm <= 0.0 {
        return Err(vector_error(VectorSource::Persistent));
    }
    let distance = 1.0 - dot / (query_norm * record_norm);
    if !distance.is_finite() {
        return Err(Error::invalid_argument());
    }
    Ok(distance)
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

/// Normalizes `centroid` in place by its finite `f64` norm, leaving zero
/// centroids unchanged and failing closed by `source` on non-finite output.
fn normalize_in_place(centroid: &mut [f32], norm: f64, source: VectorSource) -> Result<()> {
    if !norm.is_finite() {
        return Err(vector_error(source));
    }
    if norm == 0.0 {
        return Ok(());
    }
    for component in centroid {
        let normalized = (f64::from(*component) / norm) as f32;
        if !normalized.is_finite() {
            return Err(vector_error(source));
        }
        *component = normalized;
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
pub(crate) fn finish_centroid_mean_raw(sum: &[f64], count: usize) -> Result<Box<[f32]>> {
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

/// Orders two finite ranking values so `-0.0` and `0.0` tie and fall through
/// to the caller's deterministic tie-breaker.
#[inline(always)]
pub(crate) fn compare_finite<T: PartialOrd>(left: T, right: T) -> Ordering {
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
    use super::super::test_support::exact_query;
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

    fn compensated_routing_distance(metric: Metric, a: &[f32], b: &[f32]) -> (f64, f64) {
        let mut sum = 0.0_f64;
        let mut correction = 0.0_f64;
        let mut magnitude = 0.0_f64;
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (f64::from(x), f64::from(y));
            let term = match metric {
                Metric::L2 => (x - y) * (x - y),
                Metric::Cosine | Metric::InnerProduct => -(x * y),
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
        (sum + correction, magnitude)
    }

    #[test]
    fn exact_query_rejects_zero_cosine_record_norms() {
        let kernel = MetricKernel::new(2, Metric::Cosine).unwrap();
        let query = exact_query(kernel, &[1.0, 0.0]);
        assert_kind(query.distance_validated(&[0.0, 0.0]), ErrorKind::Corruption);
        let zero_le: Vec<u8> = [0.0_f32, 0.0_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_kind(query.distance_le_bytes(&zero_le), ErrorKind::Corruption);
    }

    #[test]
    fn exact_distances_match_independent_numeric_oracles_and_fused_le_bytes() {
        use crate::storage::test_support::TestRng;

        let mut rng = TestRng::new(0x8f3a_2b19);
        for dimension in (1..=32).chain([128, 768]) {
            let mut query = Vec::with_capacity(dimension);
            let mut record = Vec::with_capacity(dimension);
            let mut record_le = Vec::with_capacity(dimension * 4);
            for _ in 0..dimension {
                query.push((rng.next_u32() as i32 % 20_001) as f32 / 100.0);
                let val = (rng.next_u32() as i32 % 20_001) as f32 / 100.0;
                let canonical = if val == 0.0 { 0.0 } else { val };
                record.push(canonical);
                record_le.extend_from_slice(&canonical.to_le_bytes());
            }

            for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
                let kernel = MetricKernel::new(dimension, metric).unwrap();
                let prepared = exact_query(kernel, &query);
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
            let prepared = exact_query(cosine, &query);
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
                let query = exact_query(kernel, &query_vec);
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
                        let distance =
                            distance_validated(kernel.metric_kernel().metric(), vector, &centroid);
                        let placement = kernel.placement_distance_validated(vector, &centroid);
                        if metric != Metric::InnerProduct {
                            assert_eq!(placement.to_bits(), distance.to_bits());
                        }
                        // An independent compensated sum checks numerical accuracy;
                        // kernel parity alone would share the same mistakes.
                        let (expected, magnitude) =
                            compensated_routing_distance(metric, vector, &centroid);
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
                            (distance - expected).abs() <= tolerance,
                            "routing accuracy metric={metric:?} dimension={dimension} trial={trial} used_f32={used_f32} distance={distance} expected={expected} diff={} tol={tolerance}",
                            (distance - expected).abs()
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
                            distance_validated(kernel.metric_kernel().metric(), &centroid, vector)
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
    fn cosine_centroid_normalization_and_zero_centroid_routing() {
        let kernel = VectorKernel::new(2, Metric::Cosine, SEED).unwrap();
        let mut pos = [6.0_f32, 8.0];
        kernel.normalize_centroid_in_place(&mut pos).unwrap();
        assert_eq!(pos, [0.6, 0.8]);
        let mut neg = [-6.0_f32, -8.0];
        kernel.normalize_centroid_in_place(&mut neg).unwrap();
        assert_eq!(neg, [-0.6, -0.8]);
        assert_eq!(
            distance_validated(kernel.metric_kernel().metric(), &[0.6, 0.8], &[0.0, 0.0]),
            0.0
        );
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
                let got = distance_validated(kernel.metric(), a, b);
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
                let rev = distance_validated(kernel.metric(), b, a);
                assert_eq!(got.to_bits(), rev.to_bits());
            }
        }
        // High-dimensional sum overflow (individually finite products summing > f32::MAX).
        let big = vec![1.0e19_f32; 128];
        let neg_big = vec![-1.0e19_f32; 128];
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let kernel = MetricKernel::new(128, metric).unwrap();
            let got = distance_validated(kernel.metric(), &big, &neg_big);
            let expected = distance_validated_f64(metric, &big, &neg_big);
            assert!(got.is_finite());
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn f32_eight_chain_helpers_match_adr_0031_reference_and_kernels() {
        use crate::search::test_support::reference_f32_8;
        use crate::storage::test_support::TestRng;

        let mut rng = TestRng::new(0x71ab_45cd);
        let mut next = || ((rng.next_u32() >> 8) as i32 % 4001 - 2000) as f32 / 128.0;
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
                assert_eq!(vk.metric_kernel(), mk);
                assert_eq!(mk.dimension(), dim);
                assert_eq!(mk.metric(), metric);

                let routing = distance_validated(mk.metric(), &lane, &shared);
                assert_eq!(
                    routing.to_bits(),
                    distance_validated(metric, &lane, &shared).to_bits()
                );
                assert_eq!(
                    vk.placement_distance_validated(&lane, &shared).to_bits(),
                    distance_validated(vk.clustering_metric(), &lane, &shared).to_bits()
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
                    let d_ab = distance_validated(kernel.metric(), &a, &b);
                    let d_ba = distance_validated(kernel.metric(), &b, &a);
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

                    let (expected, magnitude) = compensated_routing_distance(metric, &a, &b);
                    let eps = if used_f32 {
                        f64::from(f32::EPSILON)
                    } else {
                        f64::EPSILON
                    };
                    let tol = (dim + 4) as f64 * eps * magnitude;
                    prop_assert!((d_ab - expected).abs() <= tol);
                }
            }
        }
    }

    #[test]
    fn exact_rankings_are_bit_identical_on_every_wide_path() {
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Mix magnitudes so f64 accumulation order is observable.
            let mantissa = (state >> 40) as f32 / (1_u64 << 24) as f32 - 0.5;
            let exponent = ((state >> 8) % 24) as i32 - 12;
            mantissa * 2.0_f32.powi(exponent)
        };
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            for dimension in [1, 7, 8, 9, 31, 64, 768, 1_000] {
                let kernel = MetricKernel::new(dimension, metric).unwrap();
                let query: Vec<f32> = (0..dimension).map(|_| next()).collect();
                let norm = kernel.norm_validated(&query);
                for _ in 0..8 {
                    let record: Vec<f32> = (0..dimension).map(|_| next()).collect();
                    let raw: Vec<u8> = record.iter().flat_map(|v| v.to_le_bytes()).collect();
                    // 1-byte-shifted buffer mirrors the VectorRecord wire layout
                    // after its tag byte, exercising unaligned SIMD loads.
                    let mut unaligned = Vec::with_capacity(raw.len() + 1);
                    unaligned.push(0xAA);
                    unaligned.extend_from_slice(&raw);
                    let reference = kernel
                        .exact_query_from_validated(&query, norm, VectorPrecision::F32)
                        .with_isa(WideIsa::Portable);
                    let want = reference.distance_validated(&record).unwrap();
                    assert_eq!(
                        reference.distance_le_bytes(&raw).unwrap().to_bits(),
                        want.to_bits()
                    );
                    for isa in WideIsa::supported() {
                        let exact = kernel
                            .exact_query_from_validated(&query, norm, VectorPrecision::F32)
                            .with_isa(isa);
                        assert_eq!(
                            exact.distance_validated(&record).unwrap().to_bits(),
                            want.to_bits(),
                            "{isa:?} {metric:?} dimension={dimension}"
                        );
                        assert_eq!(
                            exact.distance_le_bytes(&raw).unwrap().to_bits(),
                            want.to_bits(),
                            "{isa:?} {metric:?} dimension={dimension}"
                        );
                        assert_eq!(
                            exact.distance_le_bytes(&unaligned[1..]).unwrap().to_bits(),
                            want.to_bits(),
                            "unaligned {isa:?} {metric:?} dimension={dimension}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cached_and_paired_exact_rankings_match_validated_across_wide_paths() {
        use std::sync::Arc;

        use crate::search::cache::CachedRecord;

        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mantissa = (state >> 40) as f32 / (1_u64 << 24) as f32 - 0.5;
            let exponent = ((state >> 8) % 24) as i32 - 12;
            mantissa * 2.0_f32.powi(exponent)
        };
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            for dimension in [1, 2, 7, 8, 9, 15, 16, 17, 31, 64, 128, 768] {
                let kernel = MetricKernel::new(dimension, metric).unwrap();
                let query: Vec<f32> = (0..dimension).map(|_| next()).collect();
                let q_norm = kernel.norm_validated(&query);
                let left_vec: Vec<f32> = (0..dimension).map(|_| next()).collect();
                let right_vec: Vec<f32> = (0..dimension).map(|_| next()).collect();
                let left_bytes: Arc<[u8]> = left_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
                let right_bytes: Arc<[u8]> =
                    right_vec.iter().flat_map(|v| v.to_le_bytes()).collect();

                let reference = kernel
                    .exact_query_from_validated(&query, q_norm, VectorPrecision::F32)
                    .with_isa(WideIsa::Portable);
                let (want_l, norm_l) = reference.distance_le_bytes_with_norm(&left_bytes).unwrap();
                let (want_r, norm_r) = reference.distance_le_bytes_with_norm(&right_bytes).unwrap();
                assert_eq!(
                    want_l.to_bits(),
                    reference.distance_validated(&left_vec).unwrap().to_bits()
                );
                assert_eq!(
                    want_r.to_bits(),
                    reference.distance_validated(&right_vec).unwrap().to_bits()
                );
                if matches!(metric, Metric::Cosine) {
                    assert!(norm_l > 0.0 && norm_l.is_finite());
                    assert!(norm_r > 0.0 && norm_r.is_finite());
                } else {
                    assert_eq!(norm_l, 0.0);
                    assert_eq!(norm_r, 0.0);
                }

                let cached_l = CachedRecord::new(Arc::clone(&left_bytes), norm_l);
                let cached_r = CachedRecord::new(Arc::clone(&right_bytes), norm_r);

                for isa in WideIsa::supported() {
                    let exact = kernel
                        .exact_query_from_validated(&query, q_norm, VectorPrecision::F32)
                        .with_isa(isa);
                    exact.prefetch_head(cached_l.bytes());
                    let (got_l, got_norm_l) =
                        exact.distance_le_bytes_with_norm(&left_bytes).unwrap();
                    assert_eq!(got_l.to_bits(), want_l.to_bits());
                    assert_eq!(got_norm_l.to_bits(), norm_l.to_bits());
                    assert_eq!(
                        exact.distance_cached(&cached_l).unwrap().to_bits(),
                        want_l.to_bits(),
                        "{isa:?} {metric:?} dim={dimension}"
                    );
                    let (pl, pr) = exact.distance_pair_cached(&cached_l, &cached_r).unwrap();
                    assert_eq!(
                        pl.to_bits(),
                        want_l.to_bits(),
                        "pair left {isa:?} {metric:?} dim={dimension}"
                    );
                    assert_eq!(
                        pr.to_bits(),
                        want_r.to_bits(),
                        "pair right {isa:?} {metric:?} dim={dimension}"
                    );
                }

                // F16 exact rerank matches widened-f32 oracle bit-for-bit across all paths.
                let left_f16: Vec<u16> = left_vec
                    .iter()
                    .map(|&v| crate::storage::values::wire::f32_to_canonical_f16_bits(v).unwrap())
                    .collect();
                let right_f16: Vec<u16> = right_vec
                    .iter()
                    .map(|&v| crate::storage::values::wire::f32_to_canonical_f16_bits(v).unwrap())
                    .collect();
                let left_f16_bytes: Arc<[u8]> =
                    left_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
                let right_f16_bytes: Arc<[u8]> =
                    right_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
                let left_widened: Vec<f32> = left_f16
                    .iter()
                    .map(|&b| f16_bits_to_f32_finite(b))
                    .collect();
                let right_widened: Vec<f32> = right_f16
                    .iter()
                    .map(|&b| f16_bits_to_f32_finite(b))
                    .collect();
                let (want16_l, norm16_l) = reference
                    .distance_validated_with_norm_portable(&left_widened)
                    .unwrap();
                let (want16_r, norm16_r) = reference
                    .distance_validated_with_norm_portable(&right_widened)
                    .unwrap();
                let mut unaligned16 = Vec::with_capacity(left_f16_bytes.len() + 1);
                unaligned16.push(0xAA);
                unaligned16.extend_from_slice(&left_f16_bytes);
                let cached16_l = CachedRecord::new(Arc::clone(&left_f16_bytes), norm16_l);
                let cached16_r = CachedRecord::new(Arc::clone(&right_f16_bytes), norm16_r);

                for isa in WideIsa::supported() {
                    let exact16 = kernel
                        .exact_query_from_validated(&query, q_norm, VectorPrecision::F16)
                        .with_isa(isa);
                    exact16.prefetch_head(cached16_l.bytes());
                    let (got_l, got_norm_l) = exact16
                        .distance_le_bytes_with_norm(&left_f16_bytes)
                        .unwrap();
                    assert_eq!(
                        got_l.to_bits(),
                        want16_l.to_bits(),
                        "f16 {isa:?} {metric:?} dim={dimension}"
                    );
                    assert_eq!(got_norm_l.to_bits(), norm16_l.to_bits());
                    assert_eq!(
                        exact16
                            .distance_le_bytes(&unaligned16[1..])
                            .unwrap()
                            .to_bits(),
                        want16_l.to_bits(),
                        "f16 unaligned {isa:?} {metric:?} dim={dimension}"
                    );
                    assert_eq!(
                        exact16.distance_cached(&cached16_l).unwrap().to_bits(),
                        want16_l.to_bits(),
                        "f16 cached {isa:?} {metric:?} dim={dimension}"
                    );
                    let (pl, pr) = exact16
                        .distance_pair_cached(&cached16_l, &cached16_r)
                        .unwrap();
                    assert_eq!(pl.to_bits(), want16_l.to_bits(), "f16 pair left {isa:?}");
                    assert_eq!(pr.to_bits(), want16_r.to_bits(), "f16 pair right {isa:?}");
                }
            }
        }

        // Wrong vector length and invalid cached Cosine norms fail closed as Corruption.
        let cos = MetricKernel::new(4, Metric::Cosine).unwrap();
        let query = [1.0_f32, 2.0, 3.0, 4.0];
        let q_norm = cos.norm_validated(&query);
        let unit_f32: Arc<[u8]> = [1.0_f32, 0.0, 0.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let short_f32: Arc<[u8]> = [1.0_f32, 0.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let zero_f32: Arc<[u8]> = [0.0_f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let good = CachedRecord::new(Arc::clone(&unit_f32), 1.0);
        let short = CachedRecord::new(short_f32, 1.0);
        let zero = CachedRecord::new(zero_f32, 0.0);
        let bogus_zero_norm = CachedRecord::new(Arc::clone(&unit_f32), 0.0);
        let bogus_nan_norm = CachedRecord::new(unit_f32, f64::NAN);
        for isa in WideIsa::supported() {
            let exact = cos
                .exact_query_from_validated(&query, q_norm, VectorPrecision::F32)
                .with_isa(isa);
            assert_eq!(
                exact
                    .distance_le_bytes_with_norm(short.bytes())
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
            for bad in [&short, &zero, &bogus_zero_norm, &bogus_nan_norm] {
                assert_eq!(
                    exact.distance_cached(bad).unwrap_err().kind(),
                    ErrorKind::Corruption
                );
                assert_eq!(
                    exact.distance_pair_cached(&good, bad).unwrap_err().kind(),
                    ErrorKind::Corruption
                );
                assert_eq!(
                    exact.distance_pair_cached(bad, &good).unwrap_err().kind(),
                    ErrorKind::Corruption
                );
            }
        }
        // F16 noncanonical bytes (`-0.0`, `±Inf`, `NaN`) and truncation fail closed.
        for bad_bits in [0x8000_u16, 0x7c00, 0xfc00, 0x7c01, 0xffff] {
            let mut raw = [0_u8; 8];
            raw[2..4].copy_from_slice(&bad_bits.to_le_bytes());
            for isa in WideIsa::supported() {
                let exact16 = cos
                    .exact_query_from_validated(&query, q_norm, VectorPrecision::F16)
                    .with_isa(isa);
                assert_eq!(
                    exact16.distance_le_bytes(&raw).unwrap_err().kind(),
                    ErrorKind::Corruption
                );
                assert_eq!(
                    exact16.distance_le_bytes(&raw[..6]).unwrap_err().kind(),
                    ErrorKind::Corruption
                );
            }
        }
    }
}
