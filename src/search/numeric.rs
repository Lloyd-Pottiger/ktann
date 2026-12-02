//! Search vector validation, distance, and rotation semantics.
//!
//! The persistent format uses scalar IEEE-754 operations and a fixed seeded
//! rotation. These steps are persistent protocol: changing their order,
//! precision, constants, or random-word consumption would change stored
//! RaBitQ codes even if the resulting vectors remained mathematically close.

use std::cmp::Ordering;
use std::mem::size_of;

use crate::api::{Error, ErrorKind, MAX_DIMENSION, Metric, Result};
use crate::storage::values::PartitionCentroid;

/// Givens rotations make exactly three independent pairing passes.
const ROTATION_ROUNDS: usize = 3;
// Compact u16 pair indices require every dimension index to fit in u16.
const _: () = assert!(MAX_DIMENSION <= u16::MAX as usize);
/// The format-fixed nearest f32 representation of `1 / sqrt(2)`.
const ROTATION_COEFFICIENT: f32 = f32::from_bits(0x3f35_04f3);
/// One ChaCha block contains sixteen little-endian 32-bit output words.
const CHACHA_WORDS_PER_BLOCK: usize = 16;
/// The standard ChaCha "expand 32-byte k" state prefix.
const CHACHA_CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
/// Maximum finite component magnitude allowed for fixed-order `f32` bulk
/// distance kernels. Together with `MAX_DIMENSION = 16,384`, worst-case L2
/// sums stay bounded by `4 * (1e16)^2 * 16,384 ~= 6.6e36 << f32::MAX`.
const F32_KERNEL_MAX_ABS: f32 = 1.0e16_f32;
/// Minimum nonzero finite magnitude allowed for `f32` bulk distance kernels so
/// tiny vectors do not silently collapse to zero under squaring.
const F32_KERNEL_MIN_NONZERO_ABS: f32 = 1.0e-15_f32;
/// Maximum worst-case L2 sum (`4 * max_abs^2 * dim`) permitted in `f32`.
const F32_KERNEL_MAX_SUM_BOUND: f64 = 1.0e37;

/// An exact distance and its deterministic ranking key.
///
/// L2 orders candidates by squared distance to avoid an unnecessary square
/// root in comparisons, but exposes Euclidean distance to the caller. The
/// other metrics use the same value for both fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExactDistance {
    ranking: f64,
    distance: f64,
}

impl ExactDistance {
    /// Returns the value used to order exact candidates.
    pub(crate) const fn ranking(self) -> f64 {
        self.ranking
    }

    /// Returns the caller-visible exact distance.
    pub(crate) const fn distance(self) -> f64 {
        self.distance
    }
}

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
    pub(crate) fn leaf_dispersion(self, mean: &[f32]) -> f64 {
        if self.is_cosine() {
            (1.0 - mean.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>())
                .clamp(0.0, 1.0)
                .sqrt()
        } else {
            0.0
        }
    }

    /// Query-only leaf preference, not a distance bound for pruning or reranking.
    /// The fixed cosine weight penalizes diffuse leaves; build and write distances stay geometric.
    pub(crate) fn leaf_routing_score(
        self,
        distance: f64,
        child: &crate::storage::values::ChildEntry,
    ) -> f64 {
        if self.is_cosine() && child.model().dispersion() > 0.0 {
            distance + 0.1 * child.model().dispersion()
        } else {
            distance
        }
    }

    /// Returns whether this kernel uses cosine routing semantics.
    pub(crate) const fn is_cosine(self) -> bool {
        matches!(self.metric, Metric::Cosine)
    }

    /// Validates a caller's routing-space vector without normalization or scoring.
    ///
    /// Wrong dimensions and nonfinite components are `InvalidArgument`;
    /// zero vectors and unnormalized inner-product magnitudes are valid.
    pub(crate) fn validate_routing(self, vector: &[f32]) -> Result<()> {
        validate_vector(vector, self.dimension, VectorSource::Caller)
    }

    /// Computes the deterministic routing distance from a preprocessed routing
    /// vector to a persistent routing centroid; smaller is nearer.
    pub(crate) fn routing_distance(self, routing: &[f32], centroid: &[f32]) -> Result<f64> {
        validate_vector(routing, self.dimension, VectorSource::Caller)?;
        validate_vector(centroid, self.dimension, VectorSource::Persistent)?;

        Ok(self.routing_distances_validated([routing], centroid)[0])
    }

    /// Scores independent persistent centroids against one query, preserving
    /// the routing kernel's accumulation order and exact bits.
    pub(crate) fn routing_centroid_distances<const N: usize>(
        self,
        routing: &[f32],
        centroids: [&[f32]; N],
    ) -> Result<[f64; N]> {
        validate_vector(routing, self.dimension, VectorSource::Caller)?;
        for centroid in centroids {
            validate_vector(centroid, self.dimension, VectorSource::Persistent)?;
        }
        // Squared L2 and negative dot products are symmetric, including their
        // scalar IEEE-754 results; validation still follows input ownership.
        Ok(self.routing_distances_validated(centroids, routing))
    }

    /// Scores finite vectors of this kernel's dimension without revalidating
    /// each component for every distance. Callers must establish those input
    /// invariants through preprocessing, persistent decoding, or validation.
    ///
    /// Eight independent chains shorten the dependency path for one distance.
    /// Scalar and batched callers share the same reduction, including signed
    /// zero; the caller-visible exact-rerank kernel remains separate.
    pub(crate) fn routing_distances_validated<const N: usize>(
        self,
        routings: [&[f32]; N],
        centroid: &[f32],
    ) -> [f64; N] {
        distances_validated(self.metric, routings, centroid)
    }

    /// Computes the deterministic clustering/placement distance from a
    /// preprocessed routing vector to a persistent centroid; smaller is nearer.
    pub(crate) fn placement_distance(self, routing: &[f32], centroid: &[f32]) -> Result<f64> {
        validate_vector(routing, self.dimension, VectorSource::Caller)?;
        validate_vector(centroid, self.dimension, VectorSource::Persistent)?;
        Ok(self.placement_distances_validated([routing], centroid)[0])
    }

    /// Computes independent clustering/placement distances against one shared centroid.
    pub(crate) fn placement_distances<const N: usize>(
        self,
        routings: [&[f32]; N],
        centroid: &[f32],
    ) -> Result<[f64; N]> {
        for routing in routings {
            validate_vector(routing, self.dimension, VectorSource::Caller)?;
        }
        validate_vector(centroid, self.dimension, VectorSource::Persistent)?;
        Ok(self.placement_distances_validated(routings, centroid))
    }

    /// Scores independent persistent centroids against one routing vector under
    /// [`Self::clustering_metric`].
    pub(crate) fn placement_centroid_distances<const N: usize>(
        self,
        routing: &[f32],
        centroids: [&[f32]; N],
    ) -> Result<[f64; N]> {
        validate_vector(routing, self.dimension, VectorSource::Caller)?;
        for centroid in centroids {
            validate_vector(centroid, self.dimension, VectorSource::Persistent)?;
        }
        Ok(self.placement_distances_validated(centroids, routing))
    }

    /// Scores validated finite vectors under [`Self::clustering_metric`] using
    /// the same fixed eight-chain `f64` reduction as [`Self::routing_distances_validated`].
    pub(crate) fn placement_distances_validated<const N: usize>(
        self,
        routings: [&[f32]; N],
        centroid: &[f32],
    ) -> [f64; N] {
        distances_validated(self.clustering_metric(), routings, centroid)
    }

    /// Computes the deterministic `f64` Euclidean norm of a validated finite vector.
    ///
    /// Because every component is a finite `f32` and `dimension <= MAX_DIMENSION`,
    /// the squared sum stays below `2e81 << f64::MAX` and cannot overflow.
    pub(crate) fn norm_validated(self, vector: &[f32]) -> f64 {
        debug_assert_eq!(vector.len(), self.dimension);
        let mut sums = [0.0_f64; 8];
        let (blocks, tail) = vector.as_chunks::<8>();
        for block in blocks {
            for offset in 0..8 {
                let value = f64::from(block[offset]);
                sums[offset] += value * value;
            }
        }
        for (offset, &value) in tail.iter().enumerate() {
            let value = f64::from(value);
            sums[offset] += value * value;
        }
        reduce_f64_8(sums).sqrt()
    }

    /// Validates one caller query and prepares its invariant exact-score data.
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

/// The scalar vector kernel for one Logical Index.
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

    /// Dispersion of unit vectors from their unnormalized mean, before centroid normalization.
    pub(crate) fn leaf_dispersion(&self, mean: &[f32]) -> f64 {
        self.metric.leaf_dispersion(mean)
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
            self.leaf_dispersion(&center)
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
        let norm = vector_norm(centroid, VectorSource::Persistent)?;
        if norm == 0.0 {
            return Ok(centroid.to_vec().into_boxed_slice());
        }
        let mut normalized = allocate_vec(dimension)?;
        push_normalized(&mut normalized, centroid, norm, VectorSource::Persistent)?;
        Ok(normalized.into_boxed_slice())
    }

    /// Validates, metric-preprocesses, and rotates a caller vector into caller-reused `out`.
    ///
    /// Cosine is normalized with scalar f64 accumulation before conversion
    /// back to f32. L2 and inner product retain their original scale. Rotation
    /// then uses only format-fixed f32 steps because these bytes feed the
    /// persistent RaBitQ codec.
    pub(crate) fn preprocess_into(&self, vector: &[f32], out: &mut [f32]) -> Result<()> {
        let dimension = self.dimension();
        validate_vector(vector, dimension, VectorSource::Caller)?;
        if out.len() != dimension {
            return Err(vector_error(VectorSource::Caller));
        }
        match self.metric() {
            Metric::Cosine => {
                let norm = vector_norm(vector, VectorSource::Caller)?;
                if norm == 0.0 {
                    return Err(vector_error(VectorSource::Caller));
                }
                for (dst, &component) in out.iter_mut().zip(vector) {
                    let normalized = (f64::from(component) / norm) as f32;
                    if !normalized.is_finite() {
                        return Err(vector_error(VectorSource::Caller));
                    }
                    *dst = normalized;
                }
            }
            Metric::L2 | Metric::InnerProduct => out.copy_from_slice(vector),
        }
        self.rotation.apply_in_place(out, VectorSource::Caller)
    }

    /// Validates, metric-preprocesses, and rotates a caller vector.
    pub(crate) fn preprocess(&self, vector: &[f32]) -> Result<Box<[f32]>> {
        let mut processed = vec![0.0_f32; self.dimension()];
        self.preprocess_into(vector, &mut processed)?;
        Ok(processed.into_boxed_slice())
    }

    /// Computes the deterministic routing distance from a preprocessed routing
    /// vector to a persistent routing centroid; smaller is nearer.
    #[cfg(test)]
    pub(crate) fn routing_distance(&self, routing: &[f32], centroid: &[f32]) -> Result<f64> {
        self.metric.routing_distance(routing, centroid)
    }

    /// Scores independent persistent centroids against one query, preserving
    /// the routing kernel's accumulation order and exact bits.
    #[cfg(test)]
    pub(crate) fn routing_centroid_distances<const N: usize>(
        &self,
        routing: &[f32],
        centroids: [&[f32]; N],
    ) -> Result<[f64; N]> {
        self.metric.routing_centroid_distances(routing, centroids)
    }

    /// Scores finite vectors of this kernel's dimension without revalidating
    /// each component for every distance.
    #[cfg(test)]
    pub(crate) fn routing_distances_validated<const N: usize>(
        &self,
        routings: [&[f32]; N],
        centroid: &[f32],
    ) -> [f64; N] {
        self.metric.routing_distances_validated(routings, centroid)
    }

    /// Computes the deterministic clustering/placement distance from a
    /// preprocessed routing vector to a persistent centroid; smaller is nearer.
    pub(crate) fn placement_distance(&self, routing: &[f32], centroid: &[f32]) -> Result<f64> {
        self.metric.placement_distance(routing, centroid)
    }

    /// Computes independent clustering/placement distances against one shared centroid.
    pub(crate) fn placement_distances<const N: usize>(
        &self,
        routings: [&[f32]; N],
        centroid: &[f32],
    ) -> Result<[f64; N]> {
        self.metric.placement_distances(routings, centroid)
    }

    /// Scores independent persistent centroids against one routing vector under
    /// [`Self::clustering_metric`].
    pub(crate) fn placement_centroid_distances<const N: usize>(
        &self,
        routing: &[f32],
        centroids: [&[f32]; N],
    ) -> Result<[f64; N]> {
        self.metric.placement_centroid_distances(routing, centroids)
    }

    /// Scores validated finite vectors under [`Self::clustering_metric`] using
    /// the same fixed eight-chain `f64` reduction as [`Self::routing_distances_validated`].
    pub(crate) fn placement_distances_validated<const N: usize>(
        &self,
        routings: [&[f32]; N],
        centroid: &[f32],
    ) -> [f64; N] {
        self.metric
            .placement_distances_validated(routings, centroid)
    }

    /// Computes the deterministic `f64` Euclidean norm of a validated finite vector.
    #[cfg(test)]
    pub(crate) fn norm_validated(&self, vector: &[f32]) -> f64 {
        self.metric.norm_validated(vector)
    }

    /// Validates one caller query and prepares its invariant exact-score data.
    #[cfg(test)]
    pub(crate) fn prepare_exact_query<'a>(&self, query: &'a [f32]) -> Result<ExactQuery<'a>> {
        self.metric.prepare_exact_query(query)
    }

    /// Returns whether two finite matrices with maximum component magnitudes
    /// `max_abs_a` and `max_abs_b` can safely use fixed-order `f32` bulk kernels.
    pub(crate) fn safe_for_f32_pair(&self, max_abs_a: f32, max_abs_b: f32) -> bool {
        let dim = self.dimension();
        safe_for_f32(max_abs_a, dim) && safe_for_f32(max_abs_b, dim)
    }

    /// Scores one validated clustering/placement pair in fixed eight-chain non-FMA `f32` order.
    ///
    /// Uses [`Self::clustering_metric`]. Callers must verify [`Self::safe_for_f32_pair`]
    /// first and fall back to [`Self::placement_distances_validated`] when inputs exceed
    /// safe `f32` range.
    #[inline]
    pub(crate) fn placement_distance_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        dist_1x1_f32(self.clustering_metric(), a, b)
    }

    /// Scores one row against two columns in fixed eight-chain non-FMA `f32` order
    /// under [`Self::clustering_metric`].
    #[inline]
    pub(crate) fn placement_distances_1x2_f32(&self, a: &[f32], b: [&[f32]; 2]) -> [f32; 2] {
        dist_1x2_f32(self.clustering_metric(), a, b)
    }

    /// Scores four rows against one column in fixed eight-chain non-FMA `f32` order
    /// under [`Self::clustering_metric`].
    #[inline]
    pub(crate) fn placement_distances_4x1_f32(&self, a: [&[f32]; 4], b: &[f32]) -> [f32; 4] {
        dist_4x1_f32(self.clustering_metric(), a, b)
    }

    /// Scores a `4x2` tile in fixed eight-chain non-FMA `f32` order under
    /// [`Self::clustering_metric`], bit-identical per cell to
    /// [`Self::placement_distance_f32`] across x86 and ARM ISAs.
    #[inline]
    pub(crate) fn placement_distances_4x2_f32(
        &self,
        a: [&[f32]; 4],
        b: [&[f32]; 2],
    ) -> [[f32; 2]; 4] {
        dist_4x2_f32(self.clustering_metric(), a, b)
    }

    /// Finds the nearest flat center index for one vector under [`Self::clustering_metric`],
    /// breaking ties by lowest index.
    pub(crate) fn nearest_center_flat(&self, vec: &[f32], centers: &[f32], use_f32: bool) -> usize {
        let dim = self.dimension();
        let k = centers.len() / dim;
        if k <= 1 {
            return 0;
        }
        let metric = self.clustering_metric();
        if use_f32 {
            let mut best_d = f32::INFINITY;
            let mut best_idx = 0_usize;
            let mut c = 0_usize;
            while c + 1 < k {
                let d = dist_1x2_f32(
                    metric,
                    vec,
                    [
                        &centers[c * dim..(c + 1) * dim],
                        &centers[(c + 1) * dim..(c + 2) * dim],
                    ],
                );
                if d[0] < best_d {
                    best_d = d[0];
                    best_idx = c;
                }
                if d[1] < best_d {
                    best_d = d[1];
                    best_idx = c + 1;
                }
                c += 2;
            }
            if c < k {
                let d = dist_1x1_f32(metric, vec, &centers[c * dim..(c + 1) * dim]);
                if d < best_d {
                    best_idx = c;
                }
            }
            best_idx
        } else {
            let mut best_d = f64::INFINITY;
            let mut best_idx = 0_usize;
            for c in 0..k {
                let d =
                    self.placement_distances_validated([&centers[c * dim..(c + 1) * dim]], vec)[0];
                if compare_finite(d, best_d).is_lt() {
                    best_d = d;
                    best_idx = c;
                }
            }
            best_idx
        }
    }

    /// Finds the nearest flat center index for four arbitrary row slices in one `4x2` pass
    /// under [`Self::clustering_metric`].
    pub(crate) fn nearest_centers_rows_4(
        &self,
        vecs: [&[f32]; 4],
        centers: &[f32],
        use_f32: bool,
    ) -> [usize; 4] {
        let dim = self.dimension();
        let k = centers.len() / dim;
        if k <= 1 {
            return [0; 4];
        }
        let metric = self.clustering_metric();
        if use_f32 {
            let mut best_d = [f32::INFINITY; 4];
            let mut best_idx = [0_usize; 4];
            let mut c = 0_usize;
            while c + 1 < k {
                let d = dist_4x2_f32(
                    metric,
                    vecs,
                    [
                        &centers[c * dim..(c + 1) * dim],
                        &centers[(c + 1) * dim..(c + 2) * dim],
                    ],
                );
                for lane in 0..4 {
                    if d[lane][0] < best_d[lane] {
                        best_d[lane] = d[lane][0];
                        best_idx[lane] = c;
                    }
                    if d[lane][1] < best_d[lane] {
                        best_d[lane] = d[lane][1];
                        best_idx[lane] = c + 1;
                    }
                }
                c += 2;
            }
            if c < k {
                let d = dist_4x1_f32(metric, vecs, &centers[c * dim..(c + 1) * dim]);
                for lane in 0..4 {
                    if d[lane] < best_d[lane] {
                        best_d[lane] = d[lane];
                        best_idx[lane] = c;
                    }
                }
            }
            best_idx
        } else {
            let mut best_d = [f64::INFINITY; 4];
            let mut best_idx = [0_usize; 4];
            for c in 0..k {
                let d = self.placement_distances_validated(vecs, &centers[c * dim..(c + 1) * dim]);
                for lane in 0..4 {
                    if compare_finite(d[lane], best_d[lane]).is_lt() {
                        best_d[lane] = d[lane];
                        best_idx[lane] = c;
                    }
                }
            }
            best_idx
        }
    }

    /// Assigns every row in flat row-major `vecs` (`n * dim`) to its nearest center
    /// in flat `centers` (`k * dim`) under [`Self::clustering_metric`], breaking ties
    /// by lowest center index.
    pub(crate) fn nearest_centers_flat(
        &self,
        vecs: &[f32],
        centers: &[f32],
        use_f32: bool,
        out_labels: &mut [usize],
    ) {
        let dim = self.dimension();
        let n = out_labels.len();
        let k = centers.len() / dim;
        debug_assert_eq!(vecs.len(), n * dim);
        debug_assert_eq!(centers.len(), k * dim);
        if n == 0 || k == 0 {
            return;
        }
        if k == 1 {
            out_labels.fill(0);
            return;
        }
        if !use_f32 {
            let mut r = 0_usize;
            while r + 4 <= n {
                let rows = [
                    &vecs[r * dim..(r + 1) * dim],
                    &vecs[(r + 1) * dim..(r + 2) * dim],
                    &vecs[(r + 2) * dim..(r + 3) * dim],
                    &vecs[(r + 3) * dim..(r + 4) * dim],
                ];
                let labels = self.nearest_centers_rows_4(rows, centers, false);
                out_labels[r..r + 4].copy_from_slice(&labels);
                r += 4;
            }
            while r < n {
                out_labels[r] =
                    self.nearest_center_flat(&vecs[r * dim..(r + 1) * dim], centers, false);
                r += 1;
            }
            return;
        }

        const ROW_TILE: usize = 32;
        const COL_TILE: usize = 32;
        let metric = self.clustering_metric();
        for r_start in (0..n).step_by(ROW_TILE) {
            let r_end = (r_start + ROW_TILE).min(n);
            let strip = r_end - r_start;
            let mut best_d = [f32::INFINITY; ROW_TILE];
            let mut best_idx = [0_usize; ROW_TILE];

            for c_start in (0..k).step_by(COL_TILE) {
                let c_end = (c_start + COL_TILE).min(k);
                let mut local_r = 0_usize;
                while local_r + 4 <= strip {
                    let g0 = r_start + local_r;
                    let rows = [
                        &vecs[g0 * dim..(g0 + 1) * dim],
                        &vecs[(g0 + 1) * dim..(g0 + 2) * dim],
                        &vecs[(g0 + 2) * dim..(g0 + 3) * dim],
                        &vecs[(g0 + 3) * dim..(g0 + 4) * dim],
                    ];
                    let mut c = c_start;
                    while c + 1 < c_end {
                        let d = dist_4x2_f32(
                            metric,
                            rows,
                            [
                                &centers[c * dim..(c + 1) * dim],
                                &centers[(c + 1) * dim..(c + 2) * dim],
                            ],
                        );
                        for (lane, &[d0, d1]) in d.iter().enumerate() {
                            let idx = local_r + lane;
                            if d0 < best_d[idx] {
                                best_d[idx] = d0;
                                best_idx[idx] = c;
                            }
                            if d1 < best_d[idx] {
                                best_d[idx] = d1;
                                best_idx[idx] = c + 1;
                            }
                        }
                        c += 2;
                    }
                    if c < c_end {
                        let d = dist_4x1_f32(metric, rows, &centers[c * dim..(c + 1) * dim]);
                        for (lane, &dist) in d.iter().enumerate() {
                            let idx = local_r + lane;
                            if dist < best_d[idx] {
                                best_d[idx] = dist;
                                best_idx[idx] = c;
                            }
                        }
                    }
                    local_r += 4;
                }
                while local_r < strip {
                    let row = &vecs[(r_start + local_r) * dim..(r_start + local_r + 1) * dim];
                    let mut c = c_start;
                    while c + 1 < c_end {
                        let d = dist_1x2_f32(
                            metric,
                            row,
                            [
                                &centers[c * dim..(c + 1) * dim],
                                &centers[(c + 1) * dim..(c + 2) * dim],
                            ],
                        );
                        if d[0] < best_d[local_r] {
                            best_d[local_r] = d[0];
                            best_idx[local_r] = c;
                        }
                        if d[1] < best_d[local_r] {
                            best_d[local_r] = d[1];
                            best_idx[local_r] = c + 1;
                        }
                        c += 2;
                    }
                    if c < c_end {
                        let d = dist_1x1_f32(metric, row, &centers[c * dim..(c + 1) * dim]);
                        if d < best_d[local_r] {
                            best_d[local_r] = d;
                            best_idx[local_r] = c;
                        }
                    }
                    local_r += 1;
                }
            }
            out_labels[r_start..r_end].copy_from_slice(&best_idx[..strip]);
        }
    }

    /// Finds the top two nearest center indices for each row in flat `vecs` (`n * dim`)
    /// under [`Self::clustering_metric`], breaking ties by lowest center index. Unused
    /// second slots hold `usize::MAX`.
    pub(crate) fn top2_centers_flat(
        &self,
        vecs: &[f32],
        centers: &[f32],
        use_f32: bool,
        out_top2: &mut [[usize; 2]],
    ) {
        let dim = self.dimension();
        let n = out_top2.len();
        let k = centers.len() / dim;
        debug_assert_eq!(vecs.len(), n * dim);
        debug_assert_eq!(centers.len(), k * dim);
        if n == 0 {
            return;
        }
        if k == 0 {
            out_top2.fill([usize::MAX, usize::MAX]);
            return;
        }
        if k == 1 {
            out_top2.fill([0, usize::MAX]);
            return;
        }
        if !use_f32 {
            for (r, slot) in out_top2.iter_mut().enumerate() {
                let row = &vecs[r * dim..(r + 1) * dim];
                let mut best1 = (f64::INFINITY, usize::MAX);
                let mut best2 = (f64::INFINITY, usize::MAX);
                for c in 0..k {
                    let d = self
                        .placement_distances_validated([&centers[c * dim..(c + 1) * dim]], row)[0];
                    if compare_finite(d, best1.0).is_lt() {
                        best2 = best1;
                        best1 = (d, c);
                    } else if compare_finite(d, best2.0).is_lt() {
                        best2 = (d, c);
                    }
                }
                *slot = [best1.1, best2.1];
            }
            return;
        }

        const ROW_TILE: usize = 32;
        const COL_TILE: usize = 32;
        let metric = self.clustering_metric();

        for r_start in (0..n).step_by(ROW_TILE) {
            let r_end = (r_start + ROW_TILE).min(n);
            let strip = r_end - r_start;
            let mut b1d = [f32::INFINITY; ROW_TILE];
            let mut b1i = [usize::MAX; ROW_TILE];
            let mut b2d = [f32::INFINITY; ROW_TILE];
            let mut b2i = [usize::MAX; ROW_TILE];

            for c_start in (0..k).step_by(COL_TILE) {
                let c_end = (c_start + COL_TILE).min(k);
                let mut local_r = 0_usize;
                while local_r + 4 <= strip {
                    let g0 = r_start + local_r;
                    let rows = [
                        &vecs[g0 * dim..(g0 + 1) * dim],
                        &vecs[(g0 + 1) * dim..(g0 + 2) * dim],
                        &vecs[(g0 + 2) * dim..(g0 + 3) * dim],
                        &vecs[(g0 + 3) * dim..(g0 + 4) * dim],
                    ];
                    let mut c = c_start;
                    while c + 1 < c_end {
                        let d = dist_4x2_f32(
                            metric,
                            rows,
                            [
                                &centers[c * dim..(c + 1) * dim],
                                &centers[(c + 1) * dim..(c + 2) * dim],
                            ],
                        );
                        for (lane, &[d0, d1]) in d.iter().enumerate() {
                            let idx = local_r + lane;
                            push_top2_f32(
                                d0,
                                c,
                                &mut b1d[idx],
                                &mut b1i[idx],
                                &mut b2d[idx],
                                &mut b2i[idx],
                            );
                            push_top2_f32(
                                d1,
                                c + 1,
                                &mut b1d[idx],
                                &mut b1i[idx],
                                &mut b2d[idx],
                                &mut b2i[idx],
                            );
                        }
                        c += 2;
                    }
                    if c < c_end {
                        let d = dist_4x1_f32(metric, rows, &centers[c * dim..(c + 1) * dim]);
                        for (lane, &dist) in d.iter().enumerate() {
                            let idx = local_r + lane;
                            push_top2_f32(
                                dist,
                                c,
                                &mut b1d[idx],
                                &mut b1i[idx],
                                &mut b2d[idx],
                                &mut b2i[idx],
                            );
                        }
                    }
                    local_r += 4;
                }
                while local_r < strip {
                    let row = &vecs[(r_start + local_r) * dim..(r_start + local_r + 1) * dim];
                    let mut c = c_start;
                    while c + 1 < c_end {
                        let d = dist_1x2_f32(
                            metric,
                            row,
                            [
                                &centers[c * dim..(c + 1) * dim],
                                &centers[(c + 1) * dim..(c + 2) * dim],
                            ],
                        );
                        push_top2_f32(
                            d[0],
                            c,
                            &mut b1d[local_r],
                            &mut b1i[local_r],
                            &mut b2d[local_r],
                            &mut b2i[local_r],
                        );
                        push_top2_f32(
                            d[1],
                            c + 1,
                            &mut b1d[local_r],
                            &mut b1i[local_r],
                            &mut b2d[local_r],
                            &mut b2i[local_r],
                        );
                        c += 2;
                    }
                    if c < c_end {
                        let d = dist_1x1_f32(metric, row, &centers[c * dim..(c + 1) * dim]);
                        push_top2_f32(
                            d,
                            c,
                            &mut b1d[local_r],
                            &mut b1i[local_r],
                            &mut b2d[local_r],
                            &mut b2i[local_r],
                        );
                    }
                    local_r += 1;
                }
            }
            for local_r in 0..strip {
                out_top2[r_start + local_r] = [b1i[local_r], b2i[local_r]];
            }
        }
    }

    /// Finds the nearest center index among the union of two candidate index lists
    /// under [`Self::clustering_metric`], breaking exact distance ties by lowest center index.
    pub(crate) fn nearest_center_from_two_lists(
        &self,
        vec: &[f32],
        centers: &[f32],
        list0: &[u32],
        list1: &[u32],
        use_f32: bool,
    ) -> u32 {
        let dim = self.dimension();
        let metric = self.clustering_metric();
        if use_f32 {
            let mut best_d = f32::INFINITY;
            let mut best_idx = u32::MAX;
            let mut consider = |d: f32, idx: u32| {
                if d < best_d || (d == best_d && idx < best_idx) {
                    best_d = d;
                    best_idx = idx;
                }
            };
            for list in [list0, list1] {
                let (pairs, tail) = list.as_chunks::<2>();
                for &[i0, i1] in pairs {
                    let c0 = &centers[i0 as usize * dim..(i0 as usize + 1) * dim];
                    let c1 = &centers[i1 as usize * dim..(i1 as usize + 1) * dim];
                    let d = dist_1x2_f32(metric, vec, [c0, c1]);
                    consider(d[0], i0);
                    consider(d[1], i1);
                }
                for &i0 in tail {
                    let c0 = &centers[i0 as usize * dim..(i0 as usize + 1) * dim];
                    consider(dist_1x1_f32(metric, vec, c0), i0);
                }
            }
            if best_idx == u32::MAX { 0 } else { best_idx }
        } else {
            let mut best_d = f64::INFINITY;
            let mut best_idx = u32::MAX;
            let mut consider = |d: f64, idx: u32| {
                let ord = compare_finite(d, best_d);
                if ord.is_lt() || (ord.is_eq() && idx < best_idx) {
                    best_d = d;
                    best_idx = idx;
                }
            };
            for list in [list0, list1] {
                for &i0 in list {
                    let c0 = &centers[i0 as usize * dim..(i0 as usize + 1) * dim];
                    consider(self.placement_distances_validated([c0], vec)[0], i0);
                }
            }
            if best_idx == u32::MAX { 0 } else { best_idx }
        }
    }

    /// Computes clustering/placement distances from every row in flat `vecs` (`n * dim`)
    /// to one `center` under [`Self::clustering_metric`].
    pub(crate) fn distances_to_center_flat(
        &self,
        vecs: &[f32],
        center: &[f32],
        use_f32: bool,
        out_dists: &mut [f64],
    ) {
        let dim = self.dimension();
        let n = out_dists.len();
        debug_assert_eq!(vecs.len(), n * dim);
        let metric = self.clustering_metric();
        let mut r = 0_usize;
        if use_f32 {
            while r + 4 <= n {
                let rows = [
                    &vecs[r * dim..(r + 1) * dim],
                    &vecs[(r + 1) * dim..(r + 2) * dim],
                    &vecs[(r + 2) * dim..(r + 3) * dim],
                    &vecs[(r + 3) * dim..(r + 4) * dim],
                ];
                let d = dist_4x1_f32(metric, rows, center);
                for lane in 0..4 {
                    out_dists[r + lane] = f64::from(d[lane]);
                }
                r += 4;
            }
            while r < n {
                out_dists[r] =
                    f64::from(dist_1x1_f32(metric, &vecs[r * dim..(r + 1) * dim], center));
                r += 1;
            }
        } else {
            while r + 4 <= n {
                let rows = [
                    &vecs[r * dim..(r + 1) * dim],
                    &vecs[(r + 1) * dim..(r + 2) * dim],
                    &vecs[(r + 2) * dim..(r + 3) * dim],
                    &vecs[(r + 3) * dim..(r + 4) * dim],
                ];
                let d = self.placement_distances_validated(rows, center);
                out_dists[r..r + 4].copy_from_slice(&d);
                r += 4;
            }
            while r < n {
                out_dists[r] =
                    self.placement_distances_validated([&vecs[r * dim..(r + 1) * dim]], center)[0];
                r += 1;
            }
        }
    }
}

#[inline(always)]
fn reduce_f64_8(sums: [f64; 8]) -> f64 {
    ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]))
}

/// Scores validated finite vectors under `metric` with the fixed eight-chain `f64` reduction.
fn distances_validated<const N: usize>(
    metric: Metric,
    routings: [&[f32]; N],
    centroid: &[f32],
) -> [f64; N] {
    // A short vector has no full block: interleave its direct sums instead
    // of paying an eight-way reduction per lane.
    if centroid.len() < 8 {
        let mut distances = [0.0; N];
        match metric {
            Metric::L2 => {
                for (dimension, &component) in centroid.iter().enumerate() {
                    let component = f64::from(component);
                    for lane in 0..N {
                        let difference = f64::from(routings[lane][dimension]) - component;
                        distances[lane] += difference * difference;
                    }
                }
            }
            Metric::Cosine | Metric::InnerProduct => {
                for (dimension, &component) in centroid.iter().enumerate() {
                    let component = f64::from(component);
                    for lane in 0..N {
                        distances[lane] += f64::from(routings[lane][dimension]) * component;
                    }
                }
                for distance in &mut distances {
                    *distance = -*distance;
                }
            }
        }
        return distances;
    }

    let mut sums = [[0.0_f64; 8]; N];
    let (centroid_blocks, centroid_tail) = centroid.as_chunks::<8>();
    let routing_parts = routings.map(|routing| routing.as_chunks::<8>());
    let mut blocks = centroid_blocks.len();
    let mut tail = centroid_tail.len();
    for &(rb, rt) in &routing_parts {
        blocks = blocks.min(rb.len());
        tail = tail.min(rt.len());
    }
    let centroid_blocks = &centroid_blocks[..blocks];
    let centroid_tail = &centroid_tail[..tail];
    let routing_blocks: [&[[f32; 8]]; N] =
        std::array::from_fn(|lane| &routing_parts[lane].0[..blocks]);
    let routing_tails: [&[f32]; N] = std::array::from_fn(|lane| &routing_parts[lane].1[..tail]);

    match metric {
        Metric::L2 => {
            for blk in 0..blocks {
                let c = &centroid_blocks[blk];
                let cf: [f64; 8] = std::array::from_fn(|offset| f64::from(c[offset]));
                for lane in 0..N {
                    let r = &routing_blocks[lane][blk];
                    let acc = &mut sums[lane];
                    for offset in 0..8 {
                        let difference = f64::from(r[offset]) - cf[offset];
                        acc[offset] += difference * difference;
                    }
                }
            }
            for offset in 0..tail {
                let cf = f64::from(centroid_tail[offset]);
                for lane in 0..N {
                    let difference = f64::from(routing_tails[lane][offset]) - cf;
                    sums[lane][offset] += difference * difference;
                }
            }
            std::array::from_fn(|lane| reduce_f64_8(sums[lane]))
        }
        Metric::Cosine | Metric::InnerProduct => {
            for blk in 0..blocks {
                let c = &centroid_blocks[blk];
                let cf: [f64; 8] = std::array::from_fn(|offset| f64::from(c[offset]));
                for lane in 0..N {
                    let r = &routing_blocks[lane][blk];
                    let acc = &mut sums[lane];
                    for offset in 0..8 {
                        acc[offset] += f64::from(r[offset]) * cf[offset];
                    }
                }
            }
            for offset in 0..tail {
                let cf = f64::from(centroid_tail[offset]);
                for lane in 0..N {
                    sums[lane][offset] += f64::from(routing_tails[lane][offset]) * cf;
                }
            }
            std::array::from_fn(|lane| -reduce_f64_8(sums[lane]))
        }
    }
}

/// A validated exact query reused across all candidates in one rerank operation.
///
/// Uses a fixed eight-chain `f64` reduction over original unrotated vectors,
/// fusing Cosine dot product and record norm accumulation into a single pass.
pub(crate) struct ExactQuery<'a> {
    components: &'a [f32],
    metric: Metric,
    norm: f64,
}

impl ExactQuery<'_> {
    /// Scores a finite record of the query dimension, established by persistent
    /// decoding in `ReadLogicalTxn::read_record_groups`. Cosine still rejects
    /// zero norms; exact distance arithmetic uses deterministic eight-chain f64.
    pub(crate) fn distance_validated(&self, record: &[f32]) -> Result<ExactDistance> {
        match self.metric {
            Metric::L2 => {
                let squared = squared_l2_8(self.components, record);
                finite_exact_distance(squared, squared.sqrt())
            }
            Metric::InnerProduct => {
                let distance = -dot_product_8(self.components, record);
                finite_exact_distance(distance, distance)
            }
            Metric::Cosine => {
                let (dot, record_norm_sq) = cosine_dot_and_norm_sq_8(self.components, record);
                let record_norm = record_norm_sq.sqrt();
                if !record_norm.is_finite() || record_norm == 0.0 {
                    return Err(vector_error(VectorSource::Persistent));
                }
                let distance = 1.0 - dot / (self.norm * record_norm);
                finite_exact_distance(distance, distance)
            }
        }
    }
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

    // Prove the simultaneous preprocessing vector and Fisher-Yates workspace
    // fit usize before any allocation. The format cap keeps the real bound
    // small, while checked arithmetic preserves the invariant on all targets.
    dimension
        .checked_mul(size_of::<f32>())
        .and_then(|bytes| bytes.checked_add(dimension.checked_mul(size_of::<u16>())?))
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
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

/// Allocates exact capacity for one bounded workspace, classifying allocation
/// failure as LimitExceeded.
fn allocate_vec<T>(capacity: usize) -> Result<Vec<T>> {
    let mut vector = Vec::new();
    vector
        .try_reserve_exact(capacity)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    Ok(vector)
}

/// Pushes each component divided by `norm`, converting back to f32 per
/// component. The scalar f64 division order is persistent format; a
/// non-finite result fails closed by `source`.
fn push_normalized(
    output: &mut Vec<f32>,
    vector: &[f32],
    norm: f64,
    source: VectorSource,
) -> Result<()> {
    for &component in vector {
        let normalized = (f64::from(component) / norm) as f32;
        if !normalized.is_finite() {
            return Err(vector_error(source));
        }
        output.push(normalized);
    }
    Ok(())
}

fn dot_product_8(left: &[f32], right: &[f32]) -> f64 {
    let mut sums = [0.0_f64; 8];
    let (lc, lt) = left.as_chunks::<8>();
    let (rc, rt) = right.as_chunks::<8>();
    let blocks = lc.len().min(rc.len());
    let tail = lt.len().min(rt.len());
    let (lc, rc) = (&lc[..blocks], &rc[..blocks]);
    let (lt, rt) = (&lt[..tail], &rt[..tail]);
    for blk in 0..blocks {
        let a = &lc[blk];
        let b = &rc[blk];
        for offset in 0..8 {
            sums[offset] += f64::from(a[offset]) * f64::from(b[offset]);
        }
    }
    for offset in 0..tail {
        sums[offset] += f64::from(lt[offset]) * f64::from(rt[offset]);
    }
    reduce_f64_8(sums)
}

fn squared_l2_8(left: &[f32], right: &[f32]) -> f64 {
    let mut sums = [0.0_f64; 8];
    let (lc, lt) = left.as_chunks::<8>();
    let (rc, rt) = right.as_chunks::<8>();
    let blocks = lc.len().min(rc.len());
    let tail = lt.len().min(rt.len());
    let (lc, rc) = (&lc[..blocks], &rc[..blocks]);
    let (lt, rt) = (&lt[..tail], &rt[..tail]);
    for blk in 0..blocks {
        let a = &lc[blk];
        let b = &rc[blk];
        for offset in 0..8 {
            let difference = f64::from(a[offset]) - f64::from(b[offset]);
            sums[offset] += difference * difference;
        }
    }
    for offset in 0..tail {
        let difference = f64::from(lt[offset]) - f64::from(rt[offset]);
        sums[offset] += difference * difference;
    }
    reduce_f64_8(sums)
}

fn cosine_dot_and_norm_sq_8(left: &[f32], right: &[f32]) -> (f64, f64) {
    let mut dot_sums = [0.0_f64; 8];
    let mut norm_sums = [0.0_f64; 8];
    let (lc, lt) = left.as_chunks::<8>();
    let (rc, rt) = right.as_chunks::<8>();
    let blocks = lc.len().min(rc.len());
    let tail = lt.len().min(rt.len());
    let (lc, rc) = (&lc[..blocks], &rc[..blocks]);
    let (lt, rt) = (&lt[..tail], &rt[..tail]);
    for blk in 0..blocks {
        let a = &lc[blk];
        let b = &rc[blk];
        for offset in 0..8 {
            let bv = f64::from(b[offset]);
            dot_sums[offset] += f64::from(a[offset]) * bv;
            norm_sums[offset] += bv * bv;
        }
    }
    for offset in 0..tail {
        let bv = f64::from(rt[offset]);
        dot_sums[offset] += f64::from(lt[offset]) * bv;
        norm_sums[offset] += bv * bv;
    }
    (reduce_f64_8(dot_sums), reduce_f64_8(norm_sums))
}

fn vector_norm(vector: &[f32], source: VectorSource) -> Result<f64> {
    // The order is part of the scalar-f64 protocol. Do not replace this with a
    // parallel reduction or f32/SIMD kernel without accounting for rounding.
    let mut squared = 0.0;
    for &component in vector {
        let component = f64::from(component);
        squared += component * component;
    }
    let norm = squared.sqrt();
    if !norm.is_finite() {
        return Err(vector_error(source));
    }
    Ok(norm)
}

fn finite_exact_distance(ranking: f64, distance: f64) -> Result<ExactDistance> {
    if !ranking.is_finite() || !distance.is_finite() {
        return Err(Error::invalid_argument());
    }
    Ok(ExactDistance { ranking, distance })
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

/// Orders two finite `f32` distances so `-0.0` and `+0.0` tie cleanly.
#[inline]
pub(crate) fn compare_finite_f32(left: f32, right: f32) -> Ordering {
    if left < right {
        Ordering::Less
    } else if left > right {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Returns the maximum absolute finite component in `slice`, or `f32::INFINITY`
/// if any component is non-finite.
///
/// Uses sign-cleared IEEE-754 `u32` magnitude ordering across eight lanes so
/// finite values, signed zero, infinities, and all NaN payloads are handled
/// branchlessly in pure safe Rust.
pub(crate) fn max_abs_finite(slice: &[f32]) -> f32 {
    let mut lanes = [0_u32; 8];
    let (chunks, tail) = slice.as_chunks::<8>();
    for chunk in chunks {
        for (lane, &x) in lanes.iter_mut().zip(chunk) {
            let mag = x.to_bits() & 0x7fff_ffff;
            if mag > *lane {
                *lane = mag;
            }
        }
    }
    let mut max_bits = lanes[0]
        .max(lanes[1])
        .max(lanes[2])
        .max(lanes[3])
        .max(lanes[4])
        .max(lanes[5])
        .max(lanes[6])
        .max(lanes[7]);
    for &x in tail {
        let mag = x.to_bits() & 0x7fff_ffff;
        if mag > max_bits {
            max_bits = mag;
        }
    }
    if max_bits >= 0x7f80_0000 {
        f32::INFINITY
    } else {
        f32::from_bits(max_bits)
    }
}

/// Returns whether finite vectors bounded by `max_abs` in `dim` dimensions can
/// safely accumulate fixed-order `f32` distances without overflow or underflow.
pub(crate) fn safe_for_f32(max_abs: f32, dim: usize) -> bool {
    if !max_abs.is_finite() || max_abs < 0.0 || max_abs > F32_KERNEL_MAX_ABS {
        return false;
    }
    if max_abs > 0.0 && max_abs < F32_KERNEL_MIN_NONZERO_ABS {
        return false;
    }
    let bound = f64::from(max_abs);
    4.0 * bound * bound * (dim.max(1) as f64) <= F32_KERNEL_MAX_SUM_BOUND
}

#[inline(always)]
fn push_top2_f32(d: f32, c: usize, b1d: &mut f32, b1i: &mut usize, b2d: &mut f32, b2i: &mut usize) {
    if d < *b1d {
        *b2d = *b1d;
        *b2i = *b1i;
        *b1d = d;
        *b1i = c;
    } else if d < *b2d {
        *b2d = d;
        *b2i = c;
    }
}

#[inline(always)]
fn acc_l2_f32_8(acc: &mut [f32; 8], a: &[f32; 8], b: &[f32; 8]) {
    for k in 0..8 {
        let diff = a[k] - b[k];
        acc[k] += diff * diff;
    }
}

#[inline(always)]
fn acc_dot_f32_8(acc: &mut [f32; 8], a: &[f32; 8], b: &[f32; 8]) {
    for k in 0..8 {
        acc[k] += a[k] * b[k];
    }
}

#[inline(always)]
fn reduce_f32_8(sums: [f32; 8]) -> f32 {
    ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]))
}

#[inline]
fn dist_1x1_f32(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0_f32; 8];
    let (ac, at) = a.as_chunks::<8>();
    let (bc, bt) = b.as_chunks::<8>();
    let blocks = ac.len().min(bc.len());
    let tail = at.len().min(bt.len());
    let (ac, bc) = (&ac[..blocks], &bc[..blocks]);
    let (at, bt) = (&at[..tail], &bt[..tail]);
    match metric {
        Metric::L2 => {
            for blk in 0..blocks {
                acc_l2_f32_8(&mut s, &ac[blk], &bc[blk]);
            }
            for k in 0..tail {
                let d = at[k] - bt[k];
                s[k] += d * d;
            }
            reduce_f32_8(s)
        }
        Metric::Cosine | Metric::InnerProduct => {
            for blk in 0..blocks {
                acc_dot_f32_8(&mut s, &ac[blk], &bc[blk]);
            }
            for k in 0..tail {
                s[k] += at[k] * bt[k];
            }
            -reduce_f32_8(s)
        }
    }
}

#[inline]
fn dist_1x2_f32(metric: Metric, a: &[f32], b: [&[f32]; 2]) -> [f32; 2] {
    let mut s0 = [0.0_f32; 8];
    let mut s1 = [0.0_f32; 8];
    let (ac, at) = a.as_chunks::<8>();
    let (b0c, b0t) = b[0].as_chunks::<8>();
    let (b1c, b1t) = b[1].as_chunks::<8>();
    let blocks = ac.len().min(b0c.len()).min(b1c.len());
    let tail = at.len().min(b0t.len()).min(b1t.len());
    let (ac, b0c, b1c) = (&ac[..blocks], &b0c[..blocks], &b1c[..blocks]);
    let (at, b0t, b1t) = (&at[..tail], &b0t[..tail], &b1t[..tail]);
    match metric {
        Metric::L2 => {
            for blk in 0..blocks {
                let v = &ac[blk];
                acc_l2_f32_8(&mut s0, v, &b0c[blk]);
                acc_l2_f32_8(&mut s1, v, &b1c[blk]);
            }
            for k in 0..tail {
                let v = at[k];
                let d0 = v - b0t[k];
                s0[k] += d0 * d0;
                let d1 = v - b1t[k];
                s1[k] += d1 * d1;
            }
            [reduce_f32_8(s0), reduce_f32_8(s1)]
        }
        Metric::Cosine | Metric::InnerProduct => {
            for blk in 0..blocks {
                let v = &ac[blk];
                acc_dot_f32_8(&mut s0, v, &b0c[blk]);
                acc_dot_f32_8(&mut s1, v, &b1c[blk]);
            }
            for k in 0..tail {
                let v = at[k];
                s0[k] += v * b0t[k];
                s1[k] += v * b1t[k];
            }
            [-reduce_f32_8(s0), -reduce_f32_8(s1)]
        }
    }
}

#[inline]
fn dist_4x1_f32(metric: Metric, a: [&[f32]; 4], b: &[f32]) -> [f32; 4] {
    let mut s0 = [0.0_f32; 8];
    let mut s1 = [0.0_f32; 8];
    let mut s2 = [0.0_f32; 8];
    let mut s3 = [0.0_f32; 8];
    let (a0c, a0t) = a[0].as_chunks::<8>();
    let (a1c, a1t) = a[1].as_chunks::<8>();
    let (a2c, a2t) = a[2].as_chunks::<8>();
    let (a3c, a3t) = a[3].as_chunks::<8>();
    let (bc, bt) = b.as_chunks::<8>();
    let blocks = a0c
        .len()
        .min(a1c.len())
        .min(a2c.len())
        .min(a3c.len())
        .min(bc.len());
    let tail = a0t
        .len()
        .min(a1t.len())
        .min(a2t.len())
        .min(a3t.len())
        .min(bt.len());
    let (a0c, a1c, a2c, a3c, bc) = (
        &a0c[..blocks],
        &a1c[..blocks],
        &a2c[..blocks],
        &a3c[..blocks],
        &bc[..blocks],
    );
    let (a0t, a1t, a2t, a3t, bt) = (
        &a0t[..tail],
        &a1t[..tail],
        &a2t[..tail],
        &a3t[..tail],
        &bt[..tail],
    );
    match metric {
        Metric::L2 => {
            for blk in 0..blocks {
                let c = &bc[blk];
                acc_l2_f32_8(&mut s0, &a0c[blk], c);
                acc_l2_f32_8(&mut s1, &a1c[blk], c);
                acc_l2_f32_8(&mut s2, &a2c[blk], c);
                acc_l2_f32_8(&mut s3, &a3c[blk], c);
            }
            for k in 0..tail {
                let c = bt[k];
                let d0 = a0t[k] - c;
                s0[k] += d0 * d0;
                let d1 = a1t[k] - c;
                s1[k] += d1 * d1;
                let d2 = a2t[k] - c;
                s2[k] += d2 * d2;
                let d3 = a3t[k] - c;
                s3[k] += d3 * d3;
            }
            [
                reduce_f32_8(s0),
                reduce_f32_8(s1),
                reduce_f32_8(s2),
                reduce_f32_8(s3),
            ]
        }
        Metric::Cosine | Metric::InnerProduct => {
            for blk in 0..blocks {
                let c = &bc[blk];
                acc_dot_f32_8(&mut s0, &a0c[blk], c);
                acc_dot_f32_8(&mut s1, &a1c[blk], c);
                acc_dot_f32_8(&mut s2, &a2c[blk], c);
                acc_dot_f32_8(&mut s3, &a3c[blk], c);
            }
            for k in 0..tail {
                let c = bt[k];
                s0[k] += a0t[k] * c;
                s1[k] += a1t[k] * c;
                s2[k] += a2t[k] * c;
                s3[k] += a3t[k] * c;
            }
            [
                -reduce_f32_8(s0),
                -reduce_f32_8(s1),
                -reduce_f32_8(s2),
                -reduce_f32_8(s3),
            ]
        }
    }
}

#[inline]
fn dist_4x2_f32(metric: Metric, a: [&[f32]; 4], b: [&[f32]; 2]) -> [[f32; 2]; 4] {
    let mut s00 = [0.0_f32; 8];
    let mut s01 = [0.0_f32; 8];
    let mut s10 = [0.0_f32; 8];
    let mut s11 = [0.0_f32; 8];
    let mut s20 = [0.0_f32; 8];
    let mut s21 = [0.0_f32; 8];
    let mut s30 = [0.0_f32; 8];
    let mut s31 = [0.0_f32; 8];

    let (a0c, a0t) = a[0].as_chunks::<8>();
    let (a1c, a1t) = a[1].as_chunks::<8>();
    let (a2c, a2t) = a[2].as_chunks::<8>();
    let (a3c, a3t) = a[3].as_chunks::<8>();
    let (b0c, b0t) = b[0].as_chunks::<8>();
    let (b1c, b1t) = b[1].as_chunks::<8>();
    let blocks = a0c
        .len()
        .min(a1c.len())
        .min(a2c.len())
        .min(a3c.len())
        .min(b0c.len())
        .min(b1c.len());
    let tail = a0t
        .len()
        .min(a1t.len())
        .min(a2t.len())
        .min(a3t.len())
        .min(b0t.len())
        .min(b1t.len());
    let (a0c, a1c, a2c, a3c, b0c, b1c) = (
        &a0c[..blocks],
        &a1c[..blocks],
        &a2c[..blocks],
        &a3c[..blocks],
        &b0c[..blocks],
        &b1c[..blocks],
    );
    let (a0t, a1t, a2t, a3t, b0t, b1t) = (
        &a0t[..tail],
        &a1t[..tail],
        &a2t[..tail],
        &a3t[..tail],
        &b0t[..tail],
        &b1t[..tail],
    );

    match metric {
        Metric::L2 => {
            for blk in 0..blocks {
                let (c0, c1) = (&b0c[blk], &b1c[blk]);
                let v0 = &a0c[blk];
                acc_l2_f32_8(&mut s00, v0, c0);
                acc_l2_f32_8(&mut s01, v0, c1);
                let v1 = &a1c[blk];
                acc_l2_f32_8(&mut s10, v1, c0);
                acc_l2_f32_8(&mut s11, v1, c1);
                let v2 = &a2c[blk];
                acc_l2_f32_8(&mut s20, v2, c0);
                acc_l2_f32_8(&mut s21, v2, c1);
                let v3 = &a3c[blk];
                acc_l2_f32_8(&mut s30, v3, c0);
                acc_l2_f32_8(&mut s31, v3, c1);
            }
            for k in 0..tail {
                let (c0, c1) = (b0t[k], b1t[k]);
                let (v0, v1, v2, v3) = (a0t[k], a1t[k], a2t[k], a3t[k]);
                let d00 = v0 - c0;
                s00[k] += d00 * d00;
                let d01 = v0 - c1;
                s01[k] += d01 * d01;
                let d10 = v1 - c0;
                s10[k] += d10 * d10;
                let d11 = v1 - c1;
                s11[k] += d11 * d11;
                let d20 = v2 - c0;
                s20[k] += d20 * d20;
                let d21 = v2 - c1;
                s21[k] += d21 * d21;
                let d30 = v3 - c0;
                s30[k] += d30 * d30;
                let d31 = v3 - c1;
                s31[k] += d31 * d31;
            }
            [
                [reduce_f32_8(s00), reduce_f32_8(s01)],
                [reduce_f32_8(s10), reduce_f32_8(s11)],
                [reduce_f32_8(s20), reduce_f32_8(s21)],
                [reduce_f32_8(s30), reduce_f32_8(s31)],
            ]
        }
        Metric::Cosine | Metric::InnerProduct => {
            for blk in 0..blocks {
                let (c0, c1) = (&b0c[blk], &b1c[blk]);
                let v0 = &a0c[blk];
                acc_dot_f32_8(&mut s00, v0, c0);
                acc_dot_f32_8(&mut s01, v0, c1);
                let v1 = &a1c[blk];
                acc_dot_f32_8(&mut s10, v1, c0);
                acc_dot_f32_8(&mut s11, v1, c1);
                let v2 = &a2c[blk];
                acc_dot_f32_8(&mut s20, v2, c0);
                acc_dot_f32_8(&mut s21, v2, c1);
                let v3 = &a3c[blk];
                acc_dot_f32_8(&mut s30, v3, c0);
                acc_dot_f32_8(&mut s31, v3, c1);
            }
            for k in 0..tail {
                let (c0, c1) = (b0t[k], b1t[k]);
                let (v0, v1, v2, v3) = (a0t[k], a1t[k], a2t[k], a3t[k]);
                s00[k] += v0 * c0;
                s01[k] += v0 * c1;
                s10[k] += v1 * c0;
                s11[k] += v1 * c1;
                s20[k] += v2 * c0;
                s21[k] += v2 * c1;
                s30[k] += v3 * c0;
                s31[k] += v3 * c1;
            }
            [
                [-reduce_f32_8(s00), -reduce_f32_8(s01)],
                [-reduce_f32_8(s10), -reduce_f32_8(s11)],
                [-reduce_f32_8(s20), -reduce_f32_8(s21)],
                [-reduce_f32_8(s30), -reduce_f32_8(s31)],
            ]
        }
    }
}

/// A reusable schedule for the seeded orthogonal transformation.
///
/// Each round stores disjoint pairs from one Fisher-Yates permutation using
/// compact `u16` indices (`MAX_DIMENSION <= u16::MAX`). An odd final index is
/// absent from the pair list and therefore unchanged in that round. Keeping the
/// schedule avoids regenerating it per vector.
#[derive(Clone, Debug)]
struct Rotation {
    dimension: usize,
    rounds: [Box<[[u16; 2]]>; ROTATION_ROUNDS],
}

impl Rotation {
    fn new(dimension: usize, seed: [u8; 32]) -> Result<Self> {
        let pairs_per_round = dimension / 2;
        pairs_per_round
            .checked_mul(ROTATION_ROUNDS)
            .and_then(|pairs| pairs.checked_mul(size_of::<[u16; 2]>()))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;

        let mut random = ChaCha8::new(seed);
        let first = generate_pairs(dimension, &mut random)?;
        let second = generate_pairs(dimension, &mut random)?;
        let third = generate_pairs(dimension, &mut random)?;
        Ok(Self {
            dimension,
            rounds: [first, second, third],
        })
    }

    fn apply_in_place(&self, vector: &mut [f32], source: VectorSource) -> Result<()> {
        if vector.len() != self.dimension {
            return Err(vector_error(source));
        }

        for round in &self.rounds {
            for &[left, right] in round.iter() {
                let left = usize::from(left);
                let right = usize::from(right);
                let x = vector[left];
                let y = vector[right];
                // Keep addition/subtraction and multiplication as distinct f32
                // steps. Their IEEE-754 rounding order is persistent format.
                let sum = x + y;
                let difference = x - y;
                let rotated_left = sum * ROTATION_COEFFICIENT;
                let rotated_right = difference * ROTATION_COEFFICIENT;
                if !rotated_left.is_finite() || !rotated_right.is_finite() {
                    return Err(vector_error(source));
                }
                vector[left] = rotated_left;
                vector[right] = rotated_right;
            }
        }
        Ok(())
    }
}

fn generate_pairs(dimension: usize, random: &mut ChaCha8) -> Result<Box<[[u16; 2]]>> {
    let limit = u16::try_from(dimension).map_err(|_| Error::invalid_argument())?;
    let mut permutation: Vec<u16> = allocate_vec(dimension)?;
    permutation.extend(0..limit);

    // Descending Fisher-Yates consumes one unbiased bounded draw per suffix.
    // A fresh identity permutation is generated for every rotation round,
    // while the ChaCha stream itself continues across rounds.
    for bound in (2..=dimension).rev() {
        let selected = random.bounded(bound)?;
        permutation.swap(bound - 1, selected);
    }

    let pair_count = dimension / 2;
    let mut pairs = allocate_vec(pair_count)?;
    for pair in permutation.as_chunks::<2>().0 {
        pairs.push([pair[0], pair[1]]);
    }
    Ok(pairs.into_boxed_slice())
}

/// Minimal ChaCha8 word stream.
///
/// ChaCha8 is the eight-round variant of the ChaCha stream cipher. KTANN uses
/// it only as a deterministic pseudorandom generator: the persisted 32-byte
/// seed is the key, the 64-bit block counter starts at zero, and the 64-bit
/// stream identifier is zero. Implementing the small word stream here makes
/// persistent output independent of an external RNG crate's API or defaults.
#[derive(Clone)]
struct ChaCha8 {
    key: [u32; 8],
    block_counter: u64,
    words: [u32; CHACHA_WORDS_PER_BLOCK],
    next_word: usize,
}

impl ChaCha8 {
    fn new(seed: [u8; 32]) -> Self {
        // The format interprets each consecutive key word as little-endian.
        let mut key = [0; 8];
        for (word, bytes) in key.iter_mut().zip(seed.as_chunks::<4>().0.iter()) {
            *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        Self {
            key,
            block_counter: 0,
            words: [0; CHACHA_WORDS_PER_BLOCK],
            next_word: CHACHA_WORDS_PER_BLOCK,
        }
    }

    fn bounded(&mut self, bound: usize) -> Result<usize> {
        let bound = u32::try_from(bound).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        // Rejection sampling avoids the modulo bias from 2^32 not being evenly
        // divisible by every Fisher-Yates bound.
        let zone = (1_u64 << u32::BITS) / u64::from(bound) * u64::from(bound);
        loop {
            let value = u64::from(self.next_u32()?);
            if value < zone {
                return usize::try_from(value % u64::from(bound))
                    .map_err(|_| Error::new(ErrorKind::LimitExceeded));
            }
        }
    }

    fn next_u32(&mut self) -> Result<u32> {
        if self.next_word == CHACHA_WORDS_PER_BLOCK {
            self.refill()?;
        }
        let word = self.words[self.next_word];
        self.next_word += 1;
        Ok(word)
    }

    fn refill(&mut self) -> Result<()> {
        // State words 12..=13 are the little-endian 64-bit block counter;
        // 14..=15 are the fixed-zero 64-bit stream identifier.
        let mut state = [0; CHACHA_WORDS_PER_BLOCK];
        state[..4].copy_from_slice(&CHACHA_CONSTANTS);
        state[4..12].copy_from_slice(&self.key);
        state[12] = self.block_counter as u32;
        state[13] = (self.block_counter >> u32::BITS) as u32;

        let mut working = state;
        // Four double rounds are eight ChaCha rounds. Each double round applies
        // the four column quarter-rounds followed by four diagonal ones.
        for _ in 0..4 {
            quarter_round(&mut working, 0, 4, 8, 12);
            quarter_round(&mut working, 1, 5, 9, 13);
            quarter_round(&mut working, 2, 6, 10, 14);
            quarter_round(&mut working, 3, 7, 11, 15);
            quarter_round(&mut working, 0, 5, 10, 15);
            quarter_round(&mut working, 1, 6, 11, 12);
            quarter_round(&mut working, 2, 7, 8, 13);
            quarter_round(&mut working, 3, 4, 9, 14);
        }
        for index in 0..CHACHA_WORDS_PER_BLOCK {
            self.words[index] = working[index].wrapping_add(state[index]);
        }
        self.next_word = 0;
        self.block_counter = self
            .block_counter
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        Ok(())
    }
}

fn quarter_round(
    state: &mut [u32; CHACHA_WORDS_PER_BLOCK],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
) {
    // ChaCha's ARX primitive: wrapping addition, XOR, then fixed rotation.
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

#[cfg(test)]
mod tests {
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
    }

    #[test]
    fn exact_l2_uses_squared_ranking_and_euclidean_output() {
        let kernel = VectorKernel::new(3, Metric::L2, SEED).unwrap();
        let exact = kernel
            .prepare_exact_query(&[1.0, 2.0, 3.0])
            .unwrap()
            .distance_validated(&[4.0, 6.0, 3.0])
            .unwrap();
        assert_eq!(exact.ranking(), 25.0);
        assert_eq!(exact.distance(), 5.0);
    }

    #[test]
    fn exact_inner_product_is_negated() {
        let kernel = VectorKernel::new(3, Metric::InnerProduct, SEED).unwrap();
        let exact = kernel
            .prepare_exact_query(&[1.0, -2.0, 3.0])
            .unwrap()
            .distance_validated(&[4.0, 5.0, -6.0])
            .unwrap();
        assert_eq!(exact.ranking(), 24.0);
        assert_eq!(exact.distance(), 24.0);
    }

    #[test]
    fn exact_cosine_recomputes_f64_norms_without_clamping() {
        let kernel = VectorKernel::new(2, Metric::Cosine, SEED).unwrap();
        let query = kernel.prepare_exact_query(&[3.0, 4.0]).unwrap();
        let same = query.distance_validated(&[6.0, 8.0]).unwrap();
        assert_eq!(same.distance(), 0.0);

        let opposite = query.distance_validated(&[-6.0, -8.0]).unwrap();
        assert_eq!(opposite.distance(), 2.0);
    }

    #[test]
    fn exact_query_and_record_reject_zero_cosine_norms() {
        let kernel = VectorKernel::new(2, Metric::Cosine, SEED).unwrap();
        assert_kind(
            kernel.prepare_exact_query(&[0.0, 0.0]),
            ErrorKind::InvalidArgument,
        );
        let query = kernel.prepare_exact_query(&[1.0, 0.0]).unwrap();
        assert_kind(query.distance_validated(&[0.0, 0.0]), ErrorKind::Corruption);
    }

    #[test]
    fn exact_distances_match_independent_numeric_oracles() {
        let mut state = 0x8f3a_2b19_u32;
        for dimension in (1..=32).chain([128, 768]) {
            let mut query = Vec::with_capacity(dimension);
            let mut record = Vec::with_capacity(dimension);
            for _ in 0..dimension {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                query.push((state as i32 % 20_001) as f32 / 100.0);
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                record.push((state as i32 % 20_001) as f32 / 100.0);
            }

            for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
                let kernel = MetricKernel::new(dimension, metric).unwrap();
                let prepared = kernel.prepare_exact_query(&query).unwrap();
                let exact = prepared.distance_validated(&record).unwrap();
                let repeat = prepared.distance_validated(&record).unwrap();
                assert_eq!(exact.distance().to_bits(), repeat.distance().to_bits());
                assert_eq!(exact.ranking().to_bits(), repeat.ranking().to_bits());
                let oracle = crate::search::test_support::exact_distance(metric, &query, &record);
                let scale = oracle.abs().max(1.0);
                let tolerance = (dimension + 4) as f64 * f64::EPSILON * scale;
                assert!(
                    (exact.distance() - oracle).abs() <= tolerance,
                    "metric={metric:?} dim={dimension} exact={} oracle={} diff={}",
                    exact.distance(),
                    oracle,
                    (exact.distance() - oracle).abs()
                );
            }
            let cosine = MetricKernel::new(dimension, Metric::Cosine).unwrap();
            let self_dist = cosine
                .prepare_exact_query(&query)
                .unwrap()
                .distance_validated(&query)
                .unwrap();
            assert!(self_dist.distance().abs() <= 4.0 * f64::EPSILON);
        }
    }

    #[test]
    fn rotation_has_a_cross_process_golden_vector() {
        let kernel = VectorKernel::new(7, Metric::L2, SEED).unwrap();
        let rotated = kernel
            .preprocess(&[1.0, -2.0, 3.5, 0.25, -4.0, 8.0, -0.5])
            .unwrap();
        let expected = [
            f32::from_bits(0x404b_a591),
            f32::from_bits(0x4078_e6ce),
            f32::from_bits(0xc0cb_a590),
            f32::from_bits(0xc043_a591),
            f32::from_bits(0x3fff_876d),
            f32::from_bits(0x4080_7367),
            f32::from_bits(0xbfc5_04f4),
        ];
        assert_eq!(&*rotated, &expected);
    }

    #[test]
    fn rotation_approximately_preserves_norm_for_bounded_vectors() {
        let kernel = VectorKernel::new(64, Metric::L2, SEED).unwrap();
        let vector: Vec<f32> = (0..64).map(|index| index as f32 - 31.5).collect();
        let rotated = kernel.preprocess(&vector).unwrap();
        let original_norm = vector
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>();
        let rotated_norm = rotated
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>();
        let relative_error = (original_norm - rotated_norm).abs() / original_norm;
        assert!(
            relative_error < 5.0e-7,
            "relative error was {relative_error}"
        );
    }

    #[test]
    fn odd_dimensions_leave_one_component_unpaired_each_round() {
        let rotation = Rotation::new(5, SEED).unwrap();
        assert!(rotation.rounds.iter().all(|round| round.len() == 2));
        for round in &rotation.rounds {
            let mut indexes: Vec<u16> = round.iter().flatten().copied().collect();
            indexes.sort_unstable();
            indexes.dedup();
            assert_eq!(indexes.len(), 4);
        }
    }

    #[test]
    fn rejection_sampling_has_a_rotation_golden() {
        // This seed makes round 3 reject word 4_294_961_629 at bound 13_451.
        // Hashing the full maximum-dimension result keeps the golden compact
        // while detecting a failure to discard that out-of-zone word.
        let mut seed = [0; 32];
        seed[..8].copy_from_slice(&6_u64.to_le_bytes());
        let kernel = VectorKernel::new(MAX_DIMENSION, Metric::L2, seed).unwrap();
        let vector: Vec<f32> = (0..MAX_DIMENSION)
            .map(|index| (index % 257) as f32 - 128.0)
            .collect();
        let rotated = kernel.preprocess(&vector).unwrap();

        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for component in rotated {
            for byte in component.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        assert_eq!(hash, 0x2398_08d9_e8ca_5477);
    }

    #[test]
    fn routing_batches_preserve_scalar_bits_and_numerical_accuracy() {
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
                    let distances = kernel.routing_distances_validated(
                        vectors.each_ref().map(Vec::as_slice),
                        &centroid,
                    );
                    let centroid_distances = kernel
                        .routing_centroid_distances(
                            &centroid,
                            vectors.each_ref().map(Vec::as_slice),
                        )
                        .unwrap();
                    let placement = kernel
                        .placement_distances(vectors.each_ref().map(Vec::as_slice), &centroid)
                        .unwrap();
                    let placement_centroids = kernel
                        .placement_centroid_distances(
                            &centroid,
                            vectors.each_ref().map(Vec::as_slice),
                        )
                        .unwrap();
                    assert_eq!(
                        placement.map(f64::to_bits),
                        placement_centroids.map(f64::to_bits),
                    );
                    if metric != Metric::InnerProduct {
                        assert_eq!(placement.map(f64::to_bits), distances.map(f64::to_bits));
                    }
                    for ((vector, distance), centroid_distance) in
                        vectors.iter().zip(distances).zip(centroid_distances)
                    {
                        // An independent compensated sum checks numerical accuracy;
                        // scalar/batch parity alone would share the same mistakes.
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
                        let tolerance = (dimension + 2) as f64 * f64::EPSILON * magnitude;
                        assert!(
                            (distance - (sum + correction)).abs() <= tolerance,
                            "routing accuracy metric={metric:?} dimension={dimension} trial={trial}"
                        );
                        assert_eq!(
                            kernel.routing_distances_validated([vector.as_slice()], &centroid)[0]
                                .to_bits(),
                            distance.to_bits(),
                            "single lane metric={metric:?} dimension={dimension} trial={trial}"
                        );
                        assert_eq!(
                            centroid_distance.to_bits(),
                            kernel
                                .routing_distance(&centroid, vector)
                                .unwrap()
                                .to_bits(),
                            "centroid metric={metric:?} dimension={dimension} trial={trial}"
                        );
                        assert_eq!(
                            distance.to_bits(),
                            kernel
                                .routing_distance(vector, &centroid)
                                .unwrap()
                                .to_bits(),
                            "metric={metric:?} dimension={dimension} trial={trial}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn interleaved_routing_validates_every_lane_and_centroid() {
        let kernel = VectorKernel::new(2, Metric::L2, SEED).unwrap();
        let valid = [1.0, 2.0];
        for invalid in [&[1.0][..], &[1.0, f32::NAN], &[f32::INFINITY, 1.0]] {
            for lane in 0..4 {
                let mut vectors = [&valid[..]; 4];
                vectors[lane] = invalid;
                assert_kind(
                    kernel.placement_distances(vectors, &valid),
                    ErrorKind::InvalidArgument,
                );
                assert_kind(
                    kernel.routing_centroid_distances(&valid, vectors),
                    ErrorKind::Corruption,
                );
                assert_kind(
                    kernel.placement_centroid_distances(&valid, vectors),
                    ErrorKind::Corruption,
                );
            }
            assert_kind(
                kernel.placement_distances([&valid; 4], invalid),
                ErrorKind::Corruption,
            );
            assert_kind(
                kernel.routing_centroid_distances(invalid, [&valid; 4]),
                ErrorKind::InvalidArgument,
            );
            assert_kind(
                kernel.placement_centroid_distances(invalid, [&valid; 4]),
                ErrorKind::InvalidArgument,
            );
        }
    }

    #[test]
    fn routing_distance_uses_squared_l2_ranking() {
        let kernel = VectorKernel::new(3, Metric::L2, SEED).unwrap();
        let distance = kernel
            .routing_distance(&[1.0, 2.0, 3.0], &[4.0, 6.0, 3.0])
            .unwrap();
        assert_eq!(distance, 25.0);
    }

    #[test]
    fn routing_distance_negates_dot_product_for_inner_product() {
        let kernel = VectorKernel::new(3, Metric::InnerProduct, SEED).unwrap();
        let distance = kernel
            .routing_distance(&[1.0, -2.0, 3.0], &[4.0, 5.0, -6.0])
            .unwrap();
        assert_eq!(distance, 24.0);
        // Clustering/placement separates geometry from query routing: IP uses L2.
        assert_eq!(kernel.clustering_metric(), Metric::L2);
        let placement = kernel
            .placement_distance(&[1.0, -2.0, 3.0], &[4.0, 5.0, -6.0])
            .unwrap();
        assert_eq!(placement, 9.0 + 49.0 + 81.0);
        assert_eq!(
            kernel.placement_distance_f32(&[1.0, -2.0, 3.0], &[4.0, 5.0, -6.0]),
            139.0
        );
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
        let kernel = VectorKernel::new(2, Metric::Cosine, SEED).unwrap();
        let distance = kernel.routing_distance(&[0.6, 0.8], &[0.0, 0.0]).unwrap();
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
    fn routing_distance_distinguishes_caller_errors_from_corruption() {
        let kernel = VectorKernel::new(2, Metric::L2, SEED).unwrap();
        assert_kind(
            kernel.routing_distance(&[f32::NAN, 0.0], &[f32::INFINITY, 0.0]),
            ErrorKind::InvalidArgument,
        );
        assert_kind(
            kernel.routing_distance(&[1.0], &[1.0, 0.0]),
            ErrorKind::InvalidArgument,
        );
        assert_kind(
            kernel.routing_distance(&[1.0, f32::NAN], &[1.0, 0.0]),
            ErrorKind::InvalidArgument,
        );
        assert_kind(
            kernel.routing_distance(&[1.0, 0.0], &[1.0]),
            ErrorKind::Corruption,
        );
        assert_kind(
            kernel.routing_distance(&[1.0, 0.0], &[f32::INFINITY, 0.0]),
            ErrorKind::Corruption,
        );
    }

    #[test]
    fn f32_tiled_kernels_are_bit_identical_across_tile_shapes_and_metrics() {
        let mut state = 0x1357_9bdf_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as i32 % 2001 - 1000) as f32 / 100.0
        };
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            for dim in [1, 2, 7, 8, 9, 15, 16, 17, 128, 768] {
                let kernel = VectorKernel::new(dim, metric, SEED).unwrap();
                let a: [Vec<f32>; 4] = std::array::from_fn(|_| (0..dim).map(|_| next()).collect());
                let b: [Vec<f32>; 2] = std::array::from_fn(|_| (0..dim).map(|_| next()).collect());
                let a_refs = a.each_ref().map(Vec::as_slice);
                let b_refs = b.each_ref().map(Vec::as_slice);

                let d4x2 = kernel.placement_distances_4x2_f32(a_refs, b_refs);
                let d4x1_0 = kernel.placement_distances_4x1_f32(a_refs, b_refs[0]);
                let d4x1_1 = kernel.placement_distances_4x1_f32(a_refs, b_refs[1]);
                for row in 0..4 {
                    let d1x2 = kernel.placement_distances_1x2_f32(a_refs[row], b_refs);
                    let d0 = kernel.placement_distance_f32(a_refs[row], b_refs[0]);
                    let d1 = kernel.placement_distance_f32(a_refs[row], b_refs[1]);
                    assert_eq!(d4x2[row][0].to_bits(), d0.to_bits());
                    assert_eq!(d4x2[row][1].to_bits(), d1.to_bits());
                    assert_eq!(d4x1_0[row].to_bits(), d0.to_bits());
                    assert_eq!(d4x1_1[row].to_bits(), d1.to_bits());
                    assert_eq!(d1x2[0].to_bits(), d0.to_bits());
                    assert_eq!(d1x2[1].to_bits(), d1.to_bits());
                }
            }
        }
    }

    #[test]
    fn safe_for_f32_and_max_abs_finite_fail_closed_on_extremes() {
        assert_eq!(max_abs_finite(&[]), 0.0);
        assert_eq!(max_abs_finite(&[0.0, -0.0]), 0.0);
        assert_eq!(
            max_abs_finite(&[-3.5, 2.0, 1.0, -4.25, 0.0, 1.0, 2.0, 3.0, -5.0]),
            5.0
        );
        assert!(max_abs_finite(&[1.0, f32::NAN]).is_infinite());
        assert!(max_abs_finite(&[1.0, f32::INFINITY]).is_infinite());
        assert!(max_abs_finite(&[1.0, f32::NEG_INFINITY]).is_infinite());

        assert!(safe_for_f32(0.0, MAX_DIMENSION));
        assert!(safe_for_f32(1.0, MAX_DIMENSION));
        assert!(safe_for_f32(1.0e16_f32, MAX_DIMENSION));
        assert!(!safe_for_f32(1.0e17_f32, 1));
        assert!(!safe_for_f32(f32::MAX, 1));
        assert!(!safe_for_f32(1.0e-20_f32, 1));
        assert!(!safe_for_f32(f32::MIN_POSITIVE, 1));
        assert!(!safe_for_f32(f32::INFINITY, 1));
        assert!(!safe_for_f32(f32::NAN, 1));
        let kernel = VectorKernel::new(16, Metric::L2, SEED).unwrap();
        assert!(kernel.safe_for_f32_pair(0.0, 1.0));
        assert!(!kernel.safe_for_f32_pair(1.0e-20_f32, 1.0));
        assert!(!kernel.safe_for_f32_pair(1.0, 1.0e17_f32));
    }

    #[test]
    fn flat_matrix_routing_matches_exhaustive_for_both_f32_and_f64_paths() {
        let mut state = 0x2468_ace1_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as i32 % 41 - 20) as f32 / 4.0
        };
        let (dim, n, k) = (19, 37, 35);
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let kernel = VectorKernel::new(dim, metric, SEED).unwrap();
            let mut vecs: Vec<f32> = (0..n * dim).map(|_| next()).collect();
            let mut centers: Vec<f32> = (0..k * dim).map(|_| next()).collect();
            // Duplicate one center to exercise deterministic lowest-index tie-breaking.
            let c0 = centers[0..dim].to_vec();
            centers[7 * dim..8 * dim].copy_from_slice(&c0);
            vecs[3 * dim..4 * dim].copy_from_slice(&c0);

            for use_f32 in [true, false] {
                let mut labels = vec![usize::MAX; n];
                let mut top2 = vec![[usize::MAX; 2]; n];
                kernel.nearest_centers_flat(&vecs, &centers, use_f32, &mut labels);
                kernel.top2_centers_flat(&vecs, &centers, use_f32, &mut top2);

                for r in 0..n {
                    let row = &vecs[r * dim..(r + 1) * dim];
                    let mut scored: Vec<(f64, usize)> = (0..k)
                        .map(|c| {
                            let ctr = &centers[c * dim..(c + 1) * dim];
                            let d = if use_f32 {
                                f64::from(kernel.placement_distance_f32(row, ctr))
                            } else {
                                kernel.placement_distances_validated([ctr], row)[0]
                            };
                            (d, c)
                        })
                        .collect();
                    scored.sort_by(|x, y| compare_finite(x.0, y.0).then_with(|| x.1.cmp(&y.1)));
                    assert_eq!(labels[r], scored[0].1);
                    assert_eq!(top2[r], [scored[0].1, scored[1].1]);
                    assert_eq!(
                        kernel.nearest_center_flat(row, &centers, use_f32),
                        scored[0].1
                    );
                }

                let list0 = [3_u32, 7, 15, 29];
                let list1 = [0_u32, 7, 12];
                let row = &vecs[3 * dim..4 * dim];
                let got =
                    kernel.nearest_center_from_two_lists(row, &centers, &list0, &list1, use_f32);
                let expected = list0
                    .iter()
                    .chain(&list1)
                    .copied()
                    .min_by(|&a, &b| {
                        let ca = &centers[a as usize * dim..(a as usize + 1) * dim];
                        let cb = &centers[b as usize * dim..(b as usize + 1) * dim];
                        let da = if use_f32 {
                            f64::from(kernel.placement_distance_f32(row, ca))
                        } else {
                            kernel.placement_distances_validated([ca], row)[0]
                        };
                        let db = if use_f32 {
                            f64::from(kernel.placement_distance_f32(row, cb))
                        } else {
                            kernel.placement_distances_validated([cb], row)[0]
                        };
                        compare_finite(da, db).then_with(|| a.cmp(&b))
                    })
                    .unwrap();
                assert_eq!(got, expected);
                if matches!(metric, Metric::L2 | Metric::InnerProduct) {
                    assert_eq!(got, 0);
                }
            }
        }
    }

    #[test]
    fn metric_kernel_and_four_way_interleaved_f64_match_single_lane_bits() {
        let mut state = 0x71ab_45cd_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as i32 % 4001 - 2000) as f32 / 128.0
        };
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            for dim in [1, 7, 8, 9, 15, 16, 17, 128, 768] {
                let vk = VectorKernel::new(dim, metric, SEED).unwrap();
                let mk = MetricKernel::new(dim, metric).unwrap();
                assert_eq!(MetricKernel::from(&vk), mk);
                assert_eq!(mk.dimension(), dim);
                assert_eq!(mk.metric(), metric);

                let shared: Vec<f32> = (0..dim).map(|_| next()).collect();
                let lanes: [Vec<f32>; 4] =
                    std::array::from_fn(|_| (0..dim).map(|_| next()).collect());
                let refs = lanes.each_ref().map(Vec::as_slice);

                let d4 = mk.routing_distances_validated(refs, &shared);
                let d3 = mk.routing_distances_validated([refs[0], refs[1], refs[2]], &shared);
                let d2 = mk.routing_distances_validated([refs[0], refs[1]], &shared);
                let p4 = mk.placement_distances_validated(refs, &shared);
                for lane in 0..4 {
                    let d1 = mk.routing_distances_validated([refs[lane]], &shared)[0];
                    let scalar = mk.routing_distance(refs[lane], &shared).unwrap();
                    assert_eq!(d4[lane].to_bits(), d1.to_bits());
                    assert_eq!(d4[lane].to_bits(), scalar.to_bits());
                    if lane < 3 {
                        assert_eq!(d3[lane].to_bits(), d1.to_bits());
                    }
                    if lane < 2 {
                        assert_eq!(d2[lane].to_bits(), d1.to_bits());
                    }
                    let p1 = mk.placement_distances_validated([refs[lane]], &shared)[0];
                    assert_eq!(p4[lane].to_bits(), p1.to_bits());
                }
            }
        }
    }
}
