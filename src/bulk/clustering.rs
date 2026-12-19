//! Flat row-major `f32`/`f64` clustering kernels, hierarchical K-means, and Lloyd
//! training with deterministic donor-split revival.
//!
//! These deterministic eight-chain `f32` assignment loops and flat K-means trainers are
//! used by Bulk Build shard planning and intra-shard balanced Lloyd refinement.
//! They share [`crate::search::numeric::distance_f32_8_l2`] and
//! [`crate::search::numeric::distance_f32_8_neg_dot`] (two contiguous
//! `[f32; 4]` SIMD accumulators) after gating `f32` dispatch through
//! [`safe_for_f32_pair`] so exact-zero self-distances stay in `f32`, and fall
//! back directly to [`VectorKernel::placement_distance_f64`] whenever
//! magnitudes fall outside the overflow/underflow-safe `f32` range.

use std::cmp::Ordering;

use xxhash_rust::xxh3::xxh3_64;

use crate::api::{Error, ErrorKind, Result};
use crate::search::numeric::{VectorKernel, add_to_centroid_sum, compare_finite};

/// Target sample rows per super-center in hierarchical K-means and Stage 0a planning.
pub(super) const SUPER_SAMPLES_PER_CENTER: usize = 64;
const PARALLEL_ASSIGN_MIN_OPS: usize = 131_072;
const GLOBAL_LLOYD_ITERS: usize = 2;
const EXACT_GLOBAL_LLOYD_MAX_K: usize = 512;
/// Exact binary power-of-two perturbation (`2^-7`, matching BF16 epsilon / Faiss
/// donor splitting) applied with alternating signs to bisect a donor centroid.
const REVIVE_PERTURB_DELTA: f64 = 1.0 / 128.0;
/// Domain-separated hash seed for deterministic dead/starved-cluster donor selection.
const REVIVE_SEED: u64 = 0x7265_7669_7665_6b74;
/// Domain-separated hash seed for deterministic uniform without-replacement center seeding.
const UNIFORM_SEED_DOMAIN: u64 = 0x756e_6966_6f72_6d73;
/// Divisor defining the `floor(0.2 * n / k) == n / (5 * k)` starved-cluster revival threshold.
const STARVED_CLUSTER_DIVISOR: usize = 5;

/// Maximum finite component magnitude allowed for fixed-order `f32` bulk
/// distance kernels. Together with [`crate::api::MAX_DIMENSION`], worst-case L2
/// sums stay well below `f32::MAX`.
const F32_KERNEL_MAX_ABS: f32 = 1.0e16_f32;
/// Minimum nonzero finite magnitude allowed for `f32` bulk distance kernels so
/// tiny vectors do not silently collapse to zero under squaring.
const F32_KERNEL_MIN_NONZERO_ABS: f32 = 1.0e-15_f32;
/// Maximum worst-case L2 sum (`4 * max_abs^2 * dim`) permitted in `f32`.
const F32_KERNEL_MAX_SUM_BOUND: f64 = 1.0e37;

/// Scalar distance type (`f32` fast path or exact `f64` fallback) shared by
/// monomorphized bulk clustering and intra-shard Lloyd refinement loops.
pub(super) trait DistScalar: Copy + PartialOrd {
    /// Positive infinity sentinel for initial best-distance slots.
    const INFINITY: Self;

    /// Orders two finite distances so `-0.0` and `+0.0` compare equal.
    #[inline(always)]
    fn cmp_finite(self, other: Self) -> Ordering {
        compare_finite(self, other)
    }

    /// Widens the scalar distance to `f64` for caller-facing output buffers.
    fn to_f64(self) -> f64;
}

impl DistScalar for f32 {
    const INFINITY: Self = Self::INFINITY;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl DistScalar for f64 {
    const INFINITY: Self = Self::INFINITY;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

/// Monomorphizes a bulk clustering or refinement body across the three
/// clustering kernels: `f32` eight-chain L2, `f32` eight-chain negated dot,
/// and direct eight-chain `f64` fallback.
macro_rules! dispatch_clustering_metric {
    ($kernel:expr, $use_f32:expr, |$dist:ident| $body:expr) => {{
        let kernel = $kernel;
        if $use_f32 {
            match kernel.clustering_metric() {
                crate::api::Metric::L2 => {
                    let $dist = crate::search::numeric::distance_f32_8_l2;
                    $body
                }
                crate::api::Metric::Cosine | crate::api::Metric::InnerProduct => {
                    let $dist = crate::search::numeric::distance_f32_8_neg_dot;
                    $body
                }
            }
        } else {
            let $dist = |a: &[f32], b: &[f32]| kernel.placement_distance_f64(a, b);
            $body
        }
    }};
}

pub(super) use dispatch_clustering_metric;

/// Returns the maximum absolute finite component in `slice`, or `f32::INFINITY`
/// if any component is non-finite.
///
/// Uses sign-cleared IEEE-754 `u32` magnitude ordering across eight lanes so
/// finite values, signed zero, infinities, and all NaN payloads are handled
/// branchlessly in pure safe Rust.
pub(super) fn max_abs_finite(slice: &[f32]) -> f32 {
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
fn safe_for_f32(max_abs: f32, dim: usize) -> bool {
    if !max_abs.is_finite() || max_abs < 0.0 || max_abs > F32_KERNEL_MAX_ABS {
        return false;
    }
    if max_abs > 0.0 && max_abs < F32_KERNEL_MIN_NONZERO_ABS {
        return false;
    }
    let bound = f64::from(max_abs);
    4.0 * bound * bound * (dim.max(1) as f64) <= F32_KERNEL_MAX_SUM_BOUND
}

/// Returns whether two finite matrices with maximum component magnitudes
/// `max_abs_a` and `max_abs_b` can safely use fixed-order `f32` bulk kernels.
pub(super) fn safe_for_f32_pair(kernel: &VectorKernel, max_abs_a: f32, max_abs_b: f32) -> bool {
    let dim = kernel.dimension();
    safe_for_f32(max_abs_a, dim) && safe_for_f32(max_abs_b, dim)
}

/// Scores one validated clustering/placement pair in fixed eight-chain non-FMA `f32` order.
///
/// Test helper mirroring [`dispatch_clustering_metric!`] on the `use_f32 = true` path.
#[cfg(test)]
#[inline]
pub(super) fn placement_distance_f32(kernel: &VectorKernel, a: &[f32], b: &[f32]) -> f32 {
    match kernel.clustering_metric() {
        crate::api::Metric::L2 => crate::search::numeric::distance_f32_8_l2(a, b),
        crate::api::Metric::Cosine | crate::api::Metric::InnerProduct => {
            crate::search::numeric::distance_f32_8_neg_dot(a, b)
        }
    }
}

/// Finds the nearest flat center index for one vector under
/// [`VectorKernel::clustering_metric`], breaking ties by lowest index.
pub(super) fn nearest_center_flat(
    kernel: &VectorKernel,
    vec: &[f32],
    centers: &[f32],
    use_f32: bool,
) -> usize {
    let dim = kernel.dimension();
    if centers.len() / dim <= 1 {
        return 0;
    }
    dispatch_clustering_metric!(kernel, use_f32, |dist| {
        nearest_center_flat_with(dim, vec, centers, dist)
    })
}

fn nearest_center_flat_with<S: DistScalar>(
    dim: usize,
    vec: &[f32],
    centers: &[f32],
    dist: impl Fn(&[f32], &[f32]) -> S,
) -> usize {
    let mut best_d = S::INFINITY;
    let mut best_idx = 0_usize;
    for (c, center) in centers.chunks_exact(dim).enumerate() {
        let d = dist(vec, center);
        if d.cmp_finite(best_d).is_lt() {
            best_d = d;
            best_idx = c;
        }
    }
    best_idx
}

/// Assigns every row in flat row-major `vecs` (`n * dim`) to its nearest center
/// in flat `centers` (`k * dim`) under [`VectorKernel::clustering_metric`],
/// breaking ties by lowest center index.
pub(super) fn nearest_centers_flat(
    kernel: &VectorKernel,
    vecs: &[f32],
    centers: &[f32],
    use_f32: bool,
    out_labels: &mut [usize],
) {
    let dim = kernel.dimension();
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
    dispatch_clustering_metric!(kernel, use_f32, |dist| {
        nearest_centers_flat_with(dim, vecs, centers, out_labels, dist)
    });
}

fn nearest_centers_flat_with<S: DistScalar>(
    dim: usize,
    vecs: &[f32],
    centers: &[f32],
    out_labels: &mut [usize],
    dist: impl Fn(&[f32], &[f32]) -> S,
) {
    const ROW_TILE: usize = 32;
    const COL_TILE: usize = 32;
    let n = out_labels.len();
    let k = centers.len() / dim;
    for r_start in (0..n).step_by(ROW_TILE) {
        let r_end = (r_start + ROW_TILE).min(n);
        let strip = r_end - r_start;
        let mut best_d = [S::INFINITY; ROW_TILE];
        let mut best_idx = [0_usize; ROW_TILE];

        for c_start in (0..k).step_by(COL_TILE) {
            let c_end = (c_start + COL_TILE).min(k);
            let col_centers = &centers[c_start * dim..c_end * dim];
            for local_r in 0..strip {
                let row = &vecs[(r_start + local_r) * dim..(r_start + local_r + 1) * dim];
                let mut bd = best_d[local_r];
                let mut bi = best_idx[local_r];
                for (offset, center) in col_centers.chunks_exact(dim).enumerate() {
                    let d = dist(row, center);
                    if d.cmp_finite(bd).is_lt() {
                        bd = d;
                        bi = c_start + offset;
                    }
                }
                best_d[local_r] = bd;
                best_idx[local_r] = bi;
            }
        }
        out_labels[r_start..r_end].copy_from_slice(&best_idx[..strip]);
    }
}

/// Computes clustering/placement distances from every row in flat `vecs` (`n * dim`)
/// to one `center` under [`VectorKernel::clustering_metric`].
pub(super) fn distances_to_center_flat(
    kernel: &VectorKernel,
    vecs: &[f32],
    center: &[f32],
    use_f32: bool,
    out_dists: &mut [f64],
) {
    let dim = kernel.dimension();
    debug_assert_eq!(vecs.len(), out_dists.len() * dim);
    dispatch_clustering_metric!(kernel, use_f32, |dist| {
        distances_to_center_flat_with(dim, vecs, center, out_dists, dist)
    });
}

fn distances_to_center_flat_with<S: DistScalar>(
    dim: usize,
    vecs: &[f32],
    center: &[f32],
    out_dists: &mut [f64],
    dist: impl Fn(&[f32], &[f32]) -> S,
) {
    for (row, dst) in vecs.chunks_exact(dim).zip(out_dists.iter_mut()) {
        *dst = dist(row, center).to_f64();
    }
}

/// Two-level hierarchical K-means when `k > 64` so large shard counts (`k <= 65,535`)
/// train in `O(N * sqrt(k))` distance evaluations, followed by 2 global Lloyd passes
/// to smooth inter-bucket Voronoi boundaries.
pub(super) fn train_centers_hierarchical_flat(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    k: usize,
    max_iters: usize,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<f32>> {
    let dim = kernel.dimension();
    let n = flat_vecs.len() / dim;
    debug_assert_eq!(flat_vecs.len(), n * dim);
    if n == 0 || k == 0 {
        return Ok(Vec::new());
    }
    let first = &flat_vecs[..dim];
    if flat_vecs[dim..].chunks_exact(dim).all(|row| row == first) {
        let centroid = kernel.centroid_mean(std::iter::once(first), 2)?;
        return Ok(centroid.components().to_vec());
    }
    if n <= k {
        // Every row already forms an exact 0-distortion cluster; return canonical per-row
        // centroids in `O(n * dim)` instead of running `O(n^2 * dim)` flat Lloyd.
        let mut out = Vec::with_capacity(flat_vecs.len());
        for (i, row) in flat_vecs.chunks_exact(dim).enumerate() {
            if i.is_multiple_of(256) {
                check()?;
            }
            let centroid = kernel.centroid_mean(std::iter::once(row), 2)?;
            out.extend_from_slice(centroid.components());
        }
        return Ok(out);
    }
    if k <= 64 {
        return train_centers_flat(kernel, flat_vecs, k, max_iters, parallelism, check);
    }

    let super_k = (k as f64).sqrt().ceil().clamp(2.0, 256.0) as usize;
    let stride = (n / (super_k * SUPER_SAMPLES_PER_CENTER).max(1)).max(1);
    let super_sample_len = n.div_ceil(stride);
    let mut super_sample = Vec::with_capacity(super_sample_len.saturating_mul(dim));
    for i in (0..n).step_by(stride) {
        super_sample.extend_from_slice(&flat_vecs[i * dim..(i + 1) * dim]);
    }
    let super_centers = train_centers_flat(
        kernel,
        &super_sample,
        super_k,
        max_iters,
        parallelism,
        check,
    )?;
    let actual_super_k = super_centers.len() / dim;

    let mut super_labels = vec![0_usize; n];
    let vecs_max_abs = max_abs_finite(flat_vecs);
    let use_f32_super = safe_for_f32_pair(kernel, vecs_max_abs, max_abs_finite(&super_centers));
    assign_nearest_parallel(
        kernel,
        flat_vecs,
        &super_centers,
        use_f32_super,
        parallelism,
        &mut super_labels,
        check,
    )?;

    let mut raw_buckets: Vec<Vec<usize>> = vec![Vec::new(); actual_super_k];
    for (idx, &label) in super_labels.iter().enumerate() {
        raw_buckets[label].push(idx);
    }
    let mut buckets: Vec<Vec<usize>> = Vec::with_capacity(actual_super_k);
    let mut bucket_super_centers = Vec::with_capacity(super_centers.len());
    for (b_idx, bucket) in raw_buckets.into_iter().enumerate() {
        if !bucket.is_empty() {
            buckets.push(bucket);
            bucket_super_centers.extend_from_slice(&super_centers[b_idx * dim..(b_idx + 1) * dim]);
        }
    }
    let total_entries: usize = buckets.iter().map(Vec::len).sum();
    if buckets.is_empty() || total_entries == 0 {
        return Ok(super_centers);
    }
    if buckets.len() == 1 {
        // Every point collapsed into one super-bucket (e.g., an exact-duplicate majority spike
        // or tightly clustered near-duplicates). Peel off any >= 50% exact mode in `O(n * dim)`
        // and recurse on the remainder; otherwise bound flat clustering at `<= 64` centers so
        // post-`i8` collapse salting finishes in `O(n * dim)` without an `O(n * k * dim)` stall.
        let mut cand = 0_usize;
        let mut votes = 1_usize;
        for i in 1..n {
            if flat_vecs[i * dim..(i + 1) * dim] == flat_vecs[cand * dim..(cand + 1) * dim] {
                votes += 1;
            } else if votes == 0 {
                cand = i;
                votes = 1;
            } else {
                votes -= 1;
            }
        }
        let cand_row = &flat_vecs[cand * dim..(cand + 1) * dim];
        let matches = flat_vecs
            .chunks_exact(dim)
            .filter(|&row| row == cand_row)
            .count();
        if matches >= n / 2 && matches < n {
            let mut out = kernel
                .centroid_mean(std::iter::once(cand_row), 2)?
                .components()
                .to_vec();
            if k > 1 {
                let mut rest = Vec::with_capacity((n - matches).saturating_mul(dim));
                for row in flat_vecs.chunks_exact(dim) {
                    if row != cand_row {
                        rest.extend_from_slice(row);
                    }
                }
                let sub = train_centers_hierarchical_flat(
                    kernel,
                    &rest,
                    (k - 1).min(n - matches),
                    max_iters,
                    parallelism,
                    check,
                )?;
                out.extend_from_slice(&sub);
            }
            return Ok(out);
        }
        return train_centers_flat(kernel, flat_vecs, k.min(64), max_iters, parallelism, check);
    }

    // Allocate sub-cluster counts `>= 1` proportionally so `sum(sub_k) == k`.
    let mut sub_ks: Vec<usize> = buckets
        .iter()
        .map(|b| ((b.len() * k) / total_entries).clamp(1, b.len()))
        .collect();
    let mut current_sum: usize = sub_ks.iter().sum();
    while current_sum != k {
        let dec = current_sum > k;
        let Some(idx) = sub_ks
            .iter()
            .enumerate()
            .filter(|&(i, &sk)| if dec { sk > 1 } else { sk < buckets[i].len() })
            .max_by_key(|&(i, &sk)| {
                if dec {
                    (sk, buckets[i].len())
                } else {
                    (buckets[i].len() / (sk + 1), 0)
                }
            })
            .map(|(i, _)| i)
        else {
            break;
        };
        if dec {
            sub_ks[idx] -= 1;
            current_sum -= 1;
        } else {
            sub_ks[idx] += 1;
            current_sum += 1;
        }
    }

    let mut flat_centers = Vec::with_capacity(current_sum.saturating_mul(dim));
    let mut bucket_center_ranges = Vec::with_capacity(buckets.len());
    let mut bucket_vecs = Vec::new();
    for (bucket, sub_k) in buckets.into_iter().zip(sub_ks) {
        check()?;
        let start_center = flat_centers.len() / dim;
        let first_b = &flat_vecs[bucket[0] * dim..(bucket[0] + 1) * dim];
        let bucket_identical = bucket[1..]
            .iter()
            .all(|&i| &flat_vecs[i * dim..(i + 1) * dim] == first_b);
        if sub_k == 1 || bucket_identical {
            let centroid = if bucket_identical {
                kernel.centroid_mean(std::iter::once(first_b), 2)?
            } else {
                kernel.centroid_mean(
                    bucket.iter().map(|&i| &flat_vecs[i * dim..(i + 1) * dim]),
                    2,
                )?
            };
            flat_centers.extend_from_slice(centroid.components());
        } else {
            bucket_vecs.clear();
            bucket_vecs.reserve(bucket.len().saturating_mul(dim));
            for &i in &bucket {
                bucket_vecs.extend_from_slice(&flat_vecs[i * dim..(i + 1) * dim]);
            }
            // Recurse when a skewed super-bucket still needs `> 64` centers (`sub_k < k`
            // strictly since `buckets.len() >= 2`), keeping work `O(N * sqrt(k) * dim)`.
            let sub = if sub_k > 64 {
                train_centers_hierarchical_flat(
                    kernel,
                    &bucket_vecs,
                    sub_k,
                    max_iters,
                    parallelism,
                    check,
                )?
            } else {
                train_centers_flat(kernel, &bucket_vecs, sub_k, max_iters, parallelism, check)?
            };
            flat_centers.extend_from_slice(&sub);
        }
        let end_center = flat_centers.len() / dim;
        bucket_center_ranges.push(start_center..end_center);
    }

    // Refine hierarchical centers across bucket boundaries with 2 global Lloyd passes when
    // every bucket's candidate list stays bounded (`<= 1,024`).
    let actual_k = flat_centers.len() / dim;
    let max_bucket_centers = bucket_center_ranges
        .iter()
        .map(std::ops::Range::len)
        .max()
        .unwrap_or(0);
    if actual_k <= EXACT_GLOBAL_LLOYD_MAX_K {
        run_lloyd_passes_flat(
            kernel,
            flat_vecs,
            vecs_max_abs,
            &mut flat_centers,
            LloydParams {
                max_iters: GLOBAL_LLOYD_ITERS,
                parallelism,
                revival: RevivalPolicy::Starved,
            },
            check,
        )?;
    } else if max_bucket_centers <= 1_024 {
        run_super_lloyd_passes_flat(
            kernel,
            flat_vecs,
            vecs_max_abs,
            &bucket_super_centers,
            &bucket_center_ranges,
            &mut flat_centers,
            GLOBAL_LLOYD_ITERS,
            parallelism,
            check,
        )?;
    }
    Ok(flat_centers)
}

/// Flat K-means training profile: each variant fixes both the seeding strategy and the
/// Lloyd revival policy, because the two are tuned together for their clustering role.
#[derive(Clone, Copy)]
pub(crate) enum ClusteringProfile {
    /// Coarse clustering (`ShardPlan`, super-centers, leaf-neighbor buckets): deterministic
    /// uniform without-replacement `xxh3_64` seeding (density-proportional, avoids
    /// outlier-heavy seeds) with [`RevivalPolicy::Starved`] revival.
    Coarse,
    /// Recursive leaf splits: deterministic farthest-first seeding (balanced fill) with
    /// [`RevivalPolicy::EmptyOnly`] revival so genuine small leaf clusters remain intact.
    LeafSplit,
}

/// Deterministic uniform seeding plus flat `f32` Lloyd training with exact `f64`
/// centroid means and starved-cluster revival (bit-identical across thread counts and ISAs).
pub(crate) fn train_centers_flat(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    k: usize,
    max_iters: usize,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<f32>> {
    train_centers_flat_with_profile(
        kernel,
        flat_vecs,
        k,
        max_iters,
        parallelism,
        ClusteringProfile::Coarse,
        check,
    )
}

/// Trains `k` flat centroids with the profile's deterministic seeding followed by
/// flat `f32` Lloyd passes with exact `f64` centroid updates and the profile's revival policy.
pub(crate) fn train_centers_flat_with_profile(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    k: usize,
    max_iters: usize,
    parallelism: usize,
    profile: ClusteringProfile,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<f32>> {
    let dim = kernel.dimension();
    let n = flat_vecs.len() / dim;
    debug_assert_eq!(flat_vecs.len(), n * dim);
    if n == 0 || k == 0 {
        return Ok(Vec::new());
    }

    let vecs_max_abs = max_abs_finite(flat_vecs);
    let mut flat_seeds = Vec::with_capacity(k.saturating_mul(dim));
    let revival_policy = match profile {
        ClusteringProfile::Coarse => {
            let mut keyed: Vec<(u64, usize)> = (0..n)
                .map(|i| {
                    let mut key = [0_u8; 32];
                    key[..8].copy_from_slice(&UNIFORM_SEED_DOMAIN.to_le_bytes());
                    key[8..16].copy_from_slice(&(i as u64).to_le_bytes());
                    key[16..24].copy_from_slice(&(n as u64).to_le_bytes());
                    key[24..32].copy_from_slice(&(k as u64).to_le_bytes());
                    (xxh3_64(&key), i)
                })
                .collect();
            let draw = k.min(n);
            if draw < n {
                keyed.select_nth_unstable(draw);
                keyed.truncate(draw);
            }
            keyed.sort_unstable();
            for &(_, idx) in &keyed {
                flat_seeds.extend_from_slice(&flat_vecs[idx * dim..(idx + 1) * dim]);
            }
            for extra in draw..k {
                let idx = keyed[extra % draw].1;
                flat_seeds.extend_from_slice(&flat_vecs[idx * dim..(idx + 1) * dim]);
            }
            RevivalPolicy::Starved
        }
        ClusteringProfile::LeafSplit => {
            let center = kernel.centroid_mean(flat_vecs.chunks_exact(dim), 2)?;
            let center_use_f32 =
                safe_for_f32_pair(kernel, vecs_max_abs, max_abs_finite(center.components()));
            let seed_use_f32 = safe_for_f32_pair(kernel, vecs_max_abs, vecs_max_abs);
            let mut dists = vec![0.0_f64; n];
            let mut min_dists = vec![f64::INFINITY; n];
            for seed_idx in 0..k {
                if seed_idx.is_multiple_of(16) {
                    check()?;
                }
                if seed_idx == 0 {
                    distances_to_center_flat(
                        kernel,
                        flat_vecs,
                        center.components(),
                        center_use_f32,
                        &mut dists,
                    );
                } else {
                    let prev = &flat_seeds[(seed_idx - 1) * dim..seed_idx * dim];
                    distances_to_center_flat(kernel, flat_vecs, prev, seed_use_f32, &mut dists);
                }
                let mut farthest = 0_usize;
                let mut max_d = f64::NEG_INFINITY;
                for (i, (min_d, &d)) in min_dists.iter_mut().zip(&dists).enumerate() {
                    *min_d = if seed_idx <= 1 { d } else { min_d.min(d) };
                    if compare_finite(*min_d, max_d).is_gt() {
                        max_d = *min_d;
                        farthest = i;
                    }
                }
                flat_seeds.extend_from_slice(&flat_vecs[farthest * dim..(farthest + 1) * dim]);
            }
            RevivalPolicy::EmptyOnly
        }
    };

    run_lloyd_passes_flat(
        kernel,
        flat_vecs,
        vecs_max_abs,
        &mut flat_seeds,
        LloydParams {
            max_iters,
            parallelism,
            revival: revival_policy,
        },
        check,
    )?;
    Ok(flat_seeds)
}

fn assign_nearest_parallel(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    flat_centers: &[f32],
    use_f32: bool,
    parallelism: usize,
    labels: &mut [usize],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    let dim = kernel.dimension();
    let k = flat_centers.len() / dim;
    let assign_slice = |row_base: usize, dst_slice: &mut [usize]| -> Result<()> {
        const CHECK_ROWS: usize = 256;
        for base in (0..dst_slice.len()).step_by(CHECK_ROWS) {
            check()?;
            let len = (dst_slice.len() - base).min(CHECK_ROWS);
            let g_start = row_base + base;
            nearest_centers_flat(
                kernel,
                &flat_vecs[g_start * dim..(g_start + len) * dim],
                flat_centers,
                use_f32,
                &mut dst_slice[base..base + len],
            );
        }
        Ok(())
    };
    assign_rows_parallel(labels, k, dim, parallelism, assign_slice)
}

/// Runs `assign(row_base, rows)` over all of `labels`, fanned out across scoped threads
/// when `labels.len() * candidates * dim` reaches `PARALLEL_ASSIGN_MIN_OPS`.
///
/// Rows split into contiguous chunks and each label depends only on its own row, so labels
/// are identical for every worker count. Every chunk is joined before the first error in
/// chunk order is returned.
pub(super) fn assign_rows_parallel(
    labels: &mut [usize],
    candidates: usize,
    dim: usize,
    parallelism: usize,
    assign: impl Fn(usize, &mut [usize]) -> Result<()> + Sync,
) -> Result<()> {
    let n = labels.len();
    let workers = if n.saturating_mul(candidates).saturating_mul(dim) >= PARALLEL_ASSIGN_MIN_OPS {
        parallelism.max(1).min((n / 64).max(1))
    } else {
        1
    };
    if workers <= 1 {
        return assign(0, labels);
    }
    // `workers > 1` implies `n >= 128`, so the first chunk is non-empty and fits.
    let chunk_rows = n.div_ceil(workers);
    let (first, rest) = labels.split_at_mut(chunk_rows);
    let assign = &assign;
    std::thread::scope(|scope| {
        let handles: Vec<_> = rest
            .chunks_mut(chunk_rows)
            .enumerate()
            .map(|(idx, rows)| scope.spawn(move || assign((idx + 1) * chunk_rows, rows)))
            .collect();
        let mut first_err = assign(0, first).err();
        for handle in handles {
            let res = handle.join().map_err(|_| Error::new(ErrorKind::Other))?;
            if first_err.is_none() {
                first_err = res.err();
            }
        }
        first_err.map_or(Ok(()), Err)
    })
}

/// Underpopulated-cluster revival policy during Lloyd centroid updates.
#[derive(Clone, Copy)]
enum RevivalPolicy {
    /// Revive only strictly empty clusters (`count == 0`).
    /// Used by recursive leaf splits ([`ClusteringProfile::LeafSplit`]) so genuine small leaf clusters remain intact.
    EmptyOnly,
    /// Revive empty clusters (`count == 0`) and outlier-starved clusters
    /// (`count < max(2, floor(0.2 * n / k))` when `n >= 2 * k`) by splitting dense donors.
    Starved,
}

/// Execution parameters for a bounded Lloyd refinement pass.
#[derive(Clone, Copy)]
struct LloydParams {
    max_iters: usize,
    parallelism: usize,
    revival: RevivalPolicy,
}

fn starved_threshold(n: usize, k: usize, policy: RevivalPolicy) -> usize {
    match policy {
        RevivalPolicy::EmptyOnly => 1,
        RevivalPolicy::Starved => {
            if k == 0 || n < k.saturating_mul(2) {
                1
            } else {
                (n / k.saturating_mul(STARVED_CLUSTER_DIVISOR)).max(2)
            }
        }
    }
}

/// Deterministic donor-split revival request for one non-final Lloyd round.
///
/// Callers pass `None` on the final round so every non-empty returned centroid stays an
/// exact `f64` mean.
struct Revival<'a> {
    /// Lloyd round index, mixed into the donor-selection hash.
    iter: usize,
    policy: RevivalPolicy,
    /// Disjoint center ranges; each underpopulated cluster draws its donor from its own
    /// range (`[0..k]` for global revival, super-bucket ranges in the hierarchical pass).
    scopes: &'a [std::ops::Range<usize>],
}

/// Reusable `O(dim)` CSR centroid recomputation workspace for Lloyd iterations.
struct LloydCsrWorkspace {
    counts: Vec<usize>,
    offsets: Vec<usize>,
    write_pos: Vec<usize>,
    order: Vec<usize>,
    sum: Vec<f64>,
    revived_prev: bool,
}

impl LloydCsrWorkspace {
    fn new(n: usize, k: usize, dim: usize) -> Self {
        Self {
            counts: vec![0_usize; k],
            offsets: vec![0_usize; k + 1],
            write_pos: vec![0_usize; k],
            order: vec![0_usize; n],
            sum: vec![0.0_f64; dim],
            revived_prev: false,
        }
    }

    /// Recomputes non-empty cluster centroids in exact `f64` ascending-sample order
    /// and optionally revives empty/starved clusters via deterministic donor-split perturbation.
    ///
    /// Returns `Ok(false)` once assignments stabilize (first restoring exact `f64`
    /// means if the prior round perturbed any donor whose points did not separate).
    fn update_centroids(
        &mut self,
        kernel: &VectorKernel,
        flat_vecs: &[f32],
        labels: &[usize],
        previous: &mut [usize],
        flat_centers: &mut [f32],
        revival: Option<Revival<'_>>,
    ) -> Result<bool> {
        let dim = kernel.dimension();
        let k = self.counts.len();
        self.counts.fill(0);
        let mut changed = false;
        for (i, &label) in labels.iter().enumerate() {
            changed |= previous[i] != label;
            previous[i] = label;
            self.counts[label] += 1;
        }
        if !changed && !self.revived_prev {
            return Ok(false);
        }

        let mut offset = 0_usize;
        for label in 0..k {
            self.offsets[label] = offset;
            offset += self.counts[label];
        }
        self.offsets[k] = offset;
        self.write_pos[..k].copy_from_slice(&self.offsets[..k]);
        for (i, &label) in labels.iter().enumerate() {
            let slot = self.write_pos[label];
            self.order[slot] = i;
            self.write_pos[label] = slot + 1;
        }
        for label in 0..k {
            let start = self.offsets[label];
            let end = self.offsets[label + 1];
            if start == end {
                continue;
            }
            self.sum.fill(0.0);
            for &i in &self.order[start..end] {
                add_to_centroid_sum(&mut self.sum, &flat_vecs[i * dim..(i + 1) * dim]);
            }
            let centroid = kernel.finish_centroid_mean(&self.sum, end - start, 2)?;
            flat_centers[label * dim..(label + 1) * dim].copy_from_slice(centroid.components());
        }

        if !changed {
            self.revived_prev = false;
            return Ok(false);
        }

        self.revived_prev = match revival {
            None => false,
            Some(revival) => self.revive_underpopulated_in_scopes(
                kernel,
                flat_vecs,
                flat_centers,
                revival.scopes,
                revival.iter,
                revival.policy,
            )?,
        };
        Ok(true)
    }

    /// Revives empty and (under [`RevivalPolicy::Starved`]) outlier-starved clusters
    /// in each donor scope by deterministically splitting dense donors without replacement.
    fn revive_underpopulated_in_scopes(
        &self,
        kernel: &VectorKernel,
        flat_vecs: &[f32],
        flat_centers: &mut [f32],
        scopes: &[std::ops::Range<usize>],
        iter: usize,
        policy: RevivalPolicy,
    ) -> Result<bool> {
        let needs_revival = scopes.iter().any(|scope| {
            let scope_n: usize = scope.clone().map(|c| self.counts[c]).sum();
            let thresh = starved_threshold(scope_n, scope.len(), policy);
            scope.clone().any(|c| self.counts[c] < thresh)
        });
        if !needs_revival {
            return Ok(false);
        }

        let dim = kernel.dimension();
        let k = self.counts.len();
        let mut donor_used = vec![false; k];
        let mut donor_buf = vec![0.0_f32; dim];
        let mut dead_buf = vec![0.0_f32; dim];
        let mut revived_any = false;

        for scope in scopes {
            let scope_n: usize = scope.clone().map(|c| self.counts[c]).sum();
            let thresh = starved_threshold(scope_n, scope.len(), policy);
            let donor_floor = thresh.saturating_mul(2).max(2);

            let mut revive_one = |target: usize, min_donor_count: usize| -> Result<bool> {
                let mut attempt = 0_usize;
                loop {
                    let Some(donor) = self.pick_revival_donor(
                        &donor_used,
                        scope.clone(),
                        iter,
                        target,
                        attempt,
                        min_donor_count,
                    ) else {
                        return Ok(false);
                    };
                    donor_used[donor] = true;
                    attempt += 1;

                    let members = &self.order[self.offsets[donor]..self.offsets[donor + 1]];
                    let donor_center = &flat_centers[donor * dim..(donor + 1) * dim];
                    if split_donor_centroid(
                        kernel,
                        donor_center,
                        flat_vecs,
                        members,
                        &mut donor_buf,
                        &mut dead_buf,
                    )? {
                        flat_centers[donor * dim..(donor + 1) * dim].copy_from_slice(&donor_buf);
                        flat_centers[target * dim..(target + 1) * dim].copy_from_slice(&dead_buf);
                        return Ok(true);
                    }
                }
            };

            // Pass 1: revive strictly empty clusters (`count == 0`), preferring dense
            // donors (`>= donor_floor`) and falling back to any splittable donor (`>= 2`).
            let mut empty_exhausted = false;
            for dead in scope.clone() {
                if self.counts[dead] != 0 || empty_exhausted {
                    continue;
                }
                let mut revived = revive_one(dead, donor_floor)?;
                if !revived && donor_floor > 2 {
                    revived = revive_one(dead, 2)?;
                }
                if revived {
                    revived_any = true;
                } else {
                    empty_exhausted = true;
                }
            }

            // Pass 2: revive starved outlier clusters (`0 < count < thresh`), strictly
            // requiring dense donors (`>= 2 * thresh`) so splitting never cannibalizes
            // barely-live clusters.
            if thresh <= 1 {
                continue;
            }
            let mut starved_exhausted = false;
            for starved in scope.clone() {
                let count = self.counts[starved];
                if count == 0 || count >= thresh || starved_exhausted {
                    continue;
                }
                if revive_one(starved, donor_floor)? {
                    revived_any = true;
                } else {
                    starved_exhausted = true;
                }
            }
        }
        Ok(revived_any)
    }

    fn pick_revival_donor(
        &self,
        donor_used: &[bool],
        scope: std::ops::Range<usize>,
        iter: usize,
        target: usize,
        attempt: usize,
        min_donor_count: usize,
    ) -> Option<usize> {
        let mut total_weight = 0_u64;
        for d in scope.clone() {
            if !donor_used[d] && self.counts[d] >= min_donor_count {
                total_weight += (self.counts[d] - 1) as u64;
            }
        }
        if total_weight == 0 {
            return None;
        }
        let mut key = [0_u8; 48];
        key[..8].copy_from_slice(&REVIVE_SEED.to_le_bytes());
        key[8..16].copy_from_slice(&(iter as u64).to_le_bytes());
        key[16..24].copy_from_slice(&(target as u64).to_le_bytes());
        key[24..32].copy_from_slice(&(attempt as u64).to_le_bytes());
        key[32..40].copy_from_slice(&(self.order.len() as u64).to_le_bytes());
        key[40..48].copy_from_slice(&(self.counts.len() as u64).to_le_bytes());
        let target_weight = xxh3_64(&key) % total_weight;
        let mut acc = 0_u64;
        for d in scope {
            if !donor_used[d] && self.counts[d] >= min_donor_count {
                acc += (self.counts[d] - 1) as u64;
                if acc > target_weight {
                    return Some(d);
                }
            }
        }
        None
    }
}

/// Splits one non-degenerate donor centroid into two distinct child centroids
/// `(donor_buf, dead_buf)` via alternating-sign multiplicative perturbation
/// (`c * (1 +/- 2^-7)`), normalizing both children for Cosine and falling back
/// to the farthest distinct donor member when perturbation collapses (for example,
/// on zero centroids or axis-aligned Cosine vectors).
///
/// Returns `Ok(false)` when every member of the donor cluster is identical and
/// the cluster cannot be meaningfully split.
fn split_donor_centroid(
    kernel: &VectorKernel,
    donor_center: &[f32],
    flat_vecs: &[f32],
    members: &[usize],
    donor_buf: &mut [f32],
    dead_buf: &mut [f32],
) -> Result<bool> {
    let dim = kernel.dimension();
    debug_assert!(members.len() >= 2);
    let first = &flat_vecs[members[0] * dim..(members[0] + 1) * dim];
    if members[1..]
        .iter()
        .all(|&m| &flat_vecs[m * dim..(m + 1) * dim] == first)
    {
        return Ok(false);
    }

    for (i, &c) in donor_center.iter().enumerate() {
        let x = f64::from(c);
        let sign = if i & 1 == 0 { 1.0 } else { -1.0 };
        let hi = (x * (1.0 + sign * REVIVE_PERTURB_DELTA)) as f32;
        let lo = (x * (1.0 - sign * REVIVE_PERTURB_DELTA)) as f32;
        if hi.is_finite() && lo.is_finite() {
            dead_buf[i] = hi;
            donor_buf[i] = lo;
        } else {
            // Extreme magnitudes near `f32::MAX`: shrink slightly toward zero so
            // both children remain finite while preserving alternating polarity.
            let (s_dead, s_donor) = if sign > 0.0 {
                (1.0 - REVIVE_PERTURB_DELTA, 1.0 - 2.0 * REVIVE_PERTURB_DELTA)
            } else {
                (1.0 - 2.0 * REVIVE_PERTURB_DELTA, 1.0 - REVIVE_PERTURB_DELTA)
            };
            dead_buf[i] = (x * s_dead) as f32;
            donor_buf[i] = (x * s_donor) as f32;
        }
    }

    if kernel.is_cosine() {
        kernel.normalize_centroid_in_place(donor_buf)?;
        kernel.normalize_centroid_in_place(dead_buf)?;
    }

    if donor_buf != dead_buf {
        return Ok(true);
    }

    // Perturbation collapsed (for example zero centroid or axis-aligned Cosine):
    // keep `donor_center` intact and seed the dead cluster with the farthest
    // distinct member in deterministic ascending-sample order.
    let mut best_member: Option<usize> = None;
    let mut best_dist = f64::NEG_INFINITY;
    for &m in members {
        let row = &flat_vecs[m * dim..(m + 1) * dim];
        if row == donor_center {
            continue;
        }
        let d = kernel.placement_distance_f64(row, donor_center);
        if best_member.is_none() || compare_finite(d, best_dist).is_gt() {
            best_dist = d;
            best_member = Some(m);
        }
    }
    let Some(chosen) = best_member else {
        return Ok(false);
    };
    donor_buf.copy_from_slice(donor_center);
    dead_buf.copy_from_slice(&flat_vecs[chosen * dim..(chosen + 1) * dim]);
    Ok(true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared Lloyd pass loop binds kernel, vectors, centers, iteration cap, revival policy/scopes, cancellation, and assignment callback"
)]
fn run_lloyd_loop(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    flat_centers: &mut [f32],
    max_iters: usize,
    revival_policy: RevivalPolicy,
    revival_scopes: &[std::ops::Range<usize>],
    check: &(dyn Fn() -> Result<()> + Sync),
    mut assign: impl FnMut(&[f32], &mut [usize]) -> Result<()>,
) -> Result<()> {
    let dim = kernel.dimension();
    let n = flat_vecs.len() / dim;
    let k = flat_centers.len() / dim;
    if n == 0 || k == 0 || max_iters == 0 {
        return Ok(());
    }
    let mut labels = vec![0_usize; n];
    let mut previous = vec![usize::MAX; n];
    let mut csr = LloydCsrWorkspace::new(n, k, dim);
    for iter in 0..max_iters {
        check()?;
        assign(flat_centers, &mut labels)?;
        let revival = (iter + 1 < max_iters).then_some(Revival {
            iter,
            policy: revival_policy,
            scopes: revival_scopes,
        });
        if !csr.update_centroids(
            kernel,
            flat_vecs,
            &labels,
            &mut previous,
            flat_centers,
            revival,
        )? {
            break;
        }
    }
    Ok(())
}

fn run_lloyd_passes_flat(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    vecs_max_abs: f32,
    flat_centers: &mut [f32],
    params: LloydParams,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    let global_scope = 0..(flat_centers.len() / kernel.dimension());
    run_lloyd_loop(
        kernel,
        flat_vecs,
        flat_centers,
        params.max_iters,
        params.revival,
        std::slice::from_ref(&global_scope),
        check,
        |centers, labels| {
            let use_f32 = safe_for_f32_pair(kernel, vecs_max_abs, max_abs_finite(centers));
            assign_nearest_parallel(
                kernel,
                flat_vecs,
                centers,
                use_f32,
                params.parallelism,
                labels,
                check,
            )
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounded global Lloyd pass over >512 hierarchical centers binds kernel, vectors, super-buckets, center ranges, mutable centers, iteration cap, parallelism, and cancellation"
)]
fn run_super_lloyd_passes_flat(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    vecs_max_abs: f32,
    bucket_super_centers: &[f32],
    bucket_center_ranges: &[std::ops::Range<usize>],
    flat_centers: &mut [f32],
    max_iters: usize,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    const PROBE_BUCKETS: usize = 4;
    let b_count = bucket_center_ranges.len();
    if b_count == 0 {
        return Ok(());
    }
    let dim = kernel.dimension();
    let use_f32_super =
        safe_for_f32_pair(kernel, vecs_max_abs, max_abs_finite(bucket_super_centers));
    run_lloyd_loop(
        kernel,
        flat_vecs,
        flat_centers,
        max_iters,
        RevivalPolicy::Starved,
        bucket_center_ranges,
        check,
        |centers, labels| {
            let use_f32 =
                use_f32_super && safe_for_f32_pair(kernel, vecs_max_abs, max_abs_finite(centers));
            assign_rows_parallel(labels, b_count, dim, parallelism, |row_base, dst_slice| {
                dispatch_clustering_metric!(kernel, use_f32, |dist| {
                    assign_super_lloyd_slice_with::<PROBE_BUCKETS, _>(
                        dim,
                        flat_vecs,
                        row_base,
                        bucket_super_centers,
                        centers,
                        bucket_center_ranges,
                        dst_slice,
                        check,
                        dist,
                    )
                })
            })
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "monomorphized super-bucket Lloyd row assignment keeps each row hot in L1 across bucket probing and fine center scoring"
)]
fn assign_super_lloyd_slice_with<const PROBE_BUCKETS: usize, S: DistScalar>(
    dim: usize,
    flat_vecs: &[f32],
    row_base: usize,
    bucket_super_centers: &[f32],
    centers: &[f32],
    bucket_center_ranges: &[std::ops::Range<usize>],
    dst_slice: &mut [usize],
    check: &(dyn Fn() -> Result<()> + Sync),
    dist: impl Fn(&[f32], &[f32]) -> S,
) -> Result<()> {
    let b_count = bucket_center_ranges.len();
    for (offset, dst) in dst_slice.iter_mut().enumerate() {
        if offset.is_multiple_of(256) {
            check()?;
        }
        let row = &flat_vecs[(row_base + offset) * dim..(row_base + offset + 1) * dim];
        let mut top = [(S::INFINITY, usize::MAX); PROBE_BUCKETS];
        for b in 0..b_count {
            let sc = &bucket_super_centers[b * dim..(b + 1) * dim];
            let d = dist(row, sc);
            if d.cmp_finite(top[PROBE_BUCKETS - 1].0).is_lt() {
                let pos = top.partition_point(|&(bd, _)| bd.cmp_finite(d).is_le());
                if pos < PROBE_BUCKETS {
                    top.copy_within(pos..PROBE_BUCKETS - 1, pos + 1);
                    top[pos] = (d, b);
                }
            }
        }
        let mut best_d = S::INFINITY;
        let mut best_c = usize::MAX;
        for &(_, b) in &top {
            if b >= b_count {
                continue;
            }
            let range = &bucket_center_ranges[b];
            for c in range.start..range.end {
                let d = dist(row, &centers[c * dim..(c + 1) * dim]);
                let ord = d.cmp_finite(best_d);
                if ord.is_lt() || (ord.is_eq() && c < best_c) {
                    best_d = d;
                    best_c = c;
                }
            }
        }
        *dst = if best_c == usize::MAX { 0 } else { best_c };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{MAX_DIMENSION, Metric};

    const SEED: [u8; 32] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d,
        0x1e, 0x1f,
    ];

    #[test]
    fn placement_f32_matches_adr_0031_reference_and_distances_to_center_flat() {
        use crate::search::test_support::reference_f32_8;
        use crate::storage::test_support::TestRng;

        let mut rng = TestRng::new(0x1357_9bdf);
        let mut next = || ((rng.next_u32() >> 8) as i32 % 2001 - 1000) as f32 / 100.0;
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            for dim in [1, 2, 7, 8, 9, 15, 16, 17, 128, 768] {
                let kernel = VectorKernel::new(dim, metric, SEED).unwrap();
                let a: [Vec<f32>; 4] = std::array::from_fn(|_| (0..dim).map(|_| next()).collect());
                let b: Vec<f32> = (0..dim).map(|_| next()).collect();
                let flat_a: Vec<f32> = a.iter().flatten().copied().collect();
                let mut f32_dists = [0.0_f64; 4];
                let mut f64_dists = [0.0_f64; 4];
                distances_to_center_flat(&kernel, &flat_a, &b, true, &mut f32_dists);
                distances_to_center_flat(&kernel, &flat_a, &b, false, &mut f64_dists);

                for (row, vec) in a.iter().enumerate() {
                    let expected = reference_f32_8(kernel.clustering_metric(), vec, &b);
                    let got = placement_distance_f32(&kernel, vec, &b);
                    assert_eq!(got.to_bits(), expected.to_bits());
                    assert_eq!(
                        placement_distance_f32(&kernel, &b, vec).to_bits(),
                        expected.to_bits()
                    );
                    assert_eq!(f32_dists[row].to_bits(), f64::from(got).to_bits());
                    assert_eq!(
                        f64_dists[row].to_bits(),
                        kernel.placement_distance_f64(vec, &b).to_bits()
                    );
                }
                if kernel.clustering_metric() == Metric::L2 {
                    assert_eq!(placement_distance_f32(&kernel, &b, &b), 0.0);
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
        assert!(safe_for_f32_pair(&kernel, 0.0, 1.0));
        assert!(!safe_for_f32_pair(&kernel, 1.0e-20_f32, 1.0));
        assert!(!safe_for_f32_pair(&kernel, 1.0, 1.0e17_f32));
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
                nearest_centers_flat(&kernel, &vecs, &centers, use_f32, &mut labels);

                for r in 0..n {
                    let row = &vecs[r * dim..(r + 1) * dim];
                    let mut scored: Vec<(f64, usize)> = (0..k)
                        .map(|c| {
                            let ctr = &centers[c * dim..(c + 1) * dim];
                            let d = if use_f32 {
                                f64::from(placement_distance_f32(&kernel, row, ctr))
                            } else {
                                kernel.placement_distance_f64(ctr, row)
                            };
                            (d, c)
                        })
                        .collect();
                    scored.sort_by(|x, y| compare_finite(x.0, y.0).then_with(|| x.1.cmp(&y.1)));
                    assert_eq!(labels[r], scored[0].1);
                    assert_eq!(
                        nearest_center_flat(&kernel, row, &centers, use_f32),
                        scored[0].1
                    );
                }
            }
        }
    }

    #[test]
    fn train_centers_parallel_assignment_is_bit_identical_to_sequential() {
        let (dim, n, k) = (64_usize, 512_usize, 8_usize);
        assert!(n * k * dim >= PARALLEL_ASSIGN_MIN_OPS);
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let kernel = VectorKernel::new(dim, metric, [11; 32]).unwrap();
            let mut flat_vecs = Vec::with_capacity(n * dim);
            for i in 0..n {
                let raw: Vec<f32> = (0..dim)
                    .map(|d| ((((i % 128) as f32) * 13.0 + d as f32 * 7.0) % 29.0) + 1.0)
                    .collect();
                flat_vecs.extend_from_slice(&kernel.preprocess(&raw).unwrap());
            }
            let seq = train_centers_flat(&kernel, &flat_vecs, k, 8, 1, &|| Ok(())).unwrap();
            assert_eq!(seq.len(), k * dim);
            for p in [2, 4, 8] {
                let par = train_centers_flat(&kernel, &flat_vecs, k, 8, p, &|| Ok(())).unwrap();
                assert_eq!(seq.len(), par.len());
                assert!(
                    seq.iter()
                        .zip(&par)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
            }
        }

        // Exercise hierarchical K-means + 2 global Lloyd passes (`k > 64`).
        let (hdim, hn, hk) = (16_usize, 640_usize, 72_usize);
        let kernel = VectorKernel::new(hdim, Metric::Cosine, [19; 32]).unwrap();
        let mut flat = Vec::with_capacity(hn * hdim);
        for i in 0..hn {
            let raw: Vec<f32> = (0..hdim)
                .map(|d| (((i * 19 + d * 11) % 37) as f32) - 18.0 + 0.5)
                .collect();
            flat.extend_from_slice(&kernel.preprocess(&raw).unwrap());
        }
        let seq_h = train_centers_hierarchical_flat(&kernel, &flat, hk, 6, 1, &|| Ok(())).unwrap();
        let par_h = train_centers_hierarchical_flat(&kernel, &flat, hk, 6, 4, &|| Ok(())).unwrap();
        assert_eq!(seq_h.len(), hk * hdim);
        assert!(
            seq_h
                .iter()
                .zip(&par_h)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }

    #[test]
    fn lloyd_revives_dead_clusters_across_metrics_and_stays_bit_deterministic() {
        let (dim, n, k) = (16_usize, 128_usize, 8_usize);
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let kernel = VectorKernel::new(dim, metric, [23; 32]).unwrap();
            let mut flat_vecs = Vec::with_capacity(n * dim);
            for i in 0..n {
                let cluster = i % 4;
                let raw: Vec<f32> = (0..dim)
                    .map(|d| {
                        let base = if d % 4 == cluster { 10.0 } else { 0.25 };
                        base + (((i * 17 + d * 13) % 31) as f32) * 0.05
                    })
                    .collect();
                flat_vecs.extend_from_slice(&kernel.preprocess(&raw).unwrap());
            }
            let vecs_max_abs = max_abs_finite(&flat_vecs);

            // Duplicate center 0 across slots 5..8 so 3 clusters start dead (`count == 0`).
            let mut init_centers = Vec::with_capacity(k * dim);
            for c in 0..5 {
                let row = (c * 7) % n;
                init_centers.extend_from_slice(&flat_vecs[row * dim..(row + 1) * dim]);
            }
            for _ in 5..k {
                init_centers.extend_from_slice(&flat_vecs[..dim]);
            }

            let mut seq = init_centers.clone();
            let mut par = init_centers;
            run_lloyd_passes_flat(
                &kernel,
                &flat_vecs,
                vecs_max_abs,
                &mut seq,
                LloydParams {
                    max_iters: 6,
                    parallelism: 1,
                    revival: RevivalPolicy::EmptyOnly,
                },
                &|| Ok(()),
            )
            .unwrap();
            run_lloyd_passes_flat(
                &kernel,
                &flat_vecs,
                vecs_max_abs,
                &mut par,
                LloydParams {
                    max_iters: 6,
                    parallelism: 4,
                    revival: RevivalPolicy::EmptyOnly,
                },
                &|| Ok(()),
            )
            .unwrap();
            assert!(
                seq.iter()
                    .zip(&par)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "revival must remain bit-identical across thread counts for {metric:?}"
            );

            let use_f32 = safe_for_f32_pair(&kernel, vecs_max_abs, max_abs_finite(&seq));
            let mut labels = vec![0_usize; n];
            nearest_centers_flat(&kernel, &flat_vecs, &seq, use_f32, &mut labels);
            let mut counts = vec![0_usize; k];
            for &l in &labels {
                counts[l] += 1;
            }
            assert!(
                counts.iter().all(|&c| c > 0),
                "expected all {k} clusters non-empty after revival for {metric:?}, got {counts:?}"
            );
            for c in 0..k {
                let center = &seq[c * dim..(c + 1) * dim];
                assert!(center.iter().all(|x| x.is_finite()));
                if metric == Metric::Cosine {
                    let norm = kernel.metric_kernel().norm_validated(center);
                    assert!(
                        (norm - 1.0).abs() < 1e-5,
                        "revived Cosine center must remain unit-normalized, got norm={norm}"
                    );
                }
                let expected = kernel
                    .centroid_mean(
                        labels.iter().enumerate().filter_map(|(i, &l)| {
                            (l == c).then_some(&flat_vecs[i * dim..(i + 1) * dim])
                        }),
                        2,
                    )
                    .unwrap();
                assert!(
                    center
                        .iter()
                        .zip(expected.components())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "final non-empty centroid must equal exact f64 cluster mean"
                );
            }
        }
    }

    #[test]
    fn lloyd_revival_handles_zero_axis_aligned_duplicates_extremes_and_bucket_scopes() {
        // 1. Symmetric L2 pairs around the origin: donor mean is exact zero vector,
        //    exercising the farthest-distinct-member fallback when multiplicative split collapses.
        let kernel_l2 = VectorKernel::new(2, Metric::L2, [31; 32]).unwrap();
        let sym_vecs = vec![-2.0_f32, 0.0, 2.0, 0.0, 0.0, -3.0, 0.0, 3.0];
        let mut sym_centers = vec![0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0];
        run_lloyd_passes_flat(
            &kernel_l2,
            &sym_vecs,
            max_abs_finite(&sym_vecs),
            &mut sym_centers,
            LloydParams {
                max_iters: 4,
                parallelism: 1,
                revival: RevivalPolicy::EmptyOnly,
            },
            &|| Ok(()),
        )
        .unwrap();
        let mut sym_labels = vec![0_usize; 4];
        nearest_centers_flat(&kernel_l2, &sym_vecs, &sym_centers, true, &mut sym_labels);
        let mut sym_counts = [0_usize; 3];
        for &l in &sym_labels {
            sym_counts[l] += 1;
        }
        assert!(sym_counts.iter().all(|&c| c > 0), "got {sym_counts:?}");

        // 2. Axis-aligned Cosine donor (`mean = [1, 0]`): normalized multiplicative split
        //    collapses back to `[1, 0]`, so fallback seeds from a distinct donor member.
        let kernel_cos = VectorKernel::new(2, Metric::Cosine, [37; 32]).unwrap();
        let cos_a = (0.2_f32).cos();
        let sin_a = (0.2_f32).sin();
        let cos_vecs = vec![cos_a, sin_a, cos_a, -sin_a, cos_a, sin_a, cos_a, -sin_a];
        let mut cos_centers = vec![1.0_f32, 0.0, 1.0, 0.0];
        run_lloyd_passes_flat(
            &kernel_cos,
            &cos_vecs,
            max_abs_finite(&cos_vecs),
            &mut cos_centers,
            LloydParams {
                max_iters: 4,
                parallelism: 1,
                revival: RevivalPolicy::EmptyOnly,
            },
            &|| Ok(()),
        )
        .unwrap();
        let mut cos_labels = vec![0_usize; 4];
        nearest_centers_flat(&kernel_cos, &cos_vecs, &cos_centers, true, &mut cos_labels);
        assert!(cos_labels.contains(&0) && cos_labels.contains(&1));

        // 3. All-duplicate cluster + extreme `f32::MAX` magnitudes stay finite and terminate cleanly.
        let dup_vecs: Vec<f32> = std::iter::repeat_n([f32::MAX / 1.001, -f32::MAX / 1.001], 6)
            .flatten()
            .chain([
                f32::MAX / 2.0,
                -f32::MAX / 2.0,
                f32::MAX / 3.0,
                -f32::MAX / 3.0,
            ])
            .collect();
        let mut dup_centers = vec![
            f32::MAX / 1.001,
            -f32::MAX / 1.001,
            f32::MAX / 2.0,
            -f32::MAX / 2.0,
            f32::MAX / 1.001,
            -f32::MAX / 1.001,
            f32::MAX / 1.001,
            -f32::MAX / 1.001,
        ];
        run_lloyd_passes_flat(
            &kernel_l2,
            &dup_vecs,
            max_abs_finite(&dup_vecs),
            &mut dup_centers,
            LloydParams {
                max_iters: 5,
                parallelism: 1,
                revival: RevivalPolicy::EmptyOnly,
            },
            &|| Ok(()),
        )
        .unwrap();
        assert!(dup_centers.iter().all(|x| x.is_finite()));

        // 4. `run_super_lloyd_passes_flat` revives dead clusters strictly within their owning
        //    super-bucket so centers never jump into another bucket's coordinates.
        let super_centers = vec![-100.0_f32, 0.0, 100.0, 0.0];
        let bucket_ranges = [0..2_usize, 2..4_usize];
        let mut b_vecs = Vec::new();
        for i in 0..8 {
            b_vecs.extend_from_slice(&[-100.0 + i as f32, (i % 3) as f32]);
        }
        for i in 0..8 {
            b_vecs.extend_from_slice(&[100.0 + i as f32, (i % 3) as f32]);
        }
        // Center 1 is dead (duplicate of center 0) inside bucket 0; bucket 1 has two live centers.
        let mut b_centers = vec![-100.0_f32, 0.0, -100.0, 0.0, 101.0, 0.0, 106.0, 2.0];
        run_super_lloyd_passes_flat(
            &kernel_l2,
            &b_vecs,
            max_abs_finite(&b_vecs),
            &super_centers,
            &bucket_ranges,
            &mut b_centers,
            3,
            2,
            &|| Ok(()),
        )
        .unwrap();
        assert!(
            b_centers[0] < -50.0 && b_centers[2] < -50.0,
            "bucket 0 centers must remain in bucket 0, got {:?}",
            &b_centers[..4]
        );
        assert!(
            b_centers[4] > 50.0 && b_centers[6] > 50.0,
            "bucket 1 centers must remain in bucket 1, got {:?}",
            &b_centers[4..]
        );
        assert_ne!(
            &b_centers[0..2],
            &b_centers[2..4],
            "dead center 1 in bucket 0 must be revived by splitting bucket 0's donor"
        );
    }

    #[test]
    fn starved_revival_breaks_outlier_skew_and_stays_bit_deterministic() {
        let (dim, n_dense, n_outliers, k) = (16_usize, 156_usize, 4_usize, 8_usize);
        let n = n_dense + n_outliers;
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let kernel = VectorKernel::new(dim, metric, [41; 32]).unwrap();
            let mut flat_vecs = Vec::with_capacity(n * dim);
            // 2 dense clusters (78 points each) on positive coordinates.
            for i in 0..n_dense {
                let cluster = i % 2;
                let raw: Vec<f32> = (0..dim)
                    .map(|d| {
                        let base = if d % 2 == cluster { 4.0 } else { 0.5 };
                        base + (((i * 23 + d * 11) % 29) as f32) * 0.12
                    })
                    .collect();
                flat_vecs.extend_from_slice(&kernel.preprocess(&raw).unwrap());
            }
            // 4 distant single-point outliers in orthogonal negative directions.
            for out_idx in 0..n_outliers {
                let mut raw = vec![0.05_f32; dim];
                raw[out_idx * 4] = -8.0;
                raw[out_idx * 4 + 1] = -6.0;
                flat_vecs.extend_from_slice(&kernel.preprocess(&raw).unwrap());
            }
            let vecs_max_abs = max_abs_finite(&flat_vecs);

            // Worst-case outlier-captured initialization: 4 outliers + 4 dense points.
            let mut init_centers = Vec::with_capacity(k * dim);
            for out_idx in 0..n_outliers {
                let row = n_dense + out_idx;
                init_centers.extend_from_slice(&flat_vecs[row * dim..(row + 1) * dim]);
            }
            for dense_idx in 0..(k - n_outliers) {
                let row = dense_idx * 17;
                init_centers.extend_from_slice(&flat_vecs[row * dim..(row + 1) * dim]);
            }

            let count_assignments = |centers: &[f32]| -> (Vec<usize>, Vec<usize>) {
                let use_f32 = safe_for_f32_pair(&kernel, vecs_max_abs, max_abs_finite(centers));
                let mut labels = vec![0_usize; n];
                nearest_centers_flat(&kernel, &flat_vecs, centers, use_f32, &mut labels);
                let mut counts = vec![0_usize; k];
                for &l in &labels {
                    counts[l] += 1;
                }
                (labels, counts)
            };

            let mut empty_only = init_centers.clone();
            run_lloyd_passes_flat(
                &kernel,
                &flat_vecs,
                vecs_max_abs,
                &mut empty_only,
                LloydParams {
                    max_iters: 8,
                    parallelism: 1,
                    revival: RevivalPolicy::EmptyOnly,
                },
                &|| Ok(()),
            )
            .unwrap();
            let (_, empty_only_counts) = count_assignments(&empty_only);
            let empty_only_singletons = empty_only_counts.iter().filter(|&&c| c == 1).count();
            assert_eq!(
                empty_only_singletons, n_outliers,
                "EmptyOnly must leave genuine small/outlier singletons intact for {metric:?}, got {empty_only_counts:?}"
            );

            let mut starved_seq = init_centers.clone();
            let mut starved_par = init_centers;
            run_lloyd_passes_flat(
                &kernel,
                &flat_vecs,
                vecs_max_abs,
                &mut starved_seq,
                LloydParams {
                    max_iters: 8,
                    parallelism: 1,
                    revival: RevivalPolicy::Starved,
                },
                &|| Ok(()),
            )
            .unwrap();
            run_lloyd_passes_flat(
                &kernel,
                &flat_vecs,
                vecs_max_abs,
                &mut starved_par,
                LloydParams {
                    max_iters: 8,
                    parallelism: 4,
                    revival: RevivalPolicy::Starved,
                },
                &|| Ok(()),
            )
            .unwrap();
            assert!(
                starved_seq
                    .iter()
                    .zip(&starved_par)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Starved revival must be bit-identical across thread counts for {metric:?}"
            );

            let (labels, starved_counts) = count_assignments(&starved_seq);
            let starved_min = starved_counts.iter().copied().min().unwrap();
            let starved_max = starved_counts.iter().copied().max().unwrap();
            let empty_only_max = empty_only_counts.iter().copied().max().unwrap();
            assert!(
                starved_min >= 2,
                "Starved revival must eliminate outlier singletons for {metric:?}, got {starved_counts:?}"
            );
            assert!(
                starved_max < empty_only_max,
                "Starved revival must reduce peak cluster size for {metric:?}: starved={starved_counts:?} vs empty_only={empty_only_counts:?}"
            );
            for c in 0..k {
                let center = &starved_seq[c * dim..(c + 1) * dim];
                assert!(center.iter().all(|x| x.is_finite()));
                let expected = kernel
                    .centroid_mean(
                        labels.iter().enumerate().filter_map(|(i, &l)| {
                            (l == c).then_some(&flat_vecs[i * dim..(i + 1) * dim])
                        }),
                        2,
                    )
                    .unwrap();
                assert!(
                    center
                        .iter()
                        .zip(expected.components())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "final centroid must equal exact f64 cluster mean for {metric:?}"
                );
            }

            // Full `train_centers_flat` (`ClusteringProfile::Coarse`) stays bit-deterministic
            // and free of outlier singletons on the same skewed input.
            let trained_seq = train_centers_flat(&kernel, &flat_vecs, k, 8, 1, &|| Ok(())).unwrap();
            let trained_par = train_centers_flat(&kernel, &flat_vecs, k, 8, 4, &|| Ok(())).unwrap();
            assert!(
                trained_seq
                    .iter()
                    .zip(&trained_par)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let (_, trained_counts) = count_assignments(&trained_seq);
            assert!(
                trained_counts.iter().all(|&c| c >= 2),
                "Coarse profile must avoid singletons for {metric:?}, got {trained_counts:?}"
            );
        }
    }

    #[test]
    fn super_lloyd_uses_exact_f64_when_magnitudes_exceed_f32_range() {
        let dim = 4;
        let kernel = VectorKernel::new(dim, Metric::L2, [0x42; 32]).unwrap();
        // Two super-buckets with 2 centers each at `1e19` scale (forces `!use_f32`).
        let super_centers: Vec<f32> = vec![
            1.0e19, 0.0, 0.0, 0.0, // bucket 0
            -1.0e19, 0.0, 0.0, 0.0, // bucket 1
        ];
        let bucket_ranges = vec![0..2, 2..4];
        let mut flat_centers: Vec<f32> = vec![
            1.0e19, 1.0e18, 0.0, 0.0, // center 0 (bucket 0)
            1.0e19, -1.0e18, 0.0, 0.0, // center 1 (bucket 0)
            -1.0e19, 1.0e18, 0.0, 0.0, // center 2 (bucket 1)
            -1.0e19, -1.0e18, 0.0, 0.0, // center 3 (bucket 1)
        ];
        // One cluster per center, 9 points each -> 36 rows to exercise strip tiling too.
        let mut flat_vecs = Vec::new();
        for c in 0..4 {
            let base = &flat_centers[c * dim..(c + 1) * dim];
            for j in 0..9 {
                let jitter = (j as f32 - 4.0) * 1.0e16;
                flat_vecs.extend_from_slice(&[base[0], base[1] + jitter, base[2], base[3]]);
            }
        }
        let vecs_max_abs = max_abs_finite(&flat_vecs);
        assert!(!safe_for_f32_pair(
            &kernel,
            vecs_max_abs,
            max_abs_finite(&super_centers)
        ));

        let mut centers_par = flat_centers.clone();
        run_super_lloyd_passes_flat(
            &kernel,
            &flat_vecs,
            vecs_max_abs,
            &super_centers,
            &bucket_ranges,
            &mut flat_centers,
            2,
            1,
            &|| Ok(()),
        )
        .unwrap();
        run_super_lloyd_passes_flat(
            &kernel,
            &flat_vecs,
            vecs_max_abs,
            &super_centers,
            &bucket_ranges,
            &mut centers_par,
            2,
            2,
            &|| Ok(()),
        )
        .unwrap();
        assert!(flat_centers.iter().all(|v| v.is_finite()));
        assert!(
            flat_centers
                .iter()
                .zip(&centers_par)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
