//! Flat row-major `f32` clustering helpers and bulk assignment drivers.
//!
//! These deterministic eight-chain `f32` assignment loops are used exclusively
//! by Bulk Build shard planning and intra-shard balanced Lloyd refinement.
//! They share [`crate::search::numeric::distance_f32_8`] (two contiguous
//! `[f32; 4]` SIMD accumulators) after gating `f32` dispatch through
//! [`safe_for_f32_pair`] so exact-zero self-distances stay in `f32`, and fall
//! back to [`VectorKernel::placement_distance_validated`] whenever magnitudes
//! fall outside the overflow/underflow-safe `f32` range.

use std::cmp::Ordering;

use crate::api::Metric;
use crate::search::numeric::{
    VectorKernel, compare_finite, distance_f32_8, distance_f32_8_l2, distance_f32_8_neg_dot,
};

/// Maximum finite component magnitude allowed for fixed-order `f32` bulk
/// distance kernels. Together with `MAX_DIMENSION = 16,384`, worst-case L2
/// sums stay bounded by `4 * (1e16)^2 * 16,384 ~= 6.6e36 << f32::MAX`.
const F32_KERNEL_MAX_ABS: f32 = 1.0e16_f32;
/// Minimum nonzero finite magnitude allowed for `f32` bulk distance kernels so
/// tiny vectors do not silently collapse to zero under squaring.
const F32_KERNEL_MIN_NONZERO_ABS: f32 = 1.0e-15_f32;
/// Maximum worst-case L2 sum (`4 * max_abs^2 * dim`) permitted in `f32`.
const F32_KERNEL_MAX_SUM_BOUND: f64 = 1.0e37;

/// Orders two finite `f32` distances so `-0.0` and `+0.0` tie cleanly.
#[inline]
pub(super) fn compare_finite_f32(left: f32, right: f32) -> Ordering {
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
/// Uses [`VectorKernel::clustering_metric`]. Callers must verify [`safe_for_f32_pair`]
/// first and fall back to [`VectorKernel::placement_distance_validated`] when inputs
/// exceed safe `f32` range.
#[inline]
pub(super) fn placement_distance_f32(kernel: &VectorKernel, a: &[f32], b: &[f32]) -> f32 {
    distance_f32_8(kernel.clustering_metric(), a, b)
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
    let k = centers.len() / dim;
    if k <= 1 {
        return 0;
    }
    if use_f32 {
        match kernel.clustering_metric() {
            Metric::L2 => nearest_center_flat_f32(dim, vec, centers, distance_f32_8_l2),
            Metric::Cosine | Metric::InnerProduct => {
                nearest_center_flat_f32(dim, vec, centers, distance_f32_8_neg_dot)
            }
        }
    } else {
        let mut best_d = f64::INFINITY;
        let mut best_idx = 0_usize;
        for (c, center) in centers.chunks_exact(dim).enumerate() {
            let d = kernel.placement_distance_validated(center, vec);
            if compare_finite(d, best_d).is_lt() {
                best_d = d;
                best_idx = c;
            }
        }
        best_idx
    }
}

fn nearest_center_flat_f32(
    dim: usize,
    vec: &[f32],
    centers: &[f32],
    dist: impl Fn(&[f32], &[f32]) -> f32,
) -> usize {
    let mut best_d = f32::INFINITY;
    let mut best_idx = 0_usize;
    for (c, center) in centers.chunks_exact(dim).enumerate() {
        let d = dist(vec, center);
        if d < best_d {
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
    if !use_f32 {
        for (row, label) in vecs.chunks_exact(dim).zip(out_labels.iter_mut()) {
            *label = nearest_center_flat(kernel, row, centers, false);
        }
        return;
    }
    match kernel.clustering_metric() {
        Metric::L2 => {
            nearest_centers_flat_f32(dim, vecs, centers, out_labels, distance_f32_8_l2);
        }
        Metric::Cosine | Metric::InnerProduct => {
            nearest_centers_flat_f32(dim, vecs, centers, out_labels, distance_f32_8_neg_dot);
        }
    }
}

fn nearest_centers_flat_f32(
    dim: usize,
    vecs: &[f32],
    centers: &[f32],
    out_labels: &mut [usize],
    dist: impl Fn(&[f32], &[f32]) -> f32,
) {
    const ROW_TILE: usize = 32;
    const COL_TILE: usize = 32;
    let n = out_labels.len();
    let k = centers.len() / dim;
    for r_start in (0..n).step_by(ROW_TILE) {
        let r_end = (r_start + ROW_TILE).min(n);
        let strip = r_end - r_start;
        let mut best_d = [f32::INFINITY; ROW_TILE];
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
                    if d < bd {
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

/// Finds the top two nearest center indices for each row in flat `vecs` (`n * dim`)
/// under [`VectorKernel::clustering_metric`], breaking ties by lowest center index.
/// Unused second slots hold `usize::MAX`.
pub(super) fn top2_centers_flat(
    kernel: &VectorKernel,
    vecs: &[f32],
    centers: &[f32],
    use_f32: bool,
    out_top2: &mut [[usize; 2]],
) {
    let dim = kernel.dimension();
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
        for (row, slot) in vecs.chunks_exact(dim).zip(out_top2.iter_mut()) {
            let mut best1 = (f64::INFINITY, usize::MAX);
            let mut best2 = (f64::INFINITY, usize::MAX);
            for (c, center) in centers.chunks_exact(dim).enumerate() {
                let d = kernel.placement_distance_validated(center, row);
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
    match kernel.clustering_metric() {
        Metric::L2 => {
            top2_centers_flat_f32(dim, vecs, centers, out_top2, distance_f32_8_l2);
        }
        Metric::Cosine | Metric::InnerProduct => {
            top2_centers_flat_f32(dim, vecs, centers, out_top2, distance_f32_8_neg_dot);
        }
    }
}

fn top2_centers_flat_f32(
    dim: usize,
    vecs: &[f32],
    centers: &[f32],
    out_top2: &mut [[usize; 2]],
    dist: impl Fn(&[f32], &[f32]) -> f32,
) {
    const ROW_TILE: usize = 32;
    const COL_TILE: usize = 32;
    let n = out_top2.len();
    let k = centers.len() / dim;

    for r_start in (0..n).step_by(ROW_TILE) {
        let r_end = (r_start + ROW_TILE).min(n);
        let strip = r_end - r_start;
        let mut b1d = [f32::INFINITY; ROW_TILE];
        let mut b1i = [usize::MAX; ROW_TILE];
        let mut b2d = [f32::INFINITY; ROW_TILE];
        let mut b2i = [usize::MAX; ROW_TILE];

        for c_start in (0..k).step_by(COL_TILE) {
            let c_end = (c_start + COL_TILE).min(k);
            let col_centers = &centers[c_start * dim..c_end * dim];
            for local_r in 0..strip {
                let row = &vecs[(r_start + local_r) * dim..(r_start + local_r + 1) * dim];
                let (mut d1, mut i1) = (b1d[local_r], b1i[local_r]);
                let (mut d2, mut i2) = (b2d[local_r], b2i[local_r]);
                for (offset, center) in col_centers.chunks_exact(dim).enumerate() {
                    let d = dist(row, center);
                    push_top2_f32(d, c_start + offset, &mut d1, &mut i1, &mut d2, &mut i2);
                }
                b1d[local_r] = d1;
                b1i[local_r] = i1;
                b2d[local_r] = d2;
                b2i[local_r] = i2;
            }
        }
        for local_r in 0..strip {
            out_top2[r_start + local_r] = [b1i[local_r], b2i[local_r]];
        }
    }
}

/// Finds the nearest center index among the union of two candidate index lists
/// under [`VectorKernel::clustering_metric`], breaking exact distance ties by
/// lowest center index.
pub(super) fn nearest_center_from_two_lists(
    kernel: &VectorKernel,
    vec: &[f32],
    centers: &[f32],
    list0: &[u32],
    list1: &[u32],
    use_f32: bool,
) -> u32 {
    let dim = kernel.dimension();
    if use_f32 {
        match kernel.clustering_metric() {
            Metric::L2 => nearest_center_from_two_lists_f32(
                dim,
                vec,
                centers,
                list0,
                list1,
                distance_f32_8_l2,
            ),
            Metric::Cosine | Metric::InnerProduct => nearest_center_from_two_lists_f32(
                dim,
                vec,
                centers,
                list0,
                list1,
                distance_f32_8_neg_dot,
            ),
        }
    } else {
        let mut best_d = f64::INFINITY;
        let mut best_idx = u32::MAX;
        for list in [list0, list1] {
            for &i0 in list {
                let c0 = &centers[i0 as usize * dim..(i0 as usize + 1) * dim];
                let d = kernel.placement_distance_validated(c0, vec);
                let ord = compare_finite(d, best_d);
                if ord.is_lt() || (ord.is_eq() && i0 < best_idx) {
                    best_d = d;
                    best_idx = i0;
                }
            }
        }
        if best_idx == u32::MAX { 0 } else { best_idx }
    }
}

fn nearest_center_from_two_lists_f32(
    dim: usize,
    vec: &[f32],
    centers: &[f32],
    list0: &[u32],
    list1: &[u32],
    dist: impl Fn(&[f32], &[f32]) -> f32,
) -> u32 {
    let mut best_d = f32::INFINITY;
    let mut best_idx = u32::MAX;
    for list in [list0, list1] {
        for &i0 in list {
            let c0 = &centers[i0 as usize * dim..(i0 as usize + 1) * dim];
            let d = dist(vec, c0);
            if d < best_d || (d == best_d && i0 < best_idx) {
                best_d = d;
                best_idx = i0;
            }
        }
    }
    if best_idx == u32::MAX { 0 } else { best_idx }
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
    if use_f32 {
        match kernel.clustering_metric() {
            Metric::L2 => {
                distances_to_center_flat_f32(dim, vecs, center, out_dists, distance_f32_8_l2);
            }
            Metric::Cosine | Metric::InnerProduct => {
                distances_to_center_flat_f32(dim, vecs, center, out_dists, distance_f32_8_neg_dot);
            }
        }
    } else {
        for (row, dst) in vecs.chunks_exact(dim).zip(out_dists.iter_mut()) {
            *dst = kernel.placement_distance_validated(row, center);
        }
    }
}

fn distances_to_center_flat_f32(
    dim: usize,
    vecs: &[f32],
    center: &[f32],
    out_dists: &mut [f64],
    dist: impl Fn(&[f32], &[f32]) -> f32,
) {
    for (row, dst) in vecs.chunks_exact(dim).zip(out_dists.iter_mut()) {
        *dst = f64::from(dist(row, center));
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::MAX_DIMENSION;

    const SEED: [u8; 32] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d,
        0x1e, 0x1f,
    ];

    #[test]
    fn placement_f32_matches_adr_0031_reference_and_distances_to_center_flat() {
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

        let mut state = 0x1357_9bdf_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as i32 % 2001 - 1000) as f32 / 100.0
        };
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
                        kernel.placement_distance_validated(vec, &b).to_bits()
                    );
                }
                if kernel.clustering_metric() == Metric::L2 {
                    assert_eq!(placement_distance_f32(&kernel, &b, &b), 0.0);
                }
            }
        }
    }

    #[test]
    fn placement_f32_uses_l2_for_inner_product() {
        let kernel = VectorKernel::new(3, Metric::InnerProduct, SEED).unwrap();
        assert_eq!(
            placement_distance_f32(&kernel, &[1.0, -2.0, 3.0], &[4.0, 5.0, -6.0]),
            139.0
        );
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
                let mut top2 = vec![[usize::MAX; 2]; n];
                nearest_centers_flat(&kernel, &vecs, &centers, use_f32, &mut labels);
                top2_centers_flat(&kernel, &vecs, &centers, use_f32, &mut top2);

                for r in 0..n {
                    let row = &vecs[r * dim..(r + 1) * dim];
                    let mut scored: Vec<(f64, usize)> = (0..k)
                        .map(|c| {
                            let ctr = &centers[c * dim..(c + 1) * dim];
                            let d = if use_f32 {
                                f64::from(placement_distance_f32(&kernel, row, ctr))
                            } else {
                                kernel.placement_distance_validated(ctr, row)
                            };
                            (d, c)
                        })
                        .collect();
                    scored.sort_by(|x, y| compare_finite(x.0, y.0).then_with(|| x.1.cmp(&y.1)));
                    assert_eq!(labels[r], scored[0].1);
                    assert_eq!(top2[r], [scored[0].1, scored[1].1]);
                    assert_eq!(
                        nearest_center_flat(&kernel, row, &centers, use_f32),
                        scored[0].1
                    );
                }

                let list0 = [3_u32, 7, 15, 29];
                let list1 = [0_u32, 7, 12];
                let row = &vecs[3 * dim..4 * dim];
                let got =
                    nearest_center_from_two_lists(&kernel, row, &centers, &list0, &list1, use_f32);
                let expected = list0
                    .iter()
                    .chain(&list1)
                    .copied()
                    .min_by(|&a, &b| {
                        let ca = &centers[a as usize * dim..(a as usize + 1) * dim];
                        let cb = &centers[b as usize * dim..(b as usize + 1) * dim];
                        let da = if use_f32 {
                            f64::from(placement_distance_f32(&kernel, row, ca))
                        } else {
                            kernel.placement_distance_validated(ca, row)
                        };
                        let db = if use_f32 {
                            f64::from(placement_distance_f32(&kernel, row, cb))
                        } else {
                            kernel.placement_distance_validated(cb, row)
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
}
