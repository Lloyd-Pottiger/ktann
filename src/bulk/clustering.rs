//! Flat row-major `f32` clustering kernels and bulk assignment drivers.
//!
//! These tiled, deterministic eight-chain `f32` distance kernels and flat-matrix
//! assignment loops are used exclusively by Bulk Build shard planning and
//! intra-shard balanced Lloyd refinement. Callers gate `f32` dispatch through
//! [`safe_for_f32_pair`] and fall back to [`VectorKernel::placement_distances_validated`]
//! whenever magnitudes fall outside the overflow/underflow-safe `f32` range.

use std::cmp::Ordering;

use crate::api::Metric;
use crate::search::numeric::{VectorKernel, compare_finite};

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
/// first and fall back to [`VectorKernel::placement_distances_validated`] when inputs
/// exceed safe `f32` range.
#[inline]
pub(super) fn placement_distance_f32(kernel: &VectorKernel, a: &[f32], b: &[f32]) -> f32 {
    dist_1x1_f32(kernel.clustering_metric(), a, b)
}

/// Scores one row against two columns in fixed eight-chain non-FMA `f32` order
/// under [`VectorKernel::clustering_metric`].
#[inline]
pub(super) fn placement_distances_1x2_f32(
    kernel: &VectorKernel,
    a: &[f32],
    b: [&[f32]; 2],
) -> [f32; 2] {
    dist_1x2_f32(kernel.clustering_metric(), a, b)
}

/// Scores four rows against one column in fixed eight-chain non-FMA `f32` order
/// under [`VectorKernel::clustering_metric`].
#[inline]
pub(super) fn placement_distances_4x1_f32(
    kernel: &VectorKernel,
    a: [&[f32]; 4],
    b: &[f32],
) -> [f32; 4] {
    dist_4x1_f32(kernel.clustering_metric(), a, b)
}

/// Scores a `4x2` tile in fixed eight-chain non-FMA `f32` order under
/// [`VectorKernel::clustering_metric`], bit-identical per cell to
/// [`placement_distance_f32`] across x86 and ARM ISAs.
#[inline]
pub(super) fn placement_distances_4x2_f32(
    kernel: &VectorKernel,
    a: [&[f32]; 4],
    b: [&[f32]; 2],
) -> [[f32; 2]; 4] {
    dist_4x2_f32(kernel.clustering_metric(), a, b)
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
    let metric = kernel.clustering_metric();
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
                kernel.placement_distances_validated([&centers[c * dim..(c + 1) * dim]], vec)[0];
            if compare_finite(d, best_d).is_lt() {
                best_d = d;
                best_idx = c;
            }
        }
        best_idx
    }
}

/// Finds the nearest flat center index for four arbitrary row slices in one `4x2` pass
/// under [`VectorKernel::clustering_metric`].
pub(super) fn nearest_centers_rows_4(
    kernel: &VectorKernel,
    vecs: [&[f32]; 4],
    centers: &[f32],
    use_f32: bool,
) -> [usize; 4] {
    let dim = kernel.dimension();
    let k = centers.len() / dim;
    if k <= 1 {
        return [0; 4];
    }
    let metric = kernel.clustering_metric();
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
            let d = kernel.placement_distances_validated(vecs, &centers[c * dim..(c + 1) * dim]);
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
        let mut r = 0_usize;
        while r + 4 <= n {
            let rows = [
                &vecs[r * dim..(r + 1) * dim],
                &vecs[(r + 1) * dim..(r + 2) * dim],
                &vecs[(r + 2) * dim..(r + 3) * dim],
                &vecs[(r + 3) * dim..(r + 4) * dim],
            ];
            let labels = nearest_centers_rows_4(kernel, rows, centers, false);
            out_labels[r..r + 4].copy_from_slice(&labels);
            r += 4;
        }
        while r < n {
            out_labels[r] =
                nearest_center_flat(kernel, &vecs[r * dim..(r + 1) * dim], centers, false);
            r += 1;
        }
        return;
    }

    const ROW_TILE: usize = 32;
    const COL_TILE: usize = 32;
    let metric = kernel.clustering_metric();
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
        for (r, slot) in out_top2.iter_mut().enumerate() {
            let row = &vecs[r * dim..(r + 1) * dim];
            let mut best1 = (f64::INFINITY, usize::MAX);
            let mut best2 = (f64::INFINITY, usize::MAX);
            for c in 0..k {
                let d = kernel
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
    let metric = kernel.clustering_metric();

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
    let metric = kernel.clustering_metric();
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
                consider(kernel.placement_distances_validated([c0], vec)[0], i0);
            }
        }
        if best_idx == u32::MAX { 0 } else { best_idx }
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
    let n = out_dists.len();
    debug_assert_eq!(vecs.len(), n * dim);
    let metric = kernel.clustering_metric();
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
            out_dists[r] = f64::from(dist_1x1_f32(metric, &vecs[r * dim..(r + 1) * dim], center));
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
            let d = kernel.placement_distances_validated(rows, center);
            out_dists[r..r + 4].copy_from_slice(&d);
            r += 4;
        }
        while r < n {
            out_dists[r] =
                kernel.placement_distances_validated([&vecs[r * dim..(r + 1) * dim]], center)[0];
            r += 1;
        }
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

                let d4x2 = placement_distances_4x2_f32(&kernel, a_refs, b_refs);
                let d4x1_0 = placement_distances_4x1_f32(&kernel, a_refs, b_refs[0]);
                let d4x1_1 = placement_distances_4x1_f32(&kernel, a_refs, b_refs[1]);
                for row in 0..4 {
                    let d1x2 = placement_distances_1x2_f32(&kernel, a_refs[row], b_refs);
                    let d0 = placement_distance_f32(&kernel, a_refs[row], b_refs[0]);
                    let d1 = placement_distance_f32(&kernel, a_refs[row], b_refs[1]);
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
                                kernel.placement_distances_validated([ctr], row)[0]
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
                            kernel.placement_distances_validated([ca], row)[0]
                        };
                        let db = if use_f32 {
                            f64::from(placement_distance_f32(&kernel, row, cb))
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
}
