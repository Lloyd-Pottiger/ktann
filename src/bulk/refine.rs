//! Intra-shard flat balanced Lloyd refinement for Bulk Build leaf construction.
//!
//! Refines one Tree Key's leaves inside a Coarse Shard across bounded rounds:
//! discovers candidate neighbor leaves (exhaustive `<= 64`, exact top-48 `<= 4,096`,
//! or 2-level coarse-bucketed `> 4,096`), scores members via ADR 0031's eight-chain
//! `f32` kernel (with exact `f64` verification/fallback), applies capacity-safe greedy
//! moves plus capacity-neutral 2-way mutual swaps, recomputes dirty `f64` centroids,
//! skips clean leaves on later rounds, and stops early below `0.1%` moved rows.

use crate::api::Result;
use crate::search::numeric::{VectorKernel, compare_finite};

use super::clustering::{
    self, DistScalar, dispatch_clustering_metric, max_abs_finite, train_centers_flat,
};
use super::sharded::{ShardLeaf, ShardRows, compute_leaf_centroid, parallel_chunks};

const FLAT_LLOYD_EXACT_ALL_MAX_LEAVES: usize = 64;
const FLAT_LLOYD_EXACT_NBR_MAX_LEAVES: usize = 4_096;
const FLAT_LLOYD_K_NBR: usize = 48;

/// Candidate intra-shard relocation with exact `f64`-verified primary gain `g1`
/// and optional fallback target `d2` (also verified to have positive exact gain).
#[derive(Clone, Copy)]
struct LocalMove {
    g1: f64,
    row_idx: u32,
    src: u32,
    d1: u32,
    d2: u32,
}

/// Capacity-blocked move recorded in Pass 1 for capacity-neutral 2-way mutual swaps in Pass 2.
#[derive(Clone, Copy)]
struct BlockedMove {
    gain: f64,
    pair_lo: u32,
    pair_hi: u32,
    row_idx: u32,
    forward: bool,
}

/// Intra-shard leaf candidate neighborhoods for flat balanced Lloyd refinement.
enum IntraShardNeighbors {
    /// `L_s <= 64`: every leaf scores all other `L_s - 1` leaves.
    All(usize),
    /// `L_s > 64`: flat `L_s * k_nbr` neighbor leaf ordinals (`u32::MAX` for unused slots).
    Lists { k_nbr: usize, flat: Vec<u32> },
}

impl IntraShardNeighbors {
    fn fill_for_leaf(&self, src: usize, out: &mut Vec<u32>) {
        out.clear();
        match self {
            Self::All(n) => {
                out.reserve(n.saturating_sub(1));
                for idx in 0..*n {
                    if idx != src {
                        out.push(idx as u32);
                    }
                }
            }
            Self::Lists { k_nbr, flat } => {
                let slice = &flat[src * k_nbr..(src + 1) * k_nbr];
                out.extend(slice.iter().copied().filter(|&n| n != u32::MAX));
            }
        }
    }

    fn any_dirty(&self, src: usize, prev_dirty: &[bool]) -> bool {
        match self {
            Self::All(_) => prev_dirty.iter().any(|&d| d),
            Self::Lists { k_nbr, flat } => flat[src * k_nbr..(src + 1) * k_nbr]
                .iter()
                .any(|&n| n != u32::MAX && prev_dirty[n as usize]),
        }
    }
}

#[inline]
fn retain_top_k<S: DistScalar>(
    list: &mut [(S, u32); FLAT_LLOYD_K_NBR],
    k_nbr: usize,
    d: S,
    target: u32,
) {
    let last = k_nbr - 1;
    let worst = list[last];
    if d.cmp_finite(worst.0)
        .then_with(|| target.cmp(&worst.1))
        .is_ge()
    {
        return;
    }
    let pos = list[..k_nbr].partition_point(|&(prev_d, prev_t)| {
        prev_d
            .cmp_finite(d)
            .then_with(|| prev_t.cmp(&target))
            .is_lt()
    });
    list.copy_within(pos..last, pos + 1);
    list[pos] = (d, target);
}

/// Discovers intra-shard neighbor leaves:
/// - `L_s <= 64`: score all other leaves directly.
/// - `64 < L_s <= 4,096`: exact cache-blocked eight-chain `f32` pairwise top-48 (`f64` fallback if out of range).
/// - `L_s > 4,096`: two-level coarse bucketing + eight-chain `f32` scoring.
fn compute_intra_shard_neighbors(
    kernel: &VectorKernel,
    flat_centers: &[f32],
    use_f32: bool,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<IntraShardNeighbors> {
    let dim = kernel.dimension();
    let num_leaves = flat_centers.len() / dim;
    if num_leaves <= FLAT_LLOYD_EXACT_ALL_MAX_LEAVES {
        return Ok(IntraShardNeighbors::All(num_leaves));
    }
    if num_leaves <= FLAT_LLOYD_EXACT_NBR_MAX_LEAVES {
        return exact_top_k_neighbors(kernel, flat_centers, use_f32, parallelism, check);
    }
    bucketed_top_k_neighbors(kernel, flat_centers, use_f32, parallelism, check)
}

fn exact_top_k_neighbors(
    kernel: &VectorKernel,
    flat_centers: &[f32],
    use_f32: bool,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<IntraShardNeighbors> {
    let dim = kernel.dimension();
    let n = flat_centers.len() / dim;
    let k_nbr = FLAT_LLOYD_K_NBR.min(n - 1);

    if parallelism <= 1 {
        let flat = dispatch_clustering_metric!(kernel, use_f32, |dist| {
            exact_top_k_neighbors_with(dim, flat_centers, k_nbr, check, dist)?
        });
        return Ok(IntraShardNeighbors::Lists { k_nbr, flat });
    }

    // Parallel row-chunked asymmetric pass (bit-identical to symmetric upper-triangle because
    // both `f32` and `f64` kernels are bitwise symmetric in their two operands).
    let leaf_ids: Vec<u32> = (0..n as u32).collect();
    let flat = parallel_chunks(&leaf_ids, parallelism, |base, chunk| {
        let mut out = vec![u32::MAX; chunk.len() * k_nbr];
        score_rows_against_candidates(
            kernel,
            &flat_centers[base * dim..(base + chunk.len()) * dim],
            chunk,
            flat_centers,
            &leaf_ids,
            k_nbr,
            use_f32,
            &mut out,
            check,
        )?;
        Ok(out)
    })?
    .concat();
    Ok(IntraShardNeighbors::Lists { k_nbr, flat })
}

fn exact_top_k_neighbors_with<S: DistScalar>(
    dim: usize,
    flat_centers: &[f32],
    k_nbr: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
    dist: impl Fn(&[f32], &[f32]) -> S,
) -> Result<Vec<u32>> {
    const TILE: usize = 32;
    let n = flat_centers.len() / dim;
    let mut top = vec![[(S::INFINITY, u32::MAX); FLAT_LLOYD_K_NBR]; n];
    for r_start in (0..n).step_by(TILE) {
        let r_end = (r_start + TILE).min(n);
        for c_start in (r_start..n).step_by(TILE) {
            check()?;
            let c_end = (c_start + TILE).min(n);
            for i in r_start..r_end {
                let ci = &flat_centers[i * dim..(i + 1) * dim];
                let j_start = (i + 1).max(c_start);
                for j in j_start..c_end {
                    let d = dist(ci, &flat_centers[j * dim..(j + 1) * dim]);
                    retain_top_k(&mut top[i], k_nbr, d, j as u32);
                    retain_top_k(&mut top[j], k_nbr, d, i as u32);
                }
            }
        }
    }
    let mut flat = vec![u32::MAX; n * k_nbr];
    for (i, list) in top.iter().enumerate() {
        for (slot, &(_, idx)) in list[..k_nbr].iter().enumerate() {
            flat[i * k_nbr + slot] = idx;
        }
    }
    Ok(flat)
}

#[expect(
    clippy::too_many_arguments,
    reason = "top-k scorer binds kernel, source/candidate matrices and IDs, neighbor cap, f32 dispatch flag, output buffer, and cancellation"
)]
fn score_rows_against_candidates(
    kernel: &VectorKernel,
    src_flat: &[f32],
    src_ids: &[u32],
    cand_flat: &[f32],
    cand_ids: &[u32],
    k_nbr: usize,
    use_f32: bool,
    out_flat: &mut [u32],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    let dim = kernel.dimension();
    dispatch_clustering_metric!(kernel, use_f32, |dist| {
        score_rows_against_candidates_with(
            dim,
            (src_flat, src_ids),
            (cand_flat, cand_ids),
            k_nbr,
            out_flat,
            check,
            dist,
        )
    })
}

fn score_rows_against_candidates_with<S: DistScalar>(
    dim: usize,
    src: (&[f32], &[u32]),
    cand: (&[f32], &[u32]),
    k_nbr: usize,
    out_flat: &mut [u32],
    check: &(dyn Fn() -> Result<()> + Sync),
    dist: impl Fn(&[f32], &[f32]) -> S,
) -> Result<()> {
    const ROW_TILE: usize = 8;
    const COL_TILE: usize = 32;
    let (src_flat, src_ids) = src;
    let (cand_flat, cand_ids) = cand;
    let n_src = src_ids.len();
    let n_cand = cand_ids.len();
    for r_start in (0..n_src).step_by(ROW_TILE) {
        check()?;
        let r_end = (r_start + ROW_TILE).min(n_src);
        let strip = r_end - r_start;
        let mut top = [[(S::INFINITY, u32::MAX); FLAT_LLOYD_K_NBR]; ROW_TILE];
        for c_start in (0..n_cand).step_by(COL_TILE) {
            let c_end = (c_start + COL_TILE).min(n_cand);
            for local_r in 0..strip {
                let id = src_ids[r_start + local_r];
                let row = &src_flat[(r_start + local_r) * dim..(r_start + local_r + 1) * dim];
                let row_top = &mut top[local_r];
                for c in c_start..c_end {
                    let cid = cand_ids[c];
                    if cid != id {
                        let d = dist(row, &cand_flat[c * dim..(c + 1) * dim]);
                        retain_top_k(row_top, k_nbr, d, cid);
                    }
                }
            }
        }
        for (local_r, row_top) in top[..strip].iter().enumerate() {
            let base = (r_start + local_r) * k_nbr;
            for (slot, &(_, idx)) in row_top[..k_nbr].iter().enumerate() {
                out_flat[base + slot] = idx;
            }
        }
    }
    Ok(())
}

/// Two-level coarse bucketing for shards with `L_s > 4,096` leaves.
fn bucketed_top_k_neighbors(
    kernel: &VectorKernel,
    flat_centers: &[f32],
    use_f32: bool,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<IntraShardNeighbors> {
    let dim = kernel.dimension();
    let n = flat_centers.len() / dim;
    let k_nbr = FLAT_LLOYD_K_NBR.min(n - 1);
    let num_buckets = (n as f64).sqrt().ceil().clamp(64.0, 256.0) as usize;
    let sample_n = (num_buckets * 16).min(n);
    let stride = (n / sample_n.max(1)).max(1);
    let mut sample_vecs = Vec::with_capacity(n.div_ceil(stride).saturating_mul(dim));
    for i in (0..n).step_by(stride) {
        sample_vecs.extend_from_slice(&flat_centers[i * dim..(i + 1) * dim]);
    }
    let coarse = train_centers_flat(kernel, &sample_vecs, num_buckets, 4, parallelism, check)?;
    let coarse_k = coarse.len() / dim;
    let use_f32_coarse = clustering::safe_for_f32_pair(
        kernel,
        max_abs_finite(flat_centers),
        max_abs_finite(&coarse),
    );
    let mut bucket_of = vec![0_usize; n];
    clustering::nearest_centers_flat(
        kernel,
        flat_centers,
        &coarse,
        use_f32_coarse,
        &mut bucket_of,
    );

    let mut raw_buckets: Vec<Vec<u32>> = vec![Vec::new(); coarse_k];
    for (leaf_idx, &b) in bucket_of.iter().enumerate() {
        raw_buckets[b].push(leaf_idx as u32);
    }
    let mut buckets: Vec<Vec<u32>> = Vec::with_capacity(coarse_k);
    let mut bucket_centers = Vec::with_capacity(coarse.len());
    for (b_idx, list) in raw_buckets.into_iter().enumerate() {
        if !list.is_empty() {
            buckets.push(list);
            bucket_centers.extend_from_slice(&coarse[b_idx * dim..(b_idx + 1) * dim]);
        }
    }

    let b_count = buckets.len();
    let target_cands = (k_nbr * 12).max(512).min(n);
    let bucket_ids: Vec<usize> = (0..b_count).collect();
    let bucket_outputs = parallel_chunks(&bucket_ids, parallelism, |_, chunk| {
        let mut results = Vec::new();
        let mut ranked_buckets: Vec<(f64, usize)> = Vec::with_capacity(b_count);
        let mut cand_ids: Vec<u32> = Vec::with_capacity(target_cands + 256);
        let mut cand_mat: Vec<f32> = Vec::new();
        let mut out_buf: Vec<u32> = Vec::new();

        for &g in chunk {
            check()?;
            dispatch_clustering_metric!(kernel, use_f32_coarse, |dist| {
                fill_ranked_buckets_with(dim, g, &bucket_centers, &mut ranked_buckets, dist);
            });

            cand_ids.clear();
            cand_ids.extend_from_slice(&buckets[g]);
            for &(_, h) in &ranked_buckets {
                if cand_ids.len() >= target_cands {
                    break;
                }
                cand_ids.extend_from_slice(&buckets[h]);
            }

            cand_mat.clear();
            cand_mat.reserve(cand_ids.len().saturating_mul(dim));
            for &cid in &cand_ids {
                cand_mat
                    .extend_from_slice(&flat_centers[cid as usize * dim..(cid as usize + 1) * dim]);
            }

            // `cand_ids` starts with this bucket's own leaves, so the source matrix is the
            // matching prefix of `cand_mat`.
            let src_ids = &buckets[g];
            out_buf.resize(src_ids.len() * k_nbr, u32::MAX);
            score_rows_against_candidates(
                kernel,
                &cand_mat[..src_ids.len() * dim],
                src_ids,
                &cand_mat,
                &cand_ids,
                k_nbr,
                use_f32,
                &mut out_buf,
                check,
            )?;
            for (local_i, &sid) in src_ids.iter().enumerate() {
                let mut row_nbrs = [u32::MAX; FLAT_LLOYD_K_NBR];
                row_nbrs[..k_nbr].copy_from_slice(&out_buf[local_i * k_nbr..(local_i + 1) * k_nbr]);
                results.push((sid, row_nbrs));
            }
        }
        Ok(results)
    })?;

    let mut flat = vec![u32::MAX; n * k_nbr];
    for batch in bucket_outputs {
        for (sid, row_nbrs) in batch {
            let base = sid as usize * k_nbr;
            flat[base..base + k_nbr].copy_from_slice(&row_nbrs[..k_nbr]);
        }
    }
    Ok(IntraShardNeighbors::Lists { k_nbr, flat })
}

fn fill_ranked_buckets_with<S: DistScalar>(
    dim: usize,
    origin_idx: usize,
    bucket_centers: &[f32],
    ranked: &mut Vec<(f64, usize)>,
    dist: impl Fn(&[f32], &[f32]) -> S,
) {
    let b_count = bucket_centers.len() / dim;
    let origin = &bucket_centers[origin_idx * dim..(origin_idx + 1) * dim];
    ranked.clear();
    for h in 0..b_count {
        if h == origin_idx {
            continue;
        }
        let hc = &bucket_centers[h * dim..(h + 1) * dim];
        ranked.push((dist(origin, hc).to_f64(), h));
    }
    ranked.sort_unstable_by(|a, b| compare_finite(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
}

/// Updates `(b1_d, b1_l, b2_d, b2_l)` with one candidate neighbor distance when it strictly
/// improves on `d_src`, breaking ties by lowest leaf ordinal.
#[inline(always)]
fn update_top2_improving<S: DistScalar>(
    d_src: S,
    d: S,
    nbr: u32,
    b1_d: &mut S,
    b1_l: &mut u32,
    b2_d: &mut S,
    b2_l: &mut u32,
) {
    if !d.cmp_finite(d_src).is_lt() {
        return;
    }
    let ord1 = d.cmp_finite(*b1_d);
    if ord1.is_lt() || (ord1.is_eq() && nbr < *b1_l) {
        *b2_d = *b1_d;
        *b2_l = *b1_l;
        *b1_d = d;
        *b1_l = nbr;
    } else {
        let ord2 = d.cmp_finite(*b2_d);
        if ord2.is_lt() || (ord2.is_eq() && nbr < *b2_l) {
            *b2_d = d;
            *b2_l = nbr;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "exact f64 mover verification binds kernel, flat centers, dimension, source leaf/row, vector slice, top-2 candidate ordinals, and output vector"
)]
fn push_verified_move(
    kernel: &VectorKernel,
    flat_centers: &[f32],
    dim: usize,
    src: u32,
    row_idx: u32,
    vec: &[f32],
    d1: u32,
    d2: u32,
    out: &mut Vec<LocalMove>,
) {
    let src_c = &flat_centers[src as usize * dim..(src as usize + 1) * dim];
    let d1_c = &flat_centers[d1 as usize * dim..(d1 as usize + 1) * dim];
    let d_src = kernel.placement_distance_f64(vec, src_c);
    let dist1 = kernel.placement_distance_f64(vec, d1_c);
    let mut g1 = d_src - dist1;
    let mut target1 = d1;
    let mut g2 = 0.0_f64;
    let mut target2 = u32::MAX;
    if d2 != u32::MAX {
        let d2_c = &flat_centers[d2 as usize * dim..(d2 as usize + 1) * dim];
        let dist2 = kernel.placement_distance_f64(vec, d2_c);
        let cand_g2 = d_src - dist2;
        if cand_g2 > 0.0 {
            g2 = cand_g2;
            target2 = d2;
        }
    }
    if g1 <= 0.0 {
        if target2 != u32::MAX {
            g1 = g2;
            target1 = target2;
            target2 = u32::MAX;
        } else {
            return;
        }
    } else if target2 != u32::MAX && (g2 > g1 || (g2 == g1 && target2 < target1)) {
        g1 = g2;
        std::mem::swap(&mut target1, &mut target2);
    }
    out.push(LocalMove {
        g1,
        row_idx,
        src,
        d1: target1,
        d2: target2,
    });
}

/// Scores every member of `src` against packed `[src_center, nbr_centers...]`
/// using ADR 0031's eight-chain `f32` kernel (with direct `f64` fallback when
/// `!use_f32`), keeping top-2 strictly improving targets verified in exact `f64`.
#[expect(
    clippy::too_many_arguments,
    reason = "per-leaf scorer binds kernel, rows, flat centers, leaf slice, neighbor buffers, f32 dispatch flag, and move output"
)]
fn score_leaf_members(
    kernel: &VectorKernel,
    rows: &ShardRows,
    flat_centers: &[f32],
    src: usize,
    members: &[usize],
    neighbors: &IntraShardNeighbors,
    use_f32: bool,
    nbr_buf: &mut Vec<u32>,
    packed_centers: &mut Vec<f32>,
    out: &mut Vec<LocalMove>,
) {
    if members.is_empty() {
        return;
    }
    neighbors.fill_for_leaf(src, nbr_buf);
    let k_cand = nbr_buf.len();
    if k_cand == 0 {
        return;
    }
    let dim = kernel.dimension();
    packed_centers.clear();
    packed_centers.reserve((1 + k_cand).saturating_mul(dim));
    packed_centers.extend_from_slice(&flat_centers[src * dim..(src + 1) * dim]);
    for &nbr in nbr_buf.iter() {
        let base = nbr as usize * dim;
        packed_centers.extend_from_slice(&flat_centers[base..base + dim]);
    }

    const ROW_TILE: usize = 16;
    dispatch_clustering_metric!(kernel, use_f32, |dist| {
        let c_src = &packed_centers[..dim];
        // Tile rows inside the center loop so each center stays hot in L1d across `ROW_TILE`
        // members instead of streaming the entire `packed_centers` matrix per member.
        for strip in members.chunks(ROW_TILE) {
            let n = strip.len();
            let mut row_vecs: [&[f32]; ROW_TILE] = [&[]; ROW_TILE];
            let mut d_src = [dist(rows.vector(strip[0]), c_src); ROW_TILE];
            for (r, &row_idx) in strip.iter().enumerate() {
                let vec = rows.vector(row_idx);
                row_vecs[r] = vec;
                if r > 0 {
                    d_src[r] = dist(vec, c_src);
                }
            }
            let mut b1_d = d_src;
            let mut b1_l = [u32::MAX; ROW_TILE];
            let mut b2_d = d_src;
            let mut b2_l = [u32::MAX; ROW_TILE];
            for (j, &nbr) in nbr_buf.iter().enumerate() {
                let c = &packed_centers[(1 + j) * dim..(2 + j) * dim];
                for r in 0..n {
                    let d = dist(row_vecs[r], c);
                    update_top2_improving(
                        d_src[r],
                        d,
                        nbr,
                        &mut b1_d[r],
                        &mut b1_l[r],
                        &mut b2_d[r],
                        &mut b2_l[r],
                    );
                }
            }
            for (r, &row_idx) in strip.iter().enumerate() {
                if b1_l[r] == u32::MAX {
                    continue;
                }
                if use_f32 {
                    push_verified_move(
                        kernel,
                        flat_centers,
                        dim,
                        src as u32,
                        row_idx as u32,
                        row_vecs[r],
                        b1_l[r],
                        b2_l[r],
                        out,
                    );
                } else {
                    let d_src_f64 = d_src[r].to_f64();
                    let g1 = d_src_f64 - b1_d[r].to_f64();
                    if g1 > 0.0 {
                        let d2 = if b2_l[r] != u32::MAX && d_src_f64 - b2_d[r].to_f64() > 0.0 {
                            b2_l[r]
                        } else {
                            u32::MAX
                        };
                        out.push(LocalMove {
                            g1,
                            row_idx: row_idx as u32,
                            src: src as u32,
                            d1: b1_l[r],
                            d2,
                        });
                    }
                }
            }
        }
    });
}

/// Runs flat intra-shard balanced Lloyd passes over one Tree Key's leaves inside a Coarse Shard.
///
/// Each round discovers intra-shard neighbors via eight-chain `f32`, scores active leaves using the
/// shared eight-chain `f32` kernel with exact `f64`-verified move gains, applies capacity-safe
/// Pass 1 (with top-2 fallback) plus capacity-neutral Pass 2 mutual swaps, updates `owner[row_idx]`
/// in place, recomputes dirty `f64` centroids, skips clean leaves in `round >= 1`, and stops early
/// once moved fraction falls below `0.1%`.
#[expect(
    clippy::too_many_arguments,
    reason = "intra-shard balanced Lloyd binds kernel, shard rows, precomputed max_abs, mutable leaves and owner array, occupancy bounds, round cap, parallelism, and cancellation"
)]
pub(super) fn refine_tree_leaves_flat(
    kernel: &VectorKernel,
    rows: &ShardRows,
    rows_max_abs: f32,
    leaves: &mut [ShardLeaf],
    owner: &mut [u32],
    min_leaf: usize,
    max_leaf: usize,
    rounds: u8,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    let num_leaves = leaves.len();
    if rounds == 0 || num_leaves < 2 {
        return Ok(());
    }
    let dim = kernel.dimension();
    let mut total_records = 0_usize;
    let mut counts = Vec::with_capacity(num_leaves);
    let mut flat_centers = Vec::with_capacity(num_leaves.saturating_mul(dim));
    for (l, leaf) in leaves.iter().enumerate() {
        counts.push(leaf.members.len());
        total_records += leaf.members.len();
        flat_centers.extend_from_slice(leaf.centroid.components());
        for &row_idx in &leaf.members {
            owner[row_idx] = l as u32;
        }
    }
    if total_records == 0 {
        return Ok(());
    }

    let mut prev_dirty = vec![true; num_leaves];
    let mut dirty = vec![false; num_leaves];
    let mut dirty_slot = vec![usize::MAX; num_leaves];
    let mut blocked: Vec<BlockedMove> = Vec::new();
    let mut active_leaves: Vec<usize> = Vec::with_capacity(num_leaves);

    for round in 0..rounds {
        check()?;
        let use_f32 =
            clustering::safe_for_f32_pair(kernel, rows_max_abs, max_abs_finite(&flat_centers));
        let neighbors =
            compute_intra_shard_neighbors(kernel, &flat_centers, use_f32, parallelism, check)?;

        active_leaves.clear();
        if round == 0 {
            active_leaves.extend(0..num_leaves);
        } else {
            for src in 0..num_leaves {
                if prev_dirty[src] || neighbors.any_dirty(src, &prev_dirty) {
                    active_leaves.push(src);
                }
            }
        }
        if active_leaves.is_empty() {
            break;
        }

        let score_chunk = |chunk: &[usize]| -> Result<Vec<LocalMove>> {
            let mut local_moves = Vec::new();
            let mut nbr_buf = Vec::new();
            let mut packed = Vec::new();
            for &src in chunk {
                check()?;
                score_leaf_members(
                    kernel,
                    rows,
                    &flat_centers,
                    src,
                    &leaves[src].members,
                    &neighbors,
                    use_f32,
                    &mut nbr_buf,
                    &mut packed,
                    &mut local_moves,
                );
            }
            Ok(local_moves)
        };
        let mut moves: Vec<LocalMove> = if parallelism > 1 && active_leaves.len() >= 4 {
            parallel_chunks(&active_leaves, parallelism, |_, chunk| score_chunk(chunk))?.concat()
        } else {
            score_chunk(&active_leaves)?
        };
        drop(neighbors);

        if moves.is_empty() {
            break;
        }

        moves.sort_unstable_by(|a, b| {
            compare_finite(b.g1, a.g1).then_with(|| {
                rows.rows[a.row_idx as usize]
                    .id
                    .cmp(&rows.rows[b.row_idx as usize].id)
            })
        });

        dirty.fill(false);
        blocked.clear();
        let mut total_moved = 0_usize;

        // Pass 1: capacity-safe greedy moves (try `d1`, fall back to `d2`).
        for m in moves {
            let src = m.src as usize;
            let d1 = m.d1 as usize;
            if counts[src] > min_leaf && counts[d1] < max_leaf {
                counts[src] -= 1;
                counts[d1] += 1;
                owner[m.row_idx as usize] = m.d1;
                dirty[src] = true;
                dirty[d1] = true;
                total_moved += 1;
                continue;
            }
            if m.d2 != u32::MAX {
                let d2 = m.d2 as usize;
                if counts[src] > min_leaf && counts[d2] < max_leaf {
                    counts[src] -= 1;
                    counts[d2] += 1;
                    owner[m.row_idx as usize] = m.d2;
                    dirty[src] = true;
                    dirty[d2] = true;
                    total_moved += 1;
                    continue;
                }
            }
            let (pair_lo, pair_hi, forward) = if m.src < m.d1 {
                (m.src, m.d1, true)
            } else {
                (m.d1, m.src, false)
            };
            blocked.push(BlockedMove {
                gain: m.g1,
                pair_lo,
                pair_hi,
                row_idx: m.row_idx,
                forward,
            });
        }

        // Pass 2: capacity-neutral 2-way mutual swaps `u <-> v` with `g_a + g_b > 0`.
        if blocked.len() >= 2 {
            blocked.sort_unstable_by(|a, b| {
                a.pair_lo
                    .cmp(&b.pair_lo)
                    .then_with(|| a.pair_hi.cmp(&b.pair_hi))
                    .then_with(|| a.forward.cmp(&b.forward))
                    .then_with(|| compare_finite(b.gain, a.gain))
                    .then_with(|| {
                        rows.rows[a.row_idx as usize]
                            .id
                            .cmp(&rows.rows[b.row_idx as usize].id)
                    })
            });
            let mut pos = 0_usize;
            while pos < blocked.len() {
                let lo = blocked[pos].pair_lo;
                let hi = blocked[pos].pair_hi;
                let mut end = pos + 1;
                while end < blocked.len()
                    && blocked[end].pair_lo == lo
                    && blocked[end].pair_hi == hi
                {
                    end += 1;
                }
                let group = &blocked[pos..end];
                let split = group.partition_point(|b| !b.forward);
                let (hi_to_lo, lo_to_hi) = group.split_at(split);
                for (a, b) in hi_to_lo.iter().zip(lo_to_hi.iter()) {
                    if a.gain + b.gain > 0.0 {
                        owner[a.row_idx as usize] = lo;
                        owner[b.row_idx as usize] = hi;
                        dirty[lo as usize] = true;
                        dirty[hi as usize] = true;
                        total_moved += 2;
                    }
                }
                pos = end;
            }
        }

        if total_moved == 0 {
            break;
        }

        // Rebuild only dirty leaves from in-place `owner[row_idx]` and recompute `f64` centroids.
        let mut dirty_leaves = Vec::new();
        for (l, &is_dirty) in dirty.iter().enumerate() {
            if is_dirty {
                dirty_slot[l] = dirty_leaves.len();
                dirty_leaves.push(l);
            }
        }
        let mut next_members: Vec<Vec<usize>> = dirty_leaves
            .iter()
            .map(|&l| Vec::with_capacity(counts[l]))
            .collect();
        for &l in &dirty_leaves {
            for &row_idx in &leaves[l].members {
                let dst = owner[row_idx] as usize;
                next_members[dirty_slot[dst]].push(row_idx);
            }
        }
        for (idx, (&l, mut members)) in dirty_leaves.iter().zip(next_members).enumerate() {
            if idx.is_multiple_of(32) {
                check()?;
            }
            debug_assert_eq!(members.len(), counts[l]);
            members.sort_unstable_by(|&a, &b| rows.rows[a].id.cmp(&rows.rows[b].id));
            let centroid = compute_leaf_centroid(kernel, rows, &members)?;
            flat_centers[l * dim..(l + 1) * dim].copy_from_slice(centroid.components());
            leaves[l].centroid = centroid;
            leaves[l].members = members;
        }
        std::mem::swap(&mut prev_dirty, &mut dirty);

        if total_moved.saturating_mul(1_000) < total_records {
            break;
        }
    }

    debug_assert_eq!(
        leaves.iter().map(|l| l.members.len()).sum::<usize>(),
        total_records
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;
    use crate::api::Metric;
    use crate::bulk::sharded::CompactMeta;
    use crate::search::numeric::TrainedCentroid;
    use crate::storage::keys::TreeKey;

    fn row_meta(tk: &TreeKey, id: u32) -> CompactMeta {
        CompactMeta {
            tree_key: tk.clone(),
            id: Bytes::copy_from_slice(&id.to_be_bytes()),
            fields: Bytes::new(),
            record_fp: u64::from(id),
        }
    }

    #[test]
    fn flat_lloyd_handles_mutual_swaps_top2_fallback_and_exact_neighbors() {
        let tk = TreeKey::encode(&[], &[]).unwrap();

        // 1. Capacity-neutral Pass 2 mutual swap unlocks pinned `[min == max]` leaves.
        let kernel1 = VectorKernel::new(1, Metric::L2, [2; 32]).unwrap();
        let mut rows = ShardRows::new(1);
        for (id, x) in [(0_u32, 0.0_f32), (1, 1.0), (2, 9.0), (3, 10.0)] {
            rows.push_packed(row_meta(&tk, id), &[x]);
        }
        let mut leaves = vec![
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: TrainedCentroid::new(vec![4.5], 0.0).unwrap(),
                members: vec![0, 2],
            },
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: TrainedCentroid::new(vec![5.5], 0.0).unwrap(),
                members: vec![1, 3],
            },
        ];
        let mut owner = vec![u32::MAX; rows.rows.len()];
        refine_tree_leaves_flat(
            &kernel1,
            &rows,
            max_abs_finite(&rows.vectors),
            &mut leaves,
            &mut owner,
            2,
            2,
            2,
            1,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(leaves[0].members, vec![0, 1]);
        assert_eq!(leaves[1].members, vec![2, 3]);
        assert_eq!(leaves[0].centroid.components(), &[0.5]);
        assert_eq!(leaves[1].centroid.components(), &[9.5]);

        // 2. Pass 1 top-2 fallback moves to `d2` when `d1` is full, and `f64` fallback works
        //    on extreme magnitudes (`1e20`) exceeding `safe_for_f32`.
        let scale = 1.0e20_f32;
        let mut rows_big = ShardRows::new(1);
        for (id, x) in [
            (0_u32, 0.0_f32),
            (1, 0.1 * scale),
            (2, 4.9 * scale),
            (3, 5.0 * scale),
            (4, 5.1 * scale),
            (5, 3.0 * scale),
        ] {
            rows_big.push_packed(row_meta(&tk, id), &[x]);
        }
        let mut leaves_big = vec![
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: TrainedCentroid::new(vec![0.0], 0.0).unwrap(),
                members: vec![0, 1, 2],
            },
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: TrainedCentroid::new(vec![5.0 * scale], 0.0).unwrap(),
                members: vec![3, 4], // Full at `max_leaf = 2`.
            },
            ShardLeaf {
                tree_key: tk,
                centroid: TrainedCentroid::new(vec![3.0 * scale], 0.0).unwrap(),
                members: vec![5], // Open fallback target (`d2`).
            },
        ];
        let mut owner_big = vec![u32::MAX; rows_big.rows.len()];
        refine_tree_leaves_flat(
            &kernel1,
            &rows_big,
            max_abs_finite(&rows_big.vectors),
            &mut leaves_big,
            &mut owner_big,
            1,
            2,
            1,
            1,
            &|| Ok(()),
        )
        .unwrap();
        // Row 2 (`4.9 * scale`) wants leaf 1 (`d1`, full) and falls back to leaf 2 (`d2`).
        assert_eq!(leaves_big[0].members, vec![0, 1]);
        assert_eq!(leaves_big[1].members, vec![3, 4]);
        assert_eq!(leaves_big[2].members, vec![2, 5]);

        // 3. Exact top-48 intra-shard neighbor discovery (`L_s = 80 > 64`) matches exhaustive
        //    ranking and is bit-identical across sequential and parallel execution.
        let dim = 12;
        let n_leaves = 80;
        let kernel12 = VectorKernel::new(dim, Metric::Cosine, [5; 32]).unwrap();
        let mut flat_centers = Vec::with_capacity(n_leaves * dim);
        for i in 0..n_leaves {
            let raw: Vec<f32> = (0..dim)
                .map(|d| (((i * 23 + d * 17) % 31) as f32) - 15.0 + 0.25)
                .collect();
            flat_centers.extend_from_slice(&kernel12.preprocess(&raw).unwrap());
        }
        let seq_nbrs =
            exact_top_k_neighbors(&kernel12, &flat_centers, true, 1, &|| Ok(())).unwrap();
        let par_nbrs =
            exact_top_k_neighbors(&kernel12, &flat_centers, true, 4, &|| Ok(())).unwrap();
        let (
            IntraShardNeighbors::Lists {
                k_nbr: ks,
                flat: fs,
            },
            IntraShardNeighbors::Lists {
                k_nbr: kp,
                flat: fp,
            },
        ) = (seq_nbrs, par_nbrs)
        else {
            panic!("expected Lists");
        };
        assert_eq!((ks, kp), (FLAT_LLOYD_K_NBR, FLAT_LLOYD_K_NBR));
        assert_eq!(fs, fp);
        for src in 0..n_leaves {
            let c_src = &flat_centers[src * dim..(src + 1) * dim];
            let mut expected: Vec<(f32, u32)> = (0..n_leaves)
                .filter(|&j| j != src)
                .map(|j| {
                    let cj = &flat_centers[j * dim..(j + 1) * dim];
                    (
                        clustering::placement_distance_f32(&kernel12, c_src, cj),
                        j as u32,
                    )
                })
                .collect();
            expected.sort_by(|a, b| compare_finite(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
            expected.truncate(FLAT_LLOYD_K_NBR);
            let exp_ids: Vec<u32> = expected.into_iter().map(|(_, j)| j).collect();
            assert_eq!(&fs[src * ks..(src + 1) * ks], exp_ids.as_slice());
        }

        // 4. Verify 2-level bucketed neighbor discovery (`L_s > 4,096` path) directly,
        //    on both the `f32` path and the `!use_f32` exact `f64` fallback path.
        let bucketed =
            bucketed_top_k_neighbors(&kernel12, &flat_centers, true, 2, &|| Ok(())).unwrap();
        let IntraShardNeighbors::Lists {
            k_nbr: kb,
            flat: fb,
        } = bucketed
        else {
            panic!("expected Lists");
        };
        assert_eq!(kb, FLAT_LLOYD_K_NBR);
        assert_eq!(fb, fs);

        let scaled_centers: Vec<f32> = flat_centers.iter().map(|&x| x * 1.0e18_f32).collect();
        assert!(!clustering::safe_for_f32_pair(
            &kernel12,
            max_abs_finite(&scaled_centers),
            max_abs_finite(&scaled_centers)
        ));
        let exact_f64 =
            exact_top_k_neighbors(&kernel12, &scaled_centers, false, 2, &|| Ok(())).unwrap();
        let bucketed_f64 =
            bucketed_top_k_neighbors(&kernel12, &scaled_centers, false, 2, &|| Ok(())).unwrap();
        let (
            IntraShardNeighbors::Lists {
                k_nbr: ke64,
                flat: fe64,
            },
            IntraShardNeighbors::Lists {
                k_nbr: kb64,
                flat: fb64,
            },
        ) = (exact_f64, bucketed_f64)
        else {
            panic!("expected Lists");
        };
        assert_eq!((ke64, kb64), (FLAT_LLOYD_K_NBR, FLAT_LLOYD_K_NBR));
        assert_eq!(fb64, fe64);
    }
}
