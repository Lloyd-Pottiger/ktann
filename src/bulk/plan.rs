//! Deterministic coarse-shard and Record-ID-bucket planning from a bounded sample.

use std::collections::{BTreeMap, BinaryHeap};
use std::path::Path;

use bytes::Bytes;
use xxhash_rust::xxh3::{xxh3_64, xxh3_128_with_seed};

use crate::api::{Error, ErrorKind, MAX_RECORD_ID_BYTES, Result};
use crate::maintenance::routing::kernel_for;
use crate::refinement::{add_to_sum, finish_mean, mean};
use crate::search::numeric::VectorKernel;
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexManifest, source};

use super::files::corrupt;
use super::input::InputSnapshot;
use super::sharded::{
    MAX_HALO_LEAVES_CAP, ScratchCursor, ScratchQuota, ScratchWriter, compute_max_halo_leaves,
    read_checksummed_bytes, write_checksummed_bytes,
};

pub(super) const SAMPLE_SEED: u64 = 0x6b74_616e_6e62_756c;
const PLAN_MAGIC: &[u8; 8] = b"KTANNPL3";
const MAX_PLAN_SAMPLES: usize = 131_072;
const MAX_ID_BUCKETS: usize = 4_096;
const TARGET_ID_BUCKET_ROWS: u64 = 16_384;
const DEFAULT_SHARD_TARGET_ROWS: u64 = 16_384;
pub(crate) const MAX_TOTAL_SHARDS: usize = 65_536;
const SUPER_INDEX_MIN_CENTERS: usize = 32;
const PARALLEL_ASSIGN_MIN_OPS: usize = 131_072;

type TreeSampleMap = BTreeMap<Bytes, (TreeKey, Vec<(Bytes, Box<[f32]>)>)>;
type SuperIndex = (Vec<Box<[f32]>>, Vec<Vec<u32>>);

/// Coarse routing centroids owned by one large Tree Key.
#[derive(Clone)]
pub(crate) struct HeavyTreePlan {
    pub tree_key: TreeKey,
    pub shard_start: u32,
    pub shard_count: u32,
    pub centers: Vec<Box<[f32]>>,
    /// Optional first-stage coarse centroids when `centers.len() >= 32`.
    pub super_centers: Vec<Box<[f32]>>,
    pub super_children: Vec<Vec<u32>>,
}

/// Complete deterministic shard layout for one Bulk Build.
#[derive(Clone)]
pub(crate) struct ShardPlan {
    /// Strict ascending Record ID splitters defining `id_bounds.len() + 1` buckets.
    pub id_bounds: Vec<Bytes>,
    /// Heavy trees sorted by `tree_key.as_bytes()` for binary search.
    pub heavy_trees: Vec<HeavyTreePlan>,
    pub light_shard_start: u32,
    pub light_shard_count: u32,
    pub total_shards: u32,
    pub target_shard_rows: usize,
    /// Layout-binding halo leaf cap persisted in `plan.bin` so collaborative peers
    /// produce identical refinement proposals regardless of local `memory_bytes`.
    pub max_halo_leaves: usize,
}

#[derive(Eq, PartialEq, Ord, PartialOrd)]
struct SampleKey(u128, Bytes, usize);

impl ShardPlan {
    /// Samples uniformly across segments and constructs a deterministic coarse shard plan.
    ///
    /// Persisted layout parameters (`target_shard_rows`, `max_halo_leaves`, shard splitters,
    /// and coarse centroids) are derived once from the planner's `worker_memory_bytes` and
    /// shared via `plan.bin` so collaborative peers produce identical layouts regardless of
    /// local `memory_bytes`.
    pub(crate) fn build(
        snapshot: &InputSnapshot,
        manifest: &IndexManifest,
        sample_items: usize,
        worker_memory_bytes: usize,
        parallelism: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Self> {
        check()?;
        let config = manifest.config();
        let row_bytes = config.dimension().saturating_mul(4).saturating_add(128);
        if worker_memory_bytes < row_bytes.saturating_mul(16) {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let max_halo_leaves = compute_max_halo_leaves(config.dimension(), worker_memory_bytes);

        let total_items = snapshot.manifest().items();
        if total_items == 0 {
            return Ok(Self {
                id_bounds: Vec::new(),
                heavy_trees: Vec::new(),
                light_shard_start: 0,
                light_shard_count: 0,
                total_shards: 0,
                target_shard_rows: DEFAULT_SHARD_TARGET_ROWS as usize,
                max_halo_leaves,
            });
        }

        let kernel = kernel_for(manifest)?;

        let min_shard_rows = (config.max_leaf_partition_entries() as usize)
            .saturating_mul(4)
            .max(64);
        let scale_floor = total_items.div_ceil(MAX_TOTAL_SHARDS as u64) as usize;
        let mem_shard_rows = (worker_memory_bytes / 4 / row_bytes.max(1)).max(min_shard_rows);
        let target_shard_rows = mem_shard_rows
            .min(DEFAULT_SHARD_TARGET_ROWS as usize)
            .max(scale_floor)
            .max(min_shard_rows);

        // Bound reservoir sample capacity by construction policy, desired coarse shard count,
        // and available working memory.
        let mem_sample_cap = (worker_memory_bytes / 2 / row_bytes.max(1)).max(2);
        let desired_shards = total_items
            .div_ceil(target_shard_rows as u64)
            .clamp(1, MAX_TOTAL_SHARDS as u64) as usize;
        let sample_cap = sample_items
            .max(desired_shards.saturating_mul(2))
            .min(MAX_PLAN_SAMPLES)
            .min(mem_sample_cap);

        let segments = snapshot.segments();
        let mut heap: BinaryHeap<SampleKey> = BinaryHeap::new();
        let mut payloads: Vec<Option<(TreeKey, Box<[f32]>)>> = Vec::new();
        let mut vec_buf = vec![0.0_f32; config.dimension()];

        let seg_stride = if segments.len() > sample_cap {
            (segments.len() / sample_cap.max(1)).max(1)
        } else {
            1
        };
        let visited_segs = segments.len().div_ceil(seg_stride).max(1);
        for seg_idx in (0..segments.len()).step_by(seg_stride) {
            check()?;
            let stride = if total_items <= sample_cap as u64 {
                1
            } else {
                let per_seg = ((sample_cap as u128 * 2) / visited_segs as u128).max(1) as u64;
                (segments[seg_idx].items / per_seg).max(1)
            };
            let mut visited = 0_u64;
            snapshot
                .encoded_segment(seg_idx)?
                .visit_strided_frames(stride, |frame_bytes| {
                    if visited.is_multiple_of(64) {
                        check()?;
                    }
                    visited += 1;
                    let (id, fields, _) =
                        source::decode_into_buf(config, frame_bytes, &mut vec_buf)?;
                    let hash = xxh3_128_with_seed(&id, SAMPLE_SEED);
                    if heap.len() == sample_cap
                        && heap
                            .peek()
                            .is_some_and(|max| (hash, &id) >= (max.0, &max.1))
                    {
                        return Ok(());
                    }
                    let tree_key = source::project_tree_key(manifest, &fields)?;
                    let rot_vec = kernel.preprocess(&vec_buf)?;
                    let slot = if heap.len() < sample_cap {
                        payloads.push(Some((tree_key, rot_vec)));
                        payloads.len() - 1
                    } else {
                        let evicted = heap.pop().expect("non-empty heap").2;
                        payloads[evicted] = Some((tree_key, rot_vec));
                        evicted
                    };
                    heap.push(SampleKey(hash, id, slot));
                    Ok(())
                })?;
        }

        let mut samples: Vec<(Bytes, TreeKey, Box<[f32]>)> = heap
            .into_vec()
            .into_iter()
            .map(|SampleKey(_, id, slot)| {
                let (tk, rv) = payloads[slot].take().expect("occupied slot");
                (id, tk, rv)
            })
            .collect();
        samples.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let sample_len = samples.len().max(1);

        // Quantile Record ID bounds for balanced, non-overlapping ID buckets.
        let desired_buckets = total_items
            .div_ceil(TARGET_ID_BUCKET_ROWS)
            .clamp(1, MAX_ID_BUCKETS as u64) as usize;
        let mut unique_ids: Vec<&Bytes> = samples.iter().map(|(id, _, _)| id).collect();
        unique_ids.dedup();
        let bucket_count = desired_buckets.min(unique_ids.len().max(1));
        let mut id_bounds = Vec::with_capacity(bucket_count.saturating_sub(1));
        for b in 1..bucket_count {
            let candidate = unique_ids[(b * unique_ids.len()) / bucket_count].clone();
            if id_bounds.last().is_none_or(|prev| prev < &candidate) {
                id_bounds.push(candidate);
            }
        }

        // Group sample by Tree Key to distinguish heavy trees from light trees.
        let mut by_tree: TreeSampleMap = BTreeMap::new();
        for (id, tree_key, rot_vec) in samples {
            by_tree
                .entry(Bytes::copy_from_slice(tree_key.as_bytes()))
                .or_insert_with(|| (tree_key, Vec::new()))
                .1
                .push((id, rot_vec));
        }

        let has_tree_fields = !config.tree_key_fields().is_empty();
        let initial_heavy_cap = MAX_TOTAL_SHARDS - usize::from(has_tree_fields);

        let mut heavy_candidates = Vec::new();
        for (_, (tree_key, tree_samples)) in by_tree {
            let est_rows =
                ((tree_samples.len() as u128 * total_items as u128) / sample_len as u128) as u64;
            if est_rows > target_shard_rows as u64 && tree_samples.len() >= 2 {
                let desired = est_rows
                    .div_ceil(target_shard_rows as u64)
                    .clamp(2, initial_heavy_cap as u64) as usize;
                let shards = desired.min(tree_samples.len()).max(2);
                heavy_candidates.push(HeavyCandidate {
                    tree_key,
                    samples: tree_samples,
                    est_rows,
                    shards,
                });
            }
        }

        let light_shard_count = allocate_shard_budgets(
            &mut heavy_candidates,
            total_items,
            target_shard_rows,
            has_tree_fields,
        ) as u32;

        let plan_parallelism = parallelism.clamp(1, 8);
        let mut heavy_trees = Vec::with_capacity(heavy_candidates.len());
        let mut next_shard = 0_u32;
        for cand in heavy_candidates {
            check()?;
            let k = cand.shards;
            let train_cap = sample_items
                .max(k.saturating_mul(2))
                .min(cand.samples.len());
            let stride = (cand.samples.len() / train_cap.max(1)).max(1);
            let train_samples: Vec<_> = cand
                .samples
                .into_iter()
                .step_by(stride)
                .take(train_cap)
                .collect();
            let centers =
                train_centers_hierarchical(&kernel, train_samples, k, 8, plan_parallelism, check)?;
            let (super_centers, super_children) =
                build_super_index(&kernel, &centers, plan_parallelism, check)?;
            let shard_count =
                u32::try_from(centers.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            let shard_start = next_shard;
            next_shard = next_shard
                .checked_add(shard_count)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            heavy_trees.push(HeavyTreePlan {
                tree_key: cand.tree_key,
                shard_start,
                shard_count,
                centers,
                super_centers,
                super_children,
            });
        }

        let light_shard_start = next_shard;
        let total_shards = next_shard
            .checked_add(light_shard_count)
            .filter(|&tot| (tot as usize) <= MAX_TOTAL_SHARDS)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;

        Ok(Self {
            id_bounds,
            heavy_trees,
            light_shard_start,
            light_shard_count,
            total_shards,
            target_shard_rows,
            max_halo_leaves,
        })
    }

    #[must_use]
    pub(crate) fn id_bucket_count(&self) -> u32 {
        if self.total_shards == 0 {
            0
        } else {
            (self.id_bounds.len() + 1) as u32
        }
    }

    #[must_use]
    pub(crate) fn id_bucket(&self, id: &[u8]) -> u32 {
        self.id_bounds.partition_point(|bound| bound.as_ref() <= id) as u32
    }

    #[must_use]
    pub(crate) fn route_shard(
        &self,
        kernel: &VectorKernel,
        tree_key: &TreeKey,
        rot_vec: &[f32],
    ) -> u32 {
        if let Ok(idx) = self
            .heavy_trees
            .binary_search_by(|h| h.tree_key.as_bytes().cmp(tree_key.as_bytes()))
        {
            let heavy = &self.heavy_trees[idx];
            let local = if heavy.super_centers.is_empty() {
                nearest_center(kernel, rot_vec, &heavy.centers) as u32
            } else {
                let sc = nearest_center(kernel, rot_vec, &heavy.super_centers);
                nearest_iter(
                    kernel,
                    rot_vec,
                    heavy.super_children[sc]
                        .iter()
                        .map(|&idx| (idx as usize, heavy.centers[idx as usize].as_ref())),
                ) as u32
            };
            return heavy.shard_start + local;
        }
        let h = xxh3_64(tree_key.as_bytes());
        self.light_shard_start + (h % u64::from(self.light_shard_count.max(1))) as u32
    }

    /// Returns whether `shard` is one of several coarse shards of a heavy tree.
    #[must_use]
    pub(crate) fn heavy_tree_for_shard(&self, shard: u32) -> Option<&HeavyTreePlan> {
        self.heavy_trees
            .iter()
            .find(|h| shard >= h.shard_start && shard < h.shard_start + h.shard_count)
    }

    /// Ranks `shard` followed by its nearest sibling coarse shards in routing distance order.
    #[must_use]
    pub(crate) fn halo_shards(&self, kernel: &VectorKernel, shard: u32) -> Vec<u32> {
        let Some(heavy) = self.heavy_tree_for_shard(shard) else {
            return vec![shard];
        };
        let local = (shard - heavy.shard_start) as usize;
        let origin = &heavy.centers[local];
        let candidates: Vec<u32> = if heavy.super_centers.len() >= 8 {
            let mut sc_ranked: Vec<(f64, usize)> = heavy
                .super_centers
                .iter()
                .enumerate()
                .map(|(sc_idx, sc)| (kernel.routing_distances_validated([sc], origin)[0], sc_idx))
                .collect();
            sc_ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut cands = Vec::new();
            for &(_, sc_idx) in sc_ranked.iter().take(6) {
                cands.extend_from_slice(&heavy.super_children[sc_idx]);
            }
            cands.sort_unstable();
            cands.dedup();
            cands
        } else {
            (0..heavy.shard_count).collect()
        };
        let mut ranked: Vec<(f64, u32)> = candidates
            .into_iter()
            .filter(|&c| c as usize != local)
            .map(|c| {
                let dist =
                    kernel.routing_distances_validated([&heavy.centers[c as usize]], origin)[0];
                (dist, heavy.shard_start + c)
            })
            .collect();
        ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut out = Vec::with_capacity(1 + ranked.len());
        out.push(shard);
        out.extend(ranked.into_iter().map(|(_, s)| s));
        out
    }

    fn encode_bytes(&self, validate_super_len: bool) -> Result<Vec<u8>> {
        let max_halo_leaves = u32::try_from(self.max_halo_leaves)
            .ok()
            .filter(|&n| n >= 1 && (n as usize) <= MAX_HALO_LEAVES_CAP)
            .ok_or_else(corrupt)?;
        let mut w = ScratchWriter::new();
        w.raw(PLAN_MAGIC);
        w.u64(self.target_shard_rows as u64);
        w.u32(max_halo_leaves);
        w.u32(self.light_shard_start);
        w.u32(self.light_shard_count);
        w.u32(self.total_shards);
        w.len_u32(self.id_bounds.len())?;
        for bound in &self.id_bounds {
            w.sized(bound)?;
        }
        w.len_u32(self.heavy_trees.len())?;
        for heavy in &self.heavy_trees {
            w.sized(heavy.tree_key.as_bytes())?;
            w.u32(heavy.shard_start);
            w.u32(heavy.shard_count);
            w.len_u32(heavy.centers.len())?;
            for center in &heavy.centers {
                w.f32s(center)?;
            }
            if validate_super_len && heavy.super_centers.len() != heavy.super_children.len() {
                return Err(corrupt());
            }
            w.len_u32(heavy.super_centers.len())?;
            for sc in &heavy.super_centers {
                w.f32s(sc)?;
            }
            for children in &heavy.super_children {
                w.len_u32(children.len())?;
                for &child in children {
                    w.u32(child);
                }
            }
        }
        Ok(w.into_bytes())
    }

    /// Atomically publishes the deterministic plan only if absent (`Ok(true)`), returning
    /// `Ok(false)` when a collaborative peer already published the winning plan.
    pub(crate) fn save_if_absent(
        &self,
        path: &Path,
        quota: &ScratchQuota,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<bool> {
        let bytes = self.encode_bytes(true)?;
        Ok(write_checksummed_bytes(path, &bytes, true, quota, check)?.is_some())
    }

    /// Loads and validates a persisted plan from `workspace/{token}/plan-e{epoch}.bin`.
    pub(crate) fn load(
        path: &Path,
        manifest: &IndexManifest,
        expected_items: u64,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Self> {
        check()?;
        let raw_file = read_checksummed_bytes(path)?;
        let mut r = ScratchCursor::new(&raw_file);
        r.expect_magic(PLAN_MAGIC)?;
        let target_shard_rows = usize::try_from(r.u64()?).map_err(|_| corrupt())?;
        if target_shard_rows == 0 {
            return Err(corrupt());
        }
        let max_halo_leaves = r.u32()? as usize;
        if max_halo_leaves == 0 || max_halo_leaves > MAX_HALO_LEAVES_CAP {
            return Err(corrupt());
        }
        let light_shard_start = r.u32()?;
        let light_shard_count = r.u32()?;
        let total_shards = r.u32()?;
        if (total_shards as usize) > MAX_TOTAL_SHARDS
            || light_shard_start.checked_add(light_shard_count) != Some(total_shards)
            || (expected_items == 0 && total_shards != 0)
            || (expected_items > 0 && total_shards == 0)
        {
            return Err(corrupt());
        }

        let id_bounds_len = r.u32()? as usize;
        if id_bounds_len > MAX_ID_BUCKETS {
            return Err(corrupt());
        }
        let mut id_bounds = Vec::with_capacity(id_bounds_len);
        for _ in 0..id_bounds_len {
            id_bounds.push(r.bytes(1, MAX_RECORD_ID_BYTES)?);
        }
        if id_bounds.windows(2).any(|w| w[0] >= w[1])
            || (total_shards == 0 && !id_bounds.is_empty())
        {
            return Err(corrupt());
        }

        let heavy_len = r.u32()? as usize;
        if heavy_len > MAX_TOTAL_SHARDS / 2 {
            return Err(corrupt());
        }
        let (types, type_count) = manifest.tree_key_types();
        let tree_types = &types[..type_count];
        let config = manifest.config();
        let dim = config.dimension();
        let center_bytes = dim.checked_mul(4).ok_or_else(corrupt)?;
        let mut heavy_trees: Vec<HeavyTreePlan> = Vec::with_capacity(heavy_len.min(1024));
        let mut expected_shard_start = 0_u32;

        for _ in 0..heavy_len {
            check()?;
            let tree_key = r.tree_key(tree_types)?;
            if let Some(prev) = heavy_trees.last()
                && prev.tree_key.as_bytes() >= tree_key.as_bytes()
            {
                return Err(corrupt());
            }

            let shard_start = r.u32()?;
            let shard_count = r.u32()?;
            let centers_len = r.u32()? as usize;
            if shard_start != expected_shard_start
                || shard_count < 2
                || centers_len != shard_count as usize
            {
                return Err(corrupt());
            }
            expected_shard_start = expected_shard_start
                .checked_add(shard_count)
                .filter(|&end| end <= light_shard_start)
                .ok_or_else(corrupt)?;
            let read_centers = |r: &mut ScratchCursor<'_>, len: usize| -> Result<Vec<Box<[f32]>>> {
                r.check_min_items(len, center_bytes)?;
                let mut out = Vec::with_capacity(len);
                for idx in 0..len {
                    if idx.is_multiple_of(256) {
                        check()?;
                    }
                    out.push(r.f32s(dim)?);
                }
                Ok(out)
            };
            let centers = read_centers(&mut r, centers_len)?;

            let super_len = r.u32()? as usize;
            if (centers_len < SUPER_INDEX_MIN_CENTERS && super_len != 0)
                || (centers_len >= SUPER_INDEX_MIN_CENTERS
                    && (super_len == 0 || super_len > centers_len))
            {
                return Err(corrupt());
            }
            let super_centers = read_centers(&mut r, super_len)?;
            let mut super_children = Vec::with_capacity(super_len);
            if super_len > 0 {
                let mut covered = vec![false; centers_len];
                for sc_idx in 0..super_len {
                    if sc_idx.is_multiple_of(64) {
                        check()?;
                    }
                    let list_len = r.u32()? as usize;
                    if list_len == 0 || list_len > centers_len {
                        return Err(corrupt());
                    }
                    r.check_min_items(list_len, 4)?;
                    let mut children = Vec::with_capacity(list_len);
                    let mut prev_child: Option<u32> = None;
                    for _ in 0..list_len {
                        let child = r.u32()?;
                        if child >= shard_count || prev_child.is_some_and(|prev| prev >= child) {
                            return Err(corrupt());
                        }
                        prev_child = Some(child);
                        covered[child as usize] = true;
                        children.push(child);
                    }
                    super_children.push(children);
                }
                if !covered.iter().all(|&c| c) {
                    return Err(corrupt());
                }
            }

            heavy_trees.push(HeavyTreePlan {
                tree_key,
                shard_start,
                shard_count,
                centers,
                super_centers,
                super_children,
            });
        }
        let needs_light =
            total_shards > 0 && (!config.tree_key_fields().is_empty() || heavy_trees.is_empty());
        if expected_shard_start != light_shard_start
            || (config.tree_key_fields().is_empty() && heavy_trees.len() > 1)
            || (needs_light != (light_shard_count > 0))
        {
            return Err(corrupt());
        }
        r.finish()?;
        Ok(Self {
            id_bounds,
            heavy_trees,
            light_shard_start,
            light_shard_count,
            total_shards,
            target_shard_rows,
            max_halo_leaves,
        })
    }
}

fn nearest_iter<'a>(
    kernel: &VectorKernel,
    vector: &[f32],
    centers: impl Iterator<Item = (usize, &'a [f32])>,
) -> usize {
    let mut best = 0_usize;
    let mut best_dist = f64::INFINITY;
    for (idx, center) in centers {
        let candidate = kernel.routing_distances_validated([center], vector)[0];
        let ord = candidate.total_cmp(&best_dist);
        if ord.is_lt() || (ord.is_eq() && idx < best) {
            best = idx;
            best_dist = candidate;
        }
    }
    best
}

pub(crate) fn nearest_center(
    kernel: &VectorKernel,
    vector: &[f32],
    centers: &[Box<[f32]>],
) -> usize {
    nearest_iter(
        kernel,
        vector,
        centers.iter().enumerate().map(|(i, c)| (i, c.as_ref())),
    )
}

/// Two-level hierarchical K-means when `k > 64` so large shard counts (`k <= 65,535`)
/// train in `O(N * sqrt(k))` distance evaluations instead of `O(N * k)`.
fn train_centers_hierarchical(
    kernel: &VectorKernel,
    entries: Vec<(Bytes, Box<[f32]>)>,
    k: usize,
    max_iters: usize,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<Box<[f32]>>> {
    if k <= 64 || entries.len() <= k {
        return train_centers(kernel, entries, k, max_iters, parallelism, check);
    }
    let super_k = (k as f64).sqrt().ceil().clamp(2.0, 256.0) as usize;
    let stride = (entries.len() / (super_k * 32).max(1)).max(1);
    let super_sample: Vec<_> = entries.iter().step_by(stride).cloned().collect();
    let super_centers =
        train_centers(kernel, super_sample, super_k, max_iters, parallelism, check)?;

    let mut buckets: Vec<Vec<(Bytes, Box<[f32]>)>> = vec![Vec::new(); super_centers.len()];
    for (idx, item) in entries.into_iter().enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        buckets[nearest_center(kernel, &item.1, &super_centers)].push(item);
    }
    buckets.retain(|b| !b.is_empty());
    let total_entries: usize = buckets.iter().map(Vec::len).sum();
    if buckets.is_empty() || total_entries == 0 {
        return Ok(super_centers);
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

    let mut all_centers = Vec::with_capacity(current_sum);
    for (bucket, sub_k) in buckets.into_iter().zip(sub_ks) {
        check()?;
        if sub_k == 1 {
            all_centers.push(Box::from(
                mean(kernel, bucket.iter().map(|(_, v)| v.as_ref()), 2)?.components(),
            ));
        } else {
            all_centers.extend(train_centers(
                kernel,
                bucket,
                sub_k,
                max_iters,
                parallelism,
                check,
            )?);
        }
    }
    Ok(all_centers)
}

/// Deterministic farthest-first + Lloyd K-means center training over a flat vector buffer
/// with optional parallel assignment (bit-identical across any thread count).
pub(crate) fn train_centers(
    kernel: &VectorKernel,
    mut entries: Vec<(Bytes, Box<[f32]>)>,
    k: usize,
    max_iters: usize,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<Box<[f32]>>> {
    if entries.is_empty() || k == 0 {
        return Ok(Vec::new());
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let n = entries.len();
    let dim = kernel.dimension();
    let mut flat_vecs = Vec::with_capacity(n.saturating_mul(dim));
    for (_, vec) in entries {
        flat_vecs.extend_from_slice(&vec);
    }

    let center: Box<[f32]> = match mean(kernel, flat_vecs.chunks_exact(dim), 2) {
        Ok(centroid) => Box::from(centroid.components()),
        Err(_) if kernel.is_cosine() => Box::from(&flat_vecs[..dim]),
        Err(err) => return Err(err),
    };

    let mut flat_seeds = Vec::with_capacity(k.saturating_mul(dim));
    let mut min_dists = vec![f64::INFINITY; n];
    for seed_idx in 0..k {
        if seed_idx.is_multiple_of(16) {
            check()?;
        }
        let mut farthest = 0;
        let mut max_d = f64::NEG_INFINITY;
        let prev = if seed_idx == 0 {
            &center[..]
        } else {
            &flat_seeds[(seed_idx - 1) * dim..seed_idx * dim]
        };
        for (i, vec) in flat_vecs.chunks_exact(dim).enumerate() {
            if i.is_multiple_of(4096) {
                check()?;
            }
            let d = kernel.routing_distances_validated([vec], prev)[0];
            min_dists[i] = if seed_idx <= 1 {
                d
            } else {
                min_dists[i].min(d)
            };
            if min_dists[i].total_cmp(&max_d).is_gt() {
                max_d = min_dists[i];
                farthest = i;
            }
        }
        flat_seeds.extend_from_slice(&flat_vecs[farthest * dim..(farthest + 1) * dim]);
    }

    let assign_workers = if n.saturating_mul(k).saturating_mul(dim) >= PARALLEL_ASSIGN_MIN_OPS {
        parallelism.max(1).min((n / 64).max(1))
    } else {
        1
    };

    let mut labels = vec![0_usize; n];
    let mut previous = vec![usize::MAX; n];
    let mut sums = vec![vec![0.0_f64; dim]; k];
    let mut counts = vec![0_usize; k];
    for _ in 0..max_iters {
        check()?;
        let assign_slice =
            |row_base: usize, dst_slice: &mut [usize], seeds: &[f32]| -> Result<()> {
                let vecs = &flat_vecs[row_base * dim..(row_base + dst_slice.len()) * dim];
                for (offset, (dst, vec)) in
                    dst_slice.iter_mut().zip(vecs.chunks_exact(dim)).enumerate()
                {
                    if offset.is_multiple_of(256) {
                        check()?;
                    }
                    *dst = nearest_iter(kernel, vec, seeds.chunks_exact(dim).take(k).enumerate());
                }
                Ok(())
            };
        if assign_workers <= 1 {
            assign_slice(0, &mut labels, &flat_seeds)?;
        } else {
            let chunk_rows = n.div_ceil(assign_workers).max(1);
            let seeds_ref = &flat_seeds;
            std::thread::scope(|scope| -> Result<()> {
                let mut chunks = labels.chunks_mut(chunk_rows).enumerate();
                let (_, first_chunk) = chunks.next().expect("non-empty");
                let handles: Vec<_> = chunks
                    .map(|(idx, slice)| {
                        scope.spawn(move || assign_slice(idx * chunk_rows, slice, seeds_ref))
                    })
                    .collect();
                let mut first_err = assign_slice(0, first_chunk, seeds_ref).err();
                for handle in handles {
                    let res = handle.join().map_err(|_| Error::new(ErrorKind::Other))?;
                    if first_err.is_none() {
                        first_err = res.err();
                    }
                }
                first_err.map_or(Ok(()), Err)
            })?;
        }

        for sum in &mut sums {
            sum.fill(0.0);
        }
        counts.fill(0);
        let mut changed = false;
        for (i, &label) in labels.iter().enumerate() {
            changed |= previous[i] != label;
            previous[i] = label;
            counts[label] += 1;
            add_to_sum(&mut sums[label], &flat_vecs[i * dim..(i + 1) * dim]);
        }
        if !changed {
            break;
        }
        for (label, sum) in sums.iter().enumerate() {
            if counts[label] != 0 {
                let centroid = finish_mean(kernel, sum, counts[label], 2)?;
                flat_seeds[label * dim..(label + 1) * dim].copy_from_slice(centroid.components());
            }
        }
    }

    Ok(flat_seeds.chunks_exact(dim).map(Box::from).collect())
}

fn build_super_index(
    kernel: &VectorKernel,
    centers: &[Box<[f32]>],
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<SuperIndex> {
    if centers.len() < SUPER_INDEX_MIN_CENTERS {
        return Ok((Vec::new(), Vec::new()));
    }
    let super_k = (centers.len() as f64).sqrt().ceil() as usize;
    let entries: Vec<(Bytes, Box<[f32]>)> = centers
        .iter()
        .enumerate()
        .map(|(i, c)| (Bytes::copy_from_slice(&(i as u32).to_be_bytes()), c.clone()))
        .collect();
    let super_centers =
        train_centers_hierarchical(kernel, entries, super_k, 8, parallelism, check)?;
    let mut super_children = vec![Vec::new(); super_centers.len()];
    for (idx, c) in centers.iter().enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        // Assign each coarse center to its 3 nearest super-centers to mitigate Voronoi boundary loss.
        let mut best = [(f64::INFINITY, usize::MAX); 3];
        for (sc_idx, sc) in super_centers.iter().enumerate() {
            let d = kernel.routing_distances_validated([c], sc)[0];
            if d.total_cmp(&best[2].0).is_lt() {
                let pos = best.partition_point(|&(bd, _)| bd.total_cmp(&d).is_le());
                if pos < 3 {
                    best.copy_within(pos..2, pos + 1);
                    best[pos] = (d, sc_idx);
                }
            }
        }
        for &(_, sc_idx) in &best {
            if sc_idx < super_centers.len() {
                super_children[sc_idx].push(idx as u32);
            }
        }
    }
    for list in &mut super_children {
        if list.is_empty() {
            list.push(0);
        }
    }
    Ok((super_centers, super_children))
}

struct HeavyCandidate<T> {
    tree_key: TreeKey,
    samples: T,
    est_rows: u64,
    shards: usize,
}

fn desired_shards(rows: u64, target_rows: usize) -> usize {
    rows.max(1)
        .div_ceil(target_rows as u64)
        .clamp(1, MAX_TOTAL_SHARDS as u64) as usize
}

/// Allocates coarse shard budgets across heavy trees and the shared light pool in one pass,
/// guaranteeing `sum(heavy.shards) + light_shards <= MAX_TOTAL_SHARDS` and preserving at least
/// one light shard whenever `has_tree_fields || heavy.is_empty()`.
fn allocate_shard_budgets<T>(
    heavy: &mut Vec<HeavyCandidate<T>>,
    total_items: u64,
    target_shard_rows: usize,
    has_tree_fields: bool,
) -> usize {
    let needs_light = has_tree_fields || heavy.is_empty();
    if heavy.is_empty() {
        return desired_shards(total_items, target_shard_rows);
    }

    let raw_heavy_est = heavy
        .iter()
        .fold(0_u64, |acc, c| acc.saturating_add(c.est_rows));
    let raw_light_want = if needs_light {
        desired_shards(total_items.saturating_sub(raw_heavy_est), target_shard_rows)
    } else {
        0
    };
    let heavy_want: usize = heavy.iter().map(|c| c.shards).sum();
    if heavy_want.saturating_add(raw_light_want) <= MAX_TOTAL_SHARDS {
        return raw_light_want;
    }

    let light_floor = if needs_light {
        let total_want = (heavy_want as u128).saturating_add(raw_light_want as u128);
        ((raw_light_want as u128 * MAX_TOTAL_SHARDS as u128) / total_want)
            .clamp(1, (MAX_TOTAL_SHARDS - 2) as u128) as usize
    } else {
        0
    };
    let heavy_budget = MAX_TOTAL_SHARDS - light_floor;
    if heavy.len() * 2 > heavy_budget {
        heavy.sort_by(|a, b| {
            b.est_rows
                .cmp(&a.est_rows)
                .then_with(|| a.tree_key.as_bytes().cmp(b.tree_key.as_bytes()))
        });
        heavy.truncate(heavy_budget / 2);
        heavy.sort_by(|a, b| a.tree_key.as_bytes().cmp(b.tree_key.as_bytes()));
    }
    let remaining_want: usize = heavy.iter().map(|c| c.shards).sum();
    if remaining_want > heavy_budget {
        let base = heavy.len() * 2;
        let extra_budget = heavy_budget.saturating_sub(base) as u128;
        let extra_want = remaining_want.saturating_sub(base).max(1) as u128;
        for cand in heavy.iter_mut() {
            let over = cand.shards.saturating_sub(2) as u128;
            cand.shards = 2 + ((over * extra_budget) / extra_want) as usize;
        }
    }
    if !needs_light {
        return 0;
    }
    let used_heavy: usize = heavy.iter().map(|c| c.shards).sum();
    let kept_heavy_est = heavy
        .iter()
        .fold(0_u64, |acc, c| acc.saturating_add(c.est_rows));
    desired_shards(
        total_items.saturating_sub(kept_heavy_est),
        target_shard_rows,
    )
    .min(MAX_TOTAL_SHARDS - used_heavy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, Metric, Value};

    fn test_manifest(dim: usize, metric: Metric, seed: u8) -> IndexManifest {
        IndexManifest::new(
            crate::storage::values::IndexLifecycle::Building,
            crate::api::LogicalIndexId::new(1).unwrap(),
            crate::api::IndexConfig::new(dim, metric).unwrap(),
            [seed; 32],
            Vec::new(),
        )
        .unwrap()
    }

    fn heavy_plan(
        centers: Vec<Box<[f32]>>,
        super_centers: Vec<Box<[f32]>>,
        super_children: Vec<Vec<u32>>,
        max_halo_leaves: usize,
    ) -> ShardPlan {
        let n = centers.len() as u32;
        ShardPlan {
            id_bounds: vec![Bytes::from_static(b"m")],
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: n,
                centers,
                super_centers,
                super_children,
            }],
            light_shard_start: n,
            light_shard_count: 0,
            total_shards: n,
            target_shard_rows: 128,
            max_halo_leaves,
        }
    }

    #[test]
    fn allocate_shard_budgets_respects_ceiling_and_light_pool_invariants() {
        let mut empty: Vec<HeavyCandidate<()>> = Vec::new();
        assert_eq!(allocate_shard_budgets(&mut empty, 1_000, 100, false), 10);

        let mut single = vec![HeavyCandidate {
            tree_key: TreeKey::encode(&[], &[]).unwrap(),
            samples: (),
            est_rows: 10_000,
            shards: 10,
        }];
        assert_eq!(allocate_shard_budgets(&mut single, 10_000, 1_000, false), 0);
        assert_eq!(single[0].shards, 10);

        for (n_trees, est_rows, shards, total) in [
            (40_000_i64, 100_u64, 2_usize, 1_000_000_000_u64),
            (10, 10_000_000, 10_000, 100_000_000),
        ] {
            let mut cands: Vec<HeavyCandidate<()>> = (0..n_trees)
                .map(|i| HeavyCandidate {
                    tree_key: TreeKey::encode(&[DataType::I64], &[Value::I64(i)]).unwrap(),
                    samples: (),
                    est_rows: est_rows.saturating_mul(i as u64 + 1),
                    shards,
                })
                .collect();
            let light = allocate_shard_budgets(&mut cands, total, 1_000, true);
            let heavy_sum: usize = cands.iter().map(|c| c.shards).sum();
            assert!(light >= 1 && heavy_sum + light <= MAX_TOTAL_SHARDS);
            assert!(cands.iter().all(|c| c.shards >= 2));
            assert!(
                cands
                    .windows(2)
                    .all(|w| w[0].tree_key.as_bytes() < w[1].tree_key.as_bytes())
            );
        }
    }

    #[test]
    fn plan_codec_race_bounds_and_super_index_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let manifest2 = test_manifest(2, Metric::L2, 3);
        let plan = heavy_plan(
            vec![Box::from([0.0_f32, 1.0]), Box::from([1.0_f32, 0.0])],
            Vec::new(),
            Vec::new(),
            37,
        );
        let path = dir.path().join("plan-race.bin");
        let barrier = std::sync::Barrier::new(4);
        let outcomes: Vec<(bool, usize, usize)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4_usize)
                .map(|idx| {
                    let mut p = plan.clone();
                    (p.target_shard_rows, p.max_halo_leaves) = (64 + idx * 32, 10 + idx * 5);
                    let (rp, mf, br) = (&path, &manifest2, &barrier);
                    scope.spawn(move || {
                        let q = ScratchQuota::new(1024 * 1024);
                        br.wait();
                        let won = p.save_if_absent(rp, &q, &|| Ok(())).unwrap();
                        let eff = if won {
                            assert!(q.written() > 0);
                            p
                        } else {
                            assert_eq!(q.written(), 0);
                            q.ensure_headroom(1024 * 1024, &[]).unwrap();
                            ShardPlan::load(rp, mf, 100, &|| Ok(())).unwrap()
                        };
                        (won, eff.target_shard_rows, eff.max_halo_leaves)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(outcomes.iter().filter(|(won, _, _)| *won).count(), 1);
        assert!(
            outcomes
                .iter()
                .all(|&(_, r, h)| (r, h) == (outcomes[0].1, outcomes[0].2))
        );

        let mut raw = std::fs::read(&path).unwrap();
        let body_len = raw.len() - 8;
        for invalid in [0_u32, (MAX_HALO_LEAVES_CAP as u32) + 1] {
            raw[16..20].copy_from_slice(&invalid.to_be_bytes());
            let csum = xxh3_64(&raw[..body_len]);
            raw[body_len..].copy_from_slice(&csum.to_be_bytes());
            std::fs::write(&path, &raw).unwrap();
            assert_eq!(
                ShardPlan::load(&path, &manifest2, 100, &|| Ok(()))
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Corruption
            );
        }

        let manifest4 = test_manifest(4, Metric::L2, 5);
        let kernel = kernel_for(&manifest4).unwrap();
        let centers: Vec<Box<[f32]>> = (0..40_usize)
            .map(|i| Box::from([i as f32, (i * 3 % 11) as f32, (i % 5) as f32, 1.0]))
            .collect();
        let (sc, children) = build_super_index(&kernel, &centers, 2, &|| Ok(())).unwrap();
        let super_plan = heavy_plan(centers.clone(), sc.clone(), children.clone(), 64);
        let super_path = dir.path().join("plan-super.bin");
        assert!(
            super_plan
                .save_if_absent(&super_path, &ScratchQuota::new(4 << 20), &|| Ok(()))
                .unwrap()
        );
        let loaded = ShardPlan::load(&super_path, &manifest4, 10_000, &|| Ok(())).unwrap();
        assert_eq!(
            (
                &loaded.heavy_trees[0].super_centers,
                &loaded.heavy_trees[0].super_children
            ),
            (&sc, &children)
        );

        type Mutator<'a> = (&'static str, &'a dyn Fn(&mut ShardPlan));
        let n_centers = centers.len() as u32;
        let cases: [Mutator<'_>; 6] = [
            ("oob", &|b| {
                b.heavy_trees[0].super_children[0].push(n_centers)
            }),
            ("empty", &|b| b.heavy_trees[0].super_children[0].clear()),
            ("dup", &|b| {
                let first = b.heavy_trees[0].super_children[0][0];
                b.heavy_trees[0].super_children[0].insert(0, first);
            }),
            ("uncovered", &|b| {
                for ch in &mut b.heavy_trees[0].super_children {
                    ch.retain(|&c| c != n_centers - 1);
                    if ch.is_empty() {
                        ch.push(0);
                    }
                }
            }),
            ("missing", &|b| {
                b.heavy_trees[0].super_centers.clear();
                b.heavy_trees[0].super_children.clear();
            }),
            ("small", &|b| {
                b.heavy_trees[0].centers.truncate(4);
                (
                    b.heavy_trees[0].shard_count,
                    b.light_shard_start,
                    b.total_shards,
                ) = (4, 4, 4);
                b.heavy_trees[0].super_centers.truncate(1);
                b.heavy_trees[0].super_children = vec![vec![0, 1, 2, 3]];
            }),
        ];
        for (name, mutate) in cases {
            let mut bad = super_plan.clone();
            mutate(&mut bad);
            let p = dir.path().join(name);
            let mut full = bad.encode_bytes(false).unwrap();
            full.extend_from_slice(&xxh3_64(&full).to_be_bytes());
            std::fs::write(&p, full).unwrap();
            assert_eq!(
                ShardPlan::load(&p, &manifest4, 10_000, &|| Ok(()))
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Corruption
            );
        }
    }

    #[test]
    fn train_centers_parallel_assignment_is_bit_identical_to_sequential() {
        let (dim, n, k) = (64_usize, 512_usize, 8_usize);
        assert!(n * k * dim >= PARALLEL_ASSIGN_MIN_OPS);
        for metric in [Metric::L2, Metric::Cosine] {
            let kernel = kernel_for(&test_manifest(dim, metric, 11)).unwrap();
            let entries: Vec<(Bytes, Box<[f32]>)> = (0..n)
                .map(|i| {
                    let raw: Vec<f32> = (0..dim)
                        .map(|d| ((((i % 128) as f32) * 13.0 + d as f32 * 7.0) % 29.0) + 1.0)
                        .collect();
                    (
                        Bytes::copy_from_slice(&(i as u32).to_be_bytes()),
                        kernel.preprocess(&raw).unwrap(),
                    )
                })
                .collect();
            let seq = train_centers(&kernel, entries.clone(), k, 8, 1, &|| Ok(())).unwrap();
            for p in [2, 4, 8] {
                let par = train_centers(&kernel, entries.clone(), k, 8, p, &|| Ok(())).unwrap();
                assert_eq!(seq.len(), par.len());
                assert!(seq.iter().zip(&par).all(|(a, b)| {
                    a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                }));
            }
        }
    }
}
