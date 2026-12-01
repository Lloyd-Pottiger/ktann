//! Deterministic coarse-shard and Record-ID-bucket planning from a bounded sample.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::fmt;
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
    read_checksummed_bytes, write_checksummed_bytes_if_absent,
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

impl fmt::Debug for HeavyTreePlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeavyTreePlan")
            .field("tree_key", &"[REDACTED]")
            .field("shard_start", &self.shard_start)
            .field("shard_count", &self.shard_count)
            .field("centers", &self.centers.len())
            .finish_non_exhaustive()
    }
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

impl fmt::Debug for ShardPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShardPlan")
            .field("id_bounds", &self.id_bounds.len())
            .field("heavy_trees", &self.heavy_trees.len())
            .field("light_shard_start", &self.light_shard_start)
            .field("light_shard_count", &self.light_shard_count)
            .field("total_shards", &self.total_shards)
            .field("target_shard_rows", &self.target_shard_rows)
            .field("max_halo_leaves", &self.max_halo_leaves)
            .finish()
    }
}

struct SampledRow {
    hash: u128,
    id: Bytes,
    tree_key: TreeKey,
    rot_vec: Box<[f32]>,
}

impl PartialEq for SampledRow {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for SampledRow {}

impl PartialOrd for SampledRow {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SampledRow {
    fn cmp(&self, other: &Self) -> Ordering {
        self.hash
            .cmp(&other.hash)
            .then_with(|| self.id.cmp(&other.id))
    }
}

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
        let mut heap: BinaryHeap<SampledRow> = BinaryHeap::new();
        let mut vec_buf = vec![0.0_f32; config.dimension()];

        let seg_stride = if segments.len() > sample_cap {
            (segments.len() / sample_cap.max(1)).max(1)
        } else {
            1
        };
        let visited_segs = segments.len().div_ceil(seg_stride).max(1);
        for seg_idx in (0..segments.len()).step_by(seg_stride) {
            check()?;
            let seg_meta = &segments[seg_idx];
            let stride = if total_items <= sample_cap as u64 {
                1
            } else {
                let per_seg_target =
                    ((sample_cap as u128 * 2) / visited_segs as u128).max(1) as u64;
                (seg_meta.items / per_seg_target).max(1)
            };
            let reader = if stride > 8 {
                snapshot.encoded_segment_strided(seg_idx)?
            } else {
                snapshot.encoded_segment(seg_idx)?
            };
            let mut visited = 0_u64;
            reader.visit_strided_frames(stride, |frame_bytes| {
                if visited.is_multiple_of(64) {
                    check()?;
                }
                visited += 1;
                let (id, fields, _) = source::decode_into_buf(config, frame_bytes, &mut vec_buf)?;
                let tree_key = source::project_tree_key(manifest, &fields)?;
                let rot_vec = kernel.preprocess(&vec_buf)?;
                let item = SampledRow {
                    hash: xxh3_128_with_seed(&id, SAMPLE_SEED),
                    id,
                    tree_key,
                    rot_vec,
                };
                if heap.len() < sample_cap {
                    heap.push(item);
                } else if heap.peek().is_some_and(|max| &item < max) {
                    heap.pop();
                    heap.push(item);
                }
                Ok(())
            })?;
        }

        let mut samples: Vec<SampledRow> = heap.into_vec();
        samples.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        let sample_len = samples.len().max(1);

        // Quantile Record ID bounds for balanced, non-overlapping ID buckets.
        let desired_buckets = total_items
            .div_ceil(TARGET_ID_BUCKET_ROWS)
            .clamp(1, MAX_ID_BUCKETS as u64) as usize;
        let mut unique_ids: Vec<&Bytes> = Vec::with_capacity(samples.len());
        for s in &samples {
            if unique_ids.last().is_none_or(|prev| *prev != &s.id) {
                unique_ids.push(&s.id);
            }
        }
        let bucket_count = desired_buckets.min(unique_ids.len().max(1));
        let mut id_bounds = Vec::with_capacity(bucket_count.saturating_sub(1));
        for b in 1..bucket_count {
            let idx = (b * unique_ids.len()) / bucket_count;
            let candidate = unique_ids[idx].clone();
            if id_bounds.last().is_none_or(|prev| prev < &candidate) {
                id_bounds.push(candidate);
            }
        }

        // Group sample by Tree Key to distinguish heavy trees from light trees.
        let mut by_tree: TreeSampleMap = BTreeMap::new();
        for s in samples {
            by_tree
                .entry(Bytes::copy_from_slice(s.tree_key.as_bytes()))
                .or_insert_with(|| (s.tree_key, Vec::new()))
                .1
                .push((s.id, s.rot_vec));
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

        let plan_parallelism = default_plan_parallelism();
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
                nearest_indexed_center(kernel, rot_vec, &heavy.centers, &heavy.super_children[sc])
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

    /// Atomically publishes the deterministic plan to `workspace/{token}/plan-e{epoch}.bin`
    /// only if it does not yet exist (`Ok(true)`), returning `Ok(false)` when a collaborative
    /// peer already published the winning plan so callers can reload it.
    pub(crate) fn save_if_absent(
        &self,
        path: &Path,
        quota: &ScratchQuota,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<bool> {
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
            if heavy.super_centers.len() != heavy.super_children.len() {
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
        Ok(write_checksummed_bytes_if_absent(path, &w.into_bytes(), quota, check)?.is_some())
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
            let bound = r.non_empty_bytes(MAX_RECORD_ID_BYTES)?;
            id_bounds.push(bound);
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
            r.check_min_items(centers_len, center_bytes)?;
            expected_shard_start = expected_shard_start
                .checked_add(shard_count)
                .filter(|&end| end <= light_shard_start)
                .ok_or_else(corrupt)?;

            let mut centers = Vec::with_capacity(centers_len);
            for c_idx in 0..centers_len {
                if c_idx.is_multiple_of(256) {
                    check()?;
                }
                centers.push(r.f32s(dim)?);
            }

            let super_len = r.u32()? as usize;
            if centers_len < SUPER_INDEX_MIN_CENTERS {
                if super_len != 0 {
                    return Err(corrupt());
                }
            } else if super_len == 0 || super_len > centers_len {
                return Err(corrupt());
            }
            r.check_min_items(super_len, center_bytes)?;
            let mut super_centers = Vec::with_capacity(super_len);
            for sc_idx in 0..super_len {
                if sc_idx.is_multiple_of(256) {
                    check()?;
                }
                super_centers.push(r.f32s(dim)?);
            }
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

fn nearest_by(
    kernel: &VectorKernel,
    vector: &[f32],
    centers: &[Box<[f32]>],
    indices: Option<&[u32]>,
) -> usize {
    let len = indices.map_or(centers.len(), <[u32]>::len);
    let idx_at = |pos: usize| indices.map_or(pos, |ix| ix[pos] as usize);
    let mut best = idx_at(0);
    let mut best_dist = f64::INFINITY;
    for pos in 0..len {
        let idx = idx_at(pos);
        let candidate = kernel.routing_distances_validated([&centers[idx]], vector)[0];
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
    nearest_by(kernel, vector, centers, None)
}

fn nearest_indexed_center(
    kernel: &VectorKernel,
    vector: &[f32],
    centers: &[Box<[f32]>],
    indices: &[u32],
) -> u32 {
    nearest_by(kernel, vector, centers, Some(indices)) as u32
}

fn default_plan_parallelism() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 8)
}

fn nearest_flat_center(
    kernel: &VectorKernel,
    vector: &[f32],
    flat_centers: &[f32],
    dim: usize,
    k: usize,
) -> usize {
    let mut best = 0_usize;
    let mut best_dist = f64::INFINITY;
    for (idx, center) in flat_centers.chunks_exact(dim).take(k).enumerate() {
        let candidate = kernel.routing_distances_validated([center], vector)[0];
        let ord = candidate.total_cmp(&best_dist);
        if ord.is_lt() || (ord.is_eq() && idx < best) {
            best = idx;
            best_dist = candidate;
        }
    }
    best
}

/// Two-level hierarchical K-means when `k > 64` so large shard counts (`k <= 65,535`)
/// train in `O(N * sqrt(k))` distance evaluations instead of `O(N * k)`.
fn train_centers_hierarchical(
    kernel: &VectorKernel,
    mut entries: Vec<(Bytes, Box<[f32]>)>,
    k: usize,
    max_iters: usize,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<Box<[f32]>>> {
    if k <= 64 {
        return train_centers_with_parallelism(kernel, entries, k, max_iters, parallelism, check);
    }
    if entries.len() <= k {
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut out = Vec::with_capacity(k);
        for (i, (_, v)) in entries.into_iter().enumerate() {
            if i.is_multiple_of(256) {
                check()?;
            }
            out.push(kernel.normalize_centroid(&v)?);
        }
        while out.len() < k && !out.is_empty() {
            out.push(out[0].clone());
        }
        return Ok(out);
    }
    let super_k = (k as f64).sqrt().ceil().clamp(2.0, 256.0) as usize;
    let stride = (entries.len() / (super_k * 32).max(1)).max(1);
    let super_sample: Vec<_> = entries.iter().step_by(stride).cloned().collect();
    let super_centers = train_centers_with_parallelism(
        kernel,
        super_sample,
        super_k,
        max_iters,
        parallelism,
        check,
    )?;

    let mut buckets: Vec<Vec<(Bytes, Box<[f32]>)>> = vec![Vec::new(); super_centers.len()];
    for (idx, item) in entries.into_iter().enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let b = nearest_center(kernel, &item.1, &super_centers);
        buckets[b].push(item);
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
    while current_sum > k {
        if let Some((idx, _)) = sub_ks
            .iter()
            .enumerate()
            .filter(|&(_, &sk)| sk > 1)
            .max_by_key(|&(i, &sk)| (sk, buckets[i].len()))
        {
            sub_ks[idx] -= 1;
            current_sum -= 1;
        } else {
            break;
        }
    }
    while current_sum < k {
        if let Some((idx, _)) = sub_ks
            .iter()
            .enumerate()
            .filter(|&(i, &sk)| sk < buckets[i].len())
            .max_by_key(|&(i, &sk)| buckets[i].len() / (sk + 1))
        {
            sub_ks[idx] += 1;
            current_sum += 1;
        } else {
            break;
        }
    }

    let mut all_centers = Vec::with_capacity(current_sum);
    for (bucket, sub_k) in buckets.into_iter().zip(sub_ks) {
        check()?;
        if sub_k == 1 {
            let centroid = mean(kernel, bucket.iter().map(|(_, v)| v.as_ref()), 2)?;
            all_centers.push(Box::from(centroid.components()));
        } else {
            all_centers.extend(train_centers_with_parallelism(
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

/// Deterministic farthest-first + Lloyd K-means center training shared by coarse shard
/// planning, leaf construction, and bottom-up internal partition grouping.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper over train_centers_with_parallelism"
    )
)]
pub(crate) fn train_centers(
    kernel: &VectorKernel,
    entries: Vec<(Bytes, Box<[f32]>)>,
    k: usize,
    max_iters: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<Box<[f32]>>> {
    train_centers_with_parallelism(kernel, entries, k, max_iters, 1, check)
}

/// Deterministic farthest-first + Lloyd K-means center training over a flat contiguous vector
/// buffer with optional parallel assignment (producing bit-identical centroids across any
/// thread count because centroid sums are accumulated sequentially in canonical ID order).
pub(crate) fn train_centers_with_parallelism(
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
        if assign_workers <= 1 {
            for (i, vec) in flat_vecs.chunks_exact(dim).enumerate() {
                if i.is_multiple_of(256) {
                    check()?;
                }
                labels[i] = nearest_flat_center(kernel, vec, &flat_seeds, dim, k);
            }
        } else {
            let chunk_rows = n.div_ceil(assign_workers).max(1);
            let seeds_ref = &flat_seeds;
            let vecs_ref = &flat_vecs;
            std::thread::scope(|scope| -> Result<()> {
                let mut chunks: Vec<(usize, &mut [usize])> = labels
                    .chunks_mut(chunk_rows)
                    .enumerate()
                    .map(|(idx, slice)| (idx * chunk_rows, slice))
                    .collect();
                let first = chunks.remove(0);
                let mut handles = Vec::with_capacity(chunks.len());
                for (row_base, label_chunk) in chunks {
                    handles.push(scope.spawn(move || -> Result<()> {
                        let start = row_base * dim;
                        let end = (row_base + label_chunk.len()) * dim;
                        for (offset, (dst, vec)) in label_chunk
                            .iter_mut()
                            .zip(vecs_ref[start..end].chunks_exact(dim))
                            .enumerate()
                        {
                            if offset.is_multiple_of(256) {
                                check()?;
                            }
                            *dst = nearest_flat_center(kernel, vec, seeds_ref, dim, k);
                        }
                        Ok(())
                    }));
                }
                let (first_base, first_chunk) = first;
                let start = first_base * dim;
                let end = (first_base + first_chunk.len()) * dim;
                let mut first_err = None;
                for (offset, (dst, vec)) in first_chunk
                    .iter_mut()
                    .zip(vecs_ref[start..end].chunks_exact(dim))
                    .enumerate()
                {
                    if offset.is_multiple_of(256)
                        && let Err(err) = check()
                    {
                        first_err = Some(err);
                        break;
                    }
                    *dst = nearest_flat_center(kernel, vec, seeds_ref, dim, k);
                }
                for handle in handles {
                    let res = handle.join().map_err(|_| Error::new(ErrorKind::Other))?;
                    if first_err.is_none()
                        && let Err(err) = res
                    {
                        first_err = Some(err);
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(())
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
    use crate::api::{DataType, Value};

    fn tk(id: i64) -> TreeKey {
        TreeKey::encode(&[DataType::I64], &[Value::I64(id)]).unwrap()
    }

    #[test]
    fn allocate_shard_budgets_respects_ceiling_and_light_pool_invariants() {
        // Empty heavy candidates allocate only light shards.
        let mut empty: Vec<HeavyCandidate<()>> = Vec::new();
        assert_eq!(allocate_shard_budgets(&mut empty, 1_000, 100, false), 10);

        // Single-tree schema with one heavy tree needs no light shards.
        let mut single = vec![HeavyCandidate {
            tree_key: TreeKey::encode(&[], &[]).unwrap(),
            samples: (),
            est_rows: 10_000,
            shards: 10,
        }];
        assert_eq!(allocate_shard_budgets(&mut single, 10_000, 1_000, false), 0);
        assert_eq!(single[0].shards, 10);

        // Over-subscribed candidates (> MAX_TOTAL_SHARDS / 2 heavy trees) truncate to largest
        // trees in canonical TreeKey order while reserving light shards within the global cap.
        let mut many: Vec<HeavyCandidate<()>> = (0..40_000_i64)
            .map(|i| HeavyCandidate {
                tree_key: tk(i),
                samples: (),
                est_rows: (i as u64 + 1) * 100,
                shards: 2,
            })
            .collect();
        let light = allocate_shard_budgets(&mut many, 1_000_000_000, 1_000, true);
        let heavy_sum: usize = many.iter().map(|c| c.shards).sum();
        assert!(light >= 1);
        assert!(heavy_sum + light <= MAX_TOTAL_SHARDS);
        assert!(many.iter().all(|c| c.shards >= 2));
        assert!(
            many.windows(2)
                .all(|w| w[0].tree_key.as_bytes() < w[1].tree_key.as_bytes())
        );

        // Over-subscribed proportional scaling keeps every heavy tree >= 2 and total <= cap.
        let mut scaled: Vec<HeavyCandidate<()>> = (0..10_i64)
            .map(|i| HeavyCandidate {
                tree_key: tk(i),
                samples: (),
                est_rows: 10_000_000,
                shards: 10_000,
            })
            .collect();
        let light_scaled = allocate_shard_budgets(&mut scaled, 100_000_000, 1_000, true);
        let heavy_scaled: usize = scaled.iter().map(|c| c.shards).sum();
        assert!(light_scaled >= 1);
        assert!(heavy_scaled + light_scaled <= MAX_TOTAL_SHARDS);
        assert!(scaled.iter().all(|c| c.shards >= 2));
    }

    #[test]
    fn plan_codec_persists_max_halo_leaves_and_rejects_out_of_bounds_values() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plan-e1.bin");
        let quota = ScratchQuota::new(1024 * 1024);
        let config = crate::api::IndexConfig::new(2, crate::api::Metric::L2).unwrap();
        let manifest = IndexManifest::new(
            crate::storage::values::IndexLifecycle::Building,
            crate::api::LogicalIndexId::new(1).unwrap(),
            config,
            [3; 32],
            Vec::new(),
        )
        .unwrap();
        let plan = ShardPlan {
            id_bounds: vec![Bytes::from_static(b"mid")],
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: 2,
                centers: vec![Box::from([0.0_f32, 1.0]), Box::from([1.0_f32, 0.0])],
                super_centers: Vec::new(),
                super_children: Vec::new(),
            }],
            light_shard_start: 2,
            light_shard_count: 0,
            total_shards: 2,
            target_shard_rows: 128,
            max_halo_leaves: 37,
        };
        assert!(plan.save_if_absent(&path, &quota, &|| Ok(())).unwrap());
        let first_written = quota.written();
        assert!(first_written > 0);

        // Concurrent peer with divergent layout loses `save_if_absent`, leaves the winner's
        // file untouched, and does not charge committed/written quota bytes.
        let mut rival = plan.clone();
        rival.target_shard_rows = 512;
        rival.max_halo_leaves = 99;
        let rival_quota = ScratchQuota::new(1024 * 1024);
        assert!(
            !rival
                .save_if_absent(&path, &rival_quota, &|| Ok(()))
                .unwrap()
        );
        assert_eq!(rival_quota.written(), 0);
        // Ensure losing peer released its reservation so full quota headroom remains available.
        rival_quota.ensure_headroom(1024 * 1024, &[]).unwrap();

        let loaded = ShardPlan::load(&path, &manifest, 100, &|| Ok(())).unwrap();
        assert_eq!(loaded.target_shard_rows, 128);
        assert_eq!(loaded.max_halo_leaves, 37);
        assert_eq!(loaded.total_shards, 2);

        // Concurrent barrier-synchronized peers with distinct plans must elect exactly one
        // winner via `save_if_absent` and all converge on the winner's `ShardPlan` on load.
        let race_path = dir.path().join("plan-race.bin");
        let barrier = std::sync::Barrier::new(4);
        let outcomes: Vec<(bool, usize, usize)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4_usize)
                .map(|idx| {
                    let mut p = plan.clone();
                    p.target_shard_rows = 64 + idx * 32;
                    p.max_halo_leaves = 10 + idx * 5;
                    let race_path = &race_path;
                    let manifest = &manifest;
                    let barrier = &barrier;
                    scope.spawn(move || {
                        let q = ScratchQuota::new(1024 * 1024);
                        barrier.wait();
                        let won = p.save_if_absent(race_path, &q, &|| Ok(())).unwrap();
                        let effective = if won {
                            p
                        } else {
                            assert_eq!(q.written(), 0);
                            ShardPlan::load(race_path, manifest, 100, &|| Ok(())).unwrap()
                        };
                        (won, effective.target_shard_rows, effective.max_halo_leaves)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(outcomes.iter().filter(|(won, _, _)| *won).count(), 1);
        let first = (outcomes[0].1, outcomes[0].2);
        assert!(
            outcomes
                .iter()
                .all(|&(_, rows, halo)| (rows, halo) == first)
        );

        // Corrupt `max_halo_leaves` to 0 and `MAX_HALO_LEAVES_CAP + 1` with valid checksum.
        let mut raw = std::fs::read(&path).unwrap();
        let body_len = raw.len() - 8;
        for invalid in [0_u32, (MAX_HALO_LEAVES_CAP as u32) + 1] {
            raw[16..20].copy_from_slice(&invalid.to_be_bytes());
            let csum = xxh3_64(&raw[..body_len]);
            raw[body_len..].copy_from_slice(&csum.to_be_bytes());
            std::fs::write(&path, &raw).unwrap();
            assert_eq!(
                ShardPlan::load(&path, &manifest, 100, &|| Ok(()))
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        }
    }

    #[test]
    fn plan_codec_persists_super_index_and_fails_closed_on_corrupt_super_index() {
        let dir = tempfile::tempdir().unwrap();
        let quota = ScratchQuota::new(4 * 1024 * 1024);
        let config = crate::api::IndexConfig::new(4, crate::api::Metric::L2).unwrap();
        let manifest = IndexManifest::new(
            crate::storage::values::IndexLifecycle::Building,
            crate::api::LogicalIndexId::new(1).unwrap(),
            config,
            [5; 32],
            Vec::new(),
        )
        .unwrap();
        let kernel = kernel_for(&manifest).unwrap();
        let centers: Vec<Box<[f32]>> = (0..40_usize)
            .map(|i| Box::from([i as f32, (i * 3 % 11) as f32, (i % 5) as f32, 1.0]))
            .collect();
        let (super_centers, super_children) =
            build_super_index(&kernel, &centers, 2, &|| Ok(())).unwrap();
        assert!(!super_centers.is_empty());
        assert_eq!(super_centers.len(), super_children.len());

        let plan = ShardPlan {
            id_bounds: vec![Bytes::from_static(b"m")],
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: centers.len() as u32,
                centers: centers.clone(),
                super_centers: super_centers.clone(),
                super_children: super_children.clone(),
            }],
            light_shard_start: centers.len() as u32,
            light_shard_count: 0,
            total_shards: centers.len() as u32,
            target_shard_rows: 128,
            max_halo_leaves: 64,
        };
        let path = dir.path().join("plan-super.bin");
        assert!(plan.save_if_absent(&path, &quota, &|| Ok(())).unwrap());
        let loaded = ShardPlan::load(&path, &manifest, 10_000, &|| Ok(())).unwrap();
        assert_eq!(loaded.heavy_trees[0].super_centers, super_centers);
        assert_eq!(loaded.heavy_trees[0].super_children, super_children);

        // Fail-closed checks on tampered super_index shapes (re-checksummed).
        let write_and_expect_corrupt = |name: &str, bad: &ShardPlan| {
            let p = dir.path().join(name);
            let mut w = ScratchWriter::new();
            w.raw(PLAN_MAGIC);
            w.u64(bad.target_shard_rows as u64);
            w.u32(bad.max_halo_leaves as u32);
            w.u32(bad.light_shard_start);
            w.u32(bad.light_shard_count);
            w.u32(bad.total_shards);
            w.len_u32(bad.id_bounds.len()).unwrap();
            for b in &bad.id_bounds {
                w.sized(b).unwrap();
            }
            w.len_u32(bad.heavy_trees.len()).unwrap();
            for h in &bad.heavy_trees {
                w.sized(h.tree_key.as_bytes()).unwrap();
                w.u32(h.shard_start);
                w.u32(h.shard_count);
                w.len_u32(h.centers.len()).unwrap();
                for c in &h.centers {
                    w.f32s(c).unwrap();
                }
                w.len_u32(h.super_centers.len()).unwrap();
                for sc in &h.super_centers {
                    w.f32s(sc).unwrap();
                }
                for ch in &h.super_children {
                    w.len_u32(ch.len()).unwrap();
                    for &child in ch {
                        w.u32(child);
                    }
                }
            }
            let body = w.into_bytes();
            let mut full = body.clone();
            full.extend_from_slice(&xxh3_64(&body).to_be_bytes());
            std::fs::write(&p, full).unwrap();
            assert_eq!(
                ShardPlan::load(&p, &manifest, 10_000, &|| Ok(()))
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        };

        // 1. Out-of-range child index.
        let mut bad_oob = plan.clone();
        bad_oob.heavy_trees[0].super_children[0].push(centers.len() as u32);
        write_and_expect_corrupt("bad-oob.bin", &bad_oob);

        // 2. Empty child list.
        let mut bad_empty = plan.clone();
        bad_empty.heavy_trees[0].super_children[0].clear();
        write_and_expect_corrupt("bad-empty.bin", &bad_empty);

        // 3. Unsorted / duplicate child list.
        let mut bad_dup = plan.clone();
        let first = bad_dup.heavy_trees[0].super_children[0][0];
        bad_dup.heavy_trees[0].super_children[0].insert(0, first);
        write_and_expect_corrupt("bad-dup.bin", &bad_dup);

        // 4. Uncovered center (remove center 39 from every super_children list).
        let mut bad_uncovered = plan.clone();
        for ch in &mut bad_uncovered.heavy_trees[0].super_children {
            ch.retain(|&c| c != (centers.len() as u32 - 1));
            if ch.is_empty() {
                ch.push(0);
            }
        }
        write_and_expect_corrupt("bad-uncovered.bin", &bad_uncovered);

        // 5. Missing super_index when centers.len() >= 32.
        let mut bad_missing = plan.clone();
        bad_missing.heavy_trees[0].super_centers.clear();
        bad_missing.heavy_trees[0].super_children.clear();
        write_and_expect_corrupt("bad-missing.bin", &bad_missing);

        // 6. Unexpected super_index when centers.len() < 32.
        let mut bad_small = plan;
        bad_small.heavy_trees[0].centers.truncate(4);
        bad_small.heavy_trees[0].shard_count = 4;
        bad_small.light_shard_start = 4;
        bad_small.total_shards = 4;
        bad_small.heavy_trees[0].super_centers.truncate(1);
        bad_small.heavy_trees[0].super_children = vec![vec![0, 1, 2, 3]];
        write_and_expect_corrupt("bad-small.bin", &bad_small);
    }

    #[test]
    fn train_centers_parallel_assignment_is_bit_identical_to_sequential() {
        let dim = 64_usize;
        let n = 512_usize;
        let k = 8_usize;
        assert!(n * k * dim >= PARALLEL_ASSIGN_MIN_OPS);
        for metric in [crate::api::Metric::L2, crate::api::Metric::Cosine] {
            let config = crate::api::IndexConfig::new(dim, metric).unwrap();
            let manifest = IndexManifest::new(
                crate::storage::values::IndexLifecycle::Building,
                crate::api::LogicalIndexId::new(1).unwrap(),
                config,
                [11; 32],
                Vec::new(),
            )
            .unwrap();
            let kernel = kernel_for(&manifest).unwrap();
            let entries: Vec<(Bytes, Box<[f32]>)> = (0..n)
                .map(|i| {
                    // Include periodic identical vectors to stress deterministic tie-breaking.
                    let base = (i % 128) as f32;
                    let raw: Vec<f32> = (0..dim)
                        .map(|d| ((base * 13.0 + d as f32 * 7.0) % 29.0) + 1.0)
                        .collect();
                    let rot = kernel.preprocess(&raw).unwrap();
                    (Bytes::copy_from_slice(&(i as u32).to_be_bytes()), rot)
                })
                .collect();

            let seq = train_centers(&kernel, entries.clone(), k, 8, &|| Ok(())).unwrap();
            for p in [2, 4, 8] {
                let par =
                    train_centers_with_parallelism(&kernel, entries.clone(), k, 8, p, &|| Ok(()))
                        .unwrap();
                assert_eq!(seq.len(), par.len());
                for (a, b) in seq.iter().zip(&par) {
                    assert_eq!(a.len(), b.len());
                    for (&x, &y) in a.iter().zip(b.iter()) {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                }
            }
        }
    }
}
