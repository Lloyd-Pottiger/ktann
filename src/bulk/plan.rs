//! Deterministic coarse-shard and Record-ID-bucket planning from a bounded sample.
//!
//! Samples segments deterministically (`MAX_PLAN_SAMPLES = 131_072`, bounded by
//! `memory_bytes / 2`) to build up to `4,096` quantile Record-ID buckets and
//! up to `65,536` Coarse Shards (`HeavyTreePlan` via deterministic uniform
//! seeding + fixed-order eight-chain `f32` Lloyd with donor-split revival of
//! empty/starved clusters and optional two-level `super_index` when `k >= 256`,
//! plus hashed light Tree Keys). Serializes collaborative plans with magic
//! `KTANNPL4`.

use std::collections::{BTreeMap, BinaryHeap};
use std::path::Path;

use bytes::Bytes;
use xxhash_rust::xxh3::{xxh3_64, xxh3_128_with_seed};

use crate::api::{Error, ErrorKind, MAX_RECORD_ID_BYTES, Result};
use crate::maintenance::routing::kernel_for;
use crate::search::numeric::{VectorKernel, add_to_centroid_sum, compare_finite};
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexManifest, source};

use super::clustering::{self, max_abs_finite};

use super::files::corrupt;
use super::input::InputSnapshot;
use super::sharded::{
    ScratchCursor, ScratchQuota, ScratchWriter, read_checksummed_bytes, write_checksummed_bytes,
};

pub(super) const SAMPLE_SEED: u64 = 0x6b74_616e_6e62_756c;
const PLAN_MAGIC: &[u8; 8] = b"KTANNPL4";
const MAX_PLAN_SAMPLES: usize = 131_072;
const SHARD_PLAN_SAMPLES_PER_SHARD: usize = 128;
const SUPER_SAMPLES_PER_CENTER: usize = 64;
const MAX_ID_BUCKETS: usize = 4_096;
const TARGET_ID_BUCKET_ROWS: u64 = 16_384;
const DEFAULT_SHARD_TARGET_ROWS: u64 = 16_384;
pub(crate) const MAX_TOTAL_SHARDS: usize = 65_536;
const SUPER_INDEX_MIN_CENTERS: usize = 256;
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

type TreeSampleMap = BTreeMap<Bytes, (TreeKey, Vec<(Bytes, Box<[f32]>)>)>;
type SuperIndex = (Vec<f32>, Vec<Vec<u32>>);

/// Coarse routing centroids owned by one large Tree Key.
#[derive(Clone)]
pub(crate) struct HeavyTreePlan {
    pub tree_key: TreeKey,
    pub shard_start: u32,
    pub shard_count: u32,
    /// Vector dimension (length of each flat centroid row).
    pub dim: usize,
    /// Flat row-major coarse centroids (`shard_count * dim` floats).
    pub centers: Vec<f32>,
    /// Precomputed `max_abs_finite(&centers)` for fail-closed `f32` SIMD dispatch.
    pub centers_max_abs: f32,
    /// Optional flat first-stage coarse centroids when `shard_count >= SUPER_INDEX_MIN_CENTERS`.
    pub super_centers: Vec<f32>,
    /// Precomputed `max_abs_finite(&super_centers)` for fail-closed `f32` SIMD dispatch.
    pub super_centers_max_abs: f32,
    pub super_children: Vec<Vec<u32>>,
}

impl HeavyTreePlan {
    /// Returns the coarse routing centroid slice for `local` shard ordinal.
    #[must_use]
    pub(crate) fn center(&self, local: usize) -> &[f32] {
        let start = local * self.dim;
        &self.centers[start..start + self.dim]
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
}

#[derive(Eq, PartialEq, Ord, PartialOrd)]
struct SampleKey(u128, Bytes, usize);

impl ShardPlan {
    /// Samples uniformly across segments and constructs a deterministic coarse shard plan.
    ///
    /// Persisted layout parameters (`target_shard_rows`, shard splitters, and coarse
    /// centroids) are derived once from the planner's `worker_memory_bytes` and shared
    /// via `plan.bin` so collaborative peers produce identical layouts regardless of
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

        let total_items = snapshot.manifest().items();
        if total_items == 0 {
            return Ok(Self {
                id_bounds: Vec::new(),
                heavy_trees: Vec::new(),
                light_shard_start: 0,
                light_shard_count: 0,
                total_shards: 0,
                target_shard_rows: DEFAULT_SHARD_TARGET_ROWS as usize,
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
            .max(desired_shards.saturating_mul(SHARD_PLAN_SAMPLES_PER_SHARD))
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

        let dim = config.dimension();
        let plan_parallelism = parallelism.clamp(1, 8);
        let mut heavy_trees = Vec::with_capacity(heavy_candidates.len());
        let mut next_shard = 0_u32;
        for cand in heavy_candidates {
            check()?;
            let k = cand.shards;
            let train_cap = sample_items
                .max(k.saturating_mul(SHARD_PLAN_SAMPLES_PER_SHARD))
                .min(cand.samples.len());
            let stride = (cand.samples.len() / train_cap.max(1)).max(1);
            let mut flat_train = Vec::with_capacity(train_cap.saturating_mul(dim));
            for (_, vec) in cand.samples.into_iter().step_by(stride).take(train_cap) {
                flat_train.extend_from_slice(&vec);
            }
            let centers = train_centers_hierarchical_flat(
                &kernel,
                &flat_train,
                k,
                8,
                plan_parallelism,
                check,
            )?;
            let (super_centers, super_children) =
                build_super_index(&kernel, &centers, plan_parallelism, check)?;
            let centers_max_abs = max_abs_finite(&centers);
            let super_centers_max_abs = max_abs_finite(&super_centers);
            let shard_count = u32::try_from(centers.len() / dim)
                .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            let shard_start = next_shard;
            next_shard = next_shard
                .checked_add(shard_count)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            heavy_trees.push(HeavyTreePlan {
                tree_key: cand.tree_key,
                shard_start,
                shard_count,
                dim,
                centers,
                centers_max_abs,
                super_centers,
                super_centers_max_abs,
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

    /// Looks up the heavy-tree plan ordinal for `tree_key`, if any.
    #[must_use]
    pub(crate) fn heavy_tree_index(&self, tree_key: &TreeKey) -> Option<usize> {
        self.heavy_trees
            .binary_search_by(|h| h.tree_key.as_bytes().cmp(tree_key.as_bytes()))
            .ok()
    }

    /// Routes one light-tree key deterministically into the shared light shard pool.
    #[must_use]
    pub(crate) fn route_light_shard(&self, tree_key: &TreeKey) -> u32 {
        let h = xxh3_64(tree_key.as_bytes());
        self.light_shard_start + (h % u64::from(self.light_shard_count.max(1))) as u32
    }

    /// Routes a flat batch of preprocessed vectors belonging to `heavy_idx` into their
    /// global coarse shard IDs using eight-chain `f32` (with fail-closed `f64` fallback).
    ///
    /// For `shard_count < SUPER_INDEX_MIN_CENTERS (256)` this scores all coarse centers
    /// directly; for `shard_count >= 256` it probes the top two nearest super-centers.
    pub(crate) fn route_heavy_batch(
        &self,
        kernel: &VectorKernel,
        heavy_idx: usize,
        vecs: &[f32],
        out_shards: &mut [u32],
    ) {
        let heavy = &self.heavy_trees[heavy_idx];
        let n = out_shards.len();
        if n == 0 {
            return;
        }
        let dim = kernel.dimension();
        debug_assert_eq!(vecs.len(), n * dim);
        let vecs_max_abs = max_abs_finite(vecs);

        const CHUNK: usize = 64;
        if heavy.super_centers.is_empty() {
            let use_f32 =
                clustering::safe_for_f32_pair(kernel, vecs_max_abs, heavy.centers_max_abs);
            let mut local = [0_usize; CHUNK];
            for base in (0..n).step_by(CHUNK) {
                let len = (n - base).min(CHUNK);
                clustering::nearest_centers_flat(
                    kernel,
                    &vecs[base * dim..(base + len) * dim],
                    &heavy.centers,
                    use_f32,
                    &mut local[..len],
                );
                for i in 0..len {
                    out_shards[base + i] = heavy.shard_start + local[i] as u32;
                }
            }
        } else {
            let use_f32_super =
                clustering::safe_for_f32_pair(kernel, vecs_max_abs, heavy.super_centers_max_abs);
            let use_f32_centers =
                clustering::safe_for_f32_pair(kernel, vecs_max_abs, heavy.centers_max_abs);
            let mut top2 = [[0_usize; 2]; CHUNK];
            for base in (0..n).step_by(CHUNK) {
                let len = (n - base).min(CHUNK);
                let chunk_vecs = &vecs[base * dim..(base + len) * dim];
                clustering::top2_centers_flat(
                    kernel,
                    chunk_vecs,
                    &heavy.super_centers,
                    use_f32_super,
                    &mut top2[..len],
                );
                for i in 0..len {
                    let [sc0, sc1] = top2[i];
                    let list0 = &heavy.super_children[sc0];
                    let list1: &[u32] = if sc1 < heavy.super_children.len() && sc1 != sc0 {
                        &heavy.super_children[sc1]
                    } else {
                        &[]
                    };
                    let local = clustering::nearest_center_from_two_lists(
                        kernel,
                        &chunk_vecs[i * dim..(i + 1) * dim],
                        &heavy.centers,
                        list0,
                        list1,
                        use_f32_centers,
                    );
                    out_shards[base + i] = heavy.shard_start + local;
                }
            }
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn route_shard(
        &self,
        kernel: &VectorKernel,
        tree_key: &TreeKey,
        rot_vec: &[f32],
    ) -> u32 {
        if let Some(idx) = self.heavy_tree_index(tree_key) {
            let mut shard = [0_u32; 1];
            self.route_heavy_batch(kernel, idx, rot_vec, &mut shard);
            return shard[0];
        }
        self.route_light_shard(tree_key)
    }

    fn encode_bytes(&self, validate_super_len: bool) -> Result<Vec<u8>> {
        let mut w = ScratchWriter::new();
        w.raw(PLAN_MAGIC);
        w.u64(self.target_shard_rows as u64);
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
            let centers_count = heavy.centers.len() / heavy.dim;
            w.len_u32(centers_count)?;
            for center in heavy.centers.chunks_exact(heavy.dim) {
                w.f32s(center)?;
            }
            let super_count = heavy.super_centers.len() / heavy.dim;
            if validate_super_len && super_count != heavy.super_children.len() {
                return Err(corrupt());
            }
            w.len_u32(super_count)?;
            for sc in heavy.super_centers.chunks_exact(heavy.dim) {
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
            let read_centers_flat = |r: &mut ScratchCursor<'_>, len: usize| -> Result<Vec<f32>> {
                r.check_min_items(len, center_bytes)?;
                let total = len.checked_mul(dim).ok_or_else(corrupt)?;
                let mut out = vec![0.0_f32; total];
                for idx in 0..len {
                    if idx.is_multiple_of(256) {
                        check()?;
                    }
                    r.f32s_into(&mut out[idx * dim..(idx + 1) * dim])?;
                }
                Ok(out)
            };
            let centers = read_centers_flat(&mut r, centers_len)?;
            let centers_max_abs = max_abs_finite(&centers);

            let super_len = r.u32()? as usize;
            if (centers_len < SUPER_INDEX_MIN_CENTERS && super_len != 0)
                || (centers_len >= SUPER_INDEX_MIN_CENTERS
                    && (super_len == 0 || super_len > centers_len))
            {
                return Err(corrupt());
            }
            let super_centers = read_centers_flat(&mut r, super_len)?;
            let super_centers_max_abs = max_abs_finite(&super_centers);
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
                dim,
                centers,
                centers_max_abs,
                super_centers,
                super_centers_max_abs,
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
        })
    }
}

/// Two-level hierarchical K-means when `k > 64` so large shard counts (`k <= 65,535`)
/// train in `O(N * sqrt(k))` distance evaluations, followed by 2 global Lloyd passes
/// to smooth inter-bucket Voronoi boundaries.
fn train_centers_hierarchical_flat(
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
    if k <= 64 || n <= k {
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
    let use_f32_super =
        clustering::safe_for_f32_pair(kernel, vecs_max_abs, max_abs_finite(&super_centers));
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
        if sub_k == 1 {
            let centroid = kernel.centroid_mean(
                bucket.iter().map(|&i| &flat_vecs[i * dim..(i + 1) * dim]),
                2,
            )?;
            flat_centers.extend_from_slice(centroid.components());
        } else {
            bucket_vecs.clear();
            bucket_vecs.reserve(bucket.len().saturating_mul(dim));
            for &i in &bucket {
                bucket_vecs.extend_from_slice(&flat_vecs[i * dim..(i + 1) * dim]);
            }
            let sub =
                train_centers_flat(kernel, &bucket_vecs, sub_k, max_iters, parallelism, check)?;
            flat_centers.extend_from_slice(&sub);
        }
        let end_center = flat_centers.len() / dim;
        bucket_center_ranges.push(start_center..end_center);
    }

    // Refine hierarchical centers across bucket boundaries with 2 global Lloyd passes.
    let actual_k = flat_centers.len() / dim;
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
    } else {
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

/// Seeding strategy for flat K-means training.
#[derive(Clone, Copy)]
pub(crate) enum CenterSeeding {
    /// Deterministic uniform without-replacement draw via `xxh3_64` (density-proportional,
    /// avoids outlier-heavy seeding in `ShardPlan` coarse clustering, paired with starved revival).
    UniformRandom,
    /// Deterministic farthest-first seeding (preserves balanced fill in recursive leaf splits,
    /// paired with empty-only revival so genuine small leaf clusters remain intact).
    FarthestFirst,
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
    train_centers_flat_with_seeding(
        kernel,
        flat_vecs,
        k,
        max_iters,
        parallelism,
        CenterSeeding::UniformRandom,
        check,
    )
}

/// Trains `k` flat centroids using the chosen deterministic seeding strategy
/// followed by flat `f32` Lloyd passes with exact `f64` centroid updates.
pub(crate) fn train_centers_flat_with_seeding(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    k: usize,
    max_iters: usize,
    parallelism: usize,
    seeding: CenterSeeding,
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
    let revival_policy = match seeding {
        CenterSeeding::UniformRandom => {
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
        CenterSeeding::FarthestFirst => {
            let center = kernel.centroid_mean(flat_vecs.chunks_exact(dim), 2)?;
            let center_use_f32 = clustering::safe_for_f32_pair(
                kernel,
                vecs_max_abs,
                max_abs_finite(center.components()),
            );
            let seed_use_f32 = clustering::safe_for_f32_pair(kernel, vecs_max_abs, vecs_max_abs);
            let mut dists = vec![0.0_f64; n];
            let mut min_dists = vec![f64::INFINITY; n];
            for seed_idx in 0..k {
                if seed_idx.is_multiple_of(16) {
                    check()?;
                }
                if seed_idx == 0 {
                    clustering::distances_to_center_flat(
                        kernel,
                        flat_vecs,
                        center.components(),
                        center_use_f32,
                        &mut dists,
                    );
                } else {
                    let prev = &flat_seeds[(seed_idx - 1) * dim..seed_idx * dim];
                    clustering::distances_to_center_flat(
                        kernel,
                        flat_vecs,
                        prev,
                        seed_use_f32,
                        &mut dists,
                    );
                }
                let mut farthest = 0_usize;
                let mut max_d = f64::NEG_INFINITY;
                for (i, (min_d, &d)) in min_dists.iter_mut().zip(&dists).enumerate() {
                    *min_d = if seed_idx <= 1 { d } else { min_d.min(d) };
                    if min_d.total_cmp(&max_d).is_gt() {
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
    let n = labels.len();
    let k = flat_centers.len() / dim;
    let assign_workers = if n.saturating_mul(k).saturating_mul(dim) >= PARALLEL_ASSIGN_MIN_OPS {
        parallelism.max(1).min((n / 64).max(1))
    } else {
        1
    };
    let assign_slice = |row_base: usize, dst_slice: &mut [usize]| -> Result<()> {
        const CHECK_ROWS: usize = 256;
        for base in (0..dst_slice.len()).step_by(CHECK_ROWS) {
            check()?;
            let len = (dst_slice.len() - base).min(CHECK_ROWS);
            let g_start = row_base + base;
            clustering::nearest_centers_flat(
                kernel,
                &flat_vecs[g_start * dim..(g_start + len) * dim],
                flat_centers,
                use_f32,
                &mut dst_slice[base..base + len],
            );
        }
        Ok(())
    };
    if assign_workers <= 1 {
        assign_slice(0, labels)
    } else {
        let chunk_rows = n.div_ceil(assign_workers).max(1);
        std::thread::scope(|scope| -> Result<()> {
            let mut chunks = labels.chunks_mut(chunk_rows).enumerate();
            let (_, first_chunk) = chunks.next().expect("non-empty");
            let handles: Vec<_> = chunks
                .map(|(idx, slice)| scope.spawn(move || assign_slice(idx * chunk_rows, slice)))
                .collect();
            let mut first_err = assign_slice(0, first_chunk).err();
            for handle in handles {
                let res = handle.join().map_err(|_| Error::new(ErrorKind::Other))?;
                if first_err.is_none() {
                    first_err = res.err();
                }
            }
            first_err.map_or(Ok(()), Err)
        })
    }
}

/// Underpopulated-cluster revival policy during Lloyd centroid updates.
#[derive(Clone, Copy)]
enum RevivalPolicy {
    /// Revive only strictly empty clusters (`count == 0`).
    /// Used by recursive leaf splits (`FarthestFirst`) so genuine small leaf clusters remain intact.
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

/// Scope for deterministic donor-split revival of underpopulated clusters during Lloyd updates.
enum RevivalScope<'a> {
    /// Skip revival (used on the final iteration so non-empty centroids stay exact means).
    Disabled,
    /// Select donors globally across all clusters `0..k` for Lloyd round `iter`.
    Global { iter: usize, policy: RevivalPolicy },
    /// Restrict each underpopulated cluster's donor to its owning super-bucket center range.
    WithinBuckets {
        iter: usize,
        policy: RevivalPolicy,
        ranges: &'a [std::ops::Range<usize>],
    },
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
        revival: RevivalScope<'_>,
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
            RevivalScope::Disabled => false,
            RevivalScope::Global { iter, policy } => self.revive_underpopulated_in_scopes(
                kernel,
                flat_vecs,
                flat_centers,
                std::slice::from_ref(&(0..k)),
                iter,
                policy,
            )?,
            RevivalScope::WithinBuckets {
                iter,
                policy,
                ranges,
            } => self.revive_underpopulated_in_scopes(
                kernel,
                flat_vecs,
                flat_centers,
                ranges,
                iter,
                policy,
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
        let norm_donor = kernel.normalize_centroid(donor_buf)?;
        let norm_dead = kernel.normalize_centroid(dead_buf)?;
        donor_buf.copy_from_slice(&norm_donor);
        dead_buf.copy_from_slice(&norm_dead);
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

fn run_lloyd_passes_flat(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    vecs_max_abs: f32,
    flat_centers: &mut [f32],
    params: LloydParams,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    let dim = kernel.dimension();
    let n = flat_vecs.len() / dim;
    let k = flat_centers.len() / dim;
    if n == 0 || k == 0 || params.max_iters == 0 {
        return Ok(());
    }
    let mut labels = vec![0_usize; n];
    let mut previous = vec![usize::MAX; n];
    let mut csr = LloydCsrWorkspace::new(n, k, dim);
    for iter in 0..params.max_iters {
        check()?;
        let use_f32 =
            clustering::safe_for_f32_pair(kernel, vecs_max_abs, max_abs_finite(flat_centers));
        assign_nearest_parallel(
            kernel,
            flat_vecs,
            flat_centers,
            use_f32,
            params.parallelism,
            &mut labels,
            check,
        )?;
        let revival = if iter + 1 < params.max_iters {
            RevivalScope::Global {
                iter,
                policy: params.revival,
            }
        } else {
            RevivalScope::Disabled
        };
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
    let dim = kernel.dimension();
    let n = flat_vecs.len() / dim;
    let k = flat_centers.len() / dim;
    let b_count = bucket_center_ranges.len();
    if n == 0 || k == 0 || b_count == 0 || max_iters == 0 {
        return Ok(());
    }
    let use_f32_super =
        clustering::safe_for_f32_pair(kernel, vecs_max_abs, max_abs_finite(bucket_super_centers));
    let mut labels = vec![0_usize; n];
    let mut previous = vec![usize::MAX; n];
    let mut csr = LloydCsrWorkspace::new(n, k, dim);
    let assign_workers = if n.saturating_mul(b_count).saturating_mul(dim) >= PARALLEL_ASSIGN_MIN_OPS
    {
        parallelism.max(1).min((n / 64).max(1))
    } else {
        1
    };

    for iter in 0..max_iters {
        check()?;
        let use_f32_centers =
            clustering::safe_for_f32_pair(kernel, vecs_max_abs, max_abs_finite(flat_centers));
        let centers_ref: &[f32] = flat_centers;
        let assign_slice = |row_base: usize, dst_slice: &mut [usize]| -> Result<()> {
            for (offset, dst) in dst_slice.iter_mut().enumerate() {
                if offset.is_multiple_of(256) {
                    check()?;
                }
                let row = &flat_vecs[(row_base + offset) * dim..(row_base + offset + 1) * dim];
                let mut top = [(f64::INFINITY, usize::MAX); PROBE_BUCKETS];
                for b in 0..b_count {
                    let sc = &bucket_super_centers[b * dim..(b + 1) * dim];
                    let d = if use_f32_super {
                        f64::from(clustering::placement_distance_f32(kernel, row, sc))
                    } else {
                        kernel.placement_distance_validated(sc, row)
                    };
                    if compare_finite(d, top[PROBE_BUCKETS - 1].0).is_lt() {
                        let pos = top.partition_point(|&(bd, _)| compare_finite(bd, d).is_le());
                        if pos < PROBE_BUCKETS {
                            top.copy_within(pos..PROBE_BUCKETS - 1, pos + 1);
                            top[pos] = (d, b);
                        }
                    }
                }
                let mut best_d = f64::INFINITY;
                let mut best_c = usize::MAX;
                for &(_, b) in &top {
                    if b >= b_count {
                        continue;
                    }
                    let range = &bucket_center_ranges[b];
                    if use_f32_centers {
                        for c in range.start..range.end {
                            let d = f64::from(clustering::placement_distance_f32(
                                kernel,
                                row,
                                &centers_ref[c * dim..(c + 1) * dim],
                            ));
                            let ord = compare_finite(d, best_d);
                            if ord.is_lt() || (ord.is_eq() && c < best_c) {
                                best_d = d;
                                best_c = c;
                            }
                        }
                    } else {
                        for c in range.start..range.end {
                            let d = kernel.placement_distance_validated(
                                &centers_ref[c * dim..(c + 1) * dim],
                                row,
                            );
                            let ord = compare_finite(d, best_d);
                            if ord.is_lt() || (ord.is_eq() && c < best_c) {
                                best_d = d;
                                best_c = c;
                            }
                        }
                    }
                }
                *dst = if best_c == usize::MAX { 0 } else { best_c };
            }
            Ok(())
        };

        if assign_workers <= 1 {
            assign_slice(0, &mut labels)?;
        } else {
            let chunk_rows = n.div_ceil(assign_workers).max(1);
            std::thread::scope(|scope| -> Result<()> {
                let mut chunks = labels.chunks_mut(chunk_rows).enumerate();
                let (_, first_chunk) = chunks.next().expect("non-empty");
                let handles: Vec<_> = chunks
                    .map(|(idx, slice)| scope.spawn(move || assign_slice(idx * chunk_rows, slice)))
                    .collect();
                let mut first_err = assign_slice(0, first_chunk).err();
                for handle in handles {
                    let res = handle.join().map_err(|_| Error::new(ErrorKind::Other))?;
                    if first_err.is_none() {
                        first_err = res.err();
                    }
                }
                first_err.map_or(Ok(()), Err)
            })?;
        }
        let revival = if iter + 1 < max_iters {
            RevivalScope::WithinBuckets {
                iter,
                policy: RevivalPolicy::Starved,
                ranges: bucket_center_ranges,
            }
        } else {
            RevivalScope::Disabled
        };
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

fn build_super_index(
    kernel: &VectorKernel,
    centers: &[f32],
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<SuperIndex> {
    let dim = kernel.dimension();
    let k = centers.len() / dim;
    if k < SUPER_INDEX_MIN_CENTERS {
        return Ok((Vec::new(), Vec::new()));
    }
    let super_k = (k as f64).sqrt().ceil() as usize;
    let super_centers =
        train_centers_hierarchical_flat(kernel, centers, super_k, 8, parallelism, check)?;
    let actual_super_k = super_centers.len() / dim;
    let use_f32 = clustering::safe_for_f32_pair(
        kernel,
        max_abs_finite(centers),
        max_abs_finite(&super_centers),
    );
    let mut super_children = vec![Vec::new(); actual_super_k];
    for idx in 0..k {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let c = &centers[idx * dim..(idx + 1) * dim];
        // Assign each coarse center to its 3 nearest super-centers to mitigate Voronoi boundary loss.
        let mut best = [(f64::INFINITY, usize::MAX); 3];
        for sc_idx in 0..actual_super_k {
            let sc = &super_centers[sc_idx * dim..(sc_idx + 1) * dim];
            let d = if use_f32 {
                f64::from(clustering::placement_distance_f32(kernel, c, sc))
            } else {
                kernel.placement_distance_f64(c, sc)
            };
            if compare_finite(d, best[2].0).is_lt() {
                let pos = best.partition_point(|&(bd, _)| compare_finite(bd, d).is_le());
                if pos < 3 {
                    best.copy_within(pos..2, pos + 1);
                    best[pos] = (d, sc_idx);
                }
            }
        }
        for &(_, sc_idx) in &best {
            if sc_idx < actual_super_k {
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
        )
        .unwrap()
    }

    fn heavy_plan(
        dim: usize,
        centers: Vec<f32>,
        super_centers: Vec<f32>,
        super_children: Vec<Vec<u32>>,
    ) -> ShardPlan {
        let n = (centers.len() / dim) as u32;
        let centers_max_abs = max_abs_finite(&centers);
        let super_centers_max_abs = max_abs_finite(&super_centers);
        ShardPlan {
            id_bounds: vec![Bytes::from_static(b"m")],
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: n,
                dim,
                centers,
                centers_max_abs,
                super_centers,
                super_centers_max_abs,
                super_children,
            }],
            light_shard_start: n,
            light_shard_count: 0,
            total_shards: n,
            target_shard_rows: 128,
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
        let plan = heavy_plan(2, vec![0.0_f32, 1.0, 1.0, 0.0], Vec::new(), Vec::new());
        let path = dir.path().join("plan-race.bin");
        let barrier = std::sync::Barrier::new(4);
        let outcomes: Vec<(bool, usize)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4_usize)
                .map(|idx| {
                    let mut p = plan.clone();
                    p.target_shard_rows = 64 + idx * 32;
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
                        (won, eff.target_shard_rows)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(outcomes.iter().filter(|(won, _)| *won).count(), 1);
        assert!(outcomes.iter().all(|&(_, r)| r == outcomes[0].1));

        let orig = std::fs::read(&path).unwrap();
        let body_len = orig.len() - 8;
        for (offset, patch) in [
            (8_usize, 0_u64.to_be_bytes().as_slice()),
            (0_usize, b"KTANNPL3".as_slice()),
        ] {
            let mut raw = orig.clone();
            raw[offset..offset + patch.len()].copy_from_slice(patch);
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
        let below_count = SUPER_INDEX_MIN_CENTERS - 1;
        let below_centers: Vec<f32> = (0..below_count)
            .flat_map(|i| [i as f32, (i * 3 % 11) as f32, (i % 5) as f32, 1.0])
            .collect();
        let (below_sc, below_ch) =
            build_super_index(&kernel, &below_centers, 2, &|| Ok(())).unwrap();
        assert!(below_sc.is_empty() && below_ch.is_empty());

        let n_super_centers = SUPER_INDEX_MIN_CENTERS + 8;
        let centers: Vec<f32> = (0..n_super_centers)
            .flat_map(|i| [i as f32, (i * 3 % 11) as f32, (i % 5) as f32, 1.0])
            .collect();
        let (sc, children) = build_super_index(&kernel, &centers, 2, &|| Ok(())).unwrap();
        assert!(!sc.is_empty() && sc.len() / 4 == children.len());
        let super_plan = heavy_plan(4, centers.clone(), sc.clone(), children.clone());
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

        // Verify batched routing matches single-row routing for both direct and super-indexed plans.
        let tk = TreeKey::encode(&[], &[]).unwrap();
        let queries: Vec<f32> = (0..70_usize)
            .flat_map(|i| [(i * 5) as f32, (i % 7) as f32, (i % 3) as f32, 1.0])
            .collect();
        for p in [heavy_plan(4, below_centers, Vec::new(), Vec::new()), loaded] {
            let mut batch_out = vec![0_u32; 70];
            p.route_heavy_batch(&kernel, 0, &queries, &mut batch_out);
            for i in 0..70 {
                assert_eq!(
                    batch_out[i],
                    p.route_shard(&kernel, &tk, &queries[i * 4..(i + 1) * 4])
                );
            }
        }

        type Mutator<'a> = (&'static str, &'a dyn Fn(&mut ShardPlan));
        let n_centers = n_super_centers as u32;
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
                let dim = b.heavy_trees[0].dim;
                b.heavy_trees[0].centers.truncate(4 * dim);
                (
                    b.heavy_trees[0].shard_count,
                    b.light_shard_start,
                    b.total_shards,
                ) = (4, 4, 4);
                b.heavy_trees[0].super_centers.truncate(dim);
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
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let kernel = kernel_for(&test_manifest(dim, metric, 11)).unwrap();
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
        let kernel = kernel_for(&test_manifest(hdim, Metric::Cosine, 19)).unwrap();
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
            let kernel = kernel_for(&test_manifest(dim, metric, 23)).unwrap();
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

            let use_f32 =
                clustering::safe_for_f32_pair(&kernel, vecs_max_abs, max_abs_finite(&seq));
            let mut labels = vec![0_usize; n];
            clustering::nearest_centers_flat(&kernel, &flat_vecs, &seq, use_f32, &mut labels);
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
        let kernel_l2 = kernel_for(&test_manifest(2, Metric::L2, 31)).unwrap();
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
        clustering::nearest_centers_flat(
            &kernel_l2,
            &sym_vecs,
            &sym_centers,
            true,
            &mut sym_labels,
        );
        let mut sym_counts = [0_usize; 3];
        for &l in &sym_labels {
            sym_counts[l] += 1;
        }
        assert!(sym_counts.iter().all(|&c| c > 0), "got {sym_counts:?}");

        // 2. Axis-aligned Cosine donor (`mean = [1, 0]`): normalized multiplicative split
        //    collapses back to `[1, 0]`, so fallback seeds from a distinct donor member.
        let kernel_cos = kernel_for(&test_manifest(2, Metric::Cosine, 37)).unwrap();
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
        clustering::nearest_centers_flat(
            &kernel_cos,
            &cos_vecs,
            &cos_centers,
            true,
            &mut cos_labels,
        );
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
            let kernel = kernel_for(&test_manifest(dim, metric, 41)).unwrap();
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
                let use_f32 =
                    clustering::safe_for_f32_pair(&kernel, vecs_max_abs, max_abs_finite(centers));
                let mut labels = vec![0_usize; n];
                clustering::nearest_centers_flat(
                    &kernel,
                    &flat_vecs,
                    centers,
                    use_f32,
                    &mut labels,
                );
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

            // Full `train_centers_flat` (`UniformRandom` + `Starved`) stays bit-deterministic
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
                "UniformRandom + Starved must avoid singletons for {metric:?}, got {trained_counts:?}"
            );
        }
    }
}
