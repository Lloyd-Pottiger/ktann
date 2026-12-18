//! Distributed two-stage sample-driven coarse sharding (`CoarsePlan` and `PlanBucket`).
//!
//! Single-driver [`BuildSpec::plan_from_sample`](super::BuildSpec::plan_from_sample) holds
//! `128` sample rows per Coarse Shard in one process, which at `10B` rows (`65,536` shards,
//! `768D`) requires `~8.39M` rows (`~25 GiB` of vectors) and single-node training. The
//! two-stage primitives split planning across stateless workers while keeping the downstream
//! [`BuildPlan`], `Scatter`, `ShardMap`, and Build Unit pipeline unchanged:
//!
//! 1. **Stage 0a (`plan_coarse`, driver, `<= ~256 MiB` RAM)**: retains at most
//!    [`STAGE0A_MAX_SAMPLE_ROWS`] (`65,536`) rows bounded by [`STAGE0A_TARGET_BYTES`]
//!    (`256 MiB`), builds `id_bounds`, `light_pool`, and small heavy trees directly, and for
//!    large heavy trees trains `K_1 <= 256` quantized `i8` L1 super-centers plus
//!    density-proportional per-bucket shard budgets `sub_k[g]` (`sum == shard_count`),
//!    returning a compact [`CoarsePlan`].
//! 2. **Stage 0b (`route_plan_sample` -> `train_plan_bucket`, parallel workers)**: map
//!    workers stream a representative distributed sample through `route_plan_sample`,
//!    emitting plain self-delimiting `(record_id, rotated_vector)` rows per global L1 bucket
//!    in `O(1)` scratch memory; reduce workers run `train_plan_bucket` per bucket (bounding
//!    memory via deterministic `xxh3_128(id, SAMPLE_SEED)` reservoir sampling and sorting by
//!    `id` for arrival-order independence), train `sub_k[g]` quantized `i8` coarse centers
//!    with post-quantization collapse/overload salting, and return a compact [`PlanBucket`].
//! 3. **Stage 0c (`finish_plan`, driver, `<= ~150 MiB` RAM)**: validates complete bucket
//!    coverage (collapsing exact speculative duplicates, failing closed on conflicts),
//!    assembles every tree's `PackedI8Centers`, reuses Stage 0a's `i8` super-centers for
//!    `super_index` routing when sufficient, and returns a standard [`BuildPlan`].

use std::collections::{BTreeMap, BinaryHeap};
use std::fmt;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_128_with_seed;

use crate::api::{BulkBuildOptions, BulkWorkerOptions, Error, ErrorKind, Metric, Record, Result};
use crate::storage::keys::{MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::wire::{Decoder, Encoder};
use crate::storage::values::{IndexManifest, source};

use super::artifact::{
    KIND_COARSE_PLAN, KIND_PLAN_BUCKET, build_frame, decode_frame_bytes, validated_frame_body,
};
use super::plan::{
    HeavyCandidate, HeavyTreePlan, LightPool, MAX_TOTAL_SHARDS, PackedI8Centers, RouteScratch,
    SAMPLE_SEED, SHARD_PLAN_SAMPLES_PER_SHARD, SUPER_INDEX_MIN_CENTERS, SUPER_SAMPLES_PER_CENTER,
    SampleKey, ShardPlan, ShardSizing, allocate_light_pool, allocate_spans,
    assign_nearest_i8_parallel, assign_super_children, build_super_index, compute_id_bounds,
    dedup_i8_centers_with_spans, route_i8_centers_slice, spans_to_offsets,
    train_and_finalize_heavy_tree, train_and_finalize_i8_spans, train_centers_flat,
};
use super::spill::corrupt;
use super::stage::{
    BuildPlan, MAX_SCATTER_UNITS, decode_build_options, decode_heavy_tree_plan,
    decode_sorted_bounds, encode_build_options, encode_heavy_tree_plan, encode_sorted_bounds,
    read_i8_centers, read_tree_key, read_u32s, sha256, write_i8_centers, write_u32s,
};

/// Upper row cap for Stage 0a driver sampling (`65,536` rows ≈ `200 MiB` at `768D`).
pub(crate) const STAGE0A_MAX_SAMPLE_ROWS: usize = 65_536;
/// Driver memory ceiling for Stage 0a sample buffering across high dimensions (`256 MiB`).
pub(crate) const STAGE0A_TARGET_BYTES: usize = 256 * 1024 * 1024;
/// Minimum Stage 0a row cap before `worker_memory_bytes / 2` clamping.
const STAGE0A_MIN_SAMPLE_ROWS: usize = 256;
/// Maximum L1 super-buckets trained per heavy tree in Stage 0a (`sqrt(65,536) = 256`).
pub(crate) const MAX_SUPER_BUCKETS: usize = 256;
/// Maximum heavy-tree shard count handled by a single Stage 0b bucket (`k1 = 1`).
const SINGLE_BUCKET_MAX_SHARDS: usize = 128;
/// Records batched together when routing Stage 0b samples against Stage 0a `i8` super-centers.
const ROUTE_SAMPLE_BATCH_ROWS: usize = 64;

const TAG_READY_TREE: u8 = 0;
const TAG_TWO_STAGE_TREE: u8 = 1;

fn invalid() -> Error {
    Error::invalid_argument()
}

/// Computes the deterministic Stage 0a driver sample cap bounded by both
/// [`STAGE0A_TARGET_BYTES`] and `worker_memory_bytes / 2`.
pub(super) fn stage0a_sample_cap(sizing: ShardSizing) -> usize {
    let byte_cap = (STAGE0A_TARGET_BYTES / sizing.row_bytes.max(1))
        .clamp(STAGE0A_MIN_SAMPLE_ROWS, STAGE0A_MAX_SAMPLE_ROWS);
    byte_cap.min(sizing.mem_sample_cap)
}

/// Computes the Stage 0a L1 super-bucket count `K_1` for a two-stage heavy tree of `shards`
/// shards with `stage0a_rows` sampled rows, ensuring at least `SUPER_SAMPLES_PER_CENTER`
/// Stage 0a samples per super-center whenever `K_1 >= 2`.
pub(crate) fn stage0a_super_bucket_count(shards: usize, stage0a_rows: usize) -> usize {
    if shards <= SINGLE_BUCKET_MAX_SHARDS || stage0a_rows < SUPER_SAMPLES_PER_CENTER * 2 {
        return 1;
    }
    let ideal = (shards as f64).sqrt().ceil() as usize;
    let sample_cap = stage0a_rows / SUPER_SAMPLES_PER_CENTER;
    ideal
        .min(sample_cap)
        .min(shards / 2)
        .clamp(1, MAX_SUPER_BUCKETS)
}

/// Per-heavy-tree entry inside a [`CoarsePlan`].
#[derive(Clone)]
pub(crate) enum CoarseHeavyTree {
    /// Already trained in Stage 0a because the Stage 0a sample held `>= 128` rows/shard.
    Ready(HeavyTreePlan),
    /// Deferred to Stage 0b: routed via `super_centers` (`len == bucket_sub_ks.len() >= 1`)
    /// into dense global bucket IDs `bucket_start..bucket_start + bucket_sub_ks.len()`.
    TwoStage {
        tree_key: TreeKey,
        shard_start: u32,
        shard_count: u32,
        bucket_start: u32,
        /// Quantized `i8` L1 super-centers (`len == bucket_sub_ks.len() >= 1`).
        /// When `len == 1`, stores the single Stage 0a fallback centroid (`route_plan_sample`
        /// sends every row of this tree to `bucket_start` without vector scoring).
        super_centers: PackedI8Centers,
        /// Per-bucket shard budgets (`each >= 1`, `sum == shard_count`).
        bucket_sub_ks: Vec<u32>,
    },
}

impl CoarseHeavyTree {
    fn tree_key(&self) -> &TreeKey {
        match self {
            Self::Ready(h) => &h.tree_key,
            Self::TwoStage { tree_key, .. } => tree_key,
        }
    }

    const fn shard_count(&self) -> u32 {
        match self {
            Self::Ready(h) => h.shard_count,
            Self::TwoStage { shard_count, .. } => *shard_count,
        }
    }
}

/// Decoded body of a [`CoarsePlan`] bound to one `IndexManifest`.
#[derive(Clone)]
pub(crate) struct CoarsePlanData {
    pub id_bounds: Vec<Bytes>,
    pub heavy_trees: Vec<CoarseHeavyTree>,
    pub light_pool: Option<LightPool>,
    pub total_shards: u32,
    /// Maps each global Stage 0b bucket `0..plan_buckets` to `(heavy_tree_idx, local_super_idx)`.
    pub bucket_owners: Vec<(usize, usize)>,
}

impl CoarsePlanData {
    fn heavy_tree_index(&self, tree_key: &TreeKey) -> Option<usize> {
        self.heavy_trees
            .binary_search_by(|h| h.tree_key().as_bytes().cmp(tree_key.as_bytes()))
            .ok()
    }
}

/// Stage 0a output of distributed two-stage Bulk Build planning.
///
/// Produced on the driver by [`BuildSpec::plan_coarse`](super::BuildSpec::plan_coarse) from a
/// compact sample (`<= 65,536` rows / `<= 256 MiB`), broadcast to stateless Stage 0b workers for
/// [`BuildSpec::route_plan_sample`](super::BuildSpec::route_plan_sample) and
/// [`BuildSpec::train_plan_bucket`](super::BuildSpec::train_plan_bucket), and finalized into a
/// standard [`BuildPlan`] by [`BuildSpec::finish_plan`](super::BuildSpec::finish_plan).
///
/// When [`Self::plan_buckets`] is `0` (empty build or all heavy trees already satisfied `128`
/// samples/shard in Stage 0a), Stage 0b requires no work and `finish_plan(&coarse, &[])`
/// returns the final [`BuildPlan`] directly.
#[derive(Clone)]
pub struct CoarsePlan {
    bytes: Bytes,
    digest: [u8; 32],
    index_id: u64,
    options: BulkBuildOptions,
    memory_bytes: u64,
    scatter_units: u32,
    plan_buckets: u32,
    target_sample_rows: u64,
    sample_threshold: u128,
    body_offset: usize,
    bound: OnceLock<(IndexManifest, Arc<CoarsePlanData>)>,
}

impl CoarsePlan {
    #[expect(
        clippy::too_many_arguments,
        reason = "encodes all canonical CoarsePlan header and body fields in one pass"
    )]
    fn new(
        manifest: &IndexManifest,
        options: BulkBuildOptions,
        memory_bytes: u64,
        scatter_units: u32,
        plan_buckets: u32,
        target_sample_rows: u64,
        sample_threshold: u128,
        data: CoarsePlanData,
    ) -> Result<Self> {
        options.validate()?;
        let empty = data.total_shards == 0;
        if (empty && (scatter_units != 0 || plan_buckets != 0))
            || (!empty && (scatter_units == 0 || scatter_units > MAX_SCATTER_UNITS))
            || (plan_buckets as usize) != data.bucket_owners.len()
        {
            return Err(invalid());
        }
        let index_id = manifest.logical_index_id().get();
        let bytes = build_frame(KIND_COARSE_PLAN, |w| {
            w.u64(index_id);
            encode_build_options(w, options);
            w.u64(memory_bytes);
            w.u32(scatter_units);
            w.u32(plan_buckets);
            w.u64(target_sample_rows);
            w.bytes(&sample_threshold.to_be_bytes());
            encode_coarse_plan_body(w, &data)
        })?;
        let plan = Self::from_bytes(bytes)?;
        let _ = plan.bound.set((manifest.clone(), Arc::new(data)));
        Ok(plan)
    }

    /// Decodes a [`CoarsePlan`] produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// `UnsupportedFormat` for another format version; `Corruption` for a bad checksum,
    /// wrong frame kind, or malformed header.
    pub fn from_bytes(bytes: Bytes) -> Result<Self> {
        let body = decode_frame_bytes(&bytes, KIND_COARSE_PLAN)?;
        let body_len = body.len();
        let mut r = Decoder::unbounded(body);
        let index_id = r.u64()?;
        let options = decode_build_options(&mut r)?;
        let memory_bytes = r.u64()?;
        let scatter_units = r.u32()?;
        let plan_buckets = r.u32()?;
        let target_sample_rows = r.u64()?;
        let threshold_bytes = r.array::<16>()?;
        let sample_threshold = u128::from_be_bytes(threshold_bytes);
        if memory_bytes == 0
            || scatter_units > MAX_SCATTER_UNITS
            || (plan_buckets as usize) > MAX_TOTAL_SHARDS
            || (scatter_units == 0 && plan_buckets != 0)
            || (plan_buckets == 0 && (target_sample_rows != 0 || sample_threshold != 0))
            || (plan_buckets > 0 && (target_sample_rows == 0 || sample_threshold == 0))
        {
            return Err(corrupt());
        }
        let body_offset = body_len - r.remaining();
        let digest = sha256(&bytes);
        Ok(Self {
            bytes,
            digest,
            index_id,
            options,
            memory_bytes,
            scatter_units,
            plan_buckets,
            target_sample_rows,
            sample_threshold,
            body_offset,
            bound: OnceLock::new(),
        })
    }

    /// SHA-256 of the encoded coarse plan; every [`PlanBucket`] derived from it binds this digest.
    #[must_use]
    pub const fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Number of scatter units pinned for the resulting [`BuildPlan`] (`0` for an empty build).
    #[must_use]
    pub const fn scatter_units(&self) -> u32 {
        self.scatter_units
    }

    /// Deterministic construction and refinement options pinned in this plan.
    #[must_use]
    pub const fn options(&self) -> BulkBuildOptions {
        self.options
    }

    /// Number of Stage 0b training buckets (`0` when Stage 0a already finished every tree).
    #[must_use]
    pub const fn plan_buckets(&self) -> u32 {
        self.plan_buckets
    }

    /// Recommended total Stage 0b sample rows across all splits (`0` when `plan_buckets() == 0`).
    #[must_use]
    pub const fn target_sample_rows(&self) -> u64 {
        self.target_sample_rows
    }

    /// Deterministic O(1) hash predicate selecting a `~2x` oversampled representative subset
    /// of source records for [`BuildSpec::route_plan_sample`](super::BuildSpec::route_plan_sample)
    /// when an engine scans splits instead of using native row-group sampling.
    ///
    /// Always returns `false` when `plan_buckets() == 0`.
    #[must_use]
    pub fn should_sample_id(&self, record_id: &[u8]) -> bool {
        if self.plan_buckets == 0 {
            return false;
        }
        xxh3_128_with_seed(record_id, SAMPLE_SEED) <= self.sample_threshold
    }

    /// Canonical encoded bytes (O(1) reference-counted clone).
    #[must_use]
    pub fn to_bytes(&self) -> Bytes {
        self.bytes.clone()
    }

    pub(crate) const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Validates that this coarse plan belongs to `manifest` and decodes its body once.
    pub(crate) fn bind(&self, manifest: &IndexManifest) -> Result<Arc<CoarsePlanData>> {
        if self.index_id != manifest.logical_index_id().get() {
            return Err(invalid());
        }
        if let Some((bound_manifest, data)) = self.bound.get() {
            if !bound_manifest.has_same_immutable_identity(manifest) {
                return Err(invalid());
            }
            return Ok(Arc::clone(data));
        }
        let body = validated_frame_body(&self.bytes);
        let mut r = Decoder::unbounded(body.slice(self.body_offset..));
        let data = Arc::new(decode_coarse_plan_body(
            &mut r,
            manifest,
            self.scatter_units == 0,
            self.plan_buckets,
        )?);
        r.finish()?;
        let (bound_manifest, cached) = self.bound.get_or_init(|| (manifest.clone(), data));
        if !bound_manifest.has_same_immutable_identity(manifest) {
            return Err(invalid());
        }
        Ok(Arc::clone(cached))
    }
}

impl fmt::Debug for CoarsePlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoarsePlan")
            .field("scatter_units", &self.scatter_units)
            .field("plan_buckets", &self.plan_buckets)
            .field("target_sample_rows", &self.target_sample_rows)
            .finish_non_exhaustive()
    }
}

/// Stage 0b output of one [`BuildSpec::train_plan_bucket`](super::BuildSpec::train_plan_bucket)
/// worker: quantized `i8` coarse centers (plus optional salted spans) for one L1 bucket.
#[derive(Clone, Eq, PartialEq)]
pub struct PlanBucket {
    bytes: Bytes,
    coarse_plan: [u8; 32],
    bucket: u32,
    sub_k: u32,
    body_offset: usize,
}

impl PlanBucket {
    fn new(
        coarse_plan: [u8; 32],
        bucket: u32,
        sub_k: u32,
        centers: &PackedI8Centers,
        spans: &[u32],
    ) -> Result<Self> {
        if coarse_plan == [0; 32]
            || (bucket as usize) >= MAX_TOTAL_SHARDS
            || sub_k == 0
            || (sub_k as usize) > MAX_TOTAL_SHARDS
            || centers.is_empty()
            || centers.len() != spans.len()
        {
            return Err(corrupt());
        }
        let offsets = spans_to_offsets(spans, sub_k)?;
        let bytes = build_frame(KIND_PLAN_BUCKET, |w| {
            w.bytes(&coarse_plan);
            w.u32(bucket);
            w.u32(sub_k);
            write_i8_centers(w, centers)?;
            if offsets.is_empty() {
                w.bool(false);
            } else {
                w.bool(true);
                for &span in spans {
                    w.u32(span);
                }
            }
            Ok(())
        })?;
        Self::from_bytes(bytes)
    }

    /// Decodes a [`PlanBucket`] produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// `UnsupportedFormat` for another format version; `Corruption` for a bad checksum,
    /// wrong frame kind, or malformed header.
    pub fn from_bytes(bytes: Bytes) -> Result<Self> {
        let body = decode_frame_bytes(&bytes, KIND_PLAN_BUCKET)?;
        let body_len = body.len();
        let mut r = Decoder::unbounded(body.as_ref());
        let coarse_plan = r.array::<32>()?;
        let bucket = r.u32()?;
        let sub_k = r.u32()?;
        if coarse_plan == [0; 32]
            || (bucket as usize) >= MAX_TOTAL_SHARDS
            || sub_k == 0
            || (sub_k as usize) > MAX_TOTAL_SHARDS
            || r.remaining() < 5
        {
            return Err(corrupt());
        }
        let body_offset = body_len - r.remaining();
        Ok(Self {
            bytes,
            coarse_plan,
            bucket,
            sub_k,
            body_offset,
        })
    }

    /// Global Stage 0b bucket ordinal (`0..coarse_plan.plan_buckets()`).
    #[must_use]
    pub const fn bucket(&self) -> u32 {
        self.bucket
    }

    /// Canonical encoded bytes (O(1) reference-counted clone).
    #[must_use]
    pub fn to_bytes(&self) -> Bytes {
        self.bytes.clone()
    }

    const fn coarse_plan(&self) -> [u8; 32] {
        self.coarse_plan
    }

    fn decode_body(&self, dim: usize, expected_sub_k: u32) -> Result<(PackedI8Centers, Vec<u32>)> {
        if self.sub_k != expected_sub_k {
            return Err(corrupt());
        }
        let body = validated_frame_body(&self.bytes);
        if body.len() < self.body_offset {
            return Err(corrupt());
        }
        let mut r = Decoder::unbounded(&body[self.body_offset..]);
        let sub_k_usize = expected_sub_k as usize;
        let centers = read_i8_centers(&mut r, dim, 1, sub_k_usize)?;
        let spans = if r.bool()? {
            if centers.len() >= sub_k_usize || r.remaining() < centers.len().saturating_mul(4) {
                return Err(corrupt());
            }
            let mut spans = Vec::new();
            spans
                .try_reserve_exact(centers.len())
                .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
            for _ in 0..centers.len() {
                spans.push(r.u32()?);
            }
            if spans_to_offsets(&spans, expected_sub_k)?.is_empty() {
                return Err(corrupt());
            }
            spans
        } else {
            if centers.len() != sub_k_usize {
                return Err(corrupt());
            }
            vec![1_u32; centers.len()]
        };
        r.finish()?;
        Ok((centers, spans))
    }
}

impl fmt::Debug for PlanBucket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanBucket")
            .field("bucket", &self.bucket)
            .field("sub_k", &self.sub_k)
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

// ============================================================================
// Wire codecs for CoarsePlan body and plain Stage 0b sample rows
// ============================================================================

fn encode_coarse_plan_body(w: &mut Encoder, data: &CoarsePlanData) -> Result<()> {
    encode_sorted_bounds(w, &data.id_bounds)?;
    w.len_u32(data.heavy_trees.len())?;
    for tree in &data.heavy_trees {
        match tree {
            CoarseHeavyTree::Ready(h) => {
                w.u8(TAG_READY_TREE);
                encode_heavy_tree_plan(w, h)?;
            }
            CoarseHeavyTree::TwoStage {
                tree_key,
                shard_start,
                shard_count,
                bucket_start,
                super_centers,
                bucket_sub_ks,
            } => {
                w.u8(TAG_TWO_STAGE_TREE);
                w.sized_u32_bytes(tree_key.as_bytes())?;
                w.u32(*shard_start);
                w.u32(*shard_count);
                w.u32(*bucket_start);
                write_i8_centers(w, super_centers)?;
                write_u32s(w, bucket_sub_ks)?;
            }
        }
    }
    match &data.light_pool {
        None => w.bool(false),
        Some(pool) => {
            w.bool(true);
            encode_sorted_bounds(w, pool.splitters())?;
        }
    }
    Ok(())
}

fn decode_coarse_plan_body(
    r: &mut Decoder<Bytes>,
    manifest: &IndexManifest,
    empty: bool,
    expected_buckets: u32,
) -> Result<CoarsePlanData> {
    let max_id_bounds = if empty { 0 } else { (u32::MAX - 1) as usize };
    let id_bounds = decode_sorted_bounds(r, 1, MAX_RECORD_ID_BYTES, max_id_bounds)?;
    let dim = manifest.config().dimension();
    let entry_len = crate::search::rabitq::CentroidFormat::I8
        .encoded_len(dim)
        .map_err(|_| corrupt())?;
    let min_tree_bytes = 21_usize.saturating_add(entry_len);
    let n = r.count(min_tree_bytes)?;
    if n > MAX_TOTAL_SHARDS {
        return Err(corrupt());
    }
    let limit = |error| Error::with_source(ErrorKind::LimitExceeded, error);
    let mut heavy_trees: Vec<CoarseHeavyTree> = Vec::new();
    heavy_trees.try_reserve_exact(n).map_err(limit)?;
    let mut bucket_owners: Vec<(usize, usize)> = Vec::new();
    bucket_owners
        .try_reserve_exact(expected_buckets as usize)
        .map_err(limit)?;

    let mut next_shard = 0_u32;
    let mut next_bucket = 0_u32;
    for tree_idx in 0..n {
        let tag = r.u8()?;
        let tree = match tag {
            TAG_READY_TREE => {
                let h = decode_heavy_tree_plan(r, manifest, next_shard)?;
                CoarseHeavyTree::Ready(h)
            }
            TAG_TWO_STAGE_TREE => {
                let tree_key = read_tree_key(r, manifest)?;
                let shard_start = r.u32()?;
                let shard_count = r.u32()?;
                let bucket_start = r.u32()?;
                let next_shard_end = next_shard.checked_add(shard_count).ok_or_else(corrupt)?;
                if shard_start != next_shard
                    || shard_count < 2
                    || (next_shard_end as usize) > MAX_TOTAL_SHARDS
                    || bucket_start != next_bucket
                {
                    return Err(corrupt());
                }
                let max_k1 = MAX_SUPER_BUCKETS.min(shard_count as usize);
                let super_centers = read_i8_centers(r, dim, 1, max_k1)?;
                let bucket_sub_ks = read_u32s(r, super_centers.len(), super_centers.len())?;
                let mut sub_sum = 0_u32;
                for &sk in &bucket_sub_ks {
                    if sk == 0 {
                        return Err(corrupt());
                    }
                    sub_sum = sub_sum.checked_add(sk).ok_or_else(corrupt)?;
                }
                if sub_sum != shard_count {
                    return Err(corrupt());
                }
                let k1_u32 = bucket_sub_ks.len() as u32;
                let next_bucket_end = next_bucket.checked_add(k1_u32).ok_or_else(corrupt)?;
                if next_bucket_end > expected_buckets {
                    return Err(corrupt());
                }
                for local_sc in 0..bucket_sub_ks.len() {
                    bucket_owners.push((tree_idx, local_sc));
                }
                next_bucket = next_bucket_end;
                CoarseHeavyTree::TwoStage {
                    tree_key,
                    shard_start,
                    shard_count,
                    bucket_start,
                    super_centers,
                    bucket_sub_ks,
                }
            }
            _ => return Err(corrupt()),
        };
        if heavy_trees
            .last()
            .is_some_and(|prev| prev.tree_key().as_bytes() >= tree.tree_key().as_bytes())
        {
            return Err(corrupt());
        }
        next_shard = next_shard
            .checked_add(tree.shard_count())
            .ok_or_else(corrupt)?;
        heavy_trees.push(tree);
    }

    if next_bucket != expected_buckets {
        return Err(corrupt());
    }
    let light_pool = if r.bool()? {
        let splitters = decode_sorted_bounds(r, 1, MAX_TREE_KEY_BYTES, MAX_TOTAL_SHARDS - 1)?;
        let pool = LightPool::new(next_shard, splitters)?;
        if !pool.is_disjoint_from(heavy_trees.iter().map(|h| h.tree_key().as_bytes())) {
            return Err(corrupt());
        }
        Some(pool)
    } else {
        None
    };
    let light_shards = light_pool.as_ref().map_or(0, LightPool::shard_count);
    let total_shards = next_shard.checked_add(light_shards).ok_or_else(corrupt)?;
    if (total_shards as usize) > MAX_TOTAL_SHARDS || empty != (total_shards == 0) {
        return Err(corrupt());
    }
    LightPool::validate_for_manifest(light_pool.as_ref(), manifest, !heavy_trees.is_empty())?;
    Ok(CoarsePlanData {
        id_bounds,
        heavy_trees,
        light_pool,
        total_shards,
        bucket_owners,
    })
}

fn write_plan_sample_row(w: &mut Encoder, id: &[u8], rot_vec: &[f32]) -> Result<()> {
    w.sized_u32_bytes(id)?;
    w.f32s_le(rot_vec).map_err(|_| corrupt())
}

// ============================================================================
// Stage 0a / 0b / 0c Pure Algorithms
// ============================================================================

/// Sample rows grouped under one Tree Key during Stage 0a.
type TreeSampleGroup = (TreeKey, Vec<(Bytes, Box<[f32]>)>);

/// Stage 0a (driver): builds a compact [`CoarsePlan`] from a bounded sample.
pub(crate) fn build_coarse_plan<I>(
    sample: I,
    estimated_items: Option<u64>,
    scatter_units: u32,
    manifest: &IndexManifest,
    build_options: BulkBuildOptions,
    worker_options: &BulkWorkerOptions,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<CoarsePlan>
where
    I: IntoIterator<Item = Result<Record>>,
{
    check()?;
    build_options.validate()?;
    worker_options.validate()?;
    if scatter_units > MAX_SCATTER_UNITS {
        return Err(invalid());
    }
    let worker_memory_bytes = worker_options.memory_bytes;
    let parallelism = worker_options.parallelism.max(1);
    let config = manifest.config();
    let sizing = ShardSizing::new(config, worker_memory_bytes)?;
    let kernel = manifest.vector_kernel()?;
    let dim = config.dimension();
    let stage0a_cap = stage0a_sample_cap(sizing);

    let mut heap: BinaryHeap<SampleKey> = BinaryHeap::new();
    let mut payloads: Vec<Option<(TreeKey, Box<[f32]>)>> = Vec::new();
    let mut seen = 0_u64;

    for item in sample {
        if seen.is_multiple_of(256) {
            check()?;
        }
        let mut record = item?;
        record.validate(dim, config.fields())?;
        seen = seen
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let id = record.id();
        let hash = xxh3_128_with_seed(id, SAMPLE_SEED);

        let evict = if heap.len() < stage0a_cap {
            false
        } else if heap.peek().is_some_and(|max| (hash, id) < (max.0, &max.1)) {
            true
        } else {
            continue;
        };

        let tree_key = source::project_tree_key(manifest, record.fields())?;
        let rot_vec = kernel.preprocess(record.vector())?;
        let id_owned = id.clone();
        let slot = if evict {
            let evicted = heap.pop().expect("non-empty heap").2;
            payloads[evicted] = Some((tree_key, rot_vec));
            evicted
        } else {
            payloads.push(Some((tree_key, rot_vec)));
            payloads.len() - 1
        };
        heap.push(SampleKey(hash, id_owned, slot));
    }

    if seen == 0 {
        let empty = CoarsePlanData {
            id_bounds: Vec::new(),
            heavy_trees: Vec::new(),
            light_pool: None,
            total_shards: 0,
            bucket_owners: Vec::new(),
        };
        return CoarsePlan::new(
            manifest,
            build_options,
            worker_memory_bytes as u64,
            scatter_units,
            0,
            0,
            0,
            empty,
        );
    }

    let total_items = estimated_items.map_or(seen, |est| est.max(seen));
    let target_shard_rows = sizing.target_shard_rows(total_items);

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

    let sample_id_bytes: u64 = samples.iter().map(|(id, _, _)| id.len() as u64).sum();
    let mean_id_bytes = sample_id_bytes / sample_len as u64;
    let id_bounds = compute_id_bounds(
        samples.iter().map(|(id, _, _)| id),
        total_items,
        mean_id_bytes,
        worker_memory_bytes,
    );

    let mut by_tree: BTreeMap<Bytes, TreeSampleGroup> = BTreeMap::new();
    for (id, tree_key, rot_vec) in samples {
        by_tree
            .entry(tree_key.to_bytes())
            .or_insert_with(|| (tree_key, Vec::new()))
            .1
            .push((id, rot_vec));
    }

    let has_tree_fields = !config.tree_key_fields().is_empty();
    let initial_heavy_cap = MAX_TOTAL_SHARDS - usize::from(has_tree_fields);

    let mut sampled_tree_counts: Vec<(Bytes, usize)> = Vec::with_capacity(by_tree.len());
    let mut heavy_candidates = Vec::new();
    for (tk_bytes, (tree_key, tree_samples)) in by_tree {
        sampled_tree_counts.push((tk_bytes, tree_samples.len()));
        let est_rows =
            ((tree_samples.len() as u128 * total_items as u128) / sample_len as u128) as u64;
        let tree_target = sizing.tree_target_for(est_rows, total_items, config);
        if est_rows > tree_target as u64 && tree_samples.len() >= 2 {
            // Unlike single-driver planning, do not clamp `shards` by `tree_samples.len()`:
            // Stage 0b supplies the distributed `~0.1%` sample for large heavy trees.
            let shards = est_rows
                .div_ceil(tree_target as u64)
                .clamp(2, initial_heavy_cap as u64) as usize;
            heavy_candidates.push(HeavyCandidate {
                tree_key,
                samples: tree_samples,
                est_rows,
                shards,
            });
        }
    }

    let max_light_splitter_bytes = worker_memory_bytes / 16;
    let (light_tree_key_bounds, light_shard_count) = allocate_light_pool(
        &mut heavy_candidates,
        sampled_tree_counts,
        total_items,
        target_shard_rows,
        has_tree_fields,
        max_light_splitter_bytes,
    );

    let plan_parallelism = parallelism.clamp(1, 8);
    let mut heavy_trees = Vec::with_capacity(heavy_candidates.len());
    let mut bucket_owners = Vec::new();
    let mut next_shard = 0_u32;
    let mut next_bucket = 0_u32;
    let mut target_sample_rows = 0_u64;

    for (tree_idx, cand) in heavy_candidates.into_iter().enumerate() {
        check()?;
        let k = cand.shards;
        let n_0 = cand.samples.len();
        let shard_count = u32::try_from(k).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let shard_start = next_shard;
        next_shard = next_shard
            .checked_add(shard_count)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;

        let full_need = build_options
            .sample_items
            .max(k.saturating_mul(SHARD_PLAN_SAMPLES_PER_SHARD));
        if n_0 >= full_need {
            // Stage 0a already holds >= 128 samples/shard: finalize this heavy tree directly.
            let train_cap = full_need.min(n_0);
            let stride = (n_0 / train_cap.max(1)).max(1);
            let mut flat_train = Vec::with_capacity(train_cap.saturating_mul(dim));
            for (_, vec) in cand.samples.into_iter().step_by(stride).take(train_cap) {
                flat_train.extend_from_slice(&vec);
            }
            let trained =
                train_and_finalize_heavy_tree(kernel, &flat_train, k, 8, plan_parallelism, check)?;
            heavy_trees.push(CoarseHeavyTree::Ready(HeavyTreePlan {
                tree_key: cand.tree_key,
                shard_start,
                shard_count,
                centers: trained.centers,
                shard_offsets: trained.shard_offsets,
                super_centers: trained.super_centers,
                super_children: trained.super_children,
            }));
            continue;
        }

        // Defer to Stage 0b: train `k1` L1 `i8` super-centers and allocate density-proportional
        // `bucket_sub_ks` summing to `k`.
        let k1 = stage0a_super_bucket_count(k, n_0);
        let mut flat_all = Vec::with_capacity(n_0.saturating_mul(dim));
        for (_, vec) in cand.samples {
            flat_all.extend_from_slice(&vec);
        }
        let (super_centers, bucket_sub_ks) = if k1 == 1 {
            let centroid = kernel.centroid_mean(flat_all.chunks_exact(dim), 2)?;
            let one = PackedI8Centers::from_flat_f32(dim, centroid.components())?;
            (one, vec![shard_count])
        } else {
            // Train L1 super-centers on the full buffered Stage 0a sample (`<= 65,536` rows)
            // directly in place: avoids an extra sample copy and keeps L1 boundaries sharp
            // without requiring global super-Lloyd passes across Stage 0b buckets.
            let super_f32 = train_centers_flat(kernel, &flat_all, k1, 8, plan_parallelism, check)?;
            let (unique_sc, _) = PackedI8Centers::from_flat_f32(dim, &super_f32)?.dedup_exact()?;
            if unique_sc.len() == 1 {
                (unique_sc, vec![shard_count])
            } else {
                let mut labels = vec![0_usize; n_0];
                assign_nearest_i8_parallel(
                    kernel,
                    &flat_all,
                    &unique_sc,
                    None,
                    plan_parallelism,
                    &mut labels,
                    check,
                )?;
                let mut counts = vec![0_usize; unique_sc.len()];
                for &l in &labels {
                    counts[l] += 1;
                }
                let mut live_idx = Vec::with_capacity(unique_sc.len());
                let mut live_counts = Vec::with_capacity(unique_sc.len());
                for (idx, &ct) in counts.iter().enumerate() {
                    if ct > 0 {
                        live_idx.push(idx);
                        live_counts.push(ct);
                    }
                }
                let live_sc = if live_idx.len() == unique_sc.len() {
                    unique_sc
                } else {
                    unique_sc.select_indices(&live_idx)?
                };
                let sub_ks = allocate_spans(&live_counts, k);
                (live_sc, sub_ks)
            }
        };

        let bucket_start = next_bucket;
        let k1_u32 = bucket_sub_ks.len() as u32;
        next_bucket = next_bucket
            .checked_add(k1_u32)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        for local_sc in 0..bucket_sub_ks.len() {
            bucket_owners.push((tree_idx, local_sc));
        }

        // Global Stage 0b sample needed so this tree receives `full_need` rows in expectation.
        let tree_need = (build_options.sample_items as u128)
            .max((k as u128).saturating_mul(SHARD_PLAN_SAMPLES_PER_SHARD as u128));
        let tree_global_need = tree_need
            .saturating_mul(total_items as u128)
            .div_ceil(cand.est_rows.max(1) as u128)
            .min(total_items as u128) as u64;
        target_sample_rows = target_sample_rows.max(tree_global_need);

        heavy_trees.push(CoarseHeavyTree::TwoStage {
            tree_key: cand.tree_key,
            shard_start,
            shard_count,
            bucket_start,
            super_centers,
            bucket_sub_ks,
        });
    }

    let sample_threshold = if next_bucket == 0 {
        0_u128
    } else {
        let numer = (target_sample_rows as u128).saturating_mul(2);
        let denom = (total_items as u128).max(1);
        if numer >= denom {
            u128::MAX
        } else {
            (u128::MAX / denom).saturating_mul(numer)
        }
    };

    let light_pool = (light_shard_count > 0)
        .then(|| LightPool::new(next_shard, light_tree_key_bounds))
        .transpose()?;
    let total_shards = next_shard
        .checked_add(light_shard_count)
        .ok_or_else(corrupt)?;

    CoarsePlan::new(
        manifest,
        build_options,
        worker_memory_bytes as u64,
        scatter_units,
        next_bucket,
        target_sample_rows,
        sample_threshold,
        CoarsePlanData {
            id_bounds,
            heavy_trees,
            light_pool,
            total_shards,
            bucket_owners,
        },
    )
}

/// Stage 0b map (stateless workers): validates sample records, routes those belonging to
/// two-stage heavy trees against Stage 0a's `i8` L1 super-centers in 64-row batches, and
/// streams self-delimiting `(record_id, rotated_vector)` rows to `emit_row(bucket, bytes)`.
pub(crate) fn route_plan_sample_stream<I, F>(
    manifest: &IndexManifest,
    coarse: &CoarsePlan,
    sample: I,
    mut emit_row: F,
) -> Result<u64>
where
    I: IntoIterator<Item = Result<Record>>,
    F: FnMut(u32, &[u8]) -> Result<()>,
{
    let data = coarse.bind(manifest)?;
    let config = manifest.config();
    let dim = config.dimension();
    let kernel = manifest.vector_kernel()?;
    let l2 = matches!(kernel.clustering_metric(), Metric::L2);

    let empty_tree_key = if config.tree_key_fields().is_empty() {
        Some(TreeKey::encode(&[], &[])?)
    } else {
        None
    };
    let empty_two_stage = empty_tree_key.as_ref().and_then(|tk| {
        data.heavy_tree_index(tk)
            .filter(|&idx| matches!(data.heavy_trees[idx], CoarseHeavyTree::TwoStage { .. }))
    });

    let mut routed = 0_u64;
    let mut batch_ids: Vec<(Bytes, usize)> = Vec::with_capacity(ROUTE_SAMPLE_BATCH_ROWS);
    let mut batch_vecs: Vec<f32> = Vec::with_capacity(ROUTE_SAMPLE_BATCH_ROWS.saturating_mul(dim));
    let mut batch_buckets = [0_u32; ROUTE_SAMPLE_BATCH_ROWS];
    let mut sub_vecs: Vec<f32> = Vec::new();
    let mut sub_pos: Vec<usize> = Vec::new();
    let mut sub_buckets: Vec<u32> = Vec::new();
    let mut scratch = RouteScratch::new(dim)?;
    let mut row_buf = Encoder::with_capacity(dim.saturating_mul(4).saturating_add(64));
    let empty_sc = PackedI8Centers::empty(dim);

    let route_tree_batch = |tree_idx: usize,
                            vecs: &[f32],
                            out: &mut [u32],
                            scratch: &mut RouteScratch|
     -> Result<()> {
        let CoarseHeavyTree::TwoStage {
            bucket_start,
            super_centers,
            ..
        } = &data.heavy_trees[tree_idx]
        else {
            return Err(corrupt());
        };
        if super_centers.len() <= 1 {
            out.fill(*bucket_start);
            return Ok(());
        }
        route_i8_centers_slice(l2, dim, vecs, super_centers, &empty_sc, &[], out, scratch)?;
        for b in out.iter_mut() {
            *b += *bucket_start;
        }
        Ok(())
    };

    let mut flush = |batch_ids: &mut Vec<(Bytes, usize)>,
                     batch_vecs: &mut Vec<f32>,
                     batch_buckets: &mut [u32; ROUTE_SAMPLE_BATCH_ROWS],
                     sub_vecs: &mut Vec<f32>,
                     sub_pos: &mut Vec<usize>,
                     sub_buckets: &mut Vec<u32>,
                     scratch: &mut RouteScratch,
                     row_buf: &mut Encoder,
                     routed: &mut u64|
     -> Result<()> {
        let n = batch_ids.len();
        if n == 0 {
            return Ok(());
        }
        let first_tree = batch_ids[0].1;
        if batch_ids.iter().all(|(_, t)| *t == first_tree) {
            route_tree_batch(first_tree, batch_vecs, &mut batch_buckets[..n], scratch)?;
        } else {
            let mut done = [false; ROUTE_SAMPLE_BATCH_ROWS];
            for i in 0..n {
                if done[i] {
                    continue;
                }
                let tree_idx = batch_ids[i].1;
                sub_vecs.clear();
                sub_pos.clear();
                for j in i..n {
                    if !done[j] && batch_ids[j].1 == tree_idx {
                        done[j] = true;
                        sub_pos.push(j);
                        sub_vecs.extend_from_slice(&batch_vecs[j * dim..(j + 1) * dim]);
                    }
                }
                sub_buckets.resize(sub_pos.len(), 0);
                route_tree_batch(tree_idx, sub_vecs, sub_buckets, scratch)?;
                for (&pos, &b) in sub_pos.iter().zip(sub_buckets.iter()) {
                    batch_buckets[pos] = b;
                }
            }
        }
        for (i, (id, _)) in batch_ids.drain(..).enumerate() {
            row_buf.clear();
            write_plan_sample_row(row_buf, &id, &batch_vecs[i * dim..(i + 1) * dim])?;
            emit_row(batch_buckets[i], row_buf.as_bytes())?;
            *routed = routed
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
        batch_vecs.clear();
        Ok(())
    };

    for item in sample {
        let mut record = item?;
        record.validate(dim, config.fields())?;
        if coarse.plan_buckets() == 0 {
            continue;
        }
        let two_stage_idx = match &empty_tree_key {
            Some(_) => empty_two_stage,
            None => {
                let tk = source::project_tree_key(manifest, record.fields())?;
                data.heavy_tree_index(&tk).filter(|&idx| {
                    matches!(data.heavy_trees[idx], CoarseHeavyTree::TwoStage { .. })
                })
            }
        };
        let Some(tree_idx) = two_stage_idx else {
            continue;
        };
        let vec_start = batch_vecs.len();
        batch_vecs.resize(vec_start + dim, 0.0);
        kernel.preprocess_into(record.vector(), &mut batch_vecs[vec_start..vec_start + dim])?;
        batch_ids.push((record.id().clone(), tree_idx));
        if batch_ids.len() == ROUTE_SAMPLE_BATCH_ROWS {
            flush(
                &mut batch_ids,
                &mut batch_vecs,
                &mut batch_buckets,
                &mut sub_vecs,
                &mut sub_pos,
                &mut sub_buckets,
                &mut scratch,
                &mut row_buf,
                &mut routed,
            )?;
        }
    }
    flush(
        &mut batch_ids,
        &mut batch_vecs,
        &mut batch_buckets,
        &mut sub_vecs,
        &mut sub_pos,
        &mut sub_buckets,
        &mut scratch,
        &mut row_buf,
        &mut routed,
    )?;
    Ok(routed)
}

/// Stage 0b reduce (stateless worker): trains `sub_k` quantized `i8` coarse centers (with
/// collapse/overload salting) for one Stage 0b bucket from plain concatenable sample row
/// chunks, bounded by `coarse.memory_bytes() / 2` (checked against `worker_memory_bytes`)
/// and independent of row arrival order.
pub(crate) fn train_plan_bucket_stream<I>(
    manifest: &IndexManifest,
    coarse: &CoarsePlan,
    bucket: u32,
    rows: I,
    worker_memory_bytes: usize,
    parallelism: usize,
) -> Result<PlanBucket>
where
    I: IntoIterator<Item = Result<Bytes>>,
{
    let data = coarse.bind(manifest)?;
    let Some(&(tree_idx, local_sc)) = data.bucket_owners.get(bucket as usize) else {
        return Err(invalid());
    };
    let CoarseHeavyTree::TwoStage {
        super_centers,
        bucket_sub_ks,
        ..
    } = &data.heavy_trees[tree_idx]
    else {
        return Err(corrupt());
    };
    let sub_k = bucket_sub_ks[local_sc] as usize;
    let dim = manifest.config().dimension();
    let row_bytes = dim.saturating_mul(4).saturating_add(64);
    let pinned_mem = usize::try_from(coarse.memory_bytes()).unwrap_or(usize::MAX);
    let pinned_mem_cap = (pinned_mem / 2 / row_bytes.max(1)).max(2);
    // Reservoir cap is pinned by `coarse.memory_bytes()` so heterogeneous workers produce
    // byte-identical `PlanBucket`s; a worker whose own `worker_memory_bytes` cannot hold the
    // pinned working set fails with `LimitExceeded` instead of silently diverging.
    let bucket_cap = sub_k
        .saturating_mul(SHARD_PLAN_SAMPLES_PER_SHARD)
        .max(coarse.options().sample_items)
        .min(pinned_mem_cap);
    let worker_mem_cap = (worker_memory_bytes / 2 / row_bytes.max(1)).max(2);
    if worker_memory_bytes < row_bytes.saturating_mul(16) || worker_mem_cap < bucket_cap {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }

    let mut heap: BinaryHeap<SampleKey> = BinaryHeap::new();
    let mut vec_slab: Vec<f32> = Vec::new();
    let mut scratch_vec = Vec::with_capacity(dim);

    for chunk in rows {
        let chunk = chunk?;
        if chunk.is_empty() {
            continue;
        }
        let mut r = Decoder::unbounded(chunk.as_ref());
        while r.remaining() > 0 {
            let id_slice = r.sized_slice_range(1, MAX_RECORD_ID_BYTES)?;
            let hash = xxh3_128_with_seed(id_slice, SAMPLE_SEED);
            let evict = if heap.len() < bucket_cap {
                false
            } else if heap
                .peek()
                .is_some_and(|max| (hash, id_slice) < (max.0, max.1.as_ref()))
            {
                true
            } else {
                // Validate rejected rows' vectors fail-closed without allocating.
                r.validate_canonical_f32s(dim)?;
                continue;
            };
            let id = Bytes::copy_from_slice(id_slice);
            scratch_vec.clear();
            r.canonical_f32s_extend(dim, &mut scratch_vec)?;
            let slot = if evict {
                let evicted = heap.pop().expect("non-empty heap").2;
                vec_slab[evicted * dim..(evicted + 1) * dim].copy_from_slice(&scratch_vec);
                evicted
            } else {
                let slot = vec_slab.len() / dim;
                vec_slab.extend_from_slice(&scratch_vec);
                slot
            };
            heap.push(SampleKey(hash, id, slot));
        }
    }

    if heap.is_empty() {
        let mut fallback = PackedI8Centers::empty(dim);
        fallback.push_code_ref(super_centers.code_ref(local_sc))?;
        return PlanBucket::new(
            coarse.digest(),
            bucket,
            sub_k as u32,
            &fallback,
            &[sub_k as u32],
        );
    }

    let mut kept: Vec<(Bytes, usize)> = heap
        .into_vec()
        .into_iter()
        .map(|SampleKey(_, id, slot)| (id, slot))
        .collect();
    kept.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    // Reorder `vec_slab` into ascending Record-ID order in place (via cycle permutation using
    // `scratch_vec`) so peak vector RAM stays bounded by a single slab.
    let mut perm: Vec<usize> = kept.into_iter().map(|(_, slot)| slot).collect();
    for start in 0..perm.len() {
        if perm[start] == start {
            continue;
        }
        scratch_vec.clear();
        scratch_vec.extend_from_slice(&vec_slab[start * dim..(start + 1) * dim]);
        let mut dst = start;
        loop {
            let src = perm[dst];
            perm[dst] = dst;
            if src == start {
                vec_slab[dst * dim..(dst + 1) * dim].copy_from_slice(&scratch_vec);
                break;
            }
            vec_slab.copy_within(src * dim..(src + 1) * dim, dst * dim);
            dst = src;
        }
    }

    let kernel = manifest.vector_kernel()?;
    let plan_parallelism = parallelism.clamp(1, 8);
    let (centers, spans, _) =
        train_and_finalize_i8_spans(kernel, &vec_slab, sub_k, 8, plan_parallelism, &|| Ok(()))?;
    PlanBucket::new(coarse.digest(), bucket, sub_k as u32, &centers, &spans)
}

/// Stage 0c (driver): validates a complete [`PlanBucket`] set (collapsing exact speculative
/// duplicates and rejecting conflicts) and assembles the final [`BuildPlan`].
pub(crate) fn finish_coarse_plan(
    manifest: &IndexManifest,
    coarse: &CoarsePlan,
    buckets: &[PlanBucket],
) -> Result<BuildPlan> {
    let data = coarse.bind(manifest)?;
    let expected = coarse.plan_buckets() as usize;
    if expected == 0 {
        if !buckets.is_empty() {
            return Err(invalid());
        }
        let mut heavy_trees = Vec::with_capacity(data.heavy_trees.len());
        for tree in &data.heavy_trees {
            let CoarseHeavyTree::Ready(h) = tree else {
                return Err(corrupt());
            };
            heavy_trees.push(h.clone());
        }
        return BuildPlan::new(
            manifest,
            coarse.options(),
            coarse.memory_bytes(),
            coarse.scatter_units(),
            ShardPlan {
                id_bounds: data.id_bounds.clone(),
                heavy_trees,
                light_pool: data.light_pool.clone(),
                total_shards: data.total_shards,
                ..ShardPlan::default()
            },
        );
    }

    let mut by_bucket: Vec<Option<&PlanBucket>> = vec![None; expected];
    let mut covered = 0_usize;
    for part in buckets {
        if part.coarse_plan() != coarse.digest() {
            return Err(invalid());
        }
        let idx = part.bucket() as usize;
        if idx >= expected {
            return Err(invalid());
        }
        match by_bucket[idx] {
            Some(existing) if existing == part => {}
            Some(_) => return Err(corrupt()),
            None => {
                by_bucket[idx] = Some(part);
                covered += 1;
            }
        }
    }
    if covered != expected {
        return Err(invalid());
    }

    let dim = manifest.config().dimension();
    let kernel = manifest.vector_kernel()?;
    let mut heavy_trees = Vec::with_capacity(data.heavy_trees.len());

    for tree in &data.heavy_trees {
        match tree {
            CoarseHeavyTree::Ready(h) => heavy_trees.push(h.clone()),
            CoarseHeavyTree::TwoStage {
                tree_key,
                shard_start,
                shard_count,
                bucket_start,
                super_centers,
                bucket_sub_ks,
            } => {
                let mut raw_centers = PackedI8Centers::empty(dim);
                let mut raw_spans: Vec<u32> = Vec::with_capacity(*shard_count as usize);
                for (offset, &expected_sub_k) in bucket_sub_ks.iter().enumerate() {
                    let b_idx = (*bucket_start as usize) + offset;
                    let part = by_bucket[b_idx].ok_or_else(invalid)?;
                    let (b_centers, b_spans) = part.decode_body(dim, expected_sub_k)?;
                    raw_centers.extend_from(&b_centers)?;
                    raw_spans.extend(b_spans);
                }
                let (centers, final_spans) = dedup_i8_centers_with_spans(&raw_centers, &raw_spans)?;
                let shard_offsets = spans_to_offsets(&final_spans, *shard_count)?;

                let (out_super_centers, out_super_children) = if centers.len()
                    < SUPER_INDEX_MIN_CENTERS
                {
                    (PackedI8Centers::empty(dim), Vec::new())
                } else {
                    // Reuse Stage 0a's `i8` super-centers whenever they remain at least half
                    // the `sqrt(centers)` fanout (and `>= 2`), avoiding driver-side `f32`
                    // dequantization on small Stage 0a collapses or high dimensions (`D >= 4096`).
                    let min_reuse = ((centers.len() as f64).sqrt().ceil() as usize)
                        .div_ceil(2)
                        .max(2);
                    if super_centers.len() >= min_reuse && super_centers.len() <= centers.len() {
                        let mut children =
                            assign_super_children(kernel, &centers, super_centers, &|| Ok(()))?;
                        for list in &mut children {
                            if list.is_empty() {
                                list.push(0);
                            }
                        }
                        (super_centers.clone(), children)
                    } else {
                        let deq = centers.dequantize_flat()?;
                        build_super_index(kernel, &centers, &deq, 1, &|| Ok(()))?
                    }
                };

                heavy_trees.push(HeavyTreePlan {
                    tree_key: tree_key.clone(),
                    shard_start: *shard_start,
                    shard_count: *shard_count,
                    centers,
                    shard_offsets,
                    super_centers: out_super_centers,
                    super_children: out_super_children,
                });
            }
        }
    }

    BuildPlan::new(
        manifest,
        coarse.options(),
        coarse.memory_bytes(),
        coarse.scatter_units(),
        ShardPlan {
            id_bounds: data.id_bounds.clone(),
            heavy_trees,
            light_pool: data.light_pool.clone(),
            total_shards: data.total_shards,
            ..ShardPlan::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{
        BulkWorkerOptions, DataType, FieldId, FieldSchema, IndexConfig, Metric, Value,
    };
    use crate::bulk::BuildSpec;
    use crate::storage::backend::HardLimits;
    use crate::storage::test_support::test_manifest;
    use crate::storage::values::IndexLifecycle;

    fn assert_send_sync<T: Send + Sync>() {}

    fn building_spec(config: IndexConfig, id: u64, seed: u8) -> BuildSpec {
        let manifest =
            test_manifest(id, config, [seed; 32]).with_lifecycle(IndexLifecycle::Building);
        BuildSpec::new(
            manifest,
            HardLimits {
                max_key_bytes: 10_000,
                max_value_bytes: 100_000,
            },
        )
    }

    fn make_record(id: u64, vec: Vec<f32>, fields: Vec<Value>) -> Record {
        Record::new(Bytes::copy_from_slice(&id.to_be_bytes()), vec, fields).unwrap()
    }

    /// 1B and 10B plan-sizing unit test: verifies driver sample cap stays `<= 256 MiB` across
    /// dimensions (`768D`, `3072D`), Stage 0b worker working set stays `< 500 MiB`, L1 bucket
    /// fanout scales properly across single-tree and multi-tree topologies, and a real
    /// `plan_coarse` call at `estimated_items = Some(10B)` caps driver footprint cleanly.
    #[test]
    fn two_stage_plan_sizing_bounds_at_1b_and_10b() {
        let mib = 1_usize << 20;
        let gib = 1_usize << 30;

        // 1. Driver sample cap is always `<= 256 MiB` regardless of `worker_memory_bytes` or dim.
        for dim in [128_usize, 768, 1_536, 3_072, 16_384] {
            let cfg = IndexConfig::new(dim, Metric::Cosine).unwrap();
            for worker_mem in [512 * mib, 4 * gib, 8 * gib, 64 * gib] {
                let sizing = ShardSizing::new(&cfg, worker_mem).unwrap();
                let cap = stage0a_sample_cap(sizing);
                assert!(cap <= STAGE0A_MAX_SAMPLE_ROWS);
                assert!(
                    cap.saturating_mul(sizing.row_bytes)
                        <= STAGE0A_TARGET_BYTES.min(worker_mem / 2) + sizing.row_bytes,
                    "dim={dim} mem={worker_mem} cap={cap} bytes={}",
                    cap * sizing.row_bytes
                );
            }
        }

        // 2. 1B and 10B single-tree (`768D`) Stage 0a/0b worker memory bounds.
        let cfg_768 = IndexConfig::new(768, Metric::Cosine).unwrap();
        // 10B @ 4 GiB worker memory -> 65,536 shards, K_1 = 256, ~256 shards/bucket -> ~100 MiB/worker.
        let s_10b_4g = ShardSizing::new(&cfg_768, 4 * gib).unwrap();
        let target_10b = s_10b_4g.tree_target_for(10_000_000_000, 10_000_000_000, &cfg_768);
        let shards_10b = 10_000_000_000_u64
            .div_ceil(target_10b as u64)
            .min(MAX_TOTAL_SHARDS as u64) as usize;
        assert_eq!(shards_10b, MAX_TOTAL_SHARDS);
        let cap_0a = stage0a_sample_cap(s_10b_4g);
        assert_eq!(cap_0a, 65_536);
        let k1_10b = stage0a_super_bucket_count(shards_10b, cap_0a);
        assert_eq!(k1_10b, 256);
        let avg_sub_k_10b = shards_10b.div_ceil(k1_10b);
        let worker_bytes_10b = avg_sub_k_10b * SHARD_PLAN_SAMPLES_PER_SHARD * (768 * 4 + 64);
        assert!(
            worker_bytes_10b < 150 * mib,
            "10B Stage 0b worker sample bytes={worker_bytes_10b}"
        );

        // 1B @ default 512 MiB -> 23,842 shards, K_1 = 155, ~154 shards/bucket -> ~60 MiB/worker
        // (full 128 samples/center instead of single-driver 3.5 samples/center).
        let s_1b_512m = ShardSizing::new(&cfg_768, 512 * mib).unwrap();
        let target_1b_512m = s_1b_512m.tree_target_for(1_000_000_000, 1_000_000_000, &cfg_768);
        let shards_1b_512m = 1_000_000_000_u64.div_ceil(target_1b_512m as u64) as usize;
        assert!(shards_1b_512m > 20_000);
        let k1_1b_512m = stage0a_super_bucket_count(shards_1b_512m, stage0a_sample_cap(s_1b_512m));
        assert_eq!(k1_1b_512m, 155);
        let worker_bytes_1b_512m =
            shards_1b_512m.div_ceil(k1_1b_512m) * SHARD_PLAN_SAMPLES_PER_SHARD * (768 * 4 + 64);
        assert!(worker_bytes_1b_512m < 100 * mib);

        // 1B @ 8 GiB -> 3-level tree (`3,072 <= max_internal`), K_1 = 56, ~22 MiB/worker.
        let s_1b_8g = ShardSizing::new(&cfg_768, 8 * gib).unwrap();
        let target_1b_8g = s_1b_8g.tree_target_for(1_000_000_000, 1_000_000_000, &cfg_768);
        let shards_1b_8g = 1_000_000_000_u64.div_ceil(target_1b_8g as u64) as usize;
        assert!(shards_1b_8g <= 3_072);
        let k1_1b_8g = stage0a_super_bucket_count(shards_1b_8g, stage0a_sample_cap(s_1b_8g));
        assert_eq!(k1_1b_8g, 56);
        let worker_bytes_1b_8g =
            shards_1b_8g.div_ceil(k1_1b_8g) * SHARD_PLAN_SAMPLES_PER_SHARD * (768 * 4 + 64);
        assert!(worker_bytes_1b_8g < 40 * mib);

        // Multi-tree 10B: 16 heavy trees of 625M each (`k=4,096`, `n_0=4,096`) -> `K_1 = 64` each.
        assert_eq!(stage0a_super_bucket_count(4_096, 4_096), 64);
        // 256 heavy trees of 39M each (`k=256`, `n_0=256`) -> `K_1 = 4` each (`64` Stage 0a rows/sc).
        assert_eq!(stage0a_super_bucket_count(256, 256), 4);
        // Small heavy tree (`k=16`, `n_0=16`) -> `K_1 = 1` (single Stage 0b bucket).
        assert_eq!(stage0a_super_bucket_count(16, 16), 1);

        // 3. End-to-end `plan_coarse` call at `estimated_items = Some(10B)`.
        let spec = building_spec(IndexConfig::new(8, Metric::L2).unwrap(), 1, 7);
        let sample: Vec<Result<Record>> = (0..2_048_u64)
            .map(|i| {
                let v = (0..8_u64)
                    .map(|d| (((i.wrapping_mul(2_654_435_761) ^ (d * 97)) % 10_007) as f32) / 100.0)
                    .collect();
                Ok(make_record(i, v, vec![]))
            })
            .collect();
        let worker = BulkWorkerOptions::new()
            .with_memory_bytes(4 * gib)
            .unwrap()
            .with_parallelism(2)
            .unwrap();
        let coarse = spec
            .plan_coarse(
                sample,
                Some(10_000_000_000),
                1_024,
                BulkBuildOptions::new(),
                &worker,
            )
            .unwrap();
        assert_eq!(coarse.scatter_units(), 1_024);
        // With 2,048 Stage 0a samples, K_1 caps at `2048 / 64 = 32` super-buckets.
        assert!(coarse.plan_buckets() >= 2 && coarse.plan_buckets() <= 32);
        assert_eq!(
            coarse.target_sample_rows(),
            (MAX_TOTAL_SHARDS * SHARD_PLAN_SAMPLES_PER_SHARD) as u64
        );
        assert!(coarse.to_bytes().len() < 256 * 1024);
        let bound = coarse.bind(spec.manifest()).unwrap();
        assert_eq!(bound.total_shards, MAX_TOTAL_SHARDS as u32);
        let CoarseHeavyTree::TwoStage {
            shard_count,
            bucket_sub_ks,
            ..
        } = &bound.heavy_trees[0]
        else {
            panic!("expected TwoStage tree for 10B build");
        };
        assert_eq!(*shard_count, MAX_TOTAL_SHARDS as u32);
        assert_eq!(bucket_sub_ks.iter().copied().sum::<u32>(), *shard_count);
    }

    /// Exercises the full two-stage pipeline (`plan_coarse -> route_plan_sample ->
    /// train_plan_bucket -> finish_plan -> scatter_records -> shard_map`) including empty and
    /// Stage-0a-ready builds, arrival-order/chunking/parallelism determinism, speculative
    /// duplicate `PlanBucket`s, empty Stage 0b bucket fallback, multi-tree `Ready + TwoStage +
    /// LightPool`, and bounded skew under 50% exact-duplicate and near-duplicate spikes.
    #[test]
    fn two_stage_pipeline_determinism_fallbacks_multi_tree_and_skew_bounds() {
        // 1. Empty build round-trips to canonical empty BuildPlan.
        let cfg_empty = IndexConfig::new(4, Metric::L2).unwrap();
        let spec_empty = building_spec(cfg_empty, 1, 3);
        let w = BulkWorkerOptions::new();
        let empty_coarse = spec_empty
            .plan_coarse(std::iter::empty(), None, 0, BulkBuildOptions::new(), &w)
            .unwrap();
        assert_eq!(empty_coarse.plan_buckets(), 0);
        assert_eq!(empty_coarse.target_sample_rows(), 0);
        assert!(!empty_coarse.should_sample_id(b"any"));
        assert_eq!(
            spec_empty
                .route_plan_sample(&empty_coarse, std::iter::empty(), |_, _| Ok(()))
                .unwrap(),
            0
        );
        let empty_plan = spec_empty.finish_plan(&empty_coarse, &[]).unwrap();
        assert_eq!(empty_plan.scatter_units(), 0);
        assert_eq!(empty_plan.id_buckets(), 0);

        // 2. Small build finishes in Stage 0a (`plan_buckets == 0`).
        let cfg_small = IndexConfig::new(4, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(2, 4)
            .unwrap();
        let spec_small = building_spec(cfg_small, 2, 5);
        let small_recs: Vec<Record> = (0..600_u64)
            .map(|i| make_record(i, vec![(i % 17) as f32, (i / 17) as f32, 0.5, 1.0], vec![]))
            .collect();
        // `memory_bytes` large enough to hold all 600 samples while sizing ~4 shards
        // (`4 * 128 = 512 <= 600`), so Stage 0a finalizes the heavy tree directly.
        let small_worker = BulkWorkerOptions::new()
            .with_memory_bytes(256 * 1024)
            .unwrap();
        let small_opts = BulkBuildOptions::new().with_sample_items(8).unwrap();
        let small_coarse = spec_small
            .plan_coarse(
                small_recs.iter().cloned().map(Ok),
                Some(600),
                2,
                small_opts,
                &small_worker,
            )
            .unwrap();
        assert_eq!(small_coarse.plan_buckets(), 0);
        assert_eq!(
            spec_small
                .route_plan_sample(&small_coarse, small_recs.iter().cloned().map(Ok), |_, _| {
                    panic!("Stage 0a ready plan must emit zero Stage 0b rows");
                })
                .unwrap(),
            0
        );
        let small_plan = spec_small.finish_plan(&small_coarse, &[]).unwrap();
        assert_eq!(small_plan.scatter_units(), 2);

        // 3. Full two-stage build with mixed `TwoStage` + `Ready` + `LightPool`, testing
        //    arrival-order / chunking / parallelism determinism and speculative duplicates.
        let cfg_multi = IndexConfig::new(8, Metric::Cosine)
            .unwrap()
            .with_leaf_partition_entries(4, 16)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
            .unwrap()
            .with_tree_key_fields(vec![FieldId(0)])
            .unwrap();
        let spec_multi = building_spec(cfg_multi, 3, 9);
        let mut recs = Vec::new();
        // Mega heavy tree "h_big": 3,000 rows, estimated at 300k -> TwoStage.
        for i in 0..3_000_u64 {
            let v: Vec<f32> = (0..8_u64)
                .map(|d| {
                    let h = i.wrapping_mul(6364136223846793005).wrapping_add(d * 17);
                    ((h % 2001) as f32 - 1000.0) / 1000.0 + 0.01
                })
                .collect();
            recs.push(make_record(i, v, vec![Value::string("h_big").unwrap()]));
        }
        // Light trees "l_0".."l_199": 200 rows.
        for i in 0..200_u64 {
            let t = format!("l_{:03}", i);
            recs.push(make_record(
                10_000 + i,
                vec![1.0, (i % 7) as f32 + 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                vec![Value::string(t).unwrap()],
            ));
        }
        let worker_p1 = BulkWorkerOptions::new()
            .with_memory_bytes(16 << 20)
            .unwrap()
            .with_parallelism(1)
            .unwrap();
        let worker_p4 = BulkWorkerOptions::new()
            .with_memory_bytes(16 << 20)
            .unwrap()
            .with_parallelism(4)
            .unwrap();
        let opts = BulkBuildOptions::new().with_sample_items(16).unwrap();

        // Stage 0a from 1,000-row sample scaled to 6,000,000 rows -> forces `TwoStage` (`K_1 >= 2`).
        let coarse = CoarsePlan::from_bytes(
            spec_multi
                .plan_coarse(
                    recs.iter().step_by(3).cloned().map(Ok),
                    Some(6_000_000),
                    2,
                    opts,
                    &worker_p1,
                )
                .unwrap()
                .to_bytes(),
        )
        .unwrap();
        assert!(coarse.plan_buckets() >= 2);
        assert!(coarse.target_sample_rows() > 0);
        // `should_sample_id` admits a non-trivial deterministic subset.
        let sampled_ids = recs
            .iter()
            .filter(|r| coarse.should_sample_id(r.id()))
            .count();
        assert!(sampled_ids > 0);

        // Stage 0b map across two splits.
        let mut by_bucket_fwd: BTreeMap<u32, Vec<Bytes>> = BTreeMap::new();
        let mid = recs.len() / 2;
        let r0 = spec_multi
            .route_plan_sample(&coarse, recs[..mid].iter().cloned().map(Ok), |b, row| {
                by_bucket_fwd
                    .entry(b)
                    .or_default()
                    .push(Bytes::copy_from_slice(row));
                Ok(())
            })
            .unwrap();
        let r1 = spec_multi
            .route_plan_sample(&coarse, recs[mid..].iter().cloned().map(Ok), |b, row| {
                by_bucket_fwd
                    .entry(b)
                    .or_default()
                    .push(Bytes::copy_from_slice(row));
                Ok(())
            })
            .unwrap();
        // Only "h_big"'s 3,000 rows are routed; the 200 light rows are skipped.
        assert_eq!(r0 + r1, 3_000);

        // Train with forward order + p=1 vs reversed concatenated chunks + p=4: must be byte-identical.
        let mut buckets_a = Vec::new();
        let mut buckets_b = Vec::new();
        for b in 0..coarse.plan_buckets() {
            let chunks = by_bucket_fwd.get(&b).cloned().unwrap_or_default();
            let pb_a = PlanBucket::from_bytes(
                spec_multi
                    .train_plan_bucket(&coarse, b, chunks.iter().cloned().map(Ok), &worker_p1)
                    .unwrap()
                    .to_bytes(),
            )
            .unwrap();
            let mut rev_concat = Vec::new();
            for c in chunks.iter().rev() {
                rev_concat.extend_from_slice(c);
            }
            let pb_b = spec_multi
                .train_plan_bucket(
                    &coarse,
                    b,
                    std::iter::once(Ok(Bytes::from(rev_concat))),
                    &worker_p4,
                )
                .unwrap();
            assert_eq!(pb_a, pb_b);
            buckets_a.push(pb_a);
            buckets_b.push(pb_b);
        }
        // Duplicate bucket 0 (speculative execution) collapses cleanly in `finish_plan`.
        buckets_b.push(buckets_b[0].clone());
        let plan_a = spec_multi.finish_plan(&coarse, &buckets_a).unwrap();
        let plan_b = spec_multi.finish_plan(&coarse, &buckets_b).unwrap();
        assert_eq!(plan_a.to_bytes(), plan_b.to_bytes());

        // Empty Stage 0b bucket fallback: feeding zero rows to bucket 0 still yields a valid plan.
        let empty_b0 = spec_multi
            .train_plan_bucket(&coarse, 0, std::iter::empty(), &worker_p1)
            .unwrap();
        let mut with_empty_b0 = buckets_a.clone();
        with_empty_b0[0] = empty_b0;
        let fallback_plan = spec_multi.finish_plan(&coarse, &with_empty_b0).unwrap();
        assert_eq!(fallback_plan.scatter_units(), 2);

        // 4. Skewed 50% exact-duplicate + 25% epsilon-near-duplicate (`< 1/127` i8 collapse)
        //    + 25% spread dataset: max shard after Scatter stays tightly bounded (no single-shard
        //    pileup).
        let cfg_skew = IndexConfig::new(16, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(4, 16)
            .unwrap();
        let spec_skew = building_spec(cfg_skew, 4, 11);
        let n_skew = 8_000_u64;
        let mut skew_recs = Vec::with_capacity(n_skew as usize);
        for i in 0..n_skew {
            let vec = if i < n_skew / 2 {
                // 50% exact duplicates (zero vector).
                vec![0.0_f32; 16]
            } else if i < (n_skew * 3) / 4 {
                // 25% near-duplicates within 1e-4 of [100, 0, ...] (collapse to 1 `i8` code).
                let eps = ((i % 97) as f32) * 1e-5;
                let mut v = vec![eps; 16];
                v[0] = 100.0 + eps;
                v
            } else {
                // 25% distinct spread vectors.
                (0..16_u64)
                    .map(|d| (((i.wrapping_mul(1103515245) + d * 12345) % 1000) as f32) - 500.0)
                    .collect()
            };
            skew_recs.push(make_record(i, vec, vec![]));
        }
        let skew_worker = BulkWorkerOptions::new()
            .with_memory_bytes(64 << 20)
            .unwrap()
            .with_parallelism(2)
            .unwrap();
        let skew_coarse = spec_skew
            .plan_coarse(
                skew_recs.iter().step_by(4).cloned().map(Ok),
                Some(3_000_000),
                1,
                BulkBuildOptions::new().with_sample_items(16).unwrap(),
                &skew_worker,
            )
            .unwrap();
        assert!(
            skew_coarse.plan_buckets() >= 2,
            "expected multi-bucket Stage 0b plan, got {}",
            skew_coarse.plan_buckets()
        );
        let mut skew_routed: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
        spec_skew
            .route_plan_sample(&skew_coarse, skew_recs.iter().cloned().map(Ok), |b, row| {
                skew_routed.entry(b).or_default().extend_from_slice(row);
                Ok(())
            })
            .unwrap();
        let mut skew_buckets = Vec::new();
        for b in 0..skew_coarse.plan_buckets() {
            let buf = skew_routed.remove(&b).unwrap_or_default();
            skew_buckets.push(
                spec_skew
                    .train_plan_bucket(
                        &skew_coarse,
                        b,
                        std::iter::once(Ok(Bytes::from(buf))),
                        &skew_worker,
                    )
                    .unwrap(),
            );
        }
        let skew_plan = spec_skew.finish_plan(&skew_coarse, &skew_buckets).unwrap();
        let bound_skew = skew_plan.bind(spec_skew.manifest()).unwrap();
        assert!(
            bound_skew.heavy_trees[0].has_salted_spans(),
            "expected collapsed exact/near-duplicate modes to use salted spans"
        );
        let mut shard_counts = vec![0_u64; bound_skew.total_shards as usize];
        spec_skew
            .scatter_records(&skew_plan, 0, skew_recs.iter().cloned().map(Ok), |s, _| {
                shard_counts[s as usize] += 1;
                Ok(())
            })
            .unwrap();
        let avg = (n_skew as f64) / (bound_skew.total_shards as f64);
        let max_shard = shard_counts.iter().copied().max().unwrap_or(0);
        // Without salting, 50% (4,000 rows) would pile into one shard; with salting, max stays
        // well below 10% of the dataset and close to the mean.
        assert!(
            (max_shard as f64) <= (avg * 4.0).max(200.0) && max_shard < n_skew / 10,
            "skewed max_shard={max_shard}, avg={avg:.1}, total_shards={}",
            bound_skew.total_shards
        );

        // 5. `finish_plan` reuses Stage 0a `i8` super-centers even when `super_centers.len()`
        //    is below `ceil(sqrt(centers.len()))` (as long as `>= ceil(sqrt(centers.len()) / 2)`),
        //    avoiding driver-side `f32` dequantization on slight Stage 0a collapses or `D >= 4096`.
        let cfg_reuse = IndexConfig::new(8, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(2, 4)
            .unwrap();
        let spec_reuse = building_spec(cfg_reuse, 5, 19);
        // 640 Stage 0a rows -> `k1 = min(ceil(sqrt(260))=17, 640/64=10) = 10 >= ceil(17/2) = 9`.
        let reuse_0a: Vec<Record> = (0..640_u64)
            .map(|i| {
                let v: Vec<f32> = (0..8_u64)
                    .map(|d| (((i.wrapping_mul(2654435761) + d * 40503) % 997) as f32) - 498.0)
                    .collect();
                make_record(i, v, vec![])
            })
            .collect();
        let reuse_worker = BulkWorkerOptions::new()
            .with_memory_bytes(64 << 20)
            .unwrap()
            .with_parallelism(2)
            .unwrap();
        let reuse_coarse = spec_reuse
            .plan_coarse(
                reuse_0a.iter().cloned().map(Ok),
                Some(4_260_000), // 260 shards -> `ceil(sqrt(260)) = 17`
                1,
                BulkBuildOptions::new().with_sample_items(16).unwrap(),
                &reuse_worker,
            )
            .unwrap();
        let reuse_k1 = reuse_coarse.plan_buckets();
        assert!(
            (9..17).contains(&reuse_k1),
            "expected Stage 0a k1 in 9..17, got {reuse_k1}"
        );
        let reuse_0b: Vec<Record> = (0..4_000_u64)
            .map(|i| {
                let v: Vec<f32> = (0..8_u64)
                    .map(|d| (((i.wrapping_mul(1103515245) + d * 12345) % 997) as f32) - 498.0)
                    .collect();
                make_record(i, v, vec![])
            })
            .collect();
        let mut reuse_routed: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
        spec_reuse
            .route_plan_sample(&reuse_coarse, reuse_0b.into_iter().map(Ok), |b, row| {
                reuse_routed.entry(b).or_default().extend_from_slice(row);
                Ok(())
            })
            .unwrap();
        let mut reuse_buckets = Vec::new();
        for b in 0..reuse_k1 {
            let buf = reuse_routed.remove(&b).unwrap_or_default();
            reuse_buckets.push(
                spec_reuse
                    .train_plan_bucket(
                        &reuse_coarse,
                        b,
                        std::iter::once(Ok(Bytes::from(buf))),
                        &reuse_worker,
                    )
                    .unwrap(),
            );
        }
        let reuse_plan = spec_reuse
            .finish_plan(&reuse_coarse, &reuse_buckets)
            .unwrap();
        let bound_reuse = reuse_plan.bind(spec_reuse.manifest()).unwrap();
        let h_reuse = &bound_reuse.heavy_trees[0];
        assert!(h_reuse.centers.len() >= SUPER_INDEX_MIN_CENTERS);
        assert_eq!(h_reuse.super_centers.len(), reuse_k1 as usize);
    }

    /// Validates `Send + Sync`, `Debug` redaction, wire corruption / version / kind / foreign
    /// digest / missing / conflicting bucket rejection, and fail-closed sample-row validation
    /// (even on rows evicted/rejected by the bounded reservoir).
    #[test]
    fn coarse_plan_and_plan_bucket_fail_closed_validation_and_redaction() {
        assert_send_sync::<CoarsePlan>();
        assert_send_sync::<PlanBucket>();

        let cfg = IndexConfig::new(4, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(2, 4)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
            .unwrap()
            .with_tree_key_fields(vec![FieldId(0)])
            .unwrap();
        let spec = building_spec(cfg.clone(), 10, 13);
        let foreign_spec = building_spec(cfg, 11, 13);
        let secret_tk = "secret-tenant-never-logged";
        let recs: Vec<Record> = (0..500_u64)
            .map(|i| {
                make_record(
                    i,
                    vec![(i % 29) as f32, (i / 29) as f32, 0.5, 1.0],
                    vec![Value::string(secret_tk).unwrap()],
                )
            })
            .collect();
        let worker = BulkWorkerOptions::new()
            .with_memory_bytes(16 << 20)
            .unwrap();
        let coarse = spec
            .plan_coarse(
                recs.iter().cloned().map(Ok),
                Some(2_000_000),
                1,
                BulkBuildOptions::new().with_sample_items(8).unwrap(),
                &worker,
            )
            .unwrap();
        assert!(coarse.plan_buckets() >= 1);

        // `Debug` redacts Tree Keys and raw vectors.
        assert!(!format!("{coarse:?}").contains(secret_tk));

        // Corrupt checksum, wrong version, wrong frame kind, trailing byte fail closed.
        let raw_coarse = coarse.to_bytes();
        let mut tampered = raw_coarse.to_vec();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 1;
        assert_eq!(
            CoarsePlan::from_bytes(tampered.into()).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        let mut bad_ver = raw_coarse.to_vec();
        bad_ver[8] ^= 0x10;
        assert_eq!(
            CoarsePlan::from_bytes(bad_ver.into()).unwrap_err().kind(),
            ErrorKind::UnsupportedFormat
        );
        assert_eq!(
            PlanBucket::from_bytes(raw_coarse.clone())
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let mut trailing = raw_coarse.to_vec();
        trailing.push(0);
        assert_eq!(
            CoarsePlan::from_bytes(trailing.into()).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // Foreign spec rejects `CoarsePlan`.
        assert_eq!(
            foreign_spec
                .route_plan_sample(&coarse, std::iter::empty(), |_, _| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            foreign_spec
                .train_plan_bucket(&coarse, 0, std::iter::empty(), &worker)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            foreign_spec.finish_plan(&coarse, &[]).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );

        // Out-of-range bucket and missing/conflicting/foreign `PlanBucket`s fail closed.
        assert_eq!(
            spec.train_plan_bucket(&coarse, coarse.plan_buckets(), std::iter::empty(), &worker)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            spec.finish_plan(&coarse, &[]).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );

        let mut b0_rows = Vec::new();
        spec.route_plan_sample(&coarse, recs.iter().cloned().map(Ok), |b, row| {
            if b == 0 {
                b0_rows.extend_from_slice(row);
            }
            Ok(())
        })
        .unwrap();
        let pb0_real = spec
            .train_plan_bucket(
                &coarse,
                0,
                std::iter::once(Ok(Bytes::from(b0_rows.clone()))),
                &worker,
            )
            .unwrap();
        let pb0_alt = spec
            .train_plan_bucket(&coarse, 0, std::iter::empty(), &worker)
            .unwrap();
        assert!(!format!("{pb0_real:?}").contains(secret_tk));
        assert_ne!(pb0_real, pb0_alt);

        // Conflicting bucket 0 -> `Corruption`.
        assert_eq!(
            spec.finish_plan(&coarse, &[pb0_real.clone(), pb0_alt])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Heterogeneous workers with larger `memory_bytes` produce byte-identical `PlanBucket`s,
        // while an undersized worker below the pinned `coarse.memory_bytes()` working set fails
        // cleanly with `LimitExceeded` rather than silently producing conflicting bytes.
        let bigger_worker = BulkWorkerOptions::new()
            .with_memory_bytes(32 << 20)
            .unwrap()
            .with_parallelism(4)
            .unwrap();
        let pb0_bigger = spec
            .train_plan_bucket(
                &coarse,
                0,
                std::iter::once(Ok(Bytes::from(b0_rows.clone()))),
                &bigger_worker,
            )
            .unwrap();
        assert_eq!(pb0_bigger.to_bytes(), pb0_real.to_bytes());
        assert_eq!(
            spec.train_plan_bucket(
                &coarse,
                0,
                std::iter::once(Ok(Bytes::from(b0_rows.clone()))),
                &BulkWorkerOptions::new().with_memory_bytes(4_096).unwrap(),
            )
            .unwrap_err()
            .kind(),
            ErrorKind::LimitExceeded
        );

        // Truncated and NaN/`-0.0` sample rows fail closed as `Corruption`, including rows
        // rejected by a tight pinned reservoir cap.
        let mut truncated = b0_rows.clone();
        truncated.pop();
        assert_eq!(
            spec.train_plan_bucket(
                &coarse,
                0,
                std::iter::once(Ok(Bytes::from(truncated))),
                &worker,
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
        let tight_worker = BulkWorkerOptions::new().with_memory_bytes(4_096).unwrap();
        let tight_coarse = spec
            .plan_coarse(
                recs.iter().take(16).cloned().map(Ok),
                Some(50_000),
                2,
                BulkBuildOptions::new().with_sample_items(16).unwrap(),
                &tight_worker,
            )
            .unwrap();
        assert!(tight_coarse.plan_buckets() >= 1);
        let mut tight_rows = Vec::new();
        spec.route_plan_sample(&tight_coarse, recs.iter().cloned().map(Ok), |b, row| {
            if b == 0 {
                tight_rows.extend_from_slice(row);
            }
            Ok(())
        })
        .unwrap();
        for bad_f32 in [f32::NAN, -0.0_f32] {
            let mut w_enc = Encoder::with_capacity(64);
            w_enc.sized_u32_bytes(b"zzz-bad-row").unwrap();
            w_enc.bytes(&bad_f32.to_le_bytes());
            for _ in 1..4 {
                w_enc.bytes(&1.0_f32.to_le_bytes());
            }
            let mut combined = tight_rows.clone();
            combined.extend_from_slice(w_enc.as_bytes());
            assert_eq!(
                spec.train_plan_bucket(
                    &tight_coarse,
                    0,
                    std::iter::once(Ok(Bytes::from(combined))),
                    &tight_worker,
                )
                .unwrap_err()
                .kind(),
                ErrorKind::Corruption
            );
        }

        // Noncanonical `CoarsePlan` header (`plan_buckets > 0` with zero `target_sample_rows`
        // or zero `sample_threshold`) fails closed as `Corruption`.
        for (target_rows, thresh) in [(0_u64, 1_u128), (10_u64, 0_u128)] {
            let bad_coarse = build_frame(KIND_COARSE_PLAN, |w| {
                w.u64(spec.logical_index_id().get());
                encode_build_options(w, BulkBuildOptions::new());
                w.u64(8 << 20);
                w.u32(1);
                w.u32(1); // plan_buckets > 0
                w.u64(target_rows);
                w.bytes(&thresh.to_be_bytes());
                Ok(())
            })
            .unwrap();
            assert_eq!(
                CoarsePlan::from_bytes(bad_coarse).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }

        // Noncanonical `PlanBucket` (all-1s salted flag or wrong `sub_k`) fails closed.
        let good_center = PackedI8Centers::from_flat_f32(4, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let noncanon_bucket = build_frame(KIND_PLAN_BUCKET, |w| {
            w.bytes(&coarse.digest());
            w.u32(0);
            w.u32(1);
            write_i8_centers(w, &good_center)?;
            w.bool(true); // noncanonical: span == [1] with `has_salted_spans = true`
            w.u32(1);
            Ok(())
        })
        .unwrap();
        let decoded = PlanBucket::from_bytes(noncanon_bucket).unwrap();
        assert_eq!(
            decoded.decode_body(4, 1).err().unwrap().kind(),
            ErrorKind::Corruption
        );
    }
}
