//! Deterministic barrier artifacts of a staged Bulk Build: Build Plan, Scatter Summary,
//! and Shard Map.
//!
//! Each barrier is a pure function of the build identity and its inputs, so every driver
//! (the local `complete` driver or an external engine) derives byte-identical plans. The
//! Shard Map fixes every Build Unit's key ownership in two waves: Wave 0 (`EmitShard`)
//! builds and emits each non-empty Coarse Shard directly into its disjoint bit-partitioned
//! Partition Key slice (`MultiShardHeavy`), self-contained `heavy_tree_id(tree)`
//! (`HeavySingleShard`), or disjoint `Light` `TreeId` slice and contiguous quantile Tree
//! Key interval (`Light`), and Wave 1 (`EmitTreeTop`, `EmitRecords`) emits multi-shard
//! heavy tree tops and Record-ID buckets.
//!
//! Public types decode context-free so engines can route artifacts; Tree Keys stay raw bytes
//! until a job binds a plan or map to its Index Manifest and validates them.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use sha2::{Digest, Sha256};

use crate::api::{BulkBuildOptions, Error, ErrorKind, IndexConfig, PartitionKey, Result, TreeId};
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::search::rabitq::{self, CentroidFormat};
use crate::storage::keys::{MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::IndexManifest;
use crate::storage::values::wire::{Decoder, Encoder};

use super::artifact::{
    BoundCache, KIND_BUILD_PLAN, KIND_SCATTER_SUMMARY, KIND_SHARD_MAP, KIND_SHARD_UPPER,
    build_frame, decode_frame_bytes, validated_frame_body,
};
use super::plan::{
    HeavyTreePlan, LightPool, LightShardBounds, MAX_TOTAL_SHARDS, PackedI8Centers, ShardPlan,
    compute_shard_remap, spans_to_offsets,
};
use super::sharded::{decode_shard_upper, write_shard_upper};

/// Maximum scatter units in one [`BuildPlan`] (bounds `ScatterSummary` `UnitSet` memory).
pub(crate) const MAX_SCATTER_UNITS: u32 = 1_000_000;

/// Partition Key stride reserved for each Coarse Shard inside a multi-shard heavy tree.
///
/// Shard `s` owns `[shard_key_base(s), shard_key_base(s) + SHARD_KEY_STRIDE)` for both
/// its leaves and any shard-local level-2 internal nodes (`16,777,216` keys/shard).
pub(crate) const SHARD_KEY_STRIDE: u64 = 1 << 24;

/// First Partition Key reserved for non-root upper-tree partitions (`level >= 3`, or rare
/// overflow `level >= 2`) emitted by `EmitTreeTop`, strictly above every shard slice.
pub(crate) const TREE_TOP_KEY_BASE: u64 = 2 + (MAX_TOTAL_SHARDS as u64) * SHARD_KEY_STRIDE;

/// First Partition Key owned by Coarse Shard `shard` within a multi-shard heavy tree.
pub(crate) const fn shard_key_base(shard: u32) -> u64 {
    2 + (shard as u64) * SHARD_KEY_STRIDE
}

/// Exclusive `TreeId` stride reserved for each `Light` Coarse Shard (`4,294,967,296` trees/shard).
pub(crate) const LIGHT_TREE_ID_STRIDE: u64 = 1 << 32;

/// Deterministic `TreeId` for heavy tree ordinal `tree` (`0..MAX_TOTAL_SHARDS`), used by
/// both multi-shard heavy trees and remap-collapsed `HeavySingleShard` trees.
///
/// Maps `tree = 0` to `TreeId::INITIAL` (`1`) so single-tree (zero-Tree-Key) heavy builds
/// always use `TreeId::INITIAL`, and keeps all heavy trees in `[1, MAX_TOTAL_SHARDS]`.
pub(crate) fn heavy_tree_id(tree: u32) -> Result<TreeId> {
    if (tree as usize) >= MAX_TOTAL_SHARDS {
        return Err(Error::corruption());
    }
    TreeId::new(u64::from(tree) + 1).map_err(|_| Error::corruption())
}

/// Deterministic `TreeId` for the `local_index`-th tree (in canonical `TreeKey` order)
/// emitted by a `Light` Coarse Shard on a multi-tree index.
///
/// Strictly above `[1, MAX_TOTAL_SHARDS]` and disjoint across shards because every light
/// shard owns a dedicated `2^32`-wide slice `[base(shard), base(shard) + 2^32)`.
pub(crate) fn light_tree_id(shard: u32, local_index: u64) -> Result<TreeId> {
    if (shard as usize) >= MAX_TOTAL_SHARDS {
        return Err(Error::corruption());
    }
    if local_index >= LIGHT_TREE_ID_STRIDE {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    let raw = 1_u64 + (MAX_TOTAL_SHARDS as u64) + ((shard as u64) << 32) + local_index;
    TreeId::new(raw).map_err(|_| Error::corruption())
}

/// Row-count threshold above which a multi-shard heavy tree emits shard-local level-2
/// partitions in Wave 0 (`EmitShard`) and levels `>= 3` plus `ROOT` in Wave 1
/// (`EmitTreeTop`).
///
/// Uses the conservative half-full leaf estimate `max(max_leaf / 2, min_leaf)` times
/// `max_internal`: any tree at or below this threshold is expected to fit under one root
/// partition (2-level), whereas any tree above it requires level-2 internal partitions.
pub(crate) const fn three_level_row_threshold(config: &IndexConfig) -> u64 {
    let half = config.max_leaf_partition_entries() / 2;
    let min_leaf = config.min_leaf_partition_entries();
    let conservative_leaf = if half > min_leaf { half } else { min_leaf };
    let leaf_est = if conservative_leaf > 0 {
        conservative_leaf as u64
    } else {
        1
    };
    (config.max_internal_partition_entries() as u64).saturating_mul(leaf_est)
}

pub(super) fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

// ============================================================================
// Build Plan
// ============================================================================

/// The deterministic plan of one build: `ShardPlan`, scatter unit count, and build options.
///
/// Its digest binds every [`ScatterSummary`], [`ShardMap`], and [`ShardUpper`] derived from
/// it. The header and Record-ID bucket splitters decode context-free so external engines can
/// partition records by ID without binding to a [`BuildSpec`](super::BuildSpec); the
/// `ShardPlan` is decoded and validated once against the owning index's manifest.
#[derive(Clone)]
pub struct BuildPlan {
    bytes: Bytes,
    digest: [u8; 32],
    index_id: u64,
    options: BulkBuildOptions,
    scatter_units: u32,
    id_bounds: Vec<Bytes>,
    shard_offset: usize,
    bound: BoundCache<ShardPlan>,
}

impl BuildPlan {
    /// Encodes a freshly built plan and binds it to `manifest`'s immutable identity.
    pub(crate) fn new(
        manifest: &IndexManifest,
        options: BulkBuildOptions,
        scatter_units: u32,
        shard: ShardPlan,
    ) -> Result<Self> {
        options.validate()?;
        let empty = shard.total_shards == 0;
        if (empty && scatter_units != 0)
            || (!empty && (scatter_units == 0 || scatter_units > MAX_SCATTER_UNITS))
        {
            return Err(Error::invalid_argument());
        }
        let index_id = manifest.logical_index_id().get();
        let mut shard_offset = 0_usize;
        let bytes = build_frame(KIND_BUILD_PLAN, |w| {
            let body_start = w.len();
            w.u64(index_id);
            encode_build_options(w, options);
            w.u32(scatter_units);
            encode_sorted_bounds(w, &shard.id_bounds)?;
            shard_offset = w.len() - body_start;
            encode_shard_plan_body(w, &shard)
        })?;
        let digest = sha256(&bytes);
        let id_bounds = shard.id_bounds.clone();
        Ok(Self {
            bytes,
            digest,
            index_id,
            options,
            scatter_units,
            id_bounds,
            shard_offset,
            bound: BoundCache::primed(manifest, shard),
        })
    }

    /// Decodes a Build Plan produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// `UnsupportedFormat` for another format version; `Corruption` for a bad checksum,
    /// wrong frame kind, or malformed header.
    pub fn from_bytes(bytes: Bytes) -> Result<Self> {
        let body = decode_frame_bytes(&bytes, KIND_BUILD_PLAN)?;
        let body_len = body.len();
        let mut r = Decoder::unbounded(body);
        let index_id = r.u64()?;
        if index_id == 0 {
            return Err(Error::corruption());
        }
        let options = decode_build_options(&mut r)?;
        let scatter_units = r.u32()?;
        if scatter_units > MAX_SCATTER_UNITS {
            return Err(Error::corruption());
        }
        let max_id_bounds = if scatter_units == 0 {
            0
        } else {
            (u32::MAX - 1) as usize
        };
        let id_bounds = decode_sorted_bounds(&mut r, 1, MAX_RECORD_ID_BYTES, max_id_bounds)?;
        let shard_offset = body_len - r.remaining();
        let digest = sha256(&bytes);
        Ok(Self {
            bytes,
            digest,
            index_id,
            options,
            scatter_units,
            id_bounds,
            shard_offset,
            bound: BoundCache::new(),
        })
    }

    /// SHA-256 of the encoded plan; every derived summary, Shard Map, and upper-centroid
    /// token carries this digest.
    #[must_use]
    pub const fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Number of scatter units (`0` for an empty build).
    #[must_use]
    pub const fn scatter_units(&self) -> u32 {
        self.scatter_units
    }

    /// Deterministic construction and refinement options pinned in this plan.
    #[must_use]
    pub const fn options(&self) -> BulkBuildOptions {
        self.options
    }

    /// Number of Record-ID buckets (`0` for an empty build).
    #[must_use]
    pub fn id_buckets(&self) -> u32 {
        if self.scatter_units == 0 {
            0
        } else {
            (self.id_bounds.len() + 1) as u32
        }
    }

    /// Returns the Record-ID bucket ordinal owning `record_id`.
    #[must_use]
    pub fn id_bucket(&self, record_id: &[u8]) -> u32 {
        self.id_bounds
            .partition_point(|bound| bound.as_ref() <= record_id) as u32
    }

    /// Canonical encoded bytes (O(1) reference-counted clone).
    #[must_use]
    pub fn to_bytes(&self) -> Bytes {
        self.bytes.clone()
    }

    /// Resident heap bytes held by this plan's encoded bytes plus its decoded `ShardPlan`.
    #[must_use]
    pub(crate) fn footprint_bytes(&self, shard: &ShardPlan) -> usize {
        self.bytes
            .len()
            .saturating_add(shard.memory_footprint_bytes())
    }

    /// Validates that the plan belongs to `manifest`'s immutable index identity and returns
    /// its decoded `ShardPlan`.
    pub(crate) fn bind(&self, manifest: &IndexManifest) -> Result<Arc<ShardPlan>> {
        self.bound.get_or_try_bind(self.index_id, manifest, || {
            let body = validated_frame_body(&self.bytes);
            let mut r = Decoder::unbounded(body.slice(self.shard_offset..));
            let plan = decode_shard_plan_body(
                &mut r,
                manifest,
                self.scatter_units == 0,
                self.id_bounds.clone(),
            )?;
            r.finish()?;
            Ok(plan)
        })
    }
}

impl fmt::Debug for BuildPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildPlan")
            .field("scatter_units", &self.scatter_units())
            .finish_non_exhaustive()
    }
}

/// Writes length-prefixed canonical `CentroidFormat::I8` centroid codes (`8 + D` bytes each).
pub(super) fn write_i8_centers(w: &mut Encoder, centers: &PackedI8Centers) -> Result<()> {
    w.len_u32(centers.len())?;
    for i in 0..centers.len() {
        centers
            .code_ref(i)
            .as_code_ref()
            .for_each_wire_chunk(|chunk| w.bytes(chunk));
    }
    Ok(())
}

pub(super) fn write_u32s(w: &mut Encoder, values: &[u32]) -> Result<()> {
    w.len_u32(values.len())?;
    for &v in values {
        w.u32(v);
    }
    Ok(())
}

/// Decodes and validates length-prefixed canonical `CentroidFormat::I8` centroid codes
/// directly into a contiguous [`PackedI8Centers`] SoA buffer, enforcing `min_count..=max_count`
/// before reserving.
pub(super) fn read_i8_centers<B: AsRef<[u8]>>(
    r: &mut Decoder<B>,
    dim: usize,
    min_count: usize,
    max_count: usize,
) -> Result<PackedI8Centers> {
    let entry_len = CentroidFormat::I8
        .encoded_len(dim)
        .map_err(|_| Error::corruption())?;
    let count = r.count(entry_len)?;
    if count < min_count || count > max_count {
        return Err(Error::corruption());
    }
    let total_codes = count.checked_mul(dim).ok_or_else(Error::corruption)?;
    let limit = |error| Error::with_source(ErrorKind::LimitExceeded, error);
    let mut scales = Vec::new();
    let mut code_norms = Vec::new();
    let mut codes = Vec::new();
    scales.try_reserve_exact(count).map_err(limit)?;
    code_norms.try_reserve_exact(count).map_err(limit)?;
    codes.try_reserve_exact(total_codes).map_err(limit)?;
    for _ in 0..count {
        let raw = r.take(entry_len)?;
        let (scale, norm) = rabitq::decode_i8_code_into(raw, dim, &mut codes)?;
        scales.push(scale);
        code_norms.push(norm);
    }
    PackedI8Centers::from_validated_parts(dim, scales, code_norms, codes)
}

pub(super) fn read_u32s<B: AsRef<[u8]>>(
    r: &mut Decoder<B>,
    min_len: usize,
    max_len: usize,
) -> Result<Vec<u32>> {
    let n = r.count(4)?;
    if n < min_len || n > max_len {
        return Err(Error::corruption());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    for _ in 0..n {
        out.push(r.u32()?);
    }
    Ok(out)
}

pub(super) fn read_tree_key(r: &mut Decoder<Bytes>, manifest: &IndexManifest) -> Result<TreeKey> {
    let (types, count) = manifest.tree_key_types();
    TreeKey::from_encoded(&types[..count], r.slice_sized_bytes(0, MAX_TREE_KEY_BYTES)?)
        .map_err(|_| Error::corruption())
}

pub(super) fn encode_build_options(w: &mut Encoder, options: BulkBuildOptions) {
    w.u64(options.sample_items as u64);
    w.u8(options.refinement_rounds);
}

pub(super) fn decode_build_options<B: AsRef<[u8]>>(r: &mut Decoder<B>) -> Result<BulkBuildOptions> {
    let sample_items = usize::try_from(r.u64()?).map_err(|_| Error::corruption())?;
    let refinement_rounds = r.u8()?;
    let options = BulkBuildOptions {
        sample_items,
        refinement_rounds,
    };
    options.validate().map_err(|_| Error::corruption())?;
    Ok(options)
}

fn write_u64s(w: &mut Encoder, values: &[u64]) -> Result<()> {
    w.len_u32(values.len())?;
    for &v in values {
        w.u64(v);
    }
    Ok(())
}

fn read_u64s<B: AsRef<[u8]>>(r: &mut Decoder<B>) -> Result<Vec<u64>> {
    let n = r.count(8)?;
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    for _ in 0..n {
        out.push(r.u64()?);
    }
    Ok(out)
}

pub(super) fn encode_sorted_bounds(w: &mut Encoder, bounds: &[Bytes]) -> Result<()> {
    w.len_u32(bounds.len())?;
    for bound in bounds {
        w.sized_u32_bytes(bound)?;
    }
    Ok(())
}

pub(super) fn decode_sorted_bounds(
    r: &mut Decoder<Bytes>,
    min_len: usize,
    max_len: usize,
    max_count: usize,
) -> Result<Vec<Bytes>> {
    let n = r.count(4_usize.saturating_add(min_len))?;
    if n > max_count {
        return Err(Error::corruption());
    }
    let mut bounds: Vec<Bytes> = Vec::new();
    bounds
        .try_reserve_exact(n)
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
    for _ in 0..n {
        let bound = r.slice_sized_bytes(min_len, max_len)?;
        if bounds.last().is_some_and(|prev| *prev >= bound) {
            return Err(Error::corruption());
        }
        bounds.push(bound);
    }
    Ok(bounds)
}

/// Encodes optional salted spans derived from prefix-sum `shard_offsets` (`false` when empty,
/// else `true` followed by each center's positive shard span).
pub(super) fn write_optional_spans(w: &mut Encoder, shard_offsets: &[u32]) {
    if shard_offsets.is_empty() {
        w.bool(false);
    } else {
        w.bool(true);
        for win in shard_offsets.windows(2) {
            w.u32(win[1] - win[0]);
        }
    }
}

/// Decodes optional salted spans for `center_count` centers covering `total_shards`,
/// returning `Some((spans, shard_offsets))` when salted or `None` when every center owns 1 shard.
pub(super) fn read_optional_spans<B: AsRef<[u8]>>(
    r: &mut Decoder<B>,
    center_count: usize,
    total_shards: u32,
) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
    let total_usize = total_shards as usize;
    if r.bool()? {
        if center_count >= total_usize || r.remaining() < center_count.saturating_mul(4) {
            return Err(Error::corruption());
        }
        let mut spans = Vec::new();
        spans
            .try_reserve_exact(center_count)
            .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
        for _ in 0..center_count {
            spans.push(r.u32()?);
        }
        let offsets = spans_to_offsets(&spans, total_shards)?;
        if offsets.is_empty() {
            return Err(Error::corruption());
        }
        Ok(Some((spans, offsets)))
    } else {
        if center_count != total_usize {
            return Err(Error::corruption());
        }
        Ok(None)
    }
}

/// Encodes an optional [`LightPool`] (`bool` presence flag followed by strictly ascending splitters).
pub(super) fn encode_light_pool(w: &mut Encoder, light_pool: Option<&LightPool>) -> Result<()> {
    match light_pool {
        None => {
            w.bool(false);
            Ok(())
        }
        Some(pool) => {
            w.bool(true);
            encode_sorted_bounds(w, pool.splitters())
        }
    }
}

/// Decodes an optional [`LightPool`], verifies disjointness from `heavy_keys`, checks
/// `total_shards` against `MAX_TOTAL_SHARDS` and `empty`, and validates against `manifest`.
pub(super) fn decode_light_pool<'a>(
    r: &mut Decoder<Bytes>,
    manifest: &IndexManifest,
    next_shard: u32,
    empty: bool,
    has_heavy_trees: bool,
    heavy_keys: impl IntoIterator<Item = &'a [u8]>,
) -> Result<(Option<LightPool>, u32)> {
    let light_pool = if r.bool()? {
        let splitters = decode_sorted_bounds(r, 1, MAX_TREE_KEY_BYTES, MAX_TOTAL_SHARDS - 1)?;
        let pool = LightPool::new(next_shard, splitters)?;
        if !pool.is_disjoint_from(heavy_keys) {
            return Err(Error::corruption());
        }
        Some(pool)
    } else {
        None
    };
    let light_shards = light_pool.as_ref().map_or(0, LightPool::shard_count);
    let total_shards = next_shard
        .checked_add(light_shards)
        .ok_or_else(Error::corruption)?;
    if (total_shards as usize) > MAX_TOTAL_SHARDS || empty != (total_shards == 0) {
        return Err(Error::corruption());
    }
    LightPool::validate_for_manifest(light_pool.as_ref(), manifest, has_heavy_trees)?;
    Ok((light_pool, total_shards))
}

/// Encodes one [`HeavyTreePlan`] (reused by both `BuildPlan` and `CoarsePlan`).
pub(super) fn encode_heavy_tree_plan(w: &mut Encoder, h: &HeavyTreePlan) -> Result<()> {
    w.sized_u32_bytes(h.tree_key.as_bytes())?;
    w.u32(h.shard_start);
    w.u32(h.shard_count);
    write_i8_centers(w, &h.centers)?;
    write_optional_spans(w, &h.shard_offsets);
    write_i8_centers(w, &h.super_centers)?;
    w.len_u32(h.super_children.len())?;
    for children in &h.super_children {
        write_u32s(w, children)?;
    }
    Ok(())
}

/// Decodes and validates one [`HeavyTreePlan`] (reused by both `BuildPlan` and `CoarsePlan`).
pub(super) fn decode_heavy_tree_plan(
    r: &mut Decoder<Bytes>,
    manifest: &IndexManifest,
    expected_shard_start: u32,
) -> Result<HeavyTreePlan> {
    let dim = manifest.config().dimension();
    let limit = |error| Error::with_source(ErrorKind::LimitExceeded, error);
    let tree_key = read_tree_key(r, manifest)?;
    let (shard_start, shard_count) = (r.u32()?, r.u32()?);
    let next_end = expected_shard_start
        .checked_add(shard_count)
        .ok_or_else(Error::corruption)?;
    if shard_start != expected_shard_start
        || shard_count == 0
        || (next_end as usize) > MAX_TOTAL_SHARDS
    {
        return Err(Error::corruption());
    }
    let centers = read_i8_centers(r, dim, 1, shard_count as usize)?;
    let center_count = centers.len();
    let shard_offsets =
        read_optional_spans(r, center_count, shard_count)?.map_or_else(Vec::new, |(_, off)| off);
    let super_centers = read_i8_centers(r, dim, 0, center_count)?;
    // Each non-empty `super_children` list occupies at least `4 + 4 = 8` wire bytes.
    let m = r.count(8)?;
    if m != super_centers.len() {
        return Err(Error::corruption());
    }
    let mut super_children = Vec::new();
    super_children.try_reserve_exact(m).map_err(limit)?;
    let center_count_u32 = center_count as u32;
    for _ in 0..m {
        let children = read_u32s(r, 1, center_count)?;
        if children.iter().any(|&c| c >= center_count_u32)
            || children.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(Error::corruption());
        }
        super_children.push(children);
    }
    Ok(HeavyTreePlan {
        tree_key,
        shard_start,
        shard_count,
        centers,
        shard_offsets,
        super_centers,
        super_children,
    })
}

fn encode_shard_plan_body(w: &mut Encoder, plan: &ShardPlan) -> Result<()> {
    w.len_u32(plan.heavy_trees.len())?;
    for h in &plan.heavy_trees {
        encode_heavy_tree_plan(w, h)?;
    }
    encode_light_pool(w, plan.light_pool.as_ref())
}

pub(super) fn decode_heavy_trees_and_light_pool<T>(
    r: &mut Decoder<Bytes>,
    manifest: &IndexManifest,
    empty: bool,
    min_tree_bytes: usize,
    mut decode_one: impl FnMut(&mut Decoder<Bytes>, usize, u32) -> Result<T>,
    tree_key_of: impl Fn(&T) -> &[u8],
    shard_count_of: impl Fn(&T) -> u32,
) -> Result<(Vec<T>, Option<LightPool>, u32)> {
    let n = r.count(min_tree_bytes)?;
    if n > MAX_TOTAL_SHARDS {
        return Err(Error::corruption());
    }
    let limit = |error| Error::with_source(ErrorKind::LimitExceeded, error);
    let mut heavy_trees: Vec<T> = Vec::new();
    heavy_trees.try_reserve_exact(n).map_err(limit)?;
    let mut next_shard = 0_u32;
    for tree_idx in 0..n {
        let tree = decode_one(r, tree_idx, next_shard)?;
        if heavy_trees
            .last()
            .is_some_and(|prev| tree_key_of(prev) >= tree_key_of(&tree))
        {
            return Err(Error::corruption());
        }
        next_shard = next_shard
            .checked_add(shard_count_of(&tree))
            .ok_or_else(Error::corruption)?;
        heavy_trees.push(tree);
    }
    let (light_pool, total_shards) = decode_light_pool(
        r,
        manifest,
        next_shard,
        empty,
        !heavy_trees.is_empty(),
        heavy_trees.iter().map(tree_key_of),
    )?;
    Ok((heavy_trees, light_pool, total_shards))
}

fn decode_shard_plan_body(
    r: &mut Decoder<Bytes>,
    manifest: &IndexManifest,
    empty: bool,
    id_bounds: Vec<Bytes>,
) -> Result<ShardPlan> {
    let dim = manifest.config().dimension();
    let entry_len = CentroidFormat::I8
        .encoded_len(dim)
        .map_err(|_| Error::corruption())?;
    // Minimum wire bytes for one HeavyTreePlan with `shard_count >= 1`:
    // 4 (tree_key len) + 4 (shard_start) + 4 (shard_count) + 4 (centers len)
    // + entry_len (1 center) + 1 (has_salted_spans) + 4 (super_centers len) + 4 (super_children len).
    let min_heavy_bytes = 25_usize.saturating_add(entry_len);
    let (heavy_trees, light_pool, total_shards) = decode_heavy_trees_and_light_pool(
        r,
        manifest,
        empty,
        min_heavy_bytes,
        |r, _, next_shard| decode_heavy_tree_plan(r, manifest, next_shard),
        |h| h.tree_key.as_bytes(),
        |h| h.shard_count,
    )?;
    Ok(ShardPlan {
        id_bounds,
        heavy_trees,
        light_pool,
        total_shards,
    })
}

// ============================================================================
// Scatter Summary
// ============================================================================

const UNIT_SET_TAG_RANGES: u8 = 0;
const UNIT_SET_TAG_BITSET: u8 = 1;

/// Canonical hybrid membership set over `0..len` used to reject double counting and detect gaps.
///
/// Wire encoding is byte-optimal and canonical via a 1-byte tag after `len: u32`:
/// - `0 = Ranges`: sorted, non-overlapping, non-adjacent half-open `[start, end)` runs
///   iff `runs.len() < ceil(len / 64)` (`17` bytes for a single split or contiguous merge).
/// - `1 = Bitset`: `ceil(len / 64)` 64-bit words iff `runs.len() >= ceil(len / 64)`
///   (strict `<= 125 KiB` ceiling at `MAX_SCATTER_UNITS = 1_000_000`, even on adversarial
///   interleaved merges).
#[derive(Clone, Debug, Eq, PartialEq)]
struct UnitSet {
    len: u32,
    repr: UnitSetRepr,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum UnitSetRepr {
    /// Sorted, non-overlapping, non-adjacent half-open `[start, end)` runs.
    Ranges(Vec<(u32, u32)>),
    /// Dense `ceil(len / 64)`-word bitset.
    Bitset(Vec<u64>),
}

impl UnitSet {
    fn empty(len: u32) -> Self {
        Self {
            len,
            repr: UnitSetRepr::Ranges(Vec::new()),
        }
    }

    fn singleton(len: u32, unit: u32) -> Result<Self> {
        if unit >= len {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            len,
            repr: UnitSetRepr::Ranges(vec![(unit, unit + 1)]),
        })
    }

    const fn word_count(len: u32) -> usize {
        (len as usize).div_ceil(64)
    }

    /// Returns whether every unit in `0..self.len` is present.
    fn is_complete(&self) -> bool {
        match &self.repr {
            UnitSetRepr::Ranges(runs) => runs.as_slice() == [(0, self.len)],
            UnitSetRepr::Bitset(words) => {
                let full_words = (self.len / 64) as usize;
                let rem_bits = self.len % 64;
                words[..full_words].iter().all(|&w| w == u64::MAX)
                    && (rem_bits == 0 || words[full_words] == (1_u64 << rem_bits) - 1)
            }
        }
    }

    /// Unions `other`, rejecting any overlap (an input counted twice).
    fn merge_disjoint(&mut self, other: &Self) -> Result<()> {
        if self.len != other.len {
            return Err(Error::invalid_argument());
        }
        let words_cap = Self::word_count(self.len);
        match (&mut self.repr, &other.repr) {
            (UnitSetRepr::Ranges(a), UnitSetRepr::Ranges(b)) => {
                let merged = merge_disjoint_runs(a, b)?;
                if merged.len() >= words_cap {
                    let mut words = vec![0_u64; words_cap];
                    merge_runs_into_words(&mut words, &merged)?;
                    self.repr = UnitSetRepr::Bitset(words);
                } else {
                    *a = merged;
                }
            }
            (UnitSetRepr::Bitset(a), UnitSetRepr::Bitset(b)) => {
                for (wa, &wb) in a.iter_mut().zip(b) {
                    if *wa & wb != 0 {
                        return Err(Error::invalid_argument());
                    }
                    *wa |= wb;
                }
            }
            (UnitSetRepr::Bitset(a), UnitSetRepr::Ranges(b)) => {
                merge_runs_into_words(a, b)?;
            }
            (UnitSetRepr::Ranges(a), UnitSetRepr::Bitset(b)) => {
                let mut words = b.clone();
                merge_runs_into_words(&mut words, a)?;
                self.repr = UnitSetRepr::Bitset(words);
            }
        }
        Ok(())
    }

    /// Encodes this non-empty set in canonical hybrid form (`Ranges` iff
    /// `runs < ceil(len / 64)`, else `Bitset`).
    fn encode(&self, w: &mut Encoder) -> Result<()> {
        let word_count = Self::word_count(self.len);
        w.u32(self.len);
        match &self.repr {
            UnitSetRepr::Ranges(runs) => {
                if runs.len() < word_count {
                    w.u8(UNIT_SET_TAG_RANGES);
                    w.len_u32(runs.len())?;
                    for &(start, end) in runs {
                        w.u32(start);
                        w.u32(end);
                    }
                } else {
                    let mut words = vec![0_u64; word_count];
                    merge_runs_into_words(&mut words, runs)?;
                    w.u8(UNIT_SET_TAG_BITSET);
                    for word in words {
                        w.u64(word);
                    }
                }
            }
            UnitSetRepr::Bitset(words) => {
                let run_count = count_bitset_runs(words);
                if run_count < word_count as u64 {
                    let runs = words_to_runs(words, self.len);
                    w.u8(UNIT_SET_TAG_RANGES);
                    w.len_u32(runs.len())?;
                    for (start, end) in runs {
                        w.u32(start);
                        w.u32(end);
                    }
                } else {
                    w.u8(UNIT_SET_TAG_BITSET);
                    for &word in words {
                        w.u64(word);
                    }
                }
            }
        }
        Ok(())
    }

    /// Validates an encoded non-empty canonical hybrid `UnitSet` without allocating,
    /// invoking `on_run` or `on_word` for each decoded element, and returns `(len, tag)`.
    fn visit_encoded(
        r: &mut Decoder<&[u8]>,
        mut on_run: impl FnMut(usize, u32, u32) -> Result<()>,
        mut on_word: impl FnMut(usize, u64) -> Result<()>,
    ) -> Result<(u32, u8)> {
        let len = r.u32()?;
        if len == 0 || len > MAX_SCATTER_UNITS {
            return Err(Error::corruption());
        }
        let word_count = Self::word_count(len);
        let tag = r.u8()?;
        match tag {
            UNIT_SET_TAG_RANGES => {
                let count = r.count(8)?;
                if count == 0 || count >= word_count {
                    return Err(Error::corruption());
                }
                let mut prev_end: Option<u32> = None;
                for _ in 0..count {
                    let start = r.u32()?;
                    let end = r.u32()?;
                    if start >= end || end > len || prev_end.is_some_and(|pe| pe >= start) {
                        return Err(Error::corruption());
                    }
                    on_run(count, start, end)?;
                    prev_end = Some(end);
                }
            }
            UNIT_SET_TAG_BITSET => {
                if word_count.saturating_mul(8) > r.remaining() {
                    return Err(Error::corruption());
                }
                let mut prev_msb = 0_u64;
                let mut runs = 0_u64;
                let mut last = 0_u64;
                for _ in 0..word_count {
                    last = r.u64()?;
                    let run_starts = last & !((last << 1) | prev_msb);
                    runs += u64::from(run_starts.count_ones());
                    prev_msb = last >> 63;
                    on_word(word_count, last)?;
                }
                if runs == 0
                    || (len % 64 != 0 && last >> (len % 64) != 0)
                    || runs < word_count as u64
                {
                    return Err(Error::corruption());
                }
            }
            _ => return Err(Error::corruption()),
        }
        Ok((len, tag))
    }

    fn decode(r: &mut Decoder<&[u8]>) -> Result<Self> {
        let mut runs = Vec::new();
        let mut words = Vec::new();
        let (len, tag) = Self::visit_encoded(
            r,
            |count, start, end| {
                if runs.is_empty() {
                    runs.try_reserve_exact(count)
                        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
                }
                runs.push((start, end));
                Ok(())
            },
            |word_count, word| {
                if words.is_empty() {
                    words
                        .try_reserve_exact(word_count)
                        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
                }
                words.push(word);
                Ok(())
            },
        )?;
        let repr = if tag == UNIT_SET_TAG_RANGES {
            UnitSetRepr::Ranges(runs)
        } else {
            UnitSetRepr::Bitset(words)
        };
        Ok(Self { len, repr })
    }

    /// Validates an encoded non-empty canonical hybrid `UnitSet` in O(1) memory.
    fn validate_encoded(r: &mut Decoder<&[u8]>) -> Result<()> {
        Self::visit_encoded(r, |_, _, _| Ok(()), |_, _| Ok(())).map(|_| ())
    }
}

/// Merges two sorted, non-overlapping, non-adjacent half-open run lists, coalescing
/// adjacent runs and rejecting any overlap with `InvalidArgument`.
fn merge_disjoint_runs(a: &[(u32, u32)], b: &[(u32, u32)]) -> Result<Vec<(u32, u32)>> {
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < a.len() || j < b.len() {
        let next = match (a.get(i), b.get(j)) {
            (Some(&ra), Some(&rb)) => {
                if ra.0 <= rb.0 {
                    i += 1;
                    ra
                } else {
                    j += 1;
                    rb
                }
            }
            (Some(&ra), None) => {
                i += 1;
                ra
            }
            (None, Some(&rb)) => {
                j += 1;
                rb
            }
            (None, None) => break,
        };
        if let Some(last) = out.last_mut() {
            if next.0 < last.1 {
                return Err(Error::invalid_argument());
            }
            if next.0 == last.1 {
                last.1 = next.1;
                continue;
            }
        }
        out.push(next);
    }
    Ok(out)
}

/// Sets all half-open `[start, end)` ranges into `words`, rejecting any already-set bit
/// with `InvalidArgument`.
fn merge_runs_into_words(words: &mut [u64], runs: &[(u32, u32)]) -> Result<()> {
    for &(start, end) in runs {
        let mut cur = start as usize;
        let end = end as usize;
        while cur < end {
            let wi = cur / 64;
            let bit = cur % 64;
            let take = (64 - bit).min(end - cur);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1_u64 << take) - 1) << bit
            };
            if words[wi] & mask != 0 {
                return Err(Error::invalid_argument());
            }
            words[wi] |= mask;
            cur += take;
        }
    }
    Ok(())
}

/// Counts maximal contiguous runs of `1`-bits across `words` in O(words) time and O(1) RAM.
fn count_bitset_runs(words: &[u64]) -> u64 {
    let mut prev_msb = 0_u64;
    let mut runs = 0_u64;
    for &word in words {
        let run_starts = word & !((word << 1) | prev_msb);
        runs += u64::from(run_starts.count_ones());
        prev_msb = word >> 63;
    }
    runs
}

/// Extracts maximal contiguous half-open `[start, end)` runs of `1`-bits from `words`.
fn words_to_runs(words: &[u64], len: u32) -> Vec<(u32, u32)> {
    let mut runs = Vec::new();
    let mut cur_start: Option<u32> = None;
    for (wi, &word) in words.iter().enumerate() {
        let base = (wi as u32) * 64;
        let mut w = word;
        let mut bit = 0_u32;
        while bit < 64 {
            if let Some(start) = cur_start {
                let ones = (!w).trailing_zeros().min(64 - bit);
                bit += ones;
                if bit < 64 {
                    runs.push((start, base + bit));
                    cur_start = None;
                    w >>= ones;
                }
            } else {
                let zeros = w.trailing_zeros().min(64 - bit);
                bit += zeros;
                if bit < 64 {
                    cur_start = Some(base + bit);
                    w >>= zeros;
                }
            }
        }
    }
    if let Some(start) = cur_start {
        runs.push((start, ((words.len() as u32) * 64).min(len)));
    }
    runs
}

/// Parses and validates one sparsely encoded `(len, nonzero, (index, count)*)` list in O(1)
/// memory, invoking `on_len(state, len)` once and `on_entry(state, i, c)` for each strictly
/// ascending non-zero `(index, count)` pair.
fn visit_sparse_counts<S>(
    r: &mut Decoder<&[u8]>,
    state: &mut S,
    on_len: impl FnOnce(&mut S, usize) -> Result<()>,
    mut on_entry: impl FnMut(&mut S, u32, u64) -> Result<()>,
) -> Result<()> {
    let len = r.u32()? as usize;
    on_len(state, len)?;
    let nonzero = r.count(12)?;
    if nonzero > len {
        return Err(Error::corruption());
    }
    let mut prev: Option<u32> = None;
    for _ in 0..nonzero {
        let (i, c) = (r.u32()?, r.u64()?);
        if prev.is_some_and(|p| p >= i) || (i as usize) >= len || c == 0 {
            return Err(Error::corruption());
        }
        on_entry(state, i, c)?;
        prev = Some(i);
    }
    Ok(())
}

/// Validates one sparsely encoded `(len, nonzero, (index, count)*)` list in O(1) memory,
/// returning the checked sum of its nonzero counts.
fn validate_sparse_counts(r: &mut Decoder<&[u8]>, max_len: usize) -> Result<u64> {
    let mut total = 0_u64;
    visit_sparse_counts(
        r,
        &mut total,
        |_, len| {
            if len == 0 || len > max_len {
                return Err(Error::corruption());
            }
            Ok(())
        },
        |total, _, c| {
            *total = total.checked_add(c).ok_or_else(Error::corruption)?;
            Ok(())
        },
    )?;
    Ok(total)
}

/// Opaque, mergeable per-shard row and per-bucket Record-ID summary emitted by
/// [`BuildSpec::scatter_records`](super::BuildSpec::scatter_records) and reduced by
/// [`BuildSpec::merge_summaries`](super::BuildSpec::merge_summaries) and
/// [`BuildSpec::shard_map`](super::BuildSpec::shard_map).
#[derive(Clone, Eq, PartialEq)]
pub struct ScatterSummary {
    bytes: Bytes,
    plan: [u8; 32],
}

impl ScatterSummary {
    /// Decodes a summary produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// `UnsupportedFormat` for another format version; `Corruption` for a bad checksum,
    /// wrong frame kind, or malformed summary payload.
    pub fn from_bytes(bytes: Bytes) -> Result<Self> {
        let body = decode_frame_bytes(&bytes, KIND_SCATTER_SUMMARY)?;
        let mut r = Decoder::unbounded(body.as_ref());
        let plan = r.array::<32>()?;
        UnitSet::validate_encoded(&mut r)?;
        let row_sum = validate_sparse_counts(&mut r, MAX_TOTAL_SHARDS)?;
        let id_sum = validate_sparse_counts(&mut r, u32::MAX as usize)?;
        if row_sum != id_sum {
            return Err(Error::corruption());
        }
        r.finish()?;
        Ok(Self { bytes, plan })
    }

    /// Canonical encoded bytes (O(1) reference-counted clone).
    #[must_use]
    pub fn to_bytes(&self) -> Bytes {
        self.bytes.clone()
    }

    pub(crate) const fn plan(&self) -> [u8; 32] {
        self.plan
    }

    fn payload(&self) -> Result<Bytes> {
        let body = validated_frame_body(&self.bytes);
        if body.len() < 32 {
            return Err(Error::corruption());
        }
        Ok(body.slice(32..))
    }
}

impl fmt::Debug for ScatterSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScatterSummary")
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

/// Decoded per-shard row and per-bucket ID counts of a disjoint set of scatter units.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ScatterSummaryData {
    units: UnitSet,
    pub shard_rows: Vec<u64>,
    pub bucket_ids: Vec<u64>,
}

impl ScatterSummaryData {
    /// The counts of one scatter unit.
    pub(crate) fn new(
        plan: &BuildPlan,
        shard: &ShardPlan,
        unit: u32,
        shard_rows: Vec<u64>,
        bucket_ids: Vec<u64>,
    ) -> Result<Self> {
        if shard_rows.len() != shard.total_shards as usize
            || bucket_ids.len() != shard.id_bucket_count() as usize
        {
            return Err(Error::corruption());
        }
        let units = UnitSet::singleton(plan.scatter_units(), unit)?;
        Ok(Self {
            units,
            shard_rows,
            bucket_ids,
        })
    }

    /// Merges [`ScatterSummary`] parts in one pass, keeping one copy of byte-identical
    /// (speculative) duplicates and rejecting any scatter unit counted twice otherwise.
    pub(crate) fn merge_all(plan: &BuildPlan, parts: &[ScatterSummary]) -> Result<Self> {
        let mut unique: Vec<&ScatterSummary> = parts.iter().collect();
        unique.sort_unstable_by(|a, b| a.bytes.cmp(&b.bytes));
        unique.dedup_by(|a, b| a.bytes == b.bytes);
        let mut acc = None;
        for part in unique {
            if part.plan() != plan.digest() {
                return Err(Error::invalid_argument());
            }
            let payload = part.payload()?;
            let mut r = Decoder::unbounded(payload.as_ref());
            Self::merge_encoded(&mut acc, plan, &mut r)?;
            r.finish()?;
        }
        acc.ok_or_else(Error::invalid_argument)
    }

    /// Encodes the summary frame bound to `plan`.
    pub(crate) fn into_summary(self, plan: &BuildPlan) -> Result<ScatterSummary> {
        let digest = plan.digest();
        let bytes = build_frame(KIND_SCATTER_SUMMARY, |w| {
            w.bytes(&digest);
            self.encode(w)
        })?;
        Ok(ScatterSummary {
            bytes,
            plan: digest,
        })
    }

    /// Encodes the counts sparsely: `len, nonzero, (index, count)*` per list.
    fn encode(&self, w: &mut Encoder) -> Result<()> {
        self.units.encode(w)?;
        for counts in [&self.shard_rows, &self.bucket_ids] {
            w.len_u32(counts.len())?;
            w.len_u32(counts.iter().filter(|&&c| c > 0).count())?;
            for (i, &c) in counts.iter().enumerate().filter(|&(_, &c)| c > 0) {
                w.u32(i as u32);
                w.u64(c);
            }
        }
        Ok(())
    }

    /// Adds one encoded summary into `acc` (initialized by the first part) without
    /// materializing it densely, rejecting a scatter unit counted twice.
    fn merge_encoded(
        acc: &mut Option<Self>,
        plan: &BuildPlan,
        r: &mut Decoder<&[u8]>,
    ) -> Result<()> {
        let units = UnitSet::decode(r)?;
        if units.len != plan.scatter_units() {
            return Err(Error::corruption());
        }
        let fresh = acc.is_none();
        let acc = acc.get_or_insert_with(|| Self {
            units: UnitSet::empty(units.len),
            shard_rows: Vec::new(),
            bucket_ids: Vec::new(),
        });
        acc.units.merge_disjoint(&units)?;
        let expected_buckets = plan.id_buckets() as usize;
        for (list_idx, list) in [&mut acc.shard_rows, &mut acc.bucket_ids]
            .into_iter()
            .enumerate()
        {
            visit_sparse_counts(
                r,
                list,
                |list, len| {
                    let valid_len = if list_idx == 0 {
                        (1..=MAX_TOTAL_SHARDS).contains(&len)
                    } else {
                        len == expected_buckets && len >= 1
                    };
                    if !valid_len {
                        return Err(Error::corruption());
                    }
                    if fresh {
                        *list = vec![0; len];
                    } else if len != list.len() {
                        return Err(Error::invalid_argument());
                    }
                    Ok(())
                },
                |list, i, c| {
                    let slot = list.get_mut(i as usize).ok_or_else(Error::corruption)?;
                    *slot = slot.checked_add(c).ok_or_else(Error::corruption)?;
                    Ok(())
                },
            )?;
        }
        Ok(())
    }

    /// Requires every scatter unit of `plan` to be counted and the row and Record-ID
    /// totals to agree without overflow.
    pub(crate) fn check_complete(&self, plan: &BuildPlan) -> Result<()> {
        let total = |counts: &[u64]| {
            counts
                .iter()
                .try_fold(0_u64, |acc, &count| acc.checked_add(count))
        };
        let Some(total_rows) = total(&self.shard_rows) else {
            return Err(Error::corruption());
        };
        let Some(total_ids) = total(&self.bucket_ids) else {
            return Err(Error::corruption());
        };
        if self.units.len != plan.scatter_units()
            || !self.units.is_complete()
            || total_rows != total_ids
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }
}

// ============================================================================
// Shard Upper
// ============================================================================

/// Upper-level child `(PartitionKey, TrainedCentroid)` pairs emitted by one Wave 0
/// multi-shard heavy `EmitShard` unit and consumed by Wave 1 `EmitTreeTop`.
///
/// Route to the consuming Wave 1 unit with [`ShardMap::tree_top_unit`].
#[derive(Clone, Eq, PartialEq)]
pub struct ShardUpper {
    bytes: Bytes,
    plan: [u8; 32],
    tree: u32,
    shard: u32,
}

impl ShardUpper {
    pub(crate) fn new(
        plan: [u8; 32],
        tree: u32,
        shard: u32,
        dim: usize,
        entries: &[(PartitionKey, TrainedCentroid)],
    ) -> Result<Self> {
        let bytes = build_frame(KIND_SHARD_UPPER, |w| {
            w.bytes(&plan);
            w.u32(tree);
            w.u32(shard);
            write_shard_upper(w, dim, entries)
        })?;
        Ok(Self {
            bytes,
            plan,
            tree,
            shard,
        })
    }

    /// Decodes a [`ShardUpper`] produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// `UnsupportedFormat` for another format version; `Corruption` for a bad checksum,
    /// wrong frame kind, or truncated header.
    pub fn from_bytes(bytes: Bytes) -> Result<Self> {
        let body = decode_frame_bytes(&bytes, KIND_SHARD_UPPER)?;
        let mut r = Decoder::unbounded(body.as_ref());
        let plan = r.array::<32>()?;
        let tree = r.u32()?;
        let shard = r.u32()?;
        // Every upper payload starts with at least its `u32` entry count.
        if r.remaining() < 4 {
            return Err(Error::corruption());
        }
        Ok(Self {
            bytes,
            plan,
            tree,
            shard,
        })
    }

    /// Heavy tree ordinal in the Shard Map.
    #[must_use]
    pub const fn tree(&self) -> u32 {
        self.tree
    }

    /// Destination Coarse Shard that produced these upper centroids.
    #[must_use]
    pub const fn shard(&self) -> u32 {
        self.shard
    }

    /// Canonical encoded bytes (O(1) reference-counted clone).
    #[must_use]
    pub fn to_bytes(&self) -> Bytes {
        self.bytes.clone()
    }

    pub(crate) const fn plan(&self) -> [u8; 32] {
        self.plan
    }

    pub(crate) fn decode_entries(
        &self,
        dim: usize,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        let body = validated_frame_body(&self.bytes);
        let header = 32 + 4 + 4;
        if body.len() < header {
            return Err(Error::corruption());
        }
        decode_shard_upper(&body[header..], dim)
    }
}

impl fmt::Debug for ShardUpper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShardUpper")
            .field("tree", &self.tree)
            .field("shard", &self.shard)
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

// ============================================================================
// Build Units & Shard Map
// ============================================================================

/// Kind of one Build Unit (see the Bulk Build design).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum UnitKind {
    /// Builds and emits one destination Coarse Shard's partitions in Wave 0, outputting
    /// `ShardLocations` per Record-ID bucket and `ShardUpper` for multi-shard heavy trees.
    EmitShard {
        /// Destination Coarse Shard.
        shard: u32,
    },
    /// Emits `TreeManifest`, `ROOT`, and upper internal levels of one multi-shard heavy tree
    /// in Wave 1 from its `ShardUpper` artifacts.
    EmitTreeTop {
        /// Heavy tree index in the Shard Map.
        tree: u32,
    },
    /// Emits `VectorRecord`, `OpaquePayload`, and `RecordLocation` of one Record-ID bucket
    /// in Wave 1 from `ShardLocations` and the bucket's sorted record stream.
    EmitRecords {
        /// Record-ID bucket.
        bucket: u32,
    },
}

/// One Build Unit: its dense ID, dependency wave, and kind.
///
/// A unit may run once every lower-wave unit producing one of its inputs has returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnitSpec {
    /// Dense unit ID.
    pub id: u32,
    /// Dependency wave (`0..=1`).
    pub wave: u8,
    /// Unit kind.
    pub kind: UnitKind,
}

/// Descriptor of one heavy tree in a [`ShardMap`].
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct HeavyTreeEntry {
    /// Encoded Tree Key bytes (validated once against `IndexManifest` by `ShardMap::bind`).
    pub tree_key: Bytes,
    /// First Coarse Shard allocated to this heavy tree.
    pub shard_start: u32,
    /// Number of Coarse Shards allocated to this heavy tree.
    pub shard_count: u32,
    /// Whether surviving shards emit shard-local level-2 nodes in Wave 0.
    pub three_level: bool,
    /// Destination shards with `shard_rows[s] > 0`, sorted ascending (derived, not encoded).
    pub active_shards: Vec<u32>,
}

impl fmt::Debug for HeavyTreeEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeavyTreeEntry")
            .field("tree_key", &"[REDACTED]")
            .field("shard_start", &self.shard_start)
            .field("shard_count", &self.shard_count)
            .field("three_level", &self.three_level)
            .field("active_shards", &self.active_shards)
            .finish()
    }
}

/// Emission role of one non-empty destination shard in Wave 0 (`EmitShard`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ShardRole {
    /// Light shard: owns contiguous light Tree Keys `[lo, hi) \ heavy_trees` and emits
    /// complete trees including `TreeManifest` and `TreeReverse`.
    Light,
    /// Heavy tree collapsed by remapping into one surviving shard: owns solely
    /// `heavy_trees[tree].tree_key` and emits one complete tree under `heavy_tree_id(tree)`.
    HeavySingleShard { tree: u32 },
    /// Multi-shard heavy tree: emits leaves (plus shard-local level-2 nodes when
    /// `three_level`) under `heavy_tree_id(tree)` and outputs `ShardUpper` for `EmitTreeTop`.
    MultiShardHeavy { tree: u32, three_level: bool },
}

/// Deterministic shard remapping and two-wave Build Unit schedule.
///
/// Cheap to clone: the decoded map is shared.
#[derive(Clone)]
pub struct ShardMap(Arc<ShardMapData>);

impl ShardMap {
    /// Decodes a Shard Map produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// `UnsupportedFormat` for another format version; `Corruption` for a bad checksum,
    /// wrong frame kind, or malformed or inconsistent bytes.
    pub fn from_bytes(bytes: Bytes) -> Result<Self> {
        ShardMapData::from_bytes(bytes).map(|d| Self(Arc::new(d)))
    }

    /// Canonical encoded bytes (O(1) reference-counted clone).
    #[must_use]
    pub fn to_bytes(&self) -> Bytes {
        self.0.bytes.clone()
    }

    /// SHA-256 of the encoded map; claiming an epoch binds it.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.0.digest
    }

    /// Total planned Vector Records across all shards and Record-ID buckets.
    #[must_use]
    pub fn total_rows(&self) -> u64 {
        self.0.total_rows
    }

    /// Every Build Unit in ID order.
    #[must_use]
    pub fn units(&self) -> &[UnitSpec] {
        &self.0.units
    }

    /// Returns the destination Coarse Shard that `source_shard` (emitted by
    /// [`BuildSpec::scatter_records`](super::BuildSpec::scatter_records)) remaps to,
    /// or `None` if out of range.
    #[must_use]
    pub fn remap_shard(&self, source_shard: u32) -> Option<u32> {
        self.0.remap.get(source_shard as usize).copied()
    }

    /// Returns the Wave 0 `EmitShard` Build Unit ID consuming plain rows emitted for
    /// `source_shard`, or `None` if empty or out of range.
    #[must_use]
    pub fn shard_unit(&self, source_shard: u32) -> Option<u32> {
        let dst = self.remap_shard(source_shard)?;
        self.unit_for_shard(dst)
    }

    /// Returns the Wave 1 `EmitTreeTop` Build Unit ID consuming [`ShardUpper`] outputs
    /// for heavy `tree`, or `None` if that tree is single-shard or out of range.
    #[must_use]
    pub fn tree_top_unit(&self, tree: u32) -> Option<u32> {
        UnitIndex::lookup(&self.0.index.emit_tree_top, tree)
    }

    /// Returns the Wave 1 `EmitRecords` Build Unit ID consuming plain location rows for
    /// Record-ID `bucket`, or `None` if empty or out of range.
    #[must_use]
    pub fn records_unit(&self, bucket: u32) -> Option<u32> {
        UnitIndex::lookup(&self.0.index.emit_records, bucket)
    }

    /// Number of Record-ID buckets (`0` for an empty build).
    #[must_use]
    pub fn id_buckets(&self) -> u32 {
        self.0.bucket_ids.len() as u32
    }

    /// Returns the Record-ID bucket ordinal owning `record_id`.
    #[must_use]
    pub fn id_bucket(&self, record_id: &[u8]) -> u32 {
        self.0
            .id_bounds
            .partition_point(|bound| bound.as_ref() <= record_id) as u32
    }

    pub(crate) fn options(&self) -> BulkBuildOptions {
        self.0.options
    }

    pub(crate) fn unit(&self, id: u32) -> Result<UnitSpec> {
        self.0
            .units
            .get(id as usize)
            .copied()
            .ok_or_else(Error::invalid_argument)
    }

    /// The `EmitShard` unit of destination `shard`, if it is non-empty.
    pub(crate) fn unit_for_shard(&self, shard: u32) -> Option<u32> {
        UnitIndex::lookup(&self.0.index.emit_shard, shard)
    }

    pub(crate) fn plan_digest(&self) -> [u8; 32] {
        self.0.plan
    }

    pub(crate) fn shard_rows(&self) -> &[u64] {
        &self.0.shard_rows
    }

    pub(crate) fn bucket_ids(&self) -> &[u64] {
        &self.0.bucket_ids
    }

    pub(crate) fn id_bounds(&self) -> &[Bytes] {
        &self.0.id_bounds
    }

    pub(crate) fn remap(&self) -> &[u32] {
        &self.0.remap
    }

    pub(crate) fn shard_role(&self, shard: u32) -> Result<ShardRole> {
        self.0
            .shard_roles
            .get(shard as usize)
            .copied()
            .ok_or_else(Error::corruption)
    }

    pub(crate) fn heavy_tree(&self, tree: u32) -> Result<&HeavyTreeEntry> {
        self.0
            .heavy_trees
            .get(tree as usize)
            .ok_or_else(Error::corruption)
    }

    /// Returns the half-open `[lo, hi)` Tree Key byte bounds owned by light shard `shard`
    /// (`None` means unbounded on that side).
    pub(crate) fn light_shard_bounds(&self, shard: u32) -> Result<LightShardBounds<'_>> {
        self.0
            .light_pool
            .as_ref()
            .ok_or_else(Error::corruption)?
            .bounds_for_shard(shard)
    }

    /// Returns the sorted subslice of heavy trees whose keys fall inside `bounds`.
    pub(crate) fn heavy_trees_in_bounds(&self, bounds: LightShardBounds<'_>) -> &[HeavyTreeEntry] {
        let start = bounds.lo.map_or(0, |lo| {
            self.0
                .heavy_trees
                .partition_point(|h| h.tree_key.as_ref() < lo)
        });
        let end = bounds.hi.map_or(self.0.heavy_trees.len(), |hi| {
            self.0
                .heavy_trees
                .partition_point(|h| h.tree_key.as_ref() < hi)
        });
        &self.0.heavy_trees[start..end.max(start)]
    }

    /// Conservative resident heap footprint of this Shard Map for `ConcurrencyLimits` budgeting.
    #[must_use]
    pub(crate) fn memory_footprint_bytes(&self) -> usize {
        let d = &self.0;
        // Key/splitter buffers slice zero-copy from `d.bytes`, so count the encoded frame
        // once plus a conservative per-entry allowance for decoded tables and unit indices.
        let slots = d
            .remap
            .len()
            .saturating_add(d.bucket_ids.len())
            .saturating_add(d.units.len());
        d.bytes.len().saturating_add(slots.saturating_mul(64))
    }

    /// Requires the map to belong to `manifest`'s immutable index identity and validates every
    /// heavy Tree Key and light Tree Key splitter against it once.
    pub(crate) fn bind(&self, manifest: &IndexManifest) -> Result<Arc<Vec<TreeKey>>> {
        let data = &self.0;
        data.bound.get_or_try_bind(data.index_id, manifest, || {
            LightPool::validate_for_manifest(
                data.light_pool.as_ref(),
                manifest,
                !data.heavy_trees.is_empty(),
            )?;
            let (types, count) = manifest.tree_key_types();
            let mut keys = Vec::with_capacity(data.heavy_trees.len());
            for h in &data.heavy_trees {
                keys.push(
                    TreeKey::from_encoded(&types[..count], h.tree_key.clone())
                        .map_err(|_| Error::corruption())?,
                );
            }
            Ok(keys)
        })
    }
}

impl fmt::Debug for ShardMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShardMap")
            .field("shards", &self.0.remap.len())
            .field("units", &self.0.units.len())
            .finish_non_exhaustive()
    }
}

/// Dense lookup tables from artifact ordinals to consuming Build Unit IDs (`u32::MAX` = absent).
struct UnitIndex {
    emit_shard: Vec<u32>,
    emit_tree_top: Vec<u32>,
    emit_records: Vec<u32>,
}

impl UnitIndex {
    fn new(shards: usize, heavy_trees: usize, buckets: usize) -> Self {
        Self {
            emit_shard: vec![u32::MAX; shards],
            emit_tree_top: vec![u32::MAX; heavy_trees],
            emit_records: vec![u32::MAX; buckets],
        }
    }

    fn lookup(table: &[u32], idx: u32) -> Option<u32> {
        table
            .get(idx as usize)
            .copied()
            .filter(|&id| id != u32::MAX)
    }
}

/// Decoded content of a [`ShardMap`].
pub(crate) struct ShardMapData {
    bytes: Bytes,
    plan: [u8; 32],
    digest: [u8; 32],
    /// Logical Index the map belongs to; claims and units of another job reject it.
    index_id: u64,
    /// Deterministic construction and refinement options pinned for every Build Unit.
    options: BulkBuildOptions,
    /// Strict ascending Record ID splitters defining `id_bounds.len() + 1` buckets.
    id_bounds: Vec<Bytes>,
    /// Heavy trees sorted by `tree_key` bytes; index `h` is the `tree: u32` unit/artifact ID.
    heavy_trees: Vec<HeavyTreeEntry>,
    /// Optional contiguous light-tree shard pool following all heavy-tree shards.
    light_pool: Option<LightPool>,
    /// Remapping from scatter shard to destination shard.
    remap: Vec<u32>,
    /// Expected rows per destination shard.
    shard_rows: Vec<u64>,
    /// Expected Record IDs per bucket.
    bucket_ids: Vec<u64>,
    /// Total planned rows (equal to total planned Record IDs across all buckets).
    total_rows: u64,
    /// Per-shard emission role derived from `heavy_trees` and `shard_rows`.
    shard_roles: Vec<ShardRole>,
    units: Vec<UnitSpec>,
    index: UnitIndex,
    bound: BoundCache<Vec<TreeKey>>,
}

impl ShardMapData {
    /// Deterministically remaps underfull heavy-tree shards and fixes the two-wave Build
    /// Unit schedule from complete scatter counts.
    pub(crate) fn build(
        plan: &BuildPlan,
        shard: &ShardPlan,
        manifest: &IndexManifest,
        kernel: &VectorKernel,
        rows_by_source: &[u64],
        bucket_ids: Vec<u64>,
    ) -> Result<ShardMap> {
        if rows_by_source.len() != shard.total_shards as usize
            || bucket_ids.len() != shard.id_bucket_count() as usize
        {
            return Err(Error::corruption());
        }
        let total_rows = rows_by_source
            .iter()
            .try_fold(0_u64, |acc, &n| acc.checked_add(n))
            .ok_or_else(Error::corruption)?;
        let total_ids = bucket_ids
            .iter()
            .try_fold(0_u64, |acc, &n| acc.checked_add(n))
            .ok_or_else(Error::corruption)?;
        if total_rows != total_ids {
            return Err(Error::corruption());
        }
        // A filtered scatter over a non-empty plan may yield zero actual rows; normalize it
        // to the canonical empty Shard Map (`units = 0`, `total_rows = 0`).
        let bytes = if total_rows == 0 {
            let plan_digest = plan.digest();
            build_frame(KIND_SHARD_MAP, |w| {
                w.bytes(&plan_digest);
                encode_shard_map(w, plan.index_id, plan.options, &[], &[], &[], &[], &[], &[])
            })?
        } else {
            let config = manifest.config();
            let threshold = three_level_row_threshold(config);
            let remap = compute_shard_remap(
                kernel,
                shard,
                rows_by_source,
                u64::from(config.min_leaf_partition_entries()),
                u64::from(config.max_leaf_partition_entries()),
                u64::from(config.min_internal_partition_entries()),
                threshold,
            );
            let mut shard_rows = vec![0_u64; remap.len()];
            for (src, &dst) in remap.iter().enumerate() {
                let rows = &mut shard_rows[dst as usize];
                *rows = rows
                    .checked_add(rows_by_source[src])
                    .ok_or_else(Error::corruption)?;
            }
            let mut heavy_trees = Vec::with_capacity(shard.heavy_trees.len());
            for h in &shard.heavy_trees {
                let start = h.shard_start as usize;
                let end = start + h.shard_count as usize;
                let tree_total = shard_rows[start..end]
                    .iter()
                    .try_fold(0_u64, |acc, &n| acc.checked_add(n))
                    .ok_or_else(Error::corruption)?;
                heavy_trees.push(HeavyTreeEntry {
                    tree_key: h.tree_key.to_bytes(),
                    shard_start: h.shard_start,
                    shard_count: h.shard_count,
                    three_level: tree_total > threshold,
                    active_shards: Vec::new(),
                });
            }
            let light_splitters = shard
                .light_pool
                .as_ref()
                .map_or(&[][..], LightPool::splitters);
            let plan_digest = plan.digest();
            build_frame(KIND_SHARD_MAP, |w| {
                w.bytes(&plan_digest);
                encode_shard_map(
                    w,
                    plan.index_id,
                    plan.options,
                    &shard.id_bounds,
                    &heavy_trees,
                    light_splitters,
                    &remap,
                    &shard_rows,
                    &bucket_ids,
                )
            })?
        };
        // Decode from the compact `ShardMap` frame (validating row/ID totals and remap
        // invariants) and bind immediately so all key/splitter slices share `bytes`
        // zero-copy and never pin `BuildPlan` or duplicate key buffers.
        let shard_map = ShardMap(Arc::new(Self::from_bytes(bytes)?));
        shard_map.bind(manifest)?;
        Ok(shard_map)
    }

    fn from_bytes(bytes: Bytes) -> Result<Self> {
        let body = decode_frame_bytes(&bytes, KIND_SHARD_MAP)?;
        let mut r = Decoder::unbounded(body);
        let plan = r.array::<32>()?;
        let index_id = r.u64()?;
        if index_id == 0 {
            return Err(Error::corruption());
        }
        let options = decode_build_options(&mut r)?;
        let id_bounds =
            decode_sorted_bounds(&mut r, 1, MAX_RECORD_ID_BYTES, (u32::MAX - 1) as usize)?;
        let n = r.count(13)?;
        if n > MAX_TOTAL_SHARDS {
            return Err(Error::corruption());
        }
        let mut heavy_trees: Vec<HeavyTreeEntry> = Vec::new();
        heavy_trees
            .try_reserve_exact(n)
            .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
        let mut heavy_end = 0_u32;
        for _ in 0..n {
            let tree_key = r.slice_sized_bytes(0, MAX_TREE_KEY_BYTES)?;
            let shard_start = r.u32()?;
            let shard_count = r.u32()?;
            let three_level = r.bool()?;
            if shard_count == 0
                || shard_start != heavy_end
                || heavy_trees
                    .last()
                    .is_some_and(|prev| prev.tree_key >= tree_key)
            {
                return Err(Error::corruption());
            }
            heavy_end = shard_start
                .checked_add(shard_count)
                .ok_or_else(Error::corruption)?;
            heavy_trees.push(HeavyTreeEntry {
                tree_key,
                shard_start,
                shard_count,
                three_level,
                active_shards: Vec::new(),
            });
        }
        let light_splitters =
            decode_sorted_bounds(&mut r, 1, MAX_TREE_KEY_BYTES, MAX_TOTAL_SHARDS - 1)?;
        let remap = read_u32s(&mut r, 0, MAX_TOTAL_SHARDS)?;
        if remap.len() > MAX_TOTAL_SHARDS || (heavy_end as usize) > remap.len() {
            return Err(Error::corruption());
        }
        let light_shard_count = (remap.len() as u32) - heavy_end;
        let light_pool = if light_shard_count == 0 {
            if !light_splitters.is_empty() {
                return Err(Error::corruption());
            }
            None
        } else {
            if light_splitters.len() + 1 != light_shard_count as usize {
                return Err(Error::corruption());
            }
            let pool = LightPool::new(heavy_end, light_splitters)?;
            if !pool.is_disjoint_from(heavy_trees.iter().map(|h| h.tree_key.as_ref())) {
                return Err(Error::corruption());
            }
            Some(pool)
        };
        let shard_rows = read_u64s(&mut r)?;
        let bucket_ids = read_u64s(&mut r)?;
        r.finish()?;
        if remap.len() != shard_rows.len()
            || (remap.is_empty() && (!id_bounds.is_empty() || !bucket_ids.is_empty()))
            || (!remap.is_empty() && bucket_ids.len() != id_bounds.len() + 1)
        {
            return Err(Error::corruption());
        }
        let total_rows = shard_rows
            .iter()
            .try_fold(0_u64, |acc, &n| acc.checked_add(n))
            .ok_or_else(Error::corruption)?;
        let total_ids = bucket_ids
            .iter()
            .try_fold(0_u64, |acc, &n| acc.checked_add(n))
            .ok_or_else(Error::corruption)?;
        if total_rows != total_ids || remap.is_empty() != (total_rows == 0) {
            return Err(Error::corruption());
        }
        // Validate shard remap stays within each heavy tree, redirects only empty sources into
        // non-empty destinations (which also implies idempotence), and leaves light shards fixed.
        for h in &heavy_trees {
            let range = h.shard_start..h.shard_start + h.shard_count;
            for s in range.clone() {
                let dst = remap[s as usize];
                if !range.contains(&dst)
                    || (dst != s && (shard_rows[s as usize] != 0 || shard_rows[dst as usize] == 0))
                {
                    return Err(Error::corruption());
                }
            }
        }
        for s in heavy_end..remap.len() as u32 {
            if remap[s as usize] != s {
                return Err(Error::corruption());
            }
        }

        let mut shard_roles = vec![ShardRole::Light; remap.len()];
        let mut units = Vec::new();
        let mut index = UnitIndex::new(shard_rows.len(), heavy_trees.len(), bucket_ids.len());
        let push = |units: &mut Vec<UnitSpec>, wave: u8, kind: UnitKind| -> Result<u32> {
            let id =
                u32::try_from(units.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            if id == u32::MAX {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            units.push(UnitSpec { id, wave, kind });
            Ok(id)
        };
        for (tree_idx, h) in heavy_trees.iter_mut().enumerate() {
            let tree = tree_idx as u32;
            let active: Vec<u32> = (h.shard_start..h.shard_start + h.shard_count)
                .filter(|&s| shard_rows[s as usize] > 0)
                .collect();
            let role = if active.len() > 1 {
                ShardRole::MultiShardHeavy {
                    tree,
                    three_level: h.three_level,
                }
            } else {
                ShardRole::HeavySingleShard { tree }
            };
            for s in h.shard_start..h.shard_start + h.shard_count {
                shard_roles[s as usize] = role;
            }
            h.active_shards = active;
        }
        // Wave 0: EmitShard for every non-empty destination shard.
        for (shard, &rows) in shard_rows.iter().enumerate() {
            if rows > 0 {
                let id = push(
                    &mut units,
                    0,
                    UnitKind::EmitShard {
                        shard: shard as u32,
                    },
                )?;
                index.emit_shard[shard] = id;
            }
        }
        // Wave 1: EmitTreeTop for every multi-shard heavy tree, and EmitRecords per non-empty bucket.
        for (tree_idx, h) in heavy_trees.iter().enumerate() {
            if h.active_shards.len() > 1 {
                let id = push(
                    &mut units,
                    1,
                    UnitKind::EmitTreeTop {
                        tree: tree_idx as u32,
                    },
                )?;
                index.emit_tree_top[tree_idx] = id;
            }
        }
        for (bucket, &n) in bucket_ids.iter().enumerate() {
            if n > 0 {
                let id = push(
                    &mut units,
                    1,
                    UnitKind::EmitRecords {
                        bucket: bucket as u32,
                    },
                )?;
                index.emit_records[bucket] = id;
            }
        }
        Ok(Self {
            digest: sha256(&bytes),
            bytes,
            plan,
            index_id,
            options,
            id_bounds,
            heavy_trees,
            light_pool,
            remap,
            shard_rows,
            bucket_ids,
            total_rows,
            shard_roles,
            units,
            index,
            bound: BoundCache::new(),
        })
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "encodes all canonical ShardMap payload fields in one pass"
)]
fn encode_shard_map(
    w: &mut Encoder,
    index_id: u64,
    options: BulkBuildOptions,
    id_bounds: &[Bytes],
    heavy_trees: &[HeavyTreeEntry],
    light_tree_key_bounds: &[Bytes],
    remap: &[u32],
    shard_rows: &[u64],
    bucket_ids: &[u64],
) -> Result<()> {
    w.u64(index_id);
    encode_build_options(w, options);
    encode_sorted_bounds(w, id_bounds)?;
    w.len_u32(heavy_trees.len())?;
    for h in heavy_trees {
        w.sized_u32_bytes(&h.tree_key)?;
        w.u32(h.shard_start);
        w.u32(h.shard_count);
        w.bool(h.three_level);
    }
    encode_sorted_bounds(w, light_tree_key_bounds)?;
    write_u32s(w, remap)?;
    write_u64s(w, shard_rows)?;
    write_u64s(w, bucket_ids)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summaries_reject_inputs_counted_twice_and_detect_gaps() {
        let mut a = UnitSet::singleton(70, 3).unwrap();
        let b = UnitSet::singleton(70, 69).unwrap();
        a.merge_disjoint(&b).unwrap();
        assert_eq!(
            a.merge_disjoint(&b).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert!(!a.is_complete());
        assert_eq!(
            UnitSet::singleton(70, 70).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );

        let mut w = Encoder::raw();
        a.encode(&mut w).unwrap();
        let mut bytes = w.into_bytes();
        assert_eq!(UnitSet::decode(&mut Decoder::unbounded(&bytes)).unwrap(), a);
        // Bits beyond `len` in a Bitset-encoded `UnitSet` are noncanonical.
        let last = bytes.len() - 1;
        bytes[last - 7] |= 0x80;
        assert_eq!(
            UnitSet::decode(&mut Decoder::unbounded(&bytes))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // `ScatterSummary::from_bytes` rejects zero-bit and row/ID-mismatched summaries
        // and accepts plans with more than `MAX_TOTAL_SHARDS` (65,536) Record-ID buckets.
        let forged_zero_bits = build_frame(KIND_SCATTER_SUMMARY, |w| {
            w.bytes(&[7; 32]);
            w.u32(2);
            w.u8(UNIT_SET_TAG_BITSET);
            w.u64(0);
            w.u32(1);
            w.u32(1);
            w.u32(0);
            w.u64(5);
            w.u32(1);
            w.u32(1);
            w.u32(0);
            w.u64(5);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            ScatterSummary::from_bytes(forged_zero_bits)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        let u0 = UnitSet::singleton(2, 0).unwrap();
        let forged_mismatch = build_frame(KIND_SCATTER_SUMMARY, |w| {
            w.bytes(&[7; 32]);
            u0.encode(w)?;
            w.u32(1);
            w.u32(1);
            w.u32(0);
            w.u64(5);
            w.u32(1);
            w.u32(1);
            w.u32(0);
            w.u64(4);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            ScatterSummary::from_bytes(forged_mismatch)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // High-bucket-count (> 65,536) summary round-trips and merges cleanly against a matching plan.
        let large_buckets = MAX_TOTAL_SHARDS + 100;
        let id_bounds: Vec<Bytes> = (1..large_buckets)
            .map(|i| Bytes::copy_from_slice(&(i as u32).to_be_bytes()))
            .collect();
        let cfg = IndexConfig::new(2, crate::api::Metric::L2).unwrap();
        let manifest = crate::storage::test_support::test_manifest(1, cfg, [2; 32]);
        let shard_plan = ShardPlan {
            id_bounds,
            light_pool: Some(LightPool::new(0, Vec::new()).unwrap()),
            total_shards: 1,
            ..ShardPlan::default()
        };
        let plan = BuildPlan::new(&manifest, BulkBuildOptions::new(), 2, shard_plan).unwrap();
        let mut s0_buckets = vec![0_u64; large_buckets];
        s0_buckets[0] = 3;
        s0_buckets[large_buckets - 1] = 2;
        let s0 = ScatterSummaryData {
            units: u0,
            shard_rows: vec![5],
            bucket_ids: s0_buckets,
        }
        .into_summary(&plan)
        .unwrap();
        let s0_back = ScatterSummary::from_bytes(s0.to_bytes()).unwrap();
        let u1 = UnitSet::singleton(2, 1).unwrap();
        let mut s1_buckets = vec![0_u64; large_buckets];
        s1_buckets[large_buckets - 1] = 4;
        let s1 = ScatterSummaryData {
            units: u1,
            shard_rows: vec![4],
            bucket_ids: s1_buckets,
        }
        .into_summary(&plan)
        .unwrap();
        let merged = ScatterSummaryData::merge_all(&plan, &[s0_back, s1]).unwrap();
        merged.check_complete(&plan).unwrap();
        assert_eq!(merged.shard_rows, vec![9]);
        assert_eq!(merged.bucket_ids.len(), large_buckets);
        assert_eq!(merged.bucket_ids[0], 3);
        assert_eq!(merged.bucket_ids[large_buckets - 1], 6);
    }

    #[test]
    fn shard_map_validates_light_tree_key_bounds_and_splits_roles() {
        use crate::api::{DataType, FieldId, FieldSchema, Metric, Value};
        use crate::storage::test_support::test_manifest;

        let multi_manifest = test_manifest(
            1,
            IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
                .unwrap()
                .with_tree_key_fields(vec![FieldId(0)])
                .unwrap(),
            [9; 32],
        );
        let zero_manifest = test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [9; 32]);
        let enc_tk = |s: &str| {
            TreeKey::encode(&[DataType::String], &[Value::string(s).unwrap()])
                .unwrap()
                .to_bytes()
        };
        let (heavy_a, heavy_b, split_1, split_2) = (
            enc_tk("secret-b"),
            enc_tk("secret-m"),
            enc_tk("secret-f"),
            enc_tk("secret-r"),
        );
        let heavy_trees = vec![
            HeavyTreeEntry {
                tree_key: heavy_a,
                shard_start: 0,
                shard_count: 2,
                three_level: false,
                active_shards: Vec::new(),
            },
            HeavyTreeEntry {
                tree_key: heavy_b.clone(),
                shard_start: 2,
                shard_count: 2,
                three_level: false,
                active_shards: Vec::new(),
            },
        ];
        // Heavy tree 0 collapses to 1 active shard (`HeavySingleShard`); heavy tree 1 keeps 2
        // (`MultiShardHeavy`); shards 4..7 are 3 contiguous `Light` shards.
        let encode_map_with_buckets = |heavy: &[HeavyTreeEntry],
                                       bounds: &[Bytes],
                                       remap: &[u32],
                                       rows: &[u64],
                                       buckets: &[u64]| {
            let bytes = build_frame(KIND_SHARD_MAP, |w| {
                w.bytes(&[1; 32]);
                encode_shard_map(
                    w,
                    1,
                    BulkBuildOptions::new(),
                    &[],
                    heavy,
                    bounds,
                    remap,
                    rows,
                    buckets,
                )
            })?;
            ShardMap::from_bytes(bytes)
        };
        let encode_map =
            |heavy: &[HeavyTreeEntry], bounds: &[Bytes], remap: &[u32], rows: &[u64]| {
                encode_map_with_buckets(heavy, bounds, remap, rows, &[rows.iter().sum()])
            };
        let remap = [0, 0, 2, 3, 4, 5, 6];
        let rows = [10, 0, 20, 20, 5, 5, 5];

        let map = encode_map(
            &heavy_trees,
            &[split_1.clone(), split_2.clone()],
            &remap,
            &rows,
        )
        .unwrap();
        map.bind(&multi_manifest).unwrap();
        // `Debug` on internal Tree-Key containers must redact raw Tree Key bytes.
        let dbg = format!(
            "{:?} {:?} {:?}",
            map.heavy_tree(0).unwrap(),
            map.light_shard_bounds(5).unwrap(),
            map.0.light_pool,
        );
        assert!(
            !dbg.contains("secret-"),
            "Debug leaked raw Tree Key bytes: {dbg}"
        );
        assert_eq!(
            map.shard_role(0).unwrap(),
            ShardRole::HeavySingleShard { tree: 0 }
        );
        assert_eq!(
            map.shard_role(2).unwrap(),
            ShardRole::MultiShardHeavy {
                tree: 1,
                three_level: false,
            }
        );
        assert_eq!(map.shard_role(4).unwrap(), ShardRole::Light);
        assert_eq!(
            map.light_shard_bounds(4).unwrap(),
            LightShardBounds {
                lo: None,
                hi: Some(split_1.as_ref()),
            }
        );
        assert_eq!(
            map.light_shard_bounds(5).unwrap(),
            LightShardBounds {
                lo: Some(split_1.as_ref()),
                hi: Some(split_2.as_ref()),
            }
        );
        assert_eq!(
            map.light_shard_bounds(6).unwrap(),
            LightShardBounds {
                lo: Some(split_2.as_ref()),
                hi: None,
            }
        );
        assert_eq!(
            map.heavy_trees_in_bounds(map.light_shard_bounds(5).unwrap())
                .iter()
                .map(|h| &h.tree_key)
                .collect::<Vec<_>>(),
            vec![&heavy_b]
        );
        assert!(
            map.heavy_trees_in_bounds(map.light_shard_bounds(6).unwrap())
                .is_empty()
        );
        assert_eq!(
            map.light_shard_bounds(0).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // Wrong bound count, heavy-key collision, and remap / total-count corruption fail decode.
        for bad_bounds in [vec![split_1.clone()], vec![split_1.clone(), heavy_b]] {
            assert_eq!(
                encode_map(&heavy_trees, &bad_bounds, &remap, &rows)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Corruption
            );
        }
        let good_bounds = [split_1, split_2.clone()];
        assert_eq!(
            encode_map_with_buckets(&heavy_trees, &good_bounds, &remap, &rows, &[1])
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            encode_map(&heavy_trees, &good_bounds, &[0, 1, 2, 3, 4, 5, 6], &[0; 7])
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            encode_map(
                &heavy_trees,
                &good_bounds,
                &[1, 1, 2, 3, 4, 5, 6],
                &[0, 0, 20, 20, 5, 5, 5],
            )
            .err()
            .unwrap()
            .kind(),
            ErrorKind::Corruption
        );

        // Schema validation and manifest binding reject invalid splitters or another manifest.
        let bad_encoding = encode_map(
            &heavy_trees,
            &[Bytes::from_static(b"not-terminated"), split_2],
            &remap,
            &rows,
        )
        .unwrap();
        assert_eq!(
            bad_encoding.bind(&multi_manifest).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            map.bind(&zero_manifest).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn build_plan_bind_rejects_corrupt_light_pool_and_empty_mismatch() {
        use crate::api::{DataType, FieldId, FieldSchema, Metric, Value};
        use crate::storage::test_support::test_manifest;

        let multi_manifest = test_manifest(
            1,
            IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
                .unwrap()
                .with_tree_key_fields(vec![FieldId(0)])
                .unwrap(),
            [9; 32],
        );
        let zero_manifest = test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [9; 32]);
        let raw_plan = |manifest: &IndexManifest, shard: &ShardPlan| {
            let bytes = build_frame(KIND_BUILD_PLAN, |w| {
                w.u64(manifest.logical_index_id().get());
                encode_build_options(w, BulkBuildOptions::new());
                w.u32(1);
                encode_sorted_bounds(w, &shard.id_bounds)?;
                encode_shard_plan_body(w, shard)
            })
            .unwrap();
            BuildPlan::from_bytes(bytes).unwrap()
        };
        let heavy_2d = |tree_key| HeavyTreePlan {
            tree_key,
            shard_start: 0,
            shard_count: 2,
            centers: PackedI8Centers::from_flat_f32(2, &[0.0, 0.0, 1.0, 0.0]).unwrap(),
            shard_offsets: Vec::new(),
            super_centers: PackedI8Centers::empty(2),
            super_children: Vec::new(),
        };
        let heavy_key =
            TreeKey::encode(&[DataType::String], &[Value::string("a").unwrap()]).unwrap();

        // Missing multi-tree light pool, splitter colliding with heavy key, and empty shard count.
        for bad_shard in [
            ShardPlan {
                heavy_trees: vec![heavy_2d(heavy_key.clone())],
                total_shards: 2,
                ..ShardPlan::default()
            },
            ShardPlan {
                heavy_trees: vec![heavy_2d(heavy_key.clone())],
                light_pool: Some(LightPool::new(2, vec![heavy_key.to_bytes()]).unwrap()),
                total_shards: 4,
                ..ShardPlan::default()
            },
            ShardPlan::default(),
        ] {
            assert_eq!(
                raw_plan(&multi_manifest, &bad_shard)
                    .bind(&multi_manifest)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Corruption
            );
        }

        // Zero-Tree-Key plan rejects heavy + light pool combination, and bound plan rejects a
        // different manifest sharing the same `LogicalIndexId`.
        let zero_mixed = ShardPlan {
            heavy_trees: vec![heavy_2d(TreeKey::encode(&[], &[]).unwrap())],
            light_pool: Some(LightPool::new(2, Vec::new()).unwrap()),
            total_shards: 3,
            ..ShardPlan::default()
        };
        assert_eq!(
            raw_plan(&zero_manifest, &zero_mixed)
                .bind(&zero_manifest)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Corruption
        );
        let valid_plan = BuildPlan::new(
            &zero_manifest,
            BulkBuildOptions::new(),
            1,
            ShardPlan {
                light_pool: Some(LightPool::new(0, Vec::new()).unwrap()),
                total_shards: 1,
                ..ShardPlan::default()
            },
        )
        .unwrap();
        assert_eq!(
            valid_plan.bind(&multi_manifest).err().unwrap().kind(),
            ErrorKind::InvalidArgument
        );

        // `ShardUpper` round-trips, exposes `(tree, shard)`, and rejects tampering/wrong kind.
        let entries = vec![(
            PartitionKey::new(2).unwrap(),
            TrainedCentroid::new(vec![1.0, 0.0], 0.25).unwrap(),
        )];
        let upper = ShardUpper::new([5; 32], 3, 7, 2, &entries).unwrap();
        let back = ShardUpper::from_bytes(upper.to_bytes()).unwrap();
        assert_eq!(back, upper);
        assert_eq!((back.tree(), back.shard()), (3, 7));
        assert_eq!(back.decode_entries(2).unwrap(), entries);
        assert_eq!(
            ShardMap::from_bytes(upper.to_bytes()).err().unwrap().kind(),
            ErrorKind::Corruption
        );
        let mut bad_upper = upper.to_bytes().to_vec();
        let mid = bad_upper.len() / 2;
        bad_upper[mid] ^= 1;
        assert_eq!(
            ShardUpper::from_bytes(bad_upper.into()).unwrap_err().kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn build_plan_i8_centers_compact_wire_and_fail_closed_validation() {
        use crate::api::Metric;
        use crate::storage::test_support::test_manifest;

        let dim = 768_usize;
        let k = 64_usize;
        let manifest = test_manifest(1, IndexConfig::new(dim, Metric::Cosine).unwrap(), [11; 32]);
        let flat: Vec<f32> = (0..k * dim)
            .map(|i| (((i * 17) % 101) as f32 - 50.0) / 50.0)
            .collect();
        let centers = PackedI8Centers::from_flat_f32(dim, &flat).unwrap();
        let super_centers = PackedI8Centers::from_flat_f32(dim, &flat[..2 * dim]).unwrap();
        let shard = ShardPlan {
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: k as u32,
                centers,
                shard_offsets: Vec::new(),
                super_centers,
                super_children: vec![(0..32_u32).collect(), (32..64_u32).collect()],
            }],
            total_shards: k as u32,
            ..ShardPlan::default()
        };
        let plan = BuildPlan::new(&manifest, BulkBuildOptions::new(), 1, shard).unwrap();
        let wire_bytes = plan.to_bytes().len();
        let f32_center_bytes = (k + 2) * dim * 4;
        assert!(
            wire_bytes * 3 < f32_center_bytes,
            "expected ~4x smaller i8 plan: wire={wire_bytes} vs f32={f32_center_bytes}"
        );

        // Fresh decode round-trips and validates identically.
        let decoded = BuildPlan::from_bytes(plan.to_bytes())
            .unwrap()
            .bind(&manifest)
            .unwrap();
        assert_eq!(decoded.heavy_trees.len(), 1);
        assert_eq!(decoded.heavy_trees[0].centers.len(), k);
        assert_eq!(decoded.heavy_trees[0].super_centers.len(), 2);

        // Reject unsorted, duplicate, or empty `super_children` lists as `Corruption`.
        for bad_children in [
            vec![vec![1, 0], vec![2]],
            vec![vec![0, 0], vec![2]],
            vec![vec![], vec![0]],
        ] {
            let bad_shard = ShardPlan {
                heavy_trees: vec![HeavyTreePlan {
                    tree_key: TreeKey::encode(&[], &[]).unwrap(),
                    shard_start: 0,
                    shard_count: 3,
                    centers: PackedI8Centers::from_flat_f32(dim, &flat[..3 * dim]).unwrap(),
                    shard_offsets: Vec::new(),
                    super_centers: PackedI8Centers::from_flat_f32(dim, &flat[..2 * dim]).unwrap(),
                    super_children: bad_children,
                }],
                total_shards: 3,
                ..ShardPlan::default()
            };
            let bytes = build_frame(KIND_BUILD_PLAN, |w| {
                w.u64(manifest.logical_index_id().get());
                encode_build_options(w, BulkBuildOptions::new());
                w.u32(1);
                encode_sorted_bounds(w, &bad_shard.id_bounds)?;
                encode_shard_plan_body(w, &bad_shard)
            })
            .unwrap();
            assert_eq!(
                BuildPlan::from_bytes(bytes)
                    .unwrap()
                    .bind(&manifest)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Corruption
            );
        }

        // Reject corrupt `i8` center bytes (-128 code, norm mismatch, noncanonical scale)
        // and mismatched `centers.len()` / `super_children.len()` fail-closed as `Corruption`.
        let small_manifest = test_manifest(1, IndexConfig::new(4, Metric::L2).unwrap(), [12; 32]);
        let good_center = PackedI8Centers::from_flat_f32(4, &[1.0, 2.0, -3.0, 4.0]).unwrap();
        let mut raw_center = Vec::new();
        good_center
            .code_ref(0)
            .as_code_ref()
            .for_each_wire_chunk(|chunk| raw_center.extend_from_slice(chunk));
        let make_raw_plan = |shard_count: u32,
                             center_count: u32,
                             center_bytes: &[u8],
                             super_count: u32,
                             super_children_count: u32| {
            let bytes = build_frame(KIND_BUILD_PLAN, |w| {
                w.u64(small_manifest.logical_index_id().get());
                encode_build_options(w, BulkBuildOptions::new());
                w.u32(1);
                encode_sorted_bounds(w, &[])?;
                w.u32(1); // 1 heavy tree
                w.sized_u32_bytes(&[])?; // empty zero-Tree-Key
                w.u32(0); // shard_start
                w.u32(shard_count);
                w.u32(center_count);
                w.bytes(center_bytes);
                w.bool(false); // unsalted spans
                w.u32(super_count);
                for _ in 0..super_count {
                    w.bytes(&raw_center);
                }
                w.u32(super_children_count);
                for _ in 0..super_children_count {
                    write_u32s(w, &[0])?;
                }
                w.bool(false); // no light pool
                Ok(())
            })
            .unwrap();
            BuildPlan::from_bytes(bytes).unwrap()
        };

        let mut forbidden_i8 = raw_center.clone();
        forbidden_i8[8] = i8::MIN as u8; // 0x80 (-128)
        let mut wrong_norm = raw_center.clone();
        wrong_norm[4] ^= 1;
        let mut neg_zero_scale = raw_center.clone();
        neg_zero_scale[0..4].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
        let mut neg_scale = raw_center.clone();
        neg_scale[0..4].copy_from_slice(&(-1.0_f32).to_bits().to_le_bytes());
        let mut nan_scale = raw_center.clone();
        nan_scale[0..4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());

        for bad_bytes in [
            forbidden_i8,
            wrong_norm,
            neg_zero_scale,
            neg_scale,
            nan_scale,
        ] {
            assert_eq!(
                make_raw_plan(1, 1, &bad_bytes, 0, 0)
                    .bind(&small_manifest)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Corruption
            );
        }
        // `centers.len() != shard_count` and `super_centers.len() != super_children.len()`
        for bad_plan in [
            make_raw_plan(2, 1, &raw_center, 0, 0),
            make_raw_plan(1, 1, &raw_center, 1, 0),
            make_raw_plan(1, 1, &raw_center, 0, 1),
        ] {
            assert_eq!(
                bad_plan.bind(&small_manifest).err().unwrap().kind(),
                ErrorKind::Corruption
            );
        }

        // Salted spans round-trip canonically and fail closed on noncanonical/corrupt spans.
        let salted_centers =
            PackedI8Centers::from_flat_f32(4, &[0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]).unwrap();
        let salted_shard = ShardPlan {
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: 5,
                centers: salted_centers,
                shard_offsets: vec![0, 3, 5],
                super_centers: PackedI8Centers::empty(4),
                super_children: Vec::new(),
            }],
            total_shards: 5,
            ..ShardPlan::default()
        };
        let salted_plan =
            BuildPlan::new(&small_manifest, BulkBuildOptions::new(), 1, salted_shard).unwrap();
        let decoded_salted = BuildPlan::from_bytes(salted_plan.to_bytes())
            .unwrap()
            .bind(&small_manifest)
            .unwrap();
        assert_eq!(decoded_salted.heavy_trees[0].shard_count, 5);
        assert_eq!(decoded_salted.heavy_trees[0].centers.len(), 2);
        assert_eq!(decoded_salted.heavy_trees[0].shard_offsets, vec![0, 3, 5]);

        let mut two_centers = Vec::new();
        two_centers.extend_from_slice(&raw_center);
        two_centers.extend_from_slice(&raw_center);
        // Reject: zero span, wrong sum, and noncanonical all-1s (`has_salted_spans = true`).
        for (shard_count, spans) in [
            (3_u32, vec![0_u32, 3]),
            (4_u32, vec![1_u32, 2]),
            (2_u32, vec![1_u32, 1]),
        ] {
            let bytes = build_frame(KIND_BUILD_PLAN, |w| {
                w.u64(small_manifest.logical_index_id().get());
                encode_build_options(w, BulkBuildOptions::new());
                w.u32(1);
                encode_sorted_bounds(w, &[])?;
                w.u32(1);
                w.sized_u32_bytes(&[])?;
                w.u32(0);
                w.u32(shard_count);
                w.u32(2);
                w.bytes(&two_centers);
                w.bool(true);
                for s in spans {
                    w.u32(s);
                }
                w.u32(0);
                w.u32(0);
                w.bool(false);
                Ok(())
            })
            .unwrap();
            assert_eq!(
                BuildPlan::from_bytes(bytes)
                    .unwrap()
                    .bind(&small_manifest)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Corruption
            );
        }
    }

    #[test]
    fn unit_set_hybrid_encoding_bounds_sparse_contiguous_and_adversarial_merges() {
        let encode = |set: &UnitSet| -> Vec<u8> {
            let mut w = Encoder::raw();
            set.encode(&mut w).unwrap();
            w.into_bytes()
        };
        let decode = |bytes: &[u8]| -> Result<UnitSet> {
            let mut r = Decoder::unbounded(bytes);
            let set = UnitSet::decode(&mut r)?;
            r.finish()?;
            Ok(set)
        };

        // 1. Single split out of 1,000,000 encodes as canonical Ranges in exactly 17 bytes.
        let s0 = UnitSet::singleton(MAX_SCATTER_UNITS, 42).unwrap();
        let s0_bytes = encode(&s0);
        assert_eq!(s0_bytes.len(), 17);
        assert_eq!(s0_bytes[4], UNIT_SET_TAG_RANGES);
        assert_eq!(decode(&s0_bytes).unwrap(), s0);

        // 2. Contiguous merge coalesces adjacent ranges and stays 17 bytes when complete.
        let mut contig = UnitSet::singleton(256, 0).unwrap();
        for u in 1..256 {
            contig
                .merge_disjoint(&UnitSet::singleton(256, u).unwrap())
                .unwrap();
        }
        assert!(contig.is_complete());
        let contig_bytes = encode(&contig);
        assert_eq!(contig_bytes.len(), 17);
        assert_eq!(contig_bytes[4], UNIT_SET_TAG_RANGES);
        let contig_back = decode(&contig_bytes).unwrap();
        assert!(contig_back.is_complete());
        assert_eq!(contig_back, contig);

        // 3. `len <= 64` has `ceil(len / 64) == 1`, so even 1 run canonically uses Bitset (13 bytes).
        let small = UnitSet::singleton(64, 7).unwrap();
        let small_bytes = encode(&small);
        assert_eq!(small_bytes.len(), 13);
        assert_eq!(small_bytes[4], UNIT_SET_TAG_BITSET);
        let small_back = decode(&small_bytes).unwrap();
        assert_eq!(encode(&small_back), small_bytes);

        // 4. Adversarial checkerboard (all even splits) switches to Bitset (bounded <= ceil(len/64)*8 + 5)
        //    and merging complementary odd splits coalesces back to canonical 17-byte Ranges.
        let len = 512_u32;
        let words = UnitSet::word_count(len); // 8
        let mut evens = UnitSet::empty(len);
        let mut odds = UnitSet::empty(len);
        for u in 0..len {
            let single = UnitSet::singleton(len, u).unwrap();
            if u % 2 == 0 {
                evens.merge_disjoint(&single).unwrap();
            } else {
                odds.merge_disjoint(&single).unwrap();
            }
        }
        let evens_bytes = encode(&evens);
        assert_eq!(evens_bytes[4], UNIT_SET_TAG_BITSET);
        assert_eq!(evens_bytes.len(), 5 + words * 8);
        assert_eq!(decode(&evens_bytes).unwrap(), evens);
        assert!(!evens.is_complete());

        // Overlapping merge fails as `InvalidArgument` across all representation pairs.
        assert_eq!(
            evens
                .merge_disjoint(&UnitSet::singleton(len, 10).unwrap())
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            UnitSet::singleton(len, 10)
                .unwrap()
                .merge_disjoint(&evens)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            evens.merge_disjoint(&evens.clone()).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );

        // Merging complementary checkerboard Bitsets collapses back to 1 canonical run (17 bytes).
        evens.merge_disjoint(&odds).unwrap();
        assert!(evens.is_complete());
        let full_bytes = encode(&evens);
        assert_eq!(full_bytes[4], UNIT_SET_TAG_RANGES);
        assert_eq!(full_bytes.len(), 17);
        assert!(decode(&full_bytes).unwrap().is_complete());

        // 5. Non-canonical and malformed encodings fail closed with `Corruption`.
        let check_corrupt = |build: &dyn Fn(&mut Encoder)| {
            let mut w = Encoder::raw();
            build(&mut w);
            let bytes = w.into_bytes();
            let mut r = Decoder::unbounded(bytes.as_slice());
            let res = UnitSet::validate_encoded(&mut r).and_then(|()| r.finish());
            assert_eq!(res.unwrap_err().kind(), ErrorKind::Corruption);
        };
        // len == 0, len > MAX_SCATTER_UNITS, unknown tag
        check_corrupt(&|w| {
            w.u32(0);
            w.u8(UNIT_SET_TAG_RANGES);
        });
        check_corrupt(&|w| {
            w.u32(MAX_SCATTER_UNITS + 1);
            w.u8(UNIT_SET_TAG_RANGES);
            w.u32(1);
            w.u32(0);
            w.u32(1);
        });
        check_corrupt(&|w| {
            w.u32(128);
            w.u8(2);
        });
        // Ranges: 0 runs, >= ceil(len/64) runs, empty/inverted run, out of range, unsorted, overlapping, adjacent.
        check_corrupt(&|w| {
            w.u32(128);
            w.u8(UNIT_SET_TAG_RANGES);
            w.u32(0);
        });
        check_corrupt(&|w| {
            w.u32(128); // words == 2, 2 runs must be Bitset
            w.u8(UNIT_SET_TAG_RANGES);
            w.u32(2);
            w.u32(0);
            w.u32(1);
            w.u32(5);
            w.u32(6);
        });
        check_corrupt(&|w| {
            w.u32(128);
            w.u8(UNIT_SET_TAG_RANGES);
            w.u32(1);
            w.u32(5);
            w.u32(5);
        });
        check_corrupt(&|w| {
            w.u32(128);
            w.u8(UNIT_SET_TAG_RANGES);
            w.u32(1);
            w.u32(0);
            w.u32(129);
        });
        check_corrupt(&|w| {
            w.u32(256);
            w.u8(UNIT_SET_TAG_RANGES);
            w.u32(2);
            w.u32(10);
            w.u32(12);
            w.u32(1);
            w.u32(3);
        });
        check_corrupt(&|w| {
            w.u32(256);
            w.u8(UNIT_SET_TAG_RANGES);
            w.u32(2);
            w.u32(1);
            w.u32(5);
            w.u32(4);
            w.u32(8);
        });
        check_corrupt(&|w| {
            w.u32(256);
            w.u8(UNIT_SET_TAG_RANGES);
            w.u32(2);
            w.u32(1);
            w.u32(5);
            w.u32(5);
            w.u32(8);
        });
        // Bitset: all-zero, trailing high bit past `len`, sparse (< ceil(len/64) runs).
        check_corrupt(&|w| {
            w.u32(64);
            w.u8(UNIT_SET_TAG_BITSET);
            w.u64(0);
        });
        check_corrupt(&|w| {
            w.u32(65);
            w.u8(UNIT_SET_TAG_BITSET);
            w.u64(0b101);
            w.u64(1 << 1); // bit 65 out of range
        });
        check_corrupt(&|w| {
            w.u32(128); // words == 2, only 1 run -> must use Ranges
            w.u8(UNIT_SET_TAG_BITSET);
            w.u64(1 << 63);
            w.u64(1); // single run spanning bit 63..65
        });
    }

    #[test]
    fn build_plan_and_shard_map_reject_zero_index_id_and_oversized_heavy_count() {
        // 1. `BuildPlan::from_bytes` rejects `index_id == 0` as `Corruption`.
        let zero_plan = build_frame(KIND_BUILD_PLAN, |w| {
            w.u64(0);
            encode_build_options(w, BulkBuildOptions::new());
            w.u32(0);
            encode_sorted_bounds(w, &[])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            BuildPlan::from_bytes(zero_plan).err().unwrap().kind(),
            ErrorKind::Corruption
        );

        // 2. `ShardMap::from_bytes` rejects `index_id == 0` as `Corruption`.
        let zero_map = build_frame(KIND_SHARD_MAP, |w| {
            w.bytes(&[7; 32]);
            encode_shard_map(w, 0, BulkBuildOptions::new(), &[], &[], &[], &[], &[], &[])
        })
        .unwrap();
        assert_eq!(
            ShardMap::from_bytes(zero_map).err().unwrap().kind(),
            ErrorKind::Corruption
        );

        // 3. `ShardMap::from_bytes` rejects `heavy_trees` count > `MAX_TOTAL_SHARDS`
        //    before reserving `heavy_trees` capacity.
        let too_many_heavy = (MAX_TOTAL_SHARDS as u32) + 1;
        let oversized_map = build_frame(KIND_SHARD_MAP, |w| {
            w.bytes(&[7; 32]);
            w.u64(1);
            encode_build_options(w, BulkBuildOptions::new());
            w.u32(0); // id_bounds len
            w.u32(too_many_heavy);
            // Provide enough trailing bytes so `r.count(13)` succeeds and the explicit
            // `n > MAX_TOTAL_SHARDS` cap rejects it as `Corruption`.
            let padding = vec![0_u8; (too_many_heavy as usize) * 13];
            w.bytes(&padding);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            ShardMap::from_bytes(oversized_map).err().unwrap().kind(),
            ErrorKind::Corruption
        );
    }
}
