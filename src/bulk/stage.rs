//! Deterministic barrier artifacts of a staged Bulk Build: Build Plan, summaries, Shard Map,
//! and Unit Plan.
//!
//! Each barrier is a pure function of the build identity and its inputs, so every driver
//! (the local `complete` driver or an external engine) derives byte-identical plans. The
//! Unit Plan fixes every Build Unit's key ownership: Record-ID buckets, destination Coarse
//! Shards, contiguous Leaf Partition Key spans per (shard, tree), heavy-tree shard groups,
//! and per-group level-2 Partition Key reservations.
//!
//! Public types decode context-free so engines can route artifacts; Tree Keys stay raw bytes
//! until a job binds a plan to its Index Manifest and validates them.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use sha2::{Digest, Sha256};

use crate::api::{BulkBuildOptions, Error, ErrorKind, Result};
use crate::search::numeric::VectorKernel;
use crate::storage::keys::{MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::{BuildDescriptor, IndexManifest};

use super::artifact::{ArtifactKey, FrameReader, StageArtifact};
use super::files::{INPUT_MANIFEST_BYTES, InputManifest};
use super::plan::{HeavyTreePlan, MAX_TOTAL_SHARDS, ShardPlan};
use super::sharded::{compute_shard_remap, group_tree_shards};

/// Rows per input segment, the unit of scatter memory accounting.
const SEGMENT_ROWS: usize = 16_384;

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

fn invalid() -> Error {
    Error::invalid_argument()
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Segments per scatter unit: about `S / 2,048` (clamped to `1..=32`) so small inputs keep
/// few units, capped so one unit's rows fit `memory_bytes / 2`.
pub(crate) fn segments_per_scatter_unit(segments: usize, dim: usize, memory_bytes: u64) -> u32 {
    let desired = segments.div_ceil(2_048).clamp(1, 32);
    let seg_mem = SEGMENT_ROWS.saturating_mul(dim.saturating_mul(4).saturating_add(256));
    let cap = usize::try_from(memory_bytes / 2)
        .unwrap_or(usize::MAX)
        .checked_div(seg_mem.max(1))
        .unwrap_or(1)
        .max(1);
    desired.min(cap) as u32
}

/// Largest tree whose leaf centroids one upper-tree plan holds at once (a quarter of
/// `memory_bytes`, at least two full internal partitions). Larger heavy trees plan level 2
/// per spatially coherent group of about this many leaves.
pub(crate) fn level2_group_leaves(manifest: &IndexManifest, memory_bytes: u64) -> u64 {
    let config = manifest.config();
    let per_leaf = (config.dimension() as u64)
        .saturating_mul(4)
        .saturating_add(64);
    ((memory_bytes / 4) / per_leaf).max(2 * u64::from(config.max_internal_partition_entries()))
}

// ============================================================================
// Build Plan
// ============================================================================

/// The deterministic plan of one build: `ShardPlan`, scatter layout, and pinned memory.
///
/// Its digest binds every other Stage Artifact. The header decodes context-free; the
/// `ShardPlan` is decoded and validated once against the owning job's Index Manifest.
#[derive(Clone)]
pub struct BuildPlan {
    artifact: StageArtifact,
    digest: [u8; 32],
    index_id: u64,
    input: InputManifest,
    options: BulkBuildOptions,
    memory_bytes: u64,
    segments: u32,
    segments_per_unit: u32,
    shard_offset: usize,
    bound: OnceLock<Arc<ShardPlan>>,
}

impl BuildPlan {
    /// Encodes a freshly built plan.
    pub(crate) fn new(
        index_id: u64,
        descriptor: &BuildDescriptor,
        memory_bytes: u64,
        segments: u32,
        dim: usize,
        shard: ShardPlan,
    ) -> Result<Self> {
        let segments_per_unit = segments_per_scatter_unit(segments as usize, dim, memory_bytes);
        let mut w = Body::default();
        w.u64(index_id);
        w.raw(&descriptor.input().encode());
        w.u64(descriptor.options().sample_items as u64);
        w.u8(descriptor.options().refinement_rounds);
        w.u64(memory_bytes);
        w.u32(segments);
        w.u32(segments_per_unit);
        let shard_offset = w.0.len();
        encode_shard_plan(&mut w, &shard)?;
        let artifact = StageArtifact::new([0; 32], ArtifactKey::BuildPlan, &w.0);
        let plan = Self::parse(artifact)?;
        let _ = plan.bound.set(Arc::new(shard));
        debug_assert_eq!(plan.shard_offset, shard_offset);
        Ok(plan)
    }

    /// Decodes a Build Plan artifact.
    ///
    /// # Errors
    /// `InvalidArgument` for another artifact kind; `Corruption` for a malformed header.
    pub fn from_artifact(artifact: StageArtifact) -> Result<Self> {
        if artifact.key() != ArtifactKey::BuildPlan || artifact.plan() != [0; 32] {
            return Err(invalid());
        }
        Self::parse(artifact)
    }

    fn parse(artifact: StageArtifact) -> Result<Self> {
        let payload = artifact.payload();
        let mut r = FrameReader::new(payload);
        let index_id = r.u64()?;
        let input = InputManifest::decode(r.take(INPUT_MANIFEST_BYTES)?)?;
        let sample_items = usize::try_from(r.u64()?).map_err(|_| corrupt())?;
        let refinement_rounds = r.u8()?;
        let options = BulkBuildOptions {
            sample_items,
            refinement_rounds,
        };
        options.validate().map_err(|_| corrupt())?;
        let memory_bytes = r.u64()?;
        let segments = r.u32()?;
        let segments_per_unit = r.u32()?;
        if segments_per_unit == 0 {
            return Err(corrupt());
        }
        let shard_offset = payload.len() - r.remaining();
        let digest = sha256(artifact.as_bytes());
        Ok(Self {
            artifact,
            digest,
            index_id,
            input,
            options,
            memory_bytes,
            segments,
            segments_per_unit,
            shard_offset,
            bound: OnceLock::new(),
        })
    }

    /// SHA-256 of the encoded plan; every artifact derived from it carries this digest.
    #[must_use]
    pub const fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Number of scatter units (`0` for an empty input).
    #[must_use]
    pub const fn scatter_units(&self) -> u32 {
        self.segments.div_ceil(self.segments_per_unit)
    }

    /// The encoded plan.
    #[must_use]
    pub fn to_artifact(&self) -> StageArtifact {
        self.artifact.clone()
    }

    /// Memory budget pinned at planning time.
    pub(crate) const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Input segment range of `unit`.
    pub(crate) fn segment_range(&self, unit: u32) -> Result<std::ops::Range<usize>> {
        if unit >= self.scatter_units() {
            return Err(invalid());
        }
        let start = unit as usize * self.segments_per_unit as usize;
        Ok(start..(start + self.segments_per_unit as usize).min(self.segments as usize))
    }

    /// Validates that the plan belongs to this job and returns its decoded `ShardPlan`.
    pub(crate) fn bind(
        &self,
        manifest: &IndexManifest,
        descriptor: &BuildDescriptor,
    ) -> Result<Arc<ShardPlan>> {
        if self.index_id != manifest.logical_index_id().get()
            || self.input != *descriptor.input()
            || self.options != descriptor.options()
        {
            return Err(invalid());
        }
        if let Some(plan) = self.bound.get() {
            return Ok(Arc::clone(plan));
        }
        let mut r = FrameReader::new(&self.artifact.payload()[self.shard_offset..]);
        let plan = Arc::new(decode_shard_plan(&mut r, manifest)?);
        r.finish()?;
        Ok(Arc::clone(self.bound.get_or_init(|| plan)))
    }

    /// Checks that `artifact` was derived from this plan.
    pub(crate) fn check_derived(&self, artifact: &StageArtifact) -> Result<()> {
        if artifact.plan() == self.digest {
            Ok(())
        } else {
            Err(invalid())
        }
    }
}

impl fmt::Debug for BuildPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildPlan")
            .field("scatter_units", &self.scatter_units())
            .finish_non_exhaustive()
    }
}

/// Byte builder for artifact payloads.
#[derive(Default)]
pub(crate) struct Body(pub(crate) Vec<u8>);

impl Body {
    pub(crate) fn raw(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }

    pub(crate) fn u8(&mut self, v: u8) {
        self.0.push(v);
    }

    pub(crate) fn u32(&mut self, v: u32) {
        self.raw(&v.to_be_bytes());
    }

    pub(crate) fn u64(&mut self, v: u64) {
        self.raw(&v.to_be_bytes());
    }

    pub(crate) fn len_u32(&mut self, n: usize) -> Result<()> {
        self.u32(u32::try_from(n).map_err(|_| Error::new(ErrorKind::LimitExceeded))?);
        Ok(())
    }

    pub(crate) fn sized(&mut self, b: &[u8]) -> Result<()> {
        self.len_u32(b.len())?;
        self.raw(b);
        Ok(())
    }

    /// Exact `f32` bit patterns (the plan's routing must replay bit-identically).
    fn f32s(&mut self, values: &[f32]) -> Result<()> {
        self.len_u32(values.len())?;
        for v in values {
            self.u32(v.to_bits());
        }
        Ok(())
    }

    fn u32s(&mut self, values: &[u32]) -> Result<()> {
        self.len_u32(values.len())?;
        for &v in values {
            self.u32(v);
        }
        Ok(())
    }
}

fn read_f32s(r: &mut FrameReader<'_>) -> Result<Vec<f32>> {
    let n = r.count(4)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let v = f32::from_bits(r.u32()?);
        if !v.is_finite() {
            return Err(corrupt());
        }
        out.push(v);
    }
    Ok(out)
}

fn read_u32s(r: &mut FrameReader<'_>) -> Result<Vec<u32>> {
    let n = r.count(4)?;
    (0..n).map(|_| r.u32()).collect()
}

fn read_tree_key(r: &mut FrameReader<'_>, manifest: &IndexManifest) -> Result<TreeKey> {
    let (types, count) = manifest.tree_key_types();
    TreeKey::from_encoded(
        &types[..count],
        Bytes::copy_from_slice(r.sized(MAX_TREE_KEY_BYTES)?),
    )
    .map_err(|_| corrupt())
}

fn encode_shard_plan(w: &mut Body, plan: &ShardPlan) -> Result<()> {
    w.len_u32(plan.id_bounds.len())?;
    for bound in &plan.id_bounds {
        w.sized(bound)?;
    }
    w.len_u32(plan.heavy_trees.len())?;
    for h in &plan.heavy_trees {
        w.sized(h.tree_key.as_bytes())?;
        w.u32(h.shard_start);
        w.u32(h.shard_count);
        w.f32s(&h.centers)?;
        w.f32s(&h.super_centers)?;
        w.len_u32(h.super_children.len())?;
        for children in &h.super_children {
            w.u32s(children)?;
        }
    }
    w.u32(plan.light_shard_start);
    w.u32(plan.light_shard_count);
    w.u32(plan.total_shards);
    Ok(())
}

fn decode_shard_plan(r: &mut FrameReader<'_>, manifest: &IndexManifest) -> Result<ShardPlan> {
    let dim = manifest.config().dimension();
    let n = r.count(4)?;
    let mut id_bounds: Vec<Bytes> = Vec::with_capacity(n);
    for _ in 0..n {
        let bound = Bytes::copy_from_slice(r.sized(MAX_RECORD_ID_BYTES)?);
        if id_bounds.last().is_some_and(|prev| *prev >= bound) {
            return Err(corrupt());
        }
        id_bounds.push(bound);
    }
    let n = r.count(16)?;
    let mut heavy_trees: Vec<HeavyTreePlan> = Vec::with_capacity(n);
    let mut next_shard = 0_u32;
    for _ in 0..n {
        let tree_key = read_tree_key(r, manifest)?;
        let (shard_start, shard_count) = (r.u32()?, r.u32()?);
        let centers = read_f32s(r)?;
        let super_centers = read_f32s(r)?;
        let m = r.count(4)?;
        let mut super_children = Vec::with_capacity(m);
        for _ in 0..m {
            let children = read_u32s(r)?;
            if children.iter().any(|&c| c >= shard_count) {
                return Err(corrupt());
            }
            super_children.push(children);
        }
        if shard_start != next_shard
            || shard_count == 0
            || centers.len() != shard_count as usize * dim
            || super_centers.len() != super_children.len() * dim
            || heavy_trees
                .last()
                .is_some_and(|prev| prev.tree_key.as_bytes() >= tree_key.as_bytes())
        {
            return Err(corrupt());
        }
        next_shard = next_shard.checked_add(shard_count).ok_or_else(corrupt)?;
        heavy_trees.push(HeavyTreePlan {
            tree_key,
            shard_start,
            shard_count,
            dim,
            centers_max_abs: super::clustering::max_abs_finite(&centers),
            centers,
            super_centers_max_abs: super::clustering::max_abs_finite(&super_centers),
            super_centers,
            super_children,
        });
    }
    let (light_shard_start, light_shard_count, total_shards) = (r.u32()?, r.u32()?, r.u32()?);
    if light_shard_start != next_shard
        || light_shard_start.checked_add(light_shard_count) != Some(total_shards)
        || total_shards as usize > MAX_TOTAL_SHARDS
        || (total_shards == 0 && !id_bounds.is_empty())
    {
        return Err(corrupt());
    }
    Ok(ShardPlan {
        id_bounds,
        heavy_trees,
        light_shard_start,
        light_shard_count,
        total_shards,
    })
}

// ============================================================================
// Summaries
// ============================================================================

/// Membership set over `0..len` used to reject double counting and detect gaps.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Bitset {
    len: u32,
    words: Vec<u64>,
}

impl Bitset {
    fn new(len: u32) -> Self {
        Self {
            len,
            words: vec![0; (len as usize).div_ceil(64)],
        }
    }

    fn insert(&mut self, i: u32) -> Result<()> {
        if i >= self.len {
            return Err(invalid());
        }
        self.words[i as usize / 64] |= 1 << (i % 64);
        Ok(())
    }

    fn contains(&self, i: u32) -> bool {
        i < self.len && self.words[i as usize / 64] & (1 << (i % 64)) != 0
    }

    /// Unions `other`, rejecting any overlap (an input counted twice).
    fn merge_disjoint(&mut self, other: &Self) -> Result<()> {
        if self.len != other.len {
            return Err(invalid());
        }
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            if *a & b != 0 {
                return Err(invalid());
            }
            *a |= b;
        }
        Ok(())
    }

    fn encode(&self, w: &mut Body) {
        w.u32(self.len);
        for &word in &self.words {
            w.u64(word);
        }
    }

    fn decode(r: &mut FrameReader<'_>) -> Result<Self> {
        let len = r.u32()?;
        let n = (len as usize).div_ceil(64);
        if n.saturating_mul(8) > r.remaining() {
            return Err(corrupt());
        }
        let words: Vec<u64> = (0..n).map(|_| r.u64()).collect::<Result<_>>()?;
        if len % 64 != 0 && words.last().is_some_and(|w| w >> (len % 64) != 0) {
            return Err(corrupt());
        }
        Ok(Self { len, words })
    }
}

/// Per-shard row and per-bucket ID counts of a disjoint set of scatter units.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ScatterSummary {
    units: Bitset,
    pub shard_rows: Vec<u64>,
    pub bucket_ids: Vec<u64>,
}

impl ScatterSummary {
    pub(crate) fn new(plan: &BuildPlan, shard: &ShardPlan, unit: u32) -> Result<Self> {
        let mut units = Bitset::new(plan.scatter_units());
        units.insert(unit)?;
        Ok(Self {
            units,
            shard_rows: vec![0; shard.total_shards as usize],
            bucket_ids: vec![0; shard.id_bucket_count() as usize],
        })
    }

    fn merge(&mut self, other: &Self) -> Result<()> {
        if self.shard_rows.len() != other.shard_rows.len()
            || self.bucket_ids.len() != other.bucket_ids.len()
        {
            return Err(invalid());
        }
        self.units.merge_disjoint(&other.units)?;
        for (a, b) in self
            .shard_rows
            .iter_mut()
            .chain(&mut self.bucket_ids)
            .zip(other.shard_rows.iter().chain(&other.bucket_ids))
        {
            *a = a.checked_add(*b).ok_or_else(corrupt)?;
        }
        Ok(())
    }

    fn encode(&self, w: &mut Body) -> Result<()> {
        self.units.encode(w);
        for counts in [&self.shard_rows, &self.bucket_ids] {
            w.len_u32(counts.len())?;
            let nonzero: Vec<(usize, u64)> = counts
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, c)| c > 0)
                .collect();
            w.len_u32(nonzero.len())?;
            for (i, c) in nonzero {
                w.u32(i as u32);
                w.u64(c);
            }
        }
        Ok(())
    }

    fn decode(r: &mut FrameReader<'_>) -> Result<Self> {
        let units = Bitset::decode(r)?;
        let mut lists = [Vec::new(), Vec::new()];
        for list in &mut lists {
            let len = r.u32()? as usize;
            if len > MAX_TOTAL_SHARDS {
                return Err(corrupt());
            }
            *list = vec![0_u64; len];
            let nonzero = r.count(12)?;
            let mut prev: Option<u32> = None;
            for _ in 0..nonzero {
                let (i, c) = (r.u32()?, r.u64()?);
                if prev.is_some_and(|p| p >= i) || c == 0 {
                    return Err(corrupt());
                }
                *list.get_mut(i as usize).ok_or_else(corrupt)? = c;
                prev = Some(i);
            }
        }
        let [shard_rows, bucket_ids] = lists;
        Ok(Self {
            units,
            shard_rows,
            bucket_ids,
        })
    }
}

/// `(Tree Key, leaf count)` runs of a disjoint set of built shards, in shard-local leaf order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ShardSummary {
    shards: Bitset,
    /// `(shard, runs)` sorted by shard; Tree Keys stay encoded until bound.
    runs: Vec<(u32, Vec<(Bytes, u32)>)>,
}

impl ShardSummary {
    pub(crate) fn new(total_shards: u32, shard: u32, runs: &[(TreeKey, u32)]) -> Result<Self> {
        let mut shards = Bitset::new(total_shards);
        shards.insert(shard)?;
        Ok(Self {
            shards,
            runs: vec![(
                shard,
                runs.iter()
                    .map(|(tk, n)| (Bytes::copy_from_slice(tk.as_bytes()), *n))
                    .collect(),
            )],
        })
    }

    fn merge(&mut self, other: &Self) -> Result<()> {
        self.shards.merge_disjoint(&other.shards)?;
        self.runs.extend(other.runs.iter().cloned());
        self.runs.sort_unstable_by_key(|(s, _)| *s);
        Ok(())
    }

    fn encode(&self, w: &mut Body) -> Result<()> {
        self.shards.encode(w);
        w.len_u32(self.runs.len())?;
        for (shard, runs) in &self.runs {
            w.u32(*shard);
            w.len_u32(runs.len())?;
            for (tk, n) in runs {
                w.sized(tk)?;
                w.u32(*n);
            }
        }
        Ok(())
    }

    fn decode(r: &mut FrameReader<'_>) -> Result<Self> {
        let shards = Bitset::decode(r)?;
        let n = r.count(8)?;
        let mut out: Vec<(u32, Vec<(Bytes, u32)>)> = Vec::with_capacity(n);
        for _ in 0..n {
            let shard = r.u32()?;
            if !shards.contains(shard) || out.last().is_some_and(|(p, _)| *p >= shard) {
                return Err(corrupt());
            }
            let m = r.count(8)?;
            let mut runs = Vec::with_capacity(m);
            for _ in 0..m {
                runs.push((
                    Bytes::copy_from_slice(r.sized(MAX_TREE_KEY_BYTES)?),
                    r.u32()?,
                ));
            }
            out.push((shard, runs));
        }
        Ok(Self { shards, runs: out })
    }
}

/// Encodes a summary artifact.
pub(crate) fn scatter_summary_artifact(
    plan: &BuildPlan,
    s: &ScatterSummary,
) -> Result<StageArtifact> {
    let mut w = Body::default();
    s.encode(&mut w)?;
    Ok(StageArtifact::new(
        plan.digest(),
        ArtifactKey::ScatterSummary,
        &w.0,
    ))
}

pub(crate) fn shard_summary_artifact(plan: &BuildPlan, s: &ShardSummary) -> Result<StageArtifact> {
    let mut w = Body::default();
    s.encode(&mut w)?;
    Ok(StageArtifact::new(
        plan.digest(),
        ArtifactKey::ShardSummary,
        &w.0,
    ))
}

/// A decoded summary of either kind.
pub(crate) enum Summary {
    Scatter(ScatterSummary),
    Shard(ShardSummary),
}

impl Summary {
    pub(crate) fn decode(plan: &BuildPlan, artifact: &StageArtifact) -> Result<Self> {
        plan.check_derived(artifact)?;
        let mut r = FrameReader::new(artifact.payload());
        let summary = match artifact.key() {
            ArtifactKey::ScatterSummary => Self::Scatter(ScatterSummary::decode(&mut r)?),
            ArtifactKey::ShardSummary => Self::Shard(ShardSummary::decode(&mut r)?),
            _ => return Err(invalid()),
        };
        r.finish()?;
        Ok(summary)
    }

    /// Merges same-kind summaries, keeping one copy of byte-identical (speculative)
    /// duplicates and rejecting any scatter unit or shard counted twice otherwise.
    pub(crate) fn merge_all(plan: &BuildPlan, parts: &[StageArtifact]) -> Result<Self> {
        let mut unique: Vec<&StageArtifact> = parts.iter().collect();
        unique.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        unique.dedup_by(|a, b| a.as_bytes() == b.as_bytes());
        let mut iter = unique.into_iter();
        let mut acc = Self::decode(plan, iter.next().ok_or_else(invalid)?)?;
        for part in iter {
            match (&mut acc, Self::decode(plan, part)?) {
                (Self::Scatter(a), Self::Scatter(b)) => a.merge(&b)?,
                (Self::Shard(a), Self::Shard(b)) => a.merge(&b)?,
                _ => return Err(invalid()),
            }
        }
        Ok(acc)
    }

    pub(crate) fn to_artifact(&self, plan: &BuildPlan) -> Result<StageArtifact> {
        match self {
            Self::Scatter(s) => scatter_summary_artifact(plan, s),
            Self::Shard(s) => shard_summary_artifact(plan, s),
        }
    }
}

impl ScatterSummary {
    /// Adds one scatter unit's counts.
    pub(crate) fn add(&mut self, shard_rows: &[u64], bucket_ids: &[u64]) -> Result<()> {
        if shard_rows.len() != self.shard_rows.len() || bucket_ids.len() != self.bucket_ids.len() {
            return Err(corrupt());
        }
        for (a, b) in self
            .shard_rows
            .iter_mut()
            .chain(&mut self.bucket_ids)
            .zip(shard_rows.iter().chain(bucket_ids))
        {
            *a = a.checked_add(*b).ok_or_else(corrupt)?;
        }
        Ok(())
    }

    /// Requires every scatter unit of `plan` to be counted.
    pub(crate) fn check_complete(&self, plan: &BuildPlan) -> Result<()> {
        if self.units.len != plan.scatter_units()
            || (0..self.units.len).any(|u| !self.units.contains(u))
        {
            return Err(invalid());
        }
        Ok(())
    }
}

impl ShardSummary {
    /// Validates Tree Keys and returns runs for every shard, requiring exactly `leaf_shards`.
    pub(crate) fn into_runs(
        self,
        map: &ShardMap,
        manifest: &IndexManifest,
    ) -> Result<Vec<Vec<(TreeKey, u32)>>> {
        let expected: Vec<u32> = map.leaf_shards().collect();
        if self.shards.len as usize != map.remap.len()
            || self.runs.len() != expected.len()
            || self
                .runs
                .iter()
                .map(|(s, _)| *s)
                .ne(expected.iter().copied())
        {
            return Err(invalid());
        }
        let (types, count) = manifest.tree_key_types();
        let mut out = vec![Vec::new(); map.remap.len()];
        for (shard, runs) in self.runs {
            out[shard as usize] = runs
                .into_iter()
                .map(|(tk, n)| {
                    Ok((
                        TreeKey::from_encoded(&types[..count], tk).map_err(|_| corrupt())?,
                        n,
                    ))
                })
                .collect::<Result<_>>()?;
        }
        Ok(out)
    }
}

// ============================================================================
// Shard Map
// ============================================================================

/// Remapping of scatter shards to destination shards plus the expected inputs of every
/// `leaves` call and Records unit.
#[derive(Clone, Eq, PartialEq)]
pub struct ShardMap {
    artifact: StageArtifact,
    pub(crate) remap: Vec<u32>,
    /// Expected rows per destination shard.
    pub(crate) shard_rows: Vec<u64>,
    /// Expected Record IDs per bucket.
    pub(crate) bucket_ids: Vec<u64>,
}

impl ShardMap {
    /// Deterministically remaps underfull heavy-tree shards from complete per-shard counts.
    pub(crate) fn build(
        plan: &BuildPlan,
        shard: &ShardPlan,
        manifest: &IndexManifest,
        kernel: &VectorKernel,
        rows_by_source: &[u64],
        bucket_ids: Vec<u64>,
    ) -> Result<Self> {
        let config = manifest.config();
        let remap = compute_shard_remap(
            kernel,
            shard,
            rows_by_source,
            u64::from(config.min_leaf_partition_entries()),
            u64::from(config.max_leaf_partition_entries()),
        );
        let mut shard_rows = vec![0_u64; remap.len()];
        for (src, &dst) in remap.iter().enumerate() {
            shard_rows[dst as usize] += rows_by_source[src];
        }
        let mut w = Body::default();
        w.u32s(&remap)?;
        for counts in [&shard_rows, &bucket_ids] {
            w.len_u32(counts.len())?;
            for &c in counts {
                w.u64(c);
            }
        }
        Ok(Self {
            artifact: StageArtifact::new(plan.digest(), ArtifactKey::ShardMap, &w.0),
            remap,
            shard_rows,
            bucket_ids,
        })
    }

    /// Decodes a Shard Map artifact.
    ///
    /// # Errors
    /// `InvalidArgument` for another artifact kind; `Corruption` for malformed bytes.
    pub fn from_artifact(artifact: StageArtifact) -> Result<Self> {
        if artifact.key() != ArtifactKey::ShardMap {
            return Err(invalid());
        }
        let mut r = FrameReader::new(artifact.payload());
        let remap = read_u32s(&mut r)?;
        let mut lists = [Vec::new(), Vec::new()];
        for list in &mut lists {
            let n = r.count(8)?;
            *list = (0..n).map(|_| r.u64()).collect::<Result<_>>()?;
        }
        r.finish()?;
        let [shard_rows, bucket_ids] = lists;
        if remap.len() != shard_rows.len() || remap.iter().any(|&d| d as usize >= remap.len()) {
            return Err(corrupt());
        }
        Ok(Self {
            artifact,
            remap,
            shard_rows,
            bucket_ids,
        })
    }

    /// The encoded map.
    #[must_use]
    pub fn to_artifact(&self) -> StageArtifact {
        self.artifact.clone()
    }

    /// Destination shard whose `leaves` call consumes a `ScatterRows` artifact.
    #[must_use]
    pub fn route(&self, key: &ArtifactKey) -> Option<u32> {
        match *key {
            ArtifactKey::ScatterRows { shard, .. } => self.remap.get(shard as usize).copied(),
            _ => None,
        }
    }

    /// Destination shards that receive rows, one `leaves` call each.
    pub fn leaf_shards(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.shard_rows.len() as u32).filter(|&s| self.shard_rows[s as usize] > 0)
    }

    pub(crate) fn plan_digest(&self) -> [u8; 32] {
        self.artifact.plan()
    }
}

impl fmt::Debug for ShardMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShardMap")
            .field("shards", &self.remap.len())
            .finish_non_exhaustive()
    }
}

// ============================================================================
// Unit Plan
// ============================================================================

/// Kind of one Build Unit (see the Bulk Build design, §4.3).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum UnitKind {
    /// `VectorRecord`, `OpaquePayload`, and `RecordLocation` of one Record-ID bucket.
    Records {
        /// Record-ID bucket.
        bucket: u32,
    },
    /// `TreeManifest` and every internal partition of one heavy tree planned in one piece.
    HeavyTree {
        /// Tree index.
        tree: u32,
    },
    /// Write-free level-2 planning over one group of a grouped heavy tree.
    Level2Plan {
        /// Tree index.
        tree: u32,
        /// Group index.
        group: u32,
    },
    /// `TreeManifest`s and internal partitions of every tree in one light Coarse Shard.
    LightTrees {
        /// Coarse Shard.
        shard: u32,
    },
    /// `TreeManifest`, `ROOT`, and level `>= 3` partitions of one grouped heavy tree.
    TreeTop {
        /// Tree index.
        tree: u32,
    },
    /// Every leaf partition of one Coarse Shard.
    Leaves {
        /// Coarse Shard.
        shard: u32,
    },
    /// Level-2 partitions of one group of a grouped heavy tree.
    Level2Emit {
        /// Tree index.
        tree: u32,
        /// Group index.
        group: u32,
    },
}

/// One Build Unit: its dense ID, dependency wave, and kind.
///
/// A unit may run once every lower-wave unit producing one of its inputs has returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnitSpec {
    /// Dense unit ID.
    pub id: u32,
    /// Dependency wave (`0..=2`).
    pub wave: u8,
    /// Unit kind.
    pub kind: UnitKind,
}

/// One run of consecutive leaves of one tree inside a shard.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LeafRun {
    pub tree: u32,
    /// Partition Key of the run's first leaf (`ROOT` for a single-leaf tree).
    pub first: u64,
    pub count: u32,
    /// Shard-local ordinal of the run's first leaf (derived, not encoded).
    pub ordinal: u32,
}

/// One shard group of a grouped heavy tree.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct GroupPlan {
    pub shards: Vec<u32>,
    pub leaves: u64,
    /// First reserved level-2 Partition Key; the group reserves `leaves` keys from here.
    pub level2_first: u64,
}

/// Tree units of one heavy tree: one `HeavyTree` unit when `groups` is empty, else
/// `Level2Plan`/`TreeTop`/`Level2Emit` units over `groups`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct HeavyUnits {
    pub tree: u32,
    pub shards: Vec<u32>,
    pub groups: Vec<GroupPlan>,
}

/// The deterministic partition of serving emission into Build Units.
///
/// Cheap to clone: the decoded plan is shared.
#[derive(Clone)]
pub struct UnitPlan(Arc<UnitPlanData>);

impl std::ops::Deref for UnitPlan {
    type Target = UnitPlanData;

    fn deref(&self) -> &UnitPlanData {
        &self.0
    }
}

impl UnitPlan {
    /// Decodes a Unit Plan artifact.
    ///
    /// # Errors
    /// `InvalidArgument` for another artifact kind; `Corruption` for malformed or
    /// inconsistent bytes.
    pub fn from_artifact(artifact: StageArtifact) -> Result<Self> {
        UnitPlanData::from_artifact(artifact).map(|d| Self(Arc::new(d)))
    }

    /// The encoded plan.
    #[must_use]
    pub fn to_artifact(&self) -> StageArtifact {
        self.0.artifact.clone()
    }

    /// SHA-256 of the encoded plan; claiming an epoch binds it.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.0.digest
    }

    /// Every Build Unit in ID order.
    #[must_use]
    pub fn units(&self) -> &[UnitSpec] {
        &self.0.units
    }

    /// Units that consume an artifact produced by `leaves` or another unit.
    #[must_use]
    pub fn consumers(&self, key: &ArtifactKey) -> Vec<u32> {
        self.0.consumers(key)
    }
}

/// Decoded content of a [`UnitPlan`].
pub struct UnitPlanData {
    artifact: StageArtifact,
    digest: [u8; 32],
    /// Logical Index the plan belongs to; claims and units of another job reject it.
    index_id: u64,
    pub(crate) items: u64,
    /// Expected Record IDs per bucket.
    pub(crate) bucket_ids: Vec<u64>,
    /// `(encoded Tree Key, total leaves)` sorted by Tree Key; the index is the tree ID.
    tree_keys: Vec<(Bytes, u64)>,
    /// Leaf runs of every shard in shard-local leaf order.
    pub(crate) shard_runs: Vec<Vec<LeafRun>>,
    pub(crate) heavy: Vec<HeavyUnits>,
    /// Light shards with leaves.
    pub(crate) light: Vec<u32>,
    units: Vec<UnitSpec>,
    index: UnitIndex,
    bound: OnceLock<Arc<Vec<TreeKey>>>,
}

/// Lookup tables from artifact keys to consuming units.
#[derive(Default)]
struct UnitIndex {
    records: HashMap<u32, u32>,
    leaves: HashMap<u32, u32>,
    centers: HashMap<u32, Vec<u32>>,
    top: HashMap<u32, u32>,
    level2_emit: HashMap<(u32, u32), u32>,
    heavy_of_tree: HashMap<u32, usize>,
}

impl UnitPlanData {
    /// Assigns Leaf Partition Keys and fixes the Build Units.
    #[expect(
        clippy::too_many_arguments,
        reason = "binds the plan, map, shard runs, manifest, kernel, options, and cancellation"
    )]
    pub(crate) fn build(
        plan: &BuildPlan,
        shard: &ShardPlan,
        map: &ShardMap,
        runs: &[Vec<(TreeKey, u32)>],
        manifest: &IndexManifest,
        kernel: &VectorKernel,
        sample_items: usize,
        parallelism: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<UnitPlan> {
        if runs.len() != shard.total_shards as usize {
            return Err(corrupt());
        }
        let mut totals: BTreeMap<&[u8], (&TreeKey, u64)> = BTreeMap::new();
        for (tk, n) in runs.iter().flatten() {
            let entry = totals.entry(tk.as_bytes()).or_insert((tk, 0));
            entry.1 = entry.1.checked_add(u64::from(*n)).ok_or_else(corrupt)?;
        }
        let trees: Vec<(&TreeKey, u64)> = totals.into_values().collect();
        let tree_id = |tk: &TreeKey| -> Result<u32> {
            let i = trees
                .binary_search_by(|(t, _)| t.as_bytes().cmp(tk.as_bytes()))
                .map_err(|_| corrupt())?;
            Ok(i as u32)
        };
        let mut cursor: Vec<u64> = trees
            .iter()
            .map(|&(_, total)| if total == 1 { 1 } else { 2 })
            .collect();
        let mut shard_runs = Vec::with_capacity(runs.len());
        for shard_runs_in in runs {
            let mut out = Vec::with_capacity(shard_runs_in.len());
            for (tk, n) in shard_runs_in {
                let tree = tree_id(tk)?;
                let first = cursor[tree as usize];
                cursor[tree as usize] = first.checked_add(u64::from(*n)).ok_or_else(corrupt)?;
                out.push(LeafRun {
                    tree,
                    first,
                    count: *n,
                    ordinal: 0,
                });
            }
            shard_runs.push(out);
        }

        let group_leaves = level2_group_leaves(manifest, plan.memory_bytes());
        let mut heavy = Vec::new();
        for h in &shard.heavy_trees {
            check()?;
            let Ok(tree) = tree_id(&h.tree_key) else {
                continue;
            };
            let total = trees[tree as usize].1;
            let shards: Vec<u32> = (h.shard_start..h.shard_start + h.shard_count)
                .filter(|&s| !shard_runs[s as usize].is_empty())
                .collect();
            let mut groups = Vec::new();
            if total > group_leaves && shards.len() > 1 {
                let avg_shard_leaves = total.div_ceil(shards.len() as u64).max(1);
                let max_group_shards = usize::try_from((group_leaves / avg_shard_leaves).max(1))
                    .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
                let centers: Vec<(u32, &[f32])> = shards
                    .iter()
                    .map(|&s| (s, h.center((s - h.shard_start) as usize)))
                    .collect();
                let mut next = total + 2;
                for group_shards in group_tree_shards(
                    kernel,
                    sample_items,
                    &centers,
                    max_group_shards,
                    parallelism,
                    check,
                )? {
                    let leaves: u64 = group_shards
                        .iter()
                        .flat_map(|&s| &shard_runs[s as usize])
                        .map(|r| u64::from(r.count))
                        .sum();
                    groups.push(GroupPlan {
                        shards: group_shards,
                        leaves,
                        level2_first: next,
                    });
                    next = next.checked_add(leaves).ok_or_else(corrupt)?;
                }
            }
            heavy.push(HeavyUnits {
                tree,
                shards,
                groups,
            });
        }
        let light = (shard.light_shard_start..shard.total_shards)
            .filter(|&s| !shard_runs[s as usize].is_empty())
            .collect();
        let tree_keys = trees
            .iter()
            .map(|(tk, total)| (Bytes::copy_from_slice(tk.as_bytes()), *total))
            .collect();
        let items = map.shard_rows.iter().sum();
        let mut unit_plan = Self::assemble(
            StageArtifact::new(plan.digest(), ArtifactKey::UnitPlan, &[]),
            plan.index_id,
            items,
            map.bucket_ids.clone(),
            tree_keys,
            shard_runs,
            heavy,
            light,
        )?;
        let mut w = Body::default();
        unit_plan.encode(&mut w)?;
        unit_plan.artifact = StageArtifact::new(plan.digest(), ArtifactKey::UnitPlan, &w.0);
        unit_plan.digest = sha256(unit_plan.artifact.as_bytes());
        let _ = unit_plan.bound.set(Arc::new(
            trees.iter().map(|(tk, _)| (*tk).clone()).collect(),
        ));
        Ok(UnitPlan(Arc::new(unit_plan)))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "assembles every decoded or built field of the plan"
    )]
    fn assemble(
        artifact: StageArtifact,
        index_id: u64,
        items: u64,
        bucket_ids: Vec<u64>,
        tree_keys: Vec<(Bytes, u64)>,
        mut shard_runs: Vec<Vec<LeafRun>>,
        heavy: Vec<HeavyUnits>,
        light: Vec<u32>,
    ) -> Result<Self> {
        for runs in &mut shard_runs {
            let mut ordinal = 0_u32;
            for run in runs {
                run.ordinal = ordinal;
                ordinal = ordinal.checked_add(run.count).ok_or_else(corrupt)?;
            }
        }
        let mut units = Vec::new();
        let mut index = UnitIndex::default();
        let push = |units: &mut Vec<UnitSpec>, wave: u8, kind: UnitKind| -> Result<u32> {
            let id =
                u32::try_from(units.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            units.push(UnitSpec { id, wave, kind });
            Ok(id)
        };
        for (bucket, &n) in bucket_ids.iter().enumerate() {
            if n > 0 {
                let bucket = bucket as u32;
                let id = push(&mut units, 0, UnitKind::Records { bucket })?;
                index.records.insert(bucket, id);
            }
        }
        for (i, h) in heavy.iter().enumerate() {
            index.heavy_of_tree.insert(h.tree, i);
            if h.groups.is_empty() {
                let id = push(&mut units, 0, UnitKind::HeavyTree { tree: h.tree })?;
                for &s in &h.shards {
                    index.centers.entry(s).or_default().push(id);
                }
            } else {
                for (g, group) in h.groups.iter().enumerate() {
                    let id = push(
                        &mut units,
                        0,
                        UnitKind::Level2Plan {
                            tree: h.tree,
                            group: g as u32,
                        },
                    )?;
                    for &s in &group.shards {
                        index.centers.entry(s).or_default().push(id);
                    }
                }
            }
        }
        for &shard in &light {
            let id = push(&mut units, 0, UnitKind::LightTrees { shard })?;
            index.centers.entry(shard).or_default().push(id);
        }
        for h in heavy.iter().filter(|h| !h.groups.is_empty()) {
            let id = push(&mut units, 1, UnitKind::TreeTop { tree: h.tree })?;
            index.top.insert(h.tree, id);
        }
        for (shard, runs) in shard_runs.iter().enumerate() {
            if !runs.is_empty() {
                let shard = shard as u32;
                let id = push(&mut units, 1, UnitKind::Leaves { shard })?;
                index.leaves.insert(shard, id);
            }
        }
        for h in heavy.iter().filter(|h| !h.groups.is_empty()) {
            for (g, group) in h.groups.iter().enumerate() {
                let g = g as u32;
                let id = push(
                    &mut units,
                    2,
                    UnitKind::Level2Emit {
                        tree: h.tree,
                        group: g,
                    },
                )?;
                index.level2_emit.insert((h.tree, g), id);
                for &s in &group.shards {
                    index.centers.entry(s).or_default().push(id);
                }
            }
        }
        Ok(Self {
            artifact,
            digest: [0; 32],
            index_id,
            items,
            bucket_ids,
            tree_keys,
            shard_runs,
            heavy,
            light,
            units,
            index,
            bound: OnceLock::new(),
        })
    }

    fn encode(&self, w: &mut Body) -> Result<()> {
        w.u64(self.index_id);
        w.u64(self.items);
        w.len_u32(self.bucket_ids.len())?;
        for &n in &self.bucket_ids {
            w.u64(n);
        }
        w.len_u32(self.tree_keys.len())?;
        for (tk, total) in &self.tree_keys {
            w.sized(tk)?;
            w.u64(*total);
        }
        w.len_u32(self.shard_runs.len())?;
        for runs in &self.shard_runs {
            w.len_u32(runs.len())?;
            for run in runs {
                w.u32(run.tree);
                w.u64(run.first);
                w.u32(run.count);
            }
        }
        w.len_u32(self.heavy.len())?;
        for h in &self.heavy {
            w.u32(h.tree);
            w.u32s(&h.shards)?;
            w.len_u32(h.groups.len())?;
            for g in &h.groups {
                w.u32s(&g.shards)?;
                w.u64(g.leaves);
                w.u64(g.level2_first);
            }
        }
        w.u32s(&self.light)
    }

    fn from_artifact(artifact: StageArtifact) -> Result<Self> {
        if artifact.key() != ArtifactKey::UnitPlan {
            return Err(invalid());
        }
        let mut r = FrameReader::new(artifact.payload());
        let index_id = r.u64()?;
        let items = r.u64()?;
        let n = r.count(8)?;
        let bucket_ids: Vec<u64> = (0..n).map(|_| r.u64()).collect::<Result<_>>()?;
        let n = r.count(12)?;
        let mut tree_keys: Vec<(Bytes, u64)> = Vec::with_capacity(n);
        for _ in 0..n {
            let tk = Bytes::copy_from_slice(r.sized(MAX_TREE_KEY_BYTES)?);
            if tree_keys.last().is_some_and(|(p, _)| *p >= tk) {
                return Err(corrupt());
            }
            tree_keys.push((tk, r.u64()?));
        }
        let shards = r.count(4)?;
        if shards > MAX_TOTAL_SHARDS {
            return Err(corrupt());
        }
        let mut seen = vec![0_u64; tree_keys.len()];
        let mut shard_runs = Vec::with_capacity(shards);
        for _ in 0..shards {
            let m = r.count(16)?;
            let mut runs = Vec::with_capacity(m);
            for _ in 0..m {
                let run = LeafRun {
                    tree: r.u32()?,
                    first: r.u64()?,
                    count: r.u32()?,
                    ordinal: 0,
                };
                let total = tree_keys.get(run.tree as usize).ok_or_else(corrupt)?.1;
                let base = if total == 1 { 1 } else { 2 };
                let slot = &mut seen[run.tree as usize];
                if run.count == 0 || run.first != base + *slot {
                    return Err(corrupt());
                }
                *slot += u64::from(run.count);
                runs.push(run);
            }
            shard_runs.push(runs);
        }
        if seen.iter().zip(&tree_keys).any(|(s, (_, t))| s != t) {
            return Err(corrupt());
        }
        let shard_ok = |s: u32| -> Result<u32> {
            if (s as usize) < shards {
                Ok(s)
            } else {
                Err(corrupt())
            }
        };
        let n = r.count(12)?;
        let mut heavy = Vec::with_capacity(n);
        for _ in 0..n {
            let tree = r.u32()?;
            if tree as usize >= tree_keys.len() {
                return Err(corrupt());
            }
            let shards_of = read_u32s(&mut r)?
                .into_iter()
                .map(shard_ok)
                .collect::<Result<_>>()?;
            let g = r.count(20)?;
            let mut groups = Vec::with_capacity(g);
            for _ in 0..g {
                groups.push(GroupPlan {
                    shards: read_u32s(&mut r)?
                        .into_iter()
                        .map(shard_ok)
                        .collect::<Result<_>>()?,
                    leaves: r.u64()?,
                    level2_first: r.u64()?,
                });
            }
            heavy.push(HeavyUnits {
                tree,
                shards: shards_of,
                groups,
            });
        }
        let light = read_u32s(&mut r)?
            .into_iter()
            .map(shard_ok)
            .collect::<Result<_>>()?;
        r.finish()?;
        let digest = sha256(artifact.as_bytes());
        let mut plan = Self::assemble(
            artifact, index_id, items, bucket_ids, tree_keys, shard_runs, heavy, light,
        )?;
        plan.digest = digest;
        Ok(plan)
    }

    /// Units that consume an artifact produced by `scatter`, `leaves`, or another unit.
    fn consumers(&self, key: &ArtifactKey) -> Vec<u32> {
        let i = &self.index;
        let one = |v: Option<&u32>| v.copied().into_iter().collect();
        match *key {
            ArtifactKey::ScatterIds { bucket, .. } | ArtifactKey::ShardLocations { bucket, .. } => {
                one(i.records.get(&bucket))
            }
            ArtifactKey::ShardState { shard } | ArtifactKey::LeafParents { shard } => {
                one(i.leaves.get(&shard))
            }
            ArtifactKey::ShardCenters { shard } => {
                i.centers.get(&shard).cloned().unwrap_or_default()
            }
            ArtifactKey::Level2 { tree, group } => i
                .top
                .get(&tree)
                .into_iter()
                .chain(i.level2_emit.get(&(tree, group)))
                .copied()
                .collect(),
            ArtifactKey::Level2Parents { tree } => {
                let groups = self.heavy_groups(tree).map_or(0, <[GroupPlan]>::len);
                (0..groups as u32)
                    .filter_map(|g| i.level2_emit.get(&(tree, g)).copied())
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    /// The groups of heavy tree `tree`, if it has a heavy unit plan.
    pub(crate) fn heavy_of(&self, tree: u32) -> Option<&HeavyUnits> {
        self.index.heavy_of_tree.get(&tree).map(|&i| &self.heavy[i])
    }

    fn heavy_groups(&self, tree: u32) -> Option<&[GroupPlan]> {
        self.heavy_of(tree).map(|h| h.groups.as_slice())
    }

    pub(crate) fn unit(&self, id: u32) -> Result<UnitSpec> {
        self.units.get(id as usize).copied().ok_or_else(invalid)
    }

    pub(crate) fn plan_digest(&self) -> [u8; 32] {
        self.artifact.plan()
    }

    pub(crate) fn tree_total(&self, tree: u32) -> Result<u64> {
        Ok(self.tree_keys.get(tree as usize).ok_or_else(corrupt)?.1)
    }

    /// Requires the plan to belong to `manifest`'s Logical Index and validates every Tree
    /// Key against it once.
    pub(crate) fn bind(&self, manifest: &IndexManifest) -> Result<Arc<Vec<TreeKey>>> {
        if self.index_id != manifest.logical_index_id().get() {
            return Err(invalid());
        }
        if let Some(keys) = self.bound.get() {
            return Ok(Arc::clone(keys));
        }
        let (types, count) = manifest.tree_key_types();
        let keys = self
            .tree_keys
            .iter()
            .map(|(tk, _)| {
                TreeKey::from_encoded(&types[..count], tk.clone()).map_err(|_| corrupt())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::clone(self.bound.get_or_init(|| Arc::new(keys))))
    }
}

impl fmt::Debug for UnitPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnitPlan")
            .field("units", &self.0.units.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summaries_reject_inputs_counted_twice_and_detect_gaps() {
        let mut a = Bitset::new(70);
        a.insert(3).unwrap();
        let mut b = Bitset::new(70);
        b.insert(69).unwrap();
        a.merge_disjoint(&b).unwrap();
        assert_eq!(
            a.merge_disjoint(&b).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert!(a.contains(3) && a.contains(69) && !a.contains(4));
        assert_eq!(a.insert(70).unwrap_err().kind(), ErrorKind::InvalidArgument);

        let mut w = Body::default();
        a.encode(&mut w);
        assert_eq!(Bitset::decode(&mut FrameReader::new(&w.0)).unwrap(), a);
        // Bits beyond `len` are noncanonical.
        let last = w.0.len() - 1;
        w.0[last - 7] |= 0x80;
        assert_eq!(
            Bitset::decode(&mut FrameReader::new(&w.0))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
