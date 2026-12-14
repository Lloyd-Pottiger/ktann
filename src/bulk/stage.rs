//! Deterministic barrier artifacts of a staged Bulk Build: Build Plan, Scatter Summary,
//! and Shard Map.
//!
//! Each barrier is a pure function of the build identity and its inputs, so every driver
//! (the local `complete` driver or an external engine) derives byte-identical plans. The
//! Build Units run in three waves: Wave 0 (`IngestBucket`, one unit per Record-ID bucket of
//! the Build Plan) writes each bucket's records and routes their rows; the Shard Map, derived
//! from the merged routing counts, then fixes Wave 1 (`EmitShard`), which builds and emits each
//! non-empty Coarse Shard into its disjoint bit-partitioned Partition Key slice, and Wave 2
//! (`EmitTreeTop` and `EmitLocations`), which emits multi-shard heavy tree tops and each
//! bucket's sorted Record Locations.
//!
//! Public types decode context-free so engines can route artifacts; Tree Keys stay raw bytes
//! until a job binds a plan or map to its Index Manifest and validates them.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use sha2::{Digest, Sha256};

use crate::api::{BulkBuildOptions, Error, ErrorKind, IndexConfig, Result, TreeId};
use crate::search::numeric::VectorKernel;
use crate::storage::keys::{MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::IndexManifest;

use super::artifact::{ArtifactKey, StageArtifact};
use super::plan::{HeavyTreePlan, MAX_TOTAL_SHARDS, ShardPlan};
use super::sharded::{ScratchCursor, ScratchWriter, compute_shard_remap};

/// Maximum Record-ID buckets (`IngestBucket` units) in one [`BuildPlan`] (bounds
/// `ScatterSummary` bitset memory).
const MAX_INGEST_UNITS: u32 = 1_000_000;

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

/// Exclusive `TreeId` stride reserved for each `SelfContained` Coarse Shard (`4,294,967,296` trees/shard).
pub(crate) const SELF_CONTAINED_TREE_ID_STRIDE: u64 = 1 << 32;

/// Deterministic `TreeId` for multi-shard heavy tree ordinal `tree` (`0..MAX_TOTAL_SHARDS`).
///
/// Maps `tree = 0` to `TreeId::INITIAL` (`1`) so single-tree (zero-Tree-Key) multi-shard
/// builds always use `TreeId::INITIAL`, and keeps all heavy trees in `[1, MAX_TOTAL_SHARDS]`.
pub(crate) fn heavy_tree_id(tree: u32) -> Result<TreeId> {
    if (tree as usize) >= MAX_TOTAL_SHARDS {
        return Err(corrupt());
    }
    TreeId::new(u64::from(tree) + 1).map_err(|_| corrupt())
}

/// Deterministic `TreeId` for the `local_index`-th tree (in canonical `TreeKey` order)
/// emitted by a `SelfContained` Coarse Shard on a multi-tree index.
///
/// Strictly above `[1, MAX_TOTAL_SHARDS]` and disjoint across shards because every shard
/// owns a dedicated `2^32`-wide slice `[base(shard), base(shard) + 2^32)`.
pub(crate) fn self_contained_tree_id(shard: u32, local_index: u64) -> Result<TreeId> {
    if (shard as usize) >= MAX_TOTAL_SHARDS {
        return Err(corrupt());
    }
    if local_index >= SELF_CONTAINED_TREE_ID_STRIDE {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    let raw = 1_u64 + (MAX_TOTAL_SHARDS as u64) + ((shard as u64) << 32) + local_index;
    TreeId::new(raw).map_err(|_| corrupt())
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

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

fn invalid() -> Error {
    Error::invalid_argument()
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

// ============================================================================
// Build Plan
// ============================================================================

/// The deterministic plan of one build: `ShardPlan` (including the Record-ID buckets that
/// define the `IngestBucket` units), build options, and pinned memory budget.
///
/// Its digest binds every other Stage Artifact. The header and Record-ID bucket splitters
/// decode context-free so external engines can partition records by ID without binding to an
/// Index Manifest; the `ShardPlan` is decoded and validated once against the owning job's
/// Index Manifest.
#[derive(Clone)]
pub struct BuildPlan {
    artifact: StageArtifact,
    digest: [u8; 32],
    index_id: u64,
    expected_items: u64,
    options: BulkBuildOptions,
    id_bounds: Vec<Bytes>,
    shard_offset: usize,
    bound: OnceLock<Arc<ShardPlan>>,
}

impl BuildPlan {
    /// Encodes a freshly built plan.
    pub(crate) fn new(
        index_id: u64,
        expected_items: u64,
        options: BulkBuildOptions,
        memory_bytes: u64,
        shard: ShardPlan,
    ) -> Result<Self> {
        options.validate()?;
        if shard.id_bucket_count() > MAX_INGEST_UNITS {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let artifact = StageArtifact::build([0; 32], ArtifactKey::BuildPlan, |w| {
            w.u64(index_id);
            w.u64(expected_items);
            w.u64(options.sample_items as u64);
            w.u8(options.refinement_rounds);
            w.u64(memory_bytes);
            encode_id_bounds(w, &shard.id_bounds)?;
            encode_shard_plan_body(w, &shard)
        })?;
        let plan = Self::parse(artifact)?;
        let _ = plan.bound.set(Arc::new(shard));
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
        let mut r = ScratchCursor::new(payload);
        let index_id = r.u64()?;
        let expected_items = r.u64()?;
        let sample_items = usize::try_from(r.u64()?).map_err(|_| corrupt())?;
        let refinement_rounds = r.u8()?;
        let options = BulkBuildOptions {
            sample_items,
            refinement_rounds,
        };
        options.validate().map_err(|_| corrupt())?;
        let _memory_bytes = r.u64()?;
        let id_bounds = decode_id_bounds(&mut r)?;
        if (expected_items == 0 && !id_bounds.is_empty())
            || id_bounds.len() >= MAX_INGEST_UNITS as usize
        {
            return Err(corrupt());
        }
        let shard_offset = payload.len() - r.remaining();
        let digest = sha256(artifact.as_bytes());
        Ok(Self {
            artifact,
            digest,
            index_id,
            expected_items,
            options,
            id_bounds,
            shard_offset,
            bound: OnceLock::new(),
        })
    }

    /// SHA-256 of the encoded plan; every artifact derived from it carries this digest.
    #[must_use]
    pub const fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Deterministic construction and refinement options pinned in this plan.
    #[must_use]
    pub const fn options(&self) -> BulkBuildOptions {
        self.options
    }

    /// Number of Record-ID buckets, one `IngestBucket` unit each (`0` for an empty build).
    #[must_use]
    pub fn id_buckets(&self) -> u32 {
        if self.expected_items == 0 {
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

    /// The encoded plan.
    #[must_use]
    pub fn to_artifact(&self) -> StageArtifact {
        self.artifact.clone()
    }

    /// Resident heap bytes held by this plan's encoded artifact plus its decoded `ShardPlan`.
    #[must_use]
    pub(crate) fn footprint_bytes(&self, shard: &ShardPlan) -> usize {
        self.artifact
            .as_bytes()
            .len()
            .saturating_add(shard.memory_footprint_bytes())
    }

    /// Validates that the plan belongs to this job and returns its decoded `ShardPlan`.
    pub(crate) fn bind(
        &self,
        manifest: &IndexManifest,
        expected_items: u64,
    ) -> Result<Arc<ShardPlan>> {
        if self.index_id != manifest.logical_index_id().get()
            || self.expected_items != expected_items
        {
            return Err(invalid());
        }
        if let Some(plan) = self.bound.get() {
            return Ok(Arc::clone(plan));
        }
        let mut r = ScratchCursor::new(&self.artifact.payload()[self.shard_offset..]);
        let plan = Arc::new(decode_shard_plan_body(
            &mut r,
            manifest,
            self.id_bounds.clone(),
        )?);
        r.finish()?;
        Ok(Arc::clone(self.bound.get_or_init(|| plan)))
    }

    /// Checks that `artifact` was derived from this plan.
    fn check_derived(&self, artifact: &StageArtifact) -> Result<()> {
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
            .field("id_buckets", &self.id_buckets())
            .finish_non_exhaustive()
    }
}

/// Writes exact, length-prefixed `f32` bit patterns: the plan's routing must replay
/// bit-identically.
fn write_f32_bits(w: &mut ScratchWriter, values: &[f32]) -> Result<()> {
    w.len_u32(values.len())?;
    for v in values {
        w.u32(v.to_bits());
    }
    Ok(())
}

fn write_u32s(w: &mut ScratchWriter, values: &[u32]) -> Result<()> {
    w.len_u32(values.len())?;
    for &v in values {
        w.u32(v);
    }
    Ok(())
}

fn read_f32s(r: &mut ScratchCursor<'_>) -> Result<Vec<f32>> {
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

fn read_u32s(r: &mut ScratchCursor<'_>) -> Result<Vec<u32>> {
    let n = r.count(4)?;
    (0..n).map(|_| r.u32()).collect()
}

fn read_tree_key(r: &mut ScratchCursor<'_>, manifest: &IndexManifest) -> Result<TreeKey> {
    let (types, count) = manifest.tree_key_types();
    TreeKey::from_encoded(
        &types[..count],
        Bytes::copy_from_slice(r.sized(MAX_TREE_KEY_BYTES)?),
    )
    .map_err(|_| corrupt())
}

fn encode_id_bounds(w: &mut ScratchWriter, id_bounds: &[Bytes]) -> Result<()> {
    w.len_u32(id_bounds.len())?;
    for bound in id_bounds {
        w.sized(bound)?;
    }
    Ok(())
}

fn decode_id_bounds(r: &mut ScratchCursor<'_>) -> Result<Vec<Bytes>> {
    let n = r.count(4)?;
    let mut id_bounds: Vec<Bytes> = Vec::with_capacity(n);
    for _ in 0..n {
        let bound = Bytes::copy_from_slice(r.sized(MAX_RECORD_ID_BYTES)?);
        if id_bounds.last().is_some_and(|prev| *prev >= bound) {
            return Err(corrupt());
        }
        id_bounds.push(bound);
    }
    Ok(id_bounds)
}

fn encode_shard_plan_body(w: &mut ScratchWriter, plan: &ShardPlan) -> Result<()> {
    w.len_u32(plan.heavy_trees.len())?;
    for h in &plan.heavy_trees {
        w.sized(h.tree_key.as_bytes())?;
        w.u32(h.shard_start);
        w.u32(h.shard_count);
        write_f32_bits(w, &h.centers)?;
        write_f32_bits(w, &h.super_centers)?;
        w.len_u32(h.super_children.len())?;
        for children in &h.super_children {
            write_u32s(w, children)?;
        }
    }
    w.u32(plan.light_shard_start);
    w.u32(plan.light_shard_count);
    w.u32(plan.total_shards);
    Ok(())
}

fn decode_shard_plan_body(
    r: &mut ScratchCursor<'_>,
    manifest: &IndexManifest,
    id_bounds: Vec<Bytes>,
) -> Result<ShardPlan> {
    let dim = manifest.config().dimension();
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
        sampled_mean_id_bytes: 0,
        sampled_mean_meta_bytes: 0,
        sampled_mean_record_bytes: 0,
    })
}

// ============================================================================
// Scatter Summary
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

    fn encode(&self, w: &mut ScratchWriter) {
        w.u32(self.len);
        for &word in &self.words {
            w.u64(word);
        }
    }

    fn decode(r: &mut ScratchCursor<'_>) -> Result<Self> {
        let len = r.u32()?;
        if len > MAX_INGEST_UNITS {
            return Err(corrupt());
        }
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

/// Per-shard row and per-bucket record counts of a disjoint set of `IngestBucket` units.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ScatterSummary {
    units: Bitset,
    pub shard_rows: Vec<u64>,
    pub bucket_ids: Vec<u64>,
}

impl ScatterSummary {
    /// The `records` of Record-ID bucket `bucket` and their routed per-shard row counts.
    pub(crate) fn new(
        plan: &BuildPlan,
        shard: &ShardPlan,
        bucket: u32,
        shard_rows: Vec<u64>,
        records: u64,
    ) -> Result<Self> {
        if shard_rows.len() != shard.total_shards as usize {
            return Err(corrupt());
        }
        let mut units = Bitset::new(plan.id_buckets());
        units.insert(bucket)?;
        let mut bucket_ids = vec![0; plan.id_buckets() as usize];
        bucket_ids[bucket as usize] = records;
        Ok(Self {
            units,
            shard_rows,
            bucket_ids,
        })
    }

    /// Merges `ScatterSummary` artifacts in one pass, keeping one copy of byte-identical
    /// (speculative) duplicates and rejecting any bucket counted twice otherwise.
    pub(crate) fn merge_all(plan: &BuildPlan, parts: &[StageArtifact]) -> Result<Self> {
        let mut unique: Vec<&StageArtifact> = parts.iter().collect();
        unique.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        unique.dedup_by(|a, b| a.as_bytes() == b.as_bytes());
        let mut acc = None;
        for part in unique {
            plan.check_derived(part)?;
            if part.key() != ArtifactKey::ScatterSummary {
                return Err(invalid());
            }
            let mut r = ScratchCursor::new(part.payload());
            Self::merge_encoded(&mut acc, &mut r)?;
            r.finish()?;
        }
        acc.ok_or_else(invalid)
    }

    /// Encodes the summary artifact.
    pub(crate) fn to_artifact(&self, plan: &BuildPlan) -> Result<StageArtifact> {
        StageArtifact::build(plan.digest(), ArtifactKey::ScatterSummary, |w| {
            self.encode(w)
        })
    }

    /// Encodes the counts sparsely: `len, nonzero, (index, count)*` per list.
    fn encode(&self, w: &mut ScratchWriter) -> Result<()> {
        self.units.encode(w);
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
    /// materializing it densely, rejecting a bucket counted twice.
    fn merge_encoded(acc: &mut Option<Self>, r: &mut ScratchCursor<'_>) -> Result<()> {
        let units = Bitset::decode(r)?;
        let fresh = acc.is_none();
        let acc = acc.get_or_insert_with(|| Self {
            units: Bitset::new(units.len),
            shard_rows: Vec::new(),
            bucket_ids: Vec::new(),
        });
        acc.units.merge_disjoint(&units)?;
        for (list, max_len) in [
            (&mut acc.shard_rows, MAX_TOTAL_SHARDS),
            (&mut acc.bucket_ids, MAX_INGEST_UNITS as usize),
        ] {
            let len = r.u32()? as usize;
            if len > max_len {
                return Err(corrupt());
            }
            if fresh {
                *list = vec![0; len];
            } else if len != list.len() {
                return Err(invalid());
            }
            let nonzero = r.count(12)?;
            let mut prev: Option<u32> = None;
            for _ in 0..nonzero {
                let (i, c) = (r.u32()?, r.u64()?);
                if prev.is_some_and(|p| p >= i) || c == 0 {
                    return Err(corrupt());
                }
                let slot = list.get_mut(i as usize).ok_or_else(corrupt)?;
                *slot = slot.checked_add(c).ok_or_else(corrupt)?;
                prev = Some(i);
            }
        }
        Ok(())
    }

    /// Requires every Record-ID bucket of `plan` to be counted.
    pub(crate) fn check_complete(&self, plan: &BuildPlan) -> Result<()> {
        if self.units.len != plan.id_buckets()
            || (0..self.units.len).any(|u| !self.units.contains(u))
        {
            return Err(invalid());
        }
        Ok(())
    }
}

// ============================================================================
// Build Units & Shard Map
// ============================================================================

/// Kind of one Build Unit (see the Bulk Build design).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum UnitKind {
    /// Wave 0: rejects duplicate Record IDs, emits the `VectorRecord` and `OpaquePayload` of
    /// one Record-ID bucket from its strictly ascending record stream, and routes its rows
    /// into `ScatterRows` and one `ScatterSummary`.
    IngestBucket {
        /// Record-ID bucket.
        bucket: u32,
    },
    /// Wave 1: builds and emits one destination Coarse Shard's partitions, outputting
    /// `ShardLocations` per Record-ID bucket and `ShardUpper` for multi-shard heavy trees.
    EmitShard {
        /// Destination Coarse Shard.
        shard: u32,
    },
    /// Wave 2: emits the `RecordLocation`s of one Record-ID bucket in ascending Record-ID
    /// order from its `ShardLocations` artifacts.
    EmitLocations {
        /// Record-ID bucket.
        bucket: u32,
    },
    /// Wave 2: emits `TreeManifest`, `ROOT`, and upper internal levels of one multi-shard
    /// heavy tree from its `ShardUpper` artifacts.
    EmitTreeTop {
        /// Heavy tree index in the Shard Map.
        tree: u32,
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

/// Descriptor of one heavy tree in a [`ShardMap`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct HeavyTreeEntry {
    /// Encoded Tree Key bytes (validated once against `IndexManifest` by `ShardMap::bind`).
    pub tree_key: Bytes,
    /// First Coarse Shard allocated to this heavy tree.
    pub shard_start: u32,
    /// Number of Coarse Shards allocated to this heavy tree.
    pub shard_count: u32,
    /// Whether surviving shards emit shard-local level-2 nodes in `EmitShard`.
    pub three_level: bool,
    /// Destination shards with `shard_rows[s] > 0`, sorted ascending (derived, not encoded).
    pub active_shards: Vec<u32>,
}

/// Emission role of one non-empty destination shard in `EmitShard`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ShardRole {
    /// Light shard or single-shard heavy tree: emits complete trees including `TreeManifest`s.
    SelfContained,
    /// Multi-shard heavy tree below the 3-level threshold: emits leaves with
    /// `parent_hint = Some(INITIAL_ROOT)` and outputs leaf centroids in `ShardUpper`.
    HeavyTwoLevel { tree: u32 },
    /// Multi-shard heavy tree above the 3-level threshold: emits leaves and shard-local
    /// level-2 nodes, and outputs level-2 centroids in `ShardUpper`.
    HeavyThreeLevel { tree: u32 },
}

/// Deterministic shard remapping and three-wave Build Unit schedule.
///
/// Cheap to clone: the decoded map is shared.
#[derive(Clone)]
pub struct ShardMap(Arc<ShardMapData>);

impl ShardMap {
    /// Decodes a Shard Map artifact.
    ///
    /// # Errors
    /// `InvalidArgument` for another artifact kind; `Corruption` for malformed or
    /// inconsistent bytes.
    pub fn from_artifact(artifact: StageArtifact) -> Result<Self> {
        ShardMapData::from_artifact(artifact).map(|d| Self(Arc::new(d)))
    }

    /// The encoded map.
    #[must_use]
    pub fn to_artifact(&self) -> StageArtifact {
        self.0.artifact.clone()
    }

    /// SHA-256 of the encoded map; binding it ends Wave 0 and fences every later unit.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.0.digest
    }

    /// Every Build Unit in ID order.
    #[must_use]
    pub fn units(&self) -> &[UnitSpec] {
        &self.0.units
    }

    /// Units that consume an artifact produced by an `IngestBucket` or `EmitShard` unit.
    #[must_use]
    pub fn consumers(&self, key: &ArtifactKey) -> Vec<u32> {
        self.0.consumers(key)
    }

    /// Number of Record-ID buckets, one `IngestBucket` unit each (`0` for an empty build).
    #[must_use]
    pub fn id_buckets(&self) -> u32 {
        self.0.id_bucket_count()
    }

    /// Returns the Record-ID bucket ordinal owning `record_id`.
    #[must_use]
    pub fn id_bucket(&self, record_id: &[u8]) -> u32 {
        self.0.id_bucket(record_id)
    }

    pub(crate) fn options(&self) -> BulkBuildOptions {
        self.0.options()
    }

    pub(crate) fn unit(&self, id: u32) -> Result<UnitSpec> {
        self.0.unit(id)
    }

    pub(crate) fn plan_digest(&self) -> [u8; 32] {
        self.0.plan_digest()
    }

    pub(crate) fn shard_rows(&self) -> &[u64] {
        &self.0.shard_rows
    }

    pub(crate) fn bucket_ids(&self) -> &[u64] {
        &self.0.bucket_ids
    }

    pub(crate) fn remap(&self) -> &[u32] {
        &self.0.remap
    }

    pub(crate) fn shard_role(&self, shard: u32) -> Result<ShardRole> {
        self.0.shard_role(shard)
    }

    pub(crate) fn heavy_tree(&self, tree: u32) -> Result<&HeavyTreeEntry> {
        self.0.heavy_tree(tree)
    }

    pub(crate) fn bind(&self, manifest: &IndexManifest) -> Result<Arc<Vec<TreeKey>>> {
        self.0.bind(manifest)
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

/// Lookup tables from artifact keys to consuming Build Unit IDs.
#[derive(Default)]
struct UnitIndex {
    emit_shard: HashMap<u32, u32>,
    emit_tree_top: HashMap<u32, u32>,
    emit_locations: HashMap<u32, u32>,
}

/// Decoded content of a [`ShardMap`].
pub(crate) struct ShardMapData {
    artifact: StageArtifact,
    digest: [u8; 32],
    /// Logical Index the map belongs to; claims and units of another job reject it.
    index_id: u64,
    /// Deterministic construction and refinement options pinned for every Build Unit.
    options: BulkBuildOptions,
    /// Strict ascending Record ID splitters defining `id_bounds.len() + 1` buckets.
    id_bounds: Vec<Bytes>,
    /// Heavy trees sorted by `tree_key` bytes; index `h` is the `tree: u32` unit/artifact ID.
    heavy_trees: Vec<HeavyTreeEntry>,
    /// Remapping from scatter shard to destination shard.
    remap: Vec<u32>,
    /// Expected rows per destination shard.
    shard_rows: Vec<u64>,
    /// Expected Record IDs per bucket.
    bucket_ids: Vec<u64>,
    /// Per-shard emission role derived from `heavy_trees` and `shard_rows`.
    shard_roles: Vec<ShardRole>,
    units: Vec<UnitSpec>,
    index: UnitIndex,
    bound: OnceLock<Arc<Vec<TreeKey>>>,
}

impl ShardMapData {
    /// Deterministically remaps underfull heavy-tree shards and fixes the three-wave Build
    /// Unit schedule from the complete `IngestBucket` routing counts.
    pub(crate) fn build(
        plan: &BuildPlan,
        shard: &ShardPlan,
        manifest: &IndexManifest,
        kernel: &VectorKernel,
        rows_by_source: &[u64],
        bucket_ids: Vec<u64>,
    ) -> Result<ShardMap> {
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
            *rows = rows.checked_add(rows_by_source[src]).ok_or_else(corrupt)?;
        }
        let mut heavy_trees = Vec::with_capacity(shard.heavy_trees.len());
        let mut bound_keys = Vec::with_capacity(shard.heavy_trees.len());
        for h in &shard.heavy_trees {
            let start = h.shard_start as usize;
            let end = start + h.shard_count as usize;
            let tree_total = shard_rows[start..end]
                .iter()
                .try_fold(0_u64, |acc, &n| acc.checked_add(n))
                .ok_or_else(corrupt)?;
            heavy_trees.push(HeavyTreeEntry {
                tree_key: Bytes::copy_from_slice(h.tree_key.as_bytes()),
                shard_start: h.shard_start,
                shard_count: h.shard_count,
                three_level: tree_total > threshold,
                active_shards: Vec::new(),
            });
            bound_keys.push(h.tree_key.clone());
        }
        let artifact = StageArtifact::build(plan.digest(), ArtifactKey::ShardMap, |w| {
            encode_shard_map(
                w,
                plan.index_id,
                plan.options,
                &shard.id_bounds,
                &heavy_trees,
                &remap,
                &shard_rows,
                &bucket_ids,
            )
        })?;
        let map = Self::from_artifact(artifact)?;
        let _ = map.bound.set(Arc::new(bound_keys));
        Ok(ShardMap(Arc::new(map)))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "assembles the validated ShardMap fields and dense unit schedule"
    )]
    fn assemble(
        artifact: StageArtifact,
        index_id: u64,
        options: BulkBuildOptions,
        id_bounds: Vec<Bytes>,
        mut heavy_trees: Vec<HeavyTreeEntry>,
        remap: Vec<u32>,
        shard_rows: Vec<u64>,
        bucket_ids: Vec<u64>,
    ) -> Result<Self> {
        let total_shards = remap.len();
        let mut shard_roles = vec![ShardRole::SelfContained; total_shards];
        let mut units = Vec::new();
        let mut index = UnitIndex::default();
        let push = |units: &mut Vec<UnitSpec>, wave: u8, kind: UnitKind| -> Result<u32> {
            let id =
                u32::try_from(units.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            units.push(UnitSpec { id, wave, kind });
            Ok(id)
        };

        for (tree_idx, h) in heavy_trees.iter_mut().enumerate() {
            let active: Vec<u32> = (h.shard_start..h.shard_start + h.shard_count)
                .filter(|&s| shard_rows[s as usize] > 0)
                .collect();
            if active.len() > 1 {
                let role = if h.three_level {
                    ShardRole::HeavyThreeLevel {
                        tree: tree_idx as u32,
                    }
                } else {
                    ShardRole::HeavyTwoLevel {
                        tree: tree_idx as u32,
                    }
                };
                for &s in &active {
                    shard_roles[s as usize] = role;
                }
            }
            h.active_shards = active;
        }

        // Wave 0: IngestBucket for every Record-ID bucket (unit ID == bucket), fixed by the
        // Build Plan alone so the units can run before this map exists.
        for bucket in 0..bucket_ids.len() {
            push(
                &mut units,
                0,
                UnitKind::IngestBucket {
                    bucket: bucket as u32,
                },
            )?;
        }

        // Wave 1: EmitShard for every non-empty destination shard.
        for (shard, &rows) in shard_rows.iter().enumerate() {
            if rows > 0 {
                let shard = shard as u32;
                let id = push(&mut units, 1, UnitKind::EmitShard { shard })?;
                index.emit_shard.insert(shard, id);
            }
        }

        // Wave 2: EmitTreeTop for every multi-shard heavy tree, and EmitLocations per
        // non-empty bucket.
        for (tree_idx, h) in heavy_trees.iter().enumerate() {
            if h.active_shards.len() > 1 {
                let tree = tree_idx as u32;
                let id = push(&mut units, 2, UnitKind::EmitTreeTop { tree })?;
                index.emit_tree_top.insert(tree, id);
            }
        }
        for (bucket, &n) in bucket_ids.iter().enumerate() {
            if n > 0 {
                let bucket = bucket as u32;
                let id = push(&mut units, 2, UnitKind::EmitLocations { bucket })?;
                index.emit_locations.insert(bucket, id);
            }
        }

        Ok(Self {
            digest: sha256(artifact.as_bytes()),
            artifact,
            index_id,
            options,
            id_bounds,
            heavy_trees,
            remap,
            shard_rows,
            bucket_ids,
            shard_roles,
            units,
            index,
            bound: OnceLock::new(),
        })
    }

    fn from_artifact(artifact: StageArtifact) -> Result<Self> {
        if artifact.key() != ArtifactKey::ShardMap {
            return Err(invalid());
        }
        let mut r = ScratchCursor::new(artifact.payload());
        let index_id = r.u64()?;
        let sample_items = usize::try_from(r.u64()?).map_err(|_| corrupt())?;
        let refinement_rounds = r.u8()?;
        let options = BulkBuildOptions {
            sample_items,
            refinement_rounds,
        };
        options.validate().map_err(|_| corrupt())?;
        let id_bounds = decode_id_bounds(&mut r)?;
        let n = r.count(13)?;
        let mut heavy_trees: Vec<HeavyTreeEntry> = Vec::with_capacity(n);
        let mut heavy_end = 0_u32;
        for _ in 0..n {
            let tree_key = Bytes::copy_from_slice(r.sized(MAX_TREE_KEY_BYTES)?);
            let shard_start = r.u32()?;
            let shard_count = r.u32()?;
            let three_level = match r.u8()? {
                0 => false,
                1 => true,
                _ => return Err(corrupt()),
            };
            if shard_count == 0
                || shard_start != heavy_end
                || heavy_trees
                    .last()
                    .is_some_and(|prev| prev.tree_key >= tree_key)
            {
                return Err(corrupt());
            }
            heavy_end = shard_start.checked_add(shard_count).ok_or_else(corrupt)?;
            heavy_trees.push(HeavyTreeEntry {
                tree_key,
                shard_start,
                shard_count,
                three_level,
                active_shards: Vec::new(),
            });
        }
        let remap = read_u32s(&mut r)?;
        if remap.len() > MAX_TOTAL_SHARDS || (heavy_end as usize) > remap.len() {
            return Err(corrupt());
        }
        let mut lists = [Vec::new(), Vec::new()];
        for list in &mut lists {
            let n = r.count(8)?;
            *list = (0..n).map(|_| r.u64()).collect::<Result<_>>()?;
        }
        r.finish()?;
        let [shard_rows, bucket_ids] = lists;
        if remap.len() != shard_rows.len()
            || remap.iter().any(|&d| d as usize >= remap.len())
            || (remap.is_empty() && (!id_bounds.is_empty() || !bucket_ids.is_empty()))
            || (!remap.is_empty() && bucket_ids.len() != id_bounds.len() + 1)
        {
            return Err(corrupt());
        }
        // Validate shard remap stays within each heavy tree and leaves light shards fixed.
        for h in &heavy_trees {
            let range = h.shard_start..h.shard_start + h.shard_count;
            for s in range.clone() {
                let dst = remap[s as usize];
                if !range.contains(&dst) || (dst != s && shard_rows[s as usize] != 0) {
                    return Err(corrupt());
                }
            }
        }
        for s in heavy_end..remap.len() as u32 {
            if remap[s as usize] != s {
                return Err(corrupt());
            }
        }
        Self::assemble(
            artifact,
            index_id,
            options,
            id_bounds,
            heavy_trees,
            remap,
            shard_rows,
            bucket_ids,
        )
    }

    fn consumers(&self, key: &ArtifactKey) -> Vec<u32> {
        let i = &self.index;
        let one = |v: Option<&u32>| v.copied().into_iter().collect();
        match *key {
            ArtifactKey::ScatterRows { shard, .. } => self
                .remap
                .get(shard as usize)
                .and_then(|dst| i.emit_shard.get(dst))
                .copied()
                .into_iter()
                .collect(),
            ArtifactKey::ShardLocations { bucket, .. } => one(i.emit_locations.get(&bucket)),
            ArtifactKey::ShardUpper { tree, .. } => one(i.emit_tree_top.get(&tree)),
            _ => Vec::new(),
        }
    }

    const fn options(&self) -> BulkBuildOptions {
        self.options
    }

    fn unit(&self, id: u32) -> Result<UnitSpec> {
        self.units.get(id as usize).copied().ok_or_else(invalid)
    }

    fn plan_digest(&self) -> [u8; 32] {
        self.artifact.plan()
    }

    fn id_bucket(&self, id: &[u8]) -> u32 {
        self.id_bounds.partition_point(|bound| bound.as_ref() <= id) as u32
    }

    fn id_bucket_count(&self) -> u32 {
        self.bucket_ids.len() as u32
    }

    fn shard_role(&self, shard: u32) -> Result<ShardRole> {
        self.shard_roles
            .get(shard as usize)
            .copied()
            .ok_or_else(corrupt)
    }

    fn heavy_tree(&self, tree: u32) -> Result<&HeavyTreeEntry> {
        self.heavy_trees.get(tree as usize).ok_or_else(corrupt)
    }

    /// Requires the map to belong to `manifest`'s Logical Index and validates every heavy
    /// Tree Key against it once.
    fn bind(&self, manifest: &IndexManifest) -> Result<Arc<Vec<TreeKey>>> {
        if self.index_id != manifest.logical_index_id().get() {
            return Err(invalid());
        }
        if let Some(keys) = self.bound.get() {
            return Ok(Arc::clone(keys));
        }
        let (types, count) = manifest.tree_key_types();
        let keys = self
            .heavy_trees
            .iter()
            .map(|h| {
                TreeKey::from_encoded(&types[..count], h.tree_key.clone()).map_err(|_| corrupt())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::clone(self.bound.get_or_init(|| Arc::new(keys))))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "encodes all canonical ShardMap payload fields in one pass"
)]
fn encode_shard_map(
    w: &mut ScratchWriter,
    index_id: u64,
    options: BulkBuildOptions,
    id_bounds: &[Bytes],
    heavy_trees: &[HeavyTreeEntry],
    remap: &[u32],
    shard_rows: &[u64],
    bucket_ids: &[u64],
) -> Result<()> {
    w.u64(index_id);
    w.u64(options.sample_items as u64);
    w.u8(options.refinement_rounds);
    encode_id_bounds(w, id_bounds)?;
    w.len_u32(heavy_trees.len())?;
    for h in heavy_trees {
        w.sized(&h.tree_key)?;
        w.u32(h.shard_start);
        w.u32(h.shard_count);
        w.u8(u8::from(h.three_level));
    }
    write_u32s(w, remap)?;
    for counts in [shard_rows, bucket_ids] {
        w.len_u32(counts.len())?;
        for &c in counts {
            w.u64(c);
        }
    }
    Ok(())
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

        let mut w = ScratchWriter::new();
        a.encode(&mut w);
        let mut bytes = w.into_bytes();
        assert_eq!(Bitset::decode(&mut ScratchCursor::new(&bytes)).unwrap(), a);
        // Bits beyond `len` are noncanonical.
        let last = bytes.len() - 1;
        bytes[last - 7] |= 0x80;
        assert_eq!(
            Bitset::decode(&mut ScratchCursor::new(&bytes))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
