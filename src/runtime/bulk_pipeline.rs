//! The local Bulk Build driver: the stage primitives run in one process.
//!
//! It plans over the opened `InputSnapshot`, selects resident or spill mode from exact
//! segment metadata and sampled row sizes, runs `Scatter -> Shard Map -> Leaves -> Unit Plan`
//! over [`StageStore`], drops the planning structures before claiming an epoch, executes
//! every Build Unit through [`super::bulk_units`] in dependency order, and publishes the
//! collected receipts.

use std::collections::HashMap;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::api::{
    BulkBuildReport, BulkWorkerOptions, Error, ErrorKind, LogicalIndexId, OperationOptions,
    PartitionKey, Result,
};
use crate::bulk::graphs::GraphMemoryBudget;
use crate::bulk::plan::ID_BUCKET_ENTRY_OVERHEAD;
use crate::bulk::sharded::{
    IdFrameEntry, Level2Node, ScratchWriter, SegmentIngest, ShardLocation, ShardRows, ShardState,
    decode_id_entries, decode_leaf_parents, decode_level2, decode_level2_centroids,
    decode_shard_centers, decode_shard_locations, decode_shard_slice, decode_shard_state_stream,
    encode_shard_centers, ingest_segment_range, shard_body_len, shard_locations_by_bucket,
    write_id_entries, write_leaf_parents, write_level2, write_shard_body, write_shard_locations,
    write_shard_rows,
};
use crate::bulk::spill::{
    SCATTER_SPILL_FANOUT, ScratchQuota, SpillBuckets, SpillGroupCursor, SpillLeafBatch,
    read_checksummed_bytes, read_checksummed_stream, remove_scratch_file, write_checksummed_bytes,
    write_checksummed_stream,
};
use crate::bulk::stage::{BuildPlan, ShardMap, UnitKind, UnitPlan, UnitPlanData};
use crate::bulk::{InputSnapshot, ShardPlan, UnitReceipt, lock_mutex};
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::backend::{Backend, HardLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::{BuildDescriptor, IndexManifest};

use super::bulk_units::{
    ChunkCommitPipeline, ChunkCommitSender, StageEnv, UnitContext, UnitSink, UnitSource, UnitTally,
    build_shard, records_per_batch, run_unit_body,
};
use super::{
    BulkContext, CpuAdmission, claim_epoch, corrupt, effective_budget, non_zero_token,
    record_failure,
};

/// Streaming read buffer per concurrent scatter reader (`EncodedSegment` uses `256 KiB`).
const SCATTER_IO_BUFFER_BYTES: u64 = 256 * 1024;

/// Nominal rows per input segment used when sizing spill scatter concurrency.
const SCATTER_SEGMENT_ROWS: u64 = 16_384;

fn slots<T: Default>(n: usize) -> Vec<Mutex<T>> {
    (0..n).map(|_| Mutex::new(T::default())).collect()
}

fn slot_guard<T>(slots: &[Mutex<T>], idx: u32) -> Result<std::sync::MutexGuard<'_, T>> {
    Ok(lock_mutex(slots.get(idx as usize).ok_or_else(corrupt)?))
}

fn clear_slots<T: Default>(slots: &[Mutex<T>]) {
    for slot in slots {
        *lock_mutex(slot) = T::default();
    }
}

fn io_other(e: std::io::Error) -> Error {
    Error::with_source(ErrorKind::Other, e)
}

// ============================================================================
// Spill Directory Guard & Resident/Spill Mode Selection
// ============================================================================

/// Execution mode of one local Bulk Build attempt, selected once after `Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuildMode {
    Resident,
    Spill,
}

impl BuildMode {
    const fn is_resident(self) -> bool {
        matches!(self, Self::Resident)
    }
}

/// Process-private spill directory `{workspace}/ktann-bulk-{id}-{random}` for one attempt.
///
/// Nothing outside the attempt reads it, so no ledger or lock guards it: the attempt removes
/// it when it ends, and a dropped (cancelled) attempt removes it on the blocking pool. Only
/// a process crash leaves a `ktann-bulk-*` directory behind for the caller to delete.
struct ScratchDir(Option<PathBuf>);

impl ScratchDir {
    fn create(root: &Path, id: LogicalIndexId) -> Result<Self> {
        if !fs::metadata(root).map_err(io_other)?.is_dir() {
            return Err(Error::invalid_argument());
        }
        let token = non_zero_token()?;
        let suffix: String = token[..8].iter().map(|b| format!("{b:02x}")).collect();
        let path = root.join(format!("ktann-bulk-{}-{suffix}", id.get()));
        fs::create_dir(&path).map_err(io_other)?;
        Ok(Self(Some(path)))
    }

    fn path(&self) -> Option<&Path> {
        self.0.as_deref()
    }

    fn remove_now(mut self) -> Result<()> {
        match self.0.take() {
            Some(path) => remove_dir_if_exists(&path),
            None => Ok(()),
        }
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let Some(path) = self.0.take() else {
            return;
        };
        let remove = move || {
            let _ = remove_dir_if_exists(&path);
        };
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => drop(handle.spawn_blocking(remove)),
            Err(_) => remove(),
        }
    }
}

fn remove_dir_if_exists(path: &Path) -> Result<()> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_other(e)),
    }
}

fn fits_in_memory(
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    snapshot: &InputSnapshot,
    plan: &BuildPlan,
    shard: &ShardPlan,
    plan_footprint: usize,
    options: &BulkWorkerOptions,
) -> bool {
    let items = descriptor.input().items();
    if items == 0 {
        return true;
    }
    let effective_mem = options.memory_bytes as u64;
    let config = index.config();
    let dim = config.dimension() as u64;
    let mean_id = shard.sampled_mean_id_bytes;
    let mean_meta = shard.sampled_mean_meta_bytes;
    // Resident `MemoryStore` holds per row: rotated vector (`dim * 4`), `CompactMeta`
    // (`tree_key + id + non-Tree-Key fields`, excluding `OpaquePayload`), `scatter_ids`
    // (`IdFrameEntry`), and `shard_locations` (`ShardLocation`).
    let per_row = dim
        .saturating_mul(4)
        .saturating_add(mean_meta)
        .saturating_add(mean_id.saturating_mul(2))
        .saturating_add(168);

    // Sparse matrix Vec headers held by `MemoryStore` (`scatter_shards`, `scatter_ids`,
    // and `shard_locations`).
    let scatter_units = u64::from(plan.scatter_units()).max(1);
    let total_shards = u64::from(shard.total_shards);
    let id_buckets = u64::from(shard.id_bucket_count());
    let matrix_headers = scatter_units
        .saturating_mul(total_shards)
        .saturating_mul(std::mem::size_of::<ShardRows>() as u64)
        .saturating_add(
            scatter_units
                .saturating_mul(id_buckets)
                .saturating_mul(std::mem::size_of::<Vec<IdFrameEntry>>() as u64),
        )
        .saturating_add(
            total_shards
                .saturating_mul(id_buckets)
                .saturating_mul(std::mem::size_of::<Vec<ShardLocation>>() as u64),
        );

    // `EncodedSegment` streams one frame at a time through a bounded 256 KiB `BufReader`
    // without buffering whole 64 MiB segments in memory.
    let scatter_conc = (options.parallelism.clamp(1, 16) as u64).min(scatter_units);
    let max_seg_bytes = snapshot
        .segments()
        .iter()
        .map(|s| s.bytes)
        .max()
        .unwrap_or(0);
    let avg_frame_bytes = descriptor.input().bytes() / items;
    let scatter_io_bytes = scatter_conc.saturating_mul(
        max_seg_bytes
            .min(SCATTER_IO_BUFFER_BYTES)
            .saturating_add(avg_frame_bytes),
    );

    // Account for resident leaf centroids, `MemoryStore` tree outputs (`leaf_parents` and
    // grouped level-2 nodes), plus concurrent intra-shard flat balanced Lloyd scratch.
    let min_leaf = u64::from(config.min_leaf_partition_entries()).max(1);
    let max_leaf = u64::from(config.max_leaf_partition_entries()).max(min_leaf);
    let avg_leaf_rows = min_leaf.saturating_add(max_leaf).div_ceil(2).max(1);
    let est_total_leaves = items.div_ceil(avg_leaf_rows).max(1);
    let leaf_centroid_bytes =
        est_total_leaves.saturating_mul(dim.saturating_mul(4).saturating_add(64));
    let leaf_parent_bytes = est_total_leaves.saturating_mul(8);
    let max_internal = u64::from(config.max_internal_partition_entries()).max(1);
    let level2_bytes = if est_total_leaves > max_internal {
        let avg_internal = max_internal.div_ceil(2).max(1);
        let est_l2 = est_total_leaves.div_ceil(avg_internal).max(1);
        est_l2
            .saturating_mul(dim.saturating_mul(4).saturating_add(64))
            .saturating_add(est_total_leaves.saturating_mul(8))
    } else {
        0
    };
    let refine_bytes = if descriptor.refinement_rounds() > 0 {
        let est_shards = total_shards.max(1);
        let conc_shards = (options.parallelism.clamp(1, 8) as u64).min(est_shards);
        let est_shard_rows = items.div_ceil(est_shards).max(1);
        let est_shard_leaves = est_shard_rows.div_ceil(min_leaf).max(1);
        let per_shard = est_shard_rows.saturating_mul(64).saturating_add(
            est_shard_leaves.saturating_mul(dim.saturating_mul(4).saturating_add(256)),
        );
        conc_shards.saturating_mul(per_shard)
    } else {
        0
    };

    let needed = items
        .saturating_mul(per_row)
        .saturating_add(plan_footprint as u64)
        .saturating_add(matrix_headers)
        .saturating_add(scatter_io_bytes)
        .saturating_add(leaf_centroid_bytes)
        .saturating_add(leaf_parent_bytes)
        .saturating_add(level2_bytes)
        .saturating_add(refine_bytes)
        .saturating_add(4096);
    needed <= effective_mem
}

// ============================================================================
// Split Intermediate Stage Storage: Resident `MemoryStore` & Checksummed `DiskStore`
// ============================================================================

/// Resident per-slot intermediate storage for zero-disk builds.
struct MemoryStore {
    scatter_ids: Vec<Mutex<Vec<Vec<IdFrameEntry>>>>,
    scatter_shards: Vec<Mutex<Vec<ShardRows>>>,
    shards: Vec<Mutex<Option<ShardState>>>,
    /// Per Coarse Shard, its [`shard_locations_by_bucket`] lists (empty for leafless shards).
    shard_locations: Vec<Mutex<Vec<Vec<ShardLocation>>>>,
    leaf_parents: Mutex<HashMap<u32, Vec<Option<PartitionKey>>>>,
    level2: Mutex<HashMap<(u32, u32), Vec<Level2Node>>>,
}

impl MemoryStore {
    fn new(scatter_units: u32, coarse_shards: u32) -> Self {
        Self {
            scatter_ids: slots(scatter_units as usize),
            scatter_shards: slots(scatter_units as usize),
            shards: slots(coarse_shards as usize),
            shard_locations: slots(coarse_shards as usize),
            leaf_parents: Mutex::new(HashMap::new()),
            level2: Mutex::new(HashMap::new()),
        }
    }
}

/// Checksummed, quota-tracked scratch files in one process-private spill directory.
///
/// All-to-all shuffles (`vec`, `ids`, `loc`) flow through bounded-fan-out [`SpillBuckets`]
/// (at most 64 simultaneous open FDs); derived tree outputs (`lpar-*`, `l2-*`) and final
/// `shard-*` / `centers-*` files unlink immediately on final consumption.
struct DiskStore {
    dir: PathBuf,
    quota: Arc<ScratchQuota>,
    vec_buckets: Mutex<Option<SpillBuckets>>,
    id_buckets: Mutex<Option<SpillBuckets>>,
    loc_buckets: Mutex<Option<SpillBuckets>>,
}

impl DiskStore {
    fn new(dir: PathBuf, scratch_bytes: u64, total_shards: u32, id_buckets: u32) -> Self {
        let quota = Arc::new(ScratchQuota::new(scratch_bytes));
        Self {
            // `vec` and `ids` stay open together during Scatter (`32 + 32 = 64` open FDs).
            vec_buckets: Mutex::new(Some(SpillBuckets::new(
                dir.clone(),
                "vec",
                total_shards,
                SCATTER_SPILL_FANOUT,
                Arc::clone(&quota),
            ))),
            id_buckets: Mutex::new(Some(SpillBuckets::new(
                dir.clone(),
                "ids",
                id_buckets,
                SCATTER_SPILL_FANOUT,
                Arc::clone(&quota),
            ))),
            // `loc` shares `id_buckets`'s `write_fanout` so both cursors yield identical leaf
            // batch ranges for lockstep `RecordBatchCursor` consumption.
            loc_buckets: Mutex::new(Some(SpillBuckets::new(
                dir.clone(),
                "loc",
                id_buckets,
                SCATTER_SPILL_FANOUT,
                Arc::clone(&quota),
            ))),
            dir,
            quota,
        }
    }

    fn key_path(&self, prefix: &str, idx: u32) -> PathBuf {
        self.dir.join(format!("{prefix}-{idx:06}.bin"))
    }

    fn level2_path(&self, tree: u32, group: u32) -> PathBuf {
        self.dir.join(format!("l2-{tree:06}-{group:06}.bin"))
    }

    /// Streams `shard-{s}` without buffering the raw file in memory and unlinks both
    /// `shard-{s}` and `centers-{s}` (`Leaves` is their final consumer).
    fn take_shard_state(&self, s: u32, manifest: &IndexManifest) -> Result<ShardState> {
        let c_path = self.key_path("centers", s);
        let centers_raw = read_checksummed_bytes(&c_path)?;
        let centers = decode_shard_centers(&centers_raw, manifest)?;
        if centers.is_empty() {
            remove_scratch_file(&c_path, &self.quota)?;
            return Ok(ShardState {
                rows: ShardRows::new(manifest.config().dimension()),
                leaves: Vec::new(),
            });
        }
        let s_path = self.key_path("shard", s);
        let state = read_checksummed_stream(&s_path, |r, body_len| {
            decode_shard_state_stream(centers, r, body_len, manifest)
        })?;
        remove_scratch_file(&s_path, &self.quota)?;
        remove_scratch_file(&c_path, &self.quota)?;
        Ok(state)
    }
}

enum StoreBackend {
    Memory(MemoryStore),
    Disk(DiskStore),
}

/// Unified local stage store hiding resident vs. spill mechanics behind stage-lifecycle
/// operations and uniform batch cursors.
struct StageStore {
    level2_parents: Mutex<HashMap<u32, Arc<HashMap<PartitionKey, PartitionKey>>>>,
    backend: StoreBackend,
}

impl StageStore {
    fn resident(scatter_units: u32, total_shards: u32) -> Self {
        Self {
            level2_parents: Mutex::new(HashMap::new()),
            backend: StoreBackend::Memory(MemoryStore::new(scatter_units, total_shards)),
        }
    }

    fn disk(dir: PathBuf, scratch_bytes: u64, total_shards: u32, id_buckets: u32) -> Self {
        Self {
            level2_parents: Mutex::new(HashMap::new()),
            backend: StoreBackend::Disk(DiskStore::new(
                dir,
                scratch_bytes,
                total_shards,
                id_buckets,
            )),
        }
    }

    const fn mode(&self) -> BuildMode {
        match self.backend {
            StoreBackend::Memory(_) => BuildMode::Resident,
            StoreBackend::Disk(_) => BuildMode::Spill,
        }
    }

    fn scratch_stats(&self) -> (u64, u64) {
        match &self.backend {
            StoreBackend::Memory(_) => (0, 0),
            StoreBackend::Disk(d) => (d.quota.written(), d.quota.peak()),
        }
    }

    fn put_scatter_run(
        &self,
        run: u32,
        manifest: &IndexManifest,
        seg: SegmentIngest,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        match &self.backend {
            StoreBackend::Memory(m) => {
                *slot_guard(&m.scatter_ids, run)? = seg.ids_by_bucket;
                *slot_guard(&m.scatter_shards, run)? = seg.rows_by_shard;
                Ok(())
            }
            StoreBackend::Disk(d) => {
                // Reuse one scratch buffer across buckets and shards to avoid duplicating
                // the scatter run in memory.
                let mut buf = ScratchWriter::new();
                {
                    let guard = lock_mutex(&d.id_buckets);
                    let buckets = guard.as_ref().ok_or_else(corrupt)?;
                    for (b, entries) in seg.ids_by_bucket.into_iter().enumerate() {
                        if entries.is_empty() {
                            continue;
                        }
                        buf.clear();
                        write_id_entries(&mut buf, &entries)?;
                        buckets.append(b as u32, run, 0, buf.as_bytes(), check)?;
                    }
                }
                {
                    let guard = lock_mutex(&d.vec_buckets);
                    let buckets = guard.as_ref().ok_or_else(corrupt)?;
                    for (s, rows) in seg.rows_by_shard.into_iter().enumerate() {
                        if rows.rows.is_empty() {
                            continue;
                        }
                        buf.clear();
                        write_shard_rows(&mut buf, manifest, &rows)?;
                        buckets.append(s as u32, run, s as u32, buf.as_bytes(), check)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Flushes top-level scatter spill writers so later stages do not share FDs with them.
    fn finish_scatter(&self) -> Result<()> {
        if let StoreBackend::Disk(d) = &self.backend {
            if let Some(b) = lock_mutex(&d.id_buckets).as_ref() {
                b.flush_and_close()?;
            }
            if let Some(b) = lock_mutex(&d.vec_buckets).as_ref() {
                b.flush_and_close()?;
            }
        }
        Ok(())
    }

    /// Opens a batch cursor over scattered `vec` rows routed by `map.remap`.
    fn open_vec_batches(
        &self,
        scatter_units: u32,
        map: &ShardMap,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<VecBatchCursor> {
        match &self.backend {
            StoreBackend::Memory(_) => {
                let mut src_by_dst: Vec<Vec<u32>> = vec![Vec::new(); map.remap.len()];
                for (orig, &dst) in map.remap.iter().enumerate() {
                    src_by_dst[dst as usize].push(orig as u32);
                }
                Ok(VecBatchCursor::Memory(Some(MemoryVecBatch {
                    scatter_units,
                    src_by_dst,
                })))
            }
            StoreBackend::Disk(d) => {
                let buckets = lock_mutex(&d.vec_buckets).take().ok_or_else(corrupt)?;
                Ok(VecBatchCursor::Disk(
                    buckets.into_cursor(Some(&map.remap), check)?,
                ))
            }
        }
    }

    fn put_shard_state(
        &self,
        s: u32,
        manifest: &IndexManifest,
        plan: &ShardPlan,
        mut state: ShardState,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        match &self.backend {
            StoreBackend::Memory(m) => {
                let locations = if state.leaves.is_empty() {
                    Vec::new()
                } else {
                    shard_locations_by_bucket(plan, &state)?
                };
                *slot_guard(&m.shard_locations, s)? = locations;
                *slot_guard(&m.shards, s)? = Some(state);
                Ok(())
            }
            StoreBackend::Disk(d) => {
                let (s_path, c_path) = (d.key_path("shard", s), d.key_path("centers", s));
                let centers_buf = encode_shard_centers(manifest, &state)?;
                write_checksummed_bytes(&c_path, &centers_buf, &d.quota, check)?;
                if state.leaves.is_empty() {
                    return Ok(());
                }
                let body_len = shard_body_len(manifest, &state)?;
                write_checksummed_stream(&s_path, body_len, &d.quota, check, |w| {
                    write_shard_body(w, manifest, &state)
                })?;
                // Drop rotated vectors (`dim * 4 * rows`) before allocating per-bucket
                // location lists to minimize peak shard memory.
                let _ = std::mem::take(&mut state.rows.vectors);
                let locations = shard_locations_by_bucket(plan, &state)?;
                let mut buf = ScratchWriter::new();
                let guard = lock_mutex(&d.loc_buckets);
                let buckets = guard.as_ref().ok_or_else(corrupt)?;
                for (b, list) in locations.into_iter().enumerate() {
                    if list.is_empty() {
                        continue;
                    }
                    buf.clear();
                    write_shard_locations(&mut buf, &list)?;
                    buckets.append(b as u32, s, 0, buf.as_bytes(), check)?;
                }
                Ok(())
            }
        }
    }

    /// Reclaims scatter rows in memory or flushes `loc` spill writers after `Leaves`.
    fn finish_leaves(&self) -> Result<()> {
        match &self.backend {
            StoreBackend::Memory(m) => {
                clear_slots(&m.scatter_shards);
                Ok(())
            }
            StoreBackend::Disk(d) => {
                if let Some(b) = lock_mutex(&d.loc_buckets).as_ref() {
                    b.flush_and_close()?;
                }
                Ok(())
            }
        }
    }

    /// Opens a batch cursor over Record-ID bucket inputs (`ids` + `loc`).
    fn open_record_batches(
        &self,
        id_buckets: u32,
        scatter_units: u32,
        leaf_shards: Arc<Vec<u32>>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<RecordBatchCursor> {
        match &self.backend {
            StoreBackend::Memory(_) => Ok(RecordBatchCursor::Memory(Some(MemoryRecordBatch {
                range: 0..id_buckets,
                scatter_units,
                leaf_shards,
            }))),
            StoreBackend::Disk(d) => {
                let ids = lock_mutex(&d.id_buckets).take().ok_or_else(corrupt)?;
                let loc = lock_mutex(&d.loc_buckets).take().ok_or_else(corrupt)?;
                Ok(RecordBatchCursor::Disk(Box::new((
                    ids.into_cursor(None, check)?,
                    loc.into_cursor(None, check)?,
                ))))
            }
        }
    }

    /// Reclaims resident Record-ID inputs once all `Records` units complete.
    fn finish_records(&self) {
        if let StoreBackend::Memory(m) = &self.backend {
            clear_slots(&m.scatter_ids);
            clear_slots(&m.shard_locations);
        }
    }

    fn read_shard_centers(
        &self,
        s: u32,
        manifest: &IndexManifest,
    ) -> Result<Vec<(TreeKey, TrainedCentroid)>> {
        match &self.backend {
            StoreBackend::Memory(m) => Ok(slot_guard(&m.shards, s)?
                .as_ref()
                .ok_or_else(corrupt)?
                .leaves
                .iter()
                .map(|l| (l.tree_key.clone(), l.centroid.clone()))
                .collect()),
            StoreBackend::Disk(d) => decode_shard_centers(
                &read_checksummed_bytes(&d.key_path("centers", s))?,
                manifest,
            ),
        }
    }

    fn take_shard_state(&self, s: u32, manifest: &IndexManifest) -> Result<ShardState> {
        match &self.backend {
            StoreBackend::Memory(m) => slot_guard(&m.shards, s)?.take().ok_or_else(corrupt),
            StoreBackend::Disk(d) => d.take_shard_state(s, manifest),
        }
    }

    fn put_leaf_parents(
        &self,
        shard: u32,
        parents: Vec<Option<PartitionKey>>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        match &self.backend {
            StoreBackend::Memory(m) => {
                lock_mutex(&m.leaf_parents).insert(shard, parents);
                Ok(())
            }
            StoreBackend::Disk(d) => {
                let mut w = ScratchWriter::with_capacity(4 + parents.len() * 8);
                write_leaf_parents(&mut w, &parents)?;
                write_checksummed_bytes(&d.key_path("lpar", shard), w.as_bytes(), &d.quota, check)?;
                Ok(())
            }
        }
    }

    fn take_leaf_parents(&self, shard: u32) -> Result<Vec<Option<PartitionKey>>> {
        match &self.backend {
            StoreBackend::Memory(m) => lock_mutex(&m.leaf_parents)
                .remove(&shard)
                .ok_or_else(corrupt),
            StoreBackend::Disk(d) => {
                let path = d.key_path("lpar", shard);
                let raw = read_checksummed_bytes(&path)?;
                let parents = decode_leaf_parents(&raw)?;
                remove_scratch_file(&path, &d.quota)?;
                Ok(parents)
            }
        }
    }

    fn put_level2(
        &self,
        tree: u32,
        group: u32,
        dim: usize,
        nodes: Vec<Level2Node>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        match &self.backend {
            StoreBackend::Memory(m) => {
                lock_mutex(&m.level2).insert((tree, group), nodes);
                Ok(())
            }
            StoreBackend::Disk(d) => {
                let mut w = ScratchWriter::new();
                write_level2(&mut w, dim, &nodes)?;
                write_checksummed_bytes(
                    &d.level2_path(tree, group),
                    w.as_bytes(),
                    &d.quota,
                    check,
                )?;
                Ok(())
            }
        }
    }

    fn level2_centroids(
        &self,
        tree: u32,
        group: u32,
        dim: usize,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        match &self.backend {
            StoreBackend::Memory(m) => Ok(lock_mutex(&m.level2)
                .get(&(tree, group))
                .ok_or_else(corrupt)?
                .iter()
                .map(|n| (n.partition, n.centroid.clone()))
                .collect()),
            StoreBackend::Disk(d) => {
                let raw = read_checksummed_bytes(&d.level2_path(tree, group))?;
                decode_level2_centroids(&raw, dim)
            }
        }
    }

    fn take_level2(&self, tree: u32, group: u32, dim: usize) -> Result<Vec<Level2Node>> {
        match &self.backend {
            StoreBackend::Memory(m) => lock_mutex(&m.level2)
                .remove(&(tree, group))
                .ok_or_else(corrupt),
            StoreBackend::Disk(d) => {
                let path = d.level2_path(tree, group);
                let raw = read_checksummed_bytes(&path)?;
                let nodes = decode_level2(&raw, dim)?;
                remove_scratch_file(&path, &d.quota)?;
                Ok(nodes)
            }
        }
    }

    fn put_level2_parents(&self, tree: u32, parents: HashMap<PartitionKey, PartitionKey>) {
        lock_mutex(&self.level2_parents).insert(tree, Arc::new(parents));
    }

    fn level2_parents(&self, tree: u32) -> Result<Arc<HashMap<PartitionKey, PartitionKey>>> {
        lock_mutex(&self.level2_parents)
            .get(&tree)
            .cloned()
            .ok_or_else(corrupt)
    }

    fn clear_level2_parents(&self) {
        lock_mutex(&self.level2_parents).clear();
    }

    /// Clears remaining resident state after all Build Units complete; disk scratch files
    /// have already been unlinked as each unit consumed them.
    fn finish_units(&self) {
        self.clear_level2_parents();
        if let StoreBackend::Memory(m) = &self.backend {
            clear_slots(&m.shards);
            lock_mutex(&m.leaf_parents).clear();
            lock_mutex(&m.level2).clear();
        }
    }
}

// ============================================================================
// Uniform Stage Batch Cursors (Resident & Spill)
// ============================================================================

struct MemoryVecBatch {
    scatter_units: u32,
    src_by_dst: Vec<Vec<u32>>,
}

enum VecBatch {
    Memory(MemoryVecBatch),
    Disk(SpillLeafBatch),
}

impl VecBatch {
    fn range(&self) -> Range<u32> {
        match self {
            Self::Memory(m) => 0..m.src_by_dst.len() as u32,
            Self::Disk(b) => b.range.clone(),
        }
    }

    fn take_rows(
        &self,
        store: &StageStore,
        shard: u32,
        manifest: &IndexManifest,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<ShardRows> {
        let mut rows = ShardRows::new(manifest.config().dimension());
        match (self, &store.backend) {
            (Self::Memory(batch), StoreBackend::Memory(m)) => {
                let src_shards = &batch.src_by_dst[shard as usize];
                if !src_shards.is_empty() {
                    for run in 0..batch.scatter_units {
                        if run.is_multiple_of(32) {
                            check()?;
                        }
                        for &src_s in src_shards {
                            let taken = {
                                let mut shards = slot_guard(&m.scatter_shards, run)?;
                                let slot = shards.get_mut(src_s as usize).ok_or_else(corrupt)?;
                                let dim = slot.dim;
                                std::mem::replace(slot, ShardRows::new(dim))
                            };
                            rows.append(taken);
                        }
                    }
                }
                Ok(rows)
            }
            (Self::Disk(batch), StoreBackend::Disk(d)) => {
                batch.consume_ordered(shard, &d.quota, check, |raw| {
                    decode_shard_slice(raw, manifest, &mut rows)
                })?;
                Ok(rows)
            }
            _ => Err(corrupt()),
        }
    }
}

enum VecBatchCursor {
    Memory(Option<MemoryVecBatch>),
    Disk(SpillGroupCursor),
}

impl VecBatchCursor {
    fn next_batch(&mut self, check: &dyn Fn() -> Result<()>) -> Result<Option<VecBatch>> {
        match self {
            Self::Memory(slot) => Ok(slot.take().map(VecBatch::Memory)),
            Self::Disk(cursor) => Ok(cursor.next_leaf_batch(check)?.map(VecBatch::Disk)),
        }
    }
}

struct MemoryRecordBatch {
    range: Range<u32>,
    scatter_units: u32,
    leaf_shards: Arc<Vec<u32>>,
}

enum RecordBatch {
    Memory(MemoryRecordBatch),
    Disk(SpillLeafBatch, SpillLeafBatch),
}

impl RecordBatch {
    fn range(&self) -> Range<u32> {
        match self {
            Self::Memory(m) => m.range.clone(),
            Self::Disk(ids, _) => ids.range.clone(),
        }
    }

    fn take_ids(
        &self,
        store: &StageStore,
        bucket: u32,
        out: &mut Vec<IdFrameEntry>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        match (self, &store.backend) {
            (Self::Memory(batch), StoreBackend::Memory(m)) => {
                for run in 0..batch.scatter_units {
                    let taken = std::mem::take(
                        slot_guard(&m.scatter_ids, run)?
                            .get_mut(bucket as usize)
                            .ok_or_else(corrupt)?,
                    );
                    if out.is_empty() {
                        *out = taken;
                    } else {
                        out.extend(taken);
                    }
                }
                Ok(())
            }
            (Self::Disk(ids, _), StoreBackend::Disk(d)) => {
                ids.consume_stream(bucket, &d.quota, check, |_, _, raw| {
                    decode_id_entries(raw, out)
                })
            }
            _ => Err(corrupt()),
        }
    }

    fn take_locations(
        &self,
        store: &StageStore,
        bucket: u32,
        visit: &mut dyn FnMut(u32, Vec<ShardLocation>) -> Result<()>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        match (self, &store.backend) {
            (Self::Memory(batch), StoreBackend::Memory(m)) => {
                for &s in batch.leaf_shards.iter() {
                    let list = std::mem::take(
                        slot_guard(&m.shard_locations, s)?
                            .get_mut(bucket as usize)
                            .ok_or_else(corrupt)?,
                    );
                    visit(s, list)?;
                }
                Ok(())
            }
            (Self::Disk(_, loc), StoreBackend::Disk(d)) => {
                loc.consume_stream(bucket, &d.quota, check, |shard_id, _, raw| {
                    visit(shard_id, decode_shard_locations(raw)?)
                })
            }
            _ => Err(corrupt()),
        }
    }

    /// Fails closed if an empty bucket omitted from the Unit Plan somehow has spill files.
    fn assert_empty_bucket(&self, bucket: u32) -> Result<()> {
        if let Self::Disk(ids, loc) = self
            && (!ids.files_for(bucket)?.is_empty() || !loc.files_for(bucket)?.is_empty())
        {
            return Err(corrupt());
        }
        Ok(())
    }
}

enum RecordBatchCursor {
    Memory(Option<MemoryRecordBatch>),
    Disk(Box<(SpillGroupCursor, SpillGroupCursor)>),
}

impl RecordBatchCursor {
    fn next_batch(&mut self, check: &dyn Fn() -> Result<()>) -> Result<Option<RecordBatch>> {
        match self {
            Self::Memory(slot) => Ok(slot.take().map(RecordBatch::Memory)),
            Self::Disk(pair) => {
                match (
                    pair.0.next_leaf_batch(check)?,
                    pair.1.next_leaf_batch(check)?,
                ) {
                    (Some(ids), Some(loc)) if ids.range == loc.range => {
                        Ok(Some(RecordBatch::Disk(ids, loc)))
                    }
                    (None, None) => Ok(None),
                    _ => Err(corrupt()),
                }
            }
        }
    }
}

// ============================================================================
// Local Unit Adapter
// ============================================================================

/// The local driver's [`UnitSource`]/[`UnitSink`] over [`StageStore`].
struct LocalUnits<'a> {
    store: &'a StageStore,
    manifest: &'a IndexManifest,
    record_batch: Option<&'a RecordBatch>,
    check: &'a (dyn Fn() -> Result<()> + Sync),
}

impl UnitSource for LocalUnits<'_> {
    fn bucket_ids(&self, bucket: u32, out: &mut Vec<IdFrameEntry>) -> Result<()> {
        self.record_batch
            .ok_or_else(corrupt)?
            .take_ids(self.store, bucket, out, self.check)
    }

    fn bucket_locations(
        &self,
        bucket: u32,
        visit: &mut dyn FnMut(u32, Vec<ShardLocation>) -> Result<()>,
    ) -> Result<()> {
        self.record_batch
            .ok_or_else(corrupt)?
            .take_locations(self.store, bucket, visit, self.check)
    }

    fn shard_centers(&self, shard: u32) -> Result<Vec<(TreeKey, TrainedCentroid)>> {
        self.store.read_shard_centers(shard, self.manifest)
    }

    fn take_shard_state(&self, shard: u32) -> Result<ShardState> {
        self.store.take_shard_state(shard, self.manifest)
    }

    fn take_leaf_parents(&self, shard: u32) -> Result<Vec<Option<PartitionKey>>> {
        self.store.take_leaf_parents(shard)
    }

    fn level2_centroids(
        &self,
        tree: u32,
        group: u32,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        self.store
            .level2_centroids(tree, group, self.manifest.config().dimension())
    }

    fn take_level2(&self, tree: u32, group: u32) -> Result<Vec<Level2Node>> {
        self.store
            .take_level2(tree, group, self.manifest.config().dimension())
    }

    fn level2_parents(&self, tree: u32) -> Result<Arc<HashMap<PartitionKey, PartitionKey>>> {
        self.store.level2_parents(tree)
    }
}

impl UnitSink for LocalUnits<'_> {
    fn put_leaf_parents(&self, shard: u32, parents: Vec<Option<PartitionKey>>) -> Result<()> {
        self.store.put_leaf_parents(shard, parents, self.check)
    }

    fn put_level2(&self, tree: u32, group: u32, nodes: Vec<Level2Node>) -> Result<()> {
        self.store.put_level2(
            tree,
            group,
            self.manifest.config().dimension(),
            nodes,
            self.check,
        )
    }

    fn put_level2_parents(
        &self,
        tree: u32,
        parents: HashMap<PartitionKey, PartitionKey>,
    ) -> Result<()> {
        self.store.put_level2_parents(tree, parents);
        Ok(())
    }
}

// ============================================================================
// Memory-Bounded Stage Concurrency Sizing
// ============================================================================

/// Inputs shared by the local driver's spill concurrency formulas.
#[derive(Clone, Copy)]
struct ConcurrencyLimits {
    dim: usize,
    mean_id_bytes: u64,
    mean_meta_bytes: u64,
    min_leaf: u32,
    refinement_rounds: u8,
    effective_mem: usize,
    parallelism: usize,
    mode: BuildMode,
}

impl ConcurrencyLimits {
    /// Concurrent scatter units within `effective_mem` for the plan's fixed unit size,
    /// live `ShardPlan` footprint, and sampled row metadata bytes.
    fn scatter(self, scatter_units: u32, segments_per_unit: usize, plan_footprint: usize) -> usize {
        let max_conc = self
            .parallelism
            .clamp(1, if self.mode.is_resident() { 16 } else { 8 });
        let by_memory = if self.mode.is_resident() {
            max_conc
        } else {
            let row_bytes = (self.dim as u64)
                .saturating_mul(4)
                .saturating_add(self.mean_meta_bytes)
                .saturating_add(256);
            let seg_bytes = SCATTER_SEGMENT_ROWS.saturating_mul(row_bytes).max(1);
            let unit_bytes = seg_bytes.saturating_mul(segments_per_unit.max(1) as u64);
            let avail = (self.effective_mem.saturating_sub(plan_footprint).max(1)) as u64;
            usize::try_from(avail / unit_bytes)
                .unwrap_or(usize::MAX)
                .max(1)
        };
        by_memory.min(max_conc).min(scatter_units as usize).max(1)
    }

    /// Concurrent `Leaves` construction tasks sized to actual maximum shard working bytes.
    fn leaves_build(
        self,
        max_shard_rows: u64,
        plan_footprint: usize,
        non_empty_shards: usize,
    ) -> usize {
        let cap = self.parallelism.clamp(1, 8).min(non_empty_shards.max(1));
        if self.mode.is_resident() || max_shard_rows == 0 {
            return cap;
        }
        let vec_bytes = (self.dim as u64).saturating_mul(4);
        let refine_per_row = if self.refinement_rounds > 0 {
            64_u64
        } else {
            0
        };
        let per_row = vec_bytes
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(96)
            .saturating_add(refine_per_row);
        let est_leaves = max_shard_rows
            .div_ceil(u64::from(self.min_leaf).max(1))
            .max(1);
        let leaf_bytes = est_leaves.saturating_mul(vec_bytes.saturating_add(256));
        let shard_bytes = max_shard_rows
            .saturating_mul(per_row)
            .saturating_add(leaf_bytes)
            .max(1);
        let avail = (self.effective_mem.saturating_sub(plan_footprint).max(1)) as u64;
        usize::try_from(avail / shard_bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, cap)
    }

    /// Concurrent `Records` emission units sized to actual maximum ID-bucket working bytes.
    fn records_emit(self, max_bucket_ids: u64) -> usize {
        let cap = self.parallelism.clamp(1, 8);
        if self.mode.is_resident() || max_bucket_ids == 0 {
            return cap;
        }
        let entry_bytes = self
            .mean_id_bytes
            .saturating_mul(4)
            .saturating_add(ID_BUCKET_ENTRY_OVERHEAD);
        let bucket_bytes = max_bucket_ids.saturating_mul(entry_bytes).max(1);
        let avail = (self.effective_mem as u64 / 2).max(1);
        usize::try_from(avail / bucket_bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, cap)
    }

    /// Concurrent `Leaves` emission units sized to streamed `ShardState` + encoded KV bytes.
    fn leaves_emit(self, max_shard_rows: u64) -> usize {
        let cap = self.parallelism.clamp(1, 8);
        if self.mode.is_resident() || max_shard_rows == 0 {
            return cap;
        }
        let state_per_row = (self.dim as u64)
            .saturating_mul(4)
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(96);
        let kv_per_row = ((self.dim as u64).div_ceil(8))
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(96);
        let shard_bytes = max_shard_rows
            .saturating_mul(state_per_row.saturating_add(kv_per_row))
            .max(1);
        usize::try_from((self.effective_mem as u64) / shard_bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, cap)
    }
}

// ============================================================================
// Pipeline Orchestration (`PipelineContext` & `EmitContext`)
// ============================================================================

/// Shared immutable execution state for one local driver attempt.
///
/// `BuildPlan` and `ShardPlan` are passed into construction stages and dropped before
/// emission so their coarse centers do not stay pinned in memory.
struct PipelineContext<B: Backend> {
    control: OperationOptions,
    admission: CpuAdmission<B>,
    manifest: IndexManifest,
    kernel: Arc<VectorKernel>,
    snapshot: InputSnapshot,
    store: StageStore,
    /// Per destination Coarse Shard, its final leaves' `(Tree Key, leaf count)` runs.
    leaf_tree_runs: Vec<Mutex<Vec<(TreeKey, u32)>>>,
    hard_limits: HardLimits,
    sample_items: usize,
    refinement_rounds: u8,
    effective_mem: usize,
    graph_memory_bytes: usize,
    parallelism: usize,
    scatter_units: u32,
    id_buckets: u32,
    limits: ConcurrencyLimits,
}

/// Shared immutable state across all Build Units in one epoch's emission phase.
struct EmitContext<B: Backend> {
    ctx: Arc<PipelineContext<B>>,
    units: Arc<UnitPlan>,
    trees: Arc<Vec<TreeKey>>,
    graph_budget: Arc<GraphMemoryBudget>,
}

impl<B: Backend> PipelineContext<B> {
    #[expect(
        clippy::too_many_arguments,
        reason = "binds the attempt context, snapshot, spill dir, plan sizing, and worker options"
    )]
    fn new(
        bulk: &BulkContext<'_, B>,
        manifest: &IndexManifest,
        snapshot: InputSnapshot,
        scatter_units: u32,
        shard: &ShardPlan,
        spill_dir: Option<PathBuf>,
        descriptor: &BuildDescriptor,
        options: &BulkWorkerOptions,
    ) -> Result<Arc<Self>> {
        let id_buckets = shard.id_bucket_count();
        let store = match spill_dir {
            None => StageStore::resident(scatter_units, shard.total_shards),
            Some(dir) => {
                StageStore::disk(dir, options.scratch_bytes, shard.total_shards, id_buckets)
            }
        };
        let parallelism = options.parallelism.max(1);
        let limits = ConcurrencyLimits {
            dim: manifest.config().dimension(),
            mean_id_bytes: shard.sampled_mean_id_bytes,
            mean_meta_bytes: shard.sampled_mean_meta_bytes,
            min_leaf: manifest.config().min_leaf_partition_entries(),
            refinement_rounds: descriptor.refinement_rounds(),
            effective_mem: options.memory_bytes,
            parallelism,
            mode: store.mode(),
        };
        Ok(Arc::new(Self {
            control: bulk.options().clone(),
            admission: bulk.cpu_admission(),
            manifest: manifest.clone(),
            kernel: manifest.vector_kernel_arc()?,
            snapshot,
            store,
            leaf_tree_runs: slots(shard.total_shards as usize),
            hard_limits: bulk.backend().hard_limits(),
            sample_items: descriptor.options().sample_items,
            refinement_rounds: descriptor.refinement_rounds(),
            effective_mem: options.memory_bytes,
            graph_memory_bytes: options.graph_memory_bytes,
            parallelism,
            scatter_units,
            id_buckets,
            limits,
        }))
    }

    async fn spawn_cpu<T: Send + 'static>(
        &self,
        work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        crate::runtime::check_control(&self.control)?;
        crate::runtime::compute::controlled_compute(
            self.control.clone(),
            self.admission.clone(),
            work,
        )
        .await
    }

    /// Runs a CPU stage on the blocking pool, one unit per `spawn_cpu`.
    async fn drive_cpu_stage<T, F>(
        self: &Arc<Self>,
        unit_count: u32,
        concurrency: usize,
        work: F,
    ) -> Result<Vec<T>>
    where
        T: Send + 'static,
        F: Fn(u32, &(dyn Fn() -> Result<()> + Sync)) -> Result<T> + Send + Sync + 'static,
    {
        let work = Arc::new(work);
        let ctx = Arc::clone(self);
        drive_local_stage(&self.control, unit_count, concurrency, move |unit| {
            let (ctx, work) = (Arc::clone(&ctx), Arc::clone(&work));
            async move {
                ctx.spawn_cpu(move |ctrl| work(unit, &|| crate::runtime::check_control(ctrl)))
                    .await
            }
        })
        .await
    }

    /// Scatters input segments into Coarse Shards and Record-ID buckets, returning each
    /// unit's `(per-shard rows, per-bucket IDs)`.
    async fn run_scatter_stage(
        self: &Arc<Self>,
        plan: Arc<BuildPlan>,
        shard: Arc<ShardPlan>,
        scatter_conc: usize,
    ) -> Result<Vec<(Vec<u64>, Vec<u64>)>> {
        let ctx = Arc::clone(self);
        let counts = self
            .drive_cpu_stage(self.scatter_units, scatter_conc, move |unit, check| {
                let seg = ingest_segment_range(
                    &ctx.snapshot,
                    plan.segment_range(unit)?,
                    &ctx.manifest,
                    &ctx.kernel,
                    &shard,
                    ctx.hard_limits,
                    check,
                )?;
                let counts = (
                    seg.rows_by_shard
                        .iter()
                        .map(|r| r.rows.len() as u64)
                        .collect(),
                    seg.ids_by_bucket.iter().map(|b| b.len() as u64).collect(),
                );
                ctx.store.put_scatter_run(unit, &ctx.manifest, seg, check)?;
                Ok(counts)
            })
            .await?;
        let ctx = Arc::clone(self);
        self.spawn_cpu(move |_| ctx.store.finish_scatter()).await?;
        Ok(counts)
    }

    /// Builds and refines leaves for every non-empty destination Coarse Shard, skipping
    /// empty shards cleanly in both resident and spill modes.
    async fn run_leaves_stage(
        self: &Arc<Self>,
        shard: Arc<ShardPlan>,
        map: Arc<ShardMap>,
        leaf_conc: usize,
    ) -> Result<()> {
        let (ctx_c, map_c) = (Arc::clone(self), Arc::clone(&map));
        let cursor = Arc::new(Mutex::new(
            self.spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                ctx_c
                    .store
                    .open_vec_batches(ctx_c.scatter_units, &map_c, &check)
            })
            .await?,
        ));
        loop {
            let cursor_c = Arc::clone(&cursor);
            let batch = self
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    lock_mutex(&cursor_c).next_batch(&check)
                })
                .await?;
            let Some(batch) = batch else {
                break;
            };
            let active_shards: Vec<u32> = batch
                .range()
                .filter(|&s| map.shard_rows[s as usize] > 0)
                .collect();
            if active_shards.is_empty() {
                continue;
            }
            let active_shards = Arc::new(active_shards);
            let batch = Arc::new(batch);
            let (ctx_c, shard_c, batch_c, active_c) = (
                Arc::clone(self),
                Arc::clone(&shard),
                Arc::clone(&batch),
                Arc::clone(&active_shards),
            );
            self.drive_cpu_stage(active_shards.len() as u32, leaf_conc, move |i, check| {
                let s = active_c[i as usize];
                let rows = batch_c.take_rows(&ctx_c.store, s, &ctx_c.manifest, check)?;
                let intra_shard_parallelism = (ctx_c.parallelism / leaf_conc.max(1)).max(1);
                let (state, runs) = build_shard(
                    &ctx_c.manifest,
                    &ctx_c.kernel,
                    ctx_c.sample_items,
                    ctx_c.refinement_rounds,
                    intra_shard_parallelism,
                    rows,
                    check,
                )?;
                *slot_guard(&ctx_c.leaf_tree_runs, s)? = runs;
                ctx_c
                    .store
                    .put_shard_state(s, &ctx_c.manifest, &shard_c, state, check)
            })
            .await?;
        }
        let ctx = Arc::clone(self);
        self.spawn_cpu(move |_| ctx.store.finish_leaves()).await
    }

    /// Runs every Build Unit in dependency order and returns their receipts.
    async fn run_units(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        units: Arc<UnitPlan>,
        leaf_shards: Arc<Vec<u32>>,
        records_conc: usize,
        leaves_emit_conc: usize,
    ) -> Result<Vec<UnitReceipt>> {
        let emit = Arc::new(EmitContext {
            ctx: Arc::clone(self),
            trees: units.bind(&self.manifest)?,
            units,
            graph_budget: Arc::new(GraphMemoryBudget::new(self.graph_memory_bytes)),
        });
        let of = |pred: fn(&UnitKind) -> bool| -> Vec<u32> {
            emit.units
                .units()
                .iter()
                .filter(|u| pred(&u.kind))
                .map(|u| u.id)
                .collect()
        };
        let mut receipts = Vec::with_capacity(emit.units.units().len());

        // Wave 0a: Records over uniform resident or lockstep spill batches.
        receipts.extend(emit.run_records(env, leaf_shards, records_conc).await?);
        self.store.finish_records();

        let full = self.parallelism;
        let schedule: [(Vec<u32>, usize, usize, bool); 5] = [
            (
                of(|k| matches!(k, UnitKind::HeavyTree { .. } | UnitKind::Level2Plan { .. })),
                1,
                full,
                false,
            ),
            (
                of(|k| matches!(k, UnitKind::LightTrees { .. })),
                full.min(8),
                1,
                false,
            ),
            (
                of(|k| matches!(k, UnitKind::TreeTop { .. })),
                1,
                full,
                false,
            ),
            (
                of(|k| matches!(k, UnitKind::Level2Emit { .. })),
                1,
                full,
                true,
            ),
            (
                of(|k| matches!(k, UnitKind::Leaves { .. })),
                leaves_emit_conc,
                1,
                false,
            ),
        ];
        for (ids, concurrency, unit_parallelism, clear_l2_parents) in schedule {
            receipts.extend(
                emit.drive_units(env, ids, concurrency, unit_parallelism)
                    .await?,
            );
            if clear_l2_parents {
                self.store.clear_level2_parents();
            }
        }
        self.store.finish_units();
        Ok(receipts)
    }
}

impl<B: Backend> EmitContext<B> {
    /// Runs `ids` through one shared commit pipeline, returning each unit's receipt.
    async fn drive_units(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        ids: Vec<u32>,
        concurrency: usize,
        unit_parallelism: usize,
    ) -> Result<Vec<UnitReceipt>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let (pipeline, sender) = ChunkCommitPipeline::new(env);
        let eff_conc = concurrency.min(ids.len()).max(1);
        let records_batch =
            records_per_batch(&self.ctx.snapshot, self.ctx.effective_mem / eff_conc);
        let outputs = self
            .run_unit_batch(
                ids,
                eff_conc,
                unit_parallelism,
                records_batch,
                &sender,
                None,
            )
            .await;
        drop(sender);
        let outputs = pipeline.finish(outputs).await?;
        Ok(outputs
            .into_iter()
            .map(|(unit, tally)| tally.into_receipt(env.fence, unit))
            .collect())
    }

    /// Runs all `Records` units over resident or lockstep spill batches while keeping one
    /// commit pipeline hot across batches.
    async fn run_records(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        leaf_shards: Arc<Vec<u32>>,
        records_conc: usize,
    ) -> Result<Vec<UnitReceipt>> {
        let mut bucket_to_unit: HashMap<u32, u32> = HashMap::new();
        for spec in self.units.units() {
            if let UnitKind::Records { bucket } = spec.kind {
                bucket_to_unit.insert(bucket, spec.id);
            }
        }
        if bucket_to_unit.is_empty() {
            return Ok(Vec::new());
        }
        let ctx_c = Arc::clone(&self.ctx);
        let cursor = Arc::new(Mutex::new(
            self.ctx
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    ctx_c.store.open_record_batches(
                        ctx_c.id_buckets,
                        ctx_c.scatter_units,
                        leaf_shards,
                        &check,
                    )
                })
                .await?,
        ));
        let (pipeline, sender) = ChunkCommitPipeline::new(env);
        let eff_conc = records_conc.min(bucket_to_unit.len()).max(1);
        let records_batch =
            records_per_batch(&self.ctx.snapshot, self.ctx.effective_mem / eff_conc);
        let mut all_tallies = Vec::with_capacity(bucket_to_unit.len());
        let body: Result<Vec<(u32, UnitTally)>> = async {
            loop {
                let cursor_c = Arc::clone(&cursor);
                let batch = self
                    .ctx
                    .spawn_cpu(move |ctrl| {
                        let check = || crate::runtime::check_control(ctrl);
                        lock_mutex(&cursor_c).next_batch(&check)
                    })
                    .await?;
                let Some(batch) = batch else {
                    break;
                };
                let mut batch_units = Vec::new();
                for b in batch.range() {
                    if let Some(&unit_id) = bucket_to_unit.get(&b) {
                        batch_units.push(unit_id);
                    } else {
                        batch.assert_empty_bucket(b)?;
                    }
                }
                let batch = Arc::new(batch);
                let tallies = self
                    .run_unit_batch(
                        batch_units,
                        eff_conc,
                        1,
                        records_batch,
                        &sender,
                        Some(batch),
                    )
                    .await?;
                all_tallies.extend(tallies);
            }
            Ok(all_tallies)
        }
        .await;
        drop(sender);
        let outputs = pipeline.finish(body).await?;
        Ok(outputs
            .into_iter()
            .map(|(unit, tally)| tally.into_receipt(env.fence, unit))
            .collect())
    }

    /// Executes one batch of unit IDs onto an existing `ChunkCommitSender`.
    async fn run_unit_batch(
        self: &Arc<Self>,
        ids: Vec<u32>,
        concurrency: usize,
        unit_parallelism: usize,
        records_batch: usize,
        sender: &ChunkCommitSender,
        record_batch: Option<Arc<RecordBatch>>,
    ) -> Result<Vec<(u32, UnitTally)>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let ids = Arc::new(ids);
        let emit = Arc::clone(self);
        let sender = sender.clone();
        drive_local_stage(&self.ctx.control, ids.len() as u32, concurrency, move |i| {
            let emit = Arc::clone(&emit);
            let sender = sender.clone();
            let record_batch = record_batch.clone();
            let unit = ids[i as usize];
            async move {
                let emit_c = Arc::clone(&emit);
                emit.ctx
                    .spawn_cpu(move |ctrl| {
                        let check = || crate::runtime::check_control(ctrl);
                        let spec = emit_c.units.unit(unit)?;
                        let unit_ctx = UnitContext {
                            manifest: &emit_c.ctx.manifest,
                            kernel: &emit_c.ctx.kernel,
                            units: &emit_c.units,
                            trees: &emit_c.trees,
                            hard_limits: emit_c.ctx.hard_limits,
                            sample_items: emit_c.ctx.sample_items,
                            parallelism: unit_parallelism,
                            graph_budget: &emit_c.graph_budget,
                            records_per_batch: records_batch,
                            snapshot: &emit_c.ctx.snapshot,
                        };
                        let local = LocalUnits {
                            store: &emit_c.ctx.store,
                            manifest: &emit_c.ctx.manifest,
                            record_batch: record_batch.as_deref(),
                            check: &check,
                        };
                        let tally =
                            run_unit_body(&unit_ctx, spec.kind, &local, &local, &sender, &check)?;
                        Ok((unit, tally))
                    })
                    .await
            }
        })
        .await
    }
}

/// Opens and verifies the immutable `InputSnapshot` and builds its deterministic Build Plan.
async fn open_snapshot_and_plan<B: Backend>(
    bulk: &BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
) -> Result<(InputSnapshot, Arc<BuildPlan>, Arc<ShardPlan>)> {
    let desc = descriptor.clone();
    let manifest = index.clone();
    let memory_bytes = options.memory_bytes;
    let parallelism = options.parallelism.max(1);
    bulk.compute(move |control| {
        let check = || crate::runtime::check_control(control);
        let snap = InputSnapshot::open(
            desc.source(),
            manifest.config().clone(),
            desc.input().clone(),
        )?;
        let plan = super::bulk_primitives::build_plan(
            &snap,
            &manifest,
            &desc,
            memory_bytes,
            parallelism,
            &check,
        )?;
        let shard = plan.bind(&manifest, &desc)?;
        Ok((snap, Arc::new(plan), shard))
    })
    .await
}

/// Runs the local driver: plans, selects resident vs. spill mode, runs pure stages, claims
/// an epoch, executes every Build Unit, and publishes.
///
/// Terminal unit failures are recorded under the claimed epoch; pure-stage failures are
/// returned without being persisted. Any spill directory is removed before returning.
pub(crate) async fn run_pipeline<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
) -> Result<(IndexManifest, BulkBuildReport)> {
    // Reject an unusable transaction budget before any stage runs.
    effective_budget(
        bulk.backend().admission_budget(),
        options.max_txn_mutations,
        options.max_txn_bytes,
    )?;

    let plan_start = Instant::now();
    let (snapshot, plan, shard) = open_snapshot_and_plan(bulk, index, descriptor, options).await?;
    let plan_elapsed = plan_start.elapsed();
    let plan_footprint = plan.footprint_bytes(&shard);

    let resident = fits_in_memory(
        index,
        descriptor,
        &snapshot,
        &plan,
        &shard,
        plan_footprint,
        options,
    );
    let scratch = if resident {
        None
    } else {
        let root = options
            .workspace
            .clone()
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let id = index.logical_index_id();
        Some(bulk.blocking(move || ScratchDir::create(&root, id)).await?)
    };
    let spill_dir = scratch
        .as_ref()
        .and_then(ScratchDir::path)
        .map(Path::to_path_buf);

    let scatter_units = plan.scatter_units();
    let segments_per_unit = plan.segment_range(0).map_or(1, |r| r.len());
    let ctx = PipelineContext::new(
        bulk,
        index,
        snapshot,
        scatter_units,
        &shard,
        spill_dir,
        descriptor,
        options,
    )?;

    let mut result = run_pipeline_body(
        bulk,
        ctx,
        index,
        descriptor,
        options,
        plan,
        shard,
        plan_footprint,
        segments_per_unit,
        plan_elapsed,
    )
    .await;
    if let Some(scratch) = scratch {
        let removed = bulk.blocking(move || scratch.remove_now()).await;
        if let (Ok(_), Err(error)) = (&result, removed) {
            result = Err(error);
        }
    }
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs the pipeline body inside the `ScratchDir` cleanup guard"
)]
async fn run_pipeline_body<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    ctx: Arc<PipelineContext<B>>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
    plan: Arc<BuildPlan>,
    shard: Arc<ShardPlan>,
    plan_footprint: usize,
    segments_per_unit: usize,
    plan_elapsed: std::time::Duration,
) -> Result<(IndexManifest, BulkBuildReport)> {
    let mut report = BulkBuildReport {
        in_memory_mode: ctx.store.mode().is_resident(),
        rotation_seed: *index.rotation_seed(),
        plan: plan_elapsed,
        ..BulkBuildReport::default()
    };

    let scatter_conc = ctx
        .limits
        .scatter(ctx.scatter_units, segments_per_unit, plan_footprint);
    let ingest_start = Instant::now();
    let counts = ctx
        .run_scatter_stage(Arc::clone(&plan), Arc::clone(&shard), scatter_conc)
        .await?;
    report.ingest = ingest_start.elapsed();

    let construct_start = Instant::now();
    let (map, units) = {
        let (ctx_c, plan_c, shard_c) = (Arc::clone(&ctx), Arc::clone(&plan), Arc::clone(&shard));
        let map = Arc::new(
            ctx.spawn_cpu(move |_| {
                let mut rows = vec![0_u64; shard_c.total_shards as usize];
                let mut ids = vec![0_u64; shard_c.id_bucket_count() as usize];
                for (r, b) in &counts {
                    for (acc, n) in rows.iter_mut().zip(r).chain(ids.iter_mut().zip(b)) {
                        *acc = acc.checked_add(*n).ok_or_else(corrupt)?;
                    }
                }
                ShardMap::build(
                    &plan_c,
                    &shard_c,
                    &ctx_c.manifest,
                    &ctx_c.kernel,
                    &rows,
                    ids,
                )
            })
            .await?,
        );
        let max_shard_rows = map.shard_rows.iter().copied().max().unwrap_or(0);
        let non_empty_shards = map.leaf_shards().count();
        let leaf_conc = ctx
            .limits
            .leaves_build(max_shard_rows, plan_footprint, non_empty_shards);
        ctx.run_leaves_stage(Arc::clone(&shard), Arc::clone(&map), leaf_conc)
            .await?;

        let (ctx_c, map_c, plan_c, shard_c) = (
            Arc::clone(&ctx),
            Arc::clone(&map),
            Arc::clone(&plan),
            Arc::clone(&shard),
        );
        let units = ctx
            .spawn_cpu(move |ctrl| {
                let runs: Vec<Vec<(TreeKey, u32)>> = ctx_c
                    .leaf_tree_runs
                    .iter()
                    .map(|slot| std::mem::take(&mut *lock_mutex(slot)))
                    .collect();
                UnitPlanData::build(
                    &plan_c,
                    &shard_c,
                    &map_c,
                    &runs,
                    &ctx_c.manifest,
                    &ctx_c.kernel,
                    ctx_c.sample_items,
                    ctx_c.parallelism,
                    &|| crate::runtime::check_control(ctrl),
                )
            })
            .await?;
        (map, Arc::new(units))
    };
    // Release `BuildPlan` + `ShardPlan` before emission.
    drop(plan);
    drop(shard);
    report.construct = construct_start.elapsed();

    let max_bucket_ids = map.bucket_ids.iter().copied().max().unwrap_or(0);
    let max_shard_rows = map.shard_rows.iter().copied().max().unwrap_or(0);
    let records_conc = ctx.limits.records_emit(max_bucket_ids);
    let leaves_emit_conc = ctx.limits.leaves_emit(max_shard_rows);
    let leaf_shards = Arc::new(map.leaf_shards().collect::<Vec<_>>());
    drop(map);

    let fence = claim_epoch(bulk, index, descriptor, &units).await?;
    let emit_start = Instant::now();
    let env = StageEnv::new(bulk, index, fence, options)?;
    let receipts = match ctx
        .run_units(&env, units, leaf_shards, records_conc, leaves_emit_conc)
        .await
    {
        Ok(receipts) => receipts,
        Err(error) => {
            record_failure(bulk, index, fence, error.kind()).await;
            return Err(error);
        }
    };
    report.emit = emit_start.elapsed();

    let publish_start = Instant::now();
    let (active, totals) =
        super::super::bulk_publish::publish_receipts(bulk, index, descriptor, receipts).await?;
    report.publish = publish_start.elapsed();
    report.records = totals.records;
    report.trees = totals.trees;
    report.partitions = totals.partitions;
    report.entries = totals.entries;
    let (written, peak) = ctx.store.scratch_stats();
    report.scratch_written_bytes = written;
    report.peak_scratch_bytes = peak;
    Ok((active, report))
}

// ============================================================================
// Stage Executor
// ============================================================================

/// Runs units `0..unit_count` across `concurrency` local tasks, returning outputs in unit
/// order. Progress is not resumable at unit granularity: a restart begins a fresh epoch.
async fn drive_local_stage<T, F, Fut>(
    control: &OperationOptions,
    unit_count: u32,
    concurrency: usize,
    work: F,
) -> Result<Vec<T>>
where
    T: Send + 'static,
    F: Fn(u32) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<T>> + Send + 'static,
{
    let work = Arc::new(work);
    let next_unit = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let mut tasks = tokio::task::JoinSet::<Result<Vec<(u32, T)>>>::new();
    for _ in 0..concurrency.max(1).min(unit_count as usize) {
        let (counter, control, work) = (Arc::clone(&next_unit), control.clone(), Arc::clone(&work));
        tasks.spawn(async move {
            let mut local_done = Vec::new();
            loop {
                crate::runtime::check_control(&control)?;
                let u = counter.fetch_add(1, Ordering::Relaxed);
                if u >= unit_count {
                    return Ok(local_done);
                }
                local_done.push((u, work(u).await?));
            }
        });
    }
    let mut results = Vec::with_capacity(unit_count as usize);
    while let Some(res) = tasks.join_next().await {
        results.extend(res.map_err(|e| Error::with_source(ErrorKind::Other, e))??);
    }
    results.sort_unstable_by_key(|(u, _)| *u);
    Ok(results.into_iter().map(|(_, out)| out).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bulk::sharded::ShardLeaf;

    fn sample_shard_state() -> (IndexManifest, ShardPlan, ShardState) {
        let manifest = IndexManifest::new(
            crate::storage::values::IndexLifecycle::Building,
            crate::api::LogicalIndexId::new(1).unwrap(),
            crate::api::IndexConfig::new(2, crate::api::Metric::L2).unwrap(),
            [9; 32],
        )
        .unwrap();
        let tk = TreeKey::encode(&[], &[]).unwrap();
        let mut rows = ShardRows::new(2);
        rows.push_packed(
            tk.clone(),
            bytes::Bytes::from_static(b"a"),
            bytes::Bytes::new(),
            &[1.0, 0.0],
        );
        let state = ShardState {
            rows,
            leaves: vec![ShardLeaf {
                tree_key: tk,
                centroid: TrainedCentroid::new(vec![1.0, 0.0], 0.0).unwrap(),
                members: vec![0],
            }],
        };
        let plan = ShardPlan {
            id_bounds: vec![bytes::Bytes::from_static(b"m")],
            heavy_trees: Vec::new(),
            light_shard_start: 0,
            light_shard_count: 1,
            total_shards: 1,
            sampled_mean_id_bytes: 1,
            sampled_mean_meta_bytes: 1,
        };
        (manifest, plan, state)
    }

    #[test]
    fn resident_and_disk_stores_take_shard_once_and_reclaim_scratch() {
        let ok = || Ok(());
        let (manifest, plan, state) = sample_shard_state();

        // Resident store takes a shard once and fails closed on a second take.
        let mem = StageStore::resident(1, 1);
        mem.put_shard_state(0, &manifest, &plan, state, &ok)
            .unwrap();
        assert_eq!(
            mem.take_shard_state(0, &manifest).unwrap().rows.rows.len(),
            1
        );
        assert_eq!(
            mem.take_shard_state(0, &manifest).err().unwrap().kind(),
            ErrorKind::Corruption
        );

        // Disk store streams `shard-*`, unlinks both `shard-*` and `centers-*` on take, and
        // releases all quota once consumed.
        let dir = tempfile::tempdir().unwrap();
        let disk = StageStore::disk(dir.path().to_path_buf(), 64 * 1024, 1, 2);
        let (_, _, disk_state) = sample_shard_state();
        disk.put_shard_state(0, &manifest, &plan, disk_state, &ok)
            .unwrap();
        let taken = disk.take_shard_state(0, &manifest).unwrap();
        assert_eq!(taken.rows.rows.len(), 1);
        assert_eq!(taken.leaves.len(), 1);
        assert_eq!(
            disk.take_shard_state(0, &manifest).err().unwrap().kind(),
            ErrorKind::Backend
        );

        // Missing `shard-*` for a non-empty `centers-*` fails closed as `Corruption`.
        let dir2 = tempfile::tempdir().unwrap();
        let disk2 = StageStore::disk(dir2.path().to_path_buf(), 64 * 1024, 1, 2);
        let (_, _, state2) = sample_shard_state();
        disk2
            .put_shard_state(0, &manifest, &plan, state2, &ok)
            .unwrap();
        fs::remove_file(dir2.path().join("shard-000000.bin")).unwrap();
        assert_eq!(
            disk2.take_shard_state(0, &manifest).err().unwrap().kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn disk_store_spills_and_reclaims_leaf_parents_and_level2() {
        let ok = || Ok(());
        let dir = tempfile::tempdir().unwrap();
        let store = StageStore::disk(dir.path().to_path_buf(), 64 * 1024, 2, 2);

        let parents = vec![Some(PartitionKey::new(10).unwrap()), None];
        store.put_leaf_parents(0, parents.clone(), &ok).unwrap();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        assert_eq!(store.take_leaf_parents(0).unwrap(), parents);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

        let nodes = vec![Level2Node {
            partition: PartitionKey::new(20).unwrap(),
            centroid: TrainedCentroid::new(vec![1.0, 2.0], 0.5).unwrap(),
            children: vec![PartitionKey::new(2).unwrap(), PartitionKey::new(3).unwrap()],
        }];
        store.put_level2(0, 1, 2, nodes.clone(), &ok).unwrap();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        let centroids = store.level2_centroids(0, 1, 2).unwrap();
        assert_eq!(centroids.len(), 1);
        assert_eq!(centroids[0].0, nodes[0].partition);
        // `TreeTop` reads centroids without removing the spill file; `Level2Emit` consumes it.
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        let taken = store.take_level2(0, 1, 2).unwrap();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].children, nodes[0].children);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        let (written, peak) = store.scratch_stats();
        assert!(written > 0 && peak > 0);
    }

    #[test]
    fn spill_stage_concurrencies_scale_with_actual_shard_bucket_and_metadata_bytes() {
        let mib = 1024 * 1024;
        for (units, spu, mem, par) in [
            (3_125, 32, 512 * mib, 8),
            (3_125, 32, 128 * mib, 8),
            (4, 1, 128 * mib, 8),
            (2_500, 2, 512 * mib, 8),
        ] {
            let limits = ConcurrencyLimits {
                dim: 768,
                mean_id_bytes: 16,
                mean_meta_bytes: 0,
                min_leaf: 64,
                refinement_rounds: 4,
                effective_mem: mem,
                parallelism: par,
                mode: BuildMode::Spill,
            };
            let conc = limits.scatter(units, spu, 0);
            assert!(conc >= 1 && conc <= units as usize);
            assert!(conc == 1 || conc * spu * (16_384 * (768 * 4 + 256)) <= mem);
        }

        // Wide string metadata reduces spill scatter concurrency on low-dimensional schemas.
        let wide_limits = ConcurrencyLimits {
            dim: 4,
            mean_id_bytes: 16,
            mean_meta_bytes: 2_048,
            min_leaf: 64,
            refinement_rounds: 0,
            effective_mem: 64 * mib,
            parallelism: 8,
            mode: BuildMode::Spill,
        };
        assert!(wide_limits.scatter(16, 1, 0) < 8);

        // Large shards and buckets clamp concurrency under tight memory; ample memory stays full.
        let tight = ConcurrencyLimits {
            dim: 768,
            mean_id_bytes: 16,
            mean_meta_bytes: 32,
            min_leaf: 64,
            refinement_rounds: 4,
            effective_mem: 512 * mib,
            parallelism: 8,
            mode: BuildMode::Spill,
        };
        assert_eq!(tight.leaves_build(152_588, 192 * mib, 65_536), 1);
        assert_eq!(tight.leaves_emit(152_588), 1);
        assert!(tight.records_emit(600_000) <= 2);

        let ample = ConcurrencyLimits {
            effective_mem: 16 * 1024 * mib,
            ..tight
        };
        assert_eq!(ample.leaves_build(16_384, 32 * mib, 6_104), 8);
        assert_eq!(ample.records_emit(16_384), 8);
        assert_eq!(ample.leaves_emit(16_384), 8);
    }
}
