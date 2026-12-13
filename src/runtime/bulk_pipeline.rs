//! The local Bulk Build driver: the stage primitives run in one process.
//!
//! It plans over the opened `InputSnapshot`, selects resident or spill mode from exact
//! segment metadata and sampled row sizes, runs `Scatter -> Shard Map` over [`StageStore`],
//! drops the planning structures before claiming an epoch, executes the two Build Unit waves
//! (`EmitShard`, then `EmitTreeTop` + `EmitRecords`) through [`super::bulk_units`], and
//! publishes the collected receipts.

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
    IdFrameEntry, ScratchWriter, SegmentIngest, ShardLocation, ShardRows, decode_id_entries,
    decode_shard_locations, decode_shard_slice, decode_shard_upper, ingest_segment_range,
    write_id_entries, write_shard_locations, write_shard_rows, write_shard_upper,
};
use crate::bulk::spill::{
    SCATTER_SPILL_FANOUT, ScratchQuota, SpillBuckets, SpillGroupCursor, SpillLeafBatch,
    read_checksummed_bytes, remove_scratch_file, write_checksummed_bytes,
};
use crate::bulk::stage::{BuildPlan, ShardMap, ShardMapData, UnitKind};
use crate::bulk::{InputSnapshot, ShardPlan, UnitReceipt, lock_mutex};
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::backend::{Backend, HardLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::{BuildDescriptor, IndexManifest};

use super::bulk_units::{
    ChunkCommitPipeline, ChunkCommitSender, StageEnv, UnitContext, UnitSink, UnitSource, UnitTally,
    records_per_batch, run_unit_body,
};
use super::{BulkContext, CpuAdmission, claim_epoch, corrupt, effective_budget};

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
        for _ in 0..16 {
            let suffix = crate::runtime::lifecycle::next_jitter_word();
            let path = root.join(format!("ktann-bulk-{}-{suffix:016x}", id.get()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(Some(path))),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(io_other(err)),
            }
        }
        Err(Error::new(ErrorKind::Other))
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

    // Single-pass `EmitShard` retains only compact `ShardUpper` centroids across waves plus
    // concurrent intra-shard refinement scratch; `BuiltShard` is dropped after each unit.
    let min_leaf = u64::from(config.min_leaf_partition_entries()).max(1);
    let max_leaf = u64::from(config.max_leaf_partition_entries()).max(min_leaf);
    let avg_leaf_rows = min_leaf.saturating_add(max_leaf).div_ceil(2).max(1);
    let est_total_leaves = items.div_ceil(avg_leaf_rows).max(1);
    let shard_upper_bytes =
        est_total_leaves.saturating_mul(dim.saturating_mul(4).saturating_add(64));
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
        .saturating_add(shard_upper_bytes)
        .saturating_add(refine_bytes)
        .saturating_add(4096);
    needed <= effective_mem
}

// ============================================================================
// Split Intermediate Stage Storage: Resident `MemoryStore` & Checksummed `DiskStore`
// ============================================================================

type ShardUpperEntries = Vec<(PartitionKey, TrainedCentroid)>;

/// Resident per-slot intermediate storage for zero-disk builds.
struct MemoryStore {
    scatter_ids: Vec<Mutex<Vec<Vec<IdFrameEntry>>>>,
    scatter_shards: Vec<Mutex<Vec<ShardRows>>>,
    /// Per destination Coarse Shard, its [`shard_locations_by_bucket`] lists.
    shard_locations: Vec<Mutex<Vec<Vec<ShardLocation>>>>,
    /// Compact `ShardUpper` centroids passed from Wave 0 (`EmitShard`) to Wave 1 (`EmitTreeTop`).
    shard_upper: Mutex<HashMap<(u32, u32), ShardUpperEntries>>,
}

impl MemoryStore {
    fn new(scatter_units: u32, coarse_shards: u32) -> Self {
        Self {
            scatter_ids: slots(scatter_units as usize),
            scatter_shards: slots(scatter_units as usize),
            shard_locations: slots(coarse_shards as usize),
            shard_upper: Mutex::new(HashMap::new()),
        }
    }
}

/// Checksummed, quota-tracked scratch files in one process-private spill directory.
///
/// All-to-all shuffles (`vec`, `ids`, `loc`) flow through bounded-fan-out [`SpillBuckets`]
/// (at most 64 simultaneous open FDs); compact `upper-*` files unlink immediately when
/// `EmitTreeTop` consumes them.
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

    fn upper_path(&self, tree: u32, shard: u32) -> PathBuf {
        self.dir.join(format!("upper-{tree:06}-{shard:06}.bin"))
    }
}

enum StoreBackend {
    Memory(MemoryStore),
    Disk(Box<DiskStore>),
}

/// Unified local stage store hiding resident vs. spill mechanics behind stage-lifecycle
/// operations and uniform batch cursors.
struct StageStore {
    backend: StoreBackend,
}

impl StageStore {
    fn resident(scatter_units: u32, total_shards: u32) -> Self {
        Self {
            backend: StoreBackend::Memory(MemoryStore::new(scatter_units, total_shards)),
        }
    }

    fn disk(dir: PathBuf, scratch_bytes: u64, total_shards: u32, id_buckets: u32) -> Self {
        Self {
            backend: StoreBackend::Disk(Box::new(DiskStore::new(
                dir,
                scratch_bytes,
                total_shards,
                id_buckets,
            ))),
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

    fn put_shard_locations(
        &self,
        shard: u32,
        by_bucket: Vec<Vec<ShardLocation>>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        match &self.backend {
            StoreBackend::Memory(m) => {
                *slot_guard(&m.shard_locations, shard)? = by_bucket;
                Ok(())
            }
            StoreBackend::Disk(d) => {
                let mut buf = ScratchWriter::new();
                let guard = lock_mutex(&d.loc_buckets);
                let buckets = guard.as_ref().ok_or_else(corrupt)?;
                for (b, list) in by_bucket.into_iter().enumerate() {
                    if list.is_empty() {
                        continue;
                    }
                    buf.clear();
                    write_shard_locations(&mut buf, &list)?;
                    buckets.append(b as u32, shard, 0, buf.as_bytes(), check)?;
                }
                Ok(())
            }
        }
    }

    fn put_shard_upper(
        &self,
        tree: u32,
        shard: u32,
        dim: usize,
        entries: Vec<(PartitionKey, TrainedCentroid)>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        match &self.backend {
            StoreBackend::Memory(m) => {
                lock_mutex(&m.shard_upper).insert((tree, shard), entries);
                Ok(())
            }
            StoreBackend::Disk(d) => {
                let mut w = ScratchWriter::new();
                write_shard_upper(&mut w, dim, &entries)?;
                write_checksummed_bytes(&d.upper_path(tree, shard), w.as_bytes(), &d.quota, check)?;
                Ok(())
            }
        }
    }

    fn take_shard_upper(
        &self,
        tree: u32,
        shard: u32,
        dim: usize,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        match &self.backend {
            StoreBackend::Memory(m) => lock_mutex(&m.shard_upper)
                .remove(&(tree, shard))
                .ok_or_else(corrupt),
            StoreBackend::Disk(d) => {
                let path = d.upper_path(tree, shard);
                let raw = read_checksummed_bytes(&path)?;
                let entries = decode_shard_upper(&raw, dim)?;
                remove_scratch_file(&path, &d.quota)?;
                Ok(entries)
            }
        }
    }

    /// Reclaims scatter rows in memory or flushes `loc` spill writers after Wave 0 (`EmitShard`).
    fn finish_emit_shards(&self) -> Result<()> {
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
        active_shards: Arc<Vec<u32>>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<RecordBatchCursor> {
        match &self.backend {
            StoreBackend::Memory(_) => Ok(RecordBatchCursor::Memory(Some(MemoryRecordBatch {
                range: 0..id_buckets,
                scatter_units,
                active_shards,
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

    /// Clears remaining resident state after all Build Units complete; disk scratch files
    /// have already been unlinked as each unit consumed them.
    fn finish_units(&self) {
        if let StoreBackend::Memory(m) = &self.backend {
            clear_slots(&m.scatter_ids);
            clear_slots(&m.shard_locations);
            lock_mutex(&m.shard_upper).clear();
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
    active_shards: Arc<Vec<u32>>,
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
        manifest: &IndexManifest,
        out: &mut Vec<ShardLocation>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        match (self, &store.backend) {
            (Self::Memory(batch), StoreBackend::Memory(m)) => {
                for &s in batch.active_shards.iter() {
                    let list = std::mem::take(
                        slot_guard(&m.shard_locations, s)?
                            .get_mut(bucket as usize)
                            .ok_or_else(corrupt)?,
                    );
                    out.extend(list);
                }
                Ok(())
            }
            (Self::Disk(_, loc), StoreBackend::Disk(d)) => {
                loc.consume_stream(bucket, &d.quota, check, |_, _, raw| {
                    decode_shard_locations(raw, manifest, out)
                })
            }
            _ => Err(corrupt()),
        }
    }

    /// Fails closed if an empty bucket omitted from the Shard Map somehow has spill files.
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
    vec_batch: Option<&'a VecBatch>,
    record_batch: Option<&'a RecordBatch>,
    check: &'a (dyn Fn() -> Result<()> + Sync),
}

impl UnitSource for LocalUnits<'_> {
    fn take_shard_rows(&self, shard: u32) -> Result<ShardRows> {
        self.vec_batch
            .ok_or_else(corrupt)?
            .take_rows(self.store, shard, self.manifest, self.check)
    }

    fn take_shard_upper(
        &self,
        tree: u32,
        shard: u32,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        self.store
            .take_shard_upper(tree, shard, self.manifest.config().dimension())
    }

    fn bucket_ids(&self, bucket: u32, out: &mut Vec<IdFrameEntry>) -> Result<()> {
        self.record_batch
            .ok_or_else(corrupt)?
            .take_ids(self.store, bucket, out, self.check)
    }

    fn bucket_locations(&self, bucket: u32, out: &mut Vec<ShardLocation>) -> Result<()> {
        self.record_batch.ok_or_else(corrupt)?.take_locations(
            self.store,
            bucket,
            self.manifest,
            out,
            self.check,
        )
    }
}

impl UnitSink for LocalUnits<'_> {
    fn put_shard_locations(&self, shard: u32, by_bucket: Vec<Vec<ShardLocation>>) -> Result<()> {
        self.store.put_shard_locations(shard, by_bucket, self.check)
    }

    fn put_shard_upper(
        &self,
        tree: u32,
        shard: u32,
        entries: Vec<(PartitionKey, TrainedCentroid)>,
    ) -> Result<()> {
        self.store.put_shard_upper(
            tree,
            shard,
            self.manifest.config().dimension(),
            entries,
            self.check,
        )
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

    /// Concurrent Wave 0 `EmitShard` units sized to actual maximum shard working bytes
    /// (rows + leaves + refinement scratch + encoded KV batch). `BuildPlan` and `ShardPlan`
    /// have already been dropped before Wave 0 starts.
    fn emit_shards(self, max_shard_rows: u64, non_empty_shards: usize) -> usize {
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
        let kv_per_row = ((self.dim as u64).div_ceil(8))
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(96);
        let per_row = vec_bytes
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(96)
            .saturating_add(refine_per_row)
            .saturating_add(kv_per_row);
        let est_leaves = max_shard_rows
            .div_ceil(u64::from(self.min_leaf).max(1))
            .max(1);
        let leaf_bytes = est_leaves.saturating_mul(vec_bytes.saturating_add(256));
        let shard_bytes = max_shard_rows
            .saturating_mul(per_row)
            .saturating_add(leaf_bytes)
            .max(1);
        usize::try_from((self.effective_mem as u64) / shard_bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, cap)
    }

    /// Concurrent Wave 1 `EmitRecords` units sized to actual maximum ID-bucket working bytes.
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
}

// ============================================================================
// Pipeline Orchestration (`PipelineContext` & `EmitContext`)
// ============================================================================

/// Shared immutable execution state for one local driver attempt.
///
/// `BuildPlan` and `ShardPlan` are dropped right after building `ShardMap`, before claiming
/// an epoch or running Wave 0 (`EmitShard`), so coarse routing centers never stay pinned.
struct PipelineContext<B: Backend> {
    control: OperationOptions,
    admission: CpuAdmission<B>,
    manifest: IndexManifest,
    kernel: Arc<VectorKernel>,
    snapshot: InputSnapshot,
    store: StageStore,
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
    map: Arc<ShardMap>,
    heavy_trees: Arc<Vec<TreeKey>>,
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
}

impl<B: Backend> EmitContext<B> {
    /// Wave 0: builds and emits every non-empty destination Coarse Shard over uniform
    /// resident or spill `vec` batches while keeping one commit pipeline hot across batches.
    async fn run_emit_shards(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        shard_conc: usize,
    ) -> Result<Vec<UnitReceipt>> {
        let mut shard_to_unit: HashMap<u32, u32> = HashMap::new();
        for spec in self.map.units() {
            if let UnitKind::EmitShard { shard } = spec.kind {
                shard_to_unit.insert(shard, spec.id);
            }
        }
        if shard_to_unit.is_empty() {
            return Ok(Vec::new());
        }
        let (ctx_c, map_c) = (Arc::clone(&self.ctx), Arc::clone(&self.map));
        let cursor = Arc::new(Mutex::new(
            self.ctx
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    ctx_c
                        .store
                        .open_vec_batches(ctx_c.scatter_units, &map_c, &check)
                })
                .await?,
        ));
        let (pipeline, sender) = ChunkCommitPipeline::new(env);
        let eff_conc = shard_conc.min(shard_to_unit.len()).max(1);
        let intra_shard_parallelism = (self.ctx.parallelism / eff_conc).max(1);
        let mut all_tallies = Vec::with_capacity(shard_to_unit.len());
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
                let batch_units: Vec<u32> = batch
                    .range()
                    .filter_map(|s| shard_to_unit.get(&s).copied())
                    .collect();
                if batch_units.is_empty() {
                    continue;
                }
                let batch = Arc::new(batch);
                let tallies = self
                    .run_unit_batch(
                        batch_units,
                        eff_conc,
                        intra_shard_parallelism,
                        1,
                        &sender,
                        Some(batch),
                        None,
                    )
                    .await?;
                all_tallies.extend(tallies);
            }
            Ok(all_tallies)
        }
        .await;
        drop(sender);
        let outputs = pipeline.finish(body).await?;
        let ctx_c = Arc::clone(&self.ctx);
        self.ctx
            .spawn_cpu(move |_| ctx_c.store.finish_emit_shards())
            .await?;
        Ok(outputs
            .into_iter()
            .map(|(unit, tally)| tally.into_receipt(env.fence, unit))
            .collect())
    }

    /// Wave 1a: emits `TreeManifest`, `ROOT`, and upper internal levels for every
    /// multi-shard heavy tree through one shared commit pipeline.
    async fn run_tree_tops(self: &Arc<Self>, env: &StageEnv<B>) -> Result<Vec<UnitReceipt>> {
        let ids: Vec<u32> = self
            .map
            .units()
            .iter()
            .filter(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. }))
            .map(|u| u.id)
            .collect();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let (pipeline, sender) = ChunkCommitPipeline::new(env);
        let outputs = self
            .run_unit_batch(ids, 1, self.ctx.parallelism, 1, &sender, None, None)
            .await;
        drop(sender);
        let outputs = pipeline.finish(outputs).await?;
        Ok(outputs
            .into_iter()
            .map(|(unit, tally)| tally.into_receipt(env.fence, unit))
            .collect())
    }

    /// Wave 1b: runs all `EmitRecords` units over resident or lockstep spill batches while
    /// keeping one commit pipeline hot across batches.
    async fn run_records(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        active_shards: Arc<Vec<u32>>,
        records_conc: usize,
    ) -> Result<Vec<UnitReceipt>> {
        let mut bucket_to_unit: HashMap<u32, u32> = HashMap::new();
        for spec in self.map.units() {
            if let UnitKind::EmitRecords { bucket } = spec.kind {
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
                        active_shards,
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
                        None,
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
    #[expect(
        clippy::too_many_arguments,
        reason = "drives a homogeneous batch of units onto one shared commit sender with optional vec or record batch"
    )]
    async fn run_unit_batch(
        self: &Arc<Self>,
        ids: Vec<u32>,
        concurrency: usize,
        unit_parallelism: usize,
        records_batch: usize,
        sender: &ChunkCommitSender,
        vec_batch: Option<Arc<VecBatch>>,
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
            let vec_batch = vec_batch.clone();
            let record_batch = record_batch.clone();
            let unit = ids[i as usize];
            async move {
                let emit_c = Arc::clone(&emit);
                emit.ctx
                    .spawn_cpu(move |ctrl| {
                        let check = || crate::runtime::check_control(ctrl);
                        let spec = emit_c.map.unit(unit)?;
                        let unit_ctx = UnitContext {
                            manifest: &emit_c.ctx.manifest,
                            kernel: &emit_c.ctx.kernel,
                            map: &emit_c.map,
                            heavy_trees: &emit_c.heavy_trees,
                            hard_limits: emit_c.ctx.hard_limits,
                            sample_items: emit_c.ctx.sample_items,
                            refinement_rounds: emit_c.ctx.refinement_rounds,
                            parallelism: unit_parallelism,
                            graph_budget: &emit_c.graph_budget,
                            records_per_batch: records_batch,
                            snapshot: &emit_c.ctx.snapshot,
                        };
                        let local = LocalUnits {
                            store: &emit_c.ctx.store,
                            manifest: &emit_c.ctx.manifest,
                            vec_batch: vec_batch.as_deref(),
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

/// Runs the local driver: plans, selects resident vs. spill mode, scatters, builds the
/// Shard Map, claims an epoch, executes the two Build Unit waves, and publishes.
///
/// Pure-stage failures are returned without being persisted. Any spill directory is removed
/// before returning.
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
    let map = {
        let (ctx_c, plan_c, shard_c) = (Arc::clone(&ctx), Arc::clone(&plan), Arc::clone(&shard));
        Arc::new(
            ctx.spawn_cpu(move |_| {
                let mut rows = vec![0_u64; shard_c.total_shards as usize];
                let mut ids = vec![0_u64; shard_c.id_bucket_count() as usize];
                for (r, b) in &counts {
                    for (acc, n) in rows.iter_mut().zip(r).chain(ids.iter_mut().zip(b)) {
                        *acc = acc.checked_add(*n).ok_or_else(corrupt)?;
                    }
                }
                ShardMapData::build(
                    &plan_c,
                    &shard_c,
                    &ctx_c.manifest,
                    &ctx_c.kernel,
                    &rows,
                    ids,
                )
            })
            .await?,
        )
    };
    // Release `BuildPlan` + `ShardPlan` before claiming an epoch or running Wave 0.
    drop(plan);
    drop(shard);
    report.ingest = ingest_start.elapsed();

    let active_shards: Vec<u32> = map
        .shard_rows
        .iter()
        .enumerate()
        .filter_map(|(s, &n)| (n > 0).then_some(s as u32))
        .collect();
    let max_shard_rows = map.shard_rows.iter().copied().max().unwrap_or(0);
    let max_bucket_ids = map.bucket_ids.iter().copied().max().unwrap_or(0);
    let shard_conc = ctx.limits.emit_shards(max_shard_rows, active_shards.len());
    let records_conc = ctx.limits.records_emit(max_bucket_ids);
    let active_shards = Arc::new(active_shards);

    let fence = claim_epoch(bulk, index, descriptor, &map).await?;
    let env = StageEnv::new(bulk, index, fence, options)?;
    let emit = Arc::new(EmitContext {
        ctx: Arc::clone(&ctx),
        heavy_trees: map.bind(index)?,
        map: Arc::clone(&map),
        graph_budget: Arc::new(GraphMemoryBudget::new(ctx.graph_memory_bytes)),
    });

    let mut receipts = Vec::with_capacity(map.units().len());
    let construct_start = Instant::now();
    receipts.extend(emit.run_emit_shards(&env, shard_conc).await?);
    report.construct = construct_start.elapsed();

    let emit_start = Instant::now();
    receipts.extend(emit.run_tree_tops(&env).await?);
    receipts.extend(emit.run_records(&env, active_shards, records_conc).await?);
    ctx.store.finish_units();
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

    #[test]
    fn resident_and_disk_stores_consume_shard_upper_once_and_reclaim_scratch() {
        let ok = || Ok(());
        let entries = vec![(
            PartitionKey::new(20).unwrap(),
            TrainedCentroid::new(vec![1.0, 2.0], 0.5).unwrap(),
        )];

        let mem = StageStore::resident(1, 2);
        mem.put_shard_upper(0, 1, 2, entries.clone(), &ok).unwrap();
        assert_eq!(mem.take_shard_upper(0, 1, 2).unwrap(), entries);
        assert_eq!(
            mem.take_shard_upper(0, 1, 2).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        let dir = tempfile::tempdir().unwrap();
        let disk = StageStore::disk(dir.path().to_path_buf(), 64 * 1024, 2, 2);
        disk.put_shard_upper(0, 1, 2, entries.clone(), &ok).unwrap();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        assert_eq!(disk.take_shard_upper(0, 1, 2).unwrap(), entries);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        let (written, peak) = disk.scratch_stats();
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
        assert_eq!(tight.emit_shards(152_588, 65_536), 1);
        assert!(tight.records_emit(600_000) <= 2);

        let ample = ConcurrencyLimits {
            effective_mem: 16 * 1024 * mib,
            ..tight
        };
        assert_eq!(ample.emit_shards(16_384, 6_104), 8);
        assert_eq!(ample.records_emit(16_384), 8);
    }
}
