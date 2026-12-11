//! The local Bulk Build driver: the stage primitives run in one process.
//!
//! It runs `Plan -> Scatter -> Shard Map -> Leaves -> Unit Plan` over a split
//! [`StageStore`] — [`MemoryStore`] keeps typed per-slot values in process memory (zero
//! scratch I/O, zero codec round-trips), while [`DiskStore`] spills checksummed slices
//! under `ScratchQuota` into a process-private directory and reclaims each stage's files at
//! its barrier — then claims an epoch, runs every Build Unit through the shared unit bodies
//! of [`super::bulk_units`] in dependency order, and publishes the collected receipts.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tokio::sync::Semaphore;

use crate::api::{
    BulkBuildReport, BulkWorkerOptions, Error, ErrorKind, OperationOptions, PartitionKey, Result,
};
use crate::bulk::files::io_error;
use crate::bulk::graphs::GraphMemoryBudget;
use crate::bulk::sharded::{
    INDEX_ENTRY_BYTES, IdFrameEntry, IndexedFiles, Level2Node, ScratchQuota, SegmentIngest,
    ShardLocation, ShardRows, ShardState, decode_id_entries, decode_shard_centers,
    decode_shard_locations, decode_shard_slice, decode_shard_state, encode_id_buckets,
    encode_shard_locations, encode_shard_slices, encode_shard_state, ingest_segment_range,
    read_checksummed_bytes, read_indexed_counts, shard_locations_by_bucket,
    write_checksummed_bytes, write_indexed_slices,
};
use crate::bulk::stage::{BuildPlan, ShardMap, UnitKind, UnitPlan, UnitPlanData};
use crate::bulk::{InputSnapshot, ShardPlan, UnitReceipt, lock_mutex};
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::backend::{Backend, HardLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::{BuildDescriptor, IndexManifest};

use super::bulk_units::{
    ChunkCommitPipeline, StageEnv, UnitContext, UnitSink, UnitSource, UnitTally, build_shard,
    run_unit_body,
};
use super::{
    BuildMode, BulkContext, CpuAdmission, MAX_WRITER_LANES, claim_epoch, corrupt, effective_budget,
    record_failure,
};

/// Open indexed scratch files kept per [`DiskStore`], bounding descriptors held by one attempt.
const INDEXED_FILES_CAPACITY: usize = 64;

fn get_or_init_slot<T>(
    slot: &Mutex<Option<Arc<T>>>,
    init: impl FnOnce() -> Result<T>,
) -> Result<Arc<T>> {
    let mut guard = lock_mutex(slot);
    if let Some(existing) = guard.as_ref() {
        return Ok(Arc::clone(existing));
    }
    let value = Arc::new(init()?);
    *guard = Some(Arc::clone(&value));
    Ok(value)
}

fn slots<T: Default>(n: usize) -> Vec<Mutex<T>> {
    (0..n).map(|_| Mutex::new(T::default())).collect()
}

/// Memory-bounded mapping from each destination Coarse Shard to the scatter runs
/// and remapped source shards that feed it during the Leaves stage.
enum RemappedSources {
    Indexed(Vec<Vec<(u32, u32)>>),
    OnDemand {
        scatter_units: u32,
        src_shards_by_dst: Vec<Vec<u32>>,
    },
}

fn slot_guard<T>(slots: &[Mutex<T>], idx: u32) -> Result<std::sync::MutexGuard<'_, T>> {
    Ok(lock_mutex(slots.get(idx as usize).ok_or_else(corrupt)?))
}

fn remove_file_if_exists(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_error(e)),
    }
}

fn clear_slots<T: Default>(slots: &[Mutex<T>]) {
    for slot in slots {
        *lock_mutex(slot) = T::default();
    }
}

// ============================================================================
// Split Intermediate Stage Storage: Resident `MemoryStore` & Checksummed `DiskStore`
// ============================================================================

/// Intermediate state released at one stage barrier.
enum ReclaimStage {
    ScatterVecs(u32),
    EmitRecords(u32),
    FinalShards,
}

/// Resident per-slot intermediate storage for zero-disk builds.
struct MemoryStore {
    scatter_ids: Vec<Mutex<Vec<Vec<IdFrameEntry>>>>,
    scatter_shards: Vec<Mutex<Vec<ShardRows>>>,
    shards: Vec<Mutex<Option<ShardState>>>,
    /// Per Coarse Shard, its [`shard_locations_by_bucket`] lists (empty for leafless shards).
    shard_locations: Vec<Mutex<Vec<Vec<ShardLocation>>>>,
}

impl MemoryStore {
    fn new(scatter_units: u32, coarse_shards: u32) -> Self {
        Self {
            scatter_ids: slots(scatter_units as usize),
            scatter_shards: slots(scatter_units as usize),
            shards: slots(coarse_shards as usize),
            shard_locations: slots(coarse_shards as usize),
        }
    }

    fn reclaim(&self, stage: &ReclaimStage) {
        match stage {
            ReclaimStage::ScatterVecs(_) => clear_slots(&self.scatter_shards),
            ReclaimStage::EmitRecords(_) => {
                clear_slots(&self.scatter_ids);
                clear_slots(&self.shard_locations);
            }
            ReclaimStage::FinalShards => clear_slots(&self.shards),
        }
    }
}

/// Checksummed, quota-tracked scratch files in one process-private spill directory.
struct DiskStore {
    dir: PathBuf,
    quota: Arc<ScratchQuota>,
    /// Open indexed `ids`/`vec`/`loc` files shared by all-to-all slice readers; reclaimed
    /// paths are forgotten so unlinked scratch releases its disk space.
    indexed: IndexedFiles,
}

impl DiskStore {
    fn key_path(&self, prefix: &str, idx: u32) -> PathBuf {
        self.dir.join(format!("{prefix}-{idx:06}.bin"))
    }

    fn load_shard_state(&self, s: u32, manifest: &IndexManifest) -> Result<ShardState> {
        let centers_raw = read_checksummed_bytes(&self.key_path("centers", s))?;
        let s_path = self.key_path("shard", s);
        let shard_raw = s_path
            .exists()
            .then(|| read_checksummed_bytes(&s_path))
            .transpose()?;
        decode_shard_state(&centers_raw, shard_raw.as_deref(), manifest)
    }

    /// Deletes `stage`'s scratch files and releases their quota.
    fn reclaim(&self, stage: &ReclaimStage, total_shards: u32) -> Result<()> {
        let mut paths = Vec::new();
        match stage {
            ReclaimStage::ScatterVecs(n) => {
                paths.extend((0..*n).map(|run| self.key_path("vec", run)));
            }
            ReclaimStage::EmitRecords(scatter_units) => {
                paths.extend((0..*scatter_units).map(|run| self.key_path("ids", run)));
                paths.extend((0..total_shards).map(|s| self.key_path("loc", s)));
            }
            ReclaimStage::FinalShards => {
                for s in 0..total_shards {
                    paths.push(self.key_path("shard", s));
                    paths.push(self.key_path("centers", s));
                }
            }
        }
        for p in &paths {
            self.indexed.forget(p);
            remove_file_if_exists(p)?;
            self.quota.release_path(p);
        }
        Ok(())
    }
}

/// Split intermediate stage store dispatching cleanly between [`MemoryStore`] and [`DiskStore`].
enum StageStore {
    Memory(MemoryStore),
    Disk(DiskStore),
}

impl StageStore {
    fn put_scatter_run(
        &self,
        run: u32,
        manifest: &IndexManifest,
        seg: SegmentIngest,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        match self {
            Self::Memory(m) => {
                *slot_guard(&m.scatter_ids, run)? = seg.ids_by_bucket;
                *slot_guard(&m.scatter_shards, run)? = seg.rows_by_shard;
                Ok(())
            }
            Self::Disk(d) => {
                write_indexed_slices(
                    &d.key_path("ids", run),
                    &encode_id_buckets(&seg.ids_by_bucket)?,
                    None,
                    &d.quota,
                    check,
                )?;
                let (vec_slices, row_counts) = encode_shard_slices(manifest, &seg.rows_by_shard)?;
                write_indexed_slices(
                    &d.key_path("vec", run),
                    &vec_slices,
                    Some(&row_counts),
                    &d.quota,
                    check,
                )?;
                Ok(())
            }
        }
    }

    fn take_id_bucket(&self, run: u32, bucket: usize, out: &mut Vec<IdFrameEntry>) -> Result<()> {
        match self {
            Self::Memory(m) => {
                let taken = std::mem::take(
                    slot_guard(&m.scatter_ids, run)?
                        .get_mut(bucket)
                        .ok_or_else(corrupt)?,
                );
                if out.is_empty() {
                    *out = taken;
                } else {
                    out.extend(taken);
                }
                Ok(())
            }
            Self::Disk(d) => {
                if let Some(raw) = d.indexed.read_slice(&d.key_path("ids", run), bucket)? {
                    decode_id_entries(&raw, out)?;
                }
                Ok(())
            }
        }
    }

    fn read_scatter_counts(&self, run: u32, coarse_shards: usize) -> Result<Vec<u64>> {
        match self {
            Self::Memory(m) => {
                let shards = slot_guard(&m.scatter_shards, run)?;
                if shards.len() != coarse_shards {
                    return Err(corrupt());
                }
                Ok(shards.iter().map(|s| s.rows.len() as u64).collect())
            }
            Self::Disk(d) => read_indexed_counts(&d.key_path("vec", run), coarse_shards),
        }
    }

    fn take_scatter_shard_rows(
        &self,
        run: u32,
        src_shard: usize,
        manifest: &IndexManifest,
        dst: &mut ShardRows,
    ) -> Result<()> {
        match self {
            Self::Memory(m) => {
                let taken = {
                    let mut shards = slot_guard(&m.scatter_shards, run)?;
                    let slot = shards.get_mut(src_shard).ok_or_else(corrupt)?;
                    let dim = slot.dim;
                    std::mem::replace(slot, ShardRows::new(dim))
                };
                dst.append(taken);
                Ok(())
            }
            Self::Disk(d) => {
                if let Some(raw) = d.indexed.read_slice(&d.key_path("vec", run), src_shard)? {
                    decode_shard_slice(&raw, manifest, dst)?;
                }
                Ok(())
            }
        }
    }

    fn put_shard_state(
        &self,
        s: u32,
        manifest: &IndexManifest,
        plan: &ShardPlan,
        state: ShardState,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        let locations = if state.leaves.is_empty() {
            Vec::new()
        } else {
            shard_locations_by_bucket(plan, &state)?
        };
        match self {
            Self::Memory(m) => {
                *slot_guard(&m.shard_locations, s)? = locations;
                *slot_guard(&m.shards, s)? = Some(state);
                Ok(())
            }
            Self::Disk(d) => {
                let (s_path, c_path, loc_path) = (
                    d.key_path("shard", s),
                    d.key_path("centers", s),
                    d.key_path("loc", s),
                );
                let (centers_buf, shard_buf) = encode_shard_state(manifest, &state)?;
                let Some(shard_buf) = shard_buf else {
                    write_checksummed_bytes(&c_path, &centers_buf, &d.quota, check)?;
                    return Ok(());
                };
                let locs = locations
                    .iter()
                    .map(|l| encode_shard_locations(l))
                    .collect::<Result<Vec<_>>>()?;
                let loc_bytes = 4_u64
                    .saturating_add((locs.len() as u64).saturating_mul(INDEX_ENTRY_BYTES))
                    .saturating_add(locs.iter().map(|l| l.len() as u64).sum::<u64>());
                let total = (centers_buf.len() as u64 + 8)
                    .saturating_add(shard_buf.len() as u64 + 8)
                    .saturating_add(loc_bytes);
                d.quota
                    .ensure_headroom(total, &[&s_path, &c_path, &loc_path])?;
                write_checksummed_bytes(&s_path, &shard_buf, &d.quota, check)?;
                write_checksummed_bytes(&c_path, &centers_buf, &d.quota, check)?;
                write_indexed_slices(&loc_path, &locs, None, &d.quota, check)?;
                Ok(())
            }
        }
    }

    /// Reads shard `s`'s per-leaf `(Tree Key, centroid)` pairs in shard-local leaf order.
    fn read_shard_centers(
        &self,
        s: u32,
        manifest: &IndexManifest,
    ) -> Result<Vec<(TreeKey, TrainedCentroid)>> {
        match self {
            Self::Memory(m) => Ok(slot_guard(&m.shards, s)?
                .as_ref()
                .ok_or_else(corrupt)?
                .leaves
                .iter()
                .map(|l| (l.tree_key.clone(), l.centroid.clone()))
                .collect()),
            Self::Disk(d) => decode_shard_centers(
                &read_checksummed_bytes(&d.key_path("centers", s))?,
                manifest,
            ),
        }
    }

    /// Moves shard `s`'s final state out of the store for its Leaves unit.
    fn take_shard_state(&self, s: u32, manifest: &IndexManifest) -> Result<ShardState> {
        match self {
            Self::Memory(m) => slot_guard(&m.shards, s)?.take().ok_or_else(corrupt),
            Self::Disk(d) => d.load_shard_state(s, manifest),
        }
    }

    /// Takes one leaf-bearing shard's locations for Record-ID bucket `bucket`.
    fn take_bucket_locations(&self, s: u32, bucket: u32) -> Result<Vec<ShardLocation>> {
        match self {
            Self::Memory(m) => Ok(std::mem::take(
                slot_guard(&m.shard_locations, s)?
                    .get_mut(bucket as usize)
                    .ok_or_else(corrupt)?,
            )),
            Self::Disk(d) => match d
                .indexed
                .read_slice(&d.key_path("loc", s), bucket as usize)?
            {
                Some(raw) => decode_shard_locations(&raw),
                None => Ok(Vec::new()),
            },
        }
    }
}

// ============================================================================
// Local unit inputs and outputs
// ============================================================================

/// Artifacts derived by local tree units, kept typed in memory (`8 B` per leaf of parents,
/// plus level-2 nodes and parents of grouped trees).
#[derive(Default)]
struct LocalOutputs {
    leaf_parents: Mutex<HashMap<u32, Vec<Option<PartitionKey>>>>,
    level2: Mutex<HashMap<(u32, u32), Vec<Level2Node>>>,
    level2_parents: Mutex<HashMap<u32, Arc<HashMap<PartitionKey, PartitionKey>>>>,
}

/// The local driver's [`UnitSource`]/[`UnitSink`] over its stage store.
struct LocalUnits<'a> {
    store: &'a StageStore,
    outputs: &'a LocalOutputs,
    manifest: &'a IndexManifest,
    scatter_units: u32,
    leaf_shards: &'a [u32],
}

impl UnitSource for LocalUnits<'_> {
    fn bucket_ids(&self, bucket: u32, out: &mut Vec<IdFrameEntry>) -> Result<()> {
        for run in 0..self.scatter_units {
            self.store.take_id_bucket(run, bucket as usize, out)?;
        }
        Ok(())
    }

    fn bucket_locations(
        &self,
        bucket: u32,
        visit: &mut dyn FnMut(u32, Vec<ShardLocation>) -> Result<()>,
    ) -> Result<()> {
        for &s in self.leaf_shards {
            visit(s, self.store.take_bucket_locations(s, bucket)?)?;
        }
        Ok(())
    }

    fn shard_centers(&self, shard: u32) -> Result<Vec<(TreeKey, TrainedCentroid)>> {
        self.store.read_shard_centers(shard, self.manifest)
    }

    fn take_shard_state(&self, shard: u32) -> Result<ShardState> {
        self.store.take_shard_state(shard, self.manifest)
    }

    fn take_leaf_parents(&self, shard: u32) -> Result<Vec<Option<PartitionKey>>> {
        lock_mutex(&self.outputs.leaf_parents)
            .remove(&shard)
            .ok_or_else(corrupt)
    }

    fn level2(&self, tree: u32, group: u32) -> Result<Vec<Level2Node>> {
        lock_mutex(&self.outputs.level2)
            .get(&(tree, group))
            .cloned()
            .ok_or_else(corrupt)
    }

    fn level2_parents(&self, tree: u32) -> Result<Arc<HashMap<PartitionKey, PartitionKey>>> {
        lock_mutex(&self.outputs.level2_parents)
            .get(&tree)
            .cloned()
            .ok_or_else(corrupt)
    }
}

impl UnitSink for LocalUnits<'_> {
    fn put_leaf_parents(&self, shard: u32, parents: Vec<Option<PartitionKey>>) -> Result<()> {
        lock_mutex(&self.outputs.leaf_parents).insert(shard, parents);
        Ok(())
    }

    fn put_level2(&self, tree: u32, group: u32, nodes: Vec<Level2Node>) -> Result<()> {
        lock_mutex(&self.outputs.level2).insert((tree, group), nodes);
        Ok(())
    }

    fn put_level2_parents(
        &self,
        tree: u32,
        parents: HashMap<PartitionKey, PartitionKey>,
    ) -> Result<()> {
        lock_mutex(&self.outputs.level2_parents).insert(tree, Arc::new(parents));
        Ok(())
    }
}

// ============================================================================
// Pipeline Orchestration (`PipelineContext`)
// ============================================================================

/// Shared immutable execution state for one local driver attempt.
struct PipelineContext<B: Backend> {
    control: OperationOptions,
    admission: CpuAdmission<B>,
    manifest: IndexManifest,
    mode: BuildMode,
    kernel: Arc<VectorKernel>,
    snapshot: InputSnapshot,
    plan: Arc<BuildPlan>,
    shard: Arc<ShardPlan>,
    store: StageStore,
    outputs: LocalOutputs,
    /// Per destination Coarse Shard, its final leaves' `(Tree Key, leaf count)` runs.
    leaf_tree_runs: Vec<Mutex<Vec<(TreeKey, u32)>>>,
    hard_limits: HardLimits,
    sample_items: usize,
    refinement_rounds: u8,
    effective_mem: usize,
    graph_memory_bytes: usize,
    parallelism: usize,
    scatter_conc: usize,
    leaf_conc: usize,
    emit_conc: usize,
}

/// Concurrent scatter units within `effective_mem` for the plan's fixed unit size.
fn scatter_concurrency(
    scatter_units: u32,
    segments_per_unit: usize,
    dim: usize,
    effective_mem: usize,
    parallelism: usize,
    mode: BuildMode,
) -> usize {
    let max_conc = parallelism.clamp(1, if mode.is_resident() { 16 } else { 8 });
    let by_memory = if mode.is_resident() {
        max_conc
    } else {
        let seg_mem = 16_384_usize
            .saturating_mul(dim.saturating_mul(4).saturating_add(256))
            .max(1);
        ((effective_mem / seg_mem) / segments_per_unit.max(1)).max(1)
    };
    by_memory.min(max_conc).min(scatter_units as usize).max(1)
}

impl<B: Backend> PipelineContext<B> {
    #[expect(
        clippy::too_many_arguments,
        reason = "binds the attempt context, plans, snapshot, spill store, and options"
    )]
    fn new(
        bulk: &BulkContext<'_, B>,
        manifest: &IndexManifest,
        snapshot: InputSnapshot,
        plan: Arc<BuildPlan>,
        shard: Arc<ShardPlan>,
        spill: Option<(PathBuf, Arc<ScratchQuota>)>,
        descriptor: &BuildDescriptor,
        options: &BulkWorkerOptions,
    ) -> Result<Arc<Self>> {
        let mode = if spill.is_some() {
            BuildMode::Spill
        } else {
            BuildMode::Resident
        };
        let parallelism = options.parallelism.max(1);
        let effective_mem = options.memory_bytes;
        let scatter_units = plan.scatter_units();
        let segments_per_unit = plan.segment_range(0).map_or(1, |r| r.len());
        let scatter_conc = scatter_concurrency(
            scatter_units,
            segments_per_unit,
            manifest.config().dimension(),
            effective_mem,
            parallelism,
            mode,
        );
        let leaf_conc = (effective_mem / (96 * 1024 * 1024))
            .clamp(1, parallelism.min(8))
            .min(shard.total_shards.max(1) as usize);
        let emit_conc = if mode.is_resident() {
            parallelism.min(8)
        } else {
            (effective_mem / (64 * 1024 * 1024)).clamp(1, parallelism.min(8))
        };
        let store = match spill {
            None => StageStore::Memory(MemoryStore::new(scatter_units, shard.total_shards)),
            Some((dir, quota)) => StageStore::Disk(DiskStore {
                dir,
                quota,
                indexed: IndexedFiles::new(INDEXED_FILES_CAPACITY),
            }),
        };
        Ok(Arc::new(Self {
            control: bulk.options().clone(),
            admission: bulk.cpu_admission(),
            manifest: manifest.clone(),
            mode,
            kernel: manifest.vector_kernel_arc()?,
            snapshot,
            plan,
            leaf_tree_runs: slots(shard.total_shards as usize),
            shard,
            store,
            outputs: LocalOutputs::default(),
            hard_limits: bulk.backend().hard_limits(),
            sample_items: descriptor.options().sample_items,
            refinement_rounds: descriptor.refinement_rounds(),
            effective_mem,
            graph_memory_bytes: options.graph_memory_bytes,
            parallelism,
            scatter_conc,
            leaf_conc,
            emit_conc,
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

    async fn reclaim(self: &Arc<Self>, stage: ReclaimStage) -> Result<()> {
        match &self.store {
            StageStore::Memory(m) => {
                m.reclaim(&stage);
                Ok(())
            }
            StageStore::Disk(_) => {
                let ctx = Arc::clone(self);
                self.spawn_cpu(move |_| match &ctx.store {
                    StageStore::Disk(d) => d.reclaim(&stage, ctx.shard.total_shards),
                    StageStore::Memory(_) => Ok(()),
                })
                .await
            }
        }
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
    async fn run_scatter_stage(self: &Arc<Self>) -> Result<Vec<(Vec<u64>, Vec<u64>)>> {
        let ctx = Arc::clone(self);
        self.drive_cpu_stage(
            self.plan.scatter_units(),
            self.scatter_conc,
            move |unit, check| {
                let seg = ingest_segment_range(
                    &ctx.snapshot,
                    ctx.plan.segment_range(unit)?,
                    &ctx.manifest,
                    &ctx.kernel,
                    &ctx.shard,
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
            },
        )
        .await
    }

    /// Builds and refines leaves per destination Coarse Shard and reclaims `vec-*`.
    async fn run_leaves_stage(self: &Arc<Self>, map: Arc<ShardMap>) -> Result<()> {
        let remapped: Arc<Mutex<Option<Arc<RemappedSources>>>> = Arc::new(Mutex::new(None));
        let ctx = Arc::clone(self);
        self.drive_cpu_stage(self.shard.total_shards, self.leaf_conc, move |s, check| {
            let sources = get_or_init_slot(&remapped, || {
                compute_non_empty_runs_by_shard(
                    &ctx.store,
                    ctx.plan.scatter_units(),
                    &map.remap,
                    ctx.effective_mem,
                    check,
                )
            })?;
            ctx.build_leaf_shard(s, &sources, check)
        })
        .await?;
        self.reclaim(ReclaimStage::ScatterVecs(self.plan.scatter_units()))
            .await
    }

    fn build_leaf_shard(
        &self,
        s: u32,
        sources: &RemappedSources,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        let mut rows = ShardRows::new(self.manifest.config().dimension());
        match sources {
            RemappedSources::Indexed(by_dst) => {
                for (idx, &(run, src_s)) in by_dst[s as usize].iter().enumerate() {
                    if idx.is_multiple_of(32) {
                        check()?;
                    }
                    self.store.take_scatter_shard_rows(
                        run,
                        src_s as usize,
                        &self.manifest,
                        &mut rows,
                    )?;
                }
            }
            RemappedSources::OnDemand {
                scatter_units,
                src_shards_by_dst,
            } => {
                let src_shards = &src_shards_by_dst[s as usize];
                if !src_shards.is_empty() {
                    for run in 0..*scatter_units {
                        if run.is_multiple_of(32) {
                            check()?;
                        }
                        for &src_s in src_shards {
                            self.store.take_scatter_shard_rows(
                                run,
                                src_s as usize,
                                &self.manifest,
                                &mut rows,
                            )?;
                        }
                    }
                }
            }
        }
        let intra_shard_parallelism = (self.parallelism / self.leaf_conc.max(1)).max(1);
        let (state, runs) = build_shard(
            &self.manifest,
            &self.kernel,
            self.sample_items,
            self.refinement_rounds,
            intra_shard_parallelism,
            rows,
            check,
        )?;
        *slot_guard(&self.leaf_tree_runs, s)? = runs;
        self.store
            .put_shard_state(s, &self.manifest, &self.shard, state, check)
    }

    /// Records encoded per streamed Records sub-batch within one emit task's memory share.
    fn records_per_batch(&self) -> usize {
        let avg_rec_bytes = ((self.snapshot.manifest().bytes()
            / self.snapshot.manifest().items().max(1)) as usize)
            .saturating_add(128)
            .max(128);
        let per_emit_worker_mem = self.effective_mem / self.emit_conc.max(1);
        (per_emit_worker_mem / 2 / avg_rec_bytes).clamp(
            16,
            if self.mode.is_resident() {
                16_384
            } else {
                4_096
            },
        )
    }

    /// Runs `ids` through one shared commit pipeline with `concurrency` tasks of
    /// `unit_parallelism` threads, returning each unit's receipt. Lanes always drain before
    /// returning; a unit error takes precedence over a lane error.
    #[expect(
        clippy::too_many_arguments,
        reason = "binds the epoch env, plan, trees, unit IDs, scheduling, and graph budget"
    )]
    async fn drive_units(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        units: &Arc<UnitPlan>,
        trees: &Arc<Vec<TreeKey>>,
        leaf_shards: &Arc<Vec<u32>>,
        ids: Vec<u32>,
        concurrency: usize,
        unit_parallelism: usize,
        graph_budget: &Arc<GraphMemoryBudget>,
    ) -> Result<Vec<UnitReceipt>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let pipeline = ChunkCommitPipeline::new(env);
        let sender = pipeline.sender();
        let ids = Arc::new(ids);
        let records_per_batch = self.records_per_batch();
        let (ctx, units_c, trees_c, shards_c, gb, ids_c) = (
            Arc::clone(self),
            Arc::clone(units),
            Arc::clone(trees),
            Arc::clone(leaf_shards),
            Arc::clone(graph_budget),
            Arc::clone(&ids),
        );
        let outputs = drive_local_stage(&self.control, ids.len() as u32, concurrency, move |i| {
            let (ctx, units, trees, shards, gb, sender) = (
                Arc::clone(&ctx),
                Arc::clone(&units_c),
                Arc::clone(&trees_c),
                Arc::clone(&shards_c),
                Arc::clone(&gb),
                sender.clone(),
            );
            let unit = ids_c[i as usize];
            async move {
                let ctx_c = Arc::clone(&ctx);
                ctx.spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    let spec = units.unit(unit)?;
                    let unit_ctx = UnitContext {
                        manifest: &ctx_c.manifest,
                        kernel: &ctx_c.kernel,
                        units: &units,
                        trees: &trees,
                        hard_limits: ctx_c.hard_limits,
                        sample_items: ctx_c.sample_items,
                        parallelism: unit_parallelism,
                        graph_budget: &gb,
                        records_per_batch,
                        snapshot: &ctx_c.snapshot,
                    };
                    let local = LocalUnits {
                        store: &ctx_c.store,
                        outputs: &ctx_c.outputs,
                        manifest: &ctx_c.manifest,
                        scatter_units: ctx_c.plan.scatter_units(),
                        leaf_shards: &shards,
                    };
                    let tally =
                        run_unit_body(&unit_ctx, spec.kind, &local, &local, &sender, &check)?;
                    Ok((unit, tally))
                })
                .await
            }
        })
        .await;
        if outputs.is_err() {
            pipeline.stop();
        }
        let drained = pipeline.finish().await;
        let outputs: Vec<(u32, UnitTally)> = outputs?;
        drained?;
        Ok(outputs
            .into_iter()
            .map(|(unit, tally)| tally.into_receipt(env.fence, unit))
            .collect())
    }

    /// Runs every Build Unit in dependency order and returns their receipts.
    async fn run_units(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        units: Arc<UnitPlan>,
        leaf_shards: Arc<Vec<u32>>,
    ) -> Result<Vec<UnitReceipt>> {
        let trees = units.bind(&self.manifest)?;
        let graph_budget = Arc::new(GraphMemoryBudget::new(self.graph_memory_bytes));
        let of = |pred: fn(&UnitKind) -> bool| -> Vec<u32> {
            units
                .units()
                .iter()
                .filter(|u| pred(&u.kind))
                .map(|u| u.id)
                .collect()
        };
        let full = self.parallelism;
        // Heavy trees run one at a time with full parallelism; light shards run concurrently
        // with one thread each.
        let schedule: [(Vec<u32>, usize, usize); 6] = [
            (
                of(|k| matches!(k, UnitKind::Records { .. })),
                self.emit_conc,
                1,
            ),
            (
                of(|k| matches!(k, UnitKind::HeavyTree { .. } | UnitKind::Level2Plan { .. })),
                1,
                full,
            ),
            (
                of(|k| matches!(k, UnitKind::LightTrees { .. })),
                full.min(8),
                1,
            ),
            (of(|k| matches!(k, UnitKind::TreeTop { .. })), 1, full),
            (of(|k| matches!(k, UnitKind::Level2Emit { .. })), 1, full),
            (
                of(|k| matches!(k, UnitKind::Leaves { .. })),
                self.emit_conc,
                1,
            ),
        ];
        let mut receipts = Vec::with_capacity(units.units().len());
        for (i, (ids, concurrency, unit_parallelism)) in schedule.into_iter().enumerate() {
            receipts.extend(
                self.drive_units(
                    env,
                    &units,
                    &trees,
                    &leaf_shards,
                    ids,
                    concurrency,
                    unit_parallelism,
                    &graph_budget,
                )
                .await?,
            );
            if i == 0 {
                self.reclaim(ReclaimStage::EmitRecords(self.plan.scatter_units()))
                    .await?;
            }
        }
        self.reclaim(ReclaimStage::FinalShards).await?;
        Ok(receipts)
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

/// Runs the local driver: pure stages, an epoch claim, every Build Unit, and publication.
///
/// `work_dir` is the attempt's process-private spill directory, or `None` for a resident
/// build. Terminal unit failures are recorded under the claimed epoch; pure-stage failures
/// are returned without being persisted.
pub(crate) async fn run_pipeline<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
    work_dir: Option<PathBuf>,
) -> Result<(IndexManifest, BulkBuildReport)> {
    let mut report = BulkBuildReport {
        in_memory_mode: work_dir.is_none(),
        rotation_seed: *index.rotation_seed(),
        ..BulkBuildReport::default()
    };
    let budget = effective_budget(
        bulk.backend().admission_budget(),
        options.max_txn_mutations,
        options.max_txn_bytes,
    )?;
    let quota = Arc::new(ScratchQuota::new(options.scratch_bytes));

    let plan_start = Instant::now();
    let (snapshot, plan, shard) = open_snapshot_and_plan(bulk, index, descriptor, options).await?;
    report.plan = plan_start.elapsed();

    let spill = work_dir.map(|dir| (dir, Arc::clone(&quota)));
    let ctx = PipelineContext::new(
        bulk,
        index,
        snapshot,
        Arc::clone(&plan),
        Arc::clone(&shard),
        spill,
        descriptor,
        options,
    )?;

    let ingest_start = Instant::now();
    let counts = ctx.run_scatter_stage().await?;
    report.ingest = ingest_start.elapsed();

    let construct_start = Instant::now();
    let (map, units) = {
        let ctx_c = Arc::clone(&ctx);
        let map = Arc::new(
            ctx.spawn_cpu(move |_| {
                let mut rows = vec![0_u64; ctx_c.shard.total_shards as usize];
                let mut ids = vec![0_u64; ctx_c.shard.id_bucket_count() as usize];
                for (r, b) in &counts {
                    for (acc, n) in rows.iter_mut().zip(r).chain(ids.iter_mut().zip(b)) {
                        *acc = acc.checked_add(*n).ok_or_else(corrupt)?;
                    }
                }
                ShardMap::build(
                    &ctx_c.plan,
                    &ctx_c.shard,
                    &ctx_c.manifest,
                    &ctx_c.kernel,
                    &rows,
                    ids,
                )
            })
            .await?,
        );
        ctx.run_leaves_stage(Arc::clone(&map)).await?;
        let (ctx_c, map_c) = (Arc::clone(&ctx), Arc::clone(&map));
        let units = ctx
            .spawn_cpu(move |ctrl| {
                let runs: Vec<Vec<(TreeKey, u32)>> = ctx_c
                    .leaf_tree_runs
                    .iter()
                    .map(|slot| std::mem::take(&mut *lock_mutex(slot)))
                    .collect();
                UnitPlanData::build(
                    &ctx_c.plan,
                    &ctx_c.shard,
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
    report.construct = construct_start.elapsed();

    let fence = claim_epoch(bulk, index, descriptor, &units).await?;
    let emit_start = Instant::now();
    let writer_lanes = options.parallelism.clamp(1, MAX_WRITER_LANES);
    let env = StageEnv {
        backend: bulk.backend(),
        control: bulk.options().clone(),
        writer_lanes,
        commit_sem: Arc::new(Semaphore::new(writer_lanes)),
        admission: bulk.cpu_admission(),
        manifest: index.clone(),
        fence,
        budget,
        retry: bulk.retry(),
    };
    let leaf_shards = Arc::new(map.leaf_shards().collect::<Vec<_>>());
    let receipts = match ctx.run_units(&env, units, leaf_shards).await {
        Ok(receipts) => receipts,
        Err(error) => {
            // The unit's error wins; failing to persist it leaves the build restartable.
            let _ = record_failure(bulk, index, fence.epoch, Some(fence), error.kind()).await;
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
    report.scratch_written_bytes = quota.written();
    report.peak_scratch_bytes = quota.peak();
    Ok((active, report))
}

fn compute_non_empty_runs_by_shard(
    store: &StageStore,
    scatter_units: u32,
    remap: &[u32],
    memory_budget_bytes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<RemappedSources> {
    let coarse_shards = remap.len();
    // Keep buffered `(run, orig_shard)` pairs plus the transposed `by_dst` matrix
    // strictly within `memory_bytes / 4` so each `vec-*` index table is read once.
    let pair_budget_bytes = (memory_budget_bytes / 4).max(64 * 1024);
    let max_pairs = pair_budget_bytes / (2 * std::mem::size_of::<(u32, u32)>());
    let mut non_empty_pairs: Option<Vec<(u32, u32)>> = Some(Vec::new());
    let mut non_empty = vec![false; coarse_shards];
    for run in 0..scatter_units {
        if run.is_multiple_of(64) {
            check()?;
        }
        let c = store.read_scatter_counts(run, coarse_shards)?;
        for (orig, v) in c.into_iter().enumerate() {
            if v > 0 {
                non_empty[orig] = true;
                if let Some(pairs) = non_empty_pairs.as_mut() {
                    if pairs.len() < max_pairs {
                        pairs.push((run, orig as u32));
                    } else {
                        non_empty_pairs = None;
                    }
                }
            }
        }
    }

    let Some(pairs) = non_empty_pairs else {
        let mut src_shards_by_dst: Vec<Vec<u32>> = vec![Vec::new(); coarse_shards];
        for (orig, &dst) in remap.iter().enumerate() {
            if non_empty[orig] {
                src_shards_by_dst[dst as usize].push(orig as u32);
            }
        }
        return Ok(RemappedSources::OnDemand {
            scatter_units,
            src_shards_by_dst,
        });
    };

    let mut dst_counts = vec![0_usize; coarse_shards];
    for &(_, orig) in &pairs {
        dst_counts[remap[orig as usize] as usize] += 1;
    }
    let mut by_dst: Vec<Vec<(u32, u32)>> = dst_counts.into_iter().map(Vec::with_capacity).collect();
    for (run, orig) in pairs {
        by_dst[remap[orig as usize] as usize].push((run, orig));
    }
    Ok(RemappedSources::Indexed(by_dst))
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

    #[test]
    fn memory_store_takes_shard_once_and_disk_reclaim_deletes_files() {
        let manifest = IndexManifest::new(
            crate::storage::values::IndexLifecycle::Building,
            crate::api::LogicalIndexId::new(1).unwrap(),
            crate::api::IndexConfig::new(2, crate::api::Metric::L2).unwrap(),
            [9; 32],
        )
        .unwrap();
        let store = StageStore::Memory(MemoryStore::new(1, 1));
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
        };
        store
            .put_shard_state(0, &manifest, &plan, state, &|| Ok(()))
            .unwrap();
        assert_eq!(
            store
                .take_shard_state(0, &manifest)
                .unwrap()
                .rows
                .rows
                .len(),
            1
        );
        assert_eq!(
            store.take_shard_state(0, &manifest).err().unwrap().kind(),
            ErrorKind::Corruption
        );

        let dir = tempfile::tempdir().unwrap();
        let quota = Arc::new(ScratchQuota::new(4096));
        let dstore = DiskStore {
            dir: dir.path().to_path_buf(),
            quota: Arc::clone(&quota),
            indexed: IndexedFiles::new(INDEXED_FILES_CAPACITY),
        };
        let vec0 = dstore.key_path("vec", 0);
        write_indexed_slices(&vec0, &[b"p".to_vec()], None, &quota, &|| Ok(())).unwrap();
        // Cache an open handle; reclaiming must drop it with the file.
        assert_eq!(
            dstore.indexed.read_slice(&vec0, 0).unwrap(),
            Some(b"p".to_vec())
        );
        dstore.reclaim(&ReclaimStage::ScatterVecs(2), 1).unwrap();
        assert!(!vec0.exists());
        assert_eq!(quota.written(), quota.peak());
        assert_eq!(
            dstore.indexed.read_slice(&vec0, 0).unwrap_err().kind(),
            ErrorKind::Backend
        );
        fs::create_dir(&vec0).unwrap();
        assert_eq!(
            dstore
                .reclaim(&ReclaimStage::ScatterVecs(1), 1)
                .unwrap_err()
                .kind(),
            ErrorKind::Backend
        );
    }

    #[test]
    fn scatter_concurrency_fits_spill_memory() {
        let mib = 1024 * 1024;
        for (units, spu, mem, par) in [
            (3_125, 32, 512 * mib, 8),
            (3_125, 32, 128 * mib, 8),
            (4, 1, 128 * mib, 8),
            (2_500, 2, 512 * mib, 8),
        ] {
            let conc = scatter_concurrency(units, spu, 768, mem, par, BuildMode::Spill);
            assert!(conc >= 1 && conc <= units as usize);
            assert!(conc == 1 || conc * spu * (16_384 * (768 * 4 + 256)) <= mem);
        }
    }
}
