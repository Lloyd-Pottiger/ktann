//! Sharded single-worker Bulk Build pipeline over resident memory or bounded local spill.
//!
//! One stage graph (`Plan -> Scatter -> Leaves -> Emit`) executes via [`PipelineContext`]
//! over a split [`StageStore`]: [`MemoryStore`] keeps resident per-slot structures and built
//! `ShardState`s in process memory (`0 B` scratch disk I/O, zero codec round-trips, zero
//! whole-shard cloning), while [`DiskStore`] spills checksummed files under `ScratchQuota`
//! into a process-private directory and reclaims each stage's files at its barrier.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bytes::Bytes;
use tokio::sync::Semaphore;

use crate::api::{
    BulkBuildReport, BulkWorkerOptions, Error, ErrorKind, OperationOptions, PartitionKey, Result,
};
use crate::bulk::files::io_error;
use crate::bulk::graphs::GraphMemoryBudget;
use crate::bulk::sharded::{
    AssignedLeafKey, EncodedUpperTree, INDEX_ENTRY_BYTES, IdFrameEntry, IndexedFiles,
    InternalNodePlan, LeafPlan, ScratchQuota, SegmentIngest, ShardLocation, ShardRows, ShardState,
    UpperTreeParams, assign_leaf_partition_keys, build_shard_leaves_with_parallelism,
    compute_shard_remap, decode_id_entries, decode_shard_centers, decode_shard_locations,
    decode_shard_slice, decode_shard_state, encode_id_buckets, encode_leaf_shard,
    encode_record_group_bucket, encode_shard_locations, encode_shard_slices, encode_shard_state,
    encode_upper_tree_nodes, group_tree_shards, ingest_segment_range, plan_grouped_upper_levels,
    plan_level2_group, plan_upper_tree_with_parallelism, read_checksummed_bytes,
    read_indexed_counts, resolve_shard_locations, shard_locations_by_bucket, verify_id_bucket,
    write_checksummed_bytes, write_indexed_slices,
};
use crate::bulk::{InputSnapshot, LtHash, ShardPlan, lock_mutex};
use crate::observe::labels::Operation;
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::WriteLogicalTxn;
use crate::storage::backend::{AdmissionBudget, Backend, HardLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::{BuildDescriptor, IndexManifest};

use super::{
    BuildMode, BulkContext, CpuAdmission, MAX_WRITER_LANES, RetryPolicy, SealedSummary, WriteFence,
    check_txn_fence, clear_stale_serving_data, commit_raw_prepared, corrupt, effective_budget,
    finalize_and_seal_loaded, retry_raw_write, seal_loaded,
};

/// Open indexed scratch files kept per [`DiskStore`], bounding descriptors held by one attempt.
const INDEXED_FILES_CAPACITY: usize = 64;
/// Internal nodes encoded (with their local graphs) per streamed upper-tree KV batch.
const UPPER_NODE_BATCH: usize = 64;

type RecordLocationEntry = (Bytes, TreeKey, PartitionKey);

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

/// Counts and conservation digests reported by one emission unit.
///
/// `aux_lthash` and `aux2_lthash` carry the stage's membership or tree-edge digests (see
/// [`verify_and_summarize_emissions`]); `aux_count` counts internal partitions.
#[derive(Clone, Copy, Default)]
pub(crate) struct UnitOutput {
    pub records: u64,
    pub kv_count: u64,
    pub aux_count: u64,
    pub aux_lthash: LtHash,
    pub aux2_lthash: LtHash,
}

impl UnitOutput {
    const fn with_records(records: u64) -> Self {
        Self {
            records,
            kv_count: 0,
            aux_count: 0,
            aux_lthash: LtHash::ZERO,
            aux2_lthash: LtHash::ZERO,
        }
    }

    fn accumulate(&mut self, other: Self) {
        self.records += other.records;
        self.kv_count += other.kv_count;
        self.aux_count += other.aux_count;
        self.aux_lthash.add_assign(other.aux_lthash);
        self.aux2_lthash.add_assign(other.aux2_lthash);
    }

    /// Accounts one encoded upper-tree batch.
    fn add_upper_tree(&mut self, enc: &EncodedUpperTree) {
        self.aux_count += enc.partitions;
        self.kv_count += enc.kvs.len() as u64;
        self.aux_lthash.add_assign(enc.edge_def_lthash);
        self.aux2_lthash.add_assign(enc.edge_ref_lthash);
    }
}

/// Backend, fence, and admission context shared by every stage of one attempt.
pub(crate) struct StageEnv<B: Backend> {
    pub backend: Arc<B>,
    pub control: OperationOptions,
    pub writer_lanes: usize,
    pub commit_sem: Arc<Semaphore>,
    pub admission: CpuAdmission<B>,
    pub manifest: IndexManifest,
    pub fence: WriteFence,
    pub budget: AdmissionBudget,
    pub retry: RetryPolicy,
}

impl<B: Backend> Clone for StageEnv<B> {
    fn clone(&self) -> Self {
        Self {
            backend: Arc::clone(&self.backend),
            control: self.control.clone(),
            writer_lanes: self.writer_lanes,
            commit_sem: Arc::clone(&self.commit_sem),
            admission: self.admission.clone(),
            manifest: self.manifest.clone(),
            fence: self.fence,
            budget: self.budget,
            retry: self.retry,
        }
    }
}

impl<B: Backend> StageEnv<B> {
    pub(crate) async fn spawn_cpu<T: Send + 'static>(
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

    /// Opens an index-bound write transaction that conflict-protects the writer fence.
    async fn begin_fenced_txn(&self) -> Result<WriteLogicalTxn<'_, B::WriteTxn<'_>>> {
        let id = self.manifest.logical_index_id();
        let raw = self.backend.begin_write().await?;
        let mut txn = WriteLogicalTxn::for_index(
            raw,
            &self.manifest,
            self.backend.hard_limits(),
            self.budget,
        );
        txn.warm_for_update(vec![
            crate::storage::keys::LogicalKey::Manifest(id),
            crate::storage::keys::LogicalKey::BuildState(id),
        ])
        .await?;
        check_txn_fence(&mut txn, &self.manifest, self.fence).await?;
        Ok(txn)
    }

    async fn commit_chunk(&self, chunk: Vec<(Bytes, Bytes)>) -> Result<()> {
        let _permit = self
            .commit_sem
            .acquire()
            .await
            .map_err(|_| Error::new(ErrorKind::Other))?;
        let chunk_ref = &chunk;
        retry_raw_write(
            &self.control,
            Operation::RunBulkBuild,
            self.retry,
            || async {
                let prepared = async {
                    let mut txn = self.begin_fenced_txn().await?;
                    txn.apply_sorted_blind_puts(chunk_ref.to_vec()).await?;
                    Ok((Some(txn), ()))
                }
                .await;
                commit_raw_prepared(prepared).await
            },
        )
        .await
    }
}

/// Bounded producer handle pushing pre-sorted KV chunks into a [`ChunkCommitPipeline`].
#[derive(Clone)]
struct ChunkCommitSender {
    tx: tokio::sync::mpsc::Sender<Vec<(Bytes, Bytes)>>,
    budget: AdmissionBudget,
    failed: Arc<AtomicBool>,
}

impl ChunkCommitSender {
    /// Queues `kvs` for commit, returning `Ok(false)` once a commit lane has failed so the
    /// producer stops early; [`ChunkCommitPipeline::finish`] then reports the lane's error.
    fn send_kvs_blocking(&self, kvs: Vec<(Bytes, Bytes)>) -> Result<bool> {
        if kvs.is_empty() {
            return Ok(!self.failed.load(Ordering::Acquire));
        }
        for chunk in super::split_into_chunks(kvs, self.budget)? {
            if self.failed.load(Ordering::Acquire) || self.tx.blocking_send(chunk).is_err() {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Bounded multi-lane commit pipeline overlapping CPU KV encoding with backend commit RTTs.
struct ChunkCommitPipeline {
    sender: Option<ChunkCommitSender>,
    workers: tokio::task::JoinSet<Result<()>>,
}

impl ChunkCommitPipeline {
    fn new<B: Backend>(env: &StageEnv<B>) -> Self {
        let lanes = env.writer_lanes.clamp(1, MAX_WRITER_LANES);
        let (tx, rx) =
            tokio::sync::mpsc::channel::<Vec<(Bytes, Bytes)>>(lanes.saturating_mul(2).max(2));
        let rx = Arc::new(tokio::sync::Mutex::new(rx));
        let failed = Arc::new(AtomicBool::new(false));
        let mut workers = tokio::task::JoinSet::<Result<()>>::new();
        for _ in 0..lanes {
            let (rx_c, env_c, failed_c) = (Arc::clone(&rx), env.clone(), Arc::clone(&failed));
            workers.spawn(async move {
                while !failed_c.load(Ordering::Acquire) {
                    let res = async {
                        crate::runtime::check_control(&env_c.control)?;
                        let Some(chunk) = rx_c.lock().await.recv().await else {
                            return Ok(false);
                        };
                        env_c.commit_chunk(chunk).await?;
                        Ok(true)
                    }
                    .await;
                    match res {
                        Ok(true) => {}
                        Ok(false) => return Ok(()),
                        Err(e) => {
                            failed_c.store(true, Ordering::Release);
                            rx_c.lock().await.close();
                            return Err(e);
                        }
                    }
                }
                Ok(())
            });
        }
        Self {
            sender: Some(ChunkCommitSender {
                tx,
                budget: env.budget,
                failed,
            }),
            workers,
        }
    }

    fn sender(&self) -> ChunkCommitSender {
        self.sender.as_ref().expect("sender before finish").clone()
    }

    /// Stops lanes from taking further chunks after a producer failure.
    fn stop(&self) {
        if let Some(sender) = &self.sender {
            sender.failed.store(true, Ordering::Release);
        }
    }

    /// Closes the queue and drains every lane, returning the first lane error.
    async fn finish(mut self) -> Result<()> {
        self.sender.take();
        let mut first_err: Option<Error> = None;
        while let Some(res) = self.workers.join_next().await {
            if let Err(e) = res
                .map_err(|e| Error::with_source(ErrorKind::Other, e))
                .and_then(|r| r)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        first_err.map_or(Ok(()), Err)
    }
}

// ============================================================================
// Split Intermediate Stage Storage: Resident `MemoryStore` & Checksummed `DiskStore`
// ============================================================================

/// Intermediate state released at one stage barrier.
enum ReclaimStage {
    ScatterVecs(u32),
    EmitRecords(u32, Arc<LeafPlan>),
    FinalShards(Arc<LeafPlan>, u64),
}

/// Resident per-slot intermediate storage for zero-disk builds.
struct MemoryStore {
    scatter_ids: Vec<Mutex<Vec<Vec<IdFrameEntry>>>>,
    scatter_shards: Vec<Mutex<Vec<ShardRows>>>,
    shards: Vec<Mutex<Option<ShardState>>>,
    /// Per Coarse Shard, its [`shard_locations_by_bucket`] lists (empty for leafless shards).
    shard_locations: Vec<Mutex<Vec<Vec<ShardLocation>>>>,
    /// Exact leaf `parent_hint` arrays for 3+-level trees (`total_leaves > max_internal`).
    leaf_parents: Mutex<HashMap<u32, Arc<Vec<u64>>>>,
}

impl MemoryStore {
    fn new(scatter_units: u32, coarse_shards: u32) -> Self {
        Self {
            scatter_ids: slots(scatter_units as usize),
            scatter_shards: slots(scatter_units as usize),
            shards: slots(coarse_shards as usize),
            shard_locations: slots(coarse_shards as usize),
            leaf_parents: Mutex::new(HashMap::new()),
        }
    }

    fn reclaim(&self, stage: &ReclaimStage) {
        match stage {
            ReclaimStage::ScatterVecs(_) => clear_slots(&self.scatter_shards),
            ReclaimStage::EmitRecords(_, _) => {
                clear_slots(&self.scatter_ids);
                clear_slots(&self.shard_locations);
            }
            ReclaimStage::FinalShards(_, _) => {
                clear_slots(&self.shards);
                lock_mutex(&self.leaf_parents).clear();
            }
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
    fn reclaim(&self, stage: &ReclaimStage, plan: &ShardPlan) -> Result<()> {
        let mut paths = Vec::new();
        match stage {
            ReclaimStage::ScatterVecs(n) => {
                paths.extend((0..*n).map(|run| self.key_path("vec", run)));
            }
            ReclaimStage::EmitRecords(scatter_units, leaf_plan) => {
                paths.extend((0..*scatter_units).map(|run| self.key_path("ids", run)));
                for (s, assigned) in leaf_plan.assigned.iter().enumerate() {
                    if !assigned.is_empty() {
                        paths.push(self.key_path("loc", s as u32));
                    }
                }
            }
            ReclaimStage::FinalShards(leaf_plan, max_internal) => {
                for s in 0..plan.total_shards {
                    paths.push(self.key_path("shard", s));
                    paths.push(self.key_path("centers", s));
                }
                for (tree_id, tree) in leaf_plan.trees.iter().enumerate() {
                    if tree.total_leaves > *max_internal {
                        paths.push(self.key_path("lpar", tree_id as u32));
                    }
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
    fn put_leaf_parents(
        &self,
        tree_id: u32,
        parents: Vec<u64>,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        if parents.is_empty() {
            return Ok(());
        }
        match self {
            Self::Memory(m) => {
                lock_mutex(&m.leaf_parents).insert(tree_id, Arc::new(parents));
                Ok(())
            }
            Self::Disk(d) => {
                let mut raw = Vec::with_capacity(parents.len().saturating_mul(8));
                for p in parents {
                    raw.extend_from_slice(&p.to_le_bytes());
                }
                write_checksummed_bytes(&d.key_path("lpar", tree_id), &raw, &d.quota, check)?;
                Ok(())
            }
        }
    }

    fn read_leaf_parents(&self, tree_id: u32, expected_leaves: u64) -> Result<Arc<Vec<u64>>> {
        let expected_len = usize::try_from(expected_leaves).map_err(|_| corrupt())?;
        match self {
            Self::Memory(m) => {
                let guard = lock_mutex(&m.leaf_parents);
                let parents = guard.get(&tree_id).ok_or_else(corrupt)?;
                if parents.len() != expected_len {
                    return Err(corrupt());
                }
                Ok(Arc::clone(parents))
            }
            Self::Disk(d) => {
                let raw = read_checksummed_bytes(&d.key_path("lpar", tree_id))?;
                if raw.len() != expected_len.saturating_mul(8) {
                    return Err(corrupt());
                }
                let mut out = Vec::with_capacity(expected_len);
                let (chunks, remainder) = raw.as_chunks::<8>();
                if !remainder.is_empty() {
                    return Err(corrupt());
                }
                for &chunk in chunks {
                    out.push(u64::from_le_bytes(chunk));
                }
                Ok(Arc::new(out))
            }
        }
    }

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

    /// Moves shard `s`'s final state out of the store for `STAGE_EMIT_LEAVES`.
    fn take_shard_state(&self, s: u32, manifest: &IndexManifest) -> Result<ShardState> {
        match self {
            Self::Memory(m) => slot_guard(&m.shards, s)?.take().ok_or_else(corrupt),
            Self::Disk(d) => d.load_shard_state(s, manifest),
        }
    }

    /// Gathers Record-ID bucket `bucket`'s locations from every leaf-bearing shard.
    fn load_bucket_locations(
        &self,
        bucket: u32,
        leaf_plan: &LeafPlan,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<RecordLocationEntry>> {
        let mut out = Vec::new();
        for (s, shard_assigned) in leaf_plan.assigned.iter().enumerate() {
            if shard_assigned.is_empty() {
                continue;
            }
            if s.is_multiple_of(64) {
                check()?;
            }
            let locs = match self {
                Self::Memory(m) => std::mem::take(
                    slot_guard(&m.shard_locations, s as u32)?
                        .get_mut(bucket as usize)
                        .ok_or_else(corrupt)?,
                ),
                Self::Disk(d) => {
                    match d
                        .indexed
                        .read_slice(&d.key_path("loc", s as u32), bucket as usize)?
                    {
                        Some(raw) => decode_shard_locations(&raw)?,
                        None => Vec::new(),
                    }
                }
            };
            resolve_shard_locations(locs, shard_assigned, &leaf_plan.trees, &mut out)?;
        }
        Ok(out)
    }
}

// ============================================================================
// Pipeline Orchestration (`PipelineContext`)
// ============================================================================

/// Shared immutable execution state for one Bulk Build pipeline attempt.
///
/// Stage closures share one `Arc<PipelineContext<B>>`, and each pipeline stage is a
/// method over [`StageStore`].
struct PipelineContext<B: Backend> {
    env: StageEnv<B>,
    mode: BuildMode,
    /// `env.manifest`'s cached vector kernel, shared by every CPU stage.
    kernel: Arc<VectorKernel>,
    snapshot: InputSnapshot,
    plan: ShardPlan,
    store: StageStore,
    /// Per Coarse Shard, its final leaves' Tree Keys as `(Tree Key, leaf count)` runs in
    /// shard-local leaf order, recorded by the Leaves stage for Partition Key assignment.
    leaf_tree_runs: Vec<Mutex<Vec<(TreeKey, u32)>>>,
    hard_limits: HardLimits,
    sample_items: usize,
    refinement_rounds: u8,
    effective_mem: usize,
    graph_memory_bytes: usize,
    parallelism: usize,
    scatter_units: u32,
    segs_per_run: usize,
    scatter_conc: usize,
    leaf_conc: usize,
    emit_conc: usize,
}

/// Plans `(scatter_conc, segs_per_run, scatter_units)` coherently within `effective_mem`.
///
/// Under tight memory budgets with many input segments (for example 512 MiB / 768D / 100k
/// segments), greedily giving all memory slots to `scatter_conc` would collapse
/// `segs_per_run` to `1` and explode the number of `ids-*`/`vec-*` run files opened by
/// Records emission and the Leaves stage.
fn plan_scatter_layout(
    seg_count: usize,
    dim: usize,
    effective_mem: usize,
    parallelism: usize,
    mode: BuildMode,
) -> Result<(usize, usize, u32)> {
    if seg_count == 0 {
        return Ok((1, 1, 0));
    }
    let max_conc = parallelism.clamp(1, if mode.is_resident() { 16 } else { 8 });
    let desired_segs = seg_count.div_ceil(2_048).clamp(1, 32);
    let (scatter_conc, segs_per_run) = if mode.is_resident() {
        (
            max_conc.min(seg_count.div_ceil(desired_segs)).max(1),
            desired_segs,
        )
    } else {
        let seg_mem = 16_384_usize
            .saturating_mul(dim.saturating_mul(4).saturating_add(256))
            .max(1);
        let slots = (effective_mem / seg_mem).max(1);
        if desired_segs == 1 {
            (slots.clamp(1, max_conc).min(seg_count).max(1), 1)
        } else {
            let min_conc = if slots >= 4 { 2.min(max_conc) } else { 1 };
            let conc = (slots / desired_segs).clamp(min_conc, max_conc).max(1);
            let spr = (slots / conc).clamp(1, desired_segs);
            (conc.min(seg_count.div_ceil(spr)).max(1), spr)
        }
    };
    let scatter_units = u32::try_from(seg_count.div_ceil(segs_per_run))
        .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    Ok((scatter_conc, segs_per_run, scatter_units))
}

impl<B: Backend> PipelineContext<B> {
    fn new(
        env: StageEnv<B>,
        snapshot: InputSnapshot,
        plan: ShardPlan,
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
        let seg_count = snapshot.segments().len();
        let (scatter_conc, segs_per_run, scatter_units) = plan_scatter_layout(
            seg_count,
            env.manifest.config().dimension(),
            effective_mem,
            parallelism,
            mode,
        )?;
        let leaf_conc = (effective_mem / (96 * 1024 * 1024))
            .clamp(1, parallelism.min(8))
            .min(plan.total_shards.max(1) as usize);
        let emit_conc = if mode.is_resident() {
            parallelism.min(8)
        } else {
            (effective_mem / (64 * 1024 * 1024)).clamp(1, parallelism.min(8))
        };
        let store = match spill {
            None => StageStore::Memory(MemoryStore::new(scatter_units, plan.total_shards)),
            Some((dir, quota)) => StageStore::Disk(DiskStore {
                dir,
                quota,
                indexed: IndexedFiles::new(INDEXED_FILES_CAPACITY),
            }),
        };
        let hard_limits = env.backend.hard_limits();
        let kernel = env.manifest.vector_kernel_arc()?;
        let leaf_tree_runs = slots(plan.total_shards as usize);

        Ok(Arc::new(Self {
            env,
            mode,
            kernel,
            snapshot,
            plan,
            store,
            leaf_tree_runs,
            hard_limits,
            sample_items: descriptor.options().sample_items,
            refinement_rounds: descriptor.refinement_rounds(),
            effective_mem,
            graph_memory_bytes: options.graph_memory_bytes,
            parallelism,
            scatter_units,
            segs_per_run,
            scatter_conc,
            leaf_conc,
            emit_conc,
        }))
    }

    async fn reclaim(self: &Arc<Self>, stage: ReclaimStage) -> Result<()> {
        match &self.store {
            StageStore::Memory(m) => {
                m.reclaim(&stage);
                Ok(())
            }
            StageStore::Disk(_) => {
                let ctx = Arc::clone(self);
                self.env
                    .spawn_cpu(move |_| match &ctx.store {
                        StageStore::Disk(d) => d.reclaim(&stage, &ctx.plan),
                        StageStore::Memory(_) => Ok(()),
                    })
                    .await
            }
        }
    }

    /// Runs a CPU stage on the blocking pool, one unit per `spawn_cpu`.
    async fn drive_cpu_stage<F>(
        self: &Arc<Self>,
        unit_count: u32,
        concurrency: usize,
        work: F,
    ) -> Result<Vec<UnitOutput>>
    where
        F: Fn(u32, &IndexManifest, &(dyn Fn() -> Result<()> + Sync)) -> Result<UnitOutput>
            + Send
            + Sync
            + 'static,
    {
        let work = Arc::new(work);
        let ctx = Arc::clone(self);
        drive_local_stage(&self.env.control, unit_count, concurrency, move |unit| {
            let (ctx, work) = (Arc::clone(&ctx), Arc::clone(&work));
            async move {
                let manifest = ctx.env.manifest.clone();
                ctx.env
                    .spawn_cpu(move |ctrl| {
                        work(unit, &manifest, &|| crate::runtime::check_control(ctrl))
                    })
                    .await
            }
        })
        .await
    }

    /// Stage 1: Scatters input segments into Coarse Shards and Record-ID buckets.
    async fn run_scatter_stage(self: &Arc<Self>) -> Result<u64> {
        let seg_count = self.snapshot.segments().len();
        let ctx = Arc::clone(self);
        let done = self
            .drive_cpu_stage(
                self.scatter_units,
                self.scatter_conc,
                move |unit, manifest, check| {
                    let seg_start = (unit as usize) * ctx.segs_per_run;
                    let seg_end = (seg_start + ctx.segs_per_run).min(seg_count);
                    let seg = ingest_segment_range(
                        &ctx.snapshot,
                        seg_start..seg_end,
                        manifest,
                        &ctx.kernel,
                        &ctx.plan,
                        ctx.hard_limits,
                        check,
                    )?;
                    let records = seg.records;
                    ctx.store.put_scatter_run(unit, manifest, seg, check)?;
                    Ok(UnitOutput::with_records(records))
                },
            )
            .await?;
        Ok(done.iter().map(|u| u.records).sum())
    }

    /// Stage 3: Builds and optionally refines leaves per Coarse Shard and reclaims `vec-*`.
    async fn run_leaves_stage(self: &Arc<Self>) -> Result<()> {
        let coarse_shards = self.plan.total_shards;
        let remapped: Arc<Mutex<Option<Arc<RemappedSources>>>> = Arc::new(Mutex::new(None));
        let ctx = Arc::clone(self);
        self.drive_cpu_stage(coarse_shards, self.leaf_conc, move |s, manifest, check| {
            let sources = get_or_init_slot(&remapped, || {
                compute_non_empty_runs_by_shard(
                    &ctx.store,
                    ctx.scatter_units,
                    manifest,
                    &ctx.kernel,
                    &ctx.plan,
                    ctx.effective_mem,
                    check,
                )
            })?;
            ctx.build_leaf_shard(s, manifest, &sources, check)
        })
        .await?;
        self.reclaim(ReclaimStage::ScatterVecs(self.scatter_units))
            .await
    }

    fn build_leaf_shard(
        &self,
        s: u32,
        manifest: &IndexManifest,
        sources: &RemappedSources,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<UnitOutput> {
        let mut rows = ShardRows::new(manifest.config().dimension());
        match sources {
            RemappedSources::Indexed(by_dst) => {
                for (idx, &(run, src_s)) in by_dst[s as usize].iter().enumerate() {
                    if idx.is_multiple_of(32) {
                        check()?;
                    }
                    self.store
                        .take_scatter_shard_rows(run, src_s as usize, manifest, &mut rows)?;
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
                                manifest,
                                &mut rows,
                            )?;
                        }
                    }
                }
            }
        }
        let shard_state = if rows.rows.is_empty() {
            ShardState {
                rows,
                leaves: Vec::new(),
            }
        } else {
            let intra_shard_parallelism = (self.parallelism / self.leaf_conc.max(1)).max(1);
            build_shard_leaves_with_parallelism(
                manifest,
                &self.kernel,
                self.sample_items,
                rows,
                self.refinement_rounds,
                intra_shard_parallelism,
                check,
            )?
        };
        // Leaves are grouped by Tree Key within a shard, so runs stay compact.
        let mut runs: Vec<(TreeKey, u32)> = Vec::new();
        for leaf in &shard_state.leaves {
            match runs.last_mut() {
                Some((tk, n)) if tk.as_bytes() == leaf.tree_key.as_bytes() => {
                    *n = n.checked_add(1).ok_or_else(corrupt)?;
                }
                _ => runs.push((leaf.tree_key.clone(), 1)),
            }
        }
        *slot_guard(&self.leaf_tree_runs, s)? = runs;
        self.store
            .put_shard_state(s, manifest, &self.plan, shard_state, check)?;
        // Leaves units report nothing: later stages read the stored shard state, and the
        // stage barrier only gates reclamation.
        Ok(UnitOutput::default())
    }

    /// Deterministically derives `LeafPlan` from the Leaves stage's per-shard Tree Key runs.
    async fn compute_leaf_plan(self: &Arc<Self>, scatter_records: u64) -> Result<Arc<LeafPlan>> {
        let ctx = Arc::clone(self);
        let leaf_plan = self
            .env
            .spawn_cpu(move |_| {
                let runs: Vec<Vec<(TreeKey, u32)>> = ctx
                    .leaf_tree_runs
                    .iter()
                    .map(|slot| std::mem::take(&mut *lock_mutex(slot)))
                    .collect();
                let (assigned, trees) = assign_leaf_partition_keys(&runs, |shard_runs| {
                    shard_runs
                        .iter()
                        .flat_map(|(tk, n)| std::iter::repeat_n(tk, *n as usize))
                })?;
                Ok(LeafPlan {
                    scatter_records,
                    assigned,
                    trees,
                })
            })
            .await?;
        Ok(Arc::new(leaf_plan))
    }

    /// Runs an emit stage through one stage-wide `ChunkCommitPipeline`, always draining its
    /// commit lanes before returning; a unit error takes precedence over a lane error.
    async fn drive_emit_stage<F, Fut>(
        &self,
        unit_count: u32,
        concurrency: usize,
        work: F,
    ) -> Result<Vec<UnitOutput>>
    where
        F: Fn(u32, ChunkCommitSender) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<UnitOutput>> + Send + 'static,
    {
        let pipeline = ChunkCommitPipeline::new(&self.env);
        let sender = pipeline.sender();
        // The executor drops `work` (and its `sender` clone) before `finish` drains the lanes.
        let outputs = drive_local_stage(&self.env.control, unit_count, concurrency, move |u| {
            work(u, sender.clone())
        })
        .await;
        if outputs.is_err() {
            pipeline.stop();
        }
        let drained = pipeline.finish().await;
        let outputs = outputs?;
        drained?;
        Ok(outputs)
    }

    /// Stage 30: Verifies global Record-ID uniqueness per Record-ID bucket, then emits
    /// `[0x01 Record + Payload + RecordLocation]` groups in sorted keyspace order and reclaims
    /// scatter ID runs and shard locations at the barrier.
    async fn run_emit_records(
        self: &Arc<Self>,
        leaf_plan: &Arc<LeafPlan>,
    ) -> Result<Vec<UnitOutput>> {
        let id_buckets = self.plan.id_bucket_count();
        let avg_rec_bytes = ((self.snapshot.manifest().bytes()
            / self.snapshot.manifest().items().max(1)) as usize)
            .saturating_add(128)
            .max(128);
        let per_emit_worker_mem = self.effective_mem / self.emit_conc.max(1);
        let max_records_per_subbatch = (per_emit_worker_mem / 2 / avg_rec_bytes).clamp(
            16,
            if self.mode.is_resident() {
                16_384
            } else {
                4_096
            },
        );
        // Pool `SegmentFileReader`s (each with a 32-FD cache) across tasks and buckets.
        // Scatter already verified whole-segment SHA-256; per-frame `xxh3_64` remains on.
        let readers = Arc::new(Mutex::new(
            Vec::<crate::bulk::files::SegmentFileReader>::new(),
        ));
        let ctx = Arc::clone(self);
        let lp = Arc::clone(leaf_plan);
        let done = self
            .drive_emit_stage(id_buckets, self.emit_conc, move |b, sender| {
                let (ctx_u, lp_u, pool) = (Arc::clone(&ctx), Arc::clone(&lp), Arc::clone(&readers));
                async move {
                    let ctx_c = Arc::clone(&ctx_u);
                    ctx_u
                        .env
                        .spawn_cpu(move |ctrl| {
                            let check = || crate::runtime::check_control(ctrl);
                            let mut seg_reader = lock_mutex(&pool)
                                .pop()
                                .unwrap_or_else(|| ctx_c.snapshot.frame_reader());
                            let res = ctx_c.encode_and_send_record_bucket(
                                b,
                                &lp_u,
                                max_records_per_subbatch,
                                &mut seg_reader,
                                &sender,
                                &check,
                            );
                            lock_mutex(&pool).push(seg_reader);
                            res
                        })
                        .await
                }
            })
            .await?;

        self.reclaim(ReclaimStage::EmitRecords(
            self.scatter_units,
            Arc::clone(leaf_plan),
        ))
        .await?;
        Ok(done)
    }

    fn encode_and_send_record_bucket(
        &self,
        bucket: u32,
        leaf_plan: &LeafPlan,
        max_records_per_subbatch: usize,
        seg_reader: &mut crate::bulk::files::SegmentFileReader,
        sender: &ChunkCommitSender,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<UnitOutput> {
        // Global Record-ID uniqueness is verified here, per bucket, before any of the bucket's
        // serving KVs are sent; a duplicate fails the whole build before `Loaded`.
        let mut ids = Vec::new();
        for run in 0..self.scatter_units {
            if run.is_multiple_of(32) {
                check()?;
            }
            self.store.take_id_bucket(run, bucket as usize, &mut ids)?;
        }
        let id_refs = verify_id_bucket(ids)?;
        let mut locs = self.store.load_bucket_locations(bucket, leaf_plan, check)?;
        if id_refs.len() != locs.len() {
            return Err(corrupt());
        }
        locs.sort_unstable_by(|x, y| x.0.cmp(&y.0));

        let mut total = UnitOutput::with_records(locs.len() as u64);
        let mut id_iter = id_refs.into_iter();
        let mut loc_iter = locs.into_iter();
        loop {
            let sub_refs: Vec<_> = id_iter.by_ref().take(max_records_per_subbatch).collect();
            if sub_refs.is_empty() {
                break;
            }
            let sub_locs: Vec<_> = loc_iter.by_ref().take(sub_refs.len()).collect();
            let (kvs, loc_lt) = encode_record_group_bucket(
                &self.env.manifest,
                seg_reader,
                sub_refs,
                sub_locs,
                self.hard_limits,
                check,
            )?;
            total.kv_count += kvs.len() as u64;
            total.aux_lthash.add_assign(loc_lt);
            if !sender.send_kvs_blocking(kvs)? {
                break;
            }
        }
        Ok(total)
    }

    /// Largest tree whose leaf centroids one upper-tree plan holds at once (a quarter of
    /// `memory_bytes`, at least two full internal partitions). A larger heavy tree plans its
    /// level-2 partitions per spatially coherent group of about this many leaves.
    fn level2_group_leaves(&self) -> u64 {
        let config = self.env.manifest.config();
        let per_leaf = (config.dimension() as u64)
            .saturating_mul(4)
            .saturating_add(64);
        ((self.effective_mem as u64 / 4) / per_leaf)
            .max(2 * u64::from(config.max_internal_partition_entries()))
    }

    fn upper_tree_params(&self, parallelism: usize) -> UpperTreeParams {
        UpperTreeParams::new(&self.env.manifest, self.sample_items, parallelism)
    }

    /// Stage 31: Builds and emits every Tree Manifest, upper internal partition, and
    /// partition-local HNSW graph.
    ///
    /// Heavy trees run one at a time with full parallelism; light Coarse Shards, whose trees
    /// each live wholly inside that shard, then run concurrently with one thread each.
    /// Working memory stays within one shard, one tree of at most
    /// [`Self::level2_group_leaves`] leaves, or one shard group of a larger tree.
    async fn run_emit_trees(
        self: &Arc<Self>,
        leaf_plan: &Arc<LeafPlan>,
    ) -> Result<Vec<UnitOutput>> {
        let graph_budget = Arc::new(GraphMemoryBudget::new(self.graph_memory_bytes));
        let heavy_count = u32::try_from(self.plan.heavy_trees.len())
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let unit = |light: bool| {
            let (ctx, lp, gb) = (
                Arc::clone(self),
                Arc::clone(leaf_plan),
                Arc::clone(&graph_budget),
            );
            move |u: u32, sender: ChunkCommitSender| {
                let (ctx, lp, gb) = (Arc::clone(&ctx), Arc::clone(&lp), Arc::clone(&gb));
                async move {
                    let ctx_c = Arc::clone(&ctx);
                    ctx.env
                        .spawn_cpu(move |ctrl| {
                            let check = || crate::runtime::check_control(ctrl);
                            if light {
                                let s = ctx_c.plan.light_shard_start + u;
                                ctx_c.emit_light_shard_trees(s, &lp, &gb, &sender, &check)
                            } else {
                                ctx_c.emit_heavy_tree(u as usize, &lp, &gb, &sender, &check)
                            }
                        })
                        .await
                }
            }
        };
        let mut outputs = self.drive_emit_stage(heavy_count, 1, unit(false)).await?;
        outputs.extend(
            self.drive_emit_stage(
                self.plan.light_shard_count,
                self.parallelism.min(8),
                unit(true),
            )
            .await?,
        );
        Ok(outputs)
    }

    /// Loads `(Partition Key, centroid)` for every non-root leaf of `tree_id` in `shards`.
    fn load_tree_leaves(
        &self,
        tree_id: u32,
        shards: &[u32],
        leaf_plan: &LeafPlan,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        let mut out = Vec::new();
        for &s in shards {
            check()?;
            let assigned = leaf_plan.assigned.get(s as usize).ok_or_else(corrupt)?;
            for (ak, centroid) in self.load_shard_leaves(s, assigned)? {
                if ak.tree_id == tree_id && !ak.is_single_leaf_root {
                    out.push((ak.partition_key, centroid));
                }
            }
        }
        Ok(out)
    }

    /// Encodes `nodes` with their local graphs into `kvs`, accounting them in `out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "node encoder binds tree key, planned nodes, graph threads and budget, output buffers, and cancellation"
    )]
    fn encode_nodes(
        &self,
        tree_key: &TreeKey,
        nodes: &[InternalNodePlan],
        threads: usize,
        graph_budget: &GraphMemoryBudget,
        out: &mut UnitOutput,
        kvs: &mut Vec<(Bytes, Bytes)>,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        let enc = encode_upper_tree_nodes(
            &self.env.manifest,
            &self.kernel,
            tree_key,
            nodes,
            graph_budget,
            self.hard_limits,
            threads,
            check,
        )?;
        out.add_upper_tree(&enc);
        kvs.extend(enc.kvs);
        Ok(())
    }

    /// Streams `nodes` in sorted batches of [`UPPER_NODE_BATCH`] partitions, returning
    /// `false` once a commit lane has failed.
    fn send_nodes(
        &self,
        tree_key: &TreeKey,
        nodes: &[InternalNodePlan],
        graph_budget: &GraphMemoryBudget,
        sender: &ChunkCommitSender,
        out: &mut UnitOutput,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<bool> {
        for batch in nodes.chunks(UPPER_NODE_BATCH) {
            let mut kvs = Vec::new();
            self.encode_nodes(
                tree_key,
                batch,
                self.parallelism,
                graph_budget,
                out,
                &mut kvs,
                check,
            )?;
            if !sender.send_kvs_blocking(kvs)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Emits all trees living in light Coarse Shard `s` in one sorted KV batch.
    fn emit_light_shard_trees(
        &self,
        s: u32,
        leaf_plan: &LeafPlan,
        graph_budget: &GraphMemoryBudget,
        sender: &ChunkCommitSender,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<UnitOutput> {
        let assigned = leaf_plan.assigned.get(s as usize).ok_or_else(corrupt)?;
        let mut by_tree: BTreeMap<u32, Vec<(PartitionKey, TrainedCentroid)>> = BTreeMap::new();
        for ak in assigned {
            by_tree.entry(ak.tree_id).or_default();
        }
        if assigned.iter().any(|ak| !ak.is_single_leaf_root) {
            for (ak, centroid) in self.load_shard_leaves(s, assigned)? {
                if !ak.is_single_leaf_root {
                    by_tree
                        .get_mut(&ak.tree_id)
                        .ok_or_else(corrupt)?
                        .push((ak.partition_key, centroid));
                }
            }
        }
        let mut out = UnitOutput::default();
        let mut kvs = Vec::new();
        for (tree_id, children) in by_tree {
            check()?;
            let tree = leaf_plan.trees.get(tree_id as usize).ok_or_else(corrupt)?;
            let planned = plan_upper_tree_with_parallelism(
                &self.env.manifest,
                &self.kernel,
                &tree.tree_key,
                tree.total_leaves,
                children,
                self.upper_tree_params(1),
                self.hard_limits,
                check,
            )?;
            self.store
                .put_leaf_parents(tree_id, planned.leaf_parents, check)?;
            out.records += 1;
            out.kv_count += 1;
            kvs.push(planned.tree_manifest_kv);
            self.encode_nodes(
                &tree.tree_key,
                &planned.internal_nodes,
                1,
                graph_budget,
                &mut out,
                &mut kvs,
                check,
            )?;
        }
        kvs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        sender.send_kvs_blocking(kvs)?;
        Ok(out)
    }

    /// Reads shard `s`'s leaf centroids paired with their assigned keys.
    fn load_shard_leaves(
        &self,
        s: u32,
        assigned: &[AssignedLeafKey],
    ) -> Result<Vec<(AssignedLeafKey, TrainedCentroid)>> {
        let centers = self.store.read_shard_centers(s, &self.env.manifest)?;
        if centers.len() != assigned.len() {
            return Err(corrupt());
        }
        Ok(assigned
            .iter()
            .copied()
            .zip(centers.into_iter().map(|(_, centroid)| centroid))
            .collect())
    }

    /// Emits heavy tree `h`: in one plan when it has at most
    /// [`Self::level2_group_leaves`] leaves, else with level 2 planned per shard group.
    fn emit_heavy_tree(
        &self,
        h: usize,
        leaf_plan: &LeafPlan,
        graph_budget: &GraphMemoryBudget,
        sender: &ChunkCommitSender,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<UnitOutput> {
        let heavy = self.plan.heavy_trees.get(h).ok_or_else(corrupt)?;
        let Some(tree_id) = leaf_plan.tree_id(&heavy.tree_key) else {
            return Ok(UnitOutput::default());
        };
        let tree = &leaf_plan.trees[tree_id as usize];
        let shards: Vec<u32> = (heavy.shard_start..heavy.shard_start + heavy.shard_count)
            .filter(|&s| {
                leaf_plan
                    .assigned
                    .get(s as usize)
                    .is_some_and(|a| !a.is_empty())
            })
            .collect();
        let mut out = UnitOutput::with_records(1);
        out.kv_count = 1;
        let group_leaves = self.level2_group_leaves();
        if tree.total_leaves <= group_leaves || shards.len() <= 1 {
            let children = self.load_tree_leaves(tree_id, &shards, leaf_plan, check)?;
            let planned = plan_upper_tree_with_parallelism(
                &self.env.manifest,
                &self.kernel,
                &tree.tree_key,
                tree.total_leaves,
                children,
                self.upper_tree_params(self.parallelism),
                self.hard_limits,
                check,
            )?;
            self.store
                .put_leaf_parents(tree_id, planned.leaf_parents, check)?;
            if sender.send_kvs_blocking(vec![planned.tree_manifest_kv])? {
                self.send_nodes(
                    &tree.tree_key,
                    &planned.internal_nodes,
                    graph_budget,
                    sender,
                    &mut out,
                    check,
                )?;
            }
            return Ok(out);
        }

        // Group the tree's Coarse Shards by coarse center so each group holds about
        // `group_leaves` leaves, then plan level 2 group by group.
        let params = self.upper_tree_params(self.parallelism);
        let avg_shard_leaves = tree.total_leaves.div_ceil(shards.len() as u64).max(1);
        let max_group_shards = usize::try_from((group_leaves / avg_shard_leaves).max(1))
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let shard_centers: Vec<(u32, &[f32])> = shards
            .iter()
            .map(|&s| (s, heavy.center((s - heavy.shard_start) as usize)))
            .collect();
        let groups = group_tree_shards(
            &self.kernel,
            self.sample_items,
            &shard_centers,
            max_group_shards,
            self.parallelism,
            check,
        )?;

        // Pass 1: plan each group's level-2 nodes, keeping only their centroids and child keys.
        let mut high_water = tree
            .total_leaves
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let mut level2 = Vec::with_capacity(groups.len());
        for group in &groups {
            let leaves = self.load_tree_leaves(tree_id, group, leaf_plan, check)?;
            level2.push(plan_level2_group(
                &self.kernel,
                params,
                leaves,
                &mut high_water,
                check,
            )?);
        }
        let mut leaf_parents =
            vec![0_u64; usize::try_from(tree.total_leaves).map_err(|_| corrupt())?];
        for node in level2.iter().flatten() {
            for leaf in &node.children {
                let slot = usize::try_from(leaf.get().checked_sub(2).ok_or_else(corrupt)?)
                    .map_err(|_| corrupt())?;
                *leaf_parents.get_mut(slot).ok_or_else(corrupt)? = node.partition.get();
            }
        }
        if leaf_parents.contains(&0) {
            return Err(corrupt());
        }
        self.store.put_leaf_parents(tree_id, leaf_parents, check)?;

        // Levels >= 3 over the level-2 centroids.
        let upper = plan_grouped_upper_levels(
            &self.env.manifest,
            &self.kernel,
            &tree.tree_key,
            level2
                .iter()
                .flatten()
                .map(|node| (node.partition, node.centroid.clone()))
                .collect(),
            high_water,
            params,
            self.hard_limits,
            check,
        )?;
        if !sender.send_kvs_blocking(vec![upper.tree_manifest_kv])?
            || !self.send_nodes(
                &tree.tree_key,
                &upper.upper_nodes,
                graph_budget,
                sender,
                &mut out,
                check,
            )?
        {
            return Ok(out);
        }

        // Pass 2: reload each group's leaf centroids and emit its level-2 nodes.
        for (group, nodes) in groups.iter().zip(level2) {
            let mut leaves: HashMap<PartitionKey, TrainedCentroid> = self
                .load_tree_leaves(tree_id, group, leaf_plan, check)?
                .into_iter()
                .collect();
            let planned = nodes
                .into_iter()
                .map(|node| {
                    Ok(InternalNodePlan {
                        partition: node.partition,
                        level: 2,
                        parent_hint: Some(
                            *upper
                                .level2_parents
                                .get(&node.partition)
                                .ok_or_else(corrupt)?,
                        ),
                        centroid: node.centroid,
                        children: node
                            .children
                            .into_iter()
                            .map(|pk| Ok((pk, leaves.remove(&pk).ok_or_else(corrupt)?)))
                            .collect::<Result<_>>()?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if !leaves.is_empty() {
                return Err(corrupt());
            }
            if !self.send_nodes(
                &tree.tree_key,
                &planned,
                graph_budget,
                sender,
                &mut out,
                check,
            )? {
                break;
            }
        }
        Ok(out)
    }

    /// Resolves each of one shard's `assigned` leaves' exact `parent_hint`: `None` for a
    /// single-leaf root, the root for two-level trees, and the planned parent recorded by
    /// Stage 31 for deeper trees (loaded once per tree).
    fn leaf_parent_hints(
        &self,
        leaf_plan: &LeafPlan,
        assigned: &[AssignedLeafKey],
    ) -> Result<Vec<Option<PartitionKey>>> {
        let max_internal = u64::from(self.env.manifest.config().max_internal_partition_entries());
        let mut deep_parents: HashMap<u32, Arc<Vec<u64>>> = HashMap::new();
        let mut parent_hints = Vec::with_capacity(assigned.len());
        for ak in assigned {
            if ak.is_single_leaf_root {
                parent_hints.push(None);
                continue;
            }
            let total_leaves = leaf_plan
                .trees
                .get(ak.tree_id as usize)
                .ok_or_else(corrupt)?
                .total_leaves;
            if total_leaves <= max_internal {
                parent_hints.push(Some(PartitionKey::ROOT));
                continue;
            }
            let parents = match deep_parents.entry(ak.tree_id) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(self.store.read_leaf_parents(ak.tree_id, total_leaves)?)
                }
            };
            // Leaf Partition Keys start at 2, directly after the root.
            let slot = usize::try_from(ak.partition_key.get().checked_sub(2).ok_or_else(corrupt)?)
                .map_err(|_| corrupt())?;
            let raw_parent = *parents.get(slot).ok_or_else(corrupt)?;
            parent_hints.push(Some(PartitionKey::new(raw_parent).map_err(|_| corrupt())?));
        }
        Ok(parent_hints)
    }

    /// Stage 32: Emits `[0x04 Leaf Partitions]` and reclaims final shard state.
    async fn run_emit_leaves(
        self: &Arc<Self>,
        leaf_plan: &Arc<LeafPlan>,
    ) -> Result<Vec<UnitOutput>> {
        let (ctx, lp) = (Arc::clone(self), Arc::clone(leaf_plan));
        let done = self
            .drive_emit_stage(self.plan.total_shards, self.emit_conc, move |s, sender| {
                let (ctx_u, lp_u) = (Arc::clone(&ctx), Arc::clone(&lp));
                async move {
                    let ctx_enc = Arc::clone(&ctx_u);
                    ctx_u
                        .env
                        .spawn_cpu(move |ctrl| {
                            let check = || crate::runtime::check_control(ctrl);
                            let shard_state =
                                ctx_enc.store.take_shard_state(s, &ctx_enc.env.manifest)?;
                            let assigned = lp_u.assigned.get(s as usize).ok_or_else(corrupt)?;
                            if shard_state.leaves.len() != assigned.len() {
                                return Err(corrupt());
                            }
                            if shard_state.leaves.is_empty() {
                                return Ok(UnitOutput::default());
                            }
                            let parent_hints = ctx_enc.leaf_parent_hints(&lp_u, assigned)?;
                            let enc = encode_leaf_shard(
                                &ctx_enc.env.manifest,
                                &shard_state,
                                assigned,
                                &parent_hints,
                                ctx_enc.hard_limits,
                                &check,
                            )?;
                            let kv_count = enc.kvs.len() as u64;
                            let _ = sender.send_kvs_blocking(enc.kvs)?;
                            Ok(UnitOutput {
                                records: enc.records,
                                kv_count,
                                aux_count: 0,
                                aux_lthash: enc.membership_lthash,
                                aux2_lthash: enc.edge_def_lthash,
                            })
                        })
                        .await
                }
            })
            .await?;

        let max_internal = u64::from(self.env.manifest.config().max_internal_partition_entries());
        self.reclaim(ReclaimStage::FinalShards(
            Arc::clone(leaf_plan),
            max_internal,
        ))
        .await?;
        Ok(done)
    }
}

/// Checks the stage conservation equations and returns the sealed inventory:
/// Records emission's location membership equals Leaves emission's entry membership, and
/// every non-root partition's centroid edge (`aux2` of Leaves plus `aux` of Trees) equals
/// the Child Entries referencing it (`aux2` of Trees).
fn verify_and_summarize_emissions(
    leaf_plan: &LeafPlan,
    rec_emit_done: &[UnitOutput],
    tree_emit_done: &[UnitOutput],
    leaf_emit_done: &[UnitOutput],
) -> Result<SealedSummary> {
    let sum_outputs = |list: &[UnitOutput]| -> UnitOutput {
        let mut acc = UnitOutput::default();
        for &u in list {
            acc.accumulate(u);
        }
        acc
    };
    let (rec, tree, leaf) = (
        sum_outputs(rec_emit_done),
        sum_outputs(tree_emit_done),
        sum_outputs(leaf_emit_done),
    );
    let mut edge_def_lt = leaf.aux2_lthash;
    edge_def_lt.add_assign(tree.aux_lthash);
    if rec.records != leaf_plan.scatter_records
        || leaf.records != leaf_plan.scatter_records
        || leaf.aux_lthash != rec.aux_lthash
        || edge_def_lt != tree.aux2_lthash
        || tree.records != leaf_plan.trees.len() as u64
    {
        return Err(corrupt());
    }
    let total_entries = rec
        .kv_count
        .checked_add(tree.kv_count)
        .and_then(|n| n.checked_add(leaf.kv_count))
        .ok_or_else(corrupt)?;
    let leaf_partitions: u64 = leaf_plan.trees.iter().map(|t| t.total_leaves).sum();
    Ok(SealedSummary {
        records: leaf_plan.scatter_records,
        trees: tree.records,
        partitions: leaf_partitions + tree.aux_count,
        entries: total_entries,
    })
}

/// Opens and verifies the immutable `InputSnapshot` and builds its deterministic `ShardPlan`.
async fn open_snapshot_and_plan<B: Backend>(
    bulk: &BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
) -> Result<(InputSnapshot, ShardPlan)> {
    let desc = descriptor.clone();
    let manifest = index.clone();
    let effective_mem = options.memory_bytes;
    let plan_parallelism = options.parallelism.max(1);
    bulk.compute(move |control| {
        let check = || crate::runtime::check_control(control);
        let snap = InputSnapshot::open(
            desc.source(),
            manifest.config().clone(),
            desc.input().clone(),
        )?;
        let plan = ShardPlan::build(
            &snap,
            &manifest,
            desc.options().sample_items,
            effective_mem,
            plan_parallelism,
            &check,
        )?;
        Ok((snap, plan))
    })
    .await
}

/// Executes the sharded Bulk Build pipeline over [`MemoryStore`] or [`DiskStore`].
///
/// `work_dir` is the attempt's process-private spill directory, or `None` for a resident build.
pub(crate) async fn run_pipeline<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
    work_dir: Option<PathBuf>,
    fence: WriteFence,
) -> Result<BulkBuildReport> {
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

    // A new epoch rewrites everything, so clear serving data an earlier epoch may have left.
    if fence.epoch > 1 {
        clear_stale_serving_data(bulk, index, fence, budget).await?;
    }

    // 1. Open InputSnapshot and build the deterministic `ShardPlan`.
    let plan_start = Instant::now();
    let (snapshot, plan) = open_snapshot_and_plan(bulk, index, descriptor, options).await?;
    report.plan = plan_start.elapsed();

    if snapshot.manifest().items() == 0 {
        seal_loaded(bulk, index, fence, SealedSummary::default()).await?;
        return Ok(report);
    }

    let parallelism = options.parallelism.max(1);
    let writer_lanes = parallelism.clamp(1, MAX_WRITER_LANES);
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
    let spill = work_dir.map(|dir| (dir, Arc::clone(&quota)));
    let ctx = PipelineContext::new(env, snapshot, plan, spill, descriptor, options)?;

    // 2. Stage 1: Scatter input segments into Coarse Shards and Record-ID buckets.
    let ingest_start = Instant::now();
    let scatter_records = ctx.run_scatter_stage().await?;
    report.ingest = ingest_start.elapsed();

    // 3. Stage 3: Sharded Leaf Construction + Intra-Shard Flat Lloyd.
    let construct_start = Instant::now();
    ctx.run_leaves_stage().await?;
    report.construct = construct_start.elapsed();

    // 4. Derive deterministic leaf PartitionKeys (refinement ran inline in Stage 3).
    let leaf_plan = ctx.compute_leaf_plan(scatter_records).await?;

    // 5. Emit serving KVs: Records `[0x01]` -> Trees `[0x03/0x04]` -> Leaves `[0x04]`.
    let emit_start = Instant::now();
    let rec_emit_done = ctx.run_emit_records(&leaf_plan).await?;
    let tree_emit_done = ctx.run_emit_trees(&leaf_plan).await?;
    let leaf_emit_done = ctx.run_emit_leaves(&leaf_plan).await?;
    report.emit = emit_start.elapsed();

    // 6. Verify the homomorphic conservation equations across all stages and seal `Loaded`.
    let summary = verify_and_summarize_emissions(
        &leaf_plan,
        &rec_emit_done,
        &tree_emit_done,
        &leaf_emit_done,
    )?;
    finalize_and_seal_loaded(bulk, index, fence, summary, &mut report).await?;
    report.scratch_written_bytes = quota.written();
    report.peak_scratch_bytes = quota.peak();
    Ok(report)
}

fn compute_non_empty_runs_by_shard(
    store: &StageStore,
    scatter_units: u32,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    plan: &ShardPlan,
    memory_budget_bytes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<RemappedSources> {
    let coarse_shards = plan.total_shards;
    // Keep buffered `(run, orig_shard)` pairs plus the transposed `by_dst` matrix
    // strictly within `memory_bytes / 4` so each `vec-*` index table is read once.
    let pair_budget_bytes = (memory_budget_bytes / 4).max(64 * 1024);
    let max_pairs = pair_budget_bytes / (2 * std::mem::size_of::<(u32, u32)>());
    let mut totals = vec![0_u64; coarse_shards as usize];
    let mut non_empty_pairs: Option<Vec<(u32, u32)>> = Some(Vec::new());
    for run in 0..scatter_units {
        if run.is_multiple_of(64) {
            check()?;
        }
        let c = store.read_scatter_counts(run, coarse_shards as usize)?;
        for (orig, v) in c.into_iter().enumerate() {
            if v > 0 {
                totals[orig] = totals[orig].checked_add(v).ok_or_else(corrupt)?;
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
    let remap = compute_shard_remap(
        kernel,
        plan,
        &totals,
        u64::from(manifest.config().min_leaf_partition_entries()),
        u64::from(manifest.config().max_leaf_partition_entries()),
    );

    let Some(pairs) = non_empty_pairs else {
        let mut src_shards_by_dst: Vec<Vec<u32>> = vec![Vec::new(); coarse_shards as usize];
        for (orig, &dst) in remap.iter().enumerate() {
            if totals[orig] > 0 {
                src_shards_by_dst[dst as usize].push(orig as u32);
            }
        }
        return Ok(RemappedSources::OnDemand {
            scatter_units,
            src_shards_by_dst,
        });
    };

    let mut dst_counts = vec![0_usize; coarse_shards as usize];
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
async fn drive_local_stage<F, Fut>(
    control: &OperationOptions,
    unit_count: u32,
    concurrency: usize,
    work: F,
) -> Result<Vec<UnitOutput>>
where
    F: Fn(u32) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<UnitOutput>> + Send + 'static,
{
    let work = Arc::new(work);
    let next_unit = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let mut tasks = tokio::task::JoinSet::<Result<Vec<(u32, UnitOutput)>>>::new();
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
            Bytes::from_static(b"a"),
            Bytes::new(),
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
            id_bounds: vec![Bytes::from_static(b"m")],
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
        dstore
            .reclaim(&ReclaimStage::ScatterVecs(2), &plan)
            .unwrap();
        assert!(!vec0.exists());
        assert_eq!(quota.written(), quota.peak());
        assert_eq!(
            dstore.indexed.read_slice(&vec0, 0).unwrap_err().kind(),
            ErrorKind::Backend
        );
        fs::create_dir(&vec0).unwrap();
        assert_eq!(
            dstore
                .reclaim(&ReclaimStage::ScatterVecs(1), &plan)
                .unwrap_err()
                .kind(),
            ErrorKind::Backend
        );
    }

    #[test]
    fn plan_scatter_layout_fits_spill_memory() {
        let mib = 1024 * 1024;
        for (segs, mem, par) in [
            (100_000, 512 * mib, 8),
            (100_000, 128 * mib, 8),
            (4, 128 * mib, 8),
            (5_000, 512 * mib, 8),
            (0, 512 * mib, 8),
        ] {
            let got = plan_scatter_layout(segs, 768, mem, par, BuildMode::Spill).unwrap();
            assert!(got.0 >= 1 && got.1 >= 1);
            assert!(got.0 * got.1 * (16_384 * (768 * 4 + 256)) <= mem || got.2 == 0);
        }
    }
}
