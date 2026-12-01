//! Unified sharded Bulk Build pipeline across resident memory, bounded disk spill,
//! and multi-worker collaborative `BuildUnit` execution.
//!
//! One stage graph (`Plan -> Scatter -> Dedup -> Leaves -> [Halo Refine] -> Emit`)
//! executes via [`PipelineContext`] over a split [`StageStore`]: [`MemoryStore`] keeps resident per-slot structures and `Arc<ShardState>` in
//! process memory (`0 B` scratch disk I/O, zero codec round-trips, zero whole-shard
//! cloning), while [`DiskStore`] persists checksummed files under `ScratchQuota`
//! and coordinates collaborative `BuildUnit` leases with deterministic single-owner
//! post-barrier reclamation when `distributed_workers > 1`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use tokio::sync::Semaphore;

use crate::api::{
    BulkBuildReport, BulkWorkerOptions, Error, ErrorKind, OperationOptions, PartitionKey, Result,
};
use crate::bulk::files::io_error;
use crate::bulk::graphs::GraphMemoryBudget;
use crate::bulk::plan::MAX_TOTAL_SHARDS;
use crate::bulk::sharded::{
    DonorRow, INDEX_ENTRY_BYTES, IdFrameEntry, LeafPlan, MoveProposal, ScratchQuota, SegmentIngest,
    ShardRows, ShardState, apply_moves_to_shard, arbitrate_tree_proposals,
    assign_leaf_partition_keys, build_shard_leaves, compute_shard_remap, decode_id_refs,
    decode_id_slice, decode_locations_slice, decode_outbound_slice, decode_proposals,
    decode_shard_centers, decode_shard_slice, decode_shard_state, encode_id_buckets,
    encode_id_refs, encode_leaf_shard, encode_outbound_slices, encode_proposals,
    encode_record_group_bucket, encode_shard_slices, encode_shard_state, encode_upper_tree_nodes,
    halo_needed_bytes, ingest_segment_range, parallel_chunks, plan_upper_tree,
    read_checksummed_bytes, read_indexed_counts, read_indexed_slice, refine_single_light_shard,
    refinement_per_leaf_bytes, score_halo_shard, verify_id_bucket, write_checksummed_bytes,
    write_indexed_slices,
};
use crate::bulk::{InputSnapshot, LtHash, ShardPlan};
use crate::maintenance::routing::kernel_for;
use crate::observe::labels::Operation;
use crate::storage::backend::{AdmissionBudget, Backend, HardLimits, ScanLimits};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    BuildDescriptor, BuildUnit, IndexManifest, PartitionCentroid, PersistentValue,
};
use crate::storage::{LogicalRange, WriteLogicalTxn};

use super::{
    BulkContext, CpuAdmission, MAX_WRITER_LANES, RetryPolicy, SealedSummary, StageFence, UnitLease,
    WriteFence, check_txn_fence, clear_stale_serving_data, commit_raw_prepared, corrupt,
    effective_budget, expiry, finalize_and_seal_loaded, mark_loading_phase, non_zero_token, now_ms,
    open_fenced_read, retry_raw_write, retry_read, seal_loaded,
};

const STAGE_SCATTER: u8 = 1;
const STAGE_DEDUP: u8 = 2;
const STAGE_LEAVES: u8 = 3;
const STAGE_REFINE_BASE: u8 = 10; // 10 + 3*r = Propose, 11 + 3*r = Extract, 12 + 3*r = Apply
const STAGE_EMIT_RECORDS: u8 = 30;
const STAGE_EMIT_TREES: u8 = 31;
const STAGE_EMIT_LEAVES: u8 = 32;

type UpperTreeBucket = (TreeKey, u64, Vec<(PartitionKey, PartitionCentroid)>);
type RecordLocationEntry = (Bytes, TreeKey, PartitionKey);

/// Thread-safe lazy single initialization supporting fallible initializers on stable Rust.
struct LazyOnce<T> {
    slot: Mutex<Option<Arc<T>>>,
}

impl<T> LazyOnce<T> {
    fn new() -> Self {
        Self {
            slot: Mutex::new(None),
        }
    }

    fn get_or_try_init(&self, init: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        let mut guard = lock_mutex(&self.slot);
        if let Some(existing) = guard.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let value = Arc::new(init()?);
        *guard = Some(Arc::clone(&value));
        Ok(value)
    }

    fn clear(&self) {
        *lock_mutex(&self.slot) = None;
    }
}

/// Memory-bounded mapping from each destination Coarse Shard to the scatter runs
/// and remapped source shards that feed it during `STAGE_LEAVES`.
enum RemappedSources {
    /// Precomputed compact `(run, orig_shard)` pairs per destination shard when
    /// the sparse matrix fits within `memory_bytes / 4`.
    Indexed(Vec<Vec<(u32, u32)>>),
    /// Strictly $O(\text{coarse\_shards})$ fallback (`<= 256 KiB` at 65,536 shards)
    /// when `scatter_units` is large enough that precomputing all pairs would
    /// exceed `memory_bytes / 4`.
    OnDemand {
        scatter_units: u32,
        src_shards_by_dst: Vec<Vec<u32>>,
    },
}

fn shard_final_round(shard: u32, final_round: u8, plan: &ShardPlan) -> u8 {
    if shard < plan.light_shard_start {
        final_round
    } else {
        0
    }
}

fn lock_mutex<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn clear_vec_slots<T>(slots: &[Mutex<Vec<T>>]) {
    for slot in slots {
        lock_mutex(slot).clear();
    }
}

fn clear_opt_slots<T>(slots: &[Mutex<Option<T>>]) {
    for slot in slots {
        *lock_mutex(slot) = None;
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct UnitOutput {
    pub records: u64,
    pub kv_count: u64,
    pub aux_count: u64,
    pub kv_lthash: LtHash,
    pub aux_lthash: LtHash,
    pub aux2_lthash: LtHash,
}

impl UnitOutput {
    fn accumulate(&mut self, other: Self) {
        self.records += other.records;
        self.kv_count += other.kv_count;
        self.aux_count += other.aux_count;
        self.kv_lthash.add_assign(other.kv_lthash);
        self.aux_lthash.add_assign(other.aux_lthash);
        self.aux2_lthash.add_assign(other.aux2_lthash);
    }

    fn into_completed(self, epoch: u64, owner: [u8; 32], expires_ms: u64) -> BuildUnit {
        BuildUnit::Complete {
            epoch,
            owner,
            expires_ms,
            records: self.records,
            kv_count: self.kv_count,
            aux_count: self.aux_count,
            kv_lthash: self.kv_lthash,
            aux_lthash: self.aux_lthash,
            aux2_lthash: self.aux2_lthash,
        }
    }

    fn from_completed(unit: &BuildUnit) -> Option<Self> {
        match *unit {
            BuildUnit::Complete {
                records,
                kv_count,
                aux_count,
                kv_lthash,
                aux_lthash,
                aux2_lthash,
                ..
            } => Some(Self {
                records,
                kv_count,
                aux_count,
                kv_lthash,
                aux_lthash,
                aux2_lthash,
            }),
            BuildUnit::Leased { .. } => None,
        }
    }
}

/// Completed stage outputs plus deterministic single-owner scratch-reclamation ownership.
struct StageOutcome {
    outputs: Vec<UnitOutput>,
    /// True for single-worker runs or the single collaborative worker whose task
    /// atomically completed `unit == 0`.
    owns_reclaim: bool,
}

pub(crate) struct StageEnv<B: Backend> {
    pub backend: Arc<B>,
    pub control: OperationOptions,
    pub distributed_workers: usize,
    pub writer_lanes: usize,
    pub commit_sem: Arc<Semaphore>,
    pub admission: CpuAdmission<B>,
    pub manifest: IndexManifest,
    pub fence: StageFence,
    pub unit_lease: Duration,
    pub budget: AdmissionBudget,
    pub retry: RetryPolicy,
}

impl<B: Backend> Clone for StageEnv<B> {
    fn clone(&self) -> Self {
        Self {
            backend: Arc::clone(&self.backend),
            control: self.control.clone(),
            distributed_workers: self.distributed_workers,
            writer_lanes: self.writer_lanes,
            commit_sem: Arc::clone(&self.commit_sem),
            admission: self.admission.clone(),
            manifest: self.manifest.clone(),
            fence: self.fence,
            unit_lease: self.unit_lease,
            budget: self.budget,
            retry: self.retry,
        }
    }
}

impl<B: Backend> StageEnv<B> {
    const fn persists_single_worker(&self) -> bool {
        matches!(self.fence, StageFence::Validate { .. })
    }

    const fn persists_units(&self) -> bool {
        self.distributed_workers > 1 || self.persists_single_worker()
    }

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

    async fn begin_fenced_txn(
        &self,
        ukey: Option<LogicalKey>,
        extra_warm: impl IntoIterator<Item = LogicalKey>,
    ) -> Result<WriteLogicalTxn<'_, B::WriteTxn<'_>>> {
        let id = self.manifest.logical_index_id();
        let mut txn = WriteLogicalTxn::bootstrap(
            self.backend.begin_write().await?,
            self.backend.hard_limits(),
            self.budget,
        );
        let mut warm = self.fence.warm_keys(id, ukey);
        warm.extend(extra_warm);
        txn.warm_for_update(warm).await?;
        check_txn_fence(&mut txn, &self.manifest, self.fence).await?;
        Ok(txn)
    }

    async fn commit_chunk(
        &self,
        lease: Option<&UnitLease>,
        chunk: Vec<(Bytes, Bytes)>,
    ) -> Result<()> {
        let StageFence::Write(wf) = self.fence else {
            return Err(corrupt());
        };
        let _permit = self
            .commit_sem
            .acquire()
            .await
            .map_err(|_| Error::new(ErrorKind::Other))?;
        let id = self.manifest.logical_index_id();
        let chunk_ref = &chunk;
        retry_raw_write(
            &self.control,
            Operation::RunBulkBuild,
            self.retry,
            || async {
                let _lease_guard = match lease {
                    Some(l) => Some(l.lock.read().await),
                    None => None,
                };
                let prepared = async {
                    let mut txn = WriteLogicalTxn::for_index(
                        self.backend.begin_write().await?,
                        &self.manifest,
                        self.backend.hard_limits(),
                        self.budget,
                    );
                    let ukey = lease.map(|l| LogicalKey::BuildUnit {
                        index: id,
                        stage: l.stage,
                        unit: l.unit,
                    });
                    txn.warm_for_update(self.fence.warm_keys(id, ukey.clone()))
                        .await?;
                    check_txn_fence(&mut txn, &self.manifest, StageFence::Write(wf)).await?;
                    if let (Some(l), Some(ukey)) = (lease, ukey) {
                        match txn.get_for_update(ukey).await? {
                            Some(PersistentValue::BuildUnit(u))
                                if u.is_leased_by(wf.epoch, l.owner) => {}
                            _ => return Err(Error::new(ErrorKind::BulkBuildSuperseded)),
                        }
                    }
                    txn.apply_sorted_blind_puts(chunk_ref.to_vec()).await?;
                    Ok((Some(txn), ()))
                }
                .await;
                commit_raw_prepared(prepared).await
            },
        )
        .await
    }

    async fn commit_unit_kvs(
        &self,
        lease: Option<&UnitLease>,
        kvs: Vec<(Bytes, Bytes)>,
    ) -> Result<()> {
        if kvs.is_empty() {
            return Ok(());
        }
        let chunks = super::split_into_chunks(kvs, self.budget)?;
        let fanout = self
            .writer_lanes
            .clamp(1, MAX_WRITER_LANES)
            .min(chunks.len());
        if fanout <= 1 {
            for chunk in chunks {
                self.commit_chunk(lease, chunk).await?;
            }
            return Ok(());
        }

        let queue = Arc::new(Mutex::new(chunks.into_iter()));
        let mut workers = tokio::task::JoinSet::<Result<()>>::new();
        for _ in 0..fanout {
            let q = Arc::clone(&queue);
            let env_c = self.clone();
            let lease_c = lease.cloned();
            workers.spawn(async move {
                loop {
                    crate::runtime::check_control(&env_c.control)?;
                    let Some(chunk) = lock_mutex(&q).next() else {
                        return Ok(());
                    };
                    env_c.commit_chunk(lease_c.as_ref(), chunk).await?;
                }
            });
        }
        while let Some(res) = workers.join_next().await {
            res.map_err(|e| Error::with_source(ErrorKind::Other, e))??;
        }
        Ok(())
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
    /// Splits `kvs` by value into budget-bounded chunks and enqueues them asynchronously.
    ///
    /// Returns `Ok(false)` once a consumer lane has already failed so the producer can stop
    /// early and let [`ChunkCommitPipeline::finish`] return the underlying backend error.
    async fn send_kvs(&self, kvs: Vec<(Bytes, Bytes)>) -> Result<bool> {
        if kvs.is_empty() {
            return Ok(!self.failed.load(Ordering::Acquire));
        }
        let chunks = super::split_into_chunks(kvs, self.budget)?;
        for chunk in chunks {
            if self.failed.load(Ordering::Acquire) {
                return Ok(false);
            }
            if self.tx.send(chunk).await.is_err() {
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
    fn new<B: Backend>(env: &StageEnv<B>, lease: Option<UnitLease>) -> Self {
        let lanes = env.writer_lanes.clamp(1, MAX_WRITER_LANES);
        let capacity = lanes.saturating_mul(2).max(2);
        let (tx, rx) = tokio::sync::mpsc::channel::<Vec<(Bytes, Bytes)>>(capacity);
        let rx = Arc::new(tokio::sync::Mutex::new(rx));
        let failed = Arc::new(AtomicBool::new(false));
        let mut workers = tokio::task::JoinSet::<Result<()>>::new();
        for _ in 0..lanes {
            let rx_c = Arc::clone(&rx);
            let env_c = env.clone();
            let lease_c = lease.clone();
            let failed_c = Arc::clone(&failed);
            workers.spawn(async move {
                loop {
                    if failed_c.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    if let Err(e) = crate::runtime::check_control(&env_c.control) {
                        failed_c.store(true, Ordering::Release);
                        rx_c.lock().await.close();
                        return Err(e);
                    }
                    let chunk = {
                        let mut guard = rx_c.lock().await;
                        guard.recv().await
                    };
                    let Some(chunk) = chunk else {
                        return Ok(());
                    };
                    if let Err(e) = env_c.commit_chunk(lease_c.as_ref(), chunk).await {
                        failed_c.store(true, Ordering::Release);
                        rx_c.lock().await.close();
                        return Err(e);
                    }
                }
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
        self.sender
            .as_ref()
            .expect("ChunkCommitPipeline sender used before finish")
            .clone()
    }

    /// Closes the channel and awaits every commit lane, surfacing the first backend error.
    async fn finish(mut self) -> Result<()> {
        self.sender.take();
        let mut first_err: Option<Error> = None;
        while let Some(res) = self.workers.join_next().await {
            match res.map_err(|e| Error::with_source(ErrorKind::Other, e)) {
                Ok(Ok(())) => {}
                Ok(Err(e)) | Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

// ============================================================================
// Split Intermediate Stage Storage: Resident `MemoryStore` & Checksummed `DiskStore`
// ============================================================================

/// Identifies which stage's consumed intermediate data should be reclaimed after its barrier.
enum ReclaimStage {
    ScatterIds {
        scatter_units: u32,
    },
    ScatterVecs {
        scatter_units: u32,
    },
    RoundProposals {
        round: u8,
        heavy_shards: u32,
    },
    Round {
        round: u8,
        heavy_shards: u32,
    },
    EmitRecords {
        id_buckets: u32,
        leaf_plan: Arc<LeafPlan>,
    },
    FinalShards {
        leaf_plan: Arc<LeafPlan>,
    },
}

/// Resident per-slot intermediate storage for zero-disk single-worker builds.
///
/// Uses fixed per-slot mutexes and `Arc<ShardState>` so concurrent local stages
/// avoid global lock contention and whole-shard deep copies without emulating
/// disk scratch layouts.
struct MemoryStore {
    scatter_ids: Vec<Mutex<Vec<Vec<IdFrameEntry>>>>,
    scatter_shards: Vec<Mutex<Vec<ShardRows>>>,
    id_refs: Vec<Mutex<Option<Vec<IdFrameEntry>>>>,
    /// Round `0` stores all `coarse_shards`; rounds `1..=refinement_rounds` store `heavy_shards`.
    round_shards: Vec<Vec<Mutex<Option<Arc<ShardState>>>>>,
    /// Per-shard move proposals for the currently active refinement round.
    proposals: Vec<Mutex<Option<Vec<MoveProposal>>>>,
    /// Per-donor outbound cross-shard rows for the currently active refinement round.
    outbound: Vec<Mutex<Option<Vec<Vec<DonorRow>>>>>,
    /// Lazily materialized per-ID-bucket locations for `STAGE_EMIT_RECORDS`.
    locs_by_bucket: LazyOnce<Vec<Mutex<Option<Vec<RecordLocationEntry>>>>>,
}

impl MemoryStore {
    fn new(
        scatter_units: u32,
        id_buckets: u32,
        coarse_shards: u32,
        heavy_shards: u32,
        refinement_rounds: u8,
    ) -> Self {
        let mut round_shards = Vec::with_capacity(usize::from(refinement_rounds) + 1);
        round_shards.push(
            (0..coarse_shards as usize)
                .map(|_| Mutex::new(None))
                .collect(),
        );
        for _ in 0..refinement_rounds {
            round_shards.push(
                (0..heavy_shards as usize)
                    .map(|_| Mutex::new(None))
                    .collect(),
            );
        }
        Self {
            scatter_ids: (0..scatter_units as usize)
                .map(|_| Mutex::new(Vec::new()))
                .collect(),
            scatter_shards: (0..scatter_units as usize)
                .map(|_| Mutex::new(Vec::new()))
                .collect(),
            id_refs: (0..id_buckets as usize).map(|_| Mutex::new(None)).collect(),
            round_shards,
            proposals: (0..heavy_shards as usize)
                .map(|_| Mutex::new(None))
                .collect(),
            outbound: (0..heavy_shards as usize)
                .map(|_| Mutex::new(None))
                .collect(),
            locs_by_bucket: LazyOnce::new(),
        }
    }

    fn shard_slot(&self, round: u8, s: u32) -> Result<&Mutex<Option<Arc<ShardState>>>> {
        self.round_shards
            .get(usize::from(round))
            .and_then(|r| r.get(s as usize))
            .ok_or_else(corrupt)
    }

    fn read_arc_shard(&self, round: u8, s: u32) -> Result<Arc<ShardState>> {
        lock_mutex(self.shard_slot(round, s)?)
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(corrupt)
    }

    fn build_locations_by_bucket(
        &self,
        leaf_plan: &LeafPlan,
        plan: &ShardPlan,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<Mutex<Option<Vec<RecordLocationEntry>>>>> {
        let mut by_bucket: Vec<Vec<RecordLocationEntry>> =
            vec![Vec::new(); plan.id_bucket_count() as usize];
        for (s, shard_assigned) in leaf_plan.assigned.iter().enumerate() {
            if shard_assigned.is_empty() {
                continue;
            }
            if s.is_multiple_of(64) {
                check()?;
            }
            let r_use = shard_final_round(s as u32, leaf_plan.final_round, plan);
            let state = self.read_arc_shard(r_use, s as u32)?;
            if state.leaves.len() != shard_assigned.len() {
                return Err(corrupt());
            }
            for (leaf, ak) in state.leaves.iter().zip(shard_assigned) {
                let tk = &leaf_plan
                    .trees
                    .get(ak.tree_id as usize)
                    .ok_or_else(corrupt)?
                    .tree_key;
                for &row_idx in &leaf.members {
                    let id = &state.rows.rows.get(row_idx).ok_or_else(corrupt)?.id;
                    let b = plan.id_bucket(id) as usize;
                    by_bucket.get_mut(b).ok_or_else(corrupt)?.push((
                        id.clone(),
                        tk.clone(),
                        ak.partition_key,
                    ));
                }
            }
        }
        Ok(by_bucket.into_iter().map(|v| Mutex::new(Some(v))).collect())
    }

    fn reclaim(&self, stage: &ReclaimStage) {
        match stage {
            ReclaimStage::ScatterIds { .. } => clear_vec_slots(&self.scatter_ids),
            ReclaimStage::ScatterVecs { .. } => clear_vec_slots(&self.scatter_shards),
            ReclaimStage::RoundProposals { .. } => clear_opt_slots(&self.proposals),
            ReclaimStage::Round { round, .. } => {
                if let Some(slots) = self.round_shards.get(usize::from(*round)) {
                    clear_opt_slots(slots);
                }
                clear_opt_slots(&self.proposals);
                clear_opt_slots(&self.outbound);
            }
            ReclaimStage::EmitRecords { .. } => {
                clear_opt_slots(&self.id_refs);
                self.locs_by_bucket.clear();
            }
            ReclaimStage::FinalShards { .. } => {
                for round in &self.round_shards {
                    clear_opt_slots(round);
                }
            }
        }
    }
}

/// Checksummed, quota-tracked disk scratch storage for bounded-RAM and collaborative builds.
struct DiskStore {
    epoch: u64,
    dir: PathBuf,
    quota: Arc<ScratchQuota>,
}

impl DiskStore {
    fn ids_key(&self, run: u32) -> String {
        format!("ids-e{}-{run:06}.bin", self.epoch)
    }

    fn vec_key(&self, run: u32) -> String {
        format!("vec-e{}-{run:06}.bin", self.epoch)
    }

    fn idref_key(&self, bucket: u32) -> String {
        format!("idref-e{}-{bucket:06}.bin", self.epoch)
    }

    fn prop_key(&self, round: u8, shard: u32) -> String {
        format!("prop-e{}-r{round}-{shard:06}.bin", self.epoch)
    }

    fn out_key(&self, round: u8, shard: u32) -> String {
        format!("out-e{}-r{round}-{shard:06}.bin", self.epoch)
    }

    fn shard_keys(&self, round: u8, s: u32) -> (String, String, String) {
        let ep = self.epoch;
        (
            format!("shard-e{ep}-r{round}-{s:06}.bin"),
            format!("centers-e{ep}-r{round}-{s:06}.bin"),
            format!("loc-e{ep}-r{round}-{s:06}.bin"),
        )
    }

    fn indexed_file_bytes(slices: &[Vec<u8>]) -> u64 {
        4_u64
            .saturating_add((slices.len() as u64).saturating_mul(INDEX_ENTRY_BYTES))
            .saturating_add(slices.iter().map(|s| s.len() as u64).sum::<u64>())
    }

    fn load_shard_state(&self, round: u8, s: u32, manifest: &IndexManifest) -> Result<ShardState> {
        let (s_key, c_key, _) = self.shard_keys(round, s);
        let centers_raw = read_checksummed_bytes(&self.dir.join(c_key))?;
        let s_path = self.dir.join(s_key);
        let shard_raw = if s_path.exists() {
            Some(read_checksummed_bytes(&s_path)?)
        } else {
            None
        };
        decode_shard_state(&centers_raw, shard_raw.as_deref(), manifest)
    }

    fn reclaim_keys(
        &self,
        stage: &ReclaimStage,
        plan: &ShardPlan,
        collaborative: bool,
    ) -> Vec<String> {
        match stage {
            ReclaimStage::ScatterIds { scatter_units } => {
                (0..*scatter_units).map(|run| self.ids_key(run)).collect()
            }
            ReclaimStage::ScatterVecs { scatter_units } => {
                (0..*scatter_units).map(|run| self.vec_key(run)).collect()
            }
            ReclaimStage::RoundProposals {
                round,
                heavy_shards,
            } => {
                // Keep small proposal files until `cleanup` in collaborative mode so
                // trailing peers running `arbitrate_round` never race reclamation.
                if collaborative {
                    Vec::new()
                } else {
                    (0..*heavy_shards)
                        .map(|s| self.prop_key(*round, s))
                        .collect()
                }
            }
            ReclaimStage::Round {
                round,
                heavy_shards,
            } => {
                let mut keys = Vec::with_capacity((*heavy_shards as usize) * 5);
                for s in 0..*heavy_shards {
                    let (sk, ck, lk) = self.shard_keys(*round, s);
                    keys.extend([sk, lk, self.out_key(*round, s)]);
                    // Preserve small `centers-*` and `prop-*` in collaborative mode so
                    // peers in `arbitrate_round` or `compute_leaf_plan` stay race-free.
                    if !collaborative {
                        keys.extend([ck, self.prop_key(*round, s)]);
                    }
                }
                keys
            }
            ReclaimStage::EmitRecords {
                id_buckets,
                leaf_plan,
            } => {
                let mut keys = Vec::with_capacity(*id_buckets as usize + leaf_plan.assigned.len());
                for b in 0..*id_buckets {
                    keys.push(self.idref_key(b));
                }
                for (s, assigned) in leaf_plan.assigned.iter().enumerate() {
                    if !assigned.is_empty() {
                        let r_use = shard_final_round(s as u32, leaf_plan.final_round, plan);
                        keys.push(self.shard_keys(r_use, s as u32).2);
                    }
                }
                keys
            }
            ReclaimStage::FinalShards { leaf_plan } => {
                let mut keys = Vec::with_capacity((plan.total_shards as usize) * 2);
                for s in 0..plan.total_shards {
                    let r_use = shard_final_round(s, leaf_plan.final_round, plan);
                    let (sk, ck, _) = self.shard_keys(r_use, s);
                    keys.push(sk);
                    if !collaborative {
                        keys.push(ck);
                    }
                }
                keys
            }
        }
    }

    fn reclaim(
        &self,
        stage: &ReclaimStage,
        plan: &ShardPlan,
        collaborative: bool,
        owns_reclaim: bool,
    ) -> Result<()> {
        let keys = self.reclaim_keys(stage, plan, collaborative);
        if keys.is_empty() {
            return Ok(());
        }
        if !owns_reclaim {
            for name in keys {
                self.quota.release_path(&self.dir.join(name));
            }
            return Ok(());
        }
        remove_scratch_files(&self.dir, &self.quota, &keys)
    }
}

/// Split intermediate stage store dispatching cleanly between [`MemoryStore`] and [`DiskStore`].
enum StageStore {
    Memory(MemoryStore),
    Disk(DiskStore),
}

impl StageStore {
    const fn is_memory(&self) -> bool {
        matches!(self, Self::Memory(_))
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
                *lock_mutex(m.scatter_ids.get(run as usize).ok_or_else(corrupt)?) =
                    seg.ids_by_bucket;
                *lock_mutex(m.scatter_shards.get(run as usize).ok_or_else(corrupt)?) =
                    seg.rows_by_shard;
                Ok(())
            }
            Self::Disk(d) => {
                let ids_slices = encode_id_buckets(&seg.ids_by_bucket)?;
                write_indexed_slices(
                    &d.dir.join(d.ids_key(run)),
                    &ids_slices,
                    None,
                    &d.quota,
                    check,
                )?;
                let (vec_slices, row_counts) = encode_shard_slices(manifest, &seg.rows_by_shard)?;
                write_indexed_slices(
                    &d.dir.join(d.vec_key(run)),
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
                let taken = {
                    let mut run_buckets =
                        lock_mutex(m.scatter_ids.get(run as usize).ok_or_else(corrupt)?);
                    std::mem::take(run_buckets.get_mut(bucket).ok_or_else(corrupt)?)
                };
                if out.is_empty() {
                    *out = taken;
                } else {
                    out.extend(taken);
                }
                Ok(())
            }
            Self::Disk(d) => {
                if let Some(raw) =
                    read_indexed_slice(&d.dir.join(d.ids_key(run)), bucket, MAX_TOTAL_SHARDS)?
                {
                    decode_id_slice(&raw, out)?;
                }
                Ok(())
            }
        }
    }

    fn put_id_refs(
        &self,
        bucket: u32,
        items: Vec<IdFrameEntry>,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        match self {
            Self::Memory(m) => {
                *lock_mutex(m.id_refs.get(bucket as usize).ok_or_else(corrupt)?) = Some(items);
                Ok(())
            }
            Self::Disk(d) => {
                write_checksummed_bytes(
                    &d.dir.join(d.idref_key(bucket)),
                    &encode_id_refs(&items)?,
                    &d.quota,
                    check,
                )?;
                Ok(())
            }
        }
    }

    fn take_id_refs(&self, bucket: u32) -> Result<Vec<IdFrameEntry>> {
        match self {
            Self::Memory(m) => lock_mutex(m.id_refs.get(bucket as usize).ok_or_else(corrupt)?)
                .take()
                .ok_or_else(corrupt),
            Self::Disk(d) => {
                decode_id_refs(&read_checksummed_bytes(&d.dir.join(d.idref_key(bucket)))?)
            }
        }
    }

    fn read_scatter_counts(&self, run: u32, coarse_shards: usize) -> Result<Vec<u64>> {
        match self {
            Self::Memory(m) => {
                let shards = lock_mutex(m.scatter_shards.get(run as usize).ok_or_else(corrupt)?);
                if shards.len() != coarse_shards {
                    return Err(corrupt());
                }
                Ok(shards.iter().map(|s| s.rows.len() as u64).collect())
            }
            Self::Disk(d) => read_indexed_counts(&d.dir.join(d.vec_key(run)), coarse_shards),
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
                    let mut shards =
                        lock_mutex(m.scatter_shards.get(run as usize).ok_or_else(corrupt)?);
                    let slot = shards.get_mut(src_shard).ok_or_else(corrupt)?;
                    let dim = slot.dim;
                    std::mem::replace(slot, ShardRows::new(dim))
                };
                dst.append(taken);
                Ok(())
            }
            Self::Disk(d) => {
                if let Some(raw) =
                    read_indexed_slice(&d.dir.join(d.vec_key(run)), src_shard, MAX_TOTAL_SHARDS)?
                {
                    decode_shard_slice(&raw, manifest, dst)?;
                }
                Ok(())
            }
        }
    }

    fn put_shard_state(
        &self,
        round: u8,
        s: u32,
        manifest: &IndexManifest,
        plan: &ShardPlan,
        state: ShardState,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        match self {
            Self::Memory(m) => {
                *lock_mutex(m.shard_slot(round, s)?) = Some(Arc::new(state));
                Ok(())
            }
            Self::Disk(d) => {
                let (s_key, c_key, loc_key) = d.shard_keys(round, s);
                let s_path = d.dir.join(s_key);
                let c_path = d.dir.join(c_key);
                let loc_path = d.dir.join(loc_key);
                let (centers_buf, rest) = encode_shard_state(manifest, plan, &state, true)?;
                let Some((shard_buf, loc_slices)) = rest else {
                    write_checksummed_bytes(&c_path, &centers_buf, &d.quota, check)?;
                    return Ok(());
                };
                let mut total =
                    (centers_buf.len() as u64 + 8).saturating_add(shard_buf.len() as u64 + 8);
                if let Some(locs) = loc_slices.as_ref() {
                    total = total.saturating_add(DiskStore::indexed_file_bytes(locs));
                    d.quota
                        .ensure_headroom(total, &[&s_path, &c_path, &loc_path])?;
                } else {
                    d.quota.ensure_headroom(total, &[&s_path, &c_path])?;
                }
                write_checksummed_bytes(&s_path, &shard_buf, &d.quota, check)?;
                write_checksummed_bytes(&c_path, &centers_buf, &d.quota, check)?;
                if let Some(locs) = loc_slices {
                    write_indexed_slices(&loc_path, &locs, None, &d.quota, check)?;
                }
                Ok(())
            }
        }
    }

    fn read_shard_centers(
        &self,
        round: u8,
        s: u32,
        manifest: &IndexManifest,
    ) -> Result<Vec<(TreeKey, usize, PartitionCentroid)>> {
        match self {
            Self::Memory(m) => {
                let state = m.read_arc_shard(round, s)?;
                Ok(state
                    .leaves
                    .iter()
                    .map(|l| (l.tree_key.clone(), l.members.len(), l.centroid.clone()))
                    .collect())
            }
            Self::Disk(d) => {
                let (_, c_key, _) = d.shard_keys(round, s);
                decode_shard_centers(&read_checksummed_bytes(&d.dir.join(c_key))?, manifest)
            }
        }
    }

    fn read_shard_state(
        &self,
        round: u8,
        s: u32,
        manifest: &IndexManifest,
    ) -> Result<Arc<ShardState>> {
        match self {
            Self::Memory(m) => m.read_arc_shard(round, s),
            Self::Disk(d) => Ok(Arc::new(d.load_shard_state(round, s, manifest)?)),
        }
    }

    fn take_shard_state(&self, round: u8, s: u32, manifest: &IndexManifest) -> Result<ShardState> {
        match self {
            Self::Memory(m) => {
                let arc = lock_mutex(m.shard_slot(round, s)?)
                    .take()
                    .ok_or_else(corrupt)?;
                Ok(Arc::try_unwrap(arc).unwrap_or_else(|shared| (*shared).clone()))
            }
            Self::Disk(d) => d.load_shard_state(round, s, manifest),
        }
    }

    fn put_outbound_rows(
        &self,
        round: u8,
        donor_shard: u32,
        heavy_shards: u32,
        manifest: &IndexManifest,
        moved_out: &BTreeMap<usize, (u32, u32)>,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        if !moved_out
            .values()
            .any(|&(dst_shard, _)| dst_shard != donor_shard)
        {
            return Ok(());
        }
        let donor = self.read_shard_state(round, donor_shard, manifest)?;
        let Some(slices) = extract_outbound_slices(&donor, donor_shard, heavy_shards, moved_out)?
        else {
            return Ok(());
        };
        match self {
            Self::Memory(m) => {
                *lock_mutex(m.outbound.get(donor_shard as usize).ok_or_else(corrupt)?) =
                    Some(slices);
                Ok(())
            }
            Self::Disk(d) => {
                let (raw_slices, counts) = encode_outbound_slices(manifest, &slices)?;
                write_indexed_slices(
                    &d.dir.join(d.out_key(round, donor_shard)),
                    &raw_slices,
                    Some(&counts),
                    &d.quota,
                    check,
                )?;
                Ok(())
            }
        }
    }

    fn take_outbound_slice(
        &self,
        round: u8,
        donor_shard: u32,
        dst_shard: u32,
        manifest: &IndexManifest,
        out: &mut Vec<DonorRow>,
    ) -> Result<()> {
        match self {
            Self::Memory(m) => {
                let taken = {
                    let mut guard =
                        lock_mutex(m.outbound.get(donor_shard as usize).ok_or_else(corrupt)?);
                    let slices = guard.as_mut().ok_or_else(corrupt)?;
                    std::mem::take(slices.get_mut(dst_shard as usize).ok_or_else(corrupt)?)
                };
                out.extend(taken);
                Ok(())
            }
            Self::Disk(d) => {
                let path = d.dir.join(d.out_key(round, donor_shard));
                if let Some(raw) = read_indexed_slice(&path, dst_shard as usize, MAX_TOTAL_SHARDS)?
                {
                    decode_outbound_slice(&raw, manifest, out)?;
                }
                Ok(())
            }
        }
    }

    fn load_bucket_locations(
        &self,
        bucket: u32,
        leaf_plan: &LeafPlan,
        plan: &ShardPlan,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<RecordLocationEntry>> {
        match self {
            Self::Memory(m) => {
                let buckets = m
                    .locs_by_bucket
                    .get_or_try_init(|| m.build_locations_by_bucket(leaf_plan, plan, check))?;
                lock_mutex(buckets.get(bucket as usize).ok_or_else(corrupt)?)
                    .take()
                    .ok_or_else(corrupt)
            }
            Self::Disk(d) => {
                let mut locs = Vec::new();
                for (s, shard_assigned) in leaf_plan.assigned.iter().enumerate() {
                    if shard_assigned.is_empty() {
                        continue;
                    }
                    if s.is_multiple_of(64) {
                        check()?;
                    }
                    let r_use = shard_final_round(s as u32, leaf_plan.final_round, plan);
                    let (_, _, loc_key) = d.shard_keys(r_use, s as u32);
                    if let Some(raw) =
                        read_indexed_slice(&d.dir.join(loc_key), bucket as usize, MAX_TOTAL_SHARDS)?
                    {
                        decode_locations_slice(&raw, shard_assigned, &leaf_plan.trees, &mut locs)?;
                    }
                }
                Ok(locs)
            }
        }
    }

    fn put_proposals(
        &self,
        round: u8,
        s: u32,
        proposals: Vec<MoveProposal>,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        match self {
            Self::Memory(m) => {
                *lock_mutex(m.proposals.get(s as usize).ok_or_else(corrupt)?) = Some(proposals);
                Ok(())
            }
            Self::Disk(d) => {
                write_checksummed_bytes(
                    &d.dir.join(d.prop_key(round, s)),
                    &encode_proposals(&proposals)?,
                    &d.quota,
                    check,
                )?;
                Ok(())
            }
        }
    }

    fn read_proposals(&self, round: u8, s: u32) -> Result<Vec<MoveProposal>> {
        match self {
            Self::Memory(m) => lock_mutex(m.proposals.get(s as usize).ok_or_else(corrupt)?)
                .take()
                .ok_or_else(corrupt),
            Self::Disk(d) => {
                decode_proposals(&read_checksummed_bytes(&d.dir.join(d.prop_key(round, s)))?)
            }
        }
    }

    fn reclaim_blocking(
        &self,
        stage: &ReclaimStage,
        plan: &ShardPlan,
        collaborative: bool,
        owns_reclaim: bool,
    ) -> Result<()> {
        match self {
            Self::Memory(m) => {
                m.reclaim(stage);
                Ok(())
            }
            Self::Disk(d) => d.reclaim(stage, plan, collaborative, owns_reclaim),
        }
    }
}

/// Removes optional scratch files under `dir`, allowing `NotFound` for sparse optional
/// artifacts while propagating all genuine filesystem I/O errors fail-closed.
fn remove_scratch_files(dir: &Path, quota: &ScratchQuota, keys: &[String]) -> Result<()> {
    for name in keys {
        let p = dir.join(name);
        match fs::remove_file(&p) {
            Ok(()) => quota.release_path(&p),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => quota.release_path(&p),
            Err(e) => return Err(io_error(e)),
        }
    }
    Ok(())
}

fn extract_outbound_slices(
    donor: &ShardState,
    donor_shard: u32,
    heavy_shards: u32,
    moved_out: &BTreeMap<usize, (u32, u32)>,
) -> Result<Option<Vec<Vec<DonorRow>>>> {
    if !moved_out
        .values()
        .any(|&(dst_shard, _)| dst_shard != donor_shard)
    {
        return Ok(None);
    }
    let mut slices: Vec<Vec<DonorRow>> = vec![Vec::new(); heavy_shards as usize];
    for (&src_row_idx, &(dst_shard, dst_local_leaf)) in moved_out {
        if dst_shard == donor_shard {
            continue;
        }
        let meta = donor
            .rows
            .rows
            .get(src_row_idx)
            .ok_or_else(corrupt)?
            .clone();
        let vec = donor.rows.vector(meta.vec_slot).to_vec();
        slices
            .get_mut(dst_shard as usize)
            .ok_or_else(corrupt)?
            .push((dst_local_leaf, meta, vec));
    }
    Ok(Some(slices))
}

// ============================================================================
// Pipeline Orchestration (`PipelineContext`)
// ============================================================================

/// Shared immutable execution state for one Bulk Build pipeline attempt.
///
/// Wrapping all stage inputs in a single `Arc<PipelineContext<B>>` eliminates
/// per-closure clone boilerplate and lets each pipeline stage live as a focused,
/// flat method over [`StageStore`].
struct PipelineContext<B: Backend> {
    env: StageEnv<B>,
    snapshot: InputSnapshot,
    plan: ShardPlan,
    store: StageStore,
    lock: Arc<Option<File>>,
    quota: Arc<ScratchQuota>,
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

impl<B: Backend> PipelineContext<B> {
    #[expect(
        clippy::too_many_arguments,
        reason = "binds validated environment, snapshot, plan, optional work dir, lock, quota, descriptor, options, and storage mode"
    )]
    fn new(
        env: StageEnv<B>,
        snapshot: InputSnapshot,
        plan: ShardPlan,
        work_dir: Option<PathBuf>,
        lock: Arc<Option<File>>,
        quota: Arc<ScratchQuota>,
        descriptor: &BuildDescriptor,
        options: &BulkWorkerOptions,
        in_memory: bool,
    ) -> Result<Arc<Self>> {
        let parallelism = options.parallelism.max(1);
        let effective_mem = options.memory_bytes;
        let refinement_rounds = descriptor.refinement_rounds().unwrap_or(0);
        let seg_count = snapshot.segments().len();
        let seg_mem_est = (16_384_usize)
            .saturating_mul(env.manifest.config().dimension() * 4 + 256)
            .max(1);
        let scatter_conc = if in_memory {
            parallelism.min(16)
        } else {
            (effective_mem / seg_mem_est).clamp(1, parallelism.min(8))
        };
        let max_segs_by_mem = (effective_mem / scatter_conc.max(1) / seg_mem_est).clamp(1, 32);
        let segs_per_run = seg_count.div_ceil(2_048).max(1).min(max_segs_by_mem);
        let scatter_units = u32::try_from(seg_count.div_ceil(segs_per_run))
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let leaf_conc = (effective_mem / (96 * 1024 * 1024))
            .clamp(1, parallelism.min(8))
            .min(plan.total_shards.max(1) as usize);
        let emit_conc = if in_memory || options.distributed_workers > 1 {
            parallelism.min(8)
        } else {
            (effective_mem / (64 * 1024 * 1024)).clamp(1, parallelism.min(8))
        };
        let store = if in_memory {
            StageStore::Memory(MemoryStore::new(
                scatter_units,
                plan.id_bucket_count(),
                plan.total_shards,
                plan.light_shard_start,
                refinement_rounds,
            ))
        } else {
            StageStore::Disk(DiskStore {
                epoch: env.fence.epoch(),
                dir: work_dir.ok_or_else(corrupt)?,
                quota: Arc::clone(&quota),
            })
        };
        let hard_limits = env.backend.hard_limits();

        Ok(Arc::new(Self {
            env,
            snapshot,
            plan,
            store,
            lock,
            quota,
            hard_limits,
            sample_items: descriptor.options().sample_items,
            refinement_rounds,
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

    async fn spawn_cpu<T: Send + 'static>(
        &self,
        work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let guard = Arc::clone(&self.lock);
        self.env
            .spawn_cpu(move |ctrl| {
                let _lock = guard;
                work(ctrl)
            })
            .await
    }

    async fn reclaim(self: &Arc<Self>, stage: ReclaimStage, owns_reclaim: bool) -> Result<()> {
        let collaborative = self.env.distributed_workers > 1;
        if self.store.is_memory() || !owns_reclaim {
            return self
                .store
                .reclaim_blocking(&stage, &self.plan, collaborative, owns_reclaim);
        }
        let ctx = Arc::clone(self);
        self.spawn_cpu(move |_ctrl| {
            ctx.store
                .reclaim_blocking(&stage, &ctx.plan, collaborative, true)
        })
        .await
    }

    async fn drive_cpu_stage<F>(
        &self,
        stage: u8,
        unit_count: u32,
        concurrency: usize,
        work: F,
    ) -> Result<StageOutcome>
    where
        F: Fn(u32, &IndexManifest, &(dyn Fn() -> Result<()> + Sync)) -> Result<UnitOutput>
            + Send
            + Sync
            + 'static,
    {
        if unit_count == 0 {
            return Ok(StageOutcome {
                outputs: Vec::new(),
                owns_reclaim: self.env.distributed_workers == 1,
            });
        }
        if !self.env.persists_units() {
            let manifest = self.env.manifest.clone();
            let workers = concurrency.max(1).min(unit_count as usize);
            let outputs = self
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    let units: Vec<u32> = (0..unit_count).collect();
                    let batches = parallel_chunks(&units, workers, |_, chunk| {
                        let mut out = Vec::with_capacity(chunk.len());
                        for &u in chunk {
                            check()?;
                            out.push(work(u, &manifest, &check)?);
                        }
                        Ok(out)
                    })?;
                    Ok(batches.into_iter().flatten().collect())
                })
                .await?;
            return Ok(StageOutcome {
                outputs,
                owns_reclaim: true,
            });
        }

        let work = Arc::new(work);
        let env_outer = self.env.clone();
        let lock_outer = Arc::clone(&self.lock);
        drive_stage_owned(&self.env, stage, unit_count, concurrency, move |unit, _| {
            let env_c = env_outer.clone();
            let guard = Arc::clone(&lock_outer);
            let work_c = Arc::clone(&work);
            async move {
                let manifest = env_c.manifest.clone();
                env_c
                    .spawn_cpu(move |ctrl| {
                        let _lock = guard;
                        let check = || crate::runtime::check_control(ctrl);
                        work_c(unit, &manifest, &check)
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
                STAGE_SCATTER,
                self.scatter_units,
                self.scatter_conc,
                move |unit, manifest, check| {
                    let seg_start = (unit as usize) * ctx.segs_per_run;
                    let seg_end = (seg_start + ctx.segs_per_run).min(seg_count);
                    let seg = ingest_segment_range(
                        &ctx.snapshot,
                        seg_start..seg_end,
                        manifest,
                        &ctx.plan,
                        ctx.hard_limits,
                        check,
                    )?;
                    let records = seg.records;
                    ctx.store.put_scatter_run(unit, manifest, seg, check)?;
                    Ok(UnitOutput {
                        records,
                        ..UnitOutput::default()
                    })
                },
            )
            .await?;
        Ok(done.outputs.iter().map(|u| u.records).sum())
    }

    /// Stage 2: Verifies global Record-ID uniqueness per ID bucket and reclaims scatter IDs.
    async fn run_dedup_stage(self: &Arc<Self>, scatter_records: u64) -> Result<()> {
        let id_buckets = self.plan.id_bucket_count();
        let ctx = Arc::clone(self);
        let done = self
            .drive_cpu_stage(
                STAGE_DEDUP,
                id_buckets,
                self.parallelism,
                move |b, _manifest, check| {
                    let mut ids = Vec::new();
                    for run in 0..ctx.scatter_units {
                        if run.is_multiple_of(32) {
                            check()?;
                        }
                        ctx.store.take_id_bucket(run, b as usize, &mut ids)?;
                    }
                    let sorted = verify_id_bucket(ids)?;
                    let count = sorted.len() as u64;
                    ctx.store.put_id_refs(b, sorted, check)?;
                    Ok(UnitOutput {
                        records: count,
                        ..UnitOutput::default()
                    })
                },
            )
            .await?;

        let dedup_records: u64 = done.outputs.iter().map(|u| u.records).sum();
        if scatter_records != dedup_records {
            return Err(corrupt());
        }
        self.reclaim(
            ReclaimStage::ScatterIds {
                scatter_units: self.scatter_units,
            },
            done.owns_reclaim,
        )
        .await
    }

    /// Stage 3: Builds leaves per Coarse Shard (plus light-shard refinement) and reclaims `vec-*`.
    ///
    /// Lazily initializes `RemappedSources` on the first claimed unit inside `STAGE_LEAVES`
    /// so `vec-*` is never read outside an active unit lease or after stage completion.
    async fn run_leaves_stage(self: &Arc<Self>) -> Result<()> {
        let coarse_shards = self.plan.total_shards;
        let light_per_worker_mem = self.effective_mem / self.leaf_conc.max(1);
        let remapped = Arc::new(LazyOnce::<RemappedSources>::new());
        let ctx = Arc::clone(self);
        let done = self
            .drive_cpu_stage(
                STAGE_LEAVES,
                coarse_shards,
                self.leaf_conc,
                move |s, manifest, check| {
                    let sources = remapped.get_or_try_init(|| {
                        compute_non_empty_runs_by_shard(
                            &ctx.store,
                            ctx.scatter_units,
                            coarse_shards,
                            manifest,
                            &ctx.plan,
                            ctx.effective_mem,
                            check,
                        )
                    })?;
                    ctx.build_leaf_shard(s, manifest, &sources, light_per_worker_mem, check)
                },
            )
            .await?;

        self.reclaim(
            ReclaimStage::ScatterVecs {
                scatter_units: self.scatter_units,
            },
            done.owns_reclaim,
        )
        .await
    }

    fn build_leaf_shard(
        &self,
        s: u32,
        manifest: &IndexManifest,
        sources: &RemappedSources,
        light_per_worker_mem: usize,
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
        let base_count = rows.rows.len() as u64;
        let mut shard_state = if base_count == 0 {
            ShardState {
                rows,
                leaves: Vec::new(),
            }
        } else {
            build_shard_leaves(manifest, self.sample_items, rows, check)?
        };
        if self.refinement_rounds > 0 && s >= self.plan.light_shard_start {
            refine_single_light_shard(
                manifest,
                &mut shard_state,
                self.refinement_rounds,
                light_per_worker_mem,
                check,
            )?;
        }
        let leaf_count = shard_state.leaves.len() as u64;
        self.store
            .put_shard_state(0, s, manifest, &self.plan, shard_state, check)?;
        Ok(UnitOutput {
            records: base_count,
            aux_count: leaf_count,
            ..UnitOutput::default()
        })
    }

    /// Stage 4: Bounded-halo refinement across heavy-tree shards (`0..heavy_shards`).
    async fn run_halo_refinement(self: &Arc<Self>) -> Result<u8> {
        let per_leaf = refinement_per_leaf_bytes(self.env.manifest.config().dimension());
        if self.effective_mem < per_leaf.saturating_mul(2) {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }

        let heavy_shards = self.plan.light_shard_start;
        let max_halo_leaves = self.plan.max_halo_leaves;
        let halo_unit_budget = (self.effective_mem / 2)
            .max(per_leaf.saturating_mul(2))
            .max(halo_needed_bytes(max_halo_leaves, per_leaf).unwrap_or(self.effective_mem))
            .min(self.effective_mem);
        let halo_conc = (self.effective_mem / halo_unit_budget.max(1))
            .clamp(1, self.parallelism.min(8))
            .min(heavy_shards.max(1) as usize);

        let mut final_round = 0_u8;
        for r in 0..self.refinement_rounds {
            let stage_prop = STAGE_REFINE_BASE + 3 * r;
            let stage_ext = STAGE_REFINE_BASE + 3 * r + 1;
            let stage_app = STAGE_REFINE_BASE + 3 * r + 2;

            let prop_ctx = Arc::clone(self);
            let prop_done = self
                .drive_cpu_stage(
                    stage_prop,
                    heavy_shards,
                    halo_conc,
                    move |s, manifest, check| {
                        prop_ctx.propose_halo_shard(
                            r,
                            s,
                            manifest,
                            max_halo_leaves,
                            per_leaf,
                            halo_unit_budget,
                            check,
                        )
                    },
                )
                .await?;

            let prop_counts: Vec<u64> = prop_done.outputs.iter().map(|u| u.aux_count).collect();
            if prop_counts.iter().sum::<u64>() == 0 {
                break;
            }
            if is_stage_complete(&self.env, stage_app, heavy_shards).await? {
                final_round = r + 1;
                continue;
            }

            let arb_ctx = Arc::clone(self);
            let accepted = Arc::new(
                self.spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    arbitrate_round(
                        &arb_ctx.store,
                        r,
                        &prop_counts,
                        &arb_ctx.env.manifest,
                        &arb_ctx.plan,
                        arb_ctx.effective_mem,
                        &check,
                    )
                })
                .await?,
            );

            if accepted.total_accepted == 0 {
                break;
            }

            if accepted.has_cross_shard {
                let ext_ctx = Arc::clone(self);
                let acc = Arc::clone(&accepted);
                self.drive_cpu_stage(
                    stage_ext,
                    heavy_shards,
                    self.leaf_conc,
                    move |s, manifest, check| {
                        let moved_out = acc.outbound.get(s as usize).ok_or_else(corrupt)?;
                        ext_ctx.store.put_outbound_rows(
                            r,
                            s,
                            heavy_shards,
                            manifest,
                            moved_out,
                            check,
                        )?;
                        Ok(UnitOutput::default())
                    },
                )
                .await?;
            }

            let app_ctx = Arc::clone(self);
            let acc = Arc::clone(&accepted);
            let app_done = self
                .drive_cpu_stage(
                    stage_app,
                    heavy_shards,
                    self.leaf_conc,
                    move |s, manifest, check| {
                        apply_round_shard(
                            &app_ctx.store,
                            r,
                            s,
                            manifest,
                            &app_ctx.plan,
                            &acc,
                            check,
                        )?;
                        Ok(UnitOutput::default())
                    },
                )
                .await?;

            self.reclaim(
                ReclaimStage::Round {
                    round: r,
                    heavy_shards,
                },
                app_done.owns_reclaim,
            )
            .await?;
            final_round = r + 1;
        }
        Ok(final_round)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "scores one shard against its bound halo neighborhood for round r"
    )]
    fn propose_halo_shard(
        &self,
        round: u8,
        s: u32,
        manifest: &IndexManifest,
        max_halo_leaves: usize,
        per_leaf: usize,
        halo_unit_budget: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<UnitOutput> {
        let kernel = kernel_for(manifest)?;
        let src_state = self.store.read_shard_state(round, s, manifest)?;
        let proposals = score_halo_shard(
            &kernel,
            &self.plan,
            s,
            &src_state,
            max_halo_leaves,
            per_leaf,
            halo_unit_budget,
            check,
            |nbr| {
                if nbr == s {
                    return Ok(src_state
                        .leaves
                        .iter()
                        .map(|l| l.centroid.clone())
                        .collect());
                }
                Ok(self
                    .store
                    .read_shard_centers(round, nbr, manifest)?
                    .into_iter()
                    .map(|(_, _, c)| c)
                    .collect())
            },
        )?;
        let aux_count = proposals.len() as u64;
        if !proposals.is_empty() {
            self.store.put_proposals(round, s, proposals, check)?;
        }
        Ok(UnitOutput {
            aux_count,
            ..UnitOutput::default()
        })
    }

    /// Deterministically derives `LeafPlan` in memory from final per-shard centers.
    async fn compute_leaf_plan(
        self: &Arc<Self>,
        scatter_records: u64,
        final_round: u8,
    ) -> Result<Arc<LeafPlan>> {
        let ctx = Arc::clone(self);
        let leaf_plan = self
            .spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                let coarse_shards = ctx.plan.total_shards;
                let mut shard_tks = Vec::with_capacity(coarse_shards as usize);
                for s in 0..coarse_shards {
                    if s.is_multiple_of(64) {
                        check()?;
                    }
                    let r_use = shard_final_round(s, final_round, &ctx.plan);
                    let centers = ctx.store.read_shard_centers(r_use, s, &ctx.env.manifest)?;
                    shard_tks.push(centers.into_iter().map(|(tk, _, _)| tk).collect::<Vec<_>>());
                }
                let (assigned, trees, tree_buckets) =
                    assign_leaf_partition_keys(&shard_tks, |tks| tks.iter())?;
                Ok(LeafPlan {
                    scatter_records,
                    final_round,
                    tree_buckets,
                    assigned,
                    trees,
                })
            })
            .await?;

        let heavy_shards = self.plan.light_shard_start;
        if leaf_plan.final_round < self.refinement_rounds && heavy_shards > 0 {
            self.reclaim(
                ReclaimStage::RoundProposals {
                    round: leaf_plan.final_round,
                    heavy_shards,
                },
                true,
            )
            .await?;
        }
        Ok(Arc::new(leaf_plan))
    }

    /// Stage 30: Emits `[0x01 Record + Payload + RecordLocation]` groups in sorted keyspace order.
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
            if self.store.is_memory() {
                16_384
            } else {
                4_096
            },
        );

        let ctx = Arc::clone(self);
        let lp = Arc::clone(leaf_plan);
        let stage_pipeline =
            (!self.env.persists_units()).then(|| ChunkCommitPipeline::new(&self.env, None));
        let stage_sender = stage_pipeline.as_ref().map(ChunkCommitPipeline::sender);
        let done = drive_stage_owned(
            &self.env,
            STAGE_EMIT_RECORDS,
            id_buckets,
            self.emit_conc,
            move |b, lease| {
                let ctx_u = Arc::clone(&ctx);
                let lp_u = Arc::clone(&lp);
                let sender_u = stage_sender.clone();
                async move {
                    ctx_u
                        .emit_record_bucket(b, lease, sender_u, lp_u, max_records_per_subbatch)
                        .await
                }
            },
        )
        .await?;
        if let Some(pipeline) = stage_pipeline {
            pipeline.finish().await?;
        }

        self.reclaim(
            ReclaimStage::EmitRecords {
                id_buckets,
                leaf_plan: Arc::clone(leaf_plan),
            },
            done.owns_reclaim,
        )
        .await?;
        Ok(done.outputs)
    }

    async fn emit_record_bucket(
        self: &Arc<Self>,
        bucket: u32,
        lease: Option<UnitLease>,
        stage_sender: Option<ChunkCommitSender>,
        leaf_plan: Arc<LeafPlan>,
        max_records_per_subbatch: usize,
    ) -> Result<UnitOutput> {
        let ctx_load = Arc::clone(self);
        let (mut id_refs, mut locs) = self
            .spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                let id_refs = ctx_load.store.take_id_refs(bucket)?;
                let mut locs = ctx_load.store.load_bucket_locations(
                    bucket,
                    &leaf_plan,
                    &ctx_load.plan,
                    &check,
                )?;
                if id_refs.len() != locs.len() {
                    return Err(corrupt());
                }
                locs.sort_unstable_by(|x, y| x.0.cmp(&y.0));
                Ok((id_refs, locs))
            })
            .await?;

        let mut total = UnitOutput {
            records: locs.len() as u64,
            ..UnitOutput::default()
        };
        let unit_pipeline = stage_sender
            .is_none()
            .then(|| ChunkCommitPipeline::new(&self.env, lease));
        let sender = stage_sender.unwrap_or_else(|| {
            unit_pipeline
                .as_ref()
                .expect("unit pipeline created when stage_sender is None")
                .sender()
        });
        while !id_refs.is_empty() {
            let take_n = id_refs.len().min(max_records_per_subbatch);
            let sub_refs: Vec<_> = id_refs.drain(..take_n).collect();
            let sub_locs: Vec<_> = locs.drain(..take_n).collect();
            let ctx_sub = Arc::clone(self);
            let (kvs, kv_lt, loc_lt) = self
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    let mut seg_reader = ctx_sub.snapshot.frame_reader();
                    encode_record_group_bucket(
                        &ctx_sub.env.manifest,
                        &mut seg_reader,
                        sub_refs,
                        sub_locs,
                        ctx_sub.hard_limits,
                        &check,
                    )
                })
                .await?;
            total.kv_count += kvs.len() as u64;
            total.kv_lthash.add_assign(kv_lt);
            total.aux_lthash.add_assign(loc_lt);
            if !sender.send_kvs(kvs).await? {
                break;
            }
        }
        drop(sender);
        if let Some(pipeline) = unit_pipeline {
            pipeline.finish().await?;
        }
        Ok(total)
    }

    /// Stage 31: Builds and emits upper trees plus partition-local HNSW graphs (`[0x03]` + `[0x04]`).
    async fn run_emit_trees(
        self: &Arc<Self>,
        leaf_plan: &Arc<LeafPlan>,
    ) -> Result<Vec<UnitOutput>> {
        let tree_buckets = leaf_plan.tree_buckets;
        let tree_conc = self.parallelism.min(4).min(tree_buckets as usize).max(1);
        let graph_threads = (self.parallelism / tree_conc).max(1);
        let graph_budget = Arc::new(GraphMemoryBudget::new(self.graph_memory_bytes));

        let ctx = Arc::clone(self);
        let lp = Arc::clone(leaf_plan);
        let stage_pipeline =
            (!self.env.persists_units()).then(|| ChunkCommitPipeline::new(&self.env, None));
        let stage_sender = stage_pipeline.as_ref().map(ChunkCommitPipeline::sender);
        let done = drive_stage_owned(
            &self.env,
            STAGE_EMIT_TREES,
            tree_buckets,
            tree_conc,
            move |tb, lease| {
                let ctx_u = Arc::clone(&ctx);
                let lp_u = Arc::clone(&lp);
                let gb_u = Arc::clone(&graph_budget);
                let sender_u = stage_sender.clone();
                async move {
                    ctx_u
                        .emit_tree_bucket(tb, lease, sender_u, lp_u, gb_u, graph_threads)
                        .await
                }
            },
        )
        .await?;
        if let Some(pipeline) = stage_pipeline {
            pipeline.finish().await?;
        }
        Ok(done.outputs)
    }

    async fn emit_tree_bucket(
        self: &Arc<Self>,
        tb: u32,
        lease: Option<UnitLease>,
        stage_sender: Option<ChunkCommitSender>,
        leaf_plan: Arc<LeafPlan>,
        graph_budget: Arc<GraphMemoryBudget>,
        graph_threads: usize,
    ) -> Result<UnitOutput> {
        let ctx_load = Arc::clone(self);
        let mut bucket_trees = self
            .spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                ctx_load.load_upper_tree_bucket(tb, &leaf_plan, &check)
            })
            .await?;

        if bucket_trees.is_empty() {
            return Ok(UnitOutput::default());
        }

        let mut total = UnitOutput {
            records: bucket_trees.len() as u64,
            ..UnitOutput::default()
        };
        let unit_pipeline = stage_sender
            .is_none()
            .then(|| ChunkCommitPipeline::new(&self.env, lease));
        let sender = stage_sender.unwrap_or_else(|| {
            unit_pipeline
                .as_ref()
                .expect("unit pipeline created when stage_sender is None")
                .sender()
        });
        while !bucket_trees.is_empty() {
            let mut wave_leaves = 0_u64;
            let mut take_trees = 0_usize;
            for (_, total_l, _) in &bucket_trees {
                if take_trees > 0 && (take_trees >= 512 || wave_leaves + total_l > 4_096) {
                    break;
                }
                wave_leaves = wave_leaves.saturating_add(*total_l);
                take_trees += 1;
            }
            let mut wave: Vec<UpperTreeBucket> = bucket_trees.drain(..take_trees).collect();

            let (delta, keep_going) = if wave.len() == 1
                && wave[0].1 > 8_192
                && let Some((tk, total_l, children)) = wave.pop()
            {
                self.emit_large_upper_tree(
                    &sender,
                    tk,
                    total_l,
                    children,
                    &graph_budget,
                    graph_threads,
                )
                .await?
            } else {
                self.emit_upper_tree_wave(&sender, wave, &graph_budget, graph_threads)
                    .await?
            };
            total.accumulate(delta);
            if !keep_going {
                break;
            }
        }
        drop(sender);
        if let Some(pipeline) = unit_pipeline {
            pipeline.finish().await?;
        }
        Ok(total)
    }

    fn load_upper_tree_bucket(
        &self,
        tb: u32,
        leaf_plan: &LeafPlan,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<UpperTreeBucket>> {
        let mut by_key: BTreeMap<Bytes, UpperTreeBucket> = BTreeMap::new();
        for t in &leaf_plan.trees {
            if t.tree_bucket == tb {
                by_key.insert(
                    Bytes::copy_from_slice(t.tree_key.as_bytes()),
                    (t.tree_key.clone(), t.total_leaves, Vec::new()),
                );
            }
        }
        if by_key.is_empty() {
            return Ok(Vec::new());
        }
        for (s, shard_keys) in leaf_plan.assigned.iter().enumerate() {
            if !shard_keys.iter().any(|ak| {
                !ak.is_single_leaf_root && leaf_plan.trees[ak.tree_id as usize].tree_bucket == tb
            }) {
                continue;
            }
            check()?;
            let r_use = shard_final_round(s as u32, leaf_plan.final_round, &self.plan);
            let centers = self
                .store
                .read_shard_centers(r_use, s as u32, &self.env.manifest)?;
            if centers.len() != shard_keys.len() {
                return Err(corrupt());
            }
            for ((tk, _, centroid), ak) in centers.into_iter().zip(shard_keys) {
                if !ak.is_single_leaf_root && leaf_plan.trees[ak.tree_id as usize].tree_bucket == tb
                {
                    by_key
                        .get_mut(tk.as_bytes())
                        .ok_or_else(corrupt)?
                        .2
                        .push((ak.partition_key, centroid));
                }
            }
        }
        for (_, total_l, children) in by_key.values() {
            if *total_l > 1 && children.len() as u64 != *total_l {
                return Err(corrupt());
            }
        }
        Ok(by_key.into_values().collect())
    }

    async fn emit_large_upper_tree(
        self: &Arc<Self>,
        sender: &ChunkCommitSender,
        tk: TreeKey,
        total_l: u64,
        children: Vec<(PartitionKey, PartitionCentroid)>,
        graph_budget: &Arc<GraphMemoryBudget>,
        graph_threads: usize,
    ) -> Result<(UnitOutput, bool)> {
        let ctx_p = Arc::clone(self);
        let tk_p = tk.clone();
        let planned = self
            .spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                plan_upper_tree(
                    &ctx_p.env.manifest,
                    &tk_p,
                    total_l,
                    children,
                    ctx_p.sample_items,
                    ctx_p.hard_limits,
                    &check,
                )
            })
            .await?;

        let mut out = UnitOutput {
            kv_count: 1,
            kv_lthash: LtHash::from_kv(&planned.tree_manifest_kv.0, &planned.tree_manifest_kv.1),
            ..UnitOutput::default()
        };
        let mut pending_manifest = Some(planned.tree_manifest_kv);

        let mut nodes = planned.internal_nodes;
        if nodes.is_empty() {
            let keep_going = if let Some(tm_kv) = pending_manifest.take() {
                sender.send_kvs(vec![tm_kv]).await?
            } else {
                true
            };
            return Ok((out, keep_going));
        }

        while !nodes.is_empty() {
            let n_take = nodes.len().min(64);
            let node_batch: Vec<_> = nodes.drain(..n_take).collect();
            let ctx_e = Arc::clone(self);
            let tk_e = tk.clone();
            let budget_e = Arc::clone(graph_budget);
            let enc = self
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    encode_upper_tree_nodes(
                        &ctx_e.env.manifest,
                        &tk_e,
                        &node_batch,
                        &budget_e,
                        ctx_e.hard_limits,
                        graph_threads,
                        &check,
                    )
                })
                .await?;
            out.aux_count += enc.partitions;
            out.kv_count += enc.kvs.len() as u64;
            out.kv_lthash.add_assign(enc.kv_lthash);
            out.aux_lthash.add_assign(enc.edge_def_lthash);
            out.aux2_lthash.add_assign(enc.edge_ref_lthash);
            let kvs = if let Some(tm_kv) = pending_manifest.take() {
                // `TreeManifest` (`0x03`) sorts strictly before all `Partition` (`0x04`) keys,
                // so bundling it at index 0 preserves strict ascending order without sorting.
                let mut combined = Vec::with_capacity(enc.kvs.len() + 1);
                combined.push(tm_kv);
                combined.extend(enc.kvs);
                combined
            } else {
                enc.kvs
            };
            if !sender.send_kvs(kvs).await? {
                return Ok((out, false));
            }
        }
        Ok((out, true))
    }

    async fn emit_upper_tree_wave(
        self: &Arc<Self>,
        sender: &ChunkCommitSender,
        wave: Vec<UpperTreeBucket>,
        graph_budget: &Arc<GraphMemoryBudget>,
        graph_threads: usize,
    ) -> Result<(UnitOutput, bool)> {
        let ctx_w = Arc::clone(self);
        let budget_w = Arc::clone(graph_budget);
        let (out, kvs) = self
            .spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                let mut kvs = Vec::new();
                let mut out = UnitOutput::default();
                for (tk, total_l, children) in wave {
                    let planned = plan_upper_tree(
                        &ctx_w.env.manifest,
                        &tk,
                        total_l,
                        children,
                        ctx_w.sample_items,
                        ctx_w.hard_limits,
                        &check,
                    )?;
                    out.kv_lthash.add_assign(LtHash::from_kv(
                        &planned.tree_manifest_kv.0,
                        &planned.tree_manifest_kv.1,
                    ));
                    kvs.push(planned.tree_manifest_kv);
                    if !planned.internal_nodes.is_empty() {
                        let enc = encode_upper_tree_nodes(
                            &ctx_w.env.manifest,
                            &tk,
                            &planned.internal_nodes,
                            &budget_w,
                            ctx_w.hard_limits,
                            graph_threads,
                            &check,
                        )?;
                        out.aux_count += enc.partitions;
                        out.kv_lthash.add_assign(enc.kv_lthash);
                        out.aux_lthash.add_assign(enc.edge_def_lthash);
                        out.aux2_lthash.add_assign(enc.edge_ref_lthash);
                        kvs.extend(enc.kvs);
                    }
                }
                kvs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                out.kv_count = kvs.len() as u64;
                Ok((out, kvs))
            })
            .await?;
        let keep_going = sender.send_kvs(kvs).await?;
        Ok((out, keep_going))
    }

    /// Stage 32: Emits `[0x04 Leaf Partitions]` and reclaims final shard state.
    async fn run_emit_leaves(
        self: &Arc<Self>,
        leaf_plan: &Arc<LeafPlan>,
    ) -> Result<Vec<UnitOutput>> {
        let coarse_shards = self.plan.total_shards;
        let ctx = Arc::clone(self);
        let lp = Arc::clone(leaf_plan);
        let stage_pipeline =
            (!self.env.persists_units()).then(|| ChunkCommitPipeline::new(&self.env, None));
        let stage_sender = stage_pipeline.as_ref().map(ChunkCommitPipeline::sender);
        let done = drive_stage_owned(
            &self.env,
            STAGE_EMIT_LEAVES,
            coarse_shards,
            self.emit_conc,
            move |s, lease| {
                let ctx_u = Arc::clone(&ctx);
                let lp_u = Arc::clone(&lp);
                let sender_u = stage_sender.clone();
                async move { ctx_u.emit_leaf_shard(s, lease, sender_u, lp_u).await }
            },
        )
        .await?;
        if let Some(pipeline) = stage_pipeline {
            pipeline.finish().await?;
        }

        self.reclaim(
            ReclaimStage::FinalShards {
                leaf_plan: Arc::clone(leaf_plan),
            },
            done.owns_reclaim,
        )
        .await?;
        Ok(done.outputs)
    }

    async fn emit_leaf_shard(
        self: &Arc<Self>,
        s: u32,
        lease: Option<UnitLease>,
        stage_sender: Option<ChunkCommitSender>,
        leaf_plan: Arc<LeafPlan>,
    ) -> Result<UnitOutput> {
        let ctx_enc = Arc::clone(self);
        let enc = self
            .spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                let r_use = shard_final_round(s, leaf_plan.final_round, &ctx_enc.plan);
                let shard_state =
                    ctx_enc
                        .store
                        .take_shard_state(r_use, s, &ctx_enc.env.manifest)?;
                let assigned = leaf_plan.assigned.get(s as usize).ok_or_else(corrupt)?;
                if shard_state.leaves.len() != assigned.len() {
                    return Err(corrupt());
                }
                if shard_state.leaves.is_empty() {
                    return Ok(None);
                }
                Ok(Some(encode_leaf_shard(
                    &ctx_enc.env.manifest,
                    &shard_state,
                    assigned,
                    ctx_enc.hard_limits,
                    &check,
                )?))
            })
            .await?;
        let Some(enc) = enc else {
            return Ok(UnitOutput::default());
        };
        let kv_count = enc.kvs.len() as u64;
        if let Some(sender) = stage_sender {
            let _ = sender.send_kvs(enc.kvs).await?;
        } else {
            self.env.commit_unit_kvs(lease.as_ref(), enc.kvs).await?;
        }
        Ok(UnitOutput {
            records: enc.records,
            kv_count,
            aux_count: 0,
            kv_lthash: enc.kv_lthash,
            aux_lthash: enc.membership_lthash,
            aux2_lthash: enc.edge_def_lthash,
        })
    }
}

fn verify_and_summarize_emissions(
    leaf_plan: &LeafPlan,
    rec_emit_done: &[UnitOutput],
    tree_emit_done: &[UnitOutput],
    leaf_emit_done: &[UnitOutput],
) -> Result<SealedSummary> {
    let leaf_partitions: u64 = leaf_plan.trees.iter().map(|t| t.total_leaves).sum();
    let loc_records: u64 = rec_emit_done.iter().map(|u| u.records).sum();
    let leaf_records: u64 = leaf_emit_done.iter().map(|u| u.records).sum();
    let mut leaf_mem_lt = LtHash::ZERO;
    let mut edge_def_lt = LtHash::ZERO;
    for u in leaf_emit_done {
        leaf_mem_lt.add_assign(u.aux_lthash);
        edge_def_lt.add_assign(u.aux2_lthash);
    }
    let mut loc_mem_lt = LtHash::ZERO;
    for u in rec_emit_done {
        loc_mem_lt.add_assign(u.aux_lthash);
    }
    let mut edge_ref_lt = LtHash::ZERO;
    let mut internal_parts = 0_u64;
    let mut total_trees = 0_u64;
    for u in tree_emit_done {
        total_trees += u.records;
        internal_parts += u.aux_count;
        edge_def_lt.add_assign(u.aux_lthash);
        edge_ref_lt.add_assign(u.aux2_lthash);
    }

    if loc_records != leaf_plan.scatter_records
        || leaf_records != leaf_plan.scatter_records
        || leaf_mem_lt != loc_mem_lt
        || edge_def_lt != edge_ref_lt
    {
        return Err(corrupt());
    }

    let mut total_entries = 0_u64;
    let mut expected_kv_lthash = LtHash::ZERO;
    for list in [rec_emit_done, tree_emit_done, leaf_emit_done] {
        for u in list {
            total_entries = total_entries.checked_add(u.kv_count).ok_or_else(corrupt)?;
            expected_kv_lthash.add_assign(u.kv_lthash);
        }
    }

    Ok(SealedSummary {
        records: leaf_plan.scatter_records,
        trees: total_trees,
        partitions: leaf_partitions + internal_parts,
        entries: total_entries,
        expected_kv_lthash,
    })
}

fn prune_stale_epoch_files(dir: &Path, epoch: u64) -> Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(it) => it,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(io_error(e)),
    };
    let epoch_tag = format!("-e{epoch}-");
    let plan_name = format!("plan-e{epoch}.bin");
    for entry in entries {
        let entry = entry.map_err(io_error)?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name == ".ktann-build-lock" || name == plan_name || name.contains(&epoch_tag) {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_error(e)),
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "loads snapshot and builds or loads deterministic ShardPlan for one epoch"
)]
async fn load_or_build_plan<B: Backend>(
    bulk: &BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
    work_dir: Option<&Path>,
    quota: &Arc<ScratchQuota>,
    lock: &Arc<Option<File>>,
    ep: u64,
    in_memory: bool,
) -> Result<(InputSnapshot, ShardPlan)> {
    let desc = descriptor.clone();
    let manifest = index.clone();
    let dir = work_dir.map(Path::to_path_buf);
    let single_worker = options.distributed_workers == 1;
    let effective_mem = options.memory_bytes;
    let guard = Arc::clone(lock);
    let quota_c = Arc::clone(quota);
    bulk.compute(move |control| {
        let _lock = guard;
        let check = || crate::runtime::check_control(control);
        if single_worker && let Some(dir) = dir.as_deref() {
            prune_stale_epoch_files(dir, ep)?;
        }
        let snap = InputSnapshot::open(
            desc.source(),
            manifest.config().clone(),
            desc.input().clone(),
        )?;
        let sample_items = desc.options().sample_items;
        let plan = if in_memory || single_worker {
            ShardPlan::build(&snap, &manifest, sample_items, effective_mem, &check)?
        } else {
            let row_bytes = manifest
                .config()
                .dimension()
                .saturating_mul(4)
                .saturating_add(128);
            if effective_mem < row_bytes.saturating_mul(16) {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            let plan_path = dir
                .as_deref()
                .ok_or_else(corrupt)?
                .join(format!("plan-e{ep}.bin"));
            if plan_path.exists() {
                ShardPlan::load(&plan_path, &manifest, snap.manifest().items(), &check)?
            } else {
                let built =
                    ShardPlan::build(&snap, &manifest, sample_items, effective_mem, &check)?;
                if built.save_if_absent(&plan_path, &quota_c, &check)? {
                    built
                } else {
                    ShardPlan::load(&plan_path, &manifest, snap.manifest().items(), &check)?
                }
            }
        };
        Ok((snap, plan))
    })
    .await
}

/// Executes the unified sharded Bulk Build pipeline over [`MemoryStore`] or [`DiskStore`].
#[expect(
    clippy::too_many_arguments,
    reason = "pipeline entry binds bulk context, manifest, descriptor, options, optional workspace dir, writer fence, storage mode, and root lock"
)]
pub(crate) async fn run_pipeline<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
    work_dir: Option<PathBuf>,
    fence: WriteFence,
    in_memory: bool,
    lock: Arc<Option<File>>,
) -> Result<BulkBuildReport> {
    let mut report = BulkBuildReport {
        in_memory_mode: in_memory,
        rotation_seed: *index.rotation_seed(),
        ..BulkBuildReport::default()
    };
    let budget = effective_budget(
        bulk.backend().admission_budget(),
        options.max_txn_mutations,
        options.max_txn_bytes,
    )?;
    let quota = Arc::new(ScratchQuota::new(options.scratch_bytes));
    let ep = fence.epoch;

    if ep > 1 && options.distributed_workers == 1 {
        clear_stale_serving_data(bulk, index, fence, budget).await?;
    }

    // 1. Open InputSnapshot and build or load deterministic `ShardPlan`.
    let plan_start = Instant::now();
    let (snapshot, plan) = load_or_build_plan(
        bulk,
        index,
        descriptor,
        options,
        work_dir.as_deref(),
        &quota,
        &lock,
        ep,
        in_memory,
    )
    .await?;
    report.plan = plan_start.elapsed();

    let refinement_rounds = descriptor.refinement_rounds().unwrap_or(0);
    if refinement_rounds > 0 {
        let per_leaf = refinement_per_leaf_bytes(index.config().dimension());
        if options.memory_bytes < per_leaf.saturating_mul(2) {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
    }

    if snapshot.manifest().items() == 0 {
        seal_loaded(bulk, index, fence, SealedSummary::default(), Vec::new()).await?;
        report.scratch_written_bytes = quota.written();
        report.peak_scratch_bytes = quota.peak();
        return Ok(report);
    }

    let parallelism = options.parallelism.max(1);
    let writer_lanes = parallelism.clamp(1, MAX_WRITER_LANES);
    let env = StageEnv {
        backend: bulk.backend(),
        control: bulk.options().clone(),
        distributed_workers: options.distributed_workers,
        writer_lanes,
        commit_sem: Arc::new(Semaphore::new(writer_lanes)),
        admission: bulk.cpu_admission(),
        manifest: index.clone(),
        fence: StageFence::Write(fence),
        unit_lease: options.unit_lease,
        budget,
        retry: bulk.retry(),
    };
    let ctx = PipelineContext::new(
        env, snapshot, plan, work_dir, lock, quota, descriptor, options, in_memory,
    )?;

    // 2. Stage 1: Scatter input segments into Coarse Shards and Record-ID buckets.
    let ingest_start = Instant::now();
    let scatter_records = ctx.run_scatter_stage().await?;
    report.ingest = ingest_start.elapsed();

    // 3. Stage 2 (Global ID Dedup) & Stage 3 (Sharded Leaf Construction + Light-Shard Refinement).
    let construct_start = Instant::now();
    ctx.run_dedup_stage(scatter_records).await?;
    ctx.run_leaves_stage().await?;
    report.construct = construct_start.elapsed();

    // 4. Optional Bounded-Halo Refinement across heavy-tree shards (`0..heavy_shards`).
    let mut final_round = 0_u8;
    if ctx.refinement_rounds > 0 && ctx.plan.light_shard_start > 0 {
        let refine_start = Instant::now();
        final_round = ctx.run_halo_refinement().await?;
        report.refine = refine_start.elapsed();
    }

    let leaf_plan = ctx.compute_leaf_plan(scatter_records, final_round).await?;

    // 5. Emit serving KVs in ascending keyspace order:
    //    `STAGE_EMIT_RECORDS ([0x01])` -> `STAGE_EMIT_TREES ([0x03/0x04])` -> `STAGE_EMIT_LEAVES ([0x04])`.
    let emit_start = Instant::now();
    if !ctx.store.is_memory() {
        mark_loading_phase(
            ctx.env.backend.as_ref(),
            &ctx.env.control,
            &ctx.env.manifest,
            fence,
            ctx.env.retry,
        )
        .await?;
    }
    let rec_emit_done = ctx.run_emit_records(&leaf_plan).await?;
    let tree_emit_done = ctx.run_emit_trees(&leaf_plan).await?;
    let leaf_emit_done = ctx.run_emit_leaves(&leaf_plan).await?;
    report.emit = emit_start.elapsed();

    // 6. Verify global 512-bit homomorphic multiset equations across all stages and seal `Loaded`.
    let summary = verify_and_summarize_emissions(
        &leaf_plan,
        &rec_emit_done,
        &tree_emit_done,
        &leaf_emit_done,
    )?;
    finalize_and_seal_loaded(
        bulk,
        index,
        fence,
        &ctx.plan,
        &leaf_plan,
        summary,
        options.validate_before_activate,
        &mut report,
    )
    .await?;
    report.scratch_written_bytes = ctx.quota.written();
    report.peak_scratch_bytes = ctx.quota.peak();
    Ok(report)
}

fn compute_non_empty_runs_by_shard(
    store: &StageStore,
    scatter_units: u32,
    coarse_shards: u32,
    manifest: &IndexManifest,
    plan: &ShardPlan,
    memory_budget_bytes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<RemappedSources> {
    let mut totals = vec![0_u64; coarse_shards as usize];
    let mut total_non_empty_pairs = 0_usize;
    for run in 0..scatter_units {
        if run.is_multiple_of(64) {
            check()?;
        }
        let c = store.read_scatter_counts(run, coarse_shards as usize)?;
        for (orig, v) in c.into_iter().enumerate() {
            if v > 0 {
                totals[orig] = totals[orig].checked_add(v).ok_or_else(corrupt)?;
                total_non_empty_pairs = total_non_empty_pairs.saturating_add(1);
            }
        }
    }
    let kernel = kernel_for(manifest)?;
    let remap = compute_shard_remap(
        &kernel,
        plan,
        &totals,
        u64::from(manifest.config().min_leaf_partition_entries()),
        u64::from(manifest.config().max_leaf_partition_entries()),
    );

    // Keep the sparse `(run, orig_shard)` index bounded within `memory_bytes / 4`
    // (8 bytes per pair). Fall back to $O(\text{coarse\_shards})$ on-demand scanning
    // if `scatter_units` is very large so `STAGE_LEAVES` never exceeds working memory.
    let pair_budget_bytes = (memory_budget_bytes / 4).max(64 * 1024);
    let pair_bytes = total_non_empty_pairs.saturating_mul(std::mem::size_of::<(u32, u32)>());
    if pair_bytes > pair_budget_bytes {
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
    }

    let mut by_dst: Vec<Vec<(u32, u32)>> = vec![Vec::new(); coarse_shards as usize];
    for run in 0..scatter_units {
        if run.is_multiple_of(64) {
            check()?;
        }
        let c = store.read_scatter_counts(run, coarse_shards as usize)?;
        for (orig, v) in c.into_iter().enumerate() {
            if v > 0 {
                let dst = remap[orig] as usize;
                by_dst[dst].push((run, orig as u32));
            }
        }
    }
    Ok(RemappedSources::Indexed(by_dst))
}

struct AcceptedRoundMoves {
    total_accepted: usize,
    has_cross_shard: bool,
    outbound: Vec<BTreeMap<usize, (u32, u32)>>,
    inbound_donors_by_dst: Vec<BTreeSet<u32>>,
}

fn arbitrate_round(
    store: &StageStore,
    round: u8,
    prop_counts: &[u64],
    manifest: &IndexManifest,
    plan: &ShardPlan,
    memory_budget_bytes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<AcceptedRoundMoves> {
    let heavy_shards = plan.light_shard_start as usize;
    let mut outbound = vec![BTreeMap::new(); heavy_shards];
    let mut inbound_donors_by_dst: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); heavy_shards];
    let mut total_accepted = 0_usize;
    let mut has_cross_shard = false;
    let min_leaf = manifest.config().min_leaf_partition_entries() as usize;
    let max_leaf = manifest.config().max_leaf_partition_entries() as usize;

    for heavy in &plan.heavy_trees {
        check()?;
        let start = heavy.shard_start as usize;
        let count = heavy.shard_count as usize;
        if prop_counts[start..start + count].iter().all(|&c| c == 0) {
            continue;
        }
        let mut shard_leaf_counts = Vec::with_capacity(count);
        let mut proposals = Vec::new();
        let mut used_mem = 0_usize;
        for local_s in 0..count {
            if local_s.is_multiple_of(32) {
                check()?;
            }
            let s_usize = start + local_s;
            let s = s_usize as u32;
            let centers = store.read_shard_centers(round, s, manifest)?;
            let l_counts: Vec<usize> = centers.into_iter().map(|(_, mc, _)| mc).collect();
            used_mem = used_mem.saturating_add(l_counts.len().saturating_mul(16));
            shard_leaf_counts.push(l_counts);

            let expected_props = *prop_counts.get(s_usize).ok_or_else(corrupt)?;
            if expected_props > 0 {
                let shard_props = store.read_proposals(round, s)?;
                if shard_props.len() as u64 != expected_props {
                    return Err(corrupt());
                }
                used_mem = used_mem.saturating_add(shard_props.len().saturating_mul(96));
                proposals.extend(shard_props);
            }
            if used_mem > memory_budget_bytes.max(64 * 1024) {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
        }

        let accepted = arbitrate_tree_proposals(
            heavy.shard_start,
            &shard_leaf_counts,
            proposals,
            min_leaf,
            max_leaf,
        )?;
        total_accepted += accepted.len();
        for p in accepted {
            let src_idx = p.src_shard as usize;
            let dst_idx = p.dst_shard as usize;
            if outbound
                .get_mut(src_idx)
                .ok_or_else(corrupt)?
                .insert(p.src_row_idx as usize, (p.dst_shard, p.dst_local_leaf))
                .is_some()
            {
                return Err(corrupt());
            }
            if p.src_shard != p.dst_shard {
                has_cross_shard = true;
                inbound_donors_by_dst
                    .get_mut(dst_idx)
                    .ok_or_else(corrupt)?
                    .insert(p.src_shard);
            }
        }
    }
    Ok(AcceptedRoundMoves {
        total_accepted,
        has_cross_shard,
        outbound,
        inbound_donors_by_dst,
    })
}

fn apply_round_shard(
    store: &StageStore,
    round: u8,
    shard_id: u32,
    manifest: &IndexManifest,
    plan: &ShardPlan,
    acc: &AcceptedRoundMoves,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    check()?;
    let moved_out = acc.outbound.get(shard_id as usize).ok_or_else(corrupt)?;
    let donors = acc
        .inbound_donors_by_dst
        .get(shard_id as usize)
        .ok_or_else(corrupt)?;

    let mut shard = store.take_shard_state(round, shard_id, manifest)?;
    if !moved_out.is_empty() || !donors.is_empty() {
        let kernel = kernel_for(manifest)?;
        let mut moved_in = Vec::new();
        for &donor_s in donors {
            check()?;
            store.take_outbound_slice(round, donor_s, shard_id, manifest, &mut moved_in)?;
        }
        apply_moves_to_shard(&kernel, shard_id, &mut shard, moved_out, moved_in)?;
    }
    store.put_shard_state(round + 1, shard_id, manifest, plan, shard, check)
}

// ============================================================================
// Collaborative `BuildUnit` Leasing & Progress Coordination
// ============================================================================

async fn open_stage_read_txn<B: Backend>(
    env: &StageEnv<B>,
) -> Result<crate::storage::ReadLogicalTxn<'static, B::ReadTxn<'_>>> {
    open_fenced_read(env.backend.as_ref(), &env.manifest, env.fence).await
}

async fn is_stage_complete<B: Backend>(
    env: &StageEnv<B>,
    stage: u8,
    unit_count: u32,
) -> Result<bool> {
    if unit_count == 0 {
        return Ok(true);
    }
    if env.distributed_workers <= 1 {
        return Ok(false);
    }
    let id = env.manifest.logical_index_id();
    let epoch = env.fence.epoch();
    let range = LogicalRange::build_units(id, stage);
    retry_read(&env.control, env.fence.operation(), env.retry, || {
        let range_ref = &range;
        async move {
            let mut rtxn = open_stage_read_txn(env).await?;
            let mut cursor = None;
            let mut seen_complete = 0_u32;
            let mut pages_on_txn = 0_usize;
            loop {
                if pages_on_txn >= 8 {
                    rtxn = open_stage_read_txn(env).await?;
                    pages_on_txn = 0;
                }
                let page = rtxn
                    .scan(
                        range_ref,
                        cursor.as_ref(),
                        ScanLimits {
                            item_limit: 1024,
                            byte_limit: 512 * 1024,
                        },
                    )
                    .await?;
                pages_on_txn += 1;
                for item in page.items() {
                    let LogicalKey::BuildUnit { unit, .. } = *item.key() else {
                        return Err(corrupt());
                    };
                    if unit >= unit_count {
                        return Err(corrupt());
                    }
                    let PersistentValue::BuildUnit(u) = item.value() else {
                        return Err(corrupt());
                    };
                    if u.epoch() != epoch {
                        return Err(Error::new(ErrorKind::BulkBuildSuperseded));
                    }
                    if !u.is_complete() {
                        return Ok(false);
                    }
                    seen_complete += 1;
                }
                cursor = page.into_next_cursor();
                if cursor.is_none() {
                    break;
                }
            }
            Ok(seen_complete == unit_count)
        }
    })
    .await
}

pub(crate) async fn drive_stage<B, F, Fut>(
    env: &StageEnv<B>,
    stage: u8,
    unit_count: u32,
    concurrency: usize,
    work: F,
) -> Result<Vec<UnitOutput>>
where
    B: Backend,
    F: Fn(u32, Option<UnitLease>) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<UnitOutput>> + Send + 'static,
{
    Ok(drive_stage_owned(env, stage, unit_count, concurrency, work)
        .await?
        .outputs)
}

async fn drive_stage_owned<B, F, Fut>(
    env: &StageEnv<B>,
    stage: u8,
    unit_count: u32,
    concurrency: usize,
    work: F,
) -> Result<StageOutcome>
where
    B: Backend,
    F: Fn(u32, Option<UnitLease>) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<UnitOutput>> + Send + 'static,
{
    if unit_count == 0 {
        return Ok(StageOutcome {
            outputs: Vec::new(),
            owns_reclaim: env.distributed_workers == 1,
        });
    }
    let work = Arc::new(work);
    let worker_conc = concurrency.max(1).min(unit_count as usize);

    if env.distributed_workers == 1 {
        let next_unit = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let mut tasks = tokio::task::JoinSet::<Result<Vec<(u32, UnitOutput)>>>::new();
        for _ in 0..worker_conc {
            let counter = Arc::clone(&next_unit);
            let env_c = env.clone();
            let work_c = Arc::clone(&work);
            tasks.spawn(async move {
                let task_token = non_zero_token()?;
                let mut local_done = Vec::new();
                loop {
                    crate::runtime::check_control(&env_c.control)?;
                    let u = counter.fetch_add(1, Ordering::SeqCst);
                    if u >= unit_count {
                        return Ok(local_done);
                    }
                    let persist_unit = env_c.persists_single_worker();
                    if persist_unit
                        && let Some(done) = read_completed_unit(&env_c, stage, u).await?
                    {
                        local_done.push((u, done));
                        continue;
                    }
                    let out = work_c(u, None).await?;
                    if persist_unit {
                        let unit_lease = UnitLease {
                            stage,
                            unit: u,
                            owner: task_token,
                            lock: Arc::new(tokio::sync::RwLock::new(())),
                        };
                        let _ = complete_unit(&env_c, &unit_lease, out, false).await?;
                    }
                    local_done.push((u, out));
                }
            });
        }
        let mut results = Vec::with_capacity(unit_count as usize);
        while let Some(res) = tasks.join_next().await {
            results.extend(res.map_err(|e| Error::with_source(ErrorKind::Other, e))??);
        }
        results.sort_unstable_by_key(|(u, _)| *u);
        return Ok(StageOutcome {
            outputs: results.into_iter().map(|(_, uo)| uo).collect(),
            owns_reclaim: true,
        });
    }

    let mut completed: Vec<Option<UnitOutput>> = vec![None; unit_count as usize];
    let mut prefix_done = 0_u32;
    let wave_cap = (worker_conc * 4).max(8);
    let completed_unit_zero = Arc::new(AtomicBool::new(false));

    loop {
        crate::runtime::check_control(&env.control)?;
        let claimable =
            scan_stage_status(env, stage, unit_count, &mut prefix_done, &mut completed).await?;
        if prefix_done == unit_count {
            let outputs = completed
                .into_iter()
                .map(|u| u.ok_or_else(corrupt))
                .collect::<Result<Vec<_>>>()?;
            return Ok(StageOutcome {
                outputs,
                owns_reclaim: completed_unit_zero.load(Ordering::Relaxed),
            });
        }
        if claimable.is_empty() {
            tokio::time::sleep(Duration::from_millis(25)).await;
            continue;
        }

        let mut jitter = [0_u8; 4];
        let _ = getrandom::fill(&mut jitter);
        let offset = (u32::from_le_bytes(jitter) as usize) % claimable.len();
        let mut ordered = Vec::with_capacity(claimable.len().min(wave_cap));
        for &u in claimable[offset..].iter().chain(&claimable[..offset]) {
            ordered.push(u);
            if ordered.len() == wave_cap {
                break;
            }
        }

        let claimable_len = ordered.len();
        let queue = Arc::new(Mutex::new(ordered.into_iter()));
        let mut tasks = tokio::task::JoinSet::<Result<()>>::new();
        for _ in 0..worker_conc.min(claimable_len) {
            let q = Arc::clone(&queue);
            let env_c = env.clone();
            let work_c = Arc::clone(&work);
            let unit_zero_flag = Arc::clone(&completed_unit_zero);
            tasks.spawn(async move {
                let task_token = non_zero_token()?;
                loop {
                    crate::runtime::check_control(&env_c.control)?;
                    let Some(unit) = lock_mutex(&q).next() else {
                        return Ok(());
                    };
                    let Some(initial_exp) = try_claim_unit(&env_c, stage, unit, task_token).await?
                    else {
                        continue;
                    };
                    let unit_lease = UnitLease {
                        stage,
                        unit,
                        owner: task_token,
                        lock: Arc::new(tokio::sync::RwLock::new(())),
                    };
                    let outcome = async {
                        let out = run_with_unit_heartbeat(
                            &env_c,
                            &unit_lease,
                            initial_exp,
                            work_c(unit, Some(unit_lease.clone())),
                        )
                        .await?;
                        complete_unit(&env_c, &unit_lease, out, true).await
                    }
                    .await;
                    match outcome {
                        Ok(won_completion) => {
                            if unit == 0 && won_completion {
                                unit_zero_flag.store(true, Ordering::Relaxed);
                            }
                        }
                        Err(e) if e.kind() == ErrorKind::Corruption => return Err(e),
                        Err(e) if e.kind() == ErrorKind::BulkBuildSuperseded => {
                            let _ = read_completed_unit(&env_c, stage, unit).await?;
                        }
                        Err(e) => {
                            if read_completed_unit(&env_c, stage, unit).await?.is_some() {
                                continue;
                            }
                            return Err(e);
                        }
                    }
                }
            });
        }
        while let Some(res) = tasks.join_next().await {
            res.map_err(|e| Error::with_source(ErrorKind::Other, e))??;
        }
    }
}

async fn read_completed_unit<B: Backend>(
    env: &StageEnv<B>,
    stage: u8,
    unit: u32,
) -> Result<Option<UnitOutput>> {
    let id = env.manifest.logical_index_id();
    let epoch = env.fence.epoch();
    retry_read(
        &env.control,
        env.fence.operation(),
        env.retry,
        || async move {
            let mut rtxn = open_stage_read_txn(env).await?;
            match rtxn
                .get(LogicalKey::BuildUnit {
                    index: id,
                    stage,
                    unit,
                })
                .await?
            {
                Some(PersistentValue::BuildUnit(u)) if u.epoch() == epoch => {
                    Ok(UnitOutput::from_completed(&u))
                }
                _ => Ok(None),
            }
        },
    )
    .await
}

async fn scan_stage_status<B: Backend>(
    env: &StageEnv<B>,
    stage: u8,
    unit_count: u32,
    prefix_done: &mut u32,
    completed: &mut [Option<UnitOutput>],
) -> Result<Vec<u32>> {
    let id = env.manifest.logical_index_id();
    let epoch = env.fence.epoch();
    let from_unit = *prefix_done;
    if from_unit >= unit_count {
        return Ok(Vec::new());
    }
    let range = LogicalRange::build_units_from(id, stage, from_unit);
    let (newly_done, claimable) =
        retry_read(&env.control, env.fence.operation(), env.retry, || {
            let range_ref = &range;
            async move {
                let now = now_ms()?;
                let mut rtxn = open_stage_read_txn(env).await?;
                let mut cursor = None;
                let mut next_expected = from_unit;
                let mut newly_done: Vec<(u32, UnitOutput)> = Vec::new();
                let mut claimable = Vec::new();
                let mut pages_on_txn = 0_usize;
                loop {
                    if pages_on_txn >= 8 {
                        rtxn = open_stage_read_txn(env).await?;
                        pages_on_txn = 0;
                    }
                    let page = rtxn
                        .scan(
                            range_ref,
                            cursor.as_ref(),
                            ScanLimits {
                                item_limit: 1024,
                                byte_limit: 512 * 1024,
                            },
                        )
                        .await?;
                    pages_on_txn += 1;
                    for item in page.items() {
                        let LogicalKey::BuildUnit { unit, .. } = *item.key() else {
                            return Err(corrupt());
                        };
                        if unit < next_expected || unit >= unit_count {
                            return Err(corrupt());
                        }
                        // Absent BuildUnit keys in `[0..unit_count)` are implicitly unclaimed.
                        claimable.extend(next_expected..unit);
                        let PersistentValue::BuildUnit(u) = item.value() else {
                            return Err(corrupt());
                        };
                        if u.epoch() != epoch {
                            return Err(Error::new(ErrorKind::BulkBuildSuperseded));
                        }
                        if let Some(done) = UnitOutput::from_completed(u) {
                            newly_done.push((unit, done));
                        } else if !u.is_active_lease(now) {
                            claimable.push(unit);
                        }
                        next_expected = unit + 1;
                    }
                    cursor = page.into_next_cursor();
                    if cursor.is_none() {
                        break;
                    }
                }
                claimable.extend(next_expected..unit_count);
                Ok((newly_done, claimable))
            }
        })
        .await?;

    for (unit, uo) in newly_done {
        if let Some(slot) = completed.get_mut(unit as usize)
            && slot.is_none()
        {
            *slot = Some(uo);
        }
    }
    while (*prefix_done as usize) < completed.len() && completed[*prefix_done as usize].is_some() {
        *prefix_done += 1;
    }
    Ok(claimable)
}

async fn try_claim_unit<B: Backend>(
    env: &StageEnv<B>,
    stage: u8,
    unit: u32,
    owner: [u8; 32],
) -> Result<Option<u64>> {
    let id = env.manifest.logical_index_id();
    let epoch = env.fence.epoch();
    let op = env.fence.operation();
    let ukey = LogicalKey::BuildUnit {
        index: id,
        stage,
        unit,
    };
    let res = retry_raw_write(&env.control, op, env.retry, || {
        let ukey = ukey.clone();
        async move {
            let prepared = async {
                let mut txn = env
                    .begin_fenced_txn(Some(ukey.clone()), std::iter::empty())
                    .await?;
                let now = now_ms()?;
                match txn.get_for_update(ukey.clone()).await? {
                    None => {}
                    Some(PersistentValue::BuildUnit(u)) if u.epoch() != epoch => {
                        return Err(Error::new(ErrorKind::BulkBuildSuperseded));
                    }
                    Some(PersistentValue::BuildUnit(BuildUnit::Complete { .. })) => {
                        txn.rollback().await;
                        return Ok((None, None));
                    }
                    Some(PersistentValue::BuildUnit(BuildUnit::Leased {
                        owner: cur_owner,
                        expires_ms,
                        ..
                    })) => {
                        if cur_owner == owner {
                            txn.rollback().await;
                            return Ok((None, Some(expires_ms)));
                        }
                        if expires_ms > now {
                            txn.rollback().await;
                            return Ok((None, None));
                        }
                    }
                    _ => return Err(corrupt()),
                }
                let exp = expiry(env.unit_lease)?;
                let leased = BuildUnit::Leased {
                    epoch,
                    owner,
                    expires_ms: exp,
                };
                txn.put(ukey, PersistentValue::BuildUnit(leased)).await?;
                Ok((Some(txn), Some(exp)))
            }
            .await;
            commit_raw_prepared(prepared).await
        }
    })
    .await;
    match res {
        Ok(exp_opt) => Ok(exp_opt),
        Err(e) if e.kind() == ErrorKind::ContentionExhausted => Ok(None),
        Err(e) => Err(e),
    }
}

async fn run_with_unit_heartbeat<B: Backend, Fut>(
    env: &StageEnv<B>,
    lease: &UnitLease,
    initial_expires_ms: u64,
    work: Fut,
) -> Result<UnitOutput>
where
    Fut: std::future::Future<Output = Result<UnitOutput>>,
{
    let tick = (env.unit_lease / 3).max(Duration::from_millis(5));
    let renewals = async {
        let mut confirmed_expires_ms = initial_expires_ms;
        let mut timer = tokio::time::interval(tick);
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        timer.tick().await;
        loop {
            timer.tick().await;
            if let Err(e) = renew_unit(env, lease, &mut confirmed_expires_ms).await {
                break Err(e);
            }
        }
    };
    tokio::select! {
        res = work => res,
        res = renewals => res,
    }
}

async fn renew_unit<B: Backend>(
    env: &StageEnv<B>,
    lease: &UnitLease,
    confirmed_expires_ms: &mut u64,
) -> Result<()> {
    let lock_wait = (env.unit_lease / 6).clamp(Duration::from_millis(5), Duration::from_secs(2));
    let _guard = tokio::time::timeout(lock_wait, lease.lock.write())
        .await
        .ok();
    let id = env.manifest.logical_index_id();
    let epoch = env.fence.epoch();
    let ukey = LogicalKey::BuildUnit {
        index: id,
        stage: lease.stage,
        unit: lease.unit,
    };
    let outcome = async {
        let mut txn = env
            .begin_fenced_txn(Some(ukey.clone()), std::iter::empty())
            .await?;
        match txn.get_for_update(ukey.clone()).await? {
            Some(PersistentValue::BuildUnit(BuildUnit::Leased {
                epoch: u_epoch,
                owner,
                expires_ms,
            })) if u_epoch == epoch && owner == lease.owner => {
                let next_exp = expires_ms.max(expiry(env.unit_lease)?);
                txn.put(
                    ukey,
                    PersistentValue::BuildUnit(BuildUnit::Leased {
                        epoch,
                        owner,
                        expires_ms: next_exp,
                    }),
                )
                .await?;
                txn.commit().await?;
                Ok(next_exp)
            }
            _ => Err(Error::new(ErrorKind::BulkBuildSuperseded)),
        }
    }
    .await;

    match outcome {
        Ok(next_exp) => {
            *confirmed_expires_ms = (*confirmed_expires_ms).max(next_exp);
            Ok(())
        }
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::RetryableAbort | ErrorKind::CommitOutcomeUnknown
            ) =>
        {
            if now_ms()? < *confirmed_expires_ms {
                Ok(())
            } else {
                Err(e)
            }
        }
        Err(e) => Err(e),
    }
}

async fn complete_unit<B: Backend>(
    env: &StageEnv<B>,
    lease: &UnitLease,
    out: UnitOutput,
    require_owner: bool,
) -> Result<bool> {
    let id = env.manifest.logical_index_id();
    let epoch = env.fence.epoch();
    let ukey = LogicalKey::BuildUnit {
        index: id,
        stage: lease.stage,
        unit: lease.unit,
    };
    retry_raw_write(&env.control, env.fence.operation(), env.retry, || async {
        let _lease_guard = lease.lock.write().await;
        let prepared = async {
            let mut txn = env
                .begin_fenced_txn(Some(ukey.clone()), std::iter::empty())
                .await?;

            match txn.get_for_update(ukey.clone()).await? {
                Some(PersistentValue::BuildUnit(BuildUnit::Complete {
                    epoch: u_epoch,
                    owner,
                    ..
                })) if u_epoch == epoch => {
                    txn.rollback().await;
                    // Return true on idempotent retry if this task's token won completion.
                    return Ok((None, owner == lease.owner));
                }
                Some(PersistentValue::BuildUnit(BuildUnit::Leased {
                    epoch: u_epoch,
                    owner,
                    expires_ms,
                })) if u_epoch == epoch && (!require_owner || owner == lease.owner) => {
                    let completed = out.into_completed(epoch, lease.owner, expires_ms);
                    txn.put(ukey.clone(), PersistentValue::BuildUnit(completed))
                        .await?;
                }
                None if !require_owner => {
                    let completed = out.into_completed(epoch, lease.owner, 0);
                    txn.put(ukey.clone(), PersistentValue::BuildUnit(completed))
                        .await?;
                }
                Some(PersistentValue::BuildUnit(_)) | None => {
                    return Err(Error::new(ErrorKind::BulkBuildSuperseded));
                }
                _ => return Err(corrupt()),
            }
            Ok((Some(txn), true))
        }
        .await;
        commit_raw_prepared(prepared).await
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bulk::sharded::{AssignedLeafKey, ShardLeaf, TreePlanEntry};

    fn test_manifest() -> IndexManifest {
        let config = crate::api::IndexConfig::new(2, crate::api::Metric::L2).unwrap();
        IndexManifest::new(
            crate::storage::values::IndexLifecycle::Building,
            crate::api::LogicalIndexId::new(1).unwrap(),
            config,
            [9; 32],
            Vec::new(),
        )
        .unwrap()
    }

    #[test]
    fn memory_store_shares_arc_shards_without_cloning_and_loads_bucket_locations() {
        let manifest = test_manifest();
        let store = StageStore::Memory(MemoryStore::new(1, 2, 1, 1, 1));
        let tk = TreeKey::encode(&[], &[]).unwrap();
        let mut rows = ShardRows::new(2);
        rows.push(
            tk.clone(),
            Bytes::from_static(b"a"),
            Box::new([]),
            &[1.0, 0.0],
        );
        rows.push(
            tk.clone(),
            Bytes::from_static(b"z"),
            Box::new([]),
            &[0.0, 1.0],
        );
        let centroid = PartitionCentroid::with_dispersion(vec![0.5, 0.5], 0.0).unwrap();
        let state = ShardState {
            rows,
            leaves: vec![ShardLeaf {
                tree_key: tk.clone(),
                centroid,
                members: vec![0, 1],
            }],
        };

        let plan = ShardPlan {
            id_bounds: vec![Bytes::from_static(b"m")],
            heavy_trees: Vec::new(),
            light_shard_start: 0,
            light_shard_count: 1,
            total_shards: 1,
            target_shard_rows: 16,
            max_halo_leaves: 16,
        };
        store
            .put_shard_state(0, 0, &manifest, &plan, state, &|| Ok(()))
            .unwrap();
        let shared_a = store.read_shard_state(0, 0, &manifest).unwrap();
        let shared_b = store.read_shard_state(0, 0, &manifest).unwrap();
        assert!(Arc::ptr_eq(&shared_a, &shared_b));
        drop(shared_a);
        drop(shared_b);

        let leaf_plan = LeafPlan {
            scatter_records: 2,
            final_round: 0,
            tree_buckets: 1,
            assigned: vec![vec![AssignedLeafKey {
                tree_id: 0,
                partition_key: PartitionKey::new(1).unwrap(),
                is_single_leaf_root: true,
            }]],
            trees: vec![TreePlanEntry {
                tree_bucket: 0,
                tree_key: tk,
                total_leaves: 1,
            }],
        };

        let b0 = store
            .load_bucket_locations(0, &leaf_plan, &plan, &|| Ok(()))
            .unwrap();
        let b1 = store
            .load_bucket_locations(1, &leaf_plan, &plan, &|| Ok(()))
            .unwrap();
        assert_eq!(b0.len(), 1);
        assert_eq!(b0[0].0.as_ref(), b"a");
        assert_eq!(b1.len(), 1);
        assert_eq!(b1[0].0.as_ref(), b"z");

        let owned = store.take_shard_state(0, 0, &manifest).unwrap();
        assert_eq!(owned.rows.rows.len(), 2);
        assert_eq!(
            store
                .read_shard_state(0, 0, &manifest)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn disk_reclaim_is_single_owner_and_propagates_real_io_errors_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let quota = Arc::new(ScratchQuota::new(4096));
        let store = DiskStore {
            epoch: 1,
            dir: dir.path().to_path_buf(),
            quota: Arc::clone(&quota),
        };
        let plan = ShardPlan {
            id_bounds: Vec::new(),
            heavy_trees: Vec::new(),
            light_shard_start: 0,
            light_shard_count: 1,
            total_shards: 1,
            target_shard_rows: 16,
            max_halo_leaves: 16,
        };
        let ids0 = dir.path().join(store.ids_key(0));
        write_checksummed_bytes(&ids0, b"payload", &quota, &|| Ok(())).unwrap();
        assert!(ids0.exists());

        // Non-owning collaborative peer releases local quota tracking without unlinking the file.
        store
            .reclaim(
                &ReclaimStage::ScatterIds { scatter_units: 1 },
                &plan,
                true,
                false,
            )
            .unwrap();
        assert!(ids0.exists());

        // Single owner removes the file cleanly (and tolerates sparse missing files).
        store
            .reclaim(
                &ReclaimStage::ScatterIds { scatter_units: 2 },
                &plan,
                true,
                true,
            )
            .unwrap();
        assert!(!ids0.exists());

        // Attempting to unlink a directory fails closed instead of swallowing `Err(_)`.
        let subdir = dir.path().join("not-a-file.bin");
        fs::create_dir(&subdir).unwrap();
        let err =
            remove_scratch_files(dir.path(), &quota, &["not-a-file.bin".to_string()]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Backend);
    }
}
