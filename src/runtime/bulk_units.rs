//! Shared execution of Bulk Build Units over typed inputs and fenced commit lanes.
//!
//! Each unit kind is one function here, used verbatim by the local driver (typed inputs from
//! its `ShuffleStore`) and by the public `emit_shard` / `emit_tree_top` / `emit_records`
//! primitives (inputs decoded from plain row shuffles and typed boundary tokens). A unit reads
//! its inputs through [`UnitSource`], hands derived outputs to [`UnitSink`], streams its
//! serving KVs into a [`ChunkCommitSender`], and returns a [`UnitTally`] that becomes its Unit
//! Receipt once every chunk committed.
//!
//! Every attempt of one unit writes the same KV set with the same bytes: keys come from the
//! Shard Map's bit-partitioned key slices, and every algorithm here is deterministic under
//! any parallelism.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::api::{
    BulkWorkerOptions, Error, ErrorKind, OperationOptions, PartitionKey, Record, Result, TreeId,
};
use crate::bulk::receipt::UnitTally;
use crate::bulk::sharded::{
    BucketLocations, BuiltShard, InternalNodePlan, ShardLeaf, ShardRows, ShardTreeOwnership,
    UpperTreeParams, build_shard_leaves_with_parallelism, encode_upper_tree_nodes, leaf_parent_map,
    plan_shard_level2, plan_upper_levels, shard_locations_by_bucket, stream_leaf_slice,
};
use crate::bulk::spill::SortedSpillRecords;
use crate::bulk::stage::{
    LIGHT_TREE_ID_STRIDE, SHARD_KEY_STRIDE, ShardMap, ShardRole, TREE_TOP_KEY_BASE, UnitKind,
    heavy_tree_id, light_tree_id, shard_key_base,
};
use crate::observe::labels::Operation;
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::backend::{AdmissionBudget, Backend, BulkRun, HardLimits, WriteTxn};
use crate::storage::bulk_emit::{EmittedBatch, RecordBatchEmitter, TreeBatchEmitter};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    IndexManifest, PersistentValue, UnitAttempt, expect_unit_attempt, source,
};
use crate::storage::{LogicalRange, WriteLogicalTxn};

use super::{
    BulkContext, CpuAdmission, MAX_WRITER_LANES, RetryPolicy, UnknownCommit, WriteFence,
    check_txn_fence, commit_raw_prepared, corrupt, effective_budget, retry_raw_write,
    retry_raw_write_with,
};

/// Maximum internal nodes encoded together in one upper-tree batch.
const UPPER_NODE_BATCH: usize = 64;

/// Maximum child entries encoded together in one upper-tree batch, bounding peak
/// intermediate KV memory even when internal partitions are full.
const UPPER_BATCH_CHILDREN: usize = 4_096;

// ============================================================================
// Fenced commit lanes
// ============================================================================

/// Backend, fence, and admission context shared by the units of one epoch in one process.
pub(crate) struct StageEnv<B: Backend> {
    pub backend: Arc<B>,
    pub control: OperationOptions,
    /// Lanes of each [`ChunkCommitPipeline`]. Each lane commits one chunk at a time, and
    /// the pipelines sharing one `StageEnv` run one after another, so this bounds its
    /// concurrent chunk commits.
    pub writer_lanes: usize,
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
            admission: self.admission.clone(),
            manifest: self.manifest.clone(),
            fence: self.fence,
            budget: self.budget,
            retry: self.retry,
        }
    }
}

impl<B: Backend> StageEnv<B> {
    /// Binds the units of `fence`'s epoch to `bulk`'s backend under `options`' transaction
    /// budget and writer-lane count.
    pub(crate) fn new(
        bulk: &BulkContext<'_, B>,
        manifest: &IndexManifest,
        fence: WriteFence,
        options: &BulkWorkerOptions,
    ) -> Result<Self> {
        let budget = effective_budget(
            bulk.backend().admission_budget(),
            options.max_txn_mutations,
            options.max_txn_bytes,
        )?;
        let writer_lanes = options.parallelism.clamp(1, MAX_WRITER_LANES);
        Ok(Self {
            backend: bulk.backend(),
            control: bulk.options().clone(),
            writer_lanes,
            admission: bulk.cpu_admission(),
            manifest: manifest.clone(),
            fence,
            budget,
            retry: bulk.retry(),
        })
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

    /// Opens an index-bound write transaction that conflict-protects the writer fence
    /// `(Manifest, BuildState)` plus `UnitAttempt(unit) == attempt`.
    async fn begin_fenced_txn(
        &self,
        unit: u32,
        attempt: u64,
    ) -> Result<WriteLogicalTxn<'_, B::WriteTxn<'_>>> {
        let id = self.manifest.logical_index_id();
        let attempt_key = LogicalKey::UnitAttempt { index: id, unit };
        let expected_attempt = UnitAttempt::new(attempt)?;
        let raw = self.backend.begin_write().await?;
        let mut txn = WriteLogicalTxn::for_index(
            raw,
            &self.manifest,
            self.backend.hard_limits(),
            self.budget,
        );
        txn.warm_for_update(vec![
            LogicalKey::Manifest(id),
            LogicalKey::BuildState(id),
            attempt_key.clone(),
        ])
        .await?;
        check_txn_fence(&mut txn, &self.manifest, self.fence).await?;
        let current = expect_unit_attempt(txn.get_for_update(attempt_key).await?)?;
        if current != Some(expected_attempt) {
            return Err(Error::new(ErrorKind::BulkBuildSuperseded));
        }
        Ok(txn)
    }

    /// Commits one sorted batch (either a bounded `put_sorted_run` chunk or a
    /// backend-staged [`Backend::BulkRun`]) fenced on `(Manifest, BuildState, UnitAttempt)`.
    ///
    /// Chunk commits retry unknown outcomes (idempotent under a fixed attempt);
    /// staged bulk runs propagate `CommitOutcomeUnknown` because native file
    /// ingestion may already have moved/consumed the staged file.
    async fn commit_item(&self, item: CommitItem<B::BulkRun>) -> Result<()> {
        let (unit, attempt) = (item.unit, item.attempt);
        match item.payload {
            EmittedBatch::Chunk(kvs) => {
                let chunk_ref = kvs.as_slice();
                retry_raw_write(
                    &self.control,
                    Operation::RunBulkBuild,
                    self.retry,
                    || async {
                        let prepared = async {
                            let mut txn = self.begin_fenced_txn(unit, attempt).await?;
                            txn.apply_sorted_blind_puts(chunk_ref).await?;
                            Ok((Some(txn), ()))
                        }
                        .await;
                        commit_raw_prepared(prepared).await
                    },
                )
                .await
            }
            EmittedBatch::BulkRun(run) => {
                let run_ref = &run;
                retry_raw_write_with(
                    &self.control,
                    Operation::RunBulkBuild,
                    self.retry,
                    UnknownCommit::Propagate,
                    || async {
                        let prepared = async {
                            let mut txn = self.begin_fenced_txn(unit, attempt).await?;
                            txn.ingest_bulk_run(run_ref).await?;
                            Ok((Some(txn), ()))
                        }
                        .await;
                        commit_raw_prepared(prepared).await
                    },
                )
                .await
            }
        }
    }

    /// Fails fast when the writer grant's `(Manifest, BuildState)` fence no longer holds,
    /// before a unit runs expensive clustering or planning.
    pub(crate) async fn check_fence(&self) -> Result<()> {
        let id = self.manifest.logical_index_id();
        let raw = self.backend.begin_write().await?;
        let mut txn = WriteLogicalTxn::for_index(
            raw,
            &self.manifest,
            self.backend.hard_limits(),
            self.budget,
        );
        txn.warm_for_update(vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)])
            .await?;
        check_txn_fence(&mut txn, &self.manifest, self.fence).await?;
        txn.rollback().await;
        Ok(())
    }

    /// Claims a fresh monotonic attempt for `unit` under `self.fence`, clearing any
    /// partial or prior-attempt KVs in `unit`'s disjoint key slice when `attempt > 1`.
    ///
    /// On the first attempt (`UnitAttempt(unit)` absent -> `1`), no KVs exist in the
    /// unit's slice, so the attempt installs with zero clears. On any retry (`>= 2`),
    /// clearing packs as many slice clear operations as fit `self.budget` into the
    /// bump transaction and spills any remainder into follow-up transactions guarded by
    /// `UnitAttempt(unit) == attempt`.
    pub(crate) async fn begin_unit_attempt(
        &self,
        map: &ShardMap,
        heavy_trees: &[TreeKey],
        unit: u32,
    ) -> Result<u64> {
        let spec = map.unit(unit)?;
        let clear_ops = unit_clear_ops(&self.manifest, map, heavy_trees, spec.kind)?;
        let id = self.manifest.logical_index_id();
        let attempt_key = LogicalKey::UnitAttempt { index: id, unit };
        let clear_ops_ref = clear_ops.as_slice();
        let attempt_key_ref = &attempt_key;

        // Txn 1: verify fence, bump `UnitAttempt(unit)`, and pack as many clear ops as
        // fit `self.budget` when `attempt > 1`.
        let (attempt, cleared) = retry_raw_write(
            &self.control,
            Operation::RunBulkBuild,
            self.retry,
            || async {
                let prepared = async {
                    let raw = self.backend.begin_write().await?;
                    let mut txn = WriteLogicalTxn::for_index(
                        raw,
                        &self.manifest,
                        self.backend.hard_limits(),
                        self.budget,
                    );
                    txn.warm_for_update(vec![
                        LogicalKey::Manifest(id),
                        LogicalKey::BuildState(id),
                        attempt_key_ref.clone(),
                    ])
                    .await?;
                    check_txn_fence(&mut txn, &self.manifest, self.fence).await?;
                    let current =
                        expect_unit_attempt(txn.get_for_update(attempt_key_ref.clone()).await?)?;
                    let next = match current {
                        None => 1_u64,
                        Some(cur) => cur
                            .get()
                            .checked_add(1)
                            .ok_or_else(|| Error::new(ErrorKind::IdExhausted))?,
                    };
                    txn.put(
                        attempt_key_ref.clone(),
                        PersistentValue::UnitAttempt(UnitAttempt::new(next)?),
                    )
                    .await?;
                    let mut idx = 0_usize;
                    if next > 1 {
                        while idx < clear_ops_ref.len()
                            && can_apply_clear_op(&txn, &clear_ops_ref[idx])
                        {
                            apply_clear_op(&mut txn, &clear_ops_ref[idx]).await?;
                            idx += 1;
                        }
                    } else {
                        idx = clear_ops_ref.len();
                    }
                    Ok((Some(txn), (next, idx)))
                }
                .await;
                commit_raw_prepared(prepared).await
            },
        )
        .await?;

        // Txns 2..M: finish any remaining clear ops (e.g. a Light shard with many
        // interior heavy keys or tight worker transaction limits), guarded by
        // `UnitAttempt(unit) == attempt`.
        let mut cursor = cleared;
        while cursor < clear_ops.len() {
            let start = cursor;
            cursor = retry_raw_write(
                &self.control,
                Operation::RunBulkBuild,
                self.retry,
                || async {
                    let prepared = async {
                        let mut txn = self.begin_fenced_txn(unit, attempt).await?;
                        let mut idx = start;
                        while idx < clear_ops_ref.len()
                            && (idx == start || can_apply_clear_op(&txn, &clear_ops_ref[idx]))
                        {
                            apply_clear_op(&mut txn, &clear_ops_ref[idx]).await?;
                            idx += 1;
                        }
                        Ok((Some(txn), idx))
                    }
                    .await;
                    commit_raw_prepared(prepared).await
                },
            )
            .await?;
        }
        Ok(attempt)
    }
}

/// One disjoint key or range clear operation belonging to a Build Unit's retry cleanup.
enum UnitClearOp {
    Delete(LogicalKey),
    ClearRange(LogicalRange),
}

fn can_apply_clear_op<T: WriteTxn>(txn: &WriteLogicalTxn<'_, T>, op: &UnitClearOp) -> bool {
    match op {
        UnitClearOp::Delete(key) => txn.can_delete(key),
        UnitClearOp::ClearRange(range) => txn.can_clear_range(range),
    }
}

async fn apply_clear_op<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    op: &UnitClearOp,
) -> Result<()> {
    match op {
        UnitClearOp::Delete(key) => txn.delete(key.clone()).await,
        UnitClearOp::ClearRange(range) => txn.clear_range(range).await,
    }
}

/// Computes the exact, pairwise-disjoint serving clear operations covering every key
/// `kind` may write without touching any sibling unit or interior heavy tree.
fn unit_clear_ops(
    manifest: &IndexManifest,
    map: &ShardMap,
    heavy_trees: &[TreeKey],
    kind: UnitKind,
) -> Result<Vec<UnitClearOp>> {
    let index = manifest.logical_index_id();
    match kind {
        UnitKind::EmitShard { shard } => match map.shard_role(shard)? {
            ShardRole::MultiShardHeavy { tree, .. } => {
                let tid = heavy_tree_id(tree)?;
                let base = shard_key_base(shard);
                let end = base.checked_add(SHARD_KEY_STRIDE).ok_or_else(corrupt)?;
                Ok(vec![
                    UnitClearOp::ClearRange(LogicalRange::leaf_counter_pk_slice(
                        manifest,
                        tid,
                        base,
                        Some(end),
                    )?),
                    UnitClearOp::ClearRange(LogicalRange::partition_pk_slice(
                        manifest,
                        tid,
                        base,
                        Some(end),
                    )?),
                ])
            }
            ShardRole::HeavySingleShard { tree } => {
                let tid = heavy_tree_id(tree)?;
                let tk = heavy_trees.get(tree as usize).ok_or_else(corrupt)?;
                Ok(vec![
                    UnitClearOp::ClearRange(LogicalRange::tree_leaf_counters(manifest, tid)?),
                    UnitClearOp::Delete(LogicalKey::TreeManifest {
                        index,
                        tree_key: tk.clone(),
                    }),
                    UnitClearOp::Delete(LogicalKey::TreeReverse {
                        index,
                        tree_id: tid,
                    }),
                    UnitClearOp::ClearRange(LogicalRange::tree_partitions(manifest, tid)?),
                ])
            }
            ShardRole::Light => {
                if manifest.is_zero_tree_key() {
                    let empty = TreeKey::encode(&[], &[]).map_err(|_| corrupt())?;
                    return Ok(vec![
                        UnitClearOp::ClearRange(LogicalRange::tree_leaf_counters(
                            manifest,
                            TreeId::INITIAL,
                        )?),
                        UnitClearOp::Delete(LogicalKey::TreeManifest {
                            index,
                            tree_key: empty,
                        }),
                        UnitClearOp::Delete(LogicalKey::TreeReverse {
                            index,
                            tree_id: TreeId::INITIAL,
                        }),
                        UnitClearOp::ClearRange(LogicalRange::tree_partitions(
                            manifest,
                            TreeId::INITIAL,
                        )?),
                    ]);
                }
                let start_tid = light_tree_id(shard, 0)?.get();
                let end_tid = start_tid
                    .checked_add(LIGHT_TREE_ID_STRIDE)
                    .ok_or_else(corrupt)?;
                let bounds = map.light_shard_bounds(shard)?;
                let excluded: Vec<&[u8]> = map
                    .heavy_trees_in_bounds(bounds)
                    .iter()
                    .map(|h| h.tree_key.as_ref())
                    .collect();
                let mut ops = Vec::with_capacity(3 + excluded.len() + 1);
                ops.push(UnitClearOp::ClearRange(
                    LogicalRange::tree_id_leaf_counters(manifest, start_tid, end_tid)?,
                ));
                ops.push(UnitClearOp::ClearRange(LogicalRange::tree_id_reverses(
                    manifest, start_tid, end_tid,
                )?));
                ops.push(UnitClearOp::ClearRange(LogicalRange::tree_id_partitions(
                    manifest, start_tid, end_tid,
                )?));
                for range in
                    LogicalRange::tree_manifest_excluded(manifest, bounds.lo, bounds.hi, &excluded)
                {
                    ops.push(UnitClearOp::ClearRange(range));
                }
                Ok(ops)
            }
        },
        UnitKind::EmitTreeTop { tree } => {
            let tid = heavy_tree_id(tree)?;
            let tk = heavy_trees.get(tree as usize).ok_or_else(corrupt)?;
            Ok(vec![
                UnitClearOp::Delete(LogicalKey::TreeManifest {
                    index,
                    tree_key: tk.clone(),
                }),
                UnitClearOp::Delete(LogicalKey::TreeReverse {
                    index,
                    tree_id: tid,
                }),
                UnitClearOp::ClearRange(LogicalRange::partition(
                    manifest,
                    tid,
                    PartitionKey::INITIAL_ROOT,
                )?),
                UnitClearOp::ClearRange(LogicalRange::partition_pk_slice(
                    manifest,
                    tid,
                    TREE_TOP_KEY_BASE,
                    None,
                )?),
            ])
        }
        UnitKind::EmitRecords { bucket } => {
            let bucket = bucket as usize;
            if bucket >= map.bucket_ids().len() {
                return Err(corrupt());
            }
            let id_bounds = map.id_bounds();
            let start = bucket.checked_sub(1).and_then(|i| id_bounds.get(i));
            let end = id_bounds.get(bucket);
            Ok(vec![UnitClearOp::ClearRange(
                LogicalRange::record_group_slice(manifest, start, end)?,
            )])
        }
    }
}

/// One pre-sorted serving batch carrying the `(unit, attempt)` fence its commit lane enforces.
struct CommitItem<R> {
    unit: u32,
    attempt: u64,
    payload: EmittedBatch<R>,
}

/// Bounded producer handle pushing pre-sorted KV chunks or staged bulk runs into
/// a [`ChunkCommitPipeline`].
pub(crate) struct ChunkCommitSender<B: Backend> {
    tx: tokio::sync::mpsc::Sender<CommitItem<B::BulkRun>>,
    backend: Arc<B>,
    budget: AdmissionBudget,
    failed: Arc<AtomicBool>,
}

impl<B: Backend> Clone for ChunkCommitSender<B> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            backend: Arc::clone(&self.backend),
            budget: self.budget,
            failed: Arc::clone(&self.failed),
        }
    }
}

/// Unit- and attempt-bound producer handle for one Build Unit attempt.
pub(crate) struct UnitChunkSender<B: Backend> {
    sender: ChunkCommitSender<B>,
    unit: u32,
    attempt: u64,
}

impl<B: Backend> Clone for UnitChunkSender<B> {
    fn clone(&self) -> Self {
        Self {
            sender: self.sender.clone(),
            unit: self.unit,
            attempt: self.attempt,
        }
    }
}

/// Stand-in error a producer returns once a commit lane failed; the lane's own error
/// always exists then, and [`ChunkCommitPipeline::finish`] reports it instead.
fn lane_failed() -> Error {
    Error::new(ErrorKind::Other)
}

impl<B: Backend> ChunkCommitSender<B> {
    /// Binds this pipeline handle to one claimed `(unit, attempt)` pair.
    pub(crate) fn for_unit(&self, unit: u32, attempt: u64) -> UnitChunkSender<B> {
        UnitChunkSender {
            sender: self.clone(),
            unit,
            attempt,
        }
    }

    /// Fails with a stand-in error once a commit lane has failed, so producers stop
    /// computing output that can no longer commit. Unit bodies fold this into their
    /// cancellation `check`.
    pub(crate) fn ensure_open(&self) -> Result<()> {
        if self.failed.load(Ordering::Acquire) {
            return Err(lane_failed());
        }
        Ok(())
    }
}

impl<B: Backend> UnitChunkSender<B> {
    /// Backend handle used to open optional out-of-band bulk-run writers.
    fn backend(&self) -> &B {
        &self.sender.backend
    }

    /// Transaction budget enforced on every committed chunk.
    const fn budget(&self) -> AdmissionBudget {
        self.sender.budget
    }

    /// Fails with a stand-in error once a commit lane has failed.
    fn ensure_open(&self) -> Result<()> {
        self.sender.ensure_open()
    }

    /// Queues one pre-sized strictly ascending chunk or staged bulk run for
    /// commit under `(unit, attempt)`.
    fn send_batch_blocking(&self, batch: EmittedBatch<B::BulkRun>) -> Result<()> {
        self.ensure_open()?;
        let is_empty = match &batch {
            EmittedBatch::Chunk(kvs) => kvs.is_empty(),
            EmittedBatch::BulkRun(run) => run.is_empty(),
        };
        if is_empty {
            return Ok(());
        }
        // The receiver closes only after a lane failed (or every lane died), so
        // `finish` has the real error to report.
        self.sender
            .tx
            .blocking_send(CommitItem {
                unit: self.unit,
                attempt: self.attempt,
                payload: batch,
            })
            .map_err(|_| lane_failed())
    }
}

/// Bounded multi-lane commit pipeline overlapping CPU KV encoding with backend commit RTTs.
///
/// The lanes stop once every [`ChunkCommitSender`] is dropped and the queue drains.
/// A successful [`finish`](Self::finish) makes every committed chunk durable, so a
/// unit's receipt never claims writes a crash could still lose.
pub(crate) struct ChunkCommitPipeline<B: Backend> {
    backend: Arc<B>,
    failed: Arc<AtomicBool>,
    workers: tokio::task::JoinSet<Result<()>>,
}

impl<B: Backend> ChunkCommitPipeline<B> {
    /// Starts the epoch's writer lanes, returning the pipeline and its producer handle.
    pub(crate) fn new(env: &StageEnv<B>) -> (Self, ChunkCommitSender<B>) {
        let lanes = env.writer_lanes;
        let (tx, rx) =
            tokio::sync::mpsc::channel::<CommitItem<B::BulkRun>>(lanes.saturating_mul(2).max(2));
        let rx = Arc::new(tokio::sync::Mutex::new(rx));
        let failed = Arc::new(AtomicBool::new(false));
        let mut workers = tokio::task::JoinSet::<Result<()>>::new();
        for _ in 0..lanes {
            let (rx_c, env_c, failed_c) = (Arc::clone(&rx), env.clone(), Arc::clone(&failed));
            workers.spawn(async move {
                while !failed_c.load(Ordering::Acquire) {
                    let res = async {
                        crate::runtime::check_control(&env_c.control)?;
                        let Some(item) = rx_c.lock().await.recv().await else {
                            return Ok(false);
                        };
                        env_c.commit_item(item).await?;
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
        let sender = ChunkCommitSender {
            tx,
            backend: Arc::clone(&env.backend),
            budget: env.budget,
            failed: Arc::clone(&failed),
        };
        let backend = Arc::clone(&env.backend);
        (
            Self {
                backend,
                failed,
                workers,
            },
            sender,
        )
    }

    /// Drains every lane once the producers finished with `body`, first stopping the lanes
    /// when `body` failed, and returns the first failure, preferring the lane error when a
    /// lane had already failed before `body` finished (`body` may then hold the stand-in
    /// error that stopped it or a failure of its own), otherwise `body`'s error. On
    /// success it waits for the backend to make every chunk durable
    /// ([`Backend::sync_commits`]), since chunk commits may be acknowledged earlier.
    pub(crate) async fn finish<T>(mut self, body: Result<T>) -> Result<T> {
        let lane_failed_first = self.failed.load(Ordering::Acquire);
        if body.is_err() {
            self.failed.store(true, Ordering::Release);
        }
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
        match (body, first_err) {
            (Err(body_err), Some(lane_err)) => Err(if lane_failed_first {
                lane_err
            } else {
                body_err
            }),
            (Err(error), None) | (Ok(_), Some(error)) => Err(error),
            (Ok(value), None) => {
                self.backend.sync_commits().await?;
                Ok(value)
            }
        }
    }
}

// ============================================================================
// Unit inputs, outputs, and tallies
// ============================================================================

/// Typed inputs of `EmitShard` and `EmitTreeTop` Build Units: the local driver's
/// `ShuffleStore` or decoded plain row shuffles / [`ShardUpper`](crate::bulk::ShardUpper) tokens.
pub(crate) trait UnitSource: Sync {
    /// Moves destination `shard`'s routed rows out of the source (`EmitShard`).
    fn take_shard_rows(&self, shard: u32) -> Result<ShardRows>;

    /// Moves all `(PartitionKey, TrainedCentroid)` entries emitted for heavy `(tree, shard)`
    /// out of the source (`EmitTreeTop`).
    fn take_shard_upper(
        &self,
        tree: u32,
        shard: u32,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>>;
}

/// Artifacts derived by Wave 0 (`EmitShard`) units for Wave 1 units.
pub(crate) trait UnitSink: Sync {
    /// Emits per-Record-ID-bucket final locations produced by `shard`.
    fn put_shard_locations(&self, shard: u32, by_bucket: Vec<BucketLocations>) -> Result<()>;

    /// Emits `ShardUpper` `(PartitionKey, TrainedCentroid)` pairs for heavy `(tree, shard)`.
    fn put_shard_upper(
        &self,
        tree: u32,
        shard: u32,
        entries: Vec<(PartitionKey, TrainedCentroid)>,
    ) -> Result<()>;
}

/// Immutable inputs of `EmitShard` and `EmitTreeTop` unit bodies.
pub(crate) struct UnitContext<'a> {
    pub manifest: &'a IndexManifest,
    pub kernel: &'a VectorKernel,
    pub map: &'a ShardMap,
    /// Validated heavy Tree Keys indexed by `ShardMap::heavy_trees` ordinal.
    pub heavy_trees: &'a [TreeKey],
    pub hard_limits: HardLimits,
    pub parallelism: usize,
}

type Check<'a> = &'a (dyn Fn() -> Result<()> + Sync);

/// In-memory output of preparing one `EmitShard` or `EmitTreeTop` Build Unit before
/// claiming its `UnitAttempt` and streaming serving KVs.
///
/// Running preparation (Tree Key ownership validation, clustering, refinement, and
/// upper-level planning) ahead of `StageEnv::begin_unit_attempt` keeps corrupt inputs
/// from bumping `UnitAttempt` and prevents late speculative copies from superseding a
/// nearly-finished peer during compute.
pub(crate) enum PreparedUnit {
    Shard {
        shard: u32,
        role: ShardRole,
        built: BuiltShard,
    },
    TreeTop {
        tree: u32,
        internal_nodes: Vec<InternalNodePlan>,
    },
}

/// Prepares one `EmitShard` or `EmitTreeTop` Build Unit in memory without writing.
pub(crate) fn prepare_unit_body(
    ctx: &UnitContext<'_>,
    kind: UnitKind,
    source: &dyn UnitSource,
    check: Check<'_>,
) -> Result<PreparedUnit> {
    check()?;
    match kind {
        UnitKind::EmitShard { shard } => ctx.prepare_shard(shard, source, check),
        UnitKind::EmitTreeTop { tree } => ctx.prepare_tree_top(tree, source, check),
        UnitKind::EmitRecords { .. } => Err(Error::invalid_argument()),
    }
}

/// Emits one prepared `EmitShard` or `EmitTreeTop` Build Unit into `sender`, returning
/// its unsealed [`UnitTally`].
///
/// `check` also fails once a commit lane of `sender` failed, so the body stops computing
/// promptly; [`ChunkCommitPipeline::finish`] then reports the lane's error.
pub(crate) fn emit_prepared_unit<B: Backend>(
    ctx: &UnitContext<'_>,
    prepared: PreparedUnit,
    sink: &dyn UnitSink,
    sender: &UnitChunkSender<B>,
    check: Check<'_>,
) -> Result<UnitTally> {
    let check: Check<'_> = &|| {
        check()?;
        sender.ensure_open()
    };
    check()?;
    match prepared {
        PreparedUnit::Shard { shard, role, built } => {
            ctx.emit_shard(shard, role, built, sink, sender, check)
        }
        PreparedUnit::TreeTop {
            tree,
            internal_nodes,
        } => ctx.emit_tree_top(tree, &internal_nodes, sender, check),
    }
}

impl UnitContext<'_> {
    fn params(&self) -> UpperTreeParams {
        UpperTreeParams::new(
            self.manifest,
            self.map.options().sample_items,
            self.parallelism,
        )
    }

    /// Returns heavy tree `tree`'s Tree Key and its deterministic `TreeId`,
    /// which a zero-Tree-Key index only admits as `TreeId(1)`.
    fn heavy_tree(&self, tree: u32) -> Result<(&TreeKey, TreeId)> {
        let tree_key = self.heavy_trees.get(tree as usize).ok_or_else(corrupt)?;
        let tree_id = heavy_tree_id(tree)?;
        if !self.manifest.allows_tree_id(tree_id) {
            return Err(corrupt());
        }
        Ok((tree_key, tree_id))
    }

    /// Streams `nodes` in child-bounded sorted batches into `emitter`, capping intermediate
    /// KV allocations even when internal nodes approach `max_internal`.
    fn emit_nodes<B: Backend>(
        &self,
        emitter: &mut TreeBatchEmitter<'_, '_, B>,
        tree_id: TreeId,
        nodes: &[InternalNodePlan],
        check: Check<'_>,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<()> {
        let mut start = 0;
        while start < nodes.len() {
            let mut end = start + 1;
            let mut children = nodes[start].children.len();
            while end < nodes.len()
                && end - start < UPPER_NODE_BATCH
                && children.saturating_add(nodes[end].children.len()) <= UPPER_BATCH_CHILDREN
            {
                children = children.saturating_add(nodes[end].children.len());
                end += 1;
            }
            let batch = encode_upper_tree_nodes(
                self.manifest,
                tree_id,
                &nodes[start..end],
                self.hard_limits,
                self.parallelism,
                check,
            )?;
            emitter.push_internal_batch(batch, flush)?;
            start = end;
        }
        Ok(())
    }

    /// Emits one complete tree (`TreeManifest`, `TreeReverse`, root, leaves, and any upper
    /// internal levels) owned exclusively by a `Light` or `HeavySingleShard` Wave 0 shard.
    #[expect(
        clippy::too_many_arguments,
        reason = "emits one complete self-contained tree into the shard's emitter and records leaf locations"
    )]
    fn emit_complete_tree<B: Backend>(
        &self,
        emitter: &mut TreeBatchEmitter<'_, '_, B>,
        built: &BuiltShard,
        run: &[ShardLeaf],
        tree_key: &TreeKey,
        tree_id: TreeId,
        leaf_locs: &mut Vec<(TreeId, PartitionKey)>,
        check: Check<'_>,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<()> {
        emitter.push_tree_directory(tree_key, tree_id, PartitionKey::INITIAL_ROOT, flush)?;
        if run.len() == 1 {
            let pk = PartitionKey::INITIAL_ROOT;
            leaf_locs.push((tree_id, pk));
            return stream_leaf_slice(
                emitter,
                tree_id,
                &built.rows,
                run,
                |_| Ok((pk, None)),
                check,
                flush,
            );
        }

        let run_start = leaf_locs.len();
        let (children, leaf_high_water) = assign_leaf_keys(2, tree_id, run, leaf_locs)?;
        let internal_nodes = plan_upper_levels(
            self.kernel,
            self.params(),
            children,
            2,
            leaf_high_water,
            check,
        )?;
        let leaf_parents = (internal_nodes.len() > 1).then(|| leaf_parent_map(&internal_nodes));

        // Emit `INITIAL_ROOT` (pk = 1) ahead of leaves (`2..=1+L`), then upper levels (`2+L..`).
        self.emit_nodes(emitter, tree_id, &internal_nodes[..1], check, flush)?;
        let locs_slice = &leaf_locs[run_start..];
        stream_leaf_slice(
            emitter,
            tree_id,
            &built.rows,
            run,
            |i| {
                let pk = locs_slice[i].1;
                let parent = match &leaf_parents {
                    Some(map) => *map.get(&pk).ok_or_else(corrupt)?,
                    None => PartitionKey::INITIAL_ROOT,
                };
                Ok((pk, Some(parent)))
            },
            check,
            flush,
        )?;
        self.emit_nodes(emitter, tree_id, &internal_nodes[1..], check, flush)
    }

    /// Emits one shard's slice of a multi-shard heavy tree: leaves in `[base, base + L)` and
    /// optional shard-local level-2 nodes for 3+-level trees, returning `ShardUpper` entries
    /// for Wave 1 (handed to `UnitSink` after `emitter.finish`).
    #[expect(
        clippy::too_many_arguments,
        reason = "emits one multi-shard heavy slice into the shard's emitter and leaf locations"
    )]
    fn emit_multi_shard_heavy<B: Backend>(
        &self,
        emitter: &mut TreeBatchEmitter<'_, '_, B>,
        shard: u32,
        tree_id: TreeId,
        three_level: bool,
        built: &BuiltShard,
        leaf_locs: &mut Vec<(TreeId, PartitionKey)>,
        check: Check<'_>,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        // Leaves take the first keys of the shard's slice; a 3-level shard's level-2
        // nodes take the keys after them, so its leaves leave at least one spare.
        let base = shard_key_base(shard);
        let count = u64::try_from(built.leaves.len()).map_err(|_| corrupt())?;
        if count == 0 {
            return Err(corrupt());
        }
        if count > SHARD_KEY_STRIDE || (three_level && count == SHARD_KEY_STRIDE) {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let (leaf_children, high_water) =
            assign_leaf_keys(base, tree_id, &built.leaves, leaf_locs)?;
        // `ShardUpper` carries a 3-level shard's level-2 nodes, else its leaves, whose
        // parent is then the tree top's `INITIAL_ROOT`.
        let (l2_nodes, mut upper_entries, leaf_parents) = if three_level {
            let key_limit = base
                .checked_add(SHARD_KEY_STRIDE)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            let l2_nodes = plan_shard_level2(
                self.kernel,
                self.params(),
                leaf_children,
                high_water,
                key_limit,
                check,
            )?;
            let leaf_parents = leaf_parent_map(&l2_nodes);
            (l2_nodes, Vec::new(), leaf_parents)
        } else {
            (Vec::new(), leaf_children, std::collections::HashMap::new())
        };
        stream_leaf_slice(
            emitter,
            tree_id,
            &built.rows,
            &built.leaves,
            |i| {
                let pk = leaf_locs[i].1;
                let parent = if three_level {
                    *leaf_parents.get(&pk).ok_or_else(corrupt)?
                } else {
                    PartitionKey::INITIAL_ROOT
                };
                Ok((pk, Some(parent)))
            },
            check,
            flush,
        )?;
        self.emit_nodes(emitter, tree_id, &l2_nodes, check, flush)?;
        upper_entries.extend(l2_nodes.into_iter().map(|n| (n.partition, n.centroid)));
        Ok(upper_entries)
    }

    /// Wave 0 prepare: verifies Tree Key ownership against `ShardMap` and builds refined
    /// leaves for `shard` in memory before claiming `UnitAttempt`.
    fn prepare_shard(
        &self,
        shard: u32,
        source: &dyn UnitSource,
        check: Check<'_>,
    ) -> Result<PreparedUnit> {
        let rows = source.take_shard_rows(shard)?;
        let expected = self
            .map
            .shard_rows()
            .get(shard as usize)
            .copied()
            .unwrap_or(0);
        if expected == 0 || rows.rows.len() as u64 != expected {
            return Err(corrupt());
        }
        let role = self.map.shard_role(shard)?;
        let ownership = match role {
            ShardRole::HeavySingleShard { tree } | ShardRole::MultiShardHeavy { tree, .. } => {
                let (tree_key, _) = self.heavy_tree(tree)?;
                ShardTreeOwnership::SingleHeavy(tree_key)
            }
            ShardRole::Light => {
                let bounds = self.map.light_shard_bounds(shard)?;
                ShardTreeOwnership::Light {
                    bounds,
                    heavy_in_bounds: self.map.heavy_trees_in_bounds(bounds),
                }
            }
        };

        let built = build_shard_leaves_with_parallelism(
            self.manifest,
            self.kernel,
            self.map.options(),
            rows,
            ownership,
            self.parallelism,
            check,
        )?;
        if built.leaves.is_empty() {
            return Err(corrupt());
        }
        Ok(PreparedUnit::Shard { shard, role, built })
    }

    /// Wave 0 emit: streams prepared leaves/partitions into `shard`'s disjoint slice and
    /// writes `ShardUpper` / `ShardLocations` after flushing tails.
    fn emit_shard<B: Backend>(
        &self,
        shard: u32,
        role: ShardRole,
        built: BuiltShard,
        sink: &dyn UnitSink,
        sender: &UnitChunkSender<B>,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        let mut leaf_locs = Vec::with_capacity(built.leaves.len());
        let mut flush = |batch| sender.send_batch_blocking(batch);
        let mut emitter = TreeBatchEmitter::new(
            self.manifest,
            self.hard_limits,
            sender.budget(),
            Some(sender.backend()),
        )?;

        let (tally, upper_out) = match role {
            ShardRole::HeavySingleShard { tree } => {
                let (tree_key, tree_id) = self.heavy_tree(tree)?;
                self.emit_complete_tree(
                    &mut emitter,
                    &built,
                    &built.leaves,
                    tree_key,
                    tree_id,
                    &mut leaf_locs,
                    check,
                    &mut flush,
                )?;
                let summary = emitter.finish(&mut flush)?;
                (UnitTally::from_heavy_single_shard(summary)?, None)
            }
            ShardRole::Light => {
                let zero_tree_key = self.manifest.is_zero_tree_key();
                let mut start = 0;
                let mut local_tree_idx = 0_u64;
                while start < built.leaves.len() {
                    check()?;
                    let tk_bytes = built.leaves[start].tree_key.as_bytes();
                    let mut end = start + 1;
                    while end < built.leaves.len()
                        && built.leaves[end].tree_key.as_bytes() == tk_bytes
                    {
                        end += 1;
                    }
                    let run = &built.leaves[start..end];
                    let tree_key = &run[0].tree_key;
                    let tree_id = if zero_tree_key {
                        if local_tree_idx != 0 || !tree_key.as_bytes().is_empty() {
                            return Err(corrupt());
                        }
                        TreeId::INITIAL
                    } else {
                        light_tree_id(shard, local_tree_idx)?
                    };
                    local_tree_idx = local_tree_idx
                        .checked_add(1)
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                    self.emit_complete_tree(
                        &mut emitter,
                        &built,
                        run,
                        tree_key,
                        tree_id,
                        &mut leaf_locs,
                        check,
                        &mut flush,
                    )?;
                    start = end;
                }
                let summary = emitter.finish(&mut flush)?;
                (UnitTally::from_light_shard(summary)?, None)
            }
            ShardRole::MultiShardHeavy { tree, three_level } => {
                let (_, tree_id) = self.heavy_tree(tree)?;
                let upper = self.emit_multi_shard_heavy(
                    &mut emitter,
                    shard,
                    tree_id,
                    three_level,
                    &built,
                    &mut leaf_locs,
                    check,
                    &mut flush,
                )?;
                let summary = emitter.finish(&mut flush)?;
                (UnitTally::from_heavy_slice(summary)?, Some((tree, upper)))
            }
        };

        if let Some((tree, upper)) = upper_out {
            sink.put_shard_upper(tree, shard, upper)?;
        }
        let by_bucket = shard_locations_by_bucket(self.map, &built, &leaf_locs)?;
        sink.put_shard_locations(shard, by_bucket)?;
        Ok(tally)
    }

    /// Wave 1 prepare: validates `ShardUpper` inputs and plans upper internal levels of
    /// one multi-shard heavy tree in memory before claiming `UnitAttempt`.
    fn prepare_tree_top(
        &self,
        tree: u32,
        source: &dyn UnitSource,
        check: Check<'_>,
    ) -> Result<PreparedUnit> {
        let entry = self.map.heavy_tree(tree)?;
        let _ = self.heavy_tree(tree)?;
        let mut children = Vec::new();
        for &s in &entry.active_shards {
            check()?;
            let shard_entries = source.take_shard_upper(tree, s)?;
            validate_shard_upper(s, &shard_entries)?;
            children.extend(shard_entries);
        }
        if children.is_empty() {
            return Err(corrupt());
        }
        let start_level = if entry.three_level { 3 } else { 2 };
        let internal_nodes = plan_upper_levels(
            self.kernel,
            self.params(),
            children,
            start_level,
            TREE_TOP_KEY_BASE - 1,
            check,
        )?;
        Ok(PreparedUnit::TreeTop {
            tree,
            internal_nodes,
        })
    }

    /// Wave 1 emit: streams `TreeManifest`, `TreeReverse`, `ROOT`, and upper internal
    /// partitions of one prepared multi-shard heavy tree.
    ///
    /// Keeps emission on inline `put_sorted_run` chunks (disabling SST promotion)
    /// because tree tops are compact and their `INITIAL_ROOT` (`pk = 1`) plus
    /// `TREE_TOP_KEY_BASE..` keys bracket every heavy shard slice.
    fn emit_tree_top<B: Backend>(
        &self,
        tree: u32,
        internal_nodes: &[InternalNodePlan],
        sender: &UnitChunkSender<B>,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        let (tree_key, tree_id) = self.heavy_tree(tree)?;
        let mut flush = |batch| sender.send_batch_blocking(batch);
        let mut emitter =
            TreeBatchEmitter::new(self.manifest, self.hard_limits, sender.budget(), None::<&B>)?;
        emitter.push_tree_directory(tree_key, tree_id, PartitionKey::INITIAL_ROOT, &mut flush)?;
        self.emit_nodes(&mut emitter, tree_id, internal_nodes, check, &mut flush)?;
        let summary = emitter.finish(&mut flush)?;
        UnitTally::from_tree_top(summary)
    }
}

/// Assigns contiguous `PartitionKey`s starting at `base` to `leaves`, pushing each
/// `(tree_id, pk)` into `leaf_locs` and returning `(children, high_water)`.
fn assign_leaf_keys(
    base: u64,
    tree_id: TreeId,
    leaves: &[ShardLeaf],
    leaf_locs: &mut Vec<(TreeId, PartitionKey)>,
) -> Result<(Vec<(PartitionKey, TrainedCentroid)>, u64)> {
    let mut children = Vec::with_capacity(leaves.len());
    let mut high_water = 0_u64;
    for (i, leaf) in leaves.iter().enumerate() {
        let raw_pk = base
            .checked_add(u64::try_from(i).map_err(|_| corrupt())?)
            .ok_or_else(corrupt)?;
        let pk = PartitionKey::new(raw_pk).map_err(|_| corrupt())?;
        leaf_locs.push((tree_id, pk));
        children.push((pk, leaf.centroid.clone()));
        high_water = raw_pk;
    }
    if children.is_empty() {
        return Err(corrupt());
    }
    Ok((children, high_water))
}

/// Validates that one active heavy shard's `ShardUpper` entries are non-empty, strictly
/// ascending, and strictly within that shard's bit-partitioned Partition Key slice.
fn validate_shard_upper(shard: u32, entries: &[(PartitionKey, TrainedCentroid)]) -> Result<()> {
    if entries.is_empty() {
        return Err(corrupt());
    }
    let slice_start = shard_key_base(shard);
    let slice_end = slice_start
        .checked_add(SHARD_KEY_STRIDE)
        .ok_or_else(corrupt)?;
    let mut prev_pk: Option<u64> = None;
    for &(pk, _) in entries {
        let raw = pk.get();
        if raw < slice_start || raw >= slice_end || prev_pk.is_some_and(|prev| prev >= raw) {
            return Err(corrupt());
        }
        prev_pk = Some(raw);
    }
    Ok(())
}

/// Strictly ascending record input for [`emit_records_body`]: either caller-streamed
/// [`Record`]s (external `emit_records` and local `InMemory`) or spilled record frames
/// holding their serving bytes (local `Spilled`).
pub(crate) enum SortedRecordSource<'a> {
    Records(Box<dyn Iterator<Item = Result<Record>> + 'a>),
    Spilled(SortedSpillRecords),
}

/// Wave 1 (`EmitRecords`): joins pre-verified, strictly ascending `locs` (checked by
/// `verify_bucket_locations` before `begin_unit_attempt`) in lockstep against `records`
/// and streams `VectorRecord`, `OpaquePayload`, and `RecordLocation` in strictly ascending
/// Record-ID order through one transaction-budget chunk buffer.
///
/// Records that disagree with `locs` (a missing, extra, repeated, or reordered Record ID,
/// or a vector, field, or payload whose record fingerprint differs from the routed row's)
/// mean the caller's source changed since Scatter and fail before that record's KVs are
/// sent, with `InvalidArgument` in both record forms; spilled frames are a copy of that
/// source, so only undecodable spill bytes are `Corruption`. Like [`emit_prepared_unit`],
/// `check` also fails once a commit lane of `sender` failed.
pub(crate) fn emit_records_verified<B: Backend>(
    manifest: &IndexManifest,
    hard_limits: HardLimits,
    locs: BucketLocations,
    mut records: SortedRecordSource<'_>,
    sender: &UnitChunkSender<B>,
    check: Check<'_>,
) -> Result<UnitTally> {
    let check: Check<'_> = &|| {
        check()?;
        sender.ensure_open()
    };

    let mut flush = |batch| sender.send_batch_blocking(batch);
    let mut emitter = RecordBatchEmitter::new(
        manifest,
        hard_limits,
        sender.budget(),
        Some(sender.backend()),
    )?;

    for (idx, (expected_id, tree_id, leaf, expected_fp)) in locs.into_iter().enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let parts = match &mut records {
            SortedRecordSource::Records(iter) => {
                let mut rec = iter.next().ok_or_else(Error::invalid_argument)??;
                if rec.id() != &expected_id {
                    return Err(Error::invalid_argument());
                }
                source::encode_serving_parts(manifest, &mut rec)?
            }
            SortedRecordSource::Spilled(spilled) => {
                let frame = spilled.next_frame()?.ok_or_else(Error::invalid_argument)?;
                let (actual_id, parts) = source::decode_spill_frame(manifest, frame)?;
                if actual_id != expected_id {
                    return Err(Error::invalid_argument());
                }
                parts
            }
        };

        if parts.fingerprint() != expected_fp {
            return Err(Error::invalid_argument());
        }
        emitter.push_record(expected_id, tree_id, leaf, parts, &mut flush)?;
    }

    // Reject any extra trailing records beyond `locs` before flushing the final tail chunk.
    match &mut records {
        SortedRecordSource::Records(iter) => {
            if let Some(extra) = iter.next() {
                extra?;
                return Err(Error::invalid_argument());
            }
        }
        SortedRecordSource::Spilled(spilled) => {
            if spilled.next_frame()?.is_some() {
                return Err(Error::invalid_argument());
            }
        }
    }
    let summary = emitter.finish(&mut flush)?;
    UnitTally::from_records(summary)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use bytes::Bytes;

    use super::*;
    use crate::api::{IndexConfig, Metric, RuntimeConfig};
    use crate::storage::test_support::{FailingBackend, test_manifest};

    /// Once a commit lane fails, a producer's next `check` or send fails with the
    /// stand-in error, so units stop computing output that can no longer commit, and
    /// `finish` reports the lane's own error instead of the stand-in.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_lane_stops_producers_and_finish_reports_its_error() {
        let env = StageEnv {
            backend: Arc::new(FailingBackend),
            control: OperationOptions::default(),
            writer_lanes: 2,
            admission: CpuAdmission(None, std::marker::PhantomData),
            manifest: test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [0; 32]),
            fence: WriteFence {
                epoch: 1,
                map_epoch: 1,
                shard_map: [0; 32],
            },
            budget: FailingBackend.admission_budget(),
            retry: RetryPolicy::from_config(&RuntimeConfig::default()),
        };
        let (pipeline, sender) = ChunkCommitPipeline::new(&env);
        let unit_sender = sender.for_unit(0, 1);
        drop(sender);
        let body = tokio::task::spawn_blocking(move || -> Result<()> {
            // Every chunk commit fails (`Backend`) when its lane reads the fence.
            unit_sender.send_batch_blocking(EmittedBatch::Chunk(vec![(
                Bytes::from_static(b"k"),
                Bytes::from_static(b"v"),
            )]))?;
            // A unit keeps computing while its check passes; the lane failure stops it.
            let deadline = Instant::now() + Duration::from_secs(10);
            while unit_sender.ensure_open().is_ok() {
                assert!(
                    Instant::now() < deadline,
                    "lane failure never reached the producer"
                );
                std::thread::yield_now();
            }
            let stopped = unit_sender.ensure_open().unwrap_err();
            assert_eq!(stopped.kind(), lane_failed().kind());
            assert_eq!(
                unit_sender
                    .send_batch_blocking(EmittedBatch::Chunk(vec![(
                        Bytes::from_static(b"k2"),
                        Bytes::new()
                    )]))
                    .unwrap_err()
                    .kind(),
                stopped.kind()
            );
            Err(stopped)
        })
        .await
        .unwrap();
        assert_eq!(
            pipeline.finish(body).await.unwrap_err().kind(),
            ErrorKind::Backend
        );
    }

    #[test]
    fn validate_shard_upper_rejects_empty_out_of_slice_and_duplicate_keys() {
        let centroid = TrainedCentroid::new(vec![1.0, 0.0], 0.0).unwrap();
        let entry = |pk: u64| (PartitionKey::new(pk).unwrap(), centroid.clone());
        let base = shard_key_base(3);
        let end = base + SHARD_KEY_STRIDE;

        validate_shard_upper(3, &[entry(base), entry(base + 1), entry(end - 1)]).unwrap();
        assert_eq!(
            validate_shard_upper(3, &[]).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            validate_shard_upper(3, &[entry(base - 1)])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            validate_shard_upper(3, &[entry(end)]).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            validate_shard_upper(3, &[entry(base + 2), entry(base + 2)])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            validate_shard_upper(3, &[entry(base + 2), entry(base + 1)])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn emit_shard_rejects_misrouted_tree_keys_before_emitting_any_kv() {
        use crate::api::{BulkBuildOptions, DataType, FieldId, FieldSchema, Value};
        use crate::bulk::ShardPlan;
        use crate::bulk::plan::{HeavyTreePlan, LightPool, PackedI8Centers};
        use crate::bulk::sharded::CompactMeta;
        use crate::bulk::stage::{BuildPlan, ShardMapData};

        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
            .unwrap()
            .with_tree_key_fields(vec![FieldId(0)])
            .unwrap()
            .with_leaf_partition_entries(2, 8)
            .unwrap();
        let manifest = test_manifest(1, config, [5; 32]);
        let kernel = manifest.vector_kernel().unwrap();
        let enc_tk =
            |s: &str| TreeKey::encode(&[DataType::String], &[Value::string(s).unwrap()]).unwrap();
        let heavy_tk = enc_tk("m");
        let split_tk = enc_tk("r");
        let shard_plan = ShardPlan {
            heavy_trees: vec![HeavyTreePlan {
                tree_key: heavy_tk.clone(),
                shard_start: 0,
                shard_count: 2,
                centers: PackedI8Centers::from_flat_f32(2, &[0.0, 0.0, 10.0, 0.0]).unwrap(),
                shard_offsets: Vec::new(),
                super_centers: PackedI8Centers::empty(2),
                super_children: Vec::new(),
            }],
            light_pool: Some(LightPool::new(2, vec![split_tk.to_bytes()]).unwrap()),
            total_shards: 4,
            ..ShardPlan::default()
        };
        let plan = BuildPlan::new(
            &manifest,
            BulkBuildOptions::new(),
            1 << 20,
            1,
            shard_plan.clone(),
        )
        .unwrap();
        // Shard 0 is `HeavySingleShard { tree: 0 }` (shard 1 remaps into 0); shards 2 (`< "r"`)
        // and 3 (`>= "r"`) are `Light`.
        let map = ShardMapData::build(
            &plan,
            &shard_plan,
            &manifest,
            kernel,
            &[1, 0, 1, 1],
            vec![3],
        )
        .unwrap();
        let heavy_trees = map.bind(&manifest).unwrap();

        struct SingleRowSource(ShardRows);

        impl UnitSource for SingleRowSource {
            fn take_shard_rows(&self, _shard: u32) -> Result<ShardRows> {
                Ok(self.0.clone())
            }

            fn take_shard_upper(
                &self,
                _tree: u32,
                _shard: u32,
            ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
                unreachable!()
            }
        }

        let run_case = |shard: u32, row_tk: TreeKey| -> ErrorKind {
            let rows = ShardRows {
                dim: 2,
                rows: vec![CompactMeta {
                    tree_key: row_tk,
                    id: Bytes::from_static(b"id0"),
                    fields: Bytes::new(),
                    record_fp: 1,
                }],
                vectors: vec![1.0, 2.0],
            };
            let ctx = UnitContext {
                manifest: &manifest,
                kernel,
                map: &map,
                heavy_trees: &heavy_trees,
                hard_limits: FailingBackend.hard_limits(),
                parallelism: 1,
            };
            prepare_unit_body(
                &ctx,
                UnitKind::EmitShard { shard },
                &SingleRowSource(rows),
                &|| Ok(()),
            )
            .err()
            .unwrap()
            .kind()
        };

        // `HeavySingleShard(0)` rejects a light key; `Light(2)` (`< "r"`) rejects both the
        // interior heavy key `"m"` and out-of-range key `"r"`; `Light(3)` (`>= "r"`) rejects `"a"`.
        assert_eq!(run_case(0, enc_tk("a")), ErrorKind::Corruption);
        assert_eq!(run_case(2, heavy_tk), ErrorKind::Corruption);
        assert_eq!(run_case(2, split_tk), ErrorKind::Corruption);
        assert_eq!(run_case(3, enc_tk("a")), ErrorKind::Corruption);
    }
}
