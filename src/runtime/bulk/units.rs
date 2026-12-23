//! Shared execution of Bulk Build Units over typed inputs and fenced commit lanes.
//!
//! Each unit kind is one typed prepare/emit pair here, used verbatim by the local driver
//! (typed inputs from its `ShuffleStore`) and by the public `emit_shard` / `emit_tree_top` /
//! `emit_records` primitives (inputs decoded from plain row shuffles and typed boundary
//! tokens). A unit streams its serving KVs into a [`ChunkCommitSender`] and returns a
//! [`UnitTally`] (plus typed derived outputs for `EmitShard`) that becomes its Unit Receipt
//! once every chunk committed.
//!
//! Every attempt of one unit writes the same KV set with the same bytes: keys come from the
//! Shard Map's bit-partitioned key slices, and every algorithm here is deterministic under
//! any parallelism.

use std::future::Future;
use std::sync::{Arc, Mutex, OnceLock};

use bytes::Bytes;
use tokio_util::sync::CancellationToken;

use crate::api::{
    BulkWorkerOptions, Error, ErrorKind, OperationOptions, PartitionKey, Record, Result, TreeId,
};
use crate::bulk::WriterGrant;
use crate::bulk::receipt::{UnitRole, UnitTally};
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
use crate::storage::backend::{
    AdmissionBudget, Backend, BulkRun, HardLimits, TxnPriority, WriteMode, WriteTxn,
};
use crate::storage::bulk_emit::{EmittedBatch, RecordBatchEmitter, TreeBatchEmitter};
use crate::storage::keys::{self, KeyRange, TreeKey};
use crate::storage::values::{IndexManifest, UnitAttempt, source};
use crate::storage::{MAX_TXN_AFFECTED_BYTES, WriteLogicalTxn};

use super::{
    BulkContext, BulkWriteCommit, CpuAdmission, MAX_WRITER_LANES, RetryPolicy, UnknownCommit,
    check_in_flight_fence, effective_budget, read_build_pair, retry_write_loop,
};
use crate::runtime::{check_control, lock_mutex, wait_for_cancellation, wait_for_deadline};

/// Maximum internal nodes encoded together in one upper-tree batch.
const UPPER_NODE_BATCH: usize = 64;

/// Maximum child entries encoded together in one upper-tree batch, bounding peak
/// intermediate KV memory even when internal partitions are full.
const UPPER_BATCH_CHILDREN: usize = 4_096;

// ============================================================================
// Fenced commit lanes
// ============================================================================

/// Encoded chunks a [`ChunkCommitPipeline`] queues ahead of its lanes. The lanes themselves
/// overlap encoding with commit latency; the queue only hands a lane its next chunk.
const COMMIT_QUEUE_CHUNKS: u64 = 1;

/// Resident sizes of a [`ChunkCommitPipeline`] under one transaction budget: the one rule
/// that turns memory into commit lanes and lanes into a memory charge.
///
/// A committing lane holds its chunk twice: the encoded KVs, kept to retry the commit, and
/// the mutations its open transaction staged from them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CommitSizing {
    /// Resident bytes of one full transaction-sized streaming KV chunk (key/value bytes
    /// plus `Vec<(Bytes, Bytes)>` slot overhead).
    pub chunk_bytes: u64,
    /// Lanes worth running however much memory is free.
    pub max_lanes: usize,
}

impl CommitSizing {
    pub(crate) fn new(options: &BulkWorkerOptions, budget: AdmissionBudget) -> Self {
        let slot_bytes =
            (budget.max_mutations as u64).saturating_mul(size_of::<(Bytes, Bytes)>() as u64);
        Self {
            chunk_bytes: (budget.max_mutation_bytes.min(MAX_TXN_AFFECTED_BYTES) as u64)
                .saturating_add(slot_bytes),
            max_lanes: options.parallelism.clamp(1, MAX_WRITER_LANES),
        }
    }

    /// Bytes a pipeline of `lanes` lanes and its queue can hold.
    pub(crate) fn pipeline_bytes(self, lanes: usize) -> u64 {
        self.chunk_bytes
            .saturating_mul(2 * lanes as u64 + COMMIT_QUEUE_CHUNKS)
    }

    /// Bytes `lanes` lanes stage in their transactions: all a pipeline adds to a wave that
    /// frees its resident records as it encodes them.
    pub(crate) fn staged_bytes(self, lanes: usize) -> u64 {
        self.chunk_bytes.saturating_mul(lanes as u64)
    }

    /// Most lanes whose [`Self::pipeline_bytes`] fit `bytes`, but always the one lane a
    /// build needs to make progress.
    pub(crate) fn lanes_within(self, bytes: u64) -> usize {
        let chunks = bytes / self.chunk_bytes;
        self.clamp_lanes(chunks.saturating_sub(COMMIT_QUEUE_CHUNKS) / 2)
    }

    /// Most lanes whose [`Self::staged_bytes`] fit `bytes`; at least one lane.
    pub(crate) fn lanes_staged_within(self, bytes: u64) -> usize {
        self.clamp_lanes(bytes / self.chunk_bytes)
    }

    fn clamp_lanes(self, lanes: u64) -> usize {
        usize::try_from(lanes)
            .unwrap_or(usize::MAX)
            .clamp(1, self.max_lanes)
    }
}

/// Backend, fence, and admission context shared by the units of one epoch in one process.
pub(crate) struct StageEnv<B: Backend> {
    pub backend: Arc<B>,
    pub control: OperationOptions,
    pub admission: CpuAdmission<B>,
    pub manifest: IndexManifest,
    pub fence: WriterGrant,
    pub budget: AdmissionBudget,
    pub retry: RetryPolicy,
}

impl<B: Backend> Clone for StageEnv<B> {
    fn clone(&self) -> Self {
        Self {
            backend: Arc::clone(&self.backend),
            control: self.control.clone(),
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
    /// budget.
    pub(crate) fn new(
        bulk: &BulkContext<'_, B>,
        manifest: &IndexManifest,
        fence: WriterGrant,
        options: &BulkWorkerOptions,
    ) -> Result<Self> {
        let budget = effective_budget(
            bulk.backend().admission_budget(),
            options.max_txn_mutations,
            options.max_txn_bytes,
        )?;
        Ok(Self {
            backend: bulk.backend(),
            control: bulk.options().clone(),
            admission: bulk.cpu_admission(),
            manifest: manifest.clone(),
            fence,
            budget,
            retry: RetryPolicy::for_build_units(),
        })
    }

    pub(crate) async fn spawn_cpu<T: Send + 'static>(
        &self,
        work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.admission.run(&self.control, work).await
    }

    /// Opens an index-bound write transaction, warms and protects `(Manifest, BuildState,
    /// UnitAttempt(unit))`, verifies `self.fence`, and returns `(txn, current_attempt)`.
    ///
    /// Cancellation and the deadline interrupt it, because FoundationDB may queue a
    /// batch-priority transaction for as long as the cluster is overloaded. Nothing has been
    /// sent to commit yet, so abandoning it is safe.
    async fn open_unit_txn(
        &self,
        unit: u32,
        write_mode: WriteMode,
    ) -> Result<(WriteLogicalTxn<'_, B::WriteTxn<'_>>, Option<UnitAttempt>)> {
        let open = async {
            let id = self.manifest.logical_index_id();
            let raw = self
                .backend
                .begin_write_with(TxnPriority::Background, write_mode)
                .await?;
            let mut txn = WriteLogicalTxn::for_index(
                raw,
                &self.manifest,
                self.backend.hard_limits(),
                self.budget,
            );
            let [m, s, attempt_raw]: [Option<Bytes>; 3] = txn
                .batch_get_raw_for_update(vec![
                    Bytes::from(keys::manifest_key(id)),
                    Bytes::from(keys::build_state_key(id)),
                    Bytes::from(keys::unit_attempt_key(id, unit)),
                ])
                .await?
                .try_into()
                .map_err(|_| Error::new(ErrorKind::Backend))?;
            check_in_flight_fence(m.as_deref(), s.as_deref(), &self.manifest, self.fence)?;
            let current = attempt_raw
                .as_deref()
                .map(UnitAttempt::decode)
                .transpose()?;
            Ok((txn, current))
        };
        tokio::select! {
            biased;
            () = wait_for_cancellation(self.control.cancellation()) => {
                Err(Error::new(ErrorKind::Cancelled))
            }
            () = wait_for_deadline(self.control.deadline()) => {
                Err(Error::new(ErrorKind::DeadlineExceeded))
            }
            opened = open => opened,
        }
    }

    /// Executes one write-transaction closure fenced on `(Manifest, BuildState, UnitAttempt)`
    /// with bounded retries and explicit [`UnknownCommit`] handling.
    async fn retry_fenced_write<'a, T, F, Fut>(
        &'a self,
        unit: u32,
        attempt: UnitAttempt,
        write_mode: WriteMode,
        unknown: UnknownCommit,
        body: F,
    ) -> Result<T>
    where
        F: Fn(WriteLogicalTxn<'a, B::WriteTxn<'a>>) -> Fut,
        Fut: Future<Output = Result<(WriteLogicalTxn<'a, B::WriteTxn<'a>>, T)>>,
    {
        let body = &body;
        retry_write_loop(
            BulkWriteCommit::<B>::Direct(&self.control),
            Operation::RunBulkBuild,
            self.retry,
            unknown,
            || async move {
                let (txn, current) = self.open_unit_txn(unit, write_mode).await?;
                if current != Some(attempt) {
                    return Err(Error::new(ErrorKind::BulkBuildSuperseded));
                }
                let (txn, out) = body(txn).await?;
                Ok((Some(txn), out))
            },
        )
        .await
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
                self.retry_fenced_write(
                    unit,
                    attempt,
                    WriteMode::BlindBulk,
                    UnknownCommit::Retry,
                    |mut txn| async move {
                        txn.apply_sorted_blind_puts(chunk_ref).await?;
                        Ok((txn, ()))
                    },
                )
                .await
            }
            EmittedBatch::BulkRun(run) => {
                let run_ref = &run;
                self.retry_fenced_write(
                    unit,
                    attempt,
                    WriteMode::Standard,
                    UnknownCommit::Propagate,
                    |mut txn| async move {
                        txn.ingest_bulk_run(run_ref).await?;
                        Ok((txn, ()))
                    },
                )
                .await
            }
        }
    }

    /// Fails fast when the writer grant's `(Manifest, BuildState)` fence no longer holds,
    /// using a retried read-only snapshot before a unit decodes inputs or runs expensive
    /// clustering or planning.
    pub(crate) async fn check_fence(&self) -> Result<()> {
        let [manifest_val, state_val] = read_build_pair(
            &self.backend,
            &self.control,
            self.retry,
            self.manifest.logical_index_id(),
        )
        .await?;
        check_in_flight_fence(
            manifest_val.as_deref(),
            state_val.as_deref(),
            &self.manifest,
            self.fence,
        )?;
        Ok(())
    }

    /// Claims a fresh monotonic attempt for `unit` under `self.fence`, clearing any
    /// partial or prior-attempt KVs in `unit`'s disjoint key slice when `attempt > 1`.
    ///
    /// On the first attempt (`UnitAttempt(unit)` absent -> `1`), no KVs exist in the
    /// unit's slice, so the attempt installs with zero clears and without allocating
    /// clear-range descriptors. On any retry (`>= 2`), clearing packs as many slice
    /// clear operations as fit `self.budget` into the bump transaction and spills any
    /// remainder into follow-up transactions guarded by `UnitAttempt(unit) == attempt`.
    pub(crate) async fn begin_unit_attempt(
        &self,
        map: &ShardMap,
        heavy_trees: &[TreeKey],
        unit: u32,
    ) -> Result<UnitAttempt> {
        let spec = map.unit(unit)?;
        let id = self.manifest.logical_index_id();
        let attempt_key = Bytes::from(keys::unit_attempt_key(id, unit));
        let attempt_key_ref = &attempt_key;
        let clear_ops: OnceLock<Vec<UnitClearOp>> = OnceLock::new();
        let clear_ops_ref = &clear_ops;

        // Txn 1: verify fence, bump `UnitAttempt(unit)`, and pack as many clear ops as
        // fit `self.budget` when `attempt > 1`.
        let (attempt, cleared) = retry_write_loop(
            BulkWriteCommit::<B>::Direct(&self.control),
            Operation::RunBulkBuild,
            self.retry,
            UnknownCommit::Retry,
            || async {
                let (mut txn, current) = self.open_unit_txn(unit, WriteMode::Standard).await?;
                let next = match current {
                    None => UnitAttempt::FIRST,
                    Some(cur) => cur.next()?,
                };
                txn.put_bytes(attempt_key_ref.clone(), Bytes::from(next.encode()))
                    .await?;
                let mut idx = 0_usize;
                if next > UnitAttempt::FIRST {
                    let ops = match clear_ops_ref.get() {
                        Some(ops) => ops.as_slice(),
                        None => {
                            let built =
                                unit_clear_ops(&self.manifest, map, heavy_trees, spec.kind)?;
                            let _ = clear_ops_ref.set(built);
                            clear_ops_ref
                                .get()
                                .ok_or_else(Error::corruption)?
                                .as_slice()
                        }
                    };
                    while idx < ops.len() && can_apply_clear_op(&txn, &ops[idx]) {
                        apply_clear_op(&mut txn, &ops[idx]).await?;
                        idx += 1;
                    }
                }
                Ok((Some(txn), (next, idx)))
            },
        )
        .await?;

        // Txns 2..M: finish any remaining clear ops (e.g. a Light shard with many
        // interior heavy keys or tight worker transaction limits), guarded by
        // `UnitAttempt(unit) == attempt`.
        if let Some(ops) = clear_ops.into_inner() {
            let ops_ref = ops.as_slice();
            let mut cursor = cleared;
            while cursor < ops_ref.len() {
                let start = cursor;
                cursor = self
                    .retry_fenced_write(
                        unit,
                        attempt,
                        WriteMode::Standard,
                        UnknownCommit::Retry,
                        |mut txn| async move {
                            let mut idx = start;
                            while idx < ops_ref.len()
                                && (idx == start || can_apply_clear_op(&txn, &ops_ref[idx]))
                            {
                                apply_clear_op(&mut txn, &ops_ref[idx]).await?;
                                idx += 1;
                            }
                            Ok((txn, idx))
                        },
                    )
                    .await?;
            }
        }
        Ok(attempt)
    }
}

/// One disjoint key or range clear operation belonging to a Build Unit's retry cleanup.
enum UnitClearOp {
    Delete(Bytes),
    ClearRange(KeyRange),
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
        UnitClearOp::Delete(key) => txn.delete_bytes(key.clone()).await,
        UnitClearOp::ClearRange(range) => txn.clear_range(range).await,
    }
}

/// Clear ops covering every serving key of one complete tree (`LeafCounter`, `TreeManifest`,
/// `TreeReverse`, `Partition`).
fn single_tree_clear_ops(
    manifest: &IndexManifest,
    tree_id: TreeId,
    tree_key: &TreeKey,
) -> Result<Vec<UnitClearOp>> {
    let index = manifest.logical_index_id();
    if !manifest.allows_tree_id(tree_id) {
        return Err(Error::invalid_argument());
    }
    Ok(vec![
        UnitClearOp::ClearRange(keys::tree_leaf_counter_range(index, tree_id)),
        UnitClearOp::Delete(Bytes::from(keys::tree_manifest_key(index, tree_key))),
        UnitClearOp::Delete(Bytes::from(keys::tree_reverse_key(index, tree_id))),
        UnitClearOp::ClearRange(keys::tree_partition_range(index, tree_id)),
    ])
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
                if !manifest.allows_tree_id(tid) {
                    return Err(Error::invalid_argument());
                }
                let base = shard_key_base(shard);
                let end = base
                    .checked_add(SHARD_KEY_STRIDE)
                    .ok_or_else(Error::corruption)?;
                Ok(vec![
                    UnitClearOp::ClearRange(keys::leaf_counter_pk_slice_range(
                        index,
                        tid,
                        base,
                        Some(end),
                    )),
                    UnitClearOp::ClearRange(keys::partition_pk_slice_range(
                        index,
                        tid,
                        base,
                        Some(end),
                    )),
                ])
            }
            ShardRole::HeavySingleShard { tree } => {
                let tid = heavy_tree_id(tree)?;
                let tk = heavy_trees
                    .get(tree as usize)
                    .ok_or_else(Error::corruption)?;
                single_tree_clear_ops(manifest, tid, tk)
            }
            ShardRole::Light => {
                if manifest.is_zero_tree_key() {
                    let empty = TreeKey::encode(&[], &[]).map_err(|_| Error::corruption())?;
                    return single_tree_clear_ops(manifest, TreeId::INITIAL, &empty);
                }
                let start_tid = light_tree_id(shard, 0)?.get();
                let end_tid = start_tid
                    .checked_add(LIGHT_TREE_ID_STRIDE)
                    .ok_or_else(Error::corruption)?;
                let bounds = map.light_shard_bounds(shard)?;
                let excluded: Vec<&[u8]> = map
                    .heavy_trees_in_bounds(bounds)
                    .iter()
                    .map(|h| h.tree_key.as_ref())
                    .collect();
                let mut ops = Vec::with_capacity(3 + excluded.len() + 1);
                ops.push(UnitClearOp::ClearRange(keys::tree_id_leaf_counter_range(
                    index, start_tid, end_tid,
                )));
                ops.push(UnitClearOp::ClearRange(keys::tree_id_reverse_range(
                    index, start_tid, end_tid,
                )));
                ops.push(UnitClearOp::ClearRange(keys::tree_id_partition_range(
                    index, start_tid, end_tid,
                )));
                for range in
                    keys::tree_manifest_excluded_ranges(index, bounds.lo, bounds.hi, &excluded)
                {
                    ops.push(UnitClearOp::ClearRange(range));
                }
                Ok(ops)
            }
        },
        UnitKind::EmitTreeTop { tree } => {
            let tid = heavy_tree_id(tree)?;
            if !manifest.allows_tree_id(tid) {
                return Err(Error::invalid_argument());
            }
            let tk = heavy_trees
                .get(tree as usize)
                .ok_or_else(Error::corruption)?;
            Ok(vec![
                UnitClearOp::Delete(Bytes::from(keys::tree_manifest_key(index, tk))),
                UnitClearOp::Delete(Bytes::from(keys::tree_reverse_key(index, tid))),
                UnitClearOp::ClearRange(keys::partition_range(
                    index,
                    tid,
                    PartitionKey::INITIAL_ROOT,
                )),
                UnitClearOp::ClearRange(keys::partition_pk_slice_range(
                    index,
                    tid,
                    TREE_TOP_KEY_BASE,
                    None,
                )),
            ])
        }
        UnitKind::EmitRecords { bucket } => {
            let bucket = bucket as usize;
            if bucket >= map.bucket_ids().len() {
                return Err(Error::corruption());
            }
            let id_bounds = map.id_bounds();
            let start = bucket.checked_sub(1).and_then(|i| id_bounds.get(i));
            let end = id_bounds.get(bucket);
            Ok(vec![UnitClearOp::ClearRange(keys::record_group_slice(
                index, start, end,
            )?)])
        }
    }
}

/// One pre-sorted serving batch carrying the `(unit, attempt)` fence its commit lane enforces.
struct CommitItem<R> {
    unit: u32,
    attempt: UnitAttempt,
    payload: EmittedBatch<R>,
}

/// Bounded producer handle pushing pre-sorted KV chunks or staged bulk runs into
/// a [`ChunkCommitPipeline`].
pub(crate) struct ChunkCommitSender<B: Backend> {
    tx: tokio::sync::mpsc::Sender<CommitItem<B::BulkRun>>,
    backend: Arc<B>,
    budget: AdmissionBudget,
    stop: Arc<PipelineStop>,
}

impl<B: Backend> Clone for ChunkCommitSender<B> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            backend: Arc::clone(&self.backend),
            budget: self.budget,
            stop: Arc::clone(&self.stop),
        }
    }
}

/// Unit- and attempt-bound producer handle for one Build Unit attempt.
pub(crate) struct UnitChunkSender<B: Backend> {
    sender: ChunkCommitSender<B>,
    unit: u32,
    attempt: UnitAttempt,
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

/// The stop scope shared by a pipeline's lanes and the units feeding it: the first failure of
/// any of them interrupts all the others, wherever they wait or compute.
pub(crate) struct PipelineStop {
    /// The caller's control under a child cancellation that the first failure triggers.
    control: OperationOptions,
    interrupt: CancellationToken,
    first_error: Mutex<Option<Error>>,
}

impl PipelineStop {
    pub(crate) fn new(control: &OperationOptions) -> Self {
        let interrupt = control
            .cancellation()
            .map_or_else(CancellationToken::new, CancellationToken::child_token);
        Self {
            control: control.clone().with_cancellation(interrupt.clone()),
            interrupt,
            first_error: Mutex::new(None),
        }
    }

    /// Control that everything in this scope runs under.
    pub(crate) fn control(&self) -> &OperationOptions {
        &self.control
    }

    /// Records `error` if it is the first failure, before interrupting everyone else, whose
    /// resulting `Cancelled` errors therefore never replace it.
    pub(crate) fn fail(&self, error: Error) {
        lock_mutex(&self.first_error).get_or_insert(error);
        self.interrupt.cancel();
    }

    /// Takes the first failure, if any.
    pub(crate) fn take_error(&self) -> Option<Error> {
        lock_mutex(&self.first_error).take()
    }
}

impl<B: Backend> ChunkCommitSender<B> {
    /// Binds this pipeline handle to one claimed `(unit, attempt)` pair.
    pub(crate) fn for_unit(&self, unit: u32, attempt: UnitAttempt) -> UnitChunkSender<B> {
        UnitChunkSender {
            sender: self.clone(),
            unit,
            attempt,
        }
    }

    /// This pipeline's stop scope. Units run under it, so that a failed lane or sibling unit
    /// interrupts them.
    pub(crate) fn stop(&self) -> &Arc<PipelineStop> {
        &self.stop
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

    /// Queues one pre-sized strictly ascending chunk or staged bulk run for
    /// commit under `(unit, attempt)`.
    fn send_batch_blocking(&self, batch: EmittedBatch<B::BulkRun>) -> Result<()> {
        check_control(self.sender.stop.control())?;
        let is_empty = match &batch {
            EmittedBatch::Chunk(kvs) => kvs.is_empty(),
            EmittedBatch::BulkRun(run) => run.is_empty(),
        };
        if is_empty {
            return Ok(());
        }
        // The receiver closes only after a lane failed or every lane died, which `finish`
        // reports.
        self.sender
            .tx
            .blocking_send(CommitItem {
                unit: self.unit,
                attempt: self.attempt,
                payload: batch,
            })
            .map_err(|_| Error::new(ErrorKind::Other))
    }
}

/// Bounded multi-lane commit pipeline overlapping CPU KV encoding with backend commit RTTs.
///
/// Each lane commits one chunk at a time, and pipelines sharing one [`StageEnv`] run one after
/// another. [`CommitSizing`] owns the memory a pipeline holds.
///
/// The lanes stop once every [`ChunkCommitSender`] is dropped and the queue drains.
pub(crate) struct ChunkCommitPipeline {
    stop: Arc<PipelineStop>,
    workers: tokio::task::JoinSet<()>,
}

impl ChunkCommitPipeline {
    /// Starts `lanes` writer lanes, returning the pipeline and its producer handle.
    pub(crate) fn new<B: Backend>(env: &StageEnv<B>, lanes: usize) -> (Self, ChunkCommitSender<B>) {
        let (tx, rx) =
            tokio::sync::mpsc::channel::<CommitItem<B::BulkRun>>(COMMIT_QUEUE_CHUNKS as usize);
        let rx = Arc::new(tokio::sync::Mutex::new(rx));
        let stop = Arc::new(PipelineStop::new(&env.control));
        let mut lane_env = env.clone();
        lane_env.control = stop.control.clone();
        let mut workers = tokio::task::JoinSet::new();
        for _ in 0..lanes {
            let (rx_c, env_c, stop_c) = (Arc::clone(&rx), lane_env.clone(), Arc::clone(&stop));
            workers.spawn(async move {
                let drained: Result<()> = async {
                    loop {
                        check_control(&env_c.control)?;
                        let Some(item) = rx_c.lock().await.recv().await else {
                            return Ok(());
                        };
                        env_c.commit_item(item).await?;
                    }
                }
                .await;
                if let Err(error) = drained {
                    stop_c.fail(error);
                    // Unblocks a producer waiting to send.
                    rx_c.lock().await.close();
                }
            });
        }
        let sender = ChunkCommitSender {
            tx,
            backend: Arc::clone(&env.backend),
            budget: env.budget,
            stop: Arc::clone(&stop),
        };
        (Self { stop, workers }, sender)
    }

    /// Drains every lane once the producers finished with `body`, first stopping the lanes
    /// when `body` failed, and returns the first failure of the pipeline's stop scope, if any.
    pub(crate) async fn finish<T>(mut self, body: Result<T>) -> Result<T> {
        let output = body.map_err(|error| self.stop.fail(error));
        while let Some(lane) = self.workers.join_next().await {
            if let Err(panic) = lane {
                self.stop.fail(Error::with_source(ErrorKind::Other, panic));
            }
        }
        match (self.stop.take_error(), output) {
            (None, Ok(output)) => Ok(output),
            // A failed `body` recorded an error above, so the default is never used.
            (error, _) => Err(error.unwrap_or_else(|| Error::new(ErrorKind::Other))),
        }
    }
}

// ============================================================================
// Unit inputs, outputs, and tallies
// ============================================================================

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

/// In-memory output of preparing one `EmitShard` Build Unit before claiming its
/// `UnitAttempt` and streaming serving KVs.
pub(crate) struct PreparedShard {
    pub(crate) shard: u32,
    role: ShardRole,
    built: BuiltShard,
}

/// In-memory output of preparing one `EmitTreeTop` Build Unit before claiming its
/// `UnitAttempt` and streaming serving KVs.
pub(crate) struct PreparedTreeTop {
    tree: u32,
    internal_nodes: Vec<InternalNodePlan>,
}

/// Decoded `(PartitionKey, TrainedCentroid)` upper entries emitted by one heavy shard.
pub(crate) type ShardUpperEntries = Vec<(PartitionKey, TrainedCentroid)>;

/// Typed derived outputs of one Wave 0 `EmitShard` unit.
pub(crate) struct ShardEmitOutput {
    pub tally: UnitTally,
    pub locations: Vec<BucketLocations>,
    /// Present only for `ShardRole::MultiShardHeavy` shards: `(heavy_tree, entries)`.
    pub upper: Option<(u32, ShardUpperEntries)>,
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
        let tree_key = self
            .heavy_trees
            .get(tree as usize)
            .ok_or_else(Error::corruption)?;
        let tree_id = heavy_tree_id(tree)?;
        if !self.manifest.allows_tree_id(tree_id) {
            return Err(Error::corruption());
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
                    Some(map) => *map.get(&pk).ok_or_else(Error::corruption)?,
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
    /// for Wave 1.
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
        let count = u64::try_from(built.leaves.len()).map_err(|_| Error::corruption())?;
        if count == 0 {
            return Err(Error::corruption());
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
                    *leaf_parents.get(&pk).ok_or_else(Error::corruption)?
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
    pub(crate) fn prepare_shard(
        &self,
        shard: u32,
        rows: ShardRows,
        check: Check<'_>,
    ) -> Result<PreparedShard> {
        check()?;
        let expected = self
            .map
            .shard_rows()
            .get(shard as usize)
            .copied()
            .unwrap_or(0);
        if expected == 0 || rows.rows.len() as u64 != expected {
            return Err(Error::corruption());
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
            return Err(Error::corruption());
        }
        Ok(PreparedShard { shard, role, built })
    }

    /// Wave 0 emit: streams prepared leaves/partitions into `shard`'s disjoint slice and
    /// returns the unsealed [`UnitTally`], per-bucket locations, and optional `ShardUpper`
    /// entries after flushing tails.
    ///
    /// `check` must observe [`PipelineStop::control`], so that the body stops computing
    /// once a commit lane failed.
    pub(crate) fn emit_shard<B: Backend>(
        &self,
        prepared: PreparedShard,
        sender: &UnitChunkSender<B>,
        check: Check<'_>,
    ) -> Result<ShardEmitOutput> {
        let PreparedShard { shard, role, built } = prepared;
        check()?;
        let mut leaf_locs = Vec::with_capacity(built.leaves.len());
        let mut flush = |batch| sender.send_batch_blocking(batch);
        let mut emitter = TreeBatchEmitter::new(
            self.manifest,
            self.hard_limits,
            sender.budget(),
            Some(sender.backend()),
        )?;

        let (tally, upper) = match role {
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
                (
                    UnitTally::from_partitions(UnitRole::CompleteTrees, summary)?,
                    None,
                )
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
                            return Err(Error::corruption());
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
                (
                    UnitTally::from_partitions(UnitRole::CompleteTrees, summary)?,
                    None,
                )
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
                (
                    UnitTally::from_partitions(UnitRole::HeavySlice, summary)?,
                    Some((tree, upper)),
                )
            }
        };

        let locations = shard_locations_by_bucket(self.map, &built, &leaf_locs)?;
        Ok(ShardEmitOutput {
            tally,
            locations,
            upper,
        })
    }

    /// Wave 1 prepare: validates `ShardUpper` inputs (in `active_shards` order) and plans
    /// upper internal levels of one multi-shard heavy tree in memory before claiming
    /// `UnitAttempt`.
    pub(crate) fn prepare_tree_top(
        &self,
        tree: u32,
        shard_uppers: Vec<(u32, ShardUpperEntries)>,
        check: Check<'_>,
    ) -> Result<PreparedTreeTop> {
        check()?;
        let entry = self.map.heavy_tree(tree)?;
        let _ = self.heavy_tree(tree)?;
        if shard_uppers.len() != entry.active_shards.len() {
            return Err(Error::corruption());
        }
        let mut children = Vec::new();
        for (&expected_shard, (shard, shard_entries)) in
            entry.active_shards.iter().zip(shard_uppers)
        {
            check()?;
            if shard != expected_shard {
                return Err(Error::corruption());
            }
            validate_shard_upper(shard, &shard_entries)?;
            children.extend(shard_entries);
        }
        if children.is_empty() {
            return Err(Error::corruption());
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
        Ok(PreparedTreeTop {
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
    pub(crate) fn emit_tree_top<B: Backend>(
        &self,
        prepared: &PreparedTreeTop,
        sender: &UnitChunkSender<B>,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        check()?;
        let (tree_key, tree_id) = self.heavy_tree(prepared.tree)?;
        let mut flush = |batch| sender.send_batch_blocking(batch);
        let mut emitter =
            TreeBatchEmitter::new(self.manifest, self.hard_limits, sender.budget(), None::<&B>)?;
        emitter.push_tree_directory(tree_key, tree_id, PartitionKey::INITIAL_ROOT, &mut flush)?;
        self.emit_nodes(
            &mut emitter,
            tree_id,
            &prepared.internal_nodes,
            check,
            &mut flush,
        )?;
        let summary = emitter.finish(&mut flush)?;
        UnitTally::from_partitions(UnitRole::TreeTop, summary)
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
            .checked_add(u64::try_from(i).map_err(|_| Error::corruption())?)
            .ok_or_else(Error::corruption)?;
        let pk = PartitionKey::new(raw_pk).map_err(|_| Error::corruption())?;
        leaf_locs.push((tree_id, pk));
        children.push((pk, leaf.centroid.clone()));
        high_water = raw_pk;
    }
    if children.is_empty() {
        return Err(Error::corruption());
    }
    Ok((children, high_water))
}

/// Validates that one active heavy shard's `ShardUpper` entries are non-empty, strictly
/// ascending, and strictly within that shard's bit-partitioned Partition Key slice.
fn validate_shard_upper(shard: u32, entries: &[(PartitionKey, TrainedCentroid)]) -> Result<()> {
    if entries.is_empty() {
        return Err(Error::corruption());
    }
    let slice_start = shard_key_base(shard);
    let slice_end = slice_start
        .checked_add(SHARD_KEY_STRIDE)
        .ok_or_else(Error::corruption)?;
    let mut prev_pk: Option<u64> = None;
    for &(pk, _) in entries {
        let raw = pk.get();
        if raw < slice_start || raw >= slice_end || prev_pk.is_some_and(|prev| prev >= raw) {
            return Err(Error::corruption());
        }
        prev_pk = Some(raw);
    }
    Ok(())
}

/// Strictly ascending record input for [`emit_records_verified`]: either caller-streamed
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
/// source, so only undecodable spill bytes are `Corruption`. `check` is that of
/// [`UnitContext::emit_shard`].
pub(crate) fn emit_records_verified<B: Backend>(
    manifest: &IndexManifest,
    hard_limits: HardLimits,
    locs: BucketLocations,
    mut records: SortedRecordSource<'_>,
    sender: &UnitChunkSender<B>,
    check: Check<'_>,
) -> Result<UnitTally> {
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
    use crate::storage::test_support::{FailingBackend, MockBackend, test_manifest};

    /// Lanes grow with memory up to parallelism, never charge more than they were given, and
    /// one lane remains however little that is.
    #[test]
    fn commit_lanes_fit_the_memory_they_are_given() {
        const MIB: u64 = 1 << 20;
        let options = BulkWorkerOptions::new().with_parallelism(256).unwrap();
        let budget = AdmissionBudget {
            max_mutations: 2,
            max_mutation_bytes: 64 << 20,
            mutation_key_overhead_bytes: 0,
        };
        let sizing = CommitSizing::new(&options, budget);
        assert_eq!(sizing.max_lanes, MAX_WRITER_LANES);
        // One transaction never holds more than `MAX_TXN_AFFECTED_BYTES`.
        assert_eq!(sizing.chunk_bytes, 8 * MIB + 128);

        for bytes in [0, MIB, 25 * MIB, 64 * MIB, 512 * MIB, 4_096 * MIB] {
            let lanes = sizing.lanes_within(bytes);
            assert!(lanes == 1 || sizing.pipeline_bytes(lanes) <= bytes);
            assert!(lanes == MAX_WRITER_LANES || sizing.pipeline_bytes(lanes + 1) > bytes);
            let staged = sizing.lanes_staged_within(bytes);
            assert!(staged == 1 || sizing.staged_bytes(staged) <= bytes);
            assert!(staged >= lanes);
        }
        assert_eq!(sizing.lanes_within(0), 1);
        assert_eq!(sizing.lanes_within(4_096 * MIB), MAX_WRITER_LANES);
    }

    /// Environment of a fenced unit over `backend`.
    fn env<B: Backend>(backend: B) -> StageEnv<B> {
        let budget = backend.admission_budget();
        StageEnv {
            backend: Arc::new(backend),
            control: OperationOptions::default(),
            admission: CpuAdmission(None, std::marker::PhantomData),
            manifest: test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [0; 32]),
            fence: WriterGrant {
                epoch: 1,
                map_epoch: 1,
                shard_map: [0; 32],
            },
            budget,
            retry: RetryPolicy::for_build_units(),
        }
    }

    /// Once a commit lane fails, a producer's next check or send fails, so units stop
    /// computing output that can no longer commit, and `finish` reports the lane's error.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_lane_stops_producers_and_finish_reports_its_error() {
        let env = env(FailingBackend);
        let (pipeline, sender) = ChunkCommitPipeline::new(&env, 2);
        let unit_sender = sender.for_unit(0, UnitAttempt::FIRST);
        drop(sender);
        let body = tokio::task::spawn_blocking(move || -> Result<()> {
            // Every chunk commit fails (`Backend`) when its lane reads the fence.
            unit_sender.send_batch_blocking(EmittedBatch::Chunk(vec![(
                Bytes::from_static(b"k"),
                Bytes::from_static(b"v"),
            )]))?;
            // A unit keeps computing while its check passes; the lane failure stops it.
            let deadline = Instant::now() + Duration::from_secs(10);
            while check_control(unit_sender.sender.stop.control()).is_ok() {
                assert!(
                    Instant::now() < deadline,
                    "lane failure never reached the producer"
                );
                std::thread::yield_now();
            }
            unit_sender.send_batch_blocking(EmittedBatch::Chunk(vec![(
                Bytes::from_static(b"k2"),
                Bytes::new(),
            )]))
        })
        .await
        .unwrap();
        assert_eq!(
            pipeline.finish(body).await.unwrap_err().kind(),
            ErrorKind::Backend
        );
    }

    /// A unit's failure reaches a sibling that is blocked on the full queue because the
    /// backend does not open the lanes' transactions, and `finish` reports it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_unit_unblocks_a_sibling_behind_waiting_lanes() {
        let env = env(MockBackend::new().with_closed_gate());
        let (pipeline, sender) = ChunkCommitPipeline::new(&env, 1);
        let sibling = sender.for_unit(0, UnitAttempt::FIRST);
        let (sent, mut sends) = tokio::sync::mpsc::unbounded_channel();
        let blocked = tokio::task::spawn_blocking(move || {
            loop {
                sibling.send_batch_blocking(EmittedBatch::Chunk(vec![(
                    Bytes::from_static(b"k"),
                    Bytes::from_static(b"v"),
                )]))?;
                sent.send(()).unwrap();
            }
        });
        // One chunk is in the lane and one in the queue, so the next send blocks.
        for _ in 0..2 {
            sends.recv().await.unwrap();
        }
        sender.stop().fail(Error::corruption());
        drop(sender);
        let stopped = tokio::time::timeout(Duration::from_secs(20), async {
            let sibling: Result<()> = blocked.await.unwrap();
            pipeline.finish(sibling).await
        })
        .await
        .expect("a failed unit must not wait for the lanes to commit");
        assert_eq!(stopped.unwrap_err().kind(), ErrorKind::Corruption);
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
        let plan =
            BuildPlan::new(&manifest, BulkBuildOptions::new(), 1, shard_plan.clone()).unwrap();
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
            ctx.prepare_shard(shard, rows, &|| Ok(()))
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

    /// Regression test for P0 #1: on a `Light` shard retry with interior heavy trees and
    /// realistic physical key prefix overhead (`mutation_key_overhead_bytes = 256`), tight
    /// `max_mutation_bytes` (where logical bytes would fit in Txn 1 but physical bytes exceed
    /// the budget) must spill clear ops into Txn 2..M instead of failing inside `apply_clear_op`.
    #[tokio::test]
    async fn begin_unit_attempt_spills_clear_ops_on_tight_physical_budget() {
        use std::collections::BTreeMap;

        use crate::api::{BulkBuildOptions, DataType, FieldId, FieldSchema, Value};
        use crate::bulk::ShardPlan;
        use crate::bulk::plan::{HeavyTreePlan, LightPool, PackedI8Centers};
        use crate::bulk::stage::{BuildPlan, ShardMapData};
        use crate::storage::keys;
        use crate::storage::test_support::MockBackend;
        use crate::storage::values::{BuildState, IndexLifecycle};

        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
            .unwrap()
            .with_tree_key_fields(vec![FieldId(0)])
            .unwrap()
            .with_leaf_partition_entries(2, 8)
            .unwrap();
        let manifest = IndexManifest::new(
            IndexLifecycle::Building,
            crate::api::LogicalIndexId::new(1).unwrap(),
            config,
            [5; 32],
        )
        .unwrap();
        let kernel = manifest.vector_kernel().unwrap();
        let enc_tk =
            |s: &str| TreeKey::encode(&[DataType::String], &[Value::string(s).unwrap()]).unwrap();
        let shard_plan = ShardPlan {
            heavy_trees: vec![
                HeavyTreePlan {
                    tree_key: enc_tk("c"),
                    shard_start: 0,
                    shard_count: 1,
                    centers: PackedI8Centers::empty(2),
                    shard_offsets: Vec::new(),
                    super_centers: PackedI8Centers::empty(2),
                    super_children: Vec::new(),
                },
                HeavyTreePlan {
                    tree_key: enc_tk("m"),
                    shard_start: 1,
                    shard_count: 1,
                    centers: PackedI8Centers::empty(2),
                    shard_offsets: Vec::new(),
                    super_centers: PackedI8Centers::empty(2),
                    super_children: Vec::new(),
                },
            ],
            light_pool: Some(LightPool::new(1, Vec::new()).unwrap()),
            total_shards: 3,
            ..ShardPlan::default()
        };
        let plan =
            BuildPlan::new(&manifest, BulkBuildOptions::new(), 1, shard_plan.clone()).unwrap();
        let map = ShardMapData::build(&plan, &shard_plan, &manifest, kernel, &[1, 1, 1], vec![3])
            .unwrap();
        let heavy_trees = map.bind(&manifest).unwrap();
        let light_unit = map.unit_for_shard(2).unwrap();

        // `Light` shard 2 with 2 interior heavy trees produces 6 `ClearRange` ops.
        // With `overhead = 256` and `max_mutation_bytes = 900`, all 6 ops fit in *logical*
        // bytes (< 250 B total), but only 1 clear op (~550 B physical) fits per transaction
        // alongside the `UnitAttempt` put (~280 B physical) -> must spill across multiple txns.
        let budget = AdmissionBudget {
            max_mutations: 64,
            max_mutation_bytes: 900,
            mutation_key_overhead_bytes: 256,
        };
        let id = manifest.logical_index_id();
        let mut seed = BTreeMap::new();
        seed.insert(
            Bytes::from(keys::manifest_key(id)),
            Bytes::from(manifest.encode().unwrap()),
        );
        let state = BuildState {
            epoch: 1,
            map_epoch: 1,
            shard_map: map.digest(),
            units: u32::try_from(map.units().len()).unwrap(),
            total_items: map.total_rows(),
        };
        seed.insert(
            Bytes::from(keys::build_state_key(id)),
            Bytes::from(state.encode().unwrap()),
        );
        seed.insert(
            Bytes::from(keys::unit_attempt_key(id, light_unit)),
            Bytes::from(UnitAttempt::FIRST.encode()),
        );
        // Seed one orphan TreeManifest in each of the 3 light intervals plus one heavy TreeManifest.
        let orphan_keys: Vec<Bytes> = ["a", "g", "z"]
            .into_iter()
            .map(|s| Bytes::from(keys::tree_manifest_key(id, &enc_tk(s))))
            .collect();
        for k in &orphan_keys {
            seed.insert(k.clone(), Bytes::from_static(b"orphan"));
        }
        let heavy_keep = Bytes::from(keys::tree_manifest_key(id, &enc_tk("c")));
        seed.insert(heavy_keep.clone(), Bytes::from_static(b"heavy"));

        let backend = Arc::new(MockBackend::new().with_budget(budget).with_items(seed));
        let env = StageEnv {
            backend: Arc::clone(&backend),
            control: OperationOptions::default(),
            admission: CpuAdmission(None, std::marker::PhantomData),
            manifest,
            fence: WriterGrant {
                epoch: 1,
                map_epoch: 1,
                shard_map: map.digest(),
            },
            budget,
            retry: RetryPolicy::from_config(&RuntimeConfig::default()),
        };

        let attempt = env
            .begin_unit_attempt(&map, &heavy_trees, light_unit)
            .await
            .expect("physical-overhead retry clears must spill cleanly instead of LimitExceeded");
        assert_eq!(attempt.get(), 2);

        assert!(
            backend.commits() >= 4,
            "expected multi-txn spill under tight physical budget, got {} txns",
            backend.commits()
        );
        for k in &orphan_keys {
            assert!(backend.value(k).is_none(), "orphan light key not cleared");
        }
        assert_eq!(
            backend.value(&heavy_keep),
            Some(Bytes::from_static(b"heavy")),
            "interior heavy key must be preserved"
        );
    }
}
