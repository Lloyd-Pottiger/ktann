//! Shared execution of Bulk Build Units over typed inputs and fenced commit lanes.
//!
//! Each unit kind is one function here, used verbatim by the local driver (typed inputs from
//! its `ShuffleStore`) and by the public `run_unit` primitive (inputs decoded from Stage
//! Artifacts). A unit reads its inputs through [`UnitSource`], hands derived artifacts to
//! [`UnitSink`], streams its serving KVs into a [`ChunkCommitSender`], and returns a
//! [`UnitTally`] that becomes its Unit Receipt once every chunk committed.
//!
//! Every attempt of one unit writes the same KV set with the same bytes: keys come from the
//! Shard Map's bit-partitioned key slices, and every algorithm here is deterministic under
//! any parallelism.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::Bytes;
use tokio::sync::Semaphore;

use crate::api::{
    BulkWorkerOptions, Error, ErrorKind, OperationOptions, PartitionKey, Record, Result, TreeId,
};
use crate::bulk::digest::ConservationDigest;
use crate::bulk::receipt::{PartitionSpan, UnitReceipt};
use crate::bulk::sharded::{
    BucketLocations, InternalNodePlan, LeafAssignment, ShardRows, UpperTreeParams,
    build_shard_leaves_with_parallelism, encode_leaf_slice, encode_upper_tree_nodes,
    plan_self_contained_tree, plan_shard_level2, plan_tree_top, shard_locations_by_bucket,
    tree_key_digest_128, verify_bucket_locations,
};
use crate::bulk::spill::SortedSpillRecords;
use crate::bulk::stage::{
    SHARD_KEY_STRIDE, ShardMap, ShardRole, TREE_TOP_KEY_BASE, UnitKind, heavy_tree_id,
    self_contained_tree_id, shard_key_base,
};
use crate::observe::labels::Operation;
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::WriteLogicalTxn;
use crate::storage::backend::{AdmissionBudget, Backend, HardLimits};
use crate::storage::bulk_emit::{RecordGroupEntry, encode_record_group};
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexManifest, source};

use super::{
    BulkContext, CpuAdmission, MAX_WRITER_LANES, RetryPolicy, WriteFence, check_txn_fence,
    commit_raw_prepared, corrupt, effective_budget, retry_raw_write,
};

/// Internal nodes encoded per streamed upper-tree KV batch.
const UPPER_NODE_BATCH: usize = 64;

/// Flush threshold (in KV entries) for batching multiple small light trees inside a
/// `SelfContained` shard into fewer backend transactions.
const SELF_CONTAINED_FLUSH_KVS: usize = 1_024;

// ============================================================================
// Fenced commit lanes
// ============================================================================

/// Backend, fence, and admission context shared by the units of one epoch in one process.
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
            commit_sem: Arc::new(Semaphore::new(writer_lanes)),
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

    /// Commits one sorted chunk of blind puts; an unknown outcome retries the same puts,
    /// which is idempotent because every attempt of a unit writes identical bytes.
    async fn commit_chunk(&self, chunk: Vec<(Bytes, Bytes)>) -> Result<()> {
        let _permit = self
            .commit_sem
            .acquire()
            .await
            .map_err(|_| Error::new(ErrorKind::Other))?;
        let chunk_ref = chunk.as_slice();
        retry_raw_write(
            &self.control,
            Operation::RunBulkBuild,
            self.retry,
            || async {
                let prepared = async {
                    let mut txn = self.begin_fenced_txn().await?;
                    txn.apply_sorted_blind_puts(chunk_ref).await?;
                    Ok((Some(txn), ()))
                }
                .await;
                commit_raw_prepared(prepared).await
            },
        )
        .await
    }

    /// Fails fast when the fence no longer holds, before a unit does any work.
    pub(crate) async fn check_fence(&self) -> Result<()> {
        let txn = self.begin_fenced_txn().await?;
        txn.rollback().await;
        Ok(())
    }
}

/// Bounded producer handle pushing pre-sorted KV chunks into a [`ChunkCommitPipeline`].
#[derive(Clone)]
pub(crate) struct ChunkCommitSender {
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
    pub(crate) fn new(env: &StageEnv<B>) -> (Self, ChunkCommitSender) {
        let lanes = env.writer_lanes;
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
        let sender = ChunkCommitSender {
            tx,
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
    /// when `body` failed; `body`'s error takes precedence over a lane error. On success it
    /// waits for the backend to make every chunk durable
    /// ([`Backend::sync_commits`]), since chunk commits may be acknowledged earlier.
    pub(crate) async fn finish<T>(mut self, body: Result<T>) -> Result<T> {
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
        let value = body?;
        if let Some(error) = first_err {
            return Err(error);
        }
        self.backend.sync_commits().await?;
        Ok(value)
    }
}

/// Maximum records encoded per streamed `EmitRecords` sub-batch.
const MAX_RECORDS_PER_BATCH: usize = 16_384;

// ============================================================================
// Unit inputs, outputs, and tallies
// ============================================================================

/// Typed inputs of `EmitShard` and `EmitTreeTop` Build Units: the local driver's
/// `ShuffleStore` or decoded Stage Artifacts.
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

/// What one unit wrote, accumulated while it streams KVs.
#[derive(Default)]
pub(crate) struct UnitTally {
    pub records: u64,
    pub leaf_entries: u64,
    pub kvs: u64,
    pub record_ids: Option<(Bytes, Bytes)>,
    pub partitions: Vec<PartitionSpan>,
    pub manifests: Vec<(Bytes, TreeId, PartitionKey)>,
    pub location: ConservationDigest,
    pub entry: ConservationDigest,
    pub partition: ConservationDigest,
    pub child: ConservationDigest,
}

impl UnitTally {
    fn add_span(&mut self, tree_id: TreeId, first: PartitionKey, last: PartitionKey) {
        self.partitions.push(PartitionSpan {
            tree_id,
            first,
            last,
        });
    }

    /// Records `pks` (written for `tree_id`) as maximal contiguous spans.
    fn add_partitions(&mut self, tree_id: TreeId, mut pks: Vec<u64>) -> Result<()> {
        pks.sort_unstable();
        let mut i = 0;
        while i < pks.len() {
            let mut j = i;
            while j + 1 < pks.len() && pks[j + 1] == pks[j] + 1 {
                j += 1;
            }
            self.partitions.push(PartitionSpan {
                tree_id,
                first: PartitionKey::new(pks[i]).map_err(|_| corrupt())?,
                last: PartitionKey::new(pks[j]).map_err(|_| corrupt())?,
            });
            i = j + 1;
        }
        Ok(())
    }

    fn add_manifest(&mut self, tree_key: &TreeKey, tree_id: TreeId, root: PartitionKey) {
        self.manifests
            .push((Bytes::copy_from_slice(tree_key.as_bytes()), tree_id, root));
    }

    /// Accounts encoded internal partitions and streams them.
    fn send_upper(
        &mut self,
        enc: crate::bulk::sharded::EncodedUpperTree,
        sender: &ChunkCommitSender,
    ) -> Result<bool> {
        self.kvs += enc.kvs.len() as u64;
        self.partition.add_assign(enc.edge_def_digest);
        self.child.add_assign(enc.edge_ref_digest);
        sender.send_kvs_blocking(enc.kvs)
    }

    /// Seals the tally into a receipt in canonical list order.
    pub(crate) fn into_receipt(mut self, fence: WriteFence, unit: u32) -> UnitReceipt {
        self.partitions.sort_unstable();
        self.manifests.sort_unstable();
        UnitReceipt {
            epoch: fence.epoch,
            shard_map: fence.shard_map,
            unit,
            record_ids: self.record_ids,
            records: self.records,
            leaf_entries: self.leaf_entries,
            kvs: self.kvs,
            partitions: self.partitions,
            tree_manifests: self.manifests,
            location_digest: self.location,
            entry_digest: self.entry,
            partition_digest: self.partition,
            child_digest: self.child,
        }
    }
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

/// Runs one `EmitShard` or `EmitTreeTop` unit body, streaming its serving KVs into `sender`.
pub(crate) fn run_unit_body(
    ctx: &UnitContext<'_>,
    kind: UnitKind,
    source: &dyn UnitSource,
    sink: &dyn UnitSink,
    sender: &ChunkCommitSender,
    check: Check<'_>,
) -> Result<UnitTally> {
    match kind {
        UnitKind::EmitShard { shard } => ctx.emit_shard(shard, source, sink, sender, check),
        UnitKind::EmitTreeTop { tree } => ctx.emit_tree_top(tree, source, sender, check),
        UnitKind::EmitRecords { .. } => Err(Error::invalid_argument()),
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

    /// Streams `nodes` in sorted batches of [`UPPER_NODE_BATCH`] partitions.
    fn send_nodes(
        &self,
        tree_id: TreeId,
        nodes: &[InternalNodePlan],
        threads: usize,
        tally: &mut UnitTally,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<bool> {
        for batch in nodes.chunks(UPPER_NODE_BATCH) {
            let enc = encode_upper_tree_nodes(
                self.manifest,
                tree_id,
                batch,
                self.hard_limits,
                threads,
                check,
            )?;
            if !tally.send_upper(enc, sender)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Wave 0: builds leaves for `shard`, emits its partitions directly into its disjoint
    /// Partition Key slice, and writes `ShardLocations` (plus `ShardUpper` for multi-shard
    /// heavy trees).
    fn emit_shard(
        &self,
        shard: u32,
        source: &dyn UnitSource,
        sink: &dyn UnitSink,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<UnitTally> {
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
        let opts = self.map.options();
        let built = build_shard_leaves_with_parallelism(
            self.manifest,
            self.kernel,
            opts.sample_items,
            rows,
            opts.refinement_rounds,
            self.parallelism,
            check,
        )?;
        if built.leaves.is_empty() {
            return Err(corrupt());
        }

        let zero_tree_key = self.manifest.is_zero_tree_key();
        let mut tally = UnitTally::default();
        let mut leaf_locs = Vec::with_capacity(built.leaves.len());

        match self.map.shard_role(shard)? {
            ShardRole::SelfContained => {
                let mut kvs = Vec::new();
                let mut open = true;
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
                        self_contained_tree_id(shard, local_tree_idx)?
                    };
                    local_tree_idx = local_tree_idx
                        .checked_add(1)
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                    let count = run.len() as u64;

                    if count == 1 {
                        let pk = PartitionKey::INITIAL_ROOT;
                        leaf_locs.push((tree_id, pk));
                        let planned = plan_self_contained_tree(
                            self.manifest,
                            self.kernel,
                            tree_key,
                            tree_id,
                            vec![(pk, run[0].centroid.clone())],
                            self.params(),
                            self.hard_limits,
                            check,
                        )?;
                        let enc_leaf = encode_leaf_slice(
                            self.manifest,
                            &built.rows,
                            run,
                            &[LeafAssignment {
                                tree_id,
                                partition_key: pk,
                                parent_hint: None,
                                is_single_leaf_root: true,
                            }],
                            self.hard_limits,
                            check,
                        )?;
                        tally.add_manifest(tree_key, tree_id, pk);
                        tally.add_span(tree_id, pk, pk);
                        tally.leaf_entries += enc_leaf.records;
                        tally.entry.add_assign(enc_leaf.membership_digest);
                        tally.partition.add_assign(enc_leaf.edge_def_digest);
                        tally.kvs += 2 + enc_leaf.kvs.len() as u64;
                        kvs.push(planned.tree_manifest_kv);
                        kvs.push(planned.tree_reverse_kv);
                        kvs.extend(enc_leaf.kvs);
                    } else {
                        let mut children = Vec::with_capacity(run.len());
                        for (i, leaf) in run.iter().enumerate() {
                            let pk = PartitionKey::new(2 + i as u64).map_err(|_| corrupt())?;
                            leaf_locs.push((tree_id, pk));
                            children.push((pk, leaf.centroid.clone()));
                        }
                        let planned = plan_self_contained_tree(
                            self.manifest,
                            self.kernel,
                            tree_key,
                            tree_id,
                            children,
                            self.params(),
                            self.hard_limits,
                            check,
                        )?;
                        if planned.internal_nodes.is_empty()
                            || planned.internal_nodes[0].partition != PartitionKey::INITIAL_ROOT
                        {
                            return Err(corrupt());
                        }
                        let max_internal = planned
                            .internal_nodes
                            .last()
                            .map_or(1, |n| n.partition.get());
                        let max_pk = PartitionKey::new((1 + count).max(max_internal))
                            .map_err(|_| corrupt())?;

                        // Accumulate this tree's TreeManifest, TreeReverse, LeafCounters, and
                        // Partition KVs; the batch sorts strictly by raw key before flushing to
                        // `apply_sorted_blind_puts`.
                        tally.add_manifest(tree_key, tree_id, PartitionKey::INITIAL_ROOT);
                        tally.add_span(tree_id, PartitionKey::INITIAL_ROOT, max_pk);
                        tally.kvs += 2;
                        kvs.push(planned.tree_manifest_kv);
                        kvs.push(planned.tree_reverse_kv);

                        let enc_root = encode_upper_tree_nodes(
                            self.manifest,
                            tree_id,
                            &planned.internal_nodes[..1],
                            self.hard_limits,
                            self.parallelism,
                            check,
                        )?;
                        tally.kvs += enc_root.kvs.len() as u64;
                        tally.partition.add_assign(enc_root.edge_def_digest);
                        tally.child.add_assign(enc_root.edge_ref_digest);
                        kvs.extend(enc_root.kvs);

                        let mut assignments = Vec::with_capacity(run.len());
                        for i in 0..run.len() {
                            let pk = PartitionKey::new(2 + i as u64).map_err(|_| corrupt())?;
                            let parent = *planned.child_parents.get(&pk).ok_or_else(corrupt)?;
                            assignments.push(LeafAssignment {
                                tree_id,
                                partition_key: pk,
                                parent_hint: Some(parent),
                                is_single_leaf_root: false,
                            });
                        }
                        let enc_leaves = encode_leaf_slice(
                            self.manifest,
                            &built.rows,
                            run,
                            &assignments,
                            self.hard_limits,
                            check,
                        )?;
                        tally.leaf_entries += enc_leaves.records;
                        tally.kvs += enc_leaves.kvs.len() as u64;
                        tally.entry.add_assign(enc_leaves.membership_digest);
                        tally.partition.add_assign(enc_leaves.edge_def_digest);
                        kvs.extend(enc_leaves.kvs);

                        if planned.internal_nodes.len() > 1 {
                            let enc_rest = encode_upper_tree_nodes(
                                self.manifest,
                                tree_id,
                                &planned.internal_nodes[1..],
                                self.hard_limits,
                                self.parallelism,
                                check,
                            )?;
                            tally.kvs += enc_rest.kvs.len() as u64;
                            tally.partition.add_assign(enc_rest.edge_def_digest);
                            tally.child.add_assign(enc_rest.edge_ref_digest);
                            kvs.extend(enc_rest.kvs);
                        }
                    }

                    if open && kvs.len() >= SELF_CONTAINED_FLUSH_KVS {
                        let mut batch = std::mem::take(&mut kvs);
                        batch.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                        open = sender.send_kvs_blocking(batch)?;
                    }
                    start = end;
                }
                if open && !kvs.is_empty() {
                    kvs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                    let _ = sender.send_kvs_blocking(kvs)?;
                }
            }
            ShardRole::HeavyTwoLevel { tree } => {
                let (tree_key, tree_id) = self.heavy_tree(tree)?;
                if built.leaves.iter().any(|l| l.tree_key != *tree_key) {
                    return Err(corrupt());
                }
                let base = shard_key_base(shard);
                let count = built.leaves.len() as u64;
                if count > SHARD_KEY_STRIDE {
                    return Err(Error::new(ErrorKind::LimitExceeded));
                }
                let mut assignments = Vec::with_capacity(built.leaves.len());
                let mut upper_entries = Vec::with_capacity(built.leaves.len());
                for (i, leaf) in built.leaves.iter().enumerate() {
                    let pk = PartitionKey::new(base + i as u64).map_err(|_| corrupt())?;
                    leaf_locs.push((tree_id, pk));
                    assignments.push(LeafAssignment {
                        tree_id,
                        partition_key: pk,
                        parent_hint: Some(PartitionKey::INITIAL_ROOT),
                        is_single_leaf_root: false,
                    });
                    upper_entries.push((pk, leaf.centroid.clone()));
                }
                let enc = encode_leaf_slice(
                    self.manifest,
                    &built.rows,
                    &built.leaves,
                    &assignments,
                    self.hard_limits,
                    check,
                )?;
                tally.leaf_entries = enc.records;
                tally.kvs = enc.kvs.len() as u64;
                tally.entry = enc.membership_digest;
                tally.partition = enc.edge_def_digest;
                tally.add_span(
                    tree_id,
                    PartitionKey::new(base).map_err(|_| corrupt())?,
                    PartitionKey::new(base + count - 1).map_err(|_| corrupt())?,
                );
                let _ = sender.send_kvs_blocking(enc.kvs)?;
                sink.put_shard_upper(tree, shard, upper_entries)?;
            }
            ShardRole::HeavyThreeLevel { tree } => {
                let (tree_key, tree_id) = self.heavy_tree(tree)?;
                if built.leaves.iter().any(|l| l.tree_key != *tree_key) {
                    return Err(corrupt());
                }
                let base = shard_key_base(shard);
                let key_limit = base
                    .checked_add(SHARD_KEY_STRIDE)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                let count = built.leaves.len() as u64;
                if count >= SHARD_KEY_STRIDE {
                    return Err(Error::new(ErrorKind::LimitExceeded));
                }
                let mut leaf_children = Vec::with_capacity(built.leaves.len());
                for (i, leaf) in built.leaves.iter().enumerate() {
                    let pk = PartitionKey::new(base + i as u64).map_err(|_| corrupt())?;
                    leaf_locs.push((tree_id, pk));
                    leaf_children.push((pk, leaf.centroid.clone()));
                }
                let mut high_water = base + count - 1;
                let l2_nodes = plan_shard_level2(
                    self.kernel,
                    self.params(),
                    leaf_children,
                    &mut high_water,
                    key_limit,
                    check,
                )?;
                let mut leaf_parents: HashMap<PartitionKey, PartitionKey> =
                    HashMap::with_capacity(built.leaves.len());
                for node in &l2_nodes {
                    for &(child_pk, _) in &node.children {
                        leaf_parents.insert(child_pk, node.partition);
                    }
                }
                let mut assignments = Vec::with_capacity(built.leaves.len());
                for &(tid, pk) in &leaf_locs {
                    let parent = *leaf_parents.get(&pk).ok_or_else(corrupt)?;
                    assignments.push(LeafAssignment {
                        tree_id: tid,
                        partition_key: pk,
                        parent_hint: Some(parent),
                        is_single_leaf_root: false,
                    });
                }
                let enc_leaves = encode_leaf_slice(
                    self.manifest,
                    &built.rows,
                    &built.leaves,
                    &assignments,
                    self.hard_limits,
                    check,
                )?;
                tally.leaf_entries = enc_leaves.records;
                tally.kvs = enc_leaves.kvs.len() as u64;
                tally.entry = enc_leaves.membership_digest;
                tally.partition = enc_leaves.edge_def_digest;
                tally.add_span(
                    tree_id,
                    PartitionKey::new(base).map_err(|_| corrupt())?,
                    PartitionKey::new(high_water).map_err(|_| corrupt())?,
                );
                if sender.send_kvs_blocking(enc_leaves.kvs)? {
                    self.send_nodes(
                        tree_id,
                        &l2_nodes,
                        self.parallelism,
                        &mut tally,
                        sender,
                        check,
                    )?;
                }
                let upper_entries = l2_nodes
                    .into_iter()
                    .map(|n| (n.partition, n.centroid))
                    .collect();
                sink.put_shard_upper(tree, shard, upper_entries)?;
            }
        }

        let by_bucket = shard_locations_by_bucket(self.map, &built, &leaf_locs)?;
        sink.put_shard_locations(shard, by_bucket)?;
        Ok(tally)
    }

    /// Wave 1: plans and emits `TreeManifest`, `TreeReverse`, `ROOT`, and upper levels of one
    /// multi-shard heavy tree from its `ShardUpper` inputs.
    fn emit_tree_top(
        &self,
        tree: u32,
        source: &dyn UnitSource,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        let entry = self.map.heavy_tree(tree)?;
        let (tree_key, tree_id) = self.heavy_tree(tree)?;
        let mut children = Vec::new();
        for &s in &entry.active_shards {
            check()?;
            children.extend(source.take_shard_upper(tree, s)?);
        }
        if children.is_empty() {
            return Err(corrupt());
        }
        let start_level = if entry.three_level { 3 } else { 2 };
        let planned = plan_tree_top(
            self.manifest,
            self.kernel,
            tree_key,
            tree_id,
            children,
            start_level,
            TREE_TOP_KEY_BASE - 1,
            self.params(),
            self.hard_limits,
            check,
        )?;
        let mut tally = UnitTally::default();
        tally.add_manifest(tree_key, tree_id, PartitionKey::INITIAL_ROOT);
        tally.add_partitions(
            tree_id,
            planned
                .internal_nodes
                .iter()
                .map(|n| n.partition.get())
                .collect(),
        )?;
        tally.kvs += 2;
        // `TreeManifest` (`0x03/...`) sorts strictly before `TreeReverse` (`0x04/[tid]`).
        let meta_kvs = vec![planned.tree_manifest_kv, planned.tree_reverse_kv];
        debug_assert!(meta_kvs[0].0 < meta_kvs[1].0);
        if sender.send_kvs_blocking(meta_kvs)? {
            self.send_nodes(
                tree_id,
                &planned.internal_nodes,
                self.parallelism,
                &mut tally,
                sender,
                check,
            )?;
        }
        Ok(tally)
    }
}

/// Strictly ascending record input for [`emit_records_body`]: either caller-streamed
/// [`Record`]s (external `emit_records` and local `InMemory`) or spilled canonical source
/// frames (local `Spilled`).
pub(crate) enum SortedRecordSource<'a> {
    Records(Box<dyn Iterator<Item = Result<Record>> + 'a>),
    Spilled(SortedSpillRecords),
}

/// Wave 1 (`EmitRecords`): verifies global Record-ID uniqueness within `bucket` against
/// `locs` before sending any KV, then streams `VectorRecord`, `OpaquePayload`, and
/// `RecordLocation` in strictly ascending Record-ID order under `memory_share`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared Wave 1 EmitRecords body for both external record streams and local ShuffleStore"
)]
pub(crate) fn emit_records_body(
    manifest: &IndexManifest,
    map: &ShardMap,
    bucket: u32,
    hard_limits: HardLimits,
    memory_share: usize,
    locations: BucketLocations,
    mut records: SortedRecordSource<'_>,
    sender: &ChunkCommitSender,
    check: Check<'_>,
) -> Result<UnitTally> {
    let BucketLocations {
        tree_digests,
        mut locs,
    } = locations;
    // Global Record-ID uniqueness is verified per bucket before any of its KVs is sent.
    verify_bucket_locations(bucket, map, &mut locs)?;
    if let SortedRecordSource::Spilled(ref spilled) = records
        && spilled.len() != locs.len()
    {
        return Err(corrupt());
    }

    let mut tally = UnitTally {
        records: locs.len() as u64,
        record_ids: Some((locs[0].0.clone(), locs[locs.len() - 1].0.clone())),
        ..UnitTally::default()
    };
    let batch_byte_limit = (memory_share / 2).max(1);
    let mut batch: Vec<RecordGroupEntry> = Vec::new();
    let mut batch_bytes = 0_usize;
    let mut prev_id: Option<Bytes> = None;
    let mut open = true;

    for (idx, (expected_id, tree_id, leaf)) in locs.into_iter().enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let expected_tk_digest = *tree_digests.get(&tree_id).ok_or_else(corrupt)?;
        let (fields_bytes, record_bytes, payload_bytes) = match &mut records {
            SortedRecordSource::Records(iter) => {
                let mut rec = iter.next().ok_or_else(Error::invalid_argument)??;
                if let Some(prev) = &prev_id {
                    match rec.id().cmp(prev) {
                        std::cmp::Ordering::Equal => {
                            return Err(Error::new(ErrorKind::RecordAlreadyExists));
                        }
                        std::cmp::Ordering::Less => return Err(Error::invalid_argument()),
                        std::cmp::Ordering::Greater => {}
                    }
                }
                if rec.id() != &expected_id {
                    return Err(Error::invalid_argument());
                }
                let (actual_tk, fields_bytes, record_bytes, payload_bytes) =
                    source::encode_serving_parts(manifest, &mut rec)?;
                if tree_key_digest_128(&actual_tk) != expected_tk_digest {
                    return Err(Error::invalid_argument());
                }
                prev_id = Some(expected_id.clone());
                (fields_bytes, record_bytes, payload_bytes)
            }
            SortedRecordSource::Spilled(spilled) => {
                let (actual_id, raw) = spilled.next_frame()?.ok_or_else(corrupt)?;
                if actual_id != expected_id {
                    return Err(corrupt());
                }
                let (decoded_id, actual_tk, fields_bytes, record_bytes, payload_bytes) =
                    source::split_serving_bytes(manifest, raw)?;
                if decoded_id != expected_id
                    || tree_key_digest_128(&actual_tk) != expected_tk_digest
                {
                    return Err(corrupt());
                }
                (fields_bytes, record_bytes, payload_bytes)
            }
        };

        let entry_bytes = record_bytes
            .len()
            .saturating_add(payload_bytes.as_ref().map_or(0, Bytes::len))
            .saturating_add(128);
        batch_bytes = batch_bytes.saturating_add(entry_bytes);
        batch.push(RecordGroupEntry {
            id: expected_id,
            tree_id,
            leaf,
            fields_bytes,
            record_bytes,
            payload_bytes,
        });

        if batch.len() >= MAX_RECORDS_PER_BATCH || batch_bytes >= batch_byte_limit {
            let (kvs, loc_lt) =
                encode_record_group(manifest, hard_limits, std::mem::take(&mut batch), check)?;
            batch_bytes = 0;
            tally.kvs += kvs.len() as u64;
            tally.location.add_assign(loc_lt);
            if !sender.send_kvs_blocking(kvs)? {
                open = false;
                break;
            }
        }
    }

    if open {
        // Reject any extra trailing records beyond `locs`.
        match &mut records {
            SortedRecordSource::Records(iter) => {
                if let Some(extra) = iter.next() {
                    extra?;
                    return Err(Error::invalid_argument());
                }
            }
            SortedRecordSource::Spilled(spilled) => {
                if spilled.next_frame()?.is_some() {
                    return Err(corrupt());
                }
            }
        }
        if !batch.is_empty() {
            let (kvs, loc_lt) = encode_record_group(manifest, hard_limits, batch, check)?;
            tally.kvs += kvs.len() as u64;
            tally.location.add_assign(loc_lt);
            let _ = sender.send_kvs_blocking(kvs)?;
        }
    }
    Ok(tally)
}
