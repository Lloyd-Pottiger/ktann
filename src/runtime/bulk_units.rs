//! Shared execution of Bulk Build Build Units over typed inputs and fenced commit lanes.
//!
//! Each unit kind is one function here, used verbatim by the local driver (typed inputs from
//! its stage store) and by the public `run_unit` primitive (inputs decoded from Stage
//! Artifacts). A unit reads its inputs through [`UnitSource`], hands derived artifacts to
//! [`UnitSink`], streams its serving KVs into a [`ChunkCommitSender`], and returns a
//! [`UnitTally`] that becomes its Unit Receipt once every chunk committed.
//!
//! Every attempt of one unit writes the same KV set with the same bytes: keys come from the
//! Unit Plan, and every algorithm here is deterministic under any parallelism.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::Bytes;
use tokio::sync::Semaphore;

use crate::api::{BulkWorkerOptions, Error, ErrorKind, OperationOptions, PartitionKey, Result};
use crate::bulk::InputSnapshot;
use crate::bulk::digest::ConservationDigest;
use crate::bulk::graphs::GraphMemoryBudget;
use crate::bulk::receipt::{PartitionSpan, UnitReceipt};
use crate::bulk::sharded::{
    AssignedLeafKey, IdFrameEntry, InternalNodePlan, Level2Node, ShardLocation, ShardState,
    UpperTreeParams, encode_leaf_shard, encode_record_group_bucket, encode_upper_tree_nodes,
    plan_grouped_upper_levels, plan_level2_group, plan_upper_tree_with_parallelism,
    verify_id_bucket,
};
use crate::bulk::stage::{UnitKind, UnitPlan};
use crate::observe::labels::Operation;
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::WriteLogicalTxn;
use crate::storage::backend::{AdmissionBudget, Backend, HardLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::IndexManifest;

use super::{
    BulkContext, CpuAdmission, MAX_WRITER_LANES, RetryPolicy, WriteFence, check_txn_fence,
    commit_raw_prepared, corrupt, effective_budget, retry_raw_write,
};

/// Internal nodes encoded (with their local graphs) per streamed upper-tree KV batch.
const UPPER_NODE_BATCH: usize = 64;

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
    pub(crate) fn send_kvs_blocking(&self, kvs: Vec<(Bytes, Bytes)>) -> Result<bool> {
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
pub(crate) struct ChunkCommitPipeline {
    failed: Arc<AtomicBool>,
    workers: tokio::task::JoinSet<Result<()>>,
}

impl ChunkCommitPipeline {
    /// Starts the epoch's writer lanes, returning the pipeline and its producer handle.
    pub(crate) fn new<B: Backend>(env: &StageEnv<B>) -> (Self, ChunkCommitSender) {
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
        (Self { failed, workers }, sender)
    }

    /// Drains every lane once the producers finished with `body`, first stopping the lanes
    /// when `body` failed; `body`'s error takes precedence over a lane error.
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
        first_err.map_or(Ok(value), Err)
    }
}

/// Records encoded per streamed Records sub-batch: half of `memory_share` at the input's
/// average record size plus per-record overhead (minimum `1` so multi-MiB payloads stay bounded).
pub(crate) fn records_per_batch(snapshot: &InputSnapshot, memory_share: usize) -> usize {
    let input = snapshot.manifest();
    let avg_record_bytes =
        usize::try_from(input.bytes() / input.items().max(1)).unwrap_or(usize::MAX);
    records_per_batch_for_avg(avg_record_bytes, memory_share)
}

fn records_per_batch_for_avg(avg_record_bytes: usize, memory_share: usize) -> usize {
    (memory_share / 2 / avg_record_bytes.saturating_add(128)).clamp(1, 16_384)
}

// ============================================================================
// Unit inputs, outputs, and tallies
// ============================================================================

/// Typed inputs of Build Units: the local driver's stage store or decoded artifacts.
pub(crate) trait UnitSource: Sync {
    /// Appends every `(Record ID, frame)` reference of `bucket`.
    fn bucket_ids(&self, bucket: u32, out: &mut Vec<IdFrameEntry>) -> Result<()>;
    /// Visits every destination shard's leaf ordinals for the Record IDs of `bucket`.
    fn bucket_locations(
        &self,
        bucket: u32,
        visit: &mut dyn FnMut(u32, Vec<ShardLocation>) -> Result<()>,
    ) -> Result<()>;
    /// Per-leaf Tree Keys and centroids of `shard` in shard-local leaf order.
    fn shard_centers(&self, shard: u32) -> Result<Vec<(TreeKey, TrainedCentroid)>>;
    /// Moves `shard`'s rows and leaves out of the source.
    fn take_shard_state(&self, shard: u32) -> Result<ShardState>;
    /// Moves `shard`'s per-leaf exact `parent_hint`s out of the source.
    fn take_leaf_parents(&self, shard: u32) -> Result<Vec<Option<PartitionKey>>>;
    /// Level-2 `(Partition Key, centroid)` pairs of `(tree, group)` (without child lists).
    fn level2_centroids(
        &self,
        tree: u32,
        group: u32,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>>;
    /// Moves level-2 nodes of `(tree, group)` out of the source for final emission.
    fn take_level2(&self, tree: u32, group: u32) -> Result<Vec<Level2Node>>;
    /// Parent of every level-2 node of `tree`.
    fn level2_parents(&self, tree: u32) -> Result<Arc<HashMap<PartitionKey, PartitionKey>>>;
}

/// Artifacts derived by tree units for later units.
pub(crate) trait UnitSink: Sync {
    fn put_leaf_parents(&self, shard: u32, parents: Vec<Option<PartitionKey>>) -> Result<()>;
    fn put_level2(&self, tree: u32, group: u32, nodes: Vec<Level2Node>) -> Result<()>;
    fn put_level2_parents(
        &self,
        tree: u32,
        parents: HashMap<PartitionKey, PartitionKey>,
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
    pub manifests: Vec<(Bytes, PartitionKey)>,
    pub location: ConservationDigest,
    pub entry: ConservationDigest,
    pub partition: ConservationDigest,
    pub child: ConservationDigest,
}

impl UnitTally {
    /// Records `pks` (written for `tree_key`) as maximal contiguous spans.
    fn add_partitions(&mut self, tree_key: &TreeKey, mut pks: Vec<u64>) -> Result<()> {
        pks.sort_unstable();
        let tk = Bytes::copy_from_slice(tree_key.as_bytes());
        let mut i = 0;
        while i < pks.len() {
            let mut j = i;
            while j + 1 < pks.len() && pks[j + 1] == pks[j] + 1 {
                j += 1;
            }
            self.partitions.push(PartitionSpan {
                tree_key: tk.clone(),
                first: PartitionKey::new(pks[i]).map_err(|_| corrupt())?,
                last: PartitionKey::new(pks[j]).map_err(|_| corrupt())?,
            });
            i = j + 1;
        }
        Ok(())
    }

    fn add_manifest(&mut self, tree_key: &TreeKey, root: PartitionKey) {
        self.manifests
            .push((Bytes::copy_from_slice(tree_key.as_bytes()), root));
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
            unit_plan: fence.unit_plan,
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

/// Immutable inputs of every unit body.
pub(crate) struct UnitContext<'a> {
    pub manifest: &'a IndexManifest,
    pub kernel: &'a VectorKernel,
    pub units: &'a UnitPlan,
    /// Tree Keys by tree index.
    pub trees: &'a [TreeKey],
    pub hard_limits: HardLimits,
    pub sample_items: usize,
    pub parallelism: usize,
    pub graph_budget: &'a GraphMemoryBudget,
    /// Records encoded per streamed Records sub-batch.
    pub records_per_batch: usize,
    pub snapshot: &'a InputSnapshot,
}

type Check<'a> = &'a (dyn Fn() -> Result<()> + Sync);

/// Runs one unit body, streaming its serving KVs into `sender`.
pub(crate) fn run_unit_body(
    ctx: &UnitContext<'_>,
    kind: UnitKind,
    source: &dyn UnitSource,
    sink: &dyn UnitSink,
    sender: &ChunkCommitSender,
    check: Check<'_>,
) -> Result<UnitTally> {
    match kind {
        UnitKind::Records { bucket } => ctx.records(bucket, source, sender, check),
        UnitKind::HeavyTree { tree } => ctx.heavy_tree(tree, source, sink, sender, check),
        UnitKind::Level2Plan { tree, group } => ctx.level2_plan(tree, group, source, sink, check),
        UnitKind::LightTrees { shard } => ctx.light_trees(shard, source, sink, sender, check),
        UnitKind::TreeTop { tree } => ctx.tree_top(tree, source, sink, sender, check),
        UnitKind::Leaves { shard } => ctx.leaves(shard, source, sender, check),
        UnitKind::Level2Emit { tree, group } => ctx.level2_emit(tree, group, source, sender, check),
    }
}

impl UnitContext<'_> {
    fn params(&self) -> UpperTreeParams {
        UpperTreeParams::new(self.manifest, self.sample_items, self.parallelism)
    }

    fn tree_key(&self, tree: u32) -> Result<&TreeKey> {
        self.trees.get(tree as usize).ok_or_else(corrupt)
    }

    fn max_internal(&self) -> u64 {
        u64::from(self.manifest.config().max_internal_partition_entries())
    }

    /// Loads `(Partition Key, centroid)` of every non-root leaf of `tree` in `shards`.
    fn load_tree_leaves(
        &self,
        tree: u32,
        shards: &[u32],
        source: &dyn UnitSource,
        check: Check<'_>,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        let mut out = Vec::new();
        for &s in shards {
            check()?;
            let assigned = self.units.assigned(s)?;
            let centers = source.shard_centers(s)?;
            if centers.len() != assigned.len() {
                return Err(corrupt());
            }
            for (ak, (_, centroid)) in assigned.into_iter().zip(centers) {
                if ak.tree_id == tree && !ak.is_single_leaf_root {
                    out.push((ak.partition_key, centroid));
                }
            }
        }
        Ok(out)
    }

    /// Streams `nodes` in sorted batches of [`UPPER_NODE_BATCH`] partitions.
    fn send_nodes(
        &self,
        tree_key: &TreeKey,
        nodes: &[InternalNodePlan],
        threads: usize,
        tally: &mut UnitTally,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<bool> {
        for batch in nodes.chunks(UPPER_NODE_BATCH) {
            let enc = encode_upper_tree_nodes(
                self.manifest,
                self.kernel,
                tree_key,
                batch,
                self.graph_budget,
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

    /// Exact `parent_hint` of every leaf of `shard`: `None` for a single-leaf root, `ROOT`
    /// for two-level trees, and the planned parent (`deep[tree][pk - 2]`) otherwise.
    fn shard_parents(
        &self,
        shard: u32,
        deep: &HashMap<u32, Vec<u64>>,
    ) -> Result<Vec<Option<PartitionKey>>> {
        self.units
            .assigned(shard)?
            .into_iter()
            .map(|ak| {
                if ak.is_single_leaf_root {
                    return Ok(None);
                }
                if self.units.tree_total(ak.tree_id)? <= self.max_internal() {
                    return Ok(Some(PartitionKey::INITIAL_ROOT));
                }
                let parents = deep.get(&ak.tree_id).ok_or_else(corrupt)?;
                let slot = usize::try_from(ak.partition_key.get() - 2).map_err(|_| corrupt())?;
                Ok(Some(
                    PartitionKey::new(*parents.get(slot).ok_or_else(corrupt)?)
                        .map_err(|_| corrupt())?,
                ))
            })
            .collect()
    }

    fn records(
        &self,
        bucket: u32,
        source: &dyn UnitSource,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        // Global Record-ID uniqueness is verified per bucket before any of its KVs is sent.
        let mut ids = Vec::new();
        source.bucket_ids(bucket, &mut ids)?;
        let id_refs = verify_id_bucket(ids)?;
        let mut locs: Vec<(Bytes, TreeKey, PartitionKey)> = Vec::with_capacity(id_refs.len());
        source.bucket_locations(bucket, &mut |shard, list| {
            check()?;
            for (id, ordinal) in list {
                let (tree, pk) = self.units.leaf_key(shard, ordinal)?;
                locs.push((id, self.tree_key(tree)?.clone(), pk));
            }
            Ok(())
        })?;
        if id_refs.len() != locs.len() || id_refs.is_empty() {
            return Err(corrupt());
        }
        locs.sort_unstable_by(|x, y| x.0.cmp(&y.0));

        let mut tally = UnitTally {
            records: locs.len() as u64,
            record_ids: Some((id_refs[0].0.clone(), id_refs[id_refs.len() - 1].0.clone())),
            ..UnitTally::default()
        };
        let mut reader = self.snapshot.frame_reader();
        let mut id_iter = id_refs.into_iter();
        let mut loc_iter = locs.into_iter();
        loop {
            let sub_refs: Vec<_> = id_iter.by_ref().take(self.records_per_batch).collect();
            if sub_refs.is_empty() {
                break;
            }
            let sub_locs: Vec<_> = loc_iter.by_ref().take(sub_refs.len()).collect();
            let (kvs, loc_lt) = encode_record_group_bucket(
                self.manifest,
                &mut reader,
                sub_refs,
                sub_locs,
                self.hard_limits,
                check,
            )?;
            tally.kvs += kvs.len() as u64;
            tally.location.add_assign(loc_lt);
            if !sender.send_kvs_blocking(kvs)? {
                break;
            }
        }
        Ok(tally)
    }

    /// Plans and emits a whole heavy tree held in memory at once.
    fn heavy_tree(
        &self,
        tree: u32,
        source: &dyn UnitSource,
        sink: &dyn UnitSink,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        let heavy = self.units.heavy_of(tree).ok_or_else(corrupt)?;
        let tree_key = self.tree_key(tree)?;
        let total = self.units.tree_total(tree)?;
        let children = self.load_tree_leaves(tree, &heavy.shards, source, check)?;
        let planned = plan_upper_tree_with_parallelism(
            self.manifest,
            self.kernel,
            tree_key,
            total,
            children,
            self.params(),
            self.hard_limits,
            check,
        )?;
        let deep = HashMap::from([(tree, planned.leaf_parents)]);
        for &s in &heavy.shards {
            sink.put_leaf_parents(s, self.shard_parents(s, &deep)?)?;
        }
        let mut tally = UnitTally::default();
        tally.add_manifest(tree_key, PartitionKey::INITIAL_ROOT);
        tally.add_partitions(
            tree_key,
            planned
                .internal_nodes
                .iter()
                .map(|n| n.partition.get())
                .collect(),
        )?;
        tally.kvs += 1;
        if sender.send_kvs_blocking(vec![planned.tree_manifest_kv])? {
            self.send_nodes(
                tree_key,
                &planned.internal_nodes,
                self.parallelism,
                &mut tally,
                sender,
                check,
            )?;
        }
        Ok(tally)
    }

    /// Plans level 2 over one group of a grouped heavy tree within its key reservation.
    fn level2_plan(
        &self,
        tree: u32,
        group: u32,
        source: &dyn UnitSource,
        sink: &dyn UnitSink,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        let heavy = self.units.heavy_of(tree).ok_or_else(corrupt)?;
        let g = heavy.groups.get(group as usize).ok_or_else(corrupt)?;
        let leaves = self.load_tree_leaves(tree, &g.shards, source, check)?;
        let mut high_water = g.level2_first - 1;
        let nodes = plan_level2_group(self.kernel, self.params(), leaves, &mut high_water, check)?;
        if high_water >= g.level2_first + g.leaves {
            return Err(corrupt());
        }
        let mut parent_of: HashMap<PartitionKey, PartitionKey> = HashMap::new();
        for node in &nodes {
            for &leaf in &node.children {
                parent_of.insert(leaf, node.partition);
            }
        }
        for &s in &g.shards {
            let parents = self
                .units
                .assigned(s)?
                .into_iter()
                .filter(|ak| ak.tree_id == tree)
                .map(|ak| parent_of.get(&ak.partition_key).copied().map(Some))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(corrupt)?;
            sink.put_leaf_parents(s, parents)?;
        }
        sink.put_level2(tree, group, nodes)?;
        Ok(UnitTally::default())
    }

    /// Plans levels `>= 3` over every level-2 node of a grouped heavy tree.
    fn tree_top(
        &self,
        tree: u32,
        source: &dyn UnitSource,
        sink: &dyn UnitSink,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        let heavy = self.units.heavy_of(tree).ok_or_else(corrupt)?;
        let tree_key = self.tree_key(tree)?;
        let total = self.units.tree_total(tree)?;
        let mut level2 = Vec::new();
        for group in 0..heavy.groups.len() as u32 {
            check()?;
            level2.extend(source.level2_centroids(tree, group)?);
        }
        // Level-2 reservations end at `2L + 1`; upper levels allocate after them.
        let reserved_end = total.checked_mul(2).and_then(|n| n.checked_add(1));
        let upper = plan_grouped_upper_levels(
            self.manifest,
            self.kernel,
            tree_key,
            level2,
            reserved_end.ok_or_else(corrupt)?,
            self.params(),
            self.hard_limits,
            check,
        )?;
        let mut tally = UnitTally::default();
        tally.add_manifest(tree_key, PartitionKey::INITIAL_ROOT);
        tally.add_partitions(
            tree_key,
            upper
                .upper_nodes
                .iter()
                .map(|n| n.partition.get())
                .collect(),
        )?;
        tally.kvs += 1;
        if sender.send_kvs_blocking(vec![upper.tree_manifest_kv])? {
            self.send_nodes(
                tree_key,
                &upper.upper_nodes,
                self.parallelism,
                &mut tally,
                sender,
                check,
            )?;
        }
        sink.put_level2_parents(tree, upper.level2_parents)?;
        Ok(tally)
    }

    /// Emits one group's level-2 partitions under the parents chosen by `TreeTop`.
    fn level2_emit(
        &self,
        tree: u32,
        group: u32,
        source: &dyn UnitSource,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        let heavy = self.units.heavy_of(tree).ok_or_else(corrupt)?;
        let g = heavy.groups.get(group as usize).ok_or_else(corrupt)?;
        let tree_key = self.tree_key(tree)?;
        let parents = source.level2_parents(tree)?;
        let mut leaves: HashMap<PartitionKey, TrainedCentroid> = self
            .load_tree_leaves(tree, &g.shards, source, check)?
            .into_iter()
            .collect();
        let planned = source
            .take_level2(tree, group)?
            .into_iter()
            .map(|node| {
                Ok(InternalNodePlan {
                    partition: node.partition,
                    level: 2,
                    parent_hint: Some(*parents.get(&node.partition).ok_or_else(corrupt)?),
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
        let mut tally = UnitTally::default();
        tally.add_partitions(
            tree_key,
            planned.iter().map(|n| n.partition.get()).collect(),
        )?;
        self.send_nodes(
            tree_key,
            &planned,
            self.parallelism,
            &mut tally,
            sender,
            check,
        )?;
        Ok(tally)
    }

    /// Plans and emits every tree living in light Coarse Shard `shard` in one sorted batch.
    fn light_trees(
        &self,
        shard: u32,
        source: &dyn UnitSource,
        sink: &dyn UnitSink,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        let assigned = self.units.assigned(shard)?;
        let centers = source.shard_centers(shard)?;
        if centers.len() != assigned.len() {
            return Err(corrupt());
        }
        let mut by_tree: BTreeMap<u32, Vec<(PartitionKey, TrainedCentroid)>> = BTreeMap::new();
        for (ak, (_, centroid)) in assigned.iter().zip(centers) {
            let children = by_tree.entry(ak.tree_id).or_default();
            if !ak.is_single_leaf_root {
                children.push((ak.partition_key, centroid));
            }
        }
        let mut tally = UnitTally::default();
        let mut deep = HashMap::new();
        let mut kvs = Vec::new();
        for (tree, children) in by_tree {
            check()?;
            let tree_key = self.tree_key(tree)?;
            let planned = plan_upper_tree_with_parallelism(
                self.manifest,
                self.kernel,
                tree_key,
                self.units.tree_total(tree)?,
                children,
                self.params(),
                self.hard_limits,
                check,
            )?;
            tally.add_manifest(tree_key, PartitionKey::INITIAL_ROOT);
            tally.add_partitions(
                tree_key,
                planned
                    .internal_nodes
                    .iter()
                    .map(|n| n.partition.get())
                    .collect(),
            )?;
            tally.kvs += 1;
            kvs.push(planned.tree_manifest_kv);
            let enc = encode_upper_tree_nodes(
                self.manifest,
                self.kernel,
                tree_key,
                &planned.internal_nodes,
                self.graph_budget,
                self.hard_limits,
                self.parallelism,
                check,
            )?;
            tally.kvs += enc.kvs.len() as u64;
            tally.partition.add_assign(enc.edge_def_digest);
            tally.child.add_assign(enc.edge_ref_digest);
            kvs.extend(enc.kvs);
            deep.insert(tree, planned.leaf_parents);
        }
        sink.put_leaf_parents(shard, self.shard_parents(shard, &deep)?)?;
        kvs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        sender.send_kvs_blocking(kvs)?;
        Ok(tally)
    }

    /// Emits every leaf partition of `shard`.
    fn leaves(
        &self,
        shard: u32,
        source: &dyn UnitSource,
        sender: &ChunkCommitSender,
        check: Check<'_>,
    ) -> Result<UnitTally> {
        let state = source.take_shard_state(shard)?;
        let assigned = self.units.assigned(shard)?;
        let parents = source.take_leaf_parents(shard)?;
        if state.leaves.len() != assigned.len() || parents.len() != assigned.len() {
            return Err(corrupt());
        }
        let enc = encode_leaf_shard(
            self.manifest,
            &state,
            &assigned,
            &parents,
            self.hard_limits,
            check,
        )?;
        let mut tally = UnitTally {
            leaf_entries: enc.records,
            kvs: enc.kvs.len() as u64,
            entry: enc.membership_digest,
            partition: enc.edge_def_digest,
            ..UnitTally::default()
        };
        for run in self.units.runs(shard)? {
            let tree_key = self.tree_key(run.tree)?;
            tally.add_partitions(
                tree_key,
                (run.first..run.first + u64::from(run.count)).collect(),
            )?;
        }
        sender.send_kvs_blocking(enc.kvs)?;
        Ok(tally)
    }
}

/// Leaf-key helpers over the Unit Plan's shard runs.
impl UnitPlan {
    /// Leaf runs of `shard` in shard-local leaf order.
    pub(crate) fn runs(&self, shard: u32) -> Result<&[crate::bulk::stage::LeafRun]> {
        self.shard_runs
            .get(shard as usize)
            .map(Vec::as_slice)
            .ok_or_else(corrupt)
    }

    /// Assigned keys of every leaf of `shard` in shard-local leaf order.
    pub(crate) fn assigned(&self, shard: u32) -> Result<Vec<AssignedLeafKey>> {
        let mut out = Vec::new();
        for run in self.runs(shard)? {
            let single = self.tree_total(run.tree)? == 1;
            for i in 0..u64::from(run.count) {
                out.push(AssignedLeafKey {
                    tree_id: run.tree,
                    partition_key: PartitionKey::new(run.first + i).map_err(|_| corrupt())?,
                    is_single_leaf_root: single,
                });
            }
        }
        Ok(out)
    }

    /// `(tree, Partition Key)` of the `ordinal`-th leaf of `shard`.
    pub(crate) fn leaf_key(&self, shard: u32, ordinal: u32) -> Result<(u32, PartitionKey)> {
        let runs = self.runs(shard)?;
        let i = runs.partition_point(|r| r.ordinal + r.count <= ordinal);
        let run = runs.get(i).ok_or_else(corrupt)?;
        if ordinal < run.ordinal {
            return Err(corrupt());
        }
        let pk = run.first + u64::from(ordinal - run.ordinal);
        Ok((run.tree, PartitionKey::new(pk).map_err(|_| corrupt())?))
    }
}

// ============================================================================
// Pure stage bodies shared by every driver
// ============================================================================

/// Builds and refines one destination shard's leaves, returning the shard state and its
/// `(Tree Key, leaf count)` runs in shard-local leaf order.
pub(crate) fn build_shard(
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    sample_items: usize,
    refinement_rounds: u8,
    parallelism: usize,
    rows: crate::bulk::sharded::ShardRows,
    check: Check<'_>,
) -> Result<(ShardState, Vec<(TreeKey, u32)>)> {
    let state = if rows.rows.is_empty() {
        ShardState {
            rows,
            leaves: Vec::new(),
        }
    } else {
        crate::bulk::sharded::build_shard_leaves_with_parallelism(
            manifest,
            kernel,
            sample_items,
            rows,
            refinement_rounds,
            parallelism,
            check,
        )?
    };
    // Leaves are grouped by Tree Key within a shard, so runs stay compact.
    let mut runs: Vec<(TreeKey, u32)> = Vec::new();
    for leaf in &state.leaves {
        match runs.last_mut() {
            Some((tk, n)) if tk.as_bytes() == leaf.tree_key.as_bytes() => {
                *n = n.checked_add(1).ok_or_else(corrupt)?;
            }
            _ => runs.push((leaf.tree_key.clone(), 1)),
        }
    }
    Ok((state, runs))
}

#[cfg(test)]
mod tests {
    use super::records_per_batch_for_avg;

    #[test]
    fn records_per_batch_clamps_down_to_one_for_large_payloads() {
        let mib = 1024 * 1024;
        // 4 MiB records under an 8 MiB share must not floor to 16 (which would buffer 64+ MiB).
        assert_eq!(records_per_batch_for_avg(4 * mib, 8 * mib), 1);
        assert_eq!(records_per_batch_for_avg(256, 512 * mib), 16_384);
    }
}
