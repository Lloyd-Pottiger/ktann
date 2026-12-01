//! Unified sharded Bulk Build worker claims, transaction chunking, and workspace reclamation.

use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;

use crate::api::{
    BulkBuildReport, BulkWorkerOptions, Error, ErrorKind, LogicalIndexId, OperationOptions,
    PartitionKey, Result,
};
use crate::bulk::sharded::LeafPlan;
use crate::bulk::{LtHash, ShardPlan};
use crate::observe::labels::Operation;
use crate::storage::backend::{AdmissionBudget, Backend, HardLimits, ScanLimits, WriteTxn};
use crate::storage::keys::{self, LogicalKey};
use crate::storage::values::{
    BuildDescriptor, BuildPhase, BuildState, BuildWorkspace, IndexLifecycle, IndexManifest,
    MAX_SPLIT_KEYS, PersistentValue,
};
use crate::storage::{LogicalRange, LogicalScanCursor, ReadLogicalTxn, WriteLogicalTxn};

use super::{
    CpuAdmission, OperationContext,
    lifecycle::{self, RetryPolicy},
};

#[path = "bulk_pipeline.rs"]
pub(crate) mod bulk_pipeline;

pub(super) const MAX_WRITER_LANES: usize = 8;
const MAX_TXN_AFFECTED_BYTES: usize = 8 * 1024 * 1024;

pub(crate) fn non_zero_token() -> Result<[u8; 32]> {
    let mut token = [0_u8; 32];
    getrandom::fill(&mut token).map_err(|e| Error::with_source(ErrorKind::Other, e))?;
    if token == [0_u8; 32] {
        token[0] = 1;
    }
    Ok(token)
}

pub(crate) fn now_ms() -> Result<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .ok_or_else(|| Error::new(ErrorKind::Other))
}

pub(crate) fn expiry(delay: Duration) -> Result<u64> {
    let delay_ms = u64::try_from(delay.as_nanos().div_ceil(1_000_000))
        .map_err(|_| Error::invalid_argument())?;
    now_ms()?
        .checked_add(delay_ms)
        .ok_or_else(Error::invalid_argument)
}

#[derive(Clone, Copy)]
pub(crate) struct WriteFence {
    pub epoch: u64,
    pub owner: [u8; 32],
}

/// Coordinates background lease heartbeats with foreground chunk/completion commits
/// on the same `BuildUnit` so a worker never conflict-aborts its own transactions.
/// Chunk commits take a shared read lock (allowing multi-lane pipelining), while lease
/// renewals and unit completion take an exclusive write lock.
#[derive(Clone)]
pub(crate) struct UnitLease {
    pub stage: u8,
    pub unit: u32,
    pub owner: [u8; 32],
    pub lock: Arc<tokio::sync::RwLock<()>>,
}

/// Bulk-build execution context borrowing a foreground [`OperationContext`],
/// owning bulk-only prepared-commit classification, compute, and retry policy.
pub(crate) struct BulkContext<'a, B: Backend> {
    context: &'a mut OperationContext<B>,
    retry: RetryPolicy,
}

impl<'a, B: Backend> BulkContext<'a, B> {
    pub(crate) fn new(context: &'a mut OperationContext<B>, retry: RetryPolicy) -> Self {
        Self { context, retry }
    }

    pub(crate) fn backend(&self) -> Arc<B> {
        self.context.backend()
    }

    pub(crate) fn options(&self) -> &OperationOptions {
        &self.context.options
    }

    pub(crate) const fn retry(&self) -> RetryPolicy {
        self.retry
    }

    pub(crate) fn checkpoint(&self) -> Result<()> {
        self.context.checkpoint()
    }

    pub(crate) fn cpu_admission(&self) -> CpuAdmission<B> {
        self.context.cpu_admission()
    }

    /// Runs synchronous CPU/disk work off Tokio with control access while retaining foreground admission.
    pub(crate) async fn compute<T: Send + 'static>(
        &self,
        work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.context.compute(work).await
    }

    /// Runs synchronous CPU/disk work off Tokio while retaining foreground admission
    /// and cancelling inner loops if the owning async future drops.
    pub(crate) async fn blocking<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.context.compute(|_options| work()).await
    }

    /// Commits an optional prepared write transaction through the foreground commit boundary,
    /// classifying prepare-time aborts separately from commit-time errors for retry loops.
    pub(crate) async fn commit_prepared<W, T>(
        &mut self,
        prepared: Result<(Option<WriteLogicalTxn<'_, W>>, T)>,
    ) -> CommitStep<T>
    where
        W: WriteTxn,
    {
        match prepared {
            Ok((None, out)) => CommitStep::Done(out),
            Ok((Some(txn), out)) => match self.context.commit(|start| txn.commit_with(start)).await
            {
                Ok(()) => CommitStep::Done(out),
                Err(e) => CommitStep::CommitFailed(e),
            },
            Err(e) if e.kind() == ErrorKind::RetryableAbort => CommitStep::PrepareAbort,
            Err(e) => CommitStep::Fatal(e),
        }
    }
}

/// Fencing mode shared across writer `BuildUnit` stages and frozen `STAGE_VALIDATE` slices.
#[derive(Clone, Copy)]
pub(crate) enum StageFence {
    Write(WriteFence),
    Validate { epoch: u64 },
}

impl StageFence {
    #[must_use]
    pub(crate) const fn epoch(self) -> u64 {
        match self {
            Self::Write(wf) => wf.epoch,
            Self::Validate { epoch } => epoch,
        }
    }

    #[must_use]
    pub(crate) const fn operation(self) -> Operation {
        match self {
            Self::Write(_) => Operation::RunBulkBuild,
            Self::Validate { .. } => Operation::PublishBulkBuild,
        }
    }

    pub(crate) fn warm_keys(self, id: LogicalIndexId, ukey: Option<LogicalKey>) -> Vec<LogicalKey> {
        let mut warm = Vec::with_capacity(3);
        warm.push(LogicalKey::Manifest(id));
        warm.push(LogicalKey::BuildState(id));
        if let Some(uk) = ukey {
            warm.push(uk);
        }
        warm
    }
}

/// Policy for handling [`ErrorKind::CommitOutcomeUnknown`] in [`retry_ctx_write`].
#[derive(Clone, Copy)]
pub(crate) enum UnknownCommit {
    /// Idempotent writes may retry and resolve the outcome on the next snapshot.
    Retry,
    /// Non-idempotent identity/epoch allocations must return `CommitOutcomeUnknown` immediately.
    Propagate,
}

/// Outcome of one prepare-and-commit write attempt before retry policy resolution.
pub(crate) enum CommitStep<T> {
    Done(T),
    PrepareAbort,
    CommitFailed(Error),
    Fatal(Error),
}

impl<T> CommitStep<T> {
    pub(crate) async fn resolve(
        self,
        op: Operation,
        retry: RetryPolicy,
        attempts: &mut u32,
        unknown: UnknownCommit,
    ) -> Result<Option<T>> {
        match self {
            Self::Done(v) => Ok(Some(v)),
            Self::PrepareAbort => {
                retry.wait_or_exhaust(op, attempts).await?;
                Ok(None)
            }
            Self::CommitFailed(e)
                if matches!(unknown, UnknownCommit::Propagate)
                    && e.kind() == ErrorKind::CommitOutcomeUnknown =>
            {
                Err(e)
            }
            Self::CommitFailed(e) => {
                retry.after_commit_error(op, attempts, e).await?;
                Ok(None)
            }
            Self::Fatal(e) => Err(e),
        }
    }
}

pub(crate) async fn commit_raw_prepared<W: WriteTxn, T>(
    prepared: Result<(Option<WriteLogicalTxn<'_, W>>, T)>,
) -> CommitStep<T> {
    match prepared {
        Ok((None, out)) => CommitStep::Done(out),
        Ok((Some(txn), out)) => match txn.commit().await {
            Ok(()) => CommitStep::Done(out),
            Err(e) => CommitStep::CommitFailed(e),
        },
        Err(e) if e.kind() == ErrorKind::RetryableAbort => CommitStep::PrepareAbort,
        Err(e) => CommitStep::Fatal(e),
    }
}

/// Executes a context-managed bootstrap write transaction with bounded retries.
pub(crate) async fn retry_ctx_write<'b, B, T, F, Fut>(
    bulk: &mut BulkContext<'_, B>,
    backend: &'b B,
    budget: AdmissionBudget,
    op: Operation,
    unknown: UnknownCommit,
    mut prepare: F,
) -> Result<T>
where
    B: Backend,
    F: FnMut(WriteLogicalTxn<'b, B::WriteTxn<'b>>) -> Fut,
    Fut: Future<Output = Result<(Option<WriteLogicalTxn<'b, B::WriteTxn<'b>>>, T)>>,
{
    let retry = bulk.retry();
    let mut attempts = 0;
    loop {
        let step = {
            bulk.checkpoint()?;
            let prepared = match backend.begin_write().await {
                Ok(raw) => {
                    prepare(WriteLogicalTxn::bootstrap(
                        raw,
                        backend.hard_limits(),
                        budget,
                    ))
                    .await
                }
                Err(e) => Err(e),
            };
            bulk.commit_prepared(prepared).await
        };
        if let Some(done) = step.resolve(op, retry, &mut attempts, unknown).await? {
            return Ok(done);
        }
    }
}

/// Executes a non-context write transaction step with bounded retries.
pub(crate) async fn retry_raw_write<T, F, Fut>(
    control: &OperationOptions,
    op: Operation,
    retry: RetryPolicy,
    mut step: F,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = CommitStep<T>>,
{
    let mut attempts = 0;
    loop {
        super::check_control(control)?;
        let outcome = step().await;
        if let Some(done) = outcome
            .resolve(op, retry, &mut attempts, UnknownCommit::Retry)
            .await?
        {
            return Ok(done);
        }
    }
}

/// Executes a read-only backend step with bounded `RetryableAbort` retries and control checks.
pub(crate) async fn retry_read<T, F, Fut>(
    control: &OperationOptions,
    op: Operation,
    retry: RetryPolicy,
    mut step: F,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut attempts = 0;
    loop {
        super::check_control(control)?;
        match step().await {
            Ok(v) => return Ok(v),
            Err(e) if e.kind() == ErrorKind::RetryableAbort => {
                retry.wait_or_exhaust(op, &mut attempts).await?;
            }
            Err(e) => return Err(e),
        }
    }
}

/// Shared root advisory lock retained across native workspace IO; exclusive cleanup
/// cannot delete directories while any local worker holds a shared lock.
pub(crate) fn lock_root(root: &Path, exclusive: bool) -> Result<File> {
    let path = root.join(".ktann-build-lock");
    if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(Error::invalid_argument());
    }
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(io)?;
    let result = if exclusive {
        lock.try_lock()
    } else {
        lock.try_lock_shared()
    };
    result.map_err(|e| match e {
        std::fs::TryLockError::WouldBlock => Error::new(ErrorKind::BulkBuildBusy),
        std::fs::TryLockError::Error(e) => io(e),
    })?;
    Ok(lock)
}

/// Reads and conflict-protects the exact handle identity before lifecycle decisions.
pub(crate) async fn manifest<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    expected: &IndexManifest,
) -> Result<IndexManifest> {
    match txn
        .get_for_update(LogicalKey::Manifest(expected.logical_index_id()))
        .await?
    {
        Some(PersistentValue::IndexManifest(m)) if m.has_same_immutable_identity(expected) => Ok(m),
        None => Err(Error::new(ErrorKind::IndexNotFound)),
        _ => Err(corrupt()),
    }
}

/// Entry-point lifecycle check (`Active` rejects reservation/schedule/manual restart with `InvalidArgument`).
pub(crate) async fn building<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    expected: &IndexManifest,
) -> Result<()> {
    match manifest(txn, expected).await?.lifecycle() {
        IndexLifecycle::Building => Ok(()),
        IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
        IndexLifecycle::Active => Err(Error::invalid_argument()),
    }
}

/// Classifies a read-only `Manifest` lookup for an in-flight worker or validator.
pub(crate) fn check_manifest_building_in_flight(
    value: Option<&PersistentValue>,
    expected: &IndexManifest,
) -> Result<()> {
    match value {
        None => Err(Error::new(ErrorKind::IndexNotFound)),
        Some(PersistentValue::IndexManifest(m)) if m.has_same_immutable_identity(expected) => {
            match m.lifecycle() {
                IndexLifecycle::Building => Ok(()),
                IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
                IndexLifecycle::Active => Err(Error::new(ErrorKind::BulkBuildSuperseded)),
            }
        }
        _ => Err(corrupt()),
    }
}

/// In-flight lifecycle check for worker tasks, validation slices, and sealing (`Active` means
/// a peer already published this build and supersedes our in-flight attempt).
pub(crate) async fn building_in_flight<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    expected: &IndexManifest,
) -> Result<()> {
    match manifest(txn, expected).await?.lifecycle() {
        IndexLifecycle::Building => Ok(()),
        IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
        IndexLifecycle::Active => Err(Error::new(ErrorKind::BulkBuildSuperseded)),
    }
}

async fn normalize_workspace_root<B: Backend>(
    bulk: &BulkContext<'_, B>,
    root: std::path::PathBuf,
) -> Result<std::path::PathBuf> {
    bulk.blocking(move || {
        let root = fs::canonicalize(root).map_err(io)?;
        if !fs::metadata(&root).map_err(io)?.is_dir() {
            return Err(Error::invalid_argument());
        }
        Ok(root)
    })
    .await
}

enum CompleteDispatch {
    Active(IndexManifest),
    NeedsRun,
    ReadyToPublish,
}

/// Classifies the current durable build phase from one `(Manifest, BuildState)` snapshot.
async fn dispatch_complete<B: Backend>(
    bulk: &BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
) -> Result<CompleteDispatch> {
    let id = index.logical_index_id();
    let backend = bulk.backend();
    retry_read(
        bulk.options(),
        Operation::RunBulkBuild,
        bulk.retry(),
        || {
            let backend = Arc::clone(&backend);
            async move {
                let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
                let fetched = txn
                    .batch_get(vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)])
                    .await?;
                if fetched.len() != 2 {
                    return Err(Error::new(ErrorKind::Backend));
                }
                match &fetched[0] {
                    None => return Err(Error::new(ErrorKind::IndexNotFound)),
                    Some(PersistentValue::IndexManifest(m))
                        if m.has_same_immutable_identity(index) =>
                    {
                        match m.lifecycle() {
                            IndexLifecycle::Active => {
                                return Ok(CompleteDispatch::Active(m.clone()));
                            }
                            IndexLifecycle::Dropping => {
                                return Err(Error::new(ErrorKind::IndexDropping));
                            }
                            IndexLifecycle::Building => {}
                        }
                    }
                    _ => return Err(corrupt()),
                }
                match &fetched[1] {
                    Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor => {
                        if let Some(kind) = s.failure {
                            return Err(Error::new(kind));
                        }
                        if s.epoch > 0
                            && matches!(s.phase, BuildPhase::Loaded | BuildPhase::Validating)
                        {
                            Ok(CompleteDispatch::ReadyToPublish)
                        } else {
                            Ok(CompleteDispatch::NeedsRun)
                        }
                    }
                    _ => Err(corrupt()),
                }
            }
        },
    )
    .await
}

async fn complete_attempt<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
    report: &mut BulkBuildReport,
) -> Result<IndexManifest> {
    match dispatch_complete(bulk, index, descriptor).await? {
        CompleteDispatch::Active(active) => Ok(active),
        CompleteDispatch::ReadyToPublish => {
            let started = Instant::now();
            let publication = super::bulk_publish::publish_with_bulk(
                bulk,
                index.clone(),
                descriptor.clone(),
                Some(options),
            )
            .await;
            report.publish += started.elapsed();
            publication
        }
        CompleteDispatch::NeedsRun => {
            let pub_elapsed = report.publish;
            *report =
                run_normalized(bulk, index.clone(), descriptor.clone(), options.clone()).await?;
            report.publish = pub_elapsed;
            let started = Instant::now();
            let publication = super::bulk_publish::publish_with_bulk(
                bulk,
                index.clone(),
                descriptor.clone(),
                Some(options),
            )
            .await;
            report.publish += started.elapsed();
            publication
        }
    }
}

/// Resumes the durable phase and atomically publishes the original identity.
pub(crate) async fn complete<B: Backend>(
    context: &mut OperationContext<B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    options: BulkWorkerOptions,
    retry: RetryPolicy,
) -> Result<(IndexManifest, BulkBuildReport)> {
    options.validate()?;
    let mut bulk = BulkContext::new(context, retry);
    let mut attempts = 0;
    let mut report = BulkBuildReport::default();
    let id = index.logical_index_id();
    loop {
        bulk.checkpoint()?;
        let result = complete_attempt(&mut bulk, &index, &descriptor, &options, &mut report).await;

        let result = match result {
            Ok(active) => Ok(active),
            Err(error) => match super::bulk_publish::already_active_retry(&bulk, &index).await {
                Ok(Some(active)) => Ok(active),
                _ => Err(error),
            },
        };
        match result {
            Ok(active) => {
                let started = Instant::now();
                match cleanup_with_bulk(&mut bulk, id).await {
                    Err(error) if error.kind() == ErrorKind::BulkBuildBusy => {}
                    result => result?,
                }
                report.publish += started.elapsed();
                report.rotation_seed = *index.rotation_seed();
                return Ok((active, report));
            }
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::BulkBuildBusy | ErrorKind::BulkBuildSuperseded
                ) && !retry.would_exhaust(attempts) =>
            {
                retry.wait(attempts).await;
                attempts += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

/// Runs sharded construction and backend emission, leaving the index in `Loaded`.
#[cfg(any(test, feature = "test-support"))]
pub(crate) async fn run<B: Backend>(
    context: &mut OperationContext<B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    options: BulkWorkerOptions,
    retry: RetryPolicy,
) -> Result<BulkBuildReport> {
    let mut bulk = BulkContext::new(context, retry);
    run_normalized(&mut bulk, index, descriptor, options).await
}

async fn peer_completed_loading<B: Backend>(
    bulk: &BulkContext<'_, B>,
    expected: &IndexManifest,
) -> Result<Option<Option<BuildState>>> {
    let id = expected.logical_index_id();
    let backend = bulk.backend();
    retry_read(
        bulk.options(),
        Operation::RunBulkBuild,
        bulk.retry(),
        || {
            let backend = Arc::clone(&backend);
            async move {
                let mut rtxn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
                let Some(PersistentValue::IndexManifest(m)) =
                    rtxn.get(LogicalKey::Manifest(id)).await?
                else {
                    return Ok(None);
                };
                if !m.has_same_immutable_identity(expected) {
                    return Err(corrupt());
                }
                match m.lifecycle() {
                    IndexLifecycle::Active => Ok(Some(None)),
                    IndexLifecycle::Building => match rtxn.get(LogicalKey::BuildState(id)).await? {
                        Some(PersistentValue::BuildState(s))
                            if matches!(s.phase, BuildPhase::Loaded | BuildPhase::Validating) =>
                        {
                            Ok(Some(Some(s)))
                        }
                        _ => Ok(None),
                    },
                    IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
                }
            }
        },
    )
    .await
}

fn report_from_loaded(index: &IndexManifest, state: Option<BuildState>) -> BulkBuildReport {
    match state {
        Some(s) => BulkBuildReport {
            records: s.total_records,
            trees: s.trees,
            partitions: s.partitions,
            entries: s.total_entries,
            rotation_seed: *index.rotation_seed(),
            ..BulkBuildReport::default()
        },
        None => BulkBuildReport {
            rotation_seed: *index.rotation_seed(),
            ..BulkBuildReport::default()
        },
    }
}

async fn run_normalized<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    options: BulkWorkerOptions,
) -> Result<BulkBuildReport> {
    options.validate()?;
    let collab = options.distributed_workers > 1;
    if collab
        && super::bulk_publish::already_active_retry(bulk, &index)
            .await?
            .is_some()
    {
        return Ok(report_from_loaded(&index, None));
    }

    let in_memory =
        options.distributed_workers == 1 && fits_in_memory(&index, &descriptor, &options);
    let (options, lock) = if in_memory {
        (options, Arc::new(None))
    } else {
        let Some(raw_root) = options.workspace.clone() else {
            return Err(Error::new(ErrorKind::LimitExceeded));
        };
        let root = normalize_workspace_root(bulk, raw_root).await?;
        let mut options = options.with_workspace(root.clone())?;
        options.validate()?;
        let lock = Arc::new(Some(bulk.blocking(move || lock_root(&root, false)).await?));
        // Clear any trailing relative assumptions; `options.workspace` is canonicalized.
        let _ = &mut options;
        (options, lock)
    };

    let (workspace, options, fence, compute_kv_lthash) =
        match claim(bulk, &index, &descriptor, options, in_memory).await {
            Ok(ClaimOutcome::AlreadyLoaded(s)) => {
                return Ok(report_from_loaded(&index, s));
            }
            Ok(ClaimOutcome::Claimed {
                workspace,
                options,
                fence,
                compute_kv_lthash,
            }) => (workspace, options, fence, compute_kv_lthash),
            Err(e) if collab && e.kind() == ErrorKind::BulkBuildSuperseded => {
                if let Some(s) = peer_completed_loading(bulk, &index).await? {
                    return Ok(report_from_loaded(&index, s));
                }
                return Err(e);
            }
            Err(e) => return Err(e),
        };

    let work_dir = if let Some(ws) = &workspace {
        let dir = ws.directory();
        let guard = lock.clone();
        let dir_c = dir.clone();
        bulk.blocking(move || {
            let _lock = guard;
            fs::create_dir_all(&dir_c).map_err(io)?;
            File::open(dir_c.parent().expect("workspace root"))
                .and_then(|f| f.sync_all())
                .map_err(io)
        })
        .await?;
        Some(dir)
    } else {
        None
    };

    let result = bulk_pipeline::run_pipeline(
        bulk,
        &index,
        &descriptor,
        &options,
        work_dir,
        fence,
        compute_kv_lthash,
        in_memory,
        lock,
    )
    .await;
    if let Err(error) = &result {
        if collab
            && error.kind() == ErrorKind::BulkBuildSuperseded
            && let Some(s) = peer_completed_loading(bulk, &index).await?
        {
            return Ok(report_from_loaded(&index, s));
        }
        record_failure(bulk, &index, fence.epoch, Some(fence), error.kind()).await?;
    }
    result
}

fn fits_in_memory(
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
) -> bool {
    let items = descriptor.input().items();
    if items == 0 {
        return true;
    }
    let effective_mem = options.memory_bytes as u64;
    let dim = index.config().dimension() as u64;
    let per_row = dim.saturating_mul(4).saturating_add(320);
    let wave_size = (options.parallelism.clamp(1, 16)) as u64;
    let est_segments = items.div_ceil(16_384).max(1);
    let avg_seg_bytes = descriptor.input().bytes() / est_segments;
    let wave_frame_bytes = avg_seg_bytes.saturating_mul(wave_size.min(est_segments));
    let seg_overhead = items.min(16_384).saturating_mul(per_row);
    let needed = items
        .saturating_mul(per_row)
        .saturating_add(wave_frame_bytes)
        .saturating_add(seg_overhead)
        .saturating_add(4096);
    needed <= effective_mem
}

enum ClaimOutcome {
    AlreadyLoaded(Option<BuildState>),
    Claimed {
        workspace: Option<BuildWorkspace>,
        options: BulkWorkerOptions,
        fence: WriteFence,
        compute_kv_lthash: bool,
    },
}

/// Claims or joins the build epoch and installs `BuildState.writer_token`.
/// Persists `BuildWorkspace` only when `!in_memory`.
async fn claim<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: BulkWorkerOptions,
    in_memory: bool,
) -> Result<ClaimOutcome> {
    let ws_token = non_zero_token()?;
    let writer_token = non_zero_token()?;
    let backend = bulk.backend();
    let budget = backend.admission_budget();
    let _ = effective_budget(budget, options.max_txn_mutations, options.max_txn_bytes)?;
    let id = index.logical_index_id();
    let options_ref = &options;

    retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::RunBulkBuild,
        UnknownCommit::Propagate,
        |mut txn| async move {
            let current_manifest = manifest(&mut txn, index).await?;
            match current_manifest.lifecycle() {
                IndexLifecycle::Building => {}
                IndexLifecycle::Dropping => return Err(Error::new(ErrorKind::IndexDropping)),
                IndexLifecycle::Active if options_ref.distributed_workers > 1 => {
                    txn.rollback().await;
                    return Ok((None, ClaimOutcome::AlreadyLoaded(None)));
                }
                IndexLifecycle::Active => return Err(Error::invalid_argument()),
            }
            let existing_state = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor => s,
                _ => return Err(corrupt()),
            };
            if let Some(kind) = existing_state.failure {
                return Err(Error::new(kind));
            }
            if existing_state.epoch > 0 {
                if existing_state.phase == BuildPhase::Validating
                    || existing_state.writer_token == [0; 32]
                {
                    return Err(Error::new(ErrorKind::BulkBuildSuperseded));
                }
                if existing_state.phase == BuildPhase::Loaded {
                    txn.rollback().await;
                    return Ok((None, ClaimOutcome::AlreadyLoaded(Some(existing_state))));
                }
            }

            let mut mutated = false;
            let workspace = if in_memory {
                None
            } else {
                let root = options_ref
                    .workspace
                    .as_ref()
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                let collaborative = options_ref.distributed_workers > 1;
                match txn.get_for_update(LogicalKey::BuildWorkspace(id)).await? {
                    None => {
                        let ws = BuildWorkspace {
                            root: root.clone(),
                            token: ws_token,
                            collaborative,
                        };
                        txn.put(
                            LogicalKey::BuildWorkspace(id),
                            PersistentValue::BuildWorkspace(ws.clone()),
                        )
                        .await?;
                        mutated = true;
                        Some(ws)
                    }
                    Some(PersistentValue::BuildWorkspace(w)) => {
                        if &w.root != root || w.collaborative != collaborative {
                            return Err(Error::invalid_argument());
                        }
                        Some(w)
                    }
                    _ => return Err(corrupt()),
                }
            };

            let (fence, compute_kv_lthash) =
                if options_ref.distributed_workers > 1 && existing_state.epoch > 0 {
                    let epoch_computes_kv_lthash = existing_state.expected_kv_lthash.is_some();
                    if options_ref.validate_before_activate && !epoch_computes_kv_lthash {
                        return Err(Error::invalid_argument());
                    }
                    (
                        WriteFence {
                            epoch: existing_state.epoch,
                            owner: existing_state.writer_token,
                        },
                        epoch_computes_kv_lthash,
                    )
                } else {
                    let next_epoch = existing_state
                        .epoch
                        .checked_add(1)
                        .ok_or_else(|| Error::new(ErrorKind::IdExhausted))?;
                    let fence = WriteFence {
                        epoch: next_epoch,
                        owner: writer_token,
                    };
                    let compute_kv_lthash = options_ref.validate_before_activate;
                    let state = BuildState {
                        descriptor: existing_state.descriptor,
                        phase: if in_memory {
                            BuildPhase::Loading
                        } else {
                            BuildPhase::Preparing
                        },
                        epoch: fence.epoch,
                        writer_token: fence.owner,
                        failure: None,
                        total_records: descriptor.input().items(),
                        total_entries: 0,
                        trees: 0,
                        partitions: 0,
                        expected_kv_lthash: compute_kv_lthash.then_some(LtHash::ZERO),
                        validation_split_keys: Vec::new(),
                    };
                    txn.put(
                        LogicalKey::BuildState(id),
                        PersistentValue::BuildState(state),
                    )
                    .await?;
                    mutated = true;
                    (fence, compute_kv_lthash)
                };

            let outcome = ClaimOutcome::Claimed {
                workspace,
                options: options_ref.clone(),
                fence,
                compute_kv_lthash,
            };
            if !mutated {
                txn.rollback().await;
                return Ok((None, outcome));
            }
            Ok((Some(txn), outcome))
        },
    )
    .await
}

pub(crate) fn effective_budget(
    mut budget: AdmissionBudget,
    max_mutations: usize,
    max_bytes: usize,
) -> Result<AdmissionBudget> {
    budget.max_mutations = budget.max_mutations.min(max_mutations);
    budget.max_mutation_bytes = budget.max_mutation_bytes.min(max_bytes);
    if budget.max_mutations < 2 || budget.max_mutation_bytes == 0 {
        return Err(Error::invalid_argument());
    }
    Ok(budget)
}

/// Transitions `BuildState` once from `Preparing` to `Loading` before serving KV emission.
pub(crate) async fn mark_loading_phase<B: Backend>(
    backend: &B,
    control: &OperationOptions,
    index: &IndexManifest,
    fence: WriteFence,
    retry: RetryPolicy,
) -> Result<()> {
    let id = index.logical_index_id();
    retry_raw_write(control, Operation::RunBulkBuild, retry, || async {
        let prepared = async {
            let mut txn = WriteLogicalTxn::bootstrap(
                backend.begin_write().await?,
                backend.hard_limits(),
                backend.admission_budget(),
            );
            let mut s = check_txn_fence(&mut txn, index, StageFence::Write(fence)).await?;
            if s.phase == BuildPhase::Preparing {
                s.phase = BuildPhase::Loading;
                txn.put(LogicalKey::BuildState(id), PersistentValue::BuildState(s))
                    .await?;
                return Ok::<_, Error>((Some(txn), ()));
            }
            txn.rollback().await;
            Ok((None, ()))
        }
        .await;
        commit_raw_prepared(prepared).await
    })
    .await
}

/// Sealed serving inventory totals and optional homomorphic digest committed when entering `Loaded`.
#[derive(Clone, Copy, Default)]
pub(crate) struct SealedSummary {
    pub records: u64,
    pub trees: u64,
    pub partitions: u64,
    pub entries: u64,
    pub expected_kv_lthash: Option<LtHash>,
}

pub(crate) async fn finalize_and_seal_loaded<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    fence: WriteFence,
    plan: &ShardPlan,
    leaf_plan: &LeafPlan,
    summary: SealedSummary,
    report: &mut BulkBuildReport,
) -> Result<()> {
    let split_keys = if summary.expected_kv_lthash.is_some() {
        build_validation_split_keys(
            index.logical_index_id(),
            plan,
            leaf_plan,
            summary.entries,
            bulk.backend().hard_limits(),
        )?
    } else {
        Vec::new()
    };
    seal_loaded(bulk, index, fence, summary, split_keys).await?;
    report.records = summary.records;
    report.trees = summary.trees;
    report.partitions = summary.partitions;
    report.entries = summary.entries;
    Ok(())
}

/// Returns the shortest prefix of `cur` strictly greater than `prev` (`prev < out <= cur`),
/// given `prev < cur`.
fn minimal_separator_prefix(prev: &[u8], cur: &[u8]) -> Bytes {
    let lcp = prev
        .iter()
        .zip(cur.iter())
        .take_while(|(a, b)| a == b)
        .count();
    debug_assert!(lcp < cur.len(), "cur must be strictly greater than prev");
    Bytes::copy_from_slice(&cur[..lcp + 1])
}

/// Builds up to `MAX_SPLIT_KEYS` (`255`) balanced validation split keys strictly inside
/// `serving_data_range(index_id)` (`[0x01..0x05)`), using exact per-tree leaf counts
/// from `leaf_plan` and minimal separator prefixes so `BuildState` stays compact and
/// well inside `hard_limits.max_value_bytes`.
pub(crate) fn build_validation_split_keys(
    index_id: LogicalIndexId,
    plan: &ShardPlan,
    leaf_plan: &LeafPlan,
    total_entries: u64,
    hard_limits: HardLimits,
) -> Result<Vec<Bytes>> {
    if total_entries < 4_096 {
        return Ok(Vec::new());
    }
    let target_splits = (total_entries / 32_768).clamp(2, MAX_SPLIT_KEYS as u64) as usize;
    let rg_budget = (target_splits * 3 / 5).max(1);
    let part_budget = target_splits.saturating_sub(rg_budget + 1).max(1);

    let mut full_keys = Vec::with_capacity(target_splits + 8);
    if !plan.id_bounds.is_empty() {
        let target_rg = rg_budget.min(plan.id_bounds.len());
        for i in 0..target_rg {
            let pos = (i * plan.id_bounds.len()) / target_rg;
            full_keys.push(Bytes::from(keys::record_key(
                index_id,
                &plan.id_bounds[pos],
            )?));
        }
    }
    full_keys.push(Bytes::from(
        keys::tree_manifest_range(index_id).start().to_vec(),
    ));

    let total_leaves: u64 = leaf_plan
        .trees
        .iter()
        .try_fold(0_u64, |acc, t| acc.checked_add(t.total_leaves))
        .ok_or_else(corrupt)?;
    if total_leaves > 0 && part_budget > 0 {
        let mut tree_idx = 0_usize;
        let mut cum_leaves = 0_u64;
        for s in 1..=part_budget {
            let target_leaf =
                ((u128::from(total_leaves) * s as u128) / (part_budget as u128 + 1)) as u64;
            while tree_idx + 1 < leaf_plan.trees.len()
                && cum_leaves + leaf_plan.trees[tree_idx].total_leaves <= target_leaf
            {
                cum_leaves += leaf_plan.trees[tree_idx].total_leaves;
                tree_idx += 1;
            }
            let tree = &leaf_plan.trees[tree_idx];
            let offset_in_tree = target_leaf.saturating_sub(cum_leaves);
            let pk_num = if offset_in_tree == 0 || tree.total_leaves <= 1 {
                1
            } else {
                2_u64
                    .saturating_add(offset_in_tree)
                    .min(1_u64.saturating_add(tree.total_leaves))
            };
            full_keys.push(Bytes::from(keys::header_key(
                index_id,
                &tree.tree_key,
                PartitionKey::new(pk_num)?,
            )));
        }
    }

    let serving = keys::serving_data_range(index_id);
    full_keys.retain(|k| serving.start() < k.as_ref() && k.as_ref() < serving.end());
    full_keys.sort_unstable();
    full_keys.dedup();
    if full_keys.len() > MAX_SPLIT_KEYS {
        let step = full_keys.len() as f64 / MAX_SPLIT_KEYS as f64;
        full_keys = (0..MAX_SPLIT_KEYS)
            .map(|i| full_keys[((i as f64 * step) as usize).min(full_keys.len() - 1)].clone())
            .collect();
        full_keys.dedup();
    }

    let mut split_keys = Vec::with_capacity(full_keys.len());
    let mut prev: &[u8] = serving.start();
    for key in &full_keys {
        split_keys.push(minimal_separator_prefix(prev, key.as_ref()));
        prev = key.as_ref();
    }

    let max_split_bytes = hard_limits
        .max_value_bytes
        .saturating_sub(1024)
        .min(64 * 1024);
    while split_keys.iter().map(|k| 4 + k.len()).sum::<usize>() > max_split_bytes
        && split_keys.len() > 1
    {
        let next_cap = (split_keys.len() / 2).max(1);
        let step = split_keys.len() as f64 / next_cap as f64;
        split_keys = (0..next_cap)
            .map(|i| split_keys[((i as f64 * step) as usize).min(split_keys.len() - 1)].clone())
            .collect();
        split_keys.dedup();
    }
    if split_keys.iter().map(|k| 4 + k.len()).sum::<usize>() > max_split_bytes {
        split_keys.clear();
    }
    Ok(split_keys)
}

pub(crate) fn validate_split_keys_in_index(id: LogicalIndexId, split_keys: &[Bytes]) -> Result<()> {
    let serving = keys::serving_data_range(id);
    if split_keys
        .iter()
        .any(|k| k.as_ref() <= serving.start() || k.as_ref() >= serving.end())
        || split_keys.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(corrupt());
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum RangeClearGuard {
    StaleServing(WriteFence),
    PublishedTransient,
}

async fn check_range_clear_guard<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    index: &IndexManifest,
    guard: RangeClearGuard,
) -> Result<bool> {
    let id = index.logical_index_id();
    match guard {
        RangeClearGuard::StaleServing(fence) => {
            check_txn_fence(txn, index, StageFence::Write(fence)).await?;
            Ok(true)
        }
        RangeClearGuard::PublishedTransient => {
            match txn.get_for_update(LogicalKey::Manifest(id)).await? {
                None => Ok(false),
                Some(PersistentValue::IndexManifest(m))
                    if m.logical_index_id() == id && m.lifecycle() == IndexLifecycle::Active =>
                {
                    Ok(true)
                }
                Some(PersistentValue::IndexManifest(m))
                    if m.logical_index_id() == id && m.lifecycle() == IndexLifecycle::Dropping =>
                {
                    Ok(false)
                }
                Some(PersistentValue::IndexManifest(m))
                    if m.logical_index_id() == id && m.lifecycle() == IndexLifecycle::Building =>
                {
                    Err(Error::invalid_argument())
                }
                _ => Err(corrupt()),
            }
        }
    }
}

/// Clears a logical key range via `transactional_clear_range` when supported or bounded
/// point-delete pages otherwise, sharing [`lifecycle::prepare_range_clear_step`] with drop.
async fn clear_index_range<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    range: LogicalRange,
    guard: RangeClearGuard,
    op: Operation,
    budget: AdmissionBudget,
) -> Result<()> {
    let backend = bulk.backend();
    let capabilities = backend.capabilities();
    let hard_limits = backend.hard_limits();
    let txn_budget = if capabilities.transactional_clear_range {
        backend.admission_budget()
    } else {
        budget
    };
    let range_ref = &range;
    let mut cursor: Option<LogicalScanCursor> = None;
    loop {
        let cursor_ref = cursor.as_ref();
        let (more, next_cursor) = retry_ctx_write(
            bulk,
            backend.as_ref(),
            txn_budget,
            op,
            UnknownCommit::Retry,
            |raw_boot| async move {
                let mut txn =
                    WriteLogicalTxn::for_index(raw_boot.into_raw(), index, hard_limits, txn_budget);
                if !check_range_clear_guard(&mut txn, index, guard).await? {
                    txn.rollback().await;
                    return Ok::<_, Error>((None, (false, None)));
                }
                match lifecycle::prepare_range_clear_step(
                    &mut txn,
                    range_ref,
                    capabilities,
                    cursor_ref,
                    |_| false,
                )
                .await?
                {
                    lifecycle::RangeClearStep::ClearedAll => Ok((Some(txn), (false, None))),
                    lifecycle::RangeClearStep::Empty => {
                        txn.rollback().await;
                        Ok((None, (false, None)))
                    }
                    lifecycle::RangeClearStep::Advance { cursor } => {
                        txn.rollback().await;
                        Ok((None, (true, Some(cursor))))
                    }
                    lifecycle::RangeClearStep::DeletedBatch { next_cursor, more } => {
                        Ok((Some(txn), (more, next_cursor)))
                    }
                }
            },
        )
        .await?;
        if !more {
            return Ok(());
        }
        cursor = next_cursor;
    }
}

/// Clears any serving KV keys (`0x01..0x05`) left by an earlier aborted epoch before rewriting.
pub(crate) async fn clear_stale_serving_data<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    fence: WriteFence,
    budget: AdmissionBudget,
) -> Result<()> {
    clear_index_range(
        bulk,
        index,
        LogicalRange::serving_data(index),
        RangeClearGuard::StaleServing(fence),
        Operation::RunBulkBuild,
        budget,
    )
    .await
}

pub(super) fn split_into_chunks(
    kvs: Vec<(Bytes, Bytes)>,
    budget: AdmissionBudget,
) -> Result<Vec<Vec<(Bytes, Bytes)>>> {
    let max_muts = budget.max_mutations;
    let max_bytes = budget.max_mutation_bytes;
    if max_muts == 0 || max_bytes == 0 {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    let base_affected = 5_usize
        .saturating_mul(32_usize.saturating_add(budget.mutation_key_overhead_bytes))
        .saturating_mul(3)
        .saturating_add(512);

    let mut chunks = Vec::new();
    let mut cur = Vec::new();
    let mut cur_bytes = 0_usize;
    let mut cur_affected = base_affected;

    for (k, v) in kvs {
        let item_bytes = k
            .len()
            .checked_add(v.len())
            .and_then(|n| n.checked_add(budget.mutation_key_overhead_bytes))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let item_affected = k
            .len()
            .checked_add(budget.mutation_key_overhead_bytes)
            .and_then(|kb| kb.checked_mul(3))
            .and_then(|n| n.checked_add(v.len()))
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;

        if item_bytes > max_bytes
            || base_affected
                .checked_add(item_affected)
                .is_none_or(|tot| tot > MAX_TXN_AFFECTED_BYTES)
        {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        if !cur.is_empty()
            && (cur.len() >= max_muts
                || cur_bytes
                    .checked_add(item_bytes)
                    .is_none_or(|n| n > max_bytes)
                || cur_affected
                    .checked_add(item_affected)
                    .is_none_or(|n| n > MAX_TXN_AFFECTED_BYTES))
        {
            chunks.push(std::mem::take(&mut cur));
            cur_bytes = 0;
            cur_affected = base_affected;
        }
        cur_bytes += item_bytes;
        cur_affected += item_affected;
        cur.push((k, v));
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    Ok(chunks)
}

/// Authoritative in-flight fence check operating on `(IndexManifest, BuildState)`.
///
/// Validates that `manifest_val` matches `expected` in `Building` lifecycle,
/// `state_val` is a valid `BuildState` without terminal failure, and its phase,
/// epoch, and `writer_token` satisfy `fence` (including split-key bounds during
/// validation).
pub(crate) fn check_in_flight_fence<'a>(
    manifest_val: Option<&PersistentValue>,
    state_val: Option<&'a PersistentValue>,
    expected: &IndexManifest,
    fence: StageFence,
) -> Result<&'a BuildState> {
    check_manifest_building_in_flight(manifest_val, expected)?;
    let state = match state_val {
        Some(PersistentValue::BuildState(s)) => s,
        None => return Err(Error::new(ErrorKind::BulkBuildSuperseded)),
        _ => return Err(corrupt()),
    };
    if let Some(kind) = state.failure {
        return Err(Error::new(kind));
    }
    match fence {
        StageFence::Write(wf) => {
            if state.phase == BuildPhase::Validating
                || state.epoch != wf.epoch
                || state.writer_token != wf.owner
                || wf.owner == [0; 32]
            {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
        }
        StageFence::Validate { epoch } => {
            if state.phase != BuildPhase::Validating
                || state.epoch != epoch
                || state.writer_token != [0; 32]
            {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
            validate_split_keys_in_index(
                expected.logical_index_id(),
                &state.validation_split_keys,
            )?;
        }
    }
    Ok(state)
}

/// Conflict-protects `(Manifest, BuildState)` in `txn` and checks `fence`, returning the current `BuildState`.
pub(crate) async fn check_txn_fence<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    expected: &IndexManifest,
    fence: StageFence,
) -> Result<BuildState> {
    let id = expected.logical_index_id();
    let m = txn.get_for_update(LogicalKey::Manifest(id)).await?;
    let s = txn.get_for_update(LogicalKey::BuildState(id)).await?;
    Ok(check_in_flight_fence(m.as_ref(), s.as_ref(), expected, fence)?.clone())
}

/// Opens a bootstrap `ReadLogicalTxn` and verifies `(Manifest, BuildState)` satisfy `fence` in the same snapshot.
pub(crate) async fn open_fenced_read<'a, B: Backend>(
    backend: &'a B,
    expected: &IndexManifest,
    fence: StageFence,
) -> Result<ReadLogicalTxn<'static, B::ReadTxn<'a>>> {
    let id = expected.logical_index_id();
    let mut rtxn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
    let fetched = rtxn
        .batch_get(vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)])
        .await?;
    if fetched.len() != 2 {
        return Err(Error::new(ErrorKind::Backend));
    }
    check_in_flight_fence(fetched[0].as_ref(), fetched[1].as_ref(), expected, fence)?;
    Ok(rtxn)
}

pub(crate) async fn seal_loaded<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    fence: WriteFence,
    summary: SealedSummary,
    validation_split_keys: Vec<Bytes>,
) -> Result<()> {
    let id = index.logical_index_id();
    validate_split_keys_in_index(id, &validation_split_keys)?;
    let backend = bulk.backend();
    let budget = backend.admission_budget();
    let split_ref = &validation_split_keys;

    retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::RunBulkBuild,
        UnknownCommit::Retry,
        |mut txn| async move {
            let cur = check_txn_fence(&mut txn, index, StageFence::Write(fence)).await?;
            if cur.phase == BuildPhase::Loaded
                && cur.epoch == fence.epoch
                && cur.total_entries == summary.entries
                && cur.expected_kv_lthash == summary.expected_kv_lthash
            {
                txn.rollback().await;
                return Ok((None, ()));
            }

            let next = BuildState {
                descriptor: cur.descriptor,
                phase: BuildPhase::Loaded,
                epoch: fence.epoch,
                writer_token: fence.owner,
                failure: None,
                total_entries: summary.entries,
                total_records: summary.records,
                trees: summary.trees,
                partitions: summary.partitions,
                expected_kv_lthash: summary.expected_kv_lthash,
                validation_split_keys: split_ref.clone(),
            };
            txn.put(
                LogicalKey::BuildState(id),
                PersistentValue::BuildState(next),
            )
            .await?;
            Ok((Some(txn), ()))
        },
    )
    .await
}

/// Persists terminal failures for the current build epoch; transient errors,
/// cancellation, contention, and superseded ownership leave the build resumable.
pub(crate) async fn record_failure<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    expected_epoch: u64,
    worker_fence: Option<WriteFence>,
    kind: ErrorKind,
) -> Result<()> {
    if !matches!(
        kind,
        ErrorKind::Corruption
            | ErrorKind::InvalidArgument
            | ErrorKind::LimitExceeded
            | ErrorKind::Other
            | ErrorKind::UnsupportedFormat
            | ErrorKind::IdExhausted
            | ErrorKind::RecordAlreadyExists
            | ErrorKind::TransactionTooLarge
    ) {
        return Ok(());
    }
    let id = index.logical_index_id();
    let backend = bulk.backend();
    let budget = backend.admission_budget();
    let res = retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::RunBulkBuild,
        UnknownCommit::Retry,
        |mut txn| async move {
            match building(&mut txn, index).await {
                Ok(()) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::IndexDropping
                            | ErrorKind::IndexNotFound
                            | ErrorKind::InvalidArgument
                    ) =>
                {
                    txn.rollback().await;
                    return Ok((None, ()));
                }
                Err(e) => return Err(e),
            }
            let key = LogicalKey::BuildState(id);
            let mut current = match txn.get_for_update(key.clone()).await? {
                Some(PersistentValue::BuildState(s)) => s,
                _ => {
                    txn.rollback().await;
                    return Ok((None, ()));
                }
            };
            if current.failure.is_some() || current.epoch != expected_epoch {
                txn.rollback().await;
                return Ok((None, ()));
            }
            if let Some(fence) = worker_fence
                && (current.phase == BuildPhase::Validating
                    || current.writer_token != fence.owner
                    || fence.owner == [0; 32])
            {
                txn.rollback().await;
                return Ok((None, ()));
            }
            current.failure = Some(kind);
            txn.put(key, PersistentValue::BuildState(current)).await?;
            Ok((Some(txn), ()))
        },
    )
    .await;
    match res {
        Ok(()) => Ok(()),
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::Cancelled | ErrorKind::DeadlineExceeded | ErrorKind::ContentionExhausted
            ) =>
        {
            Ok(())
        }
        Err(e) => Err(e),
    }
}

/// Verifies no collaborative `BuildUnit` in `[0x06..0x07)` still holds an unexpired lease so
/// shared-filesystem workspace removal cannot delete scratch directories under an active peer.
async fn ensure_no_active_build_unit_leases<T: crate::storage::backend::ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    id: LogicalIndexId,
) -> Result<()> {
    let now = now_ms()?;
    let range = LogicalRange::build_units_all(id);
    let mut cursor = None;
    loop {
        let page = txn
            .scan(
                &range,
                cursor.as_ref(),
                ScanLimits {
                    item_limit: 260,
                    byte_limit: 256 * 1024,
                },
            )
            .await?;
        for item in page.items() {
            let PersistentValue::BuildUnit(u) = item.value() else {
                return Err(corrupt());
            };
            if u.is_active_lease(now) {
                return Err(Error::new(ErrorKind::BulkBuildBusy));
            }
        }
        cursor = page.into_next_cursor();
        if cursor.is_none() {
            return Ok(());
        }
    }
}

/// Validates that `Manifest(id)` is non-`Building` (or absent) and matches `id`.
fn check_non_building_manifest(
    value: Option<&PersistentValue>,
    id: LogicalIndexId,
) -> Result<Option<IndexManifest>> {
    match value {
        None => Ok(None),
        Some(PersistentValue::IndexManifest(m)) if m.logical_index_id() == id => {
            if m.lifecycle() == IndexLifecycle::Building {
                return Err(Error::invalid_argument());
            }
            Ok((m.lifecycle() == IndexLifecycle::Active).then(|| m.clone()))
        }
        _ => Err(corrupt()),
    }
}

/// Reclaims generated child directories under exclusive `.ktann-build-lock` and removes
/// transient post-publication metadata once no collaborative peer holds an active unit lease.
pub(crate) async fn cleanup<B: Backend>(
    context: &mut OperationContext<B>,
    id: LogicalIndexId,
    retry: RetryPolicy,
) -> Result<()> {
    let mut bulk = BulkContext::new(context, retry);
    cleanup_with_bulk(&mut bulk, id).await
}

pub(crate) async fn cleanup_with_bulk<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    id: LogicalIndexId,
) -> Result<()> {
    let backend = bulk.backend();
    let retry = bulk.retry();
    let (active_manifest, state_opt, has_build_metadata) =
        retry_read(bulk.options(), Operation::CleanupBulkBuild, retry, || {
            let backend = Arc::clone(&backend);
            async move {
                let mut snapshot = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
                let manifest_val = snapshot.get(LogicalKey::Manifest(id)).await?;
                let active_manifest = check_non_building_manifest(manifest_val.as_ref(), id)?;
                let state = match snapshot.get(LogicalKey::BuildWorkspace(id)).await? {
                    None => None,
                    Some(PersistentValue::BuildWorkspace(w)) => Some(w),
                    _ => return Err(corrupt()),
                };
                let has_build_metadata = if active_manifest.is_some() {
                    let range = LogicalRange::build_metadata_all(id);
                    !snapshot
                        .scan(
                            &range,
                            None,
                            ScanLimits {
                                item_limit: 1,
                                byte_limit: 4096,
                            },
                        )
                        .await?
                        .items()
                        .is_empty()
                } else {
                    false
                };
                Ok((active_manifest, state, has_build_metadata))
            }
        })
        .await?;

    if let Some(state) = state_opt {
        let collab = state.collaborative;
        let lock = {
            let mut lock_attempts = 0;
            loop {
                let root_c = state.root.clone();
                match bulk.blocking(move || lock_root(&root_c, true)).await {
                    Ok(file) => break Arc::new(file),
                    Err(e)
                        if e.kind() == ErrorKind::BulkBuildBusy
                            && collab
                            && !retry.would_exhaust(lock_attempts) =>
                    {
                        retry.wait(lock_attempts).await;
                        lock_attempts += 1;
                    }
                    Err(e) => return Err(e),
                }
            }
        };

        let state_ref = &state;
        // Under the exclusive root lock, confirm in one read snapshot that the index is
        // non-Building, no collaborative peer holds an unexpired `BuildUnit` lease, and
        // `BuildWorkspace` still matches `state` before touching disk.
        let workspace_present =
            retry_read(bulk.options(), Operation::CleanupBulkBuild, retry, || {
                let backend = Arc::clone(&backend);
                async move {
                    let mut snapshot = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
                    let manifest_val = snapshot.get(LogicalKey::Manifest(id)).await?;
                    check_non_building_manifest(manifest_val.as_ref(), id)?;
                    if collab {
                        ensure_no_active_build_unit_leases(&mut snapshot, id).await?;
                    }
                    match snapshot.get(LogicalKey::BuildWorkspace(id)).await? {
                        None => Ok(false),
                        Some(PersistentValue::BuildWorkspace(w)) if &w == state_ref => Ok(true),
                        _ => Err(corrupt()),
                    }
                }
            })
            .await?;

        if workspace_present {
            // Execute recursive filesystem removal and parent-directory fsync outside any backend
            // transaction so large workspaces or shared mounts never stall or time out KV txns.
            let path = state.directory();
            let guard = Arc::clone(&lock);
            bulk.blocking(move || {
                let _lock = guard;
                match fs::remove_dir_all(&path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(io(e)),
                };
                File::open(path.parent().expect("root"))
                    .and_then(|f| f.sync_all())
                    .map_err(io)
            })
            .await?;

            let budget = backend.admission_budget();
            retry_ctx_write(
                bulk,
                backend.as_ref(),
                budget,
                Operation::CleanupBulkBuild,
                UnknownCommit::Retry,
                |mut txn| async move {
                    let manifest_val = txn.get_for_update(LogicalKey::Manifest(id)).await?;
                    check_non_building_manifest(manifest_val.as_ref(), id)?;
                    let key = LogicalKey::BuildWorkspace(id);
                    match txn.get_for_update(key.clone()).await? {
                        None => {
                            txn.rollback().await;
                            return Ok((None, ()));
                        }
                        Some(PersistentValue::BuildWorkspace(w)) if &w == state_ref => {}
                        _ => return Err(corrupt()),
                    }
                    txn.delete(key).await?;
                    Ok((Some(txn), ()))
                },
            )
            .await?;
        }

        drop(lock);
    }

    if let Some(active) = &active_manifest
        && has_build_metadata
    {
        let budget = bulk.backend().admission_budget();
        clear_index_range(
            bulk,
            active,
            LogicalRange::transient_build_state(active),
            RangeClearGuard::PublishedTransient,
            Operation::CleanupBulkBuild,
            budget,
        )
        .await?;
    }
    Ok(())
}

pub(crate) fn io(e: std::io::Error) -> Error {
    Error::with_source(ErrorKind::Other, e)
}

pub(crate) fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

/// Visits a bounded page of namespace `BuildWorkspace` cleanup records.
pub(crate) async fn cleanup_pending<B: Backend>(
    context: &mut OperationContext<B>,
    maximum: usize,
    after: Option<LogicalIndexId>,
    retry: RetryPolicy,
) -> Result<crate::api::BulkCleanupPage> {
    if maximum == 0 || maximum > 1000 {
        return Err(Error::invalid_argument());
    }
    let mut bulk = BulkContext::new(context, retry);
    let backend = bulk.backend();
    let (ids, has_more) = {
        let mut rtxn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
        let ws_range = LogicalRange::build_workspaces(after);
        let ws_page = rtxn
            .scan(
                &ws_range,
                None,
                ScanLimits {
                    item_limit: maximum,
                    byte_limit: 1024 * 1024,
                },
            )
            .await?;
        let mut ids = Vec::with_capacity(ws_page.items().len());
        for item in ws_page.items() {
            match *item.key() {
                LogicalKey::BuildWorkspace(id) => ids.push(id),
                _ => return Err(corrupt()),
            }
        }
        (ids, ws_page.next_cursor().is_some())
    };

    let next = if has_more { ids.last().copied() } else { None };
    let mut result = crate::api::BulkCleanupPage {
        reclaimed: 0,
        pending: 0,
        next,
    };
    for id in ids {
        bulk.checkpoint()?;
        let mut read = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
        let building = match read.get(LogicalKey::Manifest(id)).await? {
            Some(PersistentValue::IndexManifest(m)) => m.lifecycle() == IndexLifecycle::Building,
            None => false,
            _ => return Err(corrupt()),
        };
        drop(read);
        if building {
            result.pending += 1;
            continue;
        }
        match cleanup_with_bulk(&mut bulk, id).await {
            Ok(()) => result.reclaimed += 1,
            Err(e) if e.kind() == ErrorKind::BulkBuildBusy => result.pending += 1,
            Err(e) => return Err(e),
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, Value};
    use crate::bulk::sharded::TreePlanEntry;
    use crate::storage::keys::TreeKey;

    #[test]
    fn build_validation_split_keys_uses_exact_leaf_counts_and_minimal_prefixes() {
        let index_id = LogicalIndexId::new(7).unwrap();
        let long_id_a = Bytes::from(vec![b'a'; 128]);
        let long_id_m = Bytes::from(vec![b'm'; 128]);
        let long_id_z = Bytes::from(vec![b'z'; 128]);
        let plan = ShardPlan {
            id_bounds: vec![long_id_a, long_id_m, long_id_z],
            heavy_trees: Vec::new(),
            light_shard_start: 0,
            light_shard_count: 1,
            total_shards: 1,
            target_shard_rows: 16_384,
            max_halo_leaves: 64,
        };
        let tk1 = TreeKey::encode(&[DataType::I64], &[Value::I64(1)]).unwrap();
        let tk2 = TreeKey::encode(&[DataType::I64], &[Value::I64(2)]).unwrap();
        let leaf_plan = LeafPlan {
            scatter_records: 1_000_000,
            final_round: 0,
            tree_buckets: 2,
            assigned: Vec::new(),
            trees: vec![
                TreePlanEntry {
                    tree_bucket: 0,
                    tree_key: tk1,
                    total_leaves: 1_000,
                },
                TreePlanEntry {
                    tree_bucket: 1,
                    tree_key: tk2,
                    total_leaves: 3_000,
                },
            ],
        };

        let splits = build_validation_split_keys(
            index_id,
            &plan,
            &leaf_plan,
            1_000_000,
            HardLimits {
                max_key_bytes: 4096,
                max_value_bytes: 100 * 1024,
            },
        )
        .unwrap();

        assert!(splits.len() >= 10);
        validate_split_keys_in_index(index_id, &splits).unwrap();
        // Record-group splits must be compressed to minimal separator prefixes (`11` bytes
        // instead of `>140` bytes for 128-byte Record IDs).
        assert!(
            splits[0].len() <= 16,
            "expected minimal prefix, got {} bytes",
            splits[0].len()
        );
        // Partition splits must cover both trees proportionally even when `heavy_trees` is empty.
        let part_splits: Vec<&Bytes> = splits
            .iter()
            .filter(|k| k.len() >= 10 && k[9] == 0x04)
            .collect();
        assert!(
            part_splits.len() >= 6,
            "expected balanced partition splits from exact LeafPlan leaf counts, got {}",
            part_splits.len()
        );
    }
}
