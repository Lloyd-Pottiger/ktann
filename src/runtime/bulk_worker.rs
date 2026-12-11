//! Single-worker Bulk Build claims, writer fencing, transaction chunking, and spill scratch.
//!
//! A worker claims a fresh epoch by installing a random `BuildState.writer_token`, which
//! every later write transaction conflict-protects, so a newer claim or an abort fences
//! out any stale writer. Spill scratch lives in a process-private directory removed when
//! the attempt ends.

use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;

use crate::api::{
    BulkBuildReport, BulkWorkerOptions, Error, ErrorKind, LogicalIndexId, OperationOptions, Result,
};
use crate::observe::labels::Operation;
use crate::storage::backend::{AdmissionBudget, Backend, WriteTxn};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{
    BuildDescriptor, BuildPhase, BuildState, IndexLifecycle, IndexManifest, PersistentValue,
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

/// One claimed build epoch and its writer token; every serving write re-checks both.
#[derive(Clone, Copy)]
pub(crate) struct WriteFence {
    pub epoch: u64,
    pub owner: [u8; 32],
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

pub(crate) use super::reads::retry_read;

/// Reads and conflict-protects the exact handle identity before lifecycle decisions.
pub(crate) async fn manifest<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    expected: &IndexManifest,
) -> Result<IndexManifest> {
    match txn
        .get_for_update(LogicalKey::Manifest(expected.logical_index_id()))
        .await?
    {
        Some(PersistentValue::IndexManifest(m)) if m.has_same_immutable_identity(expected) => {
            Ok(*m)
        }
        None => Err(Error::new(ErrorKind::IndexNotFound)),
        _ => Err(corrupt()),
    }
}

fn check_building_lifecycle(lifecycle: IndexLifecycle, active_err: ErrorKind) -> Result<()> {
    match lifecycle {
        IndexLifecycle::Building => Ok(()),
        IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
        IndexLifecycle::Active => Err(Error::new(active_err)),
    }
}

/// Entry-point lifecycle check (`Active` rejects reservation/manual restart with `InvalidArgument`).
pub(crate) async fn building<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    expected: &IndexManifest,
) -> Result<()> {
    check_building_lifecycle(
        manifest(txn, expected).await?.lifecycle(),
        ErrorKind::InvalidArgument,
    )
}

/// Classifies a read-only `Manifest` lookup for an in-flight worker.
pub(crate) fn check_manifest_building_in_flight(
    value: Option<&PersistentValue>,
    expected: &IndexManifest,
) -> Result<()> {
    match value {
        None => Err(Error::new(ErrorKind::IndexNotFound)),
        Some(PersistentValue::IndexManifest(m)) if m.has_same_immutable_identity(expected) => {
            check_building_lifecycle(m.lifecycle(), ErrorKind::BulkBuildSuperseded)
        }
        _ => Err(corrupt()),
    }
}

/// In-flight lifecycle check (`Active` means a peer already published and supersedes this attempt).
pub(crate) async fn building_in_flight<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    expected: &IndexManifest,
) -> Result<()> {
    check_building_lifecycle(
        manifest(txn, expected).await?.lifecycle(),
        ErrorKind::BulkBuildSuperseded,
    )
}

/// Process-private spill directory `{workspace}/ktann-bulk-{id}-{random}` for one attempt.
///
/// Nothing outside the attempt reads it, so no ledger or lock guards it: the attempt removes
/// it when it ends, and a dropped (cancelled) attempt removes it on the blocking pool. Only
/// a process crash leaves a `ktann-bulk-*` directory behind for the caller to delete.
struct ScratchDir(Option<PathBuf>);

impl ScratchDir {
    fn create(root: &Path, id: LogicalIndexId) -> Result<Self> {
        if !fs::metadata(root).map_err(io)?.is_dir() {
            return Err(Error::invalid_argument());
        }
        let token = non_zero_token()?;
        let suffix: String = token[..8].iter().map(|b| format!("{b:02x}")).collect();
        let path = root.join(format!("ktann-bulk-{}-{suffix}", id.get()));
        fs::create_dir(&path).map_err(io)?;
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
        Err(e) => Err(io(e)),
    }
}

/// Reads `(Manifest, BuildState)` in one snapshot with retry; returns `None` if manifest is absent.
async fn read_build_snapshot<B: Backend>(
    bulk: &BulkContext<'_, B>,
    expected: &IndexManifest,
) -> Result<Option<(IndexManifest, Option<PersistentValue>)>> {
    let id = expected.logical_index_id();
    let backend = bulk.backend();
    retry_read(bulk.options(), bulk.retry(), || {
        let backend = Arc::clone(&backend);
        async move {
            let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
            let mut fetched = txn
                .batch_get(vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)])
                .await?;
            if fetched.len() != 2 {
                return Err(Error::new(ErrorKind::Backend));
            }
            let state = fetched.pop().unwrap();
            match fetched.pop().unwrap() {
                None => Ok(None),
                Some(PersistentValue::IndexManifest(m))
                    if m.has_same_immutable_identity(expected) =>
                {
                    Ok(Some((*m, state)))
                }
                _ => Err(corrupt()),
            }
        }
    })
    .await
}

async fn complete_attempt<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
    report: &mut BulkBuildReport,
) -> Result<IndexManifest> {
    let (m, state_val) = read_build_snapshot(bulk, index)
        .await?
        .ok_or_else(|| Error::new(ErrorKind::IndexNotFound))?;
    match m.lifecycle() {
        IndexLifecycle::Active => return Ok(m),
        IndexLifecycle::Dropping => return Err(Error::new(ErrorKind::IndexDropping)),
        IndexLifecycle::Building => {}
    }
    let state = match state_val {
        Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor => s,
        _ => return Err(corrupt()),
    };
    if let Some(kind) = state.failure {
        return Err(Error::new(kind));
    }
    if is_loaded(&state) {
        record_loaded_counts(report, &state);
    } else {
        let pub_elapsed = report.publish;
        *report = run_normalized(bulk, index.clone(), descriptor.clone(), options.clone()).await?;
        report.publish = pub_elapsed;
    }
    let started = Instant::now();
    let publication =
        super::bulk_publish::publish_with_bulk(bulk, index.clone(), descriptor.clone()).await;
    report.publish += started.elapsed();
    publication
}

/// Resumes the durable phase and atomically publishes the original identity.
///
/// This loop is the single owner of "another caller already finished": a worker superseded
/// by a newer claim or a publication returns `BulkBuildSuperseded`, and the next attempt
/// re-reads `(IndexManifest, BuildState)` to publish a sealed build or return the `Active`
/// index. Any other error is checked once against a concurrent publication before surfacing.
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
) -> Result<()> {
    let mut bulk = BulkContext::new(context, retry);
    run_normalized(&mut bulk, index, descriptor, options)
        .await
        .map(|_| ())
}

/// Whether construction has sealed `Loaded`.
fn is_loaded(state: &BuildState) -> bool {
    state.epoch > 0 && state.phase == BuildPhase::Loaded
}

/// Fills the inventory counts sealed into a `Loaded` `BuildState`.
fn record_loaded_counts(report: &mut BulkBuildReport, state: &BuildState) {
    report.records = state.total_records;
    report.trees = state.trees;
    report.partitions = state.partitions;
    report.entries = state.total_entries;
}

async fn run_normalized<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    options: BulkWorkerOptions,
) -> Result<BulkBuildReport> {
    options.validate()?;
    let mode = BuildMode::select(&index, &descriptor, &options);
    let root = match mode {
        BuildMode::Resident => None,
        BuildMode::Spill => Some(
            options
                .workspace
                .clone()
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?,
        ),
    };

    let fence = match claim(bulk, &index, &descriptor, &options).await? {
        ClaimOutcome::AlreadyLoaded(state) => {
            let mut report = BulkBuildReport::default();
            record_loaded_counts(&mut report, &state);
            return Ok(report);
        }
        ClaimOutcome::Claimed(fence) => fence,
    };

    let id = index.logical_index_id();
    let scratch = match root {
        Some(root) => Some(bulk.blocking(move || ScratchDir::create(&root, id)).await?),
        None => None,
    };
    let work_dir = scratch
        .as_ref()
        .and_then(ScratchDir::path)
        .map(Path::to_path_buf);
    let mut result =
        bulk_pipeline::run_pipeline(bulk, &index, &descriptor, &options, work_dir, fence).await;
    if let Some(scratch) = scratch {
        let removed = bulk.blocking(move || scratch.remove_now()).await;
        if let (Ok(_), Err(error)) = (&result, removed) {
            result = Err(error);
        }
    }
    if let Err(error) = &result {
        record_failure(bulk, &index, fence.epoch, Some(fence), error.kind()).await?;
    }
    result
}

/// Execution mode of one Bulk Build attempt, selected once from `BulkWorkerOptions`.
///
/// Decides where intermediate shard state lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BuildMode {
    /// All intermediate state stays in process memory without a workspace.
    Resident,
    /// Intermediate state spills checksummed scratch into a process-private directory.
    Spill,
}

impl BuildMode {
    fn select(
        index: &IndexManifest,
        descriptor: &BuildDescriptor,
        options: &BulkWorkerOptions,
    ) -> Self {
        if fits_in_memory(index, descriptor, options) {
            Self::Resident
        } else {
            Self::Spill
        }
    }

    pub(crate) const fn is_resident(self) -> bool {
        matches!(self, Self::Resident)
    }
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
    let config = index.config();
    let dim = config.dimension() as u64;
    let per_row = dim.saturating_mul(4).saturating_add(320);
    let wave_size = (options.parallelism.clamp(1, 16)) as u64;
    let est_segments = items.div_ceil(16_384).max(1);
    let avg_seg_bytes = descriptor.input().bytes() / est_segments;
    let wave_frame_bytes = avg_seg_bytes.saturating_mul(wave_size.min(est_segments));
    let seg_overhead = items.min(16_384).saturating_mul(per_row);

    // Account for Stage 3 resident leaf centroids plus concurrent intra-shard flat
    // balanced Lloyd scratch (`owner`, packed centers, top-48 neighbors, candidate moves).
    let avg_leaf_rows = u64::from(config.min_leaf_partition_entries())
        .saturating_add(u64::from(config.max_leaf_partition_entries()))
        .div_ceil(2)
        .max(1);
    let est_total_leaves = items.div_ceil(avg_leaf_rows).max(1);
    let leaf_centroid_bytes =
        est_total_leaves.saturating_mul(dim.saturating_mul(4).saturating_add(64));
    let stage3_refine_bytes = if descriptor.refinement_rounds() > 0 {
        let est_shards = items.div_ceil(16_384).max(1);
        let conc_shards = (options.parallelism.clamp(1, 8) as u64).min(est_shards);
        let est_shard_rows = items.div_ceil(est_shards).max(1);
        let est_shard_leaves = est_shard_rows
            .div_ceil(u64::from(config.min_leaf_partition_entries()).max(1))
            .max(1);
        let per_shard = est_shard_rows.saturating_mul(64).saturating_add(
            est_shard_leaves.saturating_mul(dim.saturating_mul(4).saturating_add(256)),
        );
        conc_shards.saturating_mul(per_shard)
    } else {
        0
    };

    let needed = items
        .saturating_mul(per_row)
        .saturating_add(wave_frame_bytes)
        .saturating_add(seg_overhead)
        .saturating_add(leaf_centroid_bytes)
        .saturating_add(stage3_refine_bytes)
        .saturating_add(4096);
    needed <= effective_mem
}

enum ClaimOutcome {
    /// The current epoch already sealed `Loaded`; carries that `BuildState`.
    AlreadyLoaded(Box<BuildState>),
    Claimed(WriteFence),
}

/// Claims a fresh build epoch in `Loading` and installs a new `BuildState.writer_token`,
/// fencing out any earlier writer, unless the current epoch already sealed `Loaded`.
async fn claim<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: &BulkWorkerOptions,
) -> Result<ClaimOutcome> {
    let writer_token = non_zero_token()?;
    let backend = bulk.backend();
    let budget = backend.admission_budget();
    let _ = effective_budget(budget, options.max_txn_mutations, options.max_txn_bytes)?;
    let id = index.logical_index_id();

    retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::RunBulkBuild,
        UnknownCommit::Propagate,
        |mut txn| async move {
            building_in_flight(&mut txn, index).await?;
            let existing_state = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor => *s,
                _ => return Err(corrupt()),
            };
            if let Some(kind) = existing_state.failure {
                return Err(Error::new(kind));
            }
            if is_loaded(&existing_state) {
                txn.rollback().await;
                return Ok((None, ClaimOutcome::AlreadyLoaded(Box::new(existing_state))));
            }
            let fence = WriteFence {
                epoch: existing_state
                    .epoch
                    .checked_add(1)
                    .ok_or_else(|| Error::new(ErrorKind::IdExhausted))?,
                owner: writer_token,
            };
            let state = BuildState {
                phase: BuildPhase::Loading,
                epoch: fence.epoch,
                writer_token: fence.owner,
                ..BuildState::reserved(existing_state.descriptor)
            };
            txn.put(
                LogicalKey::BuildState(id),
                PersistentValue::BuildState(Box::new(state)),
            )
            .await?;
            Ok((Some(txn), ClaimOutcome::Claimed(fence)))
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

/// Sealed serving inventory totals committed when entering `Loaded`.
#[derive(Clone, Copy, Default)]
pub(crate) struct SealedSummary {
    pub records: u64,
    pub trees: u64,
    pub partitions: u64,
    pub entries: u64,
}

pub(crate) async fn finalize_and_seal_loaded<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    fence: WriteFence,
    summary: SealedSummary,
    report: &mut BulkBuildReport,
) -> Result<()> {
    seal_loaded(bulk, index, fence, summary).await?;
    report.records = summary.records;
    report.trees = summary.trees;
    report.partitions = summary.partitions;
    report.entries = summary.entries;
    Ok(())
}

/// Clears serving KV keys (`0x01..0x05`) left by an earlier epoch before rewriting, via
/// `transactional_clear_range` when supported or bounded point-delete pages otherwise,
/// sharing [`lifecycle::prepare_range_clear_step`] with drop.
pub(crate) async fn clear_stale_serving_data<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    fence: WriteFence,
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
    let range = LogicalRange::serving_data(index);
    let range_ref = &range;
    let mut cursor: Option<LogicalScanCursor> = None;
    loop {
        let cursor_ref = cursor.as_ref();
        let (more, next_cursor) = retry_ctx_write(
            bulk,
            backend.as_ref(),
            txn_budget,
            Operation::RunBulkBuild,
            UnknownCommit::Retry,
            |raw_boot| async move {
                let mut txn =
                    WriteLogicalTxn::for_index(raw_boot.into_raw(), index, hard_limits, txn_budget);
                check_txn_fence(&mut txn, index, fence).await?;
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
        let item_affected = crate::storage::mutation_affected_bytes(
            k.len(),
            v.len(),
            budget.mutation_key_overhead_bytes,
        )?;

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
/// Validates that `manifest_val` matches `expected` in `Building` lifecycle, `state_val`
/// is a valid `BuildState` without terminal failure, and its epoch and `writer_token`
/// still match `fence`.
pub(crate) fn check_in_flight_fence<'a>(
    manifest_val: Option<&PersistentValue>,
    state_val: Option<&'a PersistentValue>,
    expected: &IndexManifest,
    fence: WriteFence,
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
    if state.epoch != fence.epoch || state.writer_token != fence.owner {
        return Err(Error::new(ErrorKind::BulkBuildSuperseded));
    }
    Ok(state)
}

/// Conflict-protects `(Manifest, BuildState)` in `txn` and checks `fence`, returning the current `BuildState`.
pub(crate) async fn check_txn_fence<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    expected: &IndexManifest,
    fence: WriteFence,
) -> Result<BuildState> {
    let id = expected.logical_index_id();
    let m = txn.get_for_update(LogicalKey::Manifest(id)).await?;
    let s = txn.get_for_update(LogicalKey::BuildState(id)).await?;
    Ok(check_in_flight_fence(m.as_ref(), s.as_ref(), expected, fence)?.clone())
}

/// Seals the claimed epoch's inventory and moves `BuildState` to `Loaded` (idempotent).
pub(crate) async fn seal_loaded<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    fence: WriteFence,
    summary: SealedSummary,
) -> Result<()> {
    let id = index.logical_index_id();
    let backend = bulk.backend();
    let budget = backend.admission_budget();

    retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::RunBulkBuild,
        UnknownCommit::Retry,
        |mut txn| async move {
            let cur = check_txn_fence(&mut txn, index, fence).await?;
            if cur.phase == BuildPhase::Loaded && cur.total_entries == summary.entries {
                txn.rollback().await;
                return Ok((None, ()));
            }
            let next = BuildState {
                phase: BuildPhase::Loaded,
                total_entries: summary.entries,
                total_records: summary.records,
                trees: summary.trees,
                partitions: summary.partitions,
                ..cur
            };
            txn.put(
                LogicalKey::BuildState(id),
                PersistentValue::BuildState(Box::new(next)),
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
    if !BuildState::is_terminal_failure(kind) {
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
            let Some(PersistentValue::BuildState(mut current)) =
                txn.get_for_update(key.clone()).await?
            else {
                txn.rollback().await;
                return Ok((None, ()));
            };
            let superseded = current.failure.is_some()
                || current.epoch != expected_epoch
                || worker_fence.is_some_and(|f| current.writer_token != f.owner);
            if superseded {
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

pub(crate) fn io(e: std::io::Error) -> Error {
    Error::with_source(ErrorKind::Other, e)
}

pub(crate) fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
