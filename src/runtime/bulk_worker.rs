//! Bulk Build epoch claims, writer fencing, and local-driver retry coordination.
//!
//! A driver claims a fresh monotonic epoch bound to one Shard Map under `get_for_update`.
//! Re-claiming the same Shard Map preserves `map_epoch` and existing serving/attempt state
//! while fencing older writers; switching Shard Maps bumps `map_epoch = epoch` and
//! atomically clears serving data and `UnitAttempt` keys in the claim transaction. Every
//! later write transaction conflict-protects `(IndexManifest, BuildState)` (and
//! `UnitAttempt(unit)` for per-unit chunk and clear writes) against that grant, so a
//! newer claim, concurrent unit attempt, abort, or publication fences out stale writers.

use std::future::Future;
use std::sync::Arc;

use crate::api::{
    BulkBuildOptions, BulkBuildReport, BulkWorkerOptions, Error, ErrorKind, OperationOptions,
    Record, Result,
};
use crate::observe::labels::Operation;
use crate::storage::backend::{AdmissionBudget, Backend, WriteTxn};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{BuildState, IndexLifecycle, IndexManifest, PersistentValue};
use crate::storage::{LogicalRange, ReadLogicalTxn, WriteLogicalTxn};

use super::{CpuAdmission, OperationContext, lifecycle::RetryPolicy};

#[path = "bulk_pipeline.rs"]
pub(crate) mod bulk_pipeline;
#[path = "bulk_primitives.rs"]
pub(crate) mod bulk_primitives;
#[path = "bulk_units.rs"]
pub(crate) mod bulk_units;

pub(super) const MAX_WRITER_LANES: usize = 64;

/// One claimed build epoch, its Shard Map generation, and bound Shard Map digest;
/// every serving write re-checks all three.
#[derive(Clone, Copy)]
pub(crate) struct WriteFence {
    pub epoch: u64,
    pub map_epoch: u64,
    pub shard_map: [u8; 32],
}

impl From<crate::bulk::WriterGrant> for WriteFence {
    fn from(grant: crate::bulk::WriterGrant) -> Self {
        Self {
            epoch: grant.epoch,
            map_epoch: grant.map_epoch,
            shard_map: grant.shard_map,
        }
    }
}

impl From<WriteFence> for crate::bulk::WriterGrant {
    fn from(fence: WriteFence) -> Self {
        Self {
            epoch: fence.epoch,
            map_epoch: fence.map_epoch,
            shard_map: fence.shard_map,
        }
    }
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
    async fn commit_prepared<W, T>(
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

/// Executes a context-managed index-bound write transaction with bounded retries.
pub(crate) async fn retry_ctx_write<'b, B, T, F, Fut>(
    bulk: &mut BulkContext<'_, B>,
    backend: &'b B,
    manifest: &'b IndexManifest,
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
                    prepare(WriteLogicalTxn::for_index(
                        raw,
                        manifest,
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

/// Executes a non-context write transaction step with bounded retries, retrying
/// unknown commit outcomes (for idempotent writes under a fixed attempt).
pub(crate) async fn retry_raw_write<T, F, Fut>(
    control: &OperationOptions,
    op: Operation,
    retry: RetryPolicy,
    step: F,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = CommitStep<T>>,
{
    retry_raw_write_with(control, op, retry, UnknownCommit::Retry, step).await
}

/// Executes a non-context write transaction step with bounded retries and explicit
/// [`UnknownCommit`] handling.
pub(crate) async fn retry_raw_write_with<T, F, Fut>(
    control: &OperationOptions,
    op: Operation,
    retry: RetryPolicy,
    unknown: UnknownCommit,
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
        if let Some(done) = outcome.resolve(op, retry, &mut attempts, unknown).await? {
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

fn check_building_in_flight(lifecycle: IndexLifecycle) -> Result<()> {
    match lifecycle {
        IndexLifecycle::Building => Ok(()),
        IndexLifecycle::Active => Err(Error::new(ErrorKind::BulkBuildSuperseded)),
    }
}

/// Classifies a read-only `Manifest` lookup for an in-flight worker.
fn check_manifest_building_in_flight(
    value: Option<&PersistentValue>,
    expected: &IndexManifest,
) -> Result<()> {
    match value {
        None => Err(Error::new(ErrorKind::IndexNotFound)),
        Some(PersistentValue::IndexManifest(m)) if m.has_same_immutable_identity(expected) => {
            check_building_in_flight(m.lifecycle())
        }
        _ => Err(corrupt()),
    }
}

/// In-flight lifecycle check (`Active` means a peer already published and supersedes this attempt).
async fn building_in_flight<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    expected: &IndexManifest,
) -> Result<()> {
    check_building_in_flight(manifest(txn, expected).await?.lifecycle())
}

/// One snapshot of a Bulk Build's `(Index Manifest, BuildState)`.
pub(crate) enum BuildView {
    /// The index is already published.
    Active(IndexManifest),
    /// The index is `Building` under the returned `BuildState`.
    Building(BuildState),
}

/// Reads `(Index Manifest, BuildState)` in one snapshot with retry.
///
/// An absent manifest surfaces as `IndexNotFound`; a foreign identity or `BuildState` is
/// `Corruption`.
pub(crate) async fn read_build_view<B: Backend>(
    bulk: &BulkContext<'_, B>,
    expected: &IndexManifest,
) -> Result<BuildView> {
    let id = expected.logical_index_id();
    let backend = bulk.backend();
    let fetched = retry_read(bulk.options(), bulk.retry(), || {
        let backend = Arc::clone(&backend);
        async move {
            let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
            txn.batch_get(vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)])
                .await
        }
    })
    .await?;
    let [manifest, state]: [Option<PersistentValue>; 2] = fetched
        .try_into()
        .map_err(|_| Error::new(ErrorKind::Backend))?;
    match manifest {
        Some(PersistentValue::IndexManifest(m)) if m.has_same_immutable_identity(expected) => {
            match m.lifecycle() {
                IndexLifecycle::Active => return Ok(BuildView::Active(*m)),
                IndexLifecycle::Building => {}
            }
        }
        None => return Err(Error::new(ErrorKind::IndexNotFound)),
        _ => return Err(corrupt()),
    }
    match state {
        Some(PersistentValue::BuildState(s)) => Ok(BuildView::Building(*s)),
        _ => Err(corrupt()),
    }
}

async fn complete_attempt<B, F, I>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    source: Arc<F>,
    build_options: BulkBuildOptions,
    options: &BulkWorkerOptions,
    report: &mut BulkBuildReport,
) -> Result<IndexManifest>
where
    B: Backend,
    F: Fn() -> I + Send + Sync + 'static,
    I: Iterator<Item = Result<Record>>,
{
    if let BuildView::Active(m) = read_build_view(bulk, index).await? {
        return Ok(m);
    }
    let (active, attempt) =
        bulk_pipeline::run_pipeline(bulk, index, source, build_options, options).await?;
    *report = attempt;
    Ok(active)
}

/// Runs the local driver to publication, or returns the already-`Active` identity.
///
/// This loop is the single owner of "another caller already finished": a driver superseded
/// by a newer claim or a publication returns `BulkBuildSuperseded`, and the next attempt
/// re-reads `(IndexManifest, BuildState)` to return the `Active` index or rebuild in a new
/// epoch. Any other error is checked once against a concurrent publication before surfacing.
pub(crate) async fn complete<B, F, I>(
    context: &mut OperationContext<B>,
    index: IndexManifest,
    source: Arc<F>,
    build_options: BulkBuildOptions,
    options: BulkWorkerOptions,
    retry: RetryPolicy,
) -> Result<(IndexManifest, BulkBuildReport)>
where
    B: Backend,
    F: Fn() -> I + Send + Sync + 'static,
    I: Iterator<Item = Result<Record>>,
{
    build_options.validate()?;
    options.validate()?;
    let mut bulk = BulkContext::new(context, retry);
    let mut attempts = 0;
    let mut report = BulkBuildReport::default();
    loop {
        bulk.checkpoint()?;
        let result = complete_attempt(
            &mut bulk,
            &index,
            Arc::clone(&source),
            build_options,
            &options,
            &mut report,
        )
        .await;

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
                if error.kind() == ErrorKind::BulkBuildSuperseded
                    && !retry.would_exhaust(attempts) =>
            {
                retry.wait(attempts).await;
                attempts += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

/// Claims a fresh monotonic epoch bound to `shard_map`, fencing out every earlier writer.
///
/// Re-claiming the same `ShardMap` preserves `map_epoch`, existing serving data, and
/// `UnitAttempt` rows so already-completed units remain publishable under the new grant.
/// Switching to a different `ShardMap` bumps `map_epoch = epoch` and atomically clears
/// `LogicalRange::serving_data` and `LogicalRange::unit_attempts` inside the claim
/// transaction, preventing stale data or `M -> M' -> M` receipt reuse.
///
/// The claim is not idempotent, so an unknown commit outcome is returned rather than
/// retried; a caller that claims again simply fences the uncertain claim.
pub(crate) async fn claim_epoch<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    shard_map: &crate::bulk::ShardMap,
) -> Result<WriteFence> {
    let (map_c, index_c) = (shard_map.clone(), index.clone());
    bulk.blocking(move || map_c.bind(&index_c).map(|_| ()))
        .await?;
    let backend = bulk.backend();
    let budget = backend.admission_budget();
    let id = index.logical_index_id();
    let (digest, units, total_items) = (
        shard_map.digest(),
        u32::try_from(shard_map.units().len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?,
        shard_map.total_rows(),
    );
    let serving_range = LogicalRange::serving_data(index);
    let attempts_range = LogicalRange::unit_attempts(index);
    let (serving_ref, attempts_ref) = (&serving_range, &attempts_range);
    retry_ctx_write(
        bulk,
        backend.as_ref(),
        index,
        budget,
        Operation::RunBulkBuild,
        UnknownCommit::Propagate,
        |mut txn| async move {
            txn.warm_for_update(vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)])
                .await?;
            building_in_flight(&mut txn, index).await?;
            let existing = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) => *s,
                _ => return Err(corrupt()),
            };
            let next_epoch = existing
                .epoch
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::IdExhausted))?;
            let same_map = existing.epoch > 0 && existing.shard_map == digest;
            if same_map && (existing.units != units || existing.total_items != total_items) {
                return Err(corrupt());
            }
            let map_epoch = if same_map {
                existing.map_epoch
            } else {
                next_epoch
            };
            if existing.epoch > 0 && !same_map {
                txn.clear_range(serving_ref).await?;
                txn.clear_range(attempts_ref).await?;
            }
            let fence = WriteFence {
                epoch: next_epoch,
                map_epoch,
                shard_map: digest,
            };
            let state = BuildState {
                epoch: next_epoch,
                map_epoch,
                shard_map: digest,
                units,
                total_items,
            };
            txn.put(
                LogicalKey::BuildState(id),
                PersistentValue::BuildState(Box::new(state)),
            )
            .await?;
            Ok((Some(txn), fence))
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

/// Authoritative in-flight fence check operating on `(IndexManifest, BuildState)`.
///
/// Validates that `manifest_val` matches `expected` in `Building` lifecycle, `state_val`
/// is a valid `BuildState`, and its epoch, `map_epoch`, and bound Shard Map still match
/// `fence`.
fn check_in_flight_fence<'a>(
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
    if state.epoch != fence.epoch
        || state.map_epoch != fence.map_epoch
        || state.shard_map != fence.shard_map
    {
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

pub(crate) fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
