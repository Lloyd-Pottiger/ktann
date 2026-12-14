//! Bulk Build epoch claims, writer fencing, transaction chunking, and local-driver retry
//! coordination.
//!
//! A driver claims a fresh monotonic epoch bound to one Shard Map under `get_for_update`,
//! and every later write transaction conflict-protects `(IndexManifest, BuildState)` against
//! that epoch and map digest, so a newer claim, an abort, or publication fences out any
//! stale writer.

use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{
    BulkBuildOptions, BulkBuildReport, BulkWorkerOptions, Error, ErrorKind, OperationOptions,
    Record, Result,
};
use crate::observe::labels::Operation;
use crate::storage::backend::{AdmissionBudget, Backend, WriteTxn};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{
    BuildRequest, BuildState, IndexLifecycle, IndexManifest, PersistentValue,
};
use crate::storage::{LogicalRange, ReadLogicalTxn, WriteLogicalTxn};

use super::{CpuAdmission, OperationContext, lifecycle::RetryPolicy};

#[path = "bulk_pipeline.rs"]
pub(crate) mod bulk_pipeline;
#[path = "bulk_primitives.rs"]
pub(crate) mod bulk_primitives;
#[path = "bulk_units.rs"]
pub(crate) mod bulk_units;

pub(super) const MAX_WRITER_LANES: usize = 64;
const MAX_TXN_AFFECTED_BYTES: usize = 8 * 1024 * 1024;

/// One claimed build epoch and its binding; every serving write re-checks both.
///
/// `binding` is the claimed Build Plan digest for Wave 0 `IngestBucket` writes or the bound
/// Shard Map digest for every later write.
#[derive(Clone, Copy)]
pub(crate) struct WriteFence {
    pub epoch: u64,
    pub binding: [u8; 32],
}

impl From<crate::bulk::WriterGrant> for WriteFence {
    fn from(grant: crate::bulk::WriterGrant) -> Self {
        Self {
            epoch: grant.epoch,
            binding: grant.binding,
        }
    }
}

impl From<WriteFence> for crate::bulk::WriterGrant {
    fn from(fence: WriteFence) -> Self {
        Self {
            epoch: fence.epoch,
            binding: fence.binding,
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
    request: BuildRequest,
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
        Some(PersistentValue::BuildState(s)) if s.request == request => Ok(BuildView::Building(*s)),
        _ => Err(corrupt()),
    }
}

async fn complete_attempt<B, F, I>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    request: BuildRequest,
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
    if let BuildView::Active(m) = read_build_view(bulk, index, request).await? {
        return Ok(m);
    }
    let (active, attempt) =
        bulk_pipeline::run_pipeline(bulk, index, request, source, build_options, options).await?;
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
    request: BuildRequest,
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
            request,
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

/// Claims a fresh monotonic epoch bound to `plan`, fencing out every earlier writer, then
/// clears serving data an earlier epoch may have committed. The returned fence admits the
/// plan's Wave 0 `IngestBucket` writes; [`bind_shard_map`] later returns the fence of every
/// other unit.
///
/// The claim is not idempotent, so an unknown commit outcome is returned rather than
/// retried; a caller that claims again simply fences the uncertain claim.
pub(crate) async fn claim_epoch<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    request: BuildRequest,
    plan: &crate::bulk::BuildPlan,
) -> Result<WriteFence> {
    plan.bind(index, request.expected_items())?;
    let backend = bulk.backend();
    let budget = backend.admission_budget();
    let id = index.logical_index_id();
    let (digest, units) = (plan.digest(), plan.id_buckets());
    let fence = retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::RunBulkBuild,
        UnknownCommit::Propagate,
        |mut txn| async move {
            building_in_flight(&mut txn, index).await?;
            let existing = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) if s.request == request => *s,
                _ => return Err(corrupt()),
            };
            let fence = WriteFence {
                epoch: existing
                    .epoch
                    .checked_add(1)
                    .ok_or_else(|| Error::new(ErrorKind::IdExhausted))?,
                binding: digest,
            };
            let state = BuildState {
                epoch: fence.epoch,
                plan: digest,
                units,
                ..BuildState::reserved(existing.request)
            };
            txn.put(
                LogicalKey::BuildState(id),
                PersistentValue::BuildState(Box::new(state)),
            )
            .await?;
            Ok((Some(txn), fence))
        },
    )
    .await?;
    // An earlier epoch may have committed units of another plan.
    if fence.epoch > 1 {
        clear_stale_serving_data(bulk, index, fence).await?;
    }
    Ok(fence)
}

/// Ends Wave 0 of the epoch claimed by `fence` by binding `shard_map` (derived from that
/// epoch's Build Plan), returning the fence of every later unit. Binding the same map again
/// is idempotent; binding another map fails with `InvalidArgument`, and a newer claim with
/// `BulkBuildSuperseded`.
pub(crate) async fn bind_shard_map<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    fence: WriteFence,
    shard_map: &crate::bulk::ShardMap,
) -> Result<WriteFence> {
    shard_map.bind(index)?;
    if shard_map.plan_digest() != fence.binding {
        return Err(Error::invalid_argument());
    }
    let backend = bulk.backend();
    let budget = backend.admission_budget();
    let id = index.logical_index_id();
    let (digest, units) = (
        shard_map.digest(),
        u32::try_from(shard_map.units().len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?,
    );
    retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::RunBulkBuild,
        UnknownCommit::Retry,
        |mut txn| async move {
            building_in_flight(&mut txn, index).await?;
            let existing = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) => *s,
                None => return Err(Error::new(ErrorKind::BulkBuildSuperseded)),
                _ => return Err(corrupt()),
            };
            if existing.epoch != fence.epoch || existing.plan != fence.binding {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
            if existing.shard_map == digest {
                return Ok((None, ()));
            }
            if existing.shard_map != [0; 32] {
                return Err(Error::invalid_argument());
            }
            let state = BuildState {
                shard_map: digest,
                units,
                ..existing
            };
            txn.put(
                LogicalKey::BuildState(id),
                PersistentValue::BuildState(Box::new(state)),
            )
            .await?;
            Ok((Some(txn), ()))
        },
    )
    .await?;
    Ok(WriteFence {
        epoch: fence.epoch,
        binding: digest,
    })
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

/// Atomically clears serving KV keys (`LogicalRange::serving_data`) left by an earlier epoch before rewriting.
async fn clear_stale_serving_data<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    fence: WriteFence,
) -> Result<()> {
    let backend = bulk.backend();
    let hard_limits = backend.hard_limits();
    let txn_budget = backend.admission_budget();
    let range = LogicalRange::serving_data(index);
    let range_ref = &range;
    retry_ctx_write(
        bulk,
        backend.as_ref(),
        txn_budget,
        Operation::RunBulkBuild,
        UnknownCommit::Retry,
        |raw_boot| async move {
            let mut txn =
                WriteLogicalTxn::for_index(raw_boot.into_raw(), index, hard_limits, txn_budget);
            check_txn_fence(&mut txn, index, fence).await?;
            txn.clear_range(range_ref).await?;
            Ok((Some(txn), ()))
        },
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
/// is a valid `BuildState`, and its epoch and binding still match `fence`: the claimed Build
/// Plan (`IngestBucket`, whose output is input-determined and so safe to rewrite at any time
/// in the epoch) or the bound Shard Map (every later unit).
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
    let phase_matches = state.plan == fence.binding || state.shard_map == fence.binding;
    if state.epoch != fence.epoch || !phase_matches {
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
