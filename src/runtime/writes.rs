//! Manifest-validated write attempts shared by mutations and maintenance.
//!
//! Each attempt opens a fresh transaction, update-protects and validates the
//! Active Index Manifest, runs the caller's step, and commits. Definite aborts
//! replay the whole attempt under bounded [`RetryPolicy`]; exhaustion returns
//! `ContentionExhausted`. Unknown commit outcomes are returned without retry
//! (ADR 0012); callers recover through the owning operation's protocol.
//!
//! Foreground attempts honor [`OperationContext`] cancellation and deadlines
//! and cross the Runtime's native commit boundary. Maintenance commits directly.

use std::future::Future;
use std::time::Instant;

use tokio_util::sync::CancellationToken;

use crate::api::{Error, ErrorKind, Result};
use crate::observe::labels::{Operation, WriteAttemptOutcome};
use crate::observe::metrics;
use crate::storage::backend::{Backend, WriteTxn};
use crate::storage::values::IndexManifest;
use crate::storage::{TransactionSize, WriteLogicalTxn};

use super::OperationContext;
use super::lifecycle::RetryPolicy;
use super::reads;

/// One zero-allocation write-attempt step executed inside [`run_write_attempt`],
/// [`run_write_step`], or [`run_write_step_budgeted`].
///
/// Passing both `self` and the transaction by value avoids higher-ranked
/// borrows across the trait boundary, proving every calling future is `Send`
/// without per-attempt `Box::pin` heap allocation.
pub(crate) trait WriteStep<'m, T: WriteTxn, O>: Sized + Send {
    /// Executes one attempt body against the manifest-validated transaction,
    /// returning `(self, txn, outcome)` so retry loops reuse the step without
    /// cloning or re-allocating.
    fn execute(
        self,
        txn: WriteLogicalTxn<'m, T>,
    ) -> impl Future<Output = (Self, WriteLogicalTxn<'m, T>, Result<StepControl<O>>)> + Send;
}

/// Control-flow outcome of one write-attempt step inside [`run_write_step`].
pub(crate) enum StepControl<O> {
    /// Commit staged mutations and return `O`; if zero mutations were staged,
    /// roll back without a backend commit so no empty commit executes and
    /// `CommitBoundary::Armed` remains intact.
    Commit(O),
    /// Roll back without committing and return `O` immediately.
    Noop(O),
    /// Roll back without committing and retry the whole attempt under the
    /// shared bounded [`RetryPolicy`] (exhaustion returns
    /// `ErrorKind::ContentionExhausted`).
    Retry,
}

/// Opens one write transaction bound to the Logical Index, update-protecting
/// and validating the persisted Active Manifest of the opened handle first.
///
/// The Manifest conflict aborts the transaction if a concurrent drop
/// transition commits. Fast-path validation compares canonical bytes via
/// `memcmp` with zero allocations and falls back to full bootstrap decoding
/// only on mismatch so lifecycle and corruption errors classify identically.
pub(crate) async fn open_validated_write<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
) -> Result<WriteLogicalTxn<'m, B::WriteTxn<'b>>> {
    let mut raw = backend.begin_write().await?;
    let validated = match raw.get_for_update(handle_manifest.manifest_key()).await {
        Ok(bytes) => reads::validate_raw_active_manifest(bytes, handle_manifest),
        Err(error) => Err(error),
    };
    if let Err(error) = validated {
        raw.rollback().await;
        return Err(error);
    }
    Ok(WriteLogicalTxn::for_index(
        raw,
        handle_manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    ))
}

/// Records the native commit wait and outcome of one finished commit call.
fn observe_commit(operation: Operation, committed: &Result<()>, started: Instant) {
    metrics::write_commit_finished(
        operation,
        WriteAttemptOutcome::from_result(committed),
        started.elapsed(),
    );
}

/// Cancellation and commit-boundary control for [`run_write_attempt`] and
/// [`run_write_step`].
///
/// Foreground operations cross the Runtime's [`OperationContext`] commit
/// boundary; background maintenance commits directly under an optional
/// shutdown [`CancellationToken`]. Making the two modes an enum prevents
/// passing both simultaneously.
pub(crate) enum WriteControl<'a, B: Backend> {
    Foreground(&'a mut OperationContext<B>),
    Background(Option<&'a CancellationToken>),
}

impl<B: Backend> WriteControl<'_, B> {
    fn checkpoint(&self) -> Result<()> {
        match self {
            Self::Foreground(context) => context.checkpoint(),
            Self::Background(cancel) => {
                if cancel.is_some_and(CancellationToken::is_cancelled) {
                    Err(Error::new(ErrorKind::Cancelled))
                } else {
                    Ok(())
                }
            }
        }
    }

    fn cancel_token(&self) -> Option<&CancellationToken> {
        match self {
            Self::Foreground(context) => context.options.cancellation(),
            Self::Background(cancel) => *cancel,
        }
    }
}

/// Result of one single manifest-validated write attempt executed by
/// [`run_write_attempt`].
pub(crate) enum AttemptOutcome<O> {
    /// Committed (or rolled back cleanly on zero-mutation `Commit`/`Noop`).
    Done(O),
    /// Rolled back due to `StepControl::Retry` or `ErrorKind::RetryableAbort`.
    Retry,
}

async fn run_write_attempt_inner<'b, 'm, B: Backend, O: Send, S>(
    backend: &'b B,
    control: &mut WriteControl<'_, B>,
    handle_manifest: &'m IndexManifest,
    operation: Operation,
    step: S,
) -> Result<(S, AttemptOutcome<O>)>
where
    S: WriteStep<'m, B::WriteTxn<'b>, O>,
{
    control.checkpoint()?;
    let mut size = TransactionSize::default();
    let (step, attempted) = match open_validated_write(backend, handle_manifest).await {
        Ok(txn) => {
            let (step, txn, stepped) = step.execute(txn).await;
            size = txn.size();
            let outcome = match stepped {
                Ok(StepControl::Commit(outcome)) => {
                    if size.mutations() == 0 {
                        txn.rollback().await;
                        Ok(outcome)
                    } else {
                        let committed = match control {
                            WriteControl::Foreground(context) => {
                                context
                                    .commit(move |start| async move {
                                        let commit_started = Instant::now();
                                        let committed = txn.commit_with(start).await;
                                        observe_commit(operation, &committed, commit_started);
                                        committed
                                    })
                                    .await
                            }
                            WriteControl::Background(cancel) => {
                                if cancel.is_some_and(CancellationToken::is_cancelled) {
                                    txn.rollback().await;
                                    Err(Error::new(ErrorKind::Cancelled))
                                } else {
                                    let commit_started = Instant::now();
                                    let committed = txn.commit().await;
                                    observe_commit(operation, &committed, commit_started);
                                    committed
                                }
                            }
                        };
                        committed.map(|()| outcome)
                    }
                }
                Ok(StepControl::Noop(outcome)) => {
                    txn.rollback().await;
                    Ok(outcome)
                }
                Ok(StepControl::Retry) => {
                    txn.rollback().await;
                    Err(Error::new(ErrorKind::RetryableAbort))
                }
                Err(error) => {
                    txn.rollback().await;
                    Err(error)
                }
            };
            (step, outcome)
        }
        Err(error) => (step, Err(error)),
    };
    metrics::write_attempt_finished(
        operation,
        WriteAttemptOutcome::from_result(&attempted),
        size.mutations(),
        size.bytes(),
    );
    match attempted {
        Ok(outcome) => Ok((step, AttemptOutcome::Done(outcome))),
        // The commit boundary is included in the whole-attempt retry;
        // an unknown outcome is returned, never retried.
        Err(error) if error.kind() == ErrorKind::RetryableAbort => {
            Ok((step, AttemptOutcome::Retry))
        }
        Err(error) => Err(error),
    }
}

/// Executes one manifest-validated write attempt with full metrics observation.
///
/// Commits non-empty mutations, rolls back cleanly on zero-mutation
/// `Commit`/`Noop`, and returns `Ok(AttemptOutcome::Retry)` on
/// `StepControl::Retry` or `ErrorKind::RetryableAbort`. Non-retryable errors —
/// including `ErrorKind::CommitOutcomeUnknown` (ADR 0012) — propagate
/// immediately without retry.
#[expect(
    clippy::manual_async_fn,
    reason = "explicit `+ Send` opaque return keeps spawned callers from leaking WriteStep GAT lifetimes (rustc #100013)"
)]
pub(crate) fn run_write_attempt<'b, 'm, B: Backend, O: Send>(
    backend: &'b B,
    control: &mut WriteControl<'_, B>,
    handle_manifest: &'m IndexManifest,
    operation: Operation,
    step: impl WriteStep<'m, B::WriteTxn<'b>, O>,
) -> impl Future<Output = Result<AttemptOutcome<O>>> + Send {
    async move {
        run_write_attempt_inner(backend, control, handle_manifest, operation, step)
            .await
            .map(|(_, outcome)| outcome)
    }
}

/// Runs one bounded write operation sharing a caller-owned `failed_attempts`
/// counter across inner commit retries and any enclosing rediscovery loop.
#[expect(
    clippy::manual_async_fn,
    reason = "explicit `+ Send` opaque return keeps spawned callers from leaking WriteStep GAT lifetimes (rustc #100013)"
)]
pub(crate) fn run_write_step_budgeted<'b, 'm, B: Backend, O: Send>(
    backend: &'b B,
    mut control: WriteControl<'_, B>,
    handle_manifest: &'m IndexManifest,
    retry: &RetryPolicy,
    failed_attempts: &mut u32,
    operation: Operation,
    mut step: impl WriteStep<'m, B::WriteTxn<'b>, O>,
) -> impl Future<Output = Result<O>> + Send {
    async move {
        loop {
            let (returned, outcome) =
                run_write_attempt_inner(backend, &mut control, handle_manifest, operation, step)
                    .await?;
            step = returned;
            match outcome {
                AttemptOutcome::Done(outcome) => return Ok(outcome),
                AttemptOutcome::Retry => {
                    retry
                        .wait_or_exhaust_cancellable(
                            operation,
                            failed_attempts,
                            control.cancel_token(),
                        )
                        .await?;
                }
            }
        }
    }
}

/// Runs one bounded write operation as a single-loop sequence of whole
/// attempts with explicit [`StepControl`] outcomes and [`WriteControl`].
#[expect(
    clippy::manual_async_fn,
    reason = "explicit `+ Send` opaque return keeps spawned callers from leaking WriteStep GAT lifetimes (rustc #100013)"
)]
pub(crate) fn run_write_step<'b, 'm, B: Backend, O: Send>(
    backend: &'b B,
    control: WriteControl<'_, B>,
    handle_manifest: &'m IndexManifest,
    retry: &RetryPolicy,
    operation: Operation,
    step: impl WriteStep<'m, B::WriteTxn<'b>, O>,
) -> impl Future<Output = Result<O>> + Send {
    async move {
        let mut failed_attempts = 0_u32;
        run_write_step_budgeted(
            backend,
            control,
            handle_manifest,
            retry,
            &mut failed_attempts,
            operation,
            step,
        )
        .await
    }
}

#[cfg(test)]
pub(super) mod test_backend {
    use std::collections::{BTreeMap, VecDeque};
    use std::ops::Bound;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use bytes::Bytes;

    use crate::api::{Error, ErrorKind, Result};
    use crate::storage::backend::{
        AdmissionBudget, Backend, Capabilities, CommitStart, HardLimits, Mutation, ReadOps,
        ReadTxn, ScanLimits, ScanPage, ScanPageBuilder, WriteTxn,
    };
    use crate::storage::keys::{self, KeyRange};

    /// Fault injected on commit for runtime unit tests.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum Fault {
        Abort,
        UnknownApplied,
        UnknownNotApplied,
    }

    struct State {
        data: BTreeMap<Vec<u8>, Vec<u8>>,
        commit_faults: VecDeque<Fault>,
        get_for_update_faults: VecDeque<ErrorKind>,
    }

    /// Minimal in-crate transactional backend for `src/runtime/` unit tests.
    #[derive(Clone)]
    pub(crate) struct MiniBackend {
        state: Arc<Mutex<State>>,
        begin_writes: Arc<AtomicUsize>,
        commits: Arc<AtomicUsize>,
        active_txns: Arc<AtomicUsize>,
    }

    impl MiniBackend {
        pub(crate) fn new() -> Self {
            Self {
                state: Arc::new(Mutex::new(State {
                    data: BTreeMap::new(),
                    commit_faults: VecDeque::new(),
                    get_for_update_faults: VecDeque::new(),
                })),
                begin_writes: Arc::new(AtomicUsize::new(0)),
                commits: Arc::new(AtomicUsize::new(0)),
                active_txns: Arc::new(AtomicUsize::new(0)),
            }
        }

        pub(crate) fn push_commit_fault(&self, fault: Fault) {
            self.state.lock().unwrap().commit_faults.push_back(fault);
        }

        pub(crate) fn push_get_for_update_fault(&self, kind: ErrorKind) {
            self.state
                .lock()
                .unwrap()
                .get_for_update_faults
                .push_back(kind);
        }

        pub(crate) fn reset_counts(&self) {
            self.begin_writes.store(0, Ordering::SeqCst);
            self.commits.store(0, Ordering::SeqCst);
        }

        pub(crate) fn begin_writes(&self) -> usize {
            self.begin_writes.load(Ordering::SeqCst)
        }

        pub(crate) fn commits(&self) -> usize {
            self.commits.load(Ordering::SeqCst)
        }

        pub(crate) fn active_txns(&self) -> usize {
            self.active_txns.load(Ordering::SeqCst)
        }
    }

    pub(crate) struct MiniReadTxn {
        snapshot: BTreeMap<Vec<u8>, Vec<u8>>,
        active_txns: Arc<AtomicUsize>,
    }

    impl Drop for MiniReadTxn {
        fn drop(&mut self) {
            self.active_txns.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn scan_map(
        map: &BTreeMap<Vec<u8>, Vec<u8>>,
        range: &KeyRange,
        limits: ScanLimits,
    ) -> Result<ScanPage> {
        let mut page = ScanPageBuilder::new(limits)?;
        if range.start() < range.end() {
            for (k, v) in
                map.range::<[u8], _>((Bound::Included(range.start()), Bound::Excluded(range.end())))
            {
                if !page.try_push(k.as_slice(), v.as_slice())? {
                    return page.continued(keys::MAX_TREE_KEY_BYTES + 64);
                }
            }
        }
        Ok(page.terminal())
    }

    impl ReadOps for MiniReadTxn {
        async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
            Ok(self.snapshot.get(key.as_ref()).cloned().map(Bytes::from))
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
            Ok(keys
                .iter()
                .map(|k| self.snapshot.get(k.as_ref()).cloned().map(Bytes::from))
                .collect())
        }

        async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
            scan_map(&self.snapshot, range, limits)
        }

        async fn batch_scan(
            &mut self,
            ranges: &[KeyRange],
            limits: ScanLimits,
        ) -> Result<Vec<ScanPage>> {
            limits.validate()?;
            ranges
                .iter()
                .map(|r| scan_map(&self.snapshot, r, limits))
                .collect()
        }
    }

    impl ReadTxn for MiniReadTxn {}

    enum StagedOp {
        Put { key: Bytes, value: Bytes },
        Delete { key: Bytes },
        ClearRange { range: KeyRange },
    }

    impl From<Mutation> for StagedOp {
        fn from(mutation: Mutation) -> Self {
            match mutation {
                Mutation::Put { key, value } => Self::Put { key, value },
                Mutation::Delete { key } => Self::Delete { key },
            }
        }
    }

    pub(crate) struct MiniWriteTxn {
        state: Arc<Mutex<State>>,
        snapshot: BTreeMap<Vec<u8>, Vec<u8>>,
        staged: Vec<StagedOp>,
        commits: Arc<AtomicUsize>,
        active_txns: Arc<AtomicUsize>,
    }

    impl Drop for MiniWriteTxn {
        fn drop(&mut self) {
            self.active_txns.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl MiniWriteTxn {
        fn view(&self) -> BTreeMap<Vec<u8>, Vec<u8>> {
            let mut map = self.snapshot.clone();
            apply_mutations(&mut map, &self.staged);
            map
        }
    }

    fn apply_mutations(map: &mut BTreeMap<Vec<u8>, Vec<u8>>, staged: &[StagedOp]) {
        for m in staged {
            match m {
                StagedOp::Put { key, value } => {
                    map.insert(key.to_vec(), value.to_vec());
                }
                StagedOp::Delete { key } => {
                    map.remove(key.as_ref());
                }
                StagedOp::ClearRange { range } => {
                    let keys: Vec<Vec<u8>> = map
                        .range::<[u8], _>((
                            Bound::Included(range.start()),
                            Bound::Excluded(range.end()),
                        ))
                        .map(|(k, _)| k.clone())
                        .collect();
                    for k in keys {
                        map.remove(&k);
                    }
                }
            }
        }
    }

    impl ReadOps for MiniWriteTxn {
        async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
            Ok(self.view().get(key.as_ref()).cloned().map(Bytes::from))
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
            let view = self.view();
            Ok(keys
                .iter()
                .map(|k| view.get(k.as_ref()).cloned().map(Bytes::from))
                .collect())
        }

        async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
            scan_map(&self.view(), range, limits)
        }

        async fn batch_scan(
            &mut self,
            ranges: &[KeyRange],
            limits: ScanLimits,
        ) -> Result<Vec<ScanPage>> {
            limits.validate()?;
            let view = self.view();
            ranges.iter().map(|r| scan_map(&view, r, limits)).collect()
        }
    }

    impl WriteTxn for MiniWriteTxn {
        async fn get_for_update(&mut self, key: Bytes) -> Result<Option<Bytes>> {
            if let Some(kind) = self.state.lock().unwrap().get_for_update_faults.pop_front() {
                return Err(Error::new(kind));
            }
            self.get(key).await
        }

        async fn batch_get_for_update(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
            self.batch_get(keys).await
        }

        async fn put(&mut self, key: Bytes, value: Bytes) -> Result<()> {
            self.staged.push(StagedOp::Put { key, value });
            Ok(())
        }

        async fn delete(&mut self, key: Bytes) -> Result<()> {
            self.staged.push(StagedOp::Delete { key });
            Ok(())
        }

        async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
            self.staged
                .extend(mutations.into_iter().map(StagedOp::from));
            Ok(())
        }

        async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
            self.staged.push(StagedOp::ClearRange {
                range: range.clone(),
            });
            Ok(())
        }

        async fn commit_with(self, start: CommitStart) -> Result<()> {
            start.begin()?;
            let mut state = self.state.lock().unwrap();
            let fault = state.commit_faults.pop_front();
            self.commits.fetch_add(1, Ordering::SeqCst);
            match fault {
                None => {
                    apply_mutations(&mut state.data, &self.staged);
                    Ok(())
                }
                Some(Fault::Abort) => Err(Error::new(ErrorKind::RetryableAbort)),
                Some(Fault::UnknownApplied) => {
                    apply_mutations(&mut state.data, &self.staged);
                    Err(Error::new(ErrorKind::CommitOutcomeUnknown))
                }
                Some(Fault::UnknownNotApplied) => Err(Error::new(ErrorKind::CommitOutcomeUnknown)),
            }
        }

        async fn rollback(self) {}
    }

    impl Backend for MiniBackend {
        type ReadTxn<'backend> = MiniReadTxn;
        type WriteTxn<'backend> = MiniWriteTxn;

        fn hard_limits(&self) -> HardLimits {
            HardLimits {
                max_key_bytes: 16 * 1024,
                max_value_bytes: 1024 * 1024,
            }
        }

        fn admission_budget(&self) -> AdmissionBudget {
            AdmissionBudget {
                max_mutations: 4_096,
                max_mutation_bytes: 4 * 1024 * 1024,
                mutation_key_overhead_bytes: 0,
            }
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                transactional_clear_range: true,
            }
        }

        async fn shutdown(&self) {}

        fn begin_read(
            &self,
        ) -> impl std::future::Future<Output = Result<Self::ReadTxn<'_>>> + Send + '_ {
            let snapshot = self.state.lock().unwrap().data.clone();
            self.active_txns.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Ok(MiniReadTxn {
                snapshot,
                active_txns: Arc::clone(&self.active_txns),
            }))
        }

        fn begin_write(
            &self,
        ) -> impl std::future::Future<Output = Result<Self::WriteTxn<'_>>> + Send + '_ {
            let snapshot = self.state.lock().unwrap().data.clone();
            self.begin_writes.fetch_add(1, Ordering::SeqCst);
            self.active_txns.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Ok(MiniWriteTxn {
                state: Arc::clone(&self.state),
                snapshot,
                staged: Vec::new(),
                commits: Arc::clone(&self.commits),
                active_txns: Arc::clone(&self.active_txns),
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::test_backend::{Fault, MiniBackend};
    use super::*;
    use crate::api::{IndexConfig, Metric, OperationOptions, RuntimeConfig};
    use crate::runtime::Runtime;
    use crate::storage::keys::TreeKey;
    use crate::storage::tree_manifest;
    use crate::storage::values::{IndexLifecycle, PersistentValue};

    async fn setup_index() -> (MiniBackend, Runtime<MiniBackend>, IndexManifest) {
        let backend = MiniBackend::new();
        let runtime = Runtime::new(
            backend.clone(),
            RuntimeConfig::default()
                .with_maintenance(0, 0)
                .expect("zero maintenance"),
        )
        .expect("runtime");
        let index = runtime
            .create_index("writes-test", IndexConfig::new(2, Metric::L2).expect("cfg"))
            .await
            .expect("create index");
        let manifest = index.manifest_arc().as_ref().clone();
        (backend, runtime, manifest)
    }

    fn fast_retry(attempts: u32) -> RetryPolicy {
        RetryPolicy::for_fixup(
            &RuntimeConfig::default()
                .with_attempts(attempts, attempts)
                .and_then(|c| {
                    c.with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
                })
                .expect("retry config"),
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn open_validated_write_rolls_back_on_lifecycle_and_backend_errors() {
        let (backend, runtime, manifest) = setup_index().await;
        assert_eq!(backend.active_txns(), 0);

        // Happy path commits cleanly.
        let txn = open_validated_write(&backend, &manifest)
            .await
            .expect("active manifest validates");
        txn.rollback().await;
        assert_eq!(backend.active_txns(), 0);

        // Backend GetForUpdate abort rolls back raw transaction without leaking.
        backend.push_get_for_update_fault(ErrorKind::RetryableAbort);
        assert_eq!(
            open_validated_write(&backend, &manifest)
                .await
                .expect_err("abort")
                .kind(),
            ErrorKind::RetryableAbort
        );
        assert_eq!(backend.active_txns(), 0);

        // Dropping manifest fails closed and rolls back raw transaction.
        let raw = backend.begin_write().await.expect("begin write");
        let mut boot = crate::storage::WriteLogicalTxn::bootstrap(
            raw,
            backend.hard_limits(),
            backend.admission_budget(),
        );
        let dropping = manifest.clone().with_lifecycle(IndexLifecycle::Dropping);
        boot.put(
            crate::storage::keys::LogicalKey::Manifest(manifest.logical_index_id()),
            PersistentValue::IndexManifest(Box::new(dropping)),
        )
        .await
        .expect("put dropping");
        boot.commit().await.expect("commit dropping");

        assert_eq!(
            open_validated_write(&backend, &manifest)
                .await
                .expect_err("dropping")
                .kind(),
            ErrorKind::IndexDropping
        );
        assert_eq!(backend.active_txns(), 0);

        runtime.shutdown().await.expect("shutdown");
    }

    struct StaticStep<F>(F);

    impl<'m, T: WriteTxn, O: Send, F> WriteStep<'m, T, O> for StaticStep<F>
    where
        F: FnMut() -> Result<StepControl<O>> + Send,
    {
        async fn execute(
            mut self,
            txn: WriteLogicalTxn<'m, T>,
        ) -> (Self, WriteLogicalTxn<'m, T>, Result<StepControl<O>>) {
            let outcome = (self.0)();
            (self, txn, outcome)
        }
    }

    struct CreateTreeStep {
        tree_key: TreeKey,
        attempts: Option<Arc<AtomicUsize>>,
    }

    impl<'m, T: WriteTxn> WriteStep<'m, T, bool> for CreateTreeStep {
        async fn execute(
            self,
            mut txn: WriteLogicalTxn<'m, T>,
        ) -> (Self, WriteLogicalTxn<'m, T>, Result<StepControl<bool>>) {
            if let Some(attempts) = &self.attempts {
                attempts.fetch_add(1, Ordering::SeqCst);
            }
            let outcome = tree_manifest::create_tree(&mut txn, &self.tree_key)
                .await
                .map(|_| StepControl::Commit(true));
            (self, txn, outcome)
        }
    }

    struct ReserveOneStep {
        tree_key: TreeKey,
    }

    impl<'m, T: WriteTxn> WriteStep<'m, T, ()> for ReserveOneStep {
        async fn execute(
            self,
            mut txn: WriteLogicalTxn<'m, T>,
        ) -> (Self, WriteLogicalTxn<'m, T>, Result<StepControl<()>>) {
            let outcome = tree_manifest::reserve_partition_keys(&mut txn, &self.tree_key, 1)
                .await
                .map(|_| StepControl::Commit(()));
            (self, txn, outcome)
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zero_mutation_commit_and_noop_roll_back_without_backend_commit() {
        let (backend, runtime, manifest) = setup_index().await;
        let commits_before = backend.commits();
        let retry = fast_retry(3);

        // StepControl::Commit with zero staged mutations rolls back instead of committing.
        let value = run_write_step(
            &backend,
            WriteControl::Background(None),
            &manifest,
            &retry,
            Operation::Delete,
            StaticStep(|| Ok(StepControl::Commit(42_u32))),
        )
        .await
        .expect("zero-mutation commit succeeds");
        assert_eq!(value, 42);
        assert_eq!(backend.commits(), commits_before);
        assert_eq!(backend.active_txns(), 0);

        // StepControl::Noop rolls back without committing.
        let noop = run_write_step(
            &backend,
            WriteControl::Background(None),
            &manifest,
            &retry,
            Operation::SplitFixup,
            StaticStep(|| Ok(StepControl::Noop("idle"))),
        )
        .await
        .expect("noop succeeds");
        assert_eq!(noop, "idle");
        assert_eq!(backend.commits(), commits_before);
        assert_eq!(backend.active_txns(), 0);

        // Foreground zero-mutation retry preserves CommitBoundary::Armed for the real commit.
        let manifest_for_fg = manifest.clone();
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_fg = Arc::clone(&attempts);
        let tree_key = TreeKey::encode(&[], &[]).expect("empty tree key");
        runtime
            .run_foreground(
                Operation::Insert,
                Some(manifest.logical_index_id()),
                OperationOptions::default(),
                move |mut ctx| async move {
                    let backend = ctx.backend();
                    // First call stages 0 mutations (simulating NoReadyMergeTarget) -> must NOT consume Armed boundary.
                    let skipped = run_write_step(
                        backend.as_ref(),
                        WriteControl::Foreground(&mut ctx),
                        &manifest_for_fg,
                        &retry,
                        Operation::Insert,
                        StaticStep(move || {
                            attempts_fg.fetch_add(1, Ordering::SeqCst);
                            Ok(StepControl::Commit(false))
                        }),
                    )
                    .await?;
                    assert!(!skipped);
                    assert!(matches!(
                        ctx.commit_boundary,
                        super::super::CommitBoundary::Armed(_)
                    ));
                    // Second call mutates and commits cleanly through the still-Armed boundary.
                    let committed = run_write_step(
                        backend.as_ref(),
                        WriteControl::Foreground(&mut ctx),
                        &manifest_for_fg,
                        &retry,
                        Operation::Insert,
                        CreateTreeStep {
                            tree_key: tree_key.clone(),
                            attempts: None,
                        },
                    )
                    .await?;
                    assert!(committed);
                    assert!(matches!(
                        ctx.commit_boundary,
                        super::super::CommitBoundary::Committed
                    ));
                    Ok(())
                },
            )
            .await
            .expect("foreground commit succeeds");
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        assert_eq!(backend.commits(), commits_before + 1);

        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn step_control_retry_shares_budget_and_honors_cancellation() {
        let (backend, runtime, manifest) = setup_index().await;
        let retry = fast_retry(3);
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_c = Arc::clone(&attempts);

        // Exhausting StepControl::Retry returns ContentionExhausted after exactly `attempts` tries.
        let err = run_write_step(
            &backend,
            WriteControl::Background(None),
            &manifest,
            &retry,
            Operation::MergeFixup,
            StaticStep(move || {
                attempts_c.fetch_add(1, Ordering::SeqCst);
                Ok(StepControl::<()>::Retry)
            }),
        )
        .await
        .expect_err("retry exhausts");
        assert_eq!(err.kind(), ErrorKind::ContentionExhausted);
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
        assert_eq!(backend.active_txns(), 0);

        // Cancellation interrupts long retry backoff promptly.
        let slow_retry = RetryPolicy::for_fixup(
            &RuntimeConfig::default()
                .with_attempts(4, 4)
                .and_then(|c| {
                    c.with_retry_backoff(Duration::from_secs(60), Duration::from_secs(60))
                })
                .expect("slow retry"),
        );
        let cancel = CancellationToken::new();
        let trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            trigger.cancel();
        });
        let err = tokio::time::timeout(
            Duration::from_secs(2),
            run_write_step(
                &backend,
                WriteControl::Background(Some(&cancel)),
                &manifest,
                &slow_retry,
                Operation::SplitFixup,
                StaticStep(|| Ok(StepControl::<()>::Retry)),
            ),
        )
        .await
        .expect("cancelled step exits promptly")
        .expect_err("cancelled");
        assert_eq!(err.kind(), ErrorKind::Cancelled);
        assert_eq!(backend.active_txns(), 0);

        // RetryableAbort on commit retries within the same shared budget and succeeds.
        backend.push_commit_fault(Fault::Abort);
        let commit_attempts = Arc::new(AtomicUsize::new(0));
        let commit_attempts_c = Arc::clone(&commit_attempts);
        let tree_key = TreeKey::encode(&[], &[]).expect("empty tree key");
        run_write_step(
            &backend,
            WriteControl::Background(None),
            &manifest,
            &retry,
            Operation::SplitFixup,
            CreateTreeStep {
                tree_key: tree_key.clone(),
                attempts: Some(commit_attempts_c),
            },
        )
        .await
        .expect("abort retries and commits");
        assert_eq!(commit_attempts.load(Ordering::SeqCst), 2);

        // Unknown commit outcome is never retried.
        backend.push_commit_fault(Fault::UnknownApplied);
        let err = run_write_step(
            &backend,
            WriteControl::Background(None),
            &manifest,
            &retry,
            Operation::SplitFixup,
            ReserveOneStep { tree_key },
        )
        .await
        .expect_err("unknown commit surfaces without retry");
        assert_eq!(err.kind(), ErrorKind::CommitOutcomeUnknown);

        runtime.shutdown().await.expect("shutdown");
    }
}
