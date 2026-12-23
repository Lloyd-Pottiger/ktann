//! Process-local foreground admission, maintenance scheduling, and orderly shutdown.
//!
//! # Ownership and admission
//!
//! `Runtime`, `Index`, and `BulkBuildJob` handles hold `Arc<RuntimeHandle>`,
//! retaining `RuntimeInner` (backend, configuration, `PartitionCache`,
//! optional `FixupMaintenance`, `KeyPool`, and
//! shutdown state). Maintenance workers hold `Arc<RuntimeInner>` through
//! `WorkerGuard`; dropping the final public `RuntimeHandle` initiates
//! shutdown, cancelling maintenance workers so they exit and release
//! `RuntimeInner`.
//!
//! Hot foreground admission packs the lifecycle phase and active-operation
//! count into one lock-free `AtomicUsize` (bounded running and waiting limits,
//! returning `ErrorKind::LimitExceeded` when saturated). Every foreground
//! operation (reads and mutations) executes inline on the caller's task,
//! borrowing `InlineAdmission` and lazily promoting to `Arc<OwnedAdmission>`
//! only if it offloads blocking CPU work. Explicit [`Runtime::shutdown`] stops
//! new admission, drains admitted operations (and any promoted blocking CPU
//! tasks), stops maintenance workers, and awaits the backend's native shutdown
//! hook.

use std::fmt;
use std::future::{Future, pending};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use tokio::runtime::{Handle, RuntimeFlavor};
use tokio::sync::{
    Notify, RwLock as AsyncRwLock, RwLockReadGuard as AsyncRwLockReadGuard, Semaphore,
    SemaphorePermit, TryAcquireError,
};
use tokio_util::sync::CancellationToken;
use tracing::Instrument as _;

use crate::api::{
    Error, ErrorKind, Index, IndexConfig, IndexName, LogicalIndexId, OperationOptions, Result,
    RuntimeConfig,
};
use crate::observe::labels::{Operation, OperationOutcome};
use crate::observe::{metrics, trace};
use crate::search::cache::PartitionCache;
use crate::storage::backend::{Backend, CommitCancellation, CommitStart, HardLimits};

use self::fixup::FixupMaintenance;

pub(crate) mod compute;

pub(crate) mod bulk;
pub(crate) mod fixup;
mod index_drops;
pub(crate) mod key_pool;
pub(crate) mod lifecycle;
pub(crate) mod reads;
pub(crate) mod search;
pub(crate) mod verify;
pub(crate) mod writes;

#[cfg(feature = "test-support")]
#[doc(hidden)]
pub use lifecycle::RetryPolicy;
#[cfg(not(feature = "test-support"))]
pub(crate) use lifecycle::RetryPolicy;

/// Owns one backend and its process-local foreground operation lifecycle.
///
/// Runtime, Index, and BulkBuildJob handles share admission capacity and shutdown
/// state. Dropping the last of these public handles begins the same non-blocking
/// cleanup as [`shutdown`](Self::shutdown);
/// callers that must know cleanup completed should call `shutdown` explicitly.
pub struct Runtime<B: Backend> {
    handle: Arc<RuntimeHandle<B>>,
    /// Deadline and cancellation applied to every operation on this handle.
    operation: OperationOptions,
}

impl<B: Backend> Runtime<B> {
    /// Reserves a new, hidden `Building` Logical Index idempotently for `(name, config)`.
    ///
    /// Repeating an identical `(name, config)` call recovers the existing `Building`
    /// reservation. A different configuration or an already-`Active` index returns
    /// [`ErrorKind::IndexAlreadyExists`]. This API launches no workers and performs no
    /// source I/O.
    pub async fn start_bulk_build(
        &self,
        name: &str,
        config: IndexConfig,
    ) -> Result<crate::api::BulkBuildJob<B>> {
        let control = self.operation.clone();
        let name = IndexName::new(name)?;
        config.validate()?;
        let request_name = name.clone();
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let created = self
            .run_foreground(Operation::StartBulkBuild, None, control, async |context| {
                lifecycle::reserve_index(
                    context,
                    request_name,
                    config,
                    crate::storage::values::IndexLifecycle::Building,
                    retry,
                )
                .await
            })
            .await?;
        Ok(crate::api::BulkBuildJob::new(
            Arc::clone(&self.handle),
            name,
            created.manifest,
        ))
    }

    /// Recovers a Bulk Build's persisted identity without reading source data.
    pub async fn open_bulk_build(&self, name: &str) -> Result<crate::api::BulkBuildJob<B>> {
        let options = self.operation.clone();
        let name = IndexName::new(name)?;
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let manifest = self
            .handle
            .inner
            .run_borrowed_read_inline(
                Operation::OpenBulkBuild,
                None,
                options,
                async |backend, opts| lifecycle::open_build(backend, opts, &name, retry).await,
            )
            .await?;
        Ok(crate::api::BulkBuildJob::new(
            Arc::clone(&self.handle),
            name,
            manifest,
        ))
    }

    /// Creates a Runtime on the current Tokio multi-thread runtime.
    ///
    /// Construction starts the configured maintenance workers immediately;
    /// [`RuntimeConfig::with_maintenance`] with zero workers disables
    /// background Structure Maintenance.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`] when the caller is not inside an
    /// active Tokio multi-thread runtime.
    pub fn new(backend: B, config: RuntimeConfig) -> Result<Self> {
        let executor = Handle::try_current()
            .map_err(|source| Error::with_source(ErrorKind::InvalidArgument, source))?;
        if executor.runtime_flavor() != RuntimeFlavor::MultiThread {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }

        let foreground_limit = config.foreground_operation_limit();
        let partition_cache = Arc::new(PartitionCache::new(config.partition_cache_bytes()));
        let maintenance_cancel = CancellationToken::new();
        let maintenance_enabled = config.maintenance_workers() > 0;
        let fixups = maintenance_enabled.then(|| {
            FixupMaintenance::new(
                config.fixup_queue_capacity(),
                config.background_hint_sweep(),
            )
        });
        let hard_limits = backend.hard_limits();
        let runtime = Self {
            handle: Arc::new(RuntimeHandle {
                inner: Arc::new(RuntimeInner {
                    executor,
                    hard_limits,
                    partition_cache,
                    foreground: Semaphore::new(foreground_limit),
                    foreground_waiting: Semaphore::new(foreground_limit),
                    fixups,
                    maintenance_cancel,
                    key_pool: Arc::new(key_pool::KeyPool::new()),
                    opened_names: index_drops::OpenedNames::default(),
                    activity: AtomicUsize::new(0),
                    backend: AsyncRwLock::new(Some(Arc::new(backend))),
                    terminal: Notify::new(),
                    config,
                }),
            }),
            operation: OperationOptions::default(),
        };
        runtime.handle.inner.start_maintenance();
        Ok(runtime)
    }

    /// Returns a handle whose every operation runs under `operation`
    /// (deadline and cancellation); the original handle is unchanged.
    ///
    /// Clones of the returned handle keep the same control. Handles that
    /// operations return, such as an `Index` from
    /// `open_index`, start with default control.
    #[must_use]
    pub fn with_operation(&self, operation: OperationOptions) -> Self {
        Self {
            operation,
            ..self.clone()
        }
    }

    /// Returns the validated process-local configuration.
    #[must_use]
    pub fn config(&self) -> &RuntimeConfig {
        &self.handle.inner.config
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn inner(&self) -> &Arc<RuntimeInner<B>> {
        &self.handle.inner
    }

    /// Bytes this Runtime caches for one Logical Index outside the `Record` tier.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn cached_index_bytes(&self, index: LogicalIndexId) -> u64 {
        self.handle.inner.partition_cache.index_bytes(index)
    }

    /// Creates one Logical Index and returns a cloneable Active handle.
    ///
    /// Create is idempotent for the same Index Name and identical immutable
    /// configuration: retrying after an unknown commit outcome recovers the
    /// current index from a fresh snapshot. A different configuration returns
    /// [`ErrorKind::IndexAlreadyExists`], and a Building same-name index
    /// returns [`ErrorKind::IndexBuilding`].
    pub async fn create_index(&self, name: &str, config: IndexConfig) -> Result<Index<B>> {
        let options = self.operation.clone();
        let name = IndexName::new(name)?;
        config.validate()?;
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let handle_name = name.clone();
        let created = self
            .run_foreground(Operation::CreateIndex, None, options, async |context| {
                lifecycle::reserve_index(
                    context,
                    name,
                    config,
                    crate::storage::values::IndexLifecycle::Active,
                    retry,
                )
                .await
            })
            .await?;
        Index::new_with_maintenance_scan(
            Arc::clone(&self.handle),
            handle_name,
            created.manifest,
            !created.freshly_created,
        )
    }

    /// Opens the current Active Logical Index for one Index Name.
    ///
    /// [`ErrorKind::IndexNotFound`] means no Index Name mapping exists.
    /// [`ErrorKind::IndexBuilding`] reports a persisted Building Manifest, and
    /// an unsupported or malformed Manifest fails closed before a handle is
    /// returned.
    pub async fn open_index(&self, name: &str) -> Result<Index<B>> {
        let options = self.operation.clone();
        let name = IndexName::new(name)?;
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let inner = &self.handle.inner;
        let before = inner.opened_names.get(&name);
        let manifest = inner
            .run_borrowed_read_inline(
                Operation::OpenIndex,
                None,
                options,
                async |backend, opts| lifecycle::open_index(backend, opts, &name, retry).await,
            )
            .await
            .inspect_err(|error| {
                if error.kind() == ErrorKind::IndexNotFound {
                    inner.name_unmapped(&name, before);
                }
            })?;
        Index::new_with_maintenance_scan(Arc::clone(&self.handle), name, manifest, true)
    }

    /// Drops one Logical Index idempotently.
    ///
    /// Atomically range-clears the index-owned key prefix and deletes the
    /// Index Name mapping in one transaction. Safe to retry after a commit of
    /// unknown outcome.
    pub async fn drop_index(&self, name: &str) -> Result<()> {
        let options = self.operation.clone();
        let name = IndexName::new(name)?;
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let inner = &self.handle.inner;
        let before = inner.opened_names.get(&name);
        let target = name.clone();
        let dropped_id = self
            .run_foreground(Operation::DropIndex, None, options, async |context| {
                lifecycle::drop_index_bound(context, target, retry, None, Operation::DropIndex)
                    .await
            })
            .await?;
        // Another Runtime may have dropped or rebuilt what this one had opened.
        inner.name_unmapped(&name, before);
        if dropped_id != before {
            inner.name_unmapped(&name, dropped_id);
        }
        Ok(())
    }

    /// Stops admission and waits for all admitted work to finish.
    ///
    /// Shutdown is idempotent. It atomically stops new foreground and
    /// maintenance admission, cancels queued Fixups that have not begun, waits
    /// for admitted foreground operations (and any offloaded blocking CPU
    /// tasks), then stops the maintenance workers and releases the backend.
    /// Operations admitted before shutdown retain their real results; only
    /// later admission returns [`ErrorKind::RuntimeClosed`]. A cancelled queued
    /// Fixup loses no durable state: every committed topology state remains
    /// searchable and a later relevant access rediscovers it.
    pub async fn shutdown(&self) -> Result<()> {
        self.handle.inner.begin_shutdown();
        loop {
            let terminal = self.handle.inner.terminal.notified();
            tokio::pin!(terminal);
            terminal.as_mut().enable();
            if self.handle.inner.phase() == Phase::Closed {
                return Ok(());
            }
            terminal.await;
        }
    }

    pub(crate) async fn run_foreground<T>(
        &self,
        operation: Operation,
        index: Option<LogicalIndexId>,
        options: OperationOptions,
        work: impl AsyncFnOnce(&mut OperationContext<B>) -> Result<T>,
    ) -> Result<T> {
        self.handle
            .inner
            .run_foreground(operation, index, options, work)
            .await
    }
}

impl<B: Backend> Clone for Runtime<B> {
    fn clone(&self) -> Self {
        Self {
            handle: Arc::clone(&self.handle),
            operation: self.operation.clone(),
        }
    }
}

impl<B: Backend> fmt::Debug for Runtime<B> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let fixups = self.handle.inner.fixup_stats();
        let bits = self.handle.inner.activity.load(Ordering::Acquire);
        formatter
            .debug_struct("Runtime")
            .field("phase", &phase_from_bits(bits))
            .field("active", &(bits & ACTIVITY_COUNT_MASK))
            .field(
                "foreground_limit",
                &self.handle.inner.config.foreground_operation_limit(),
            )
            .field("fixups", &fixups)
            .finish()
    }
}

/// Shared public ownership; internal work holds only `RuntimeInner`.
/// Releasing the final public owner initiates non-blocking shutdown.
pub(crate) struct RuntimeHandle<B: Backend> {
    pub(crate) inner: Arc<RuntimeInner<B>>,
}

impl<B: Backend> Drop for RuntimeHandle<B> {
    fn drop(&mut self) {
        self.inner.begin_shutdown();
    }
}

/// Type-erased shared foreground admission guard kept alive by offloaded CPU work.
type AdmissionToken = Arc<dyn std::any::Any + Send + Sync>;

/// Typed shared foreground admission handle retained by background CPU tasks.
pub(crate) struct CpuAdmission<B: Backend>(
    Option<AdmissionToken>,
    std::marker::PhantomData<fn() -> B>,
);

impl<B: Backend> Clone for CpuAdmission<B> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), std::marker::PhantomData)
    }
}

impl<B: Backend> CpuAdmission<B> {
    /// Runs synchronous CPU or blocking disk work off Tokio while retaining
    /// foreground admission and cancelling inner loops if the owning future drops.
    pub(crate) async fn run<T: Send + 'static>(
        &self,
        options: &OperationOptions,
        work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        check_control(options)?;
        compute::controlled_compute(options.clone(), self.clone(), work).await
    }
}

/// Shared pre-commit cancellation gate between [`run_with_commit_gate`] and
/// [`OperationContext::commit`].
///
/// Each commit attempt arms a fresh `(CommitCancellation, CommitStart)` pair.
/// [`ErrorKind::RetryableAbort`] and [`ErrorKind::CommitOutcomeUnknown`] reset
/// the gate to `Idle` so retries and recovery keep full `tokio::select!` and
/// `CommitStart` enforcement. `Ok` and fatal errors latch the gate permanently.
struct CommitGate {
    state: std::sync::Mutex<CommitGateInner>,
}

struct CommitGateInner {
    phase: CommitGatePhase,
    /// Non-zero while an active local cleanup scope (such as Bulk Build's
    /// `ScratchDir`) requires unwinding through its cleanup handler instead of
    /// being dropped directly by `tokio::select!`.
    defer_drop: usize,
}

enum CommitGatePhase {
    Idle,
    InFlight(CommitCancellation),
    Latched,
    Cancelled,
}

impl CommitGate {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(CommitGateInner {
                phase: CommitGatePhase::Idle,
                defer_drop: 0,
            }),
        }
    }

    fn begin_attempt(&self) -> Option<CommitStart> {
        let mut guard = lock_mutex(&self.state);
        match guard.phase {
            CommitGatePhase::Idle => {
                let (cancel, start) = CommitCancellation::pair();
                guard.phase = CommitGatePhase::InFlight(cancel);
                Some(start)
            }
            CommitGatePhase::Cancelled => None,
            CommitGatePhase::Latched => Some(CommitStart::uncontrolled()),
            CommitGatePhase::InFlight(_) => {
                debug_assert!(false, "commit requires exclusive &mut OperationContext");
                Some(CommitStart::uncontrolled())
            }
        }
    }

    fn try_cancel(&self) -> bool {
        let mut guard = lock_mutex(&self.state);
        if guard.defer_drop > 0 {
            return false;
        }
        match &guard.phase {
            CommitGatePhase::Idle => {
                guard.phase = CommitGatePhase::Cancelled;
                true
            }
            CommitGatePhase::InFlight(cancel) => {
                if cancel.cancel() {
                    guard.phase = CommitGatePhase::Cancelled;
                    true
                } else {
                    false
                }
            }
            CommitGatePhase::Latched => false,
            CommitGatePhase::Cancelled => true,
        }
    }

    fn rearm(&self) {
        let mut guard = lock_mutex(&self.state);
        if matches!(guard.phase, CommitGatePhase::InFlight(_)) {
            guard.phase = CommitGatePhase::Idle;
        }
    }

    fn latch(&self) {
        let mut guard = lock_mutex(&self.state);
        if !matches!(guard.phase, CommitGatePhase::Cancelled) {
            guard.phase = CommitGatePhase::Latched;
        }
    }

    fn inc_defer_drop(&self) {
        let mut guard = lock_mutex(&self.state);
        guard.defer_drop = guard.defer_drop.saturating_add(1);
    }

    fn dec_defer_drop(&self) {
        let mut guard = lock_mutex(&self.state);
        guard.defer_drop = guard.defer_drop.saturating_sub(1);
    }
}

/// RAII guard returned by [`OperationContext::defer_cancellation_drop`] that
/// prevents an outer `run_foreground` `tokio::select!` from dropping an
/// operation before its synchronous cleanup handler finishes.
pub(crate) struct CancellationDropGuard {
    gate: Option<Arc<CommitGate>>,
}

impl Drop for CancellationDropGuard {
    fn drop(&mut self) {
        if let Some(gate) = self.gate.take() {
            gate.dec_defer_drop();
        }
    }
}

/// Fail-closed drop guard for an in-flight [`OperationContext::commit`] future:
/// if dropped before returning without cancellation winning, latches the gate.
struct InFlightCommitGuard {
    gate: Option<Arc<CommitGate>>,
}

impl Drop for InFlightCommitGuard {
    fn drop(&mut self) {
        if let Some(gate) = self.gate.take() {
            gate.latch();
        }
    }
}

/// Commit-cancellation boundary attached to one [`OperationContext`].
///
/// Read-only operations fail closed if [`OperationContext::commit`] is ever
/// invoked. Mutating operations arm a re-armable [`CommitGate`] when a
/// cancellation token or deadline is configured (`None` otherwise).
enum CommitBoundary {
    ReadOnly,
    /// Every commit so far definitely failed.
    Armed(Option<Arc<CommitGate>>),
    /// A commit has an unknown outcome that no later commit has settled. The
    /// gate stays armed so interruption ends recovery promptly, and
    /// [`OperationContext::report`] keeps the unknown outcome visible.
    Unknown(Option<Arc<CommitGate>>),
    Committed,
}

/// Whether an error states a persisted fact that recovery found, rather than
/// why recovery stopped. Only such a fact may replace an unknown commit outcome.
fn is_recovered_fact(kind: ErrorKind) -> bool {
    matches!(
        kind,
        ErrorKind::IndexAlreadyExists
            | ErrorKind::IndexBuilding
            | ErrorKind::IndexNotFound
            | ErrorKind::BulkBuildSuperseded
            | ErrorKind::InvalidArgument
            | ErrorKind::UnsupportedFormat
            | ErrorKind::Corruption
    )
}

pub(crate) struct OperationContext<B: Backend> {
    runtime: Arc<RuntimeInner<B>>,
    backend: Arc<B>,
    pub(crate) options: OperationOptions,
    commit_boundary: CommitBoundary,
    /// Stack-resident lazy slot that promotes [`InlineAdmission`] into an
    /// `Arc<OwnedAdmission>` only when blocking CPU offload actually occurs;
    /// the runner's [`InlineOperationGuard`] retains admission for the full
    /// future lifetime.
    admission: OnceLock<AdmissionToken>,
}

impl<B: Backend> OperationContext<B> {
    pub(crate) fn backend(&self) -> Arc<B> {
        Arc::clone(&self.backend)
    }

    /// Borrows the backend without cloning its `Arc`.
    pub(crate) fn backend_ref(&self) -> &B {
        self.backend.as_ref()
    }

    /// Returns a shared handle to this Runtime's snapshot-validated Partition Cache.
    pub(crate) fn partition_cache(&self) -> Arc<PartitionCache> {
        self.runtime.partition_cache()
    }

    /// Borrows the Runtime's Partition Cache without cloning its `Arc`.
    pub(crate) fn partition_cache_ref(&self) -> &PartitionCache {
        self.runtime.partition_cache.as_ref()
    }

    /// Shares the Runtime's process-local `TreeId` / `PartitionKey` reservation pool.
    pub(crate) fn key_pool_arc(&self) -> Arc<key_pool::KeyPool> {
        Arc::clone(&self.runtime.key_pool)
    }

    /// Returns the configured per-level beam for foreground write routing.
    pub(crate) fn write_beam_size(&self) -> u32 {
        self.runtime.config.write_beam_size()
    }

    /// Returns the configured working-memory ceiling for routing work.
    pub(crate) fn routing_working_bytes(&self) -> usize {
        self.runtime.config.routing_working_bytes()
    }

    pub(crate) fn checkpoint(&self) -> Result<()> {
        check_control(&self.options)
    }

    /// Returns a shared foreground admission token, lazily promoting the
    /// stack-resident [`InlineAdmission`] on first blocking offload.
    fn admission_token(&self) -> Option<AdmissionToken> {
        let token = self
            .admission
            .get_or_init(|| self.runtime.promote_slot_admission());
        Some(Arc::clone(token))
    }

    /// Takes any promoted admission token recorded in the lazy slot, returning
    /// `None` on warm inline operations that never offloaded.
    fn take_promoted_slot(&mut self) -> Option<AdmissionToken> {
        self.admission.take()
    }

    /// Returns a typed shared-admission handle for parallel worker tasks that outlive an async poll.
    pub(crate) fn cpu_admission(&self) -> CpuAdmission<B> {
        CpuAdmission(self.admission_token(), std::marker::PhantomData)
    }

    /// Runs synchronous CPU or native file work off Tokio while retaining foreground admission
    /// and cancelling inner loops if the owning async future drops.
    pub(crate) async fn compute<T: Send + 'static>(
        &self,
        work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.checkpoint()?;
        self.cpu_admission().run(&self.options, work).await
    }

    /// Runs synchronous cleanup work off Tokio while retaining foreground
    /// admission, without failing on caller cancellation or deadline expiry.
    pub(crate) async fn cleanup_blocking<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let admission = self.cpu_admission();
        tokio::task::spawn_blocking(move || {
            let _keep_alive = admission;
            work()
        })
        .await
        .map_err(|error| Error::with_source(ErrorKind::Other, error))?
    }

    /// Defers outer `run_foreground` future-drop on cancellation/deadline while
    /// the returned guard is held so local synchronous cleanup (such as Bulk
    /// Build `ScratchDir` removal) always executes before returning.
    pub(crate) fn defer_cancellation_drop(&self) -> CancellationDropGuard {
        let gate = match &self.commit_boundary {
            CommitBoundary::Armed(Some(gate)) | CommitBoundary::Unknown(Some(gate)) => {
                gate.inc_defer_drop();
                Some(Arc::clone(gate))
            }
            CommitBoundary::Armed(None)
            | CommitBoundary::Unknown(None)
            | CommitBoundary::Committed
            | CommitBoundary::ReadOnly => None,
        };
        CancellationDropGuard { gate }
    }

    /// Runs one inner commit step under `self.options` cancellation/deadline
    /// with a fresh re-armable [`CommitGate`], restoring the previous boundary
    /// when the step completes. A step that ends with an unknown outcome leaves
    /// the enclosing operation's outcome unknown too.
    pub(crate) async fn run_commit_step<T>(
        &mut self,
        work: impl AsyncFnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let prev = std::mem::replace(&mut self.commit_boundary, CommitBoundary::Armed(None));
        let result = run_with_commit_gate(self, work).await;
        self.commit_boundary = prev;
        if matches!(&result, Err(error) if error.kind() == ErrorKind::CommitOutcomeUnknown) {
            self.mark_unknown();
        }
        result
    }

    /// Records that a started commit has an unknown outcome.
    fn mark_unknown(&mut self) {
        if let CommitBoundary::Armed(gate) = &mut self.commit_boundary {
            self.commit_boundary = CommitBoundary::Unknown(gate.take());
        }
    }

    /// Returns the operation's result once its work has ended.
    ///
    /// After a commit of unknown outcome, that is the resolved result or
    /// [`ErrorKind::CommitOutcomeUnknown`]: whatever stopped the recovery
    /// (interruption, exhausted retries, or a backend failure) says nothing
    /// about the commit and becomes the diagnostic source.
    fn report<T>(&self, result: Result<T>) -> Result<T> {
        result.map_err(|error| {
            if matches!(self.commit_boundary, CommitBoundary::Unknown(_))
                && error.kind() != ErrorKind::CommitOutcomeUnknown
                && !is_recovered_fact(error.kind())
            {
                Error::with_source(ErrorKind::CommitOutcomeUnknown, error)
            } else {
                error
            }
        })
    }

    /// Starts one commit attempt at the Runtime's cancellation boundary.
    ///
    /// Each attempt claims a fresh [`CommitStart`] when controlled.
    /// [`ErrorKind::RetryableAbort`] (nothing committed) and
    /// [`ErrorKind::CommitOutcomeUnknown`] re-arm the boundary so retries and
    /// recovery retain `tokio::select!` and `CommitStart` cancellation/deadline
    /// enforcement. `Ok` and fatal errors latch it. An unknown outcome stays
    /// recorded until a later attempt commits: a later abort or fatal error
    /// does not make the earlier attempt definite. Read-only contexts fail
    /// closed.
    pub(crate) async fn commit<T, F, Fut>(&mut self, commit: F) -> Result<T>
    where
        F: FnOnce(CommitStart) -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        self.checkpoint()?;
        let (start, gate) = match &self.commit_boundary {
            CommitBoundary::ReadOnly => return Err(Error::new(ErrorKind::Other)),
            CommitBoundary::Committed
            | CommitBoundary::Armed(None)
            | CommitBoundary::Unknown(None) => (CommitStart::uncontrolled(), None),
            CommitBoundary::Armed(Some(gate)) | CommitBoundary::Unknown(Some(gate)) => {
                let Some(start) = gate.begin_attempt() else {
                    return Err(control_error_or_cancelled(&self.options));
                };
                (start, Some(Arc::clone(gate)))
            }
        };
        let mut in_flight = InFlightCommitGuard { gate };
        let result = commit(start).await;
        let gate = in_flight.gate.take();

        let outcome = result.as_ref().map(|_| ()).map_err(Error::kind);
        if let Some(gate) = gate {
            match outcome {
                Err(ErrorKind::RetryableAbort | ErrorKind::CommitOutcomeUnknown) => gate.rearm(),
                _ => gate.latch(),
            }
        }
        match outcome {
            Ok(()) => self.commit_boundary = CommitBoundary::Committed,
            Err(ErrorKind::CommitOutcomeUnknown) => self.mark_unknown(),
            Err(_) => {}
        }
        result
    }
}

/// Observes one inline foreground operation on both normal completion and
/// caller-initiated future drop. When `context` is `Some`, drops
/// [`OperationContext`] (releasing `Arc<B>`) strictly before releasing or
/// transferring foreground admission via `InlineAdmission::finish_with_promoted`.
struct InlineOperationGuard<'a, B: Backend> {
    context: Option<OperationContext<B>>,
    admission: Option<InlineAdmission<'a, B>>,
    operation: Operation,
    started: Instant,
}

impl<'a, B: Backend> InlineOperationGuard<'a, B> {
    fn new(
        operation: Operation,
        started: Instant,
        context: Option<OperationContext<B>>,
        admission: InlineAdmission<'a, B>,
    ) -> Self {
        Self {
            context,
            admission: Some(admission),
            operation,
            started,
        }
    }

    fn release(&mut self) -> bool {
        let promoted = self
            .context
            .as_mut()
            .and_then(OperationContext::take_promoted_slot);
        self.context = None;
        match self.admission.take() {
            Some(admission) => {
                admission.finish_with_promoted(promoted);
                true
            }
            None => false,
        }
    }

    fn finish<T>(mut self, result: &Result<T>) {
        self.release();
        observe_result(self.operation, result, self.started);
    }
}

impl<B: Backend> Drop for InlineOperationGuard<'_, B> {
    fn drop(&mut self) {
        if self.release() {
            observe_dropped_operation(self.operation, self.started);
        }
    }
}

/// Reports one foreground operation's outcome and, for failures, the
/// levelled completion event (design `runtime-operations.md` §5).
fn observe_operation(
    operation: Operation,
    outcome: OperationOutcome,
    error: Option<&Error>,
    started: Instant,
) {
    metrics::operation_finished(operation, outcome, started.elapsed());
    if let Some(error) = error {
        trace::operation_failed(operation, error);
    }
}

fn observe_error(operation: Operation, error: &Error, started: Instant) {
    observe_operation(
        operation,
        OperationOutcome::Error(error.kind()),
        Some(error),
        started,
    );
}

fn observe_dropped_operation(operation: Operation, started: Instant) {
    let kind = if std::thread::panicking() {
        ErrorKind::Other
    } else {
        ErrorKind::Cancelled
    };
    observe_error(operation, &Error::new(kind), started);
}

fn observe_result<T>(operation: Operation, result: &Result<T>, started: Instant) {
    observe_operation(
        operation,
        OperationOutcome::from_result(result),
        result.as_ref().err(),
        started,
    );
}

/// Lifecycle bits packed into the top 3 bits of [`RuntimeInner::activity`].
/// Transitions are strictly monotonic:
/// `Accepting (0) -> Closing -> Releasing -> Closed`.
const PHASE_CLOSING: usize = 1 << (usize::BITS - 1);
const PHASE_RELEASING: usize = 1 << (usize::BITS - 2);
const PHASE_CLOSED: usize = 1 << (usize::BITS - 3);
const ACTIVITY_PHASE_MASK: usize = PHASE_CLOSING | PHASE_RELEASING | PHASE_CLOSED;
const ACTIVITY_COUNT_MASK: usize = !ACTIVITY_PHASE_MASK;

const fn phase_from_bits(bits: usize) -> Phase {
    if bits & PHASE_CLOSED != 0 {
        Phase::Closed
    } else if bits & PHASE_RELEASING != 0 {
        Phase::Releasing
    } else if bits & PHASE_CLOSING != 0 {
        Phase::Closing
    } else {
        Phase::Accepting
    }
}

pub(crate) struct RuntimeInner<B: Backend> {
    executor: Handle,
    config: RuntimeConfig,
    /// Stable storage-engine key/value ceilings cached at construction so pure
    /// descriptors such as [`BuildSpec`](crate::bulk::BuildSpec) stay synchronous
    /// and available even after [`Runtime::shutdown`].
    hard_limits: HardLimits,
    partition_cache: Arc<PartitionCache>,
    foreground: Semaphore,
    foreground_waiting: Semaphore,
    /// Present only when `maintenance_workers > 0`; `None` on read-only runtimes.
    fixups: Option<FixupMaintenance>,
    maintenance_cancel: CancellationToken,
    /// ADR 0013 process-local index-wide `TreeId` / `PartitionKey` reservation pool.
    key_pool: Arc<key_pool::KeyPool>,
    /// What recently opened Index Names resolved to, to notice remote drops.
    opened_names: index_drops::OpenedNames,
    /// Lock-free active operation/worker count packed with monotonic lifecycle
    /// phase bits (`PHASE_CLOSING`, `PHASE_RELEASING`, `PHASE_CLOSED`).
    activity: AtomicUsize,
    /// Shared backend handle borrowed via lock-free-path `try_read()` while
    /// `activity > 0` and taken once after shutdown drains `activity` to zero.
    backend: AsyncRwLock<Option<Arc<B>>>,
    terminal: Notify,
}

impl<B: Backend> RuntimeInner<B> {
    /// Returns the backend's stable hard key/value size ceilings.
    pub(crate) const fn hard_limits(&self) -> HardLimits {
        self.hard_limits
    }

    /// Reserves never-reused Partition Keys for a split (`3` for a root split,
    /// `2` for a non-root split) from this Runtime's index-wide pool (ADR 0013).
    ///
    /// Callers must hold an active Runtime activity slot (such as a maintenance
    /// worker's `WorkerGuard` or an admitted foreground operation) so shutdown
    /// cannot release the backend while a refill transaction is in flight.
    pub(crate) async fn reserve_split_keys(
        &self,
        manifest: &crate::storage::values::IndexManifest,
        is_root: bool,
    ) -> Result<crate::storage::topology::ReservedSplitKeys> {
        let Some(backend) = self.accepting_backend() else {
            return Err(Error::new(ErrorKind::RuntimeClosed));
        };
        let retry = lifecycle::RetryPolicy::for_fixup(&self.config);
        self.key_pool
            .reserve_split_keys(
                backend.as_ref(),
                manifest,
                is_root,
                &retry,
                Some(&self.maintenance_cancel),
            )
            .await
    }

    /// Updates the advisory `(TreeId, root)` hint for `(index, tree_key)`.
    pub(crate) fn note_tree_root(
        &self,
        index: LogicalIndexId,
        tree_key: &crate::storage::keys::TreeKey,
        tree_id: crate::api::TreeId,
        root: crate::api::PartitionKey,
    ) {
        self.partition_cache
            .note_root(index, tree_key, tree_id, root);
    }

    /// Builds the maintenance step context of this Runtime: its split key
    /// pool, shared Partition Cache, and shutdown cancellation.
    pub(crate) fn step_context<'a>(
        &'a self,
        retry: &'a RetryPolicy,
    ) -> crate::maintenance::fixup::StepContext<'a, B> {
        crate::maintenance::fixup::StepContext {
            retry,
            runtime: Some(self),
        }
    }

    /// Borrows the Runtime's Partition Cache without cloning its `Arc`.
    pub(crate) fn partition_cache_ref(&self) -> &PartitionCache {
        &self.partition_cache
    }

    /// Borrows the token cancelled when maintenance shuts down.
    pub(crate) fn maintenance_cancel(&self) -> &CancellationToken {
        &self.maintenance_cancel
    }

    /// Executes a read-only foreground operation (`Search`, `Verify`) inline on
    /// the caller's task with a stack-owned [`OperationContext`] whose
    /// `LazySlot` promotes blocking-CPU admission only if offload occurs.
    pub(crate) async fn run_context_read_inline<T>(
        self: &Arc<Self>,
        operation: Operation,
        index: Option<LogicalIndexId>,
        options: OperationOptions,
        work: impl AsyncFnOnce(&OperationContext<B>) -> Result<T>,
    ) -> Result<T> {
        let started = Instant::now();
        let (admission, backend) = match self.admit(operation, &options).await {
            Ok(admitted) => admitted,
            Err(error) => {
                observe_error(operation, &error, started);
                return Err(error);
            }
        };
        let span = trace::operation_span(operation, index);
        async move {
            let context = self.build_context(backend, options, CommitBoundary::ReadOnly);
            let guard = InlineOperationGuard::new(operation, started, Some(context), admission);
            let ctx = guard.context.as_ref().expect("guard owns context");
            let result = run_with_control(&ctx.options, work(ctx)).await;
            guard.finish(&result);
            result
        }
        .instrument(span)
        .await
    }

    /// Executes a non-offloading read-only foreground operation (`Get`,
    /// `BatchGet`, `OpenIndex`, `OpenBulkBuild`, `BulkBuildStatus`) inline on
    /// the caller's task, borrowing `&B` without cloning `Arc<RuntimeInner>`,
    /// `Arc<B>`, or `Arc<IndexManifest>`.
    pub(crate) async fn run_borrowed_read_inline<T>(
        self: &Arc<Self>,
        operation: Operation,
        index: Option<LogicalIndexId>,
        options: OperationOptions,
        work: impl AsyncFnOnce(&B, &OperationOptions) -> Result<T>,
    ) -> Result<T> {
        let started = Instant::now();
        let (admission, backend) = match self.admit_borrowed(operation, &options).await {
            Ok(admitted) => admitted,
            Err(error) => {
                observe_error(operation, &error, started);
                return Err(error);
            }
        };
        let span = trace::operation_span(operation, index);
        async move {
            // Declared before `backend` so LIFO drop always releases the
            // backend read guard before `InlineAdmission::drop` decrements `activity`.
            let guard = InlineOperationGuard::new(operation, started, None, admission);
            let backend = backend;
            let result = run_with_control(&options, work(&*backend, &options)).await;
            drop(backend);
            guard.finish(&result);
            result
        }
        .instrument(span)
        .await
    }

    /// Admits one mutating foreground operation and runs it inline on the
    /// caller's task without spawning a background task.
    ///
    /// When `options` specifies a cancellation token or deadline, arms a
    /// [`CommitCancellation`] boundary inline via `tokio::select!` so pre-commit
    /// cancellation/deadline drops the uncommitted operation while an
    /// already-started irreversible commit completes and returns its true
    /// outcome. When neither is configured, avoids all cancellation-pair
    /// allocations. Dropping the caller's future drops the operation inline and
    /// releases foreground admission (unless blocking CPU offload promoted the
    /// lazy slot).
    pub(crate) async fn run_foreground<T>(
        self: &Arc<Self>,
        operation: Operation,
        index: Option<LogicalIndexId>,
        options: OperationOptions,
        work: impl AsyncFnOnce(&mut OperationContext<B>) -> Result<T>,
    ) -> Result<T> {
        let started = Instant::now();
        let (admission, backend) = match self.admit(operation, &options).await {
            Ok(admitted) => admitted,
            Err(error) => {
                observe_error(operation, &error, started);
                return Err(error);
            }
        };
        let span = trace::operation_span(operation, index);
        async move {
            let context = self.build_context(backend, options, CommitBoundary::Armed(None));
            let mut guard = InlineOperationGuard::new(operation, started, Some(context), admission);
            let ctx = guard.context.as_mut().expect("guard owns context");
            let result = run_with_commit_gate(ctx, work).await;
            guard.finish(&result);
            result
        }
        .instrument(span)
        .await
    }

    /// Lazily allocates one shared `Arc<OwnedAdmission<B>>` for a stack-owned
    /// inline operation when it first offloads blocking CPU work.
    fn promote_slot_admission(self: &Arc<Self>) -> AdmissionToken {
        Arc::new(OwnedAdmission {
            inner: Arc::clone(self),
        })
    }

    fn build_context(
        self: &Arc<Self>,
        backend: Arc<B>,
        options: OperationOptions,
        commit_boundary: CommitBoundary,
    ) -> OperationContext<B> {
        OperationContext {
            runtime: Arc::clone(self),
            backend,
            options,
            commit_boundary,
            admission: OnceLock::new(),
        }
    }

    async fn admit_inline<'a>(
        self: &'a Arc<Self>,
        operation: Operation,
        options: &OperationOptions,
    ) -> Result<InlineAdmission<'a, B>> {
        check_control(options)?;
        let permit = match self.foreground.try_acquire() {
            Ok(permit) => permit,
            Err(TryAcquireError::Closed) => {
                check_control(options)?;
                return Err(Error::new(ErrorKind::RuntimeClosed));
            }
            Err(TryAcquireError::NoPermits) => {
                let _waiting = match self.foreground_waiting.try_acquire() {
                    Ok(waiting) => waiting,
                    Err(TryAcquireError::NoPermits) => {
                        check_control(options)?;
                        if !self.is_accepting() {
                            return Err(Error::new(ErrorKind::RuntimeClosed));
                        }
                        metrics::foreground_admission_rejected(operation);
                        return Err(Error::new(ErrorKind::LimitExceeded));
                    }
                    Err(TryAcquireError::Closed) => {
                        check_control(options)?;
                        return Err(Error::new(ErrorKind::RuntimeClosed));
                    }
                };
                let acquired = tokio::select! {
                    permit = self.foreground.acquire() => permit
                        .map_err(|_closed| Error::new(ErrorKind::RuntimeClosed)),
                    () = wait_for_cancellation(options.cancellation()) => Err(Error::new(ErrorKind::Cancelled)),
                    () = wait_for_deadline(options.deadline()) => Err(Error::new(ErrorKind::DeadlineExceeded)),
                };
                match acquired {
                    Ok(permit) => permit,
                    Err(error) => {
                        check_control(options)?;
                        if !self.is_accepting() {
                            return Err(Error::new(ErrorKind::RuntimeClosed));
                        }
                        return Err(error);
                    }
                }
            }
        };

        // Lock-free activity admission: CAS-increment only while Accepting.
        let mut cur = self.activity.load(Ordering::Acquire);
        loop {
            if cur & PHASE_CLOSING != 0 {
                check_control(options)?;
                return Err(Error::new(ErrorKind::RuntimeClosed));
            }
            let next = cur
                .checked_add(1)
                .filter(|&v| v & ACTIVITY_PHASE_MASK == 0)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            match self.activity.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
        // Construct InlineAdmission immediately so any early return below
        // drops the permit and decrements `activity` cleanly.
        let admission = InlineAdmission {
            inner: self,
            permit: Some(permit),
        };
        check_control(options)?;
        Ok(admission)
    }

    async fn admit_borrowed<'a>(
        self: &'a Arc<Self>,
        operation: Operation,
        options: &OperationOptions,
    ) -> Result<(InlineAdmission<'a, B>, AsyncRwLockReadGuard<'a, B>)> {
        let admission = self.admit_inline(operation, options).await?;
        // `start_release` only acquires the write lock after `PHASE_CLOSING`
        // and `activity == 0`, so `try_read` never contends with a writer here.
        let guard = self
            .backend
            .try_read()
            .map_err(|_| Error::new(ErrorKind::RuntimeClosed))?;
        let backend = AsyncRwLockReadGuard::try_map(guard, |opt| opt.as_deref())
            .map_err(|_| Error::new(ErrorKind::RuntimeClosed))?;
        Ok((admission, backend))
    }

    pub(crate) async fn admit<'a>(
        self: &'a Arc<Self>,
        operation: Operation,
        options: &OperationOptions,
    ) -> Result<(InlineAdmission<'a, B>, Arc<B>)> {
        let admission = self.admit_inline(operation, options).await?;
        let backend = self
            .backend
            .try_read()
            .ok()
            .and_then(|guard| guard.as_ref().map(Arc::clone))
            .ok_or_else(|| Error::new(ErrorKind::RuntimeClosed))?;
        Ok((admission, backend))
    }

    fn begin_shutdown(self: &Arc<Self>) {
        // Total modification order on `activity` against `finish_activity`'s
        // `fetch_sub` guarantees that either this `fetch_or` (observing 0) or
        // the final `finish_activity` (observing `PHASE_CLOSING | 1`) starts
        // backend release exactly once.
        let prev = self.activity.fetch_or(PHASE_CLOSING, Ordering::AcqRel);
        if prev & PHASE_CLOSING != 0 {
            return;
        }
        // Stop maintenance admission with the same transition that stops
        // foreground admission; queued Fixups that have not begun are
        // cancelled and their durable states stay searchable.
        self.stop_maintenance();
        self.foreground.close();
        if prev == 0 {
            self.start_release();
        }
    }

    /// Registers one maintenance worker's lifetime during Runtime startup.
    pub(super) fn begin_worker_activity(&self) {
        debug_assert!(self.is_accepting());
        self.activity.fetch_add(1, Ordering::AcqRel);
    }

    /// Returns the shared backend while the Runtime is still accepting work.
    pub(super) fn accepting_backend(&self) -> Option<Arc<B>> {
        if !self.is_accepting() {
            return None;
        }
        self.backend
            .try_read()
            .ok()
            .and_then(|guard| guard.as_ref().map(Arc::clone))
    }

    /// Accounts one finished activity — a foreground operation or a stopping
    /// maintenance worker — starting backend release once shutdown drained all.
    fn finish_activity(self: &Arc<Self>) {
        let prev = self.activity.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev & ACTIVITY_COUNT_MASK > 0);
        if prev == (PHASE_CLOSING | 1) {
            self.start_release();
        }
    }

    fn start_release(self: &Arc<Self>) {
        let prev = self.activity.fetch_or(PHASE_RELEASING, Ordering::AcqRel);
        debug_assert_eq!(prev, PHASE_CLOSING);
        let backend = self
            .backend
            .try_write()
            .ok()
            .and_then(|mut guard| guard.take());
        let inner = Arc::clone(self);
        let executor = self.executor.clone();
        drop(self.executor.spawn(async move {
            let backend = match backend {
                Some(backend) => Some(backend),
                None => inner.backend.write().await.take(),
            };
            if let Some(backend) = backend {
                backend.shutdown().await;
                let _ = executor.spawn_blocking(move || drop(backend)).await;
            }
            inner.activity.fetch_or(PHASE_CLOSED, Ordering::Release);
            inner.terminal.notify_waiters();
        }));
    }

    fn phase(&self) -> Phase {
        phase_from_bits(self.activity.load(Ordering::Acquire))
    }

    /// Returns whether the Runtime still admits new foreground work.
    pub(crate) fn is_accepting(&self) -> bool {
        self.activity.load(Ordering::Acquire) & PHASE_CLOSING == 0
    }

    /// Returns the validated process-local configuration.
    pub(crate) fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    /// Returns a shared handle to this Runtime's snapshot-validated
    /// Partition Cache.
    pub(crate) fn partition_cache(&self) -> Arc<PartitionCache> {
        Arc::clone(&self.partition_cache)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    Accepting,
    Closing,
    Releasing,
    Closed,
}

/// Zero-allocation foreground admission guard for inline operations.
///
/// Releases its borrowed semaphore permit before decrementing `activity`.
/// Transfers both permit and activity ownership to [`OwnedAdmission`] lazily
/// via a stack-owned `OnceLock` slot (`finish_with_promoted`) only when
/// blocking CPU offload occurs.
pub(crate) struct InlineAdmission<'a, B: Backend> {
    inner: &'a Arc<RuntimeInner<B>>,
    permit: Option<SemaphorePermit<'a>>,
}

impl<B: Backend> InlineAdmission<'_, B> {
    /// Completes a stack-owned inline admission: forgets the permit if a
    /// blocking offload promoted it (transferring release to `OwnedAdmission`),
    /// or releases permit and activity directly on the warm inline path.
    fn finish_with_promoted(mut self, promoted: Option<AdmissionToken>) {
        let Some(permit) = self.permit.take() else {
            return;
        };
        if let Some(token) = promoted {
            permit.forget();
            drop(token);
        } else {
            drop(permit);
            self.inner.finish_activity();
        }
    }
}

impl<B: Backend> Drop for InlineAdmission<'_, B> {
    fn drop(&mut self) {
        if let Some(permit) = self.permit.take() {
            drop(permit);
            self.inner.finish_activity();
        }
    }
}

/// Runs `work` under `ctx`'s cancellation and deadline and reports its result
/// at the commit boundary.
async fn run_with_commit_gate<T, B: Backend>(
    ctx: &mut OperationContext<B>,
    work: impl AsyncFnOnce(&mut OperationContext<B>) -> Result<T>,
) -> Result<T> {
    ctx.checkpoint()?;
    let result = run_until_interrupted(ctx, work).await;
    ctx.report(result)
}

/// Runs `work` until it completes or, outside a started commit, until
/// cancellation or the deadline drops it.
async fn run_until_interrupted<T, B: Backend>(
    ctx: &mut OperationContext<B>,
    work: impl AsyncFnOnce(&mut OperationContext<B>) -> Result<T>,
) -> Result<T> {
    let cancellation = ctx.options.cancellation().cloned();
    let deadline = ctx.options.deadline();
    if cancellation.is_none() && deadline.is_none() {
        return work(ctx).await;
    }
    let gate = Arc::new(CommitGate::new());
    ctx.commit_boundary = CommitBoundary::Armed(Some(Arc::clone(&gate)));
    let work_fut = work(ctx);
    tokio::pin!(work_fut);
    tokio::select! {
        biased;
        () = wait_for_cancellation(cancellation.as_ref()) => {
            if gate.try_cancel() {
                Err(Error::new(ErrorKind::Cancelled))
            } else {
                work_fut.await
            }
        }
        () = wait_for_deadline(deadline) => {
            if gate.try_cancel() {
                Err(Error::new(ErrorKind::DeadlineExceeded))
            } else {
                work_fut.await
            }
        }
        result = &mut work_fut => result,
    }
}

fn control_error_or_cancelled(options: &OperationOptions) -> Error {
    check_control(options)
        .err()
        .unwrap_or_else(|| Error::new(ErrorKind::Cancelled))
}

async fn run_with_control<T>(
    options: &OperationOptions,
    work: impl Future<Output = Result<T>>,
) -> Result<T> {
    check_control(options)?;
    let cancellation = options.cancellation();
    let deadline = options.deadline();
    if cancellation.is_none() && deadline.is_none() {
        return work.await;
    }
    tokio::select! {
        biased;
        () = wait_for_cancellation(cancellation) => Err(Error::new(ErrorKind::Cancelled)),
        () = wait_for_deadline(deadline) => Err(Error::new(ErrorKind::DeadlineExceeded)),
        result = work => result,
    }
}

/// Owned foreground admission token shared across spawned tasks and offloaded
/// blocking CPU work via `Arc<OwnedAdmission<B>>`.
struct OwnedAdmission<B: Backend> {
    inner: Arc<RuntimeInner<B>>,
}

impl<B: Backend> Drop for OwnedAdmission<B> {
    fn drop(&mut self) {
        self.inner.foreground.add_permits(1);
        self.inner.finish_activity();
    }
}

/// Acquires a [`std::sync::Mutex`], recovering the inner guard if a prior
/// holder panicked.
pub(crate) fn lock_mutex<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Acquires a shared [`std::sync::RwLock`] read guard, recovering if poisoned.
pub(crate) fn read_rwlock<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Acquires an exclusive [`std::sync::RwLock`] write guard, recovering if poisoned.
pub(crate) fn write_rwlock<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn check_control(options: &OperationOptions) -> Result<()> {
    if options
        .cancellation()
        .is_some_and(CancellationToken::is_cancelled)
    {
        return Err(Error::new(ErrorKind::Cancelled));
    }
    if options
        .deadline()
        .is_some_and(|deadline| deadline <= Instant::now())
    {
        return Err(Error::new(ErrorKind::DeadlineExceeded));
    }
    Ok(())
}

pub(crate) async fn wait_for_cancellation(cancellation: Option<&CancellationToken>) {
    match cancellation {
        Some(cancellation) => cancellation.cancelled().await,
        None => pending().await,
    }
}

pub(crate) async fn wait_for_deadline(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline.into()).await,
        None => pending().await,
    }
}

#[cfg(test)]
mod tests {
    use std::future::ready;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    use tokio::sync::Notify;

    use super::*;
    use crate::storage::backend::{AdmissionBudget, HardLimits};
    use crate::storage::test_support::{FailingBackend, FailingTxn};

    struct TestBackend {
        drops: Arc<AtomicUsize>,
        shutdowns: Arc<AtomicUsize>,
        drop_control: Option<Arc<DropControl>>,
        debug_sentinel: &'static str,
    }

    struct DropControl {
        started: AtomicBool,
        release: Mutex<bool>,
        released: Condvar,
    }

    impl fmt::Debug for TestBackend {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter
                .debug_struct("TestBackend")
                .field("debug_sentinel", &self.debug_sentinel)
                .finish()
        }
    }

    impl Drop for TestBackend {
        fn drop(&mut self) {
            if let Some(control) = &self.drop_control {
                control.started.store(true, Ordering::SeqCst);
                let mut release = match control.release.lock() {
                    Ok(release) => release,
                    Err(poisoned) => poisoned.into_inner(),
                };
                while !*release {
                    release = match control.released.wait(release) {
                        Ok(release) => release,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
            }
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn commit_boundary_has_exactly_one_winner() {
        for _ in 0..100 {
            let (cancellation, start) = CommitCancellation::pair();
            let ready = Arc::new(tokio::sync::Barrier::new(3));
            let commit = tokio::spawn({
                let ready = Arc::clone(&ready);
                async move {
                    ready.wait().await;
                    start.begin().is_ok()
                }
            });
            let cancel = tokio::spawn({
                let ready = Arc::clone(&ready);
                async move {
                    ready.wait().await;
                    cancellation.cancel()
                }
            });

            ready.wait().await;
            let commit_won = commit.await.expect("commit claimant did not panic");
            let cancel_won = cancel.await.expect("cancel claimant did not panic");
            assert_ne!(commit_won, cancel_won);
        }
    }

    impl Backend for TestBackend {
        type ReadTxn<'backend> = FailingTxn;

        type WriteTxn<'backend> = FailingTxn;

        type BulkRun = crate::storage::backend::NoBulkRun;

        type BulkRunWriter<'backend> = crate::storage::backend::NoBulkRun;

        fn hard_limits(&self) -> HardLimits {
            FailingBackend.hard_limits()
        }

        fn admission_budget(&self) -> AdmissionBudget {
            FailingBackend.admission_budget()
        }

        fn begin_bulk_run(&self) -> crate::api::Result<Option<Self::BulkRunWriter<'_>>> {
            Ok(None)
        }

        async fn shutdown(&self) {
            self.shutdowns.fetch_add(1, Ordering::SeqCst);
        }

        fn begin_read(&self) -> impl Future<Output = Result<Self::ReadTxn<'_>>> + Send + '_ {
            ready(Ok(FailingTxn::new()))
        }

        fn begin_write(&self) -> impl Future<Output = Result<Self::WriteTxn<'_>>> + Send + '_ {
            ready(Ok(FailingTxn::new()))
        }
    }

    fn test_runtime(limit: usize) -> (Runtime<TestBackend>, Arc<AtomicUsize>) {
        let drops = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let config = RuntimeConfig::default()
            .with_foreground_operation_limit(limit)
            .expect("test limit is positive");
        let runtime = Runtime::new(
            TestBackend {
                drops: Arc::clone(&drops),
                shutdowns,
                drop_control: None,
                debug_sentinel: "sensitive-backend-sentinel",
            },
            config,
        )
        .expect("test runs on a multi-thread runtime");
        (runtime, drops)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn final_index_clone_releases_backend() {
        let (runtime, drops) = test_runtime(1);
        let manifest = crate::storage::values::IndexManifest::new(
            crate::storage::values::IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            IndexConfig::new(2, crate::api::Metric::L2).unwrap(),
            [0; 32],
        )
        .unwrap();
        let index = Index::new(
            Arc::clone(&runtime.handle),
            IndexName::new("retained").unwrap(),
            manifest,
        )
        .unwrap();
        // Retaining internal state must not prevent final public-handle cleanup.
        let inner = Arc::clone(&runtime.handle.inner);
        let cloned = index.clone();
        let runtime_clone = runtime.clone();
        drop(runtime);
        drop(runtime_clone);
        drop(index);
        assert_eq!(inner.phase(), Phase::Accepting);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(cloned);
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let terminal = inner.terminal.notified();
                if inner.phase() == Phase::Closed {
                    break;
                }
                terminal.await;
            }
        })
        .await
        .expect("final Index release completes backend cleanup");
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn construction_rejects_current_thread_runtime() {
        let drops = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let error = Runtime::new(
            TestBackend {
                drops: Arc::clone(&drops),
                shutdowns,
                drop_control: None,
                debug_sentinel: "sensitive-backend-sentinel",
            },
            RuntimeConfig::default(),
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn saturation_waits_without_starting_extra_work() {
        let (runtime, _drops) = test_runtime(1);
        let first_started = Arc::new(Notify::new());
        let release_first = Arc::new(Notify::new());
        let second_started = Arc::new(AtomicBool::new(false));

        let first = tokio::spawn({
            let runtime = runtime.clone();
            let first_started = Arc::clone(&first_started);
            let release_first = Arc::clone(&release_first);
            async move {
                runtime
                    .handle
                    .inner
                    .run_borrowed_read_inline(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        async |_backend, options| {
                            first_started.notify_one();
                            release_first.notified().await;
                            check_control(options)?;
                            Ok(1_u8)
                        },
                    )
                    .await
            }
        });
        first_started.notified().await;

        let second = tokio::spawn({
            let runtime = runtime.clone();
            let second_started = Arc::clone(&second_started);
            async move {
                runtime
                    .handle
                    .inner
                    .run_borrowed_read_inline(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        async |_backend, _options| {
                            second_started.store(true, Ordering::SeqCst);
                            Ok(2_u8)
                        },
                    )
                    .await
            }
        });
        while runtime.handle.inner.foreground_waiting.available_permits() != 0 {
            tokio::task::yield_now().await;
        }
        assert!(!second_started.load(Ordering::SeqCst));

        let saturation_error = runtime
            .handle
            .inner
            .run_borrowed_read_inline(
                Operation::Get,
                None,
                OperationOptions::default(),
                async |_backend, _options| Ok(()),
            )
            .await
            .unwrap_err();
        assert_eq!(saturation_error.kind(), ErrorKind::LimitExceeded);

        release_first.notify_one();
        assert_eq!(
            first
                .await
                .expect("caller task did not panic")
                .expect("first operation succeeds"),
            1
        );
        assert_eq!(
            second
                .await
                .expect("caller task did not panic")
                .expect("second operation succeeds"),
            2
        );
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancellation_while_saturated_never_starts_operation() {
        let (runtime, _drops) = test_runtime(1);
        let first_started = Arc::new(Notify::new());
        let release_first = Arc::new(Notify::new());
        let second_started = Arc::new(AtomicBool::new(false));

        let first = tokio::spawn({
            let runtime = runtime.clone();
            let first_started = Arc::clone(&first_started);
            let release_first = Arc::clone(&release_first);
            async move {
                runtime
                    .handle
                    .inner
                    .run_borrowed_read_inline(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        async |_backend, _options| {
                            first_started.notify_one();
                            release_first.notified().await;
                            Ok(())
                        },
                    )
                    .await
            }
        });
        first_started.notified().await;

        let cancellation = CancellationToken::new();
        let second = tokio::spawn({
            let runtime = runtime.clone();
            let second_started = Arc::clone(&second_started);
            let options = OperationOptions::default().with_cancellation(cancellation.clone());
            async move {
                runtime
                    .handle
                    .inner
                    .run_borrowed_read_inline(
                        Operation::Get,
                        None,
                        options,
                        async |_backend, _options| {
                            second_started.store(true, Ordering::SeqCst);
                            Ok(())
                        },
                    )
                    .await
            }
        });
        while runtime.handle.inner.foreground_waiting.available_permits() != 0 {
            tokio::task::yield_now().await;
        }
        cancellation.cancel();

        let error = second
            .await
            .expect("caller task did not panic")
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert!(!second_started.load(Ordering::SeqCst));
        assert_eq!(
            runtime.handle.inner.foreground_waiting.available_permits(),
            1
        );
        release_first.notify_one();
        first
            .await
            .expect("caller task did not panic")
            .expect("first operation succeeds");
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn expired_deadline_and_cancelled_token_have_stable_priority() {
        let (runtime, _drops) = test_runtime(1);
        let deadline_error = runtime
            .handle
            .inner
            .run_borrowed_read_inline(
                Operation::Get,
                None,
                OperationOptions::default().with_deadline(Instant::now()),
                async |_backend, _options| Ok(()),
            )
            .await
            .unwrap_err();
        assert_eq!(deadline_error.kind(), ErrorKind::DeadlineExceeded);

        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let options = OperationOptions::default()
            .with_deadline(Instant::now())
            .with_cancellation(cancellation);

        let error = runtime
            .handle
            .inner
            .run_borrowed_read_inline(Operation::Get, None, options, async |_backend, _options| {
                Ok(())
            })
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn precommit_drop_cancellation_and_deadline_abandon_operation() {
        #[derive(Clone, Copy)]
        enum Stage {
            Checkpoint,
            BackendWait,
        }
        #[derive(Clone, Copy)]
        enum Trigger {
            DropCaller,
            Cancel,
            Deadline,
        }

        for (stage, trigger) in [
            (Stage::Checkpoint, Trigger::DropCaller),
            (Stage::BackendWait, Trigger::DropCaller),
            (Stage::Checkpoint, Trigger::Cancel),
            (Stage::BackendWait, Trigger::Cancel),
            (Stage::BackendWait, Trigger::Deadline),
        ] {
            let (runtime, _drops) = test_runtime(1);
            let entered = Arc::new(Notify::new());
            let gate = Arc::new(Notify::new());
            let passed = Arc::new(AtomicBool::new(false));
            let cancel = CancellationToken::new();
            let options = match trigger {
                Trigger::DropCaller => OperationOptions::default(),
                Trigger::Cancel => OperationOptions::default().with_cancellation(cancel.clone()),
                Trigger::Deadline => OperationOptions::default()
                    .with_deadline(Instant::now() + Duration::from_millis(200)),
            };

            let task = tokio::spawn({
                let runtime = runtime.clone();
                let entered = Arc::clone(&entered);
                let gate = Arc::clone(&gate);
                let passed = Arc::clone(&passed);
                async move {
                    runtime
                        .run_foreground(Operation::Insert, None, options, async |context| {
                            match stage {
                                Stage::Checkpoint => {
                                    entered.notify_one();
                                    gate.notified().await;
                                    context.checkpoint()?;
                                    passed.store(true, Ordering::SeqCst);
                                    Ok(())
                                }
                                Stage::BackendWait => {
                                    context
                                        .commit(move |commit_start| async move {
                                            entered.notify_one();
                                            gate.notified().await;
                                            commit_start.begin()?;
                                            passed.store(true, Ordering::SeqCst);
                                            Ok(())
                                        })
                                        .await
                                }
                            }
                        })
                        .await
                }
            });

            tokio::time::timeout(Duration::from_secs(1), entered.notified())
                .await
                .expect("operation entered wait");
            match trigger {
                Trigger::DropCaller => {
                    task.abort();
                    task.await.expect_err("caller task aborted");
                    if matches!(stage, Stage::Checkpoint) {
                        tokio::time::timeout(Duration::from_secs(10), async {
                            while runtime.handle.inner.foreground.available_permits() != 1 {
                                tokio::time::sleep(Duration::from_millis(1)).await;
                            }
                        })
                        .await
                        .expect("aborted operation finalized");
                        gate.notify_one();
                    }
                    tokio::time::timeout(Duration::from_secs(1), runtime.shutdown())
                        .await
                        .expect("shutdown completes promptly")
                        .expect("shutdown succeeds");
                }
                Trigger::Cancel | Trigger::Deadline => {
                    if matches!(trigger, Trigger::Cancel) {
                        cancel.cancel();
                        if matches!(stage, Stage::Checkpoint) {
                            gate.notify_one();
                        }
                    }
                    let err = tokio::time::timeout(Duration::from_secs(1), task)
                        .await
                        .expect("interrupted wait completes")
                        .expect("caller task did not panic")
                        .unwrap_err();
                    let expected = if matches!(trigger, Trigger::Cancel) {
                        ErrorKind::Cancelled
                    } else {
                        ErrorKind::DeadlineExceeded
                    };
                    assert_eq!(err.kind(), expected);
                    runtime.shutdown().await.expect("shutdown succeeds");
                }
            }
            assert!(!passed.load(Ordering::SeqCst));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn commit_result_wins_over_later_cancellation() {
        let (runtime, _drops) = test_runtime(1);
        let cancellation = CancellationToken::new();
        let commit_started = Arc::new(Notify::new());
        let finish_commit = Arc::new(Notify::new());
        let options = OperationOptions::default().with_cancellation(cancellation.clone());

        let operation = tokio::spawn({
            let runtime = runtime.clone();
            let commit_started = Arc::clone(&commit_started);
            let finish_commit = Arc::clone(&finish_commit);
            async move {
                runtime
                    .run_foreground(Operation::Insert, None, options, async |context| {
                        let committed = context
                            .commit(move |commit_start| async move {
                                commit_start.begin()?;
                                commit_started.notify_one();
                                finish_commit.notified().await;
                                Err::<(), _>(Error::new(ErrorKind::CommitOutcomeUnknown))
                            })
                            .await;
                        // Recovery observes the cancellation before its first read.
                        context.checkpoint()?;
                        committed
                    })
                    .await
            }
        });
        commit_started.notified().await;
        cancellation.cancel();
        finish_commit.notify_one();

        let error = operation
            .await
            .expect("caller task did not panic")
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    /// After an unknown commit, only a fact that recovery found replaces the
    /// unknown outcome; the error that stopped recovery becomes its source.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn only_recovered_facts_replace_an_unknown_commit_outcome() {
        let (runtime, _drops) = test_runtime(1);
        let run = async |later: ErrorKind| {
            runtime
                .run_foreground(
                    Operation::DropIndex,
                    None,
                    OperationOptions::default(),
                    async |context| {
                        let unknown = context
                            .commit(|_| {
                                ready(Err::<(), _>(Error::new(ErrorKind::CommitOutcomeUnknown)))
                            })
                            .await;
                        assert_eq!(unknown.unwrap_err().kind(), ErrorKind::CommitOutcomeUnknown);
                        context
                            .commit(|_| ready(Err::<(), _>(Error::new(later))))
                            .await
                    },
                )
                .await
                .unwrap_err()
        };
        for stopped in [
            ErrorKind::Cancelled,
            ErrorKind::DeadlineExceeded,
            ErrorKind::ContentionExhausted,
            ErrorKind::RetryableAbort,
            ErrorKind::Backend,
            ErrorKind::Other,
            ErrorKind::LimitExceeded,
            ErrorKind::TransactionTooLarge,
        ] {
            let error = run(stopped).await;
            assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown, "{stopped:?}");
            let source = std::error::Error::source(&error)
                .and_then(|source| source.downcast_ref::<Error>())
                .expect("the stopping error is the source");
            assert_eq!(source.kind(), stopped);
        }
        for fact in [
            ErrorKind::IndexAlreadyExists,
            ErrorKind::IndexBuilding,
            ErrorKind::IndexNotFound,
            ErrorKind::BulkBuildSuperseded,
            ErrorKind::InvalidArgument,
            ErrorKind::UnsupportedFormat,
            ErrorKind::Corruption,
        ] {
            assert_eq!(run(fact).await.kind(), fact);
        }
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_waits_for_in_flight_foreground_mutation_and_drop_releases_admission() {
        let (runtime, drops) = test_runtime(1);
        let commit_started = Arc::new(Notify::new());
        let finish_commit = Arc::new(Notify::new());
        let commit_finished = Arc::new(AtomicBool::new(false));

        let caller = tokio::spawn({
            let runtime = runtime.clone();
            let commit_started = Arc::clone(&commit_started);
            let finish_commit = Arc::clone(&finish_commit);
            let commit_finished = Arc::clone(&commit_finished);
            async move {
                runtime
                    .run_foreground(
                        Operation::Insert,
                        None,
                        OperationOptions::default(),
                        async |context| {
                            context
                                .commit(move |commit_start| async move {
                                    commit_start.begin()?;
                                    commit_started.notify_one();
                                    finish_commit.notified().await;
                                    commit_finished.store(true, Ordering::SeqCst);
                                    Ok(())
                                })
                                .await
                        },
                    )
                    .await
            }
        });
        commit_started.notified().await;

        let shutdown = tokio::spawn({
            let runtime = runtime.clone();
            async move { runtime.shutdown().await }
        });
        while runtime.handle.inner.phase() == Phase::Accepting {
            tokio::task::yield_now().await;
        }
        assert!(!shutdown.is_finished());
        assert!(!commit_finished.load(Ordering::SeqCst));

        // New mutations are rejected with RuntimeClosed while the admitted one completes.
        let rejected = runtime
            .run_foreground(
                Operation::Insert,
                None,
                OperationOptions::default(),
                async |_| Ok(()),
            )
            .await
            .unwrap_err();
        assert_eq!(rejected.kind(), ErrorKind::RuntimeClosed);

        finish_commit.notify_one();
        caller
            .await
            .expect("caller task did not panic")
            .expect("admitted mutation succeeds");
        shutdown
            .await
            .expect("shutdown task did not panic")
            .expect("shutdown succeeds");
        assert!(commit_finished.load(Ordering::SeqCst));
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // Dropping an in-flight inline mutation future releases admission synchronously.
        let (runtime, drops) = test_runtime(1);
        let entered = Arc::new(Notify::new());
        let never = Arc::new(Notify::new());
        let mut mutation = Box::pin(runtime.run_foreground(
            Operation::Insert,
            None,
            OperationOptions::default(),
            {
                let entered = Arc::clone(&entered);
                let never = Arc::clone(&never);
                async move |_ctx| {
                    entered.notify_one();
                    never.notified().await;
                    Ok(())
                }
            },
        ));
        tokio::select! {
            biased;
            _ = &mut mutation => panic!("mutation future should remain pending"),
            () = entered.notified() => {}
        }
        assert_eq!(runtime.handle.inner.foreground.available_permits(), 0);
        drop(mutation);
        assert_eq!(runtime.handle.inner.foreground.available_permits(), 1);
        runtime.shutdown().await.expect("shutdown succeeds");
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_final_public_handle_waits_for_admitted_mutation_cleanup() {
        let (runtime, drops) = test_runtime(1);
        let commit_started = Arc::new(Notify::new());
        let finish_commit = Arc::new(Notify::new());
        let commit_finished = Arc::new(Notify::new());

        let caller = tokio::spawn({
            let runtime = runtime.clone();
            let commit_started = Arc::clone(&commit_started);
            let finish_commit = Arc::clone(&finish_commit);
            let commit_finished = Arc::clone(&commit_finished);
            async move {
                runtime
                    .run_foreground(
                        Operation::Insert,
                        None,
                        OperationOptions::default(),
                        async |context| {
                            context
                                .commit(move |commit_start| async move {
                                    commit_start.begin()?;
                                    commit_started.notify_one();
                                    finish_commit.notified().await;
                                    commit_finished.notify_one();
                                    Ok(())
                                })
                                .await
                        },
                    )
                    .await
            }
        });
        commit_started.notified().await;
        drop(runtime);

        finish_commit.notify_one();
        tokio::time::timeout(Duration::from_secs(1), commit_finished.notified())
            .await
            .expect("admitted commit completes after final handle drop");
        caller
            .await
            .expect("caller task did not panic")
            .expect("admitted commit succeeds");
        tokio::time::timeout(Duration::from_secs(1), async {
            while drops.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("terminal cleanup releases the backend");
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_rejects_new_work_and_preserves_admitted_result() {
        let (runtime, drops) = test_runtime(1);
        let operation_started = Arc::new(Notify::new());
        let finish_operation = Arc::new(Notify::new());
        let queued_started = Arc::new(AtomicBool::new(false));

        let admitted = tokio::spawn({
            let runtime = runtime.clone();
            let operation_started = Arc::clone(&operation_started);
            let finish_operation = Arc::clone(&finish_operation);
            async move {
                runtime
                    .handle
                    .inner
                    .run_borrowed_read_inline(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        async |_backend, _options| {
                            operation_started.notify_one();
                            finish_operation.notified().await;
                            Ok(7_u8)
                        },
                    )
                    .await
            }
        });
        operation_started.notified().await;

        let queued = tokio::spawn({
            let runtime = runtime.clone();
            let queued_started = Arc::clone(&queued_started);
            async move {
                runtime
                    .handle
                    .inner
                    .run_borrowed_read_inline(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        async |_backend, _options| {
                            queued_started.store(true, Ordering::SeqCst);
                            Ok(())
                        },
                    )
                    .await
            }
        });
        while runtime.handle.inner.foreground_waiting.available_permits() != 0 {
            tokio::task::yield_now().await;
        }

        let shutdown = tokio::spawn({
            let runtime = runtime.clone();
            async move { runtime.shutdown().await }
        });
        while runtime.handle.inner.phase() == Phase::Accepting {
            tokio::task::yield_now().await;
        }

        let queued_error = queued
            .await
            .expect("queued caller task did not panic")
            .unwrap_err();
        assert_eq!(queued_error.kind(), ErrorKind::RuntimeClosed);
        assert!(!queued_started.load(Ordering::SeqCst));

        let error = runtime
            .handle
            .inner
            .run_borrowed_read_inline(
                Operation::Get,
                None,
                OperationOptions::default(),
                async |_backend, _options| Ok(()),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::RuntimeClosed);
        assert!(!shutdown.is_finished());

        finish_operation.notify_one();
        assert_eq!(
            admitted
                .await
                .expect("caller task did not panic")
                .expect("admitted operation succeeds"),
            7
        );
        shutdown
            .await
            .expect("shutdown task did not panic")
            .expect("shutdown succeeds");
        runtime.shutdown().await.expect("shutdown is idempotent");
        assert_eq!(runtime.handle.inner.phase(), Phase::Closed);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_reaches_terminal_state_after_blocking_backend_drop() {
        let drops = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let drop_control = Arc::new(DropControl {
            started: AtomicBool::new(false),
            release: Mutex::new(false),
            released: Condvar::new(),
        });
        let runtime = Runtime::new(
            TestBackend {
                drops: Arc::clone(&drops),
                shutdowns: Arc::clone(&shutdowns),
                drop_control: Some(Arc::clone(&drop_control)),
                debug_sentinel: "sensitive-backend-sentinel",
            },
            RuntimeConfig::default(),
        )
        .expect("test runs on a multi-thread runtime");

        let operation_started = Arc::new(Notify::new());
        let finish_operation = Arc::new(Notify::new());
        let operation = tokio::spawn({
            let runtime = runtime.clone();
            let operation_started = Arc::clone(&operation_started);
            let finish_operation = Arc::clone(&finish_operation);
            async move {
                runtime
                    .handle
                    .inner
                    .run_borrowed_read_inline(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        async |_backend, _options| {
                            operation_started.notify_one();
                            finish_operation.notified().await;
                            Ok(())
                        },
                    )
                    .await
            }
        });
        operation_started.notified().await;

        let shutdown = tokio::spawn({
            let runtime = runtime.clone();
            async move { runtime.shutdown().await }
        });
        while runtime.handle.inner.phase() == Phase::Accepting {
            tokio::task::yield_now().await;
        }
        finish_operation.notify_one();
        operation
            .await
            .expect("operation task did not panic")
            .expect("admitted operation succeeds");
        tokio::time::timeout(Duration::from_secs(1), async {
            while !drop_control.started.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("backend release starts");
        assert_eq!(shutdowns.load(Ordering::SeqCst), 1);
        assert_eq!(runtime.handle.inner.phase(), Phase::Releasing);
        assert!(!shutdown.is_finished());

        {
            let mut release = match drop_control.release.lock() {
                Ok(release) => release,
                Err(poisoned) => poisoned.into_inner(),
            };
            *release = true;
            drop_control.released.notify_one();
        }
        shutdown
            .await
            .expect("shutdown task did not panic")
            .expect("shutdown succeeds");
        assert_eq!(runtime.handle.inner.phase(), Phase::Closed);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn debug_output_excludes_backend_diagnostics() {
        let (runtime, _drops) = test_runtime(1);
        let debug = format!("{runtime:?}");
        assert!(!debug.contains("sensitive-backend-sentinel"));
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn foreground_operations_run_inline_on_caller_task() {
        let (runtime, _drops) = test_runtime(2);
        let check = tokio::spawn({
            let runtime = runtime.clone();
            async move {
                let caller = tokio::task::try_id().expect("running inside a spawned task");
                for operation in [
                    Operation::OpenIndex,
                    Operation::OpenBulkBuild,
                    Operation::BulkBuildStatus,
                    Operation::Get,
                    Operation::BatchGet,
                ] {
                    let observed = runtime
                        .handle
                        .inner
                        .run_borrowed_read_inline(
                            operation,
                            None,
                            OperationOptions::default(),
                            async |_backend, _options| Ok(tokio::task::try_id()),
                        )
                        .await
                        .expect("borrowed read-only operation succeeds");
                    assert_eq!(
                        observed,
                        Some(caller),
                        "borrowed read-only operation {operation:?} must run inline on the caller task"
                    );
                }
                for operation in [Operation::Search, Operation::Verify] {
                    let observed = runtime
                        .handle
                        .inner
                        .run_context_read_inline(
                            operation,
                            None,
                            OperationOptions::default(),
                            async |_context| Ok(tokio::task::try_id()),
                        )
                        .await
                        .expect("context read-only operation succeeds");
                    assert_eq!(
                        observed,
                        Some(caller),
                        "context read-only operation {operation:?} must run inline on the caller task"
                    );
                }

                let mutating = runtime
                    .run_foreground(
                        Operation::Insert,
                        None,
                        OperationOptions::default(),
                        async |_context| Ok(tokio::task::try_id()),
                    )
                    .await
                    .expect("mutating operation succeeds");
                assert_eq!(
                    mutating,
                    Some(caller),
                    "mutating operations must run inline on the caller task"
                );
            }
        });
        check.await.expect("task did not panic");
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn read_only_context_rejects_commit() {
        let (runtime, _drops) = test_runtime(1);
        let inner = Arc::clone(&runtime.handle.inner);
        let (admission, backend) = inner
            .admit(Operation::Search, &OperationOptions::default())
            .await
            .expect("admit");
        let mut context = inner.build_context(
            backend,
            OperationOptions::default(),
            CommitBoundary::ReadOnly,
        );
        let called = Arc::new(AtomicBool::new(false));
        let called_inner = Arc::clone(&called);
        let error = context
            .commit(move |commit_start| async move {
                called_inner.store(true, Ordering::SeqCst);
                commit_start.begin()?;
                Ok(())
            })
            .await
            .expect_err("read-only context rejects commit");
        assert_eq!(error.kind(), ErrorKind::Other);
        assert!(!called.load(Ordering::SeqCst));
        drop(context);
        drop(admission);
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[test]
    fn read_only_cancellation_deadline_and_drop_observe_and_release_admission() {
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("multi-thread runtime");
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();

        ::metrics::with_local_recorder(&recorder, || {
            rt.block_on(async {
                let (runtime, drops) = test_runtime(1);

                // 1. Mid-flight cancellation interrupts an inline borrowed read and observes `cancelled`.
                let cancellation = CancellationToken::new();
                let started = Arc::new(Notify::new());
                let never = Arc::new(Notify::new());
                let cancel_trigger = tokio::spawn({
                    let started = Arc::clone(&started);
                    let cancellation = cancellation.clone();
                    async move {
                        started.notified().await;
                        cancellation.cancel();
                    }
                });
                let error = runtime
                    .handle
                    .inner
                    .run_borrowed_read_inline(
                        Operation::Get,
                        None,
                        OperationOptions::default().with_cancellation(cancellation),
                        async |_backend, _options| {
                            started.notify_one();
                            never.notified().await;
                            Ok(())
                        },
                    )
                    .await
                    .expect_err("cancelled read fails");
                assert_eq!(error.kind(), ErrorKind::Cancelled);
                cancel_trigger.await.expect("trigger task finished");
                assert_eq!(runtime.handle.inner.foreground.available_permits(), 1);

                // 2. Mid-flight deadline interrupts an inline borrowed read and observes `deadline_exceeded`.
                let never = Arc::new(Notify::new());
                let error = runtime
                    .handle
                    .inner
                    .run_borrowed_read_inline(
                        Operation::BatchGet,
                        None,
                        OperationOptions::default()
                            .with_deadline(Instant::now() + Duration::from_millis(30)),
                        async |_backend, _options| {
                            never.notified().await;
                            Ok(())
                        },
                    )
                    .await
                    .expect_err("expired read fails");
                assert_eq!(error.kind(), ErrorKind::DeadlineExceeded);
                assert_eq!(runtime.handle.inner.foreground.available_permits(), 1);

                // 3. Dropping an in-flight inline context read future releases admission
                //    synchronously and records `cancelled` through ReadContextGuard.
                let started = Arc::new(Notify::new());
                let never = Arc::new(Notify::new());
                let mut read = Box::pin(runtime.handle.inner.run_context_read_inline(
                    Operation::Search,
                    None,
                    OperationOptions::default(),
                    {
                        let started = Arc::clone(&started);
                        let never = Arc::clone(&never);
                        async move |_context| {
                            started.notify_one();
                            never.notified().await;
                            Ok(())
                        }
                    },
                ));
                tokio::select! {
                    biased;
                    _ = &mut read => panic!("read future should remain pending"),
                    () = started.notified() => {}
                }
                assert_eq!(runtime.handle.inner.foreground.available_permits(), 0);
                drop(read);
                assert_eq!(runtime.handle.inner.foreground.available_permits(), 1);

                runtime.shutdown().await.expect("shutdown succeeds");
                assert_eq!(drops.load(Ordering::SeqCst), 1);
            });
        });

        let snapshot = snapshotter.snapshot().into_vec();
        let has_counter = |operation: &str, outcome: &str| {
            snapshot.iter().any(|(key, _, _, value)| {
                key.key().name() == metrics::names::OPERATION_TOTAL
                    && *value == DebugValue::Counter(1)
                    && key
                        .key()
                        .labels()
                        .any(|label| label.key() == "operation" && label.value() == operation)
                    && key
                        .key()
                        .labels()
                        .any(|label| label.key() == "outcome" && label.value() == outcome)
            })
        };
        let has_duration = |operation: &str, outcome: &str| {
            snapshot.iter().any(|(key, _, _, value)| {
                key.key().name() == metrics::names::OPERATION_DURATION
                    && matches!(value, DebugValue::Histogram(samples) if samples.len() == 1)
                    && key
                        .key()
                        .labels()
                        .any(|label| label.key() == "operation" && label.value() == operation)
                    && key
                        .key()
                        .labels()
                        .any(|label| label.key() == "outcome" && label.value() == outcome)
            })
        };

        for (operation, outcome) in [
            ("get", "cancelled"),
            ("batch_get", "deadline_exceeded"),
            ("search", "cancelled"),
        ] {
            assert!(
                has_counter(operation, outcome),
                "missing operation counter for ({operation}, {outcome})"
            );
            assert!(
                has_duration(operation, outcome),
                "missing operation duration for ({operation}, {outcome})"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_read_only_search_retains_admission_until_controlled_compute_exits() {
        let (runtime, drops) = test_runtime(1);
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (cpu_outcome_tx, cpu_outcome_rx) = tokio::sync::oneshot::channel();

        let caller = tokio::spawn({
            let runtime = runtime.clone();
            async move {
                runtime
                    .handle
                    .inner
                    .run_context_read_inline(
                        Operation::Search,
                        None,
                        OperationOptions::default(),
                        async |context| {
                            context
                                .compute(move |options| {
                                    entered_tx.send(()).expect("test waiting for compute entry");
                                    release_rx
                                        .recv_timeout(Duration::from_secs(10))
                                        .expect("test releases compute");
                                    let kind = check_control(options)
                                        .expect_err("drop guard cancelled blocking compute")
                                        .kind();
                                    cpu_outcome_tx
                                        .send(kind)
                                        .expect("test waiting for compute outcome");
                                    Err::<(), _>(Error::new(kind))
                                })
                                .await
                        },
                    )
                    .await
            }
        });
        entered_rx.await.expect("compute entered");
        caller.abort();
        caller.await.expect_err("caller task aborted");

        // Foreground admission remains held until the blocking CPU task exits.
        assert_eq!(runtime.handle.inner.foreground.available_permits(), 0);
        let shutdown = tokio::spawn({
            let runtime = runtime.clone();
            async move { runtime.shutdown().await }
        });
        while runtime.handle.inner.phase() == Phase::Accepting {
            tokio::task::yield_now().await;
        }
        assert!(!shutdown.is_finished());

        release_tx.send(()).expect("release compute");
        assert_eq!(
            cpu_outcome_rx.await.expect("compute finished"),
            ErrorKind::Cancelled
        );
        tokio::time::timeout(Duration::from_secs(1), shutdown)
            .await
            .expect("shutdown completes after blocking compute exits")
            .expect("shutdown task did not panic")
            .expect("shutdown succeeds");
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn lazy_slot_search_admission_avoids_promotion_when_inline_and_isolates_concurrent_offload()
     {
        let (runtime, _drops) = test_runtime(2);
        let inner = &runtime.handle.inner;
        let opts = OperationOptions::default;

        // 1. Pure inline Search never promotes LazySlot.
        inner
            .run_context_read_inline(Operation::Search, None, opts(), async |ctx| {
                ctx.checkpoint()
            })
            .await
            .expect("inline search succeeds");
        assert_eq!(inner.foreground.available_permits(), 2);

        // 2. Concurrent offloaded Search #1 + inline Search #2 under limit=2:
        //    Search #2 returns its permit immediately without disturbing Search #1,
        //    and a second offload in Search #1 reuses the same promoted token.
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let search1 = tokio::spawn({
            let runtime = runtime.clone();
            async move {
                runtime
                    .handle
                    .inner
                    .run_context_read_inline(Operation::Search, None, opts(), async |ctx| {
                        ctx.compute(move |_| {
                            entered_tx.send(()).expect("entered");
                            release_rx
                                .recv_timeout(Duration::from_secs(10))
                                .expect("release");
                            Ok(())
                        })
                        .await?;
                        ctx.compute(|_| Ok(42_usize)).await
                    })
                    .await
            }
        });
        entered_rx.await.expect("search1 entered compute");
        assert_eq!(inner.foreground.available_permits(), 1);

        inner
            .run_context_read_inline(Operation::Search, None, opts(), async |_| Ok(()))
            .await
            .expect("inline search2 succeeds");
        assert_eq!(inner.foreground.available_permits(), 1);

        release_tx.send(()).expect("release search1");
        assert_eq!(search1.await.expect("join").expect("search1"), 42);
        assert_eq!(inner.foreground.available_permits(), 2);
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn read_only_runtime_skips_maintenance_allocations_and_serves_inline_reads() {
        let backend = crate::storage::test_support::MockBackend::new();
        let writer = Runtime::new(backend.clone(), RuntimeConfig::default()).expect("writer");
        let index = writer
            .create_index(
                "ro-test",
                IndexConfig::new(2, crate::api::Metric::L2).unwrap(),
            )
            .await
            .expect("create");
        index
            .insert(
                crate::api::Record::new(
                    bytes::Bytes::from_static(b"k1"),
                    vec![1.0_f32, 0.0],
                    vec![],
                )
                .unwrap(),
            )
            .await
            .expect("insert");
        writer.shutdown().await.expect("writer shutdown");

        let reader =
            Runtime::new(backend.clone(), RuntimeConfig::read_only()).expect("read-only runtime");
        assert!(reader.handle.inner.fixups.is_none());

        let ro_index = reader.open_index("ro-test").await.expect("open");
        let got = ro_index
            .get(
                bytes::Bytes::from_static(b"k1"),
                crate::api::GetOptions::default(),
            )
            .await
            .expect("get")
            .expect("present");
        assert_eq!(got.id(), &bytes::Bytes::from_static(b"k1"));

        let batch = ro_index
            .batch_get(
                vec![bytes::Bytes::from_static(b"k1")],
                crate::api::GetOptions::default(),
            )
            .await
            .expect("batch_get");
        assert_eq!(batch.len(), 1);
        assert!(batch[0].is_some());

        let hits = ro_index
            .search(crate::api::SearchRequest::new([1.0_f32, 0.0], 1).unwrap())
            .await
            .expect("search");
        assert_eq!(hits.hits.len(), 1);
        assert_eq!(
            reader.handle.inner.foreground.available_permits(),
            reader.config().foreground_operation_limit()
        );
        reader.shutdown().await.expect("reader shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn commit_boundary_rearms_after_retryable_abort_for_select_and_commit_start() {
        for use_deadline in [false, true] {
            for interrupt_in_commit in [false, true] {
                let (runtime, _drops) = test_runtime(1);
                let cancel = CancellationToken::new();
                let options = if use_deadline {
                    OperationOptions::default()
                        .with_deadline(Instant::now() + Duration::from_millis(80))
                } else {
                    OperationOptions::default().with_cancellation(cancel.clone())
                };
                let entered_attempt2 = Arc::new(Notify::new());
                let release_attempt2 = Arc::new(Notify::new());
                let commit_start_rejected = Arc::new(AtomicBool::new(false));
                let passed = Arc::new(AtomicBool::new(false));

                let op = tokio::spawn({
                    let runtime = runtime.clone();
                    let entered_attempt2 = Arc::clone(&entered_attempt2);
                    let release_attempt2 = Arc::clone(&release_attempt2);
                    let commit_start_rejected = Arc::clone(&commit_start_rejected);
                    let passed = Arc::clone(&passed);
                    async move {
                        runtime
                            .run_foreground(Operation::Insert, None, options, async |ctx| {
                                // Attempt 1 starts native commit and fails with definite RetryableAbort.
                                let first = ctx
                                    .commit(|start| async move {
                                        start.begin()?;
                                        Err::<(), _>(Error::new(ErrorKind::RetryableAbort))
                                    })
                                    .await;
                                assert_eq!(first.unwrap_err().kind(), ErrorKind::RetryableAbort);
                                // Attempt 2 must still be armed for both `select!` and `CommitStart`.
                                if interrupt_in_commit {
                                    let entered = Arc::clone(&entered_attempt2);
                                    let release = Arc::clone(&release_attempt2);
                                    let rejected = Arc::clone(&commit_start_rejected);
                                    let passed = Arc::clone(&passed);
                                    ctx.commit(move |start| async move {
                                        // Hold `start` on a separate task so we verify `start.begin()`
                                        // rejects after cancellation wins the race.
                                        let handle = tokio::spawn(async move {
                                            entered.notify_one();
                                            release.notified().await;
                                            if start.begin().is_err() {
                                                rejected.store(true, Ordering::SeqCst);
                                            }
                                        });
                                        let _ = handle.await;
                                        passed.store(true, Ordering::SeqCst);
                                        Ok(())
                                    })
                                    .await
                                } else {
                                    entered_attempt2.notify_one();
                                    release_attempt2.notified().await;
                                    passed.store(true, Ordering::SeqCst);
                                    Ok(())
                                }
                            })
                            .await
                    }
                });

                tokio::time::timeout(Duration::from_secs(2), entered_attempt2.notified())
                    .await
                    .expect("attempt 2 entered");
                if !use_deadline {
                    cancel.cancel();
                }
                let err = tokio::time::timeout(Duration::from_secs(2), op)
                    .await
                    .expect("attempt 2 interrupted promptly")
                    .expect("task did not panic")
                    .expect_err("cancelled or timed out");
                assert_eq!(
                    err.kind(),
                    if use_deadline {
                        ErrorKind::DeadlineExceeded
                    } else {
                        ErrorKind::Cancelled
                    }
                );
                assert!(!passed.load(Ordering::SeqCst));
                release_attempt2.notify_one();
                if interrupt_in_commit {
                    tokio::time::timeout(Duration::from_secs(2), async {
                        while !commit_start_rejected.load(Ordering::SeqCst) {
                            tokio::task::yield_now().await;
                        }
                    })
                    .await
                    .expect("attempt 2 CommitStart rejected after cancel");
                }
                runtime.shutdown().await.expect("shutdown");
            }
        }
    }
}
