//! Process-local foreground admission, maintenance scheduling, and orderly shutdown.
//!
//! # Ownership and admission
//!
//! `Runtime`, `Index`, and `BulkBuildJob` handles hold `Arc<RuntimeHandle>`,
//! retaining `RuntimeInner` (backend, configuration, `PartitionCache`,
//! bounded `FixupQueue`, retry policy, and shutdown state). Maintenance workers
//! retain only `Weak` references so they cannot keep resources alive after the
//! final public handle drops.
//!
//! Hot foreground admission packs the lifecycle phase and active-operation
//! count into one lock-free `AtomicUsize` (bounded running and waiting limits,
//! returning `ErrorKind::LimitExceeded` when saturated). Non-blocking reads
//! borrow `InlineAdmission`; mutations and offloaded blocking work hold
//! `Arc<OwnedAdmission>` through backend commit or blocking task exit, even if
//! the caller drops its future. Explicit [`Runtime::shutdown`] stops new
//! admission, drains admitted operations and detached completions, stops
//! maintenance workers, and awaits the backend's native shutdown hook.

use std::collections::HashMap;
use std::fmt;
use std::future::{Future, pending};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Instant;

use tokio::runtime::{Handle, RuntimeFlavor};
use tokio::sync::{
    Notify, RwLock as AsyncRwLock, RwLockReadGuard as AsyncRwLockReadGuard, Semaphore,
    SemaphorePermit, TryAcquireError,
};
use tokio::task::{AbortHandle, JoinHandle};
use tokio_util::sync::CancellationToken;
use tracing::Instrument as _;

use crate::api::{
    Error, ErrorKind, Index, IndexConfig, IndexName, LogicalIndexId, OperationOptions, Result,
    RuntimeConfig,
};
use crate::observe::labels::{Operation, OperationOutcome};
use crate::observe::{metrics, trace};
use crate::search::cache::PartitionCache;
use crate::storage::backend::{Backend, CommitCancellation, CommitStart};

use self::fixup::FixupQueue;

pub(crate) mod compute;
pub(crate) mod graph_maintenance;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub use graph_maintenance::GraphMaintenance;
#[cfg(not(feature = "test-support"))]
pub(crate) use graph_maintenance::GraphMaintenance;
pub(crate) mod routing_graph;

pub(crate) mod bulk_publish;
pub(crate) mod bulk_worker;
pub(crate) mod fixup;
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
}

impl<B: Backend> Runtime<B> {
    /// Reserves a new, hidden Logical Index and its immutable source identity.
    ///
    /// Repeating an identical request reopens the reservation. This API does
    /// not launch workers; the source snapshot remains caller owned.
    pub async fn start_bulk_build(
        &self,
        name: &str,
        input: &crate::bulk::InputSnapshot,
        options: crate::api::BulkBuildOptions,
    ) -> Result<crate::api::BulkBuildJob<B>> {
        self.start_bulk_build_with_control(name, input, options, OperationOptions::default())
            .await
    }

    /// Reserves a Bulk Build with explicit cancellation and deadline control.
    pub async fn start_bulk_build_with_control(
        &self,
        name: &str,
        input: &crate::bulk::InputSnapshot,
        build_options: crate::api::BulkBuildOptions,
        control: OperationOptions,
    ) -> Result<crate::api::BulkBuildJob<B>> {
        let name = IndexName::new(name)?;
        let config = input.config().clone();
        config.validate()?;
        build_options.validate()?;
        let source =
            std::path::absolute(input.directory()).map_err(|_| Error::invalid_argument())?;
        let descriptor = crate::storage::values::BuildDescriptor::new(
            source,
            input.manifest().clone(),
            build_options,
        )?;
        let request = descriptor.clone();
        let request_name = name.clone();
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let created = self
            .run_foreground(
                Operation::StartBulkBuild,
                None,
                control,
                move |mut context| async move {
                    lifecycle::reserve_index(
                        &mut context,
                        request_name,
                        config,
                        Some(request),
                        retry,
                    )
                    .await
                },
            )
            .await?;
        Ok(crate::api::BulkBuildJob::new(
            Arc::clone(&self.handle),
            name,
            created.manifest,
            descriptor,
        ))
    }

    /// Recovers a Bulk Build's persisted identity without reading source files.
    pub async fn open_bulk_build(&self, name: &str) -> Result<crate::api::BulkBuildJob<B>> {
        self.open_bulk_build_with_control(name, OperationOptions::default())
            .await
    }

    /// Recovers a Bulk Build with explicit cancellation and deadline control.
    pub async fn open_bulk_build_with_control(
        &self,
        name: &str,
        options: OperationOptions,
    ) -> Result<crate::api::BulkBuildJob<B>> {
        let name = IndexName::new(name)?;
        let request_name = name.clone();
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let (manifest, descriptor) = self
            .run_foreground(
                Operation::OpenBulkBuild,
                None,
                options,
                move |mut context| async move {
                    lifecycle::open_build(&mut context, request_name, retry).await
                },
            )
            .await?;
        Ok(crate::api::BulkBuildJob::new(
            Arc::clone(&self.handle),
            name,
            manifest,
            descriptor,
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
            Mutex::new(FixupQueue::new(
                config.fixup_queue_capacity(),
                config.background_hint_sweep(),
            ))
        });
        let graph_maintenance = maintenance_enabled.then(|| {
            graph_maintenance::GraphMaintenance::new_with_cache(
                &config,
                maintenance_cancel.clone(),
                Arc::clone(&partition_cache),
            )
        });
        let runtime = Self {
            handle: Arc::new(RuntimeHandle {
                inner: Arc::new(RuntimeInner {
                    executor,
                    partition_cache,
                    foreground: Semaphore::new(foreground_limit),
                    foreground_waiting: Semaphore::new(foreground_limit),
                    fixups,
                    fixup_available: Notify::new(),
                    maintenance_cancel,
                    graph_maintenance,
                    key_pool: key_pool::PartitionKeyPool::new(),
                    activity: AtomicUsize::new(0),
                    next_inline_id: AtomicU64::new(1),
                    promoted_inline_count: AtomicUsize::new(0),
                    promoted_inline_ids: Mutex::new(HashMap::new()),
                    backend: AsyncRwLock::new(Some(Arc::new(backend))),
                    terminal: Notify::new(),
                    config,
                }),
            }),
        };
        runtime.handle.inner.start_maintenance();
        Ok(runtime)
    }

    /// Visits a bounded page of workspace cleanup records, including orphaned
    /// records whose index was aborted or dropped by another process. Continue
    /// with the returned cursor, and retry pending work after workers stop.
    pub async fn cleanup_bulk_builds(
        &self,
        maximum: usize,
        after: Option<crate::api::LogicalIndexId>,
    ) -> Result<crate::api::BulkCleanupPage> {
        let (options, _drop_guard) = compute::drop_guarded_options(&OperationOptions::default());
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        self.run_foreground(
            Operation::CleanupBulkBuild,
            None,
            options,
            move |mut context| async move {
                bulk_worker::cleanup_pending(&mut context, maximum, after, retry).await
            },
        )
        .await
    }

    /// Returns the validated process-local configuration.
    #[must_use]
    pub fn config(&self) -> &RuntimeConfig {
        &self.handle.inner.config
    }

    /// Creates one Logical Index and returns a cloneable Active handle.
    ///
    /// Create is idempotent for the same Index Name and identical immutable
    /// configuration: retrying after an unknown commit outcome recovers the
    /// current index from a fresh snapshot. A different configuration returns
    /// [`ErrorKind::IndexAlreadyExists`], and a Dropping same-name index
    /// returns [`ErrorKind::IndexDropping`].
    pub async fn create_index(&self, name: &str, config: IndexConfig) -> Result<Index<B>> {
        self.create_index_with_control(name, config, OperationOptions::default())
            .await
    }

    /// Creates one Logical Index with explicit operation control.
    pub async fn create_index_with_control(
        &self,
        name: &str,
        config: IndexConfig,
        options: OperationOptions,
    ) -> Result<Index<B>> {
        let name = IndexName::new(name)?;
        config.validate()?;
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let handle_name = name.clone();
        let created = self
            .run_foreground(
                Operation::CreateIndex,
                None,
                options,
                move |mut context| async move {
                    lifecycle::create_index(&mut context, name, config, retry).await
                },
            )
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
    /// [`ErrorKind::IndexDropping`] reports a persisted Dropping Manifest, and
    /// an unsupported or malformed Manifest fails closed before a handle is
    /// returned.
    pub async fn open_index(&self, name: &str) -> Result<Index<B>> {
        self.open_index_with_control(name, OperationOptions::default())
            .await
    }

    /// Opens one Logical Index with explicit operation control.
    pub async fn open_index_with_control(
        &self,
        name: &str,
        options: OperationOptions,
    ) -> Result<Index<B>> {
        let name = IndexName::new(name)?;
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let manifest = self
            .handle
            .inner
            .run_borrowed_read_inline(
                Operation::OpenIndex,
                None,
                options,
                async |backend, opts| lifecycle::open_index(backend, opts, &name, retry).await,
            )
            .await?;
        Index::new_with_maintenance_scan(Arc::clone(&self.handle), name, manifest, true)
    }

    /// Drops one Logical Index idempotently.
    ///
    /// Drop first persists the Dropping Manifest state, deletes only the
    /// index-owned range, and removes the Index Name mapping last. It is
    /// bounded and resumable on backends without transactional range clear,
    /// and safe to retry after a commit of unknown outcome.
    pub async fn drop_index(&self, name: &str) -> Result<()> {
        self.drop_index_with_control(name, OperationOptions::default())
            .await
    }

    /// Drops one Logical Index with explicit operation control.
    pub async fn drop_index_with_control(
        &self,
        name: &str,
        options: OperationOptions,
    ) -> Result<()> {
        let name = IndexName::new(name)?;
        let (options, _drop_guard) = compute::drop_guarded_options(&options);
        let retry = lifecycle::RetryPolicy::from_config(self.config());
        let dropped_id = self
            .run_foreground(
                Operation::DropIndex,
                None,
                options,
                move |mut context| async move { lifecycle::drop_index(&mut context, name, retry).await },
            )
            .await?;
        if let Some(id) = dropped_id {
            self.handle.inner.unregister_index_for_maintenance(id);
        }
        Ok(())
    }

    /// Stops admission and waits for all admitted work to finish.
    ///
    /// Shutdown is idempotent. It atomically stops new foreground and
    /// maintenance admission, cancels queued Fixups that have not begun, waits
    /// for admitted foreground operations and detached commit completions,
    /// then stops the maintenance workers and releases the backend. Operations
    /// admitted before shutdown retain their real results; only later
    /// admission returns [`ErrorKind::RuntimeClosed`]. A cancelled queued Fixup
    /// loses no durable state: every committed topology state remains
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

    pub(crate) async fn run_foreground<T, F, Fut>(
        &self,
        operation: Operation,
        index: Option<LogicalIndexId>,
        options: OperationOptions,
        work: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(OperationContext<B>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<T>> + Send + 'static,
    {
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
pub(crate) type AdmissionToken = Arc<dyn std::any::Any + Send + Sync>;

/// Object-safe lazy admission promoter borrowed by [`routing_graph::RoutingExecution`].
pub(crate) trait LazyAdmission: Sync {
    fn promote_admission(&self) -> Option<AdmissionToken>;
}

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

/// Foreground admission ownership carried inside [`OperationContext`].
enum ContextAdmission {
    /// Non-offloading operations (`Get`, `BatchGet`, `OpenIndex`, etc.).
    None,
    /// Inline read-only operation (`Search`, `Verify`) owned by
    /// [`ReadContextGuard`]: allocates an `OwnedAdmission` inside `OnceLock`
    /// only if blocking offload actually occurs, avoiding both shared atomics
    /// and the `promoted_inline_ids` mutex completely.
    LazySlot(OnceLock<AdmissionToken>),
    /// Inline read-only operation running through the owned `run_foreground`
    /// path whose stack-resident [`InlineAdmission`] promotes lazily to
    /// `Arc<OwnedAdmission<B>>` only when blocking offload actually occurs.
    LazyInline(u64),
    /// Eagerly shared admission held by a spawned mutating operation.
    Shared(AdmissionToken),
}

/// Commit-cancellation boundary attached to one [`OperationContext`].
///
/// Read-only operations execute inline without a spawned task or commit
/// cancellation pair and fail closed if [`OperationContext::commit`] is ever
/// invoked. Mutating operations arm one one-shot [`CommitStart`] for their
/// first native commit and switch to uncontrolled starts for later resumable
/// steps once the caller cancellation race has already been decided.
enum CommitBoundary {
    ReadOnly,
    Armed(CommitStart),
    Committed,
}

pub(crate) struct OperationContext<B: Backend> {
    runtime: Arc<RuntimeInner<B>>,
    backend: Arc<B>,
    pub(crate) options: OperationOptions,
    commit_boundary: CommitBoundary,
    /// Admission handle for operations that may offload blocking CPU work.
    /// Read-only operations keep `InlineAdmission` stack-resident and promote
    /// lazily on first offload; the runner's own guard always retains admission
    /// for the full future lifetime even if this context drops.
    admission: ContextAdmission,
}

impl<B: Backend> OperationContext<B> {
    pub(crate) fn backend(&self) -> Arc<B> {
        Arc::clone(&self.backend)
    }

    /// Borrows the backend without cloning its `Arc`.
    pub(crate) fn backend_ref(&self) -> &B {
        self.backend.as_ref()
    }

    /// Shares the bounded cache for committed internal routing bodies.
    pub(crate) fn partition_cache(&self) -> Arc<PartitionCache> {
        self.runtime.partition_cache()
    }

    /// Borrows the Runtime's Partition Cache without cloning its `Arc`.
    pub(crate) fn partition_cache_ref(&self) -> &PartitionCache {
        self.runtime.partition_cache.as_ref()
    }

    /// Returns the configured per-level beam for foreground write routing.
    pub(crate) fn write_beam_size(&self) -> u32 {
        self.runtime.config.write_beam_size()
    }

    /// Returns the configured working-memory ceiling for routing and graph work.
    pub(crate) fn routing_working_bytes(&self) -> usize {
        self.runtime.config.routing_working_bytes()
    }

    pub(crate) fn checkpoint(&self) -> Result<()> {
        check_control(&self.options)
    }

    /// Returns a shared foreground admission token, lazily promoting a
    /// stack-resident [`InlineAdmission`] on first blocking offload.
    pub(crate) fn admission_token(&self) -> Option<AdmissionToken> {
        match &self.admission {
            ContextAdmission::None => None,
            ContextAdmission::LazySlot(slot) => {
                let token = slot.get_or_init(|| self.runtime.promote_slot_admission());
                Some(Arc::clone(token))
            }
            ContextAdmission::LazyInline(inline_id) => {
                Some(self.runtime.promote_inline_admission(*inline_id))
            }
            ContextAdmission::Shared(token) => Some(Arc::clone(token)),
        }
    }

    /// Takes any promoted admission token recorded in a `LazySlot`, returning
    /// `None` on warm inline operations that never offloaded.
    fn take_promoted_slot(&mut self) -> Option<AdmissionToken> {
        match &mut self.admission {
            ContextAdmission::LazySlot(slot) => slot.take(),
            _ => None,
        }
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
        compute::controlled_compute(self.options.clone(), self.cpu_admission(), work).await
    }

    /// Starts one commit attempt at the Runtime's cancellation boundary.
    ///
    /// The first attempt consumes the guarded boundary. A resumable lifecycle
    /// operation may perform several bounded transactions; after the first
    /// native commit has started, the caller-side cancellation race is already
    /// decided and later attempts commit without re-arming that one-shot
    /// boundary. Callers still call [`OperationContext::checkpoint`] before
    /// every attempt through [`OperationContext::commit`]. Read-only contexts
    /// fail closed because they never run behind a detached commit boundary.
    pub(crate) async fn commit<T, F, Fut>(&mut self, commit: F) -> Result<T>
    where
        F: FnOnce(CommitStart) -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        self.checkpoint()?;
        let start = match std::mem::replace(&mut self.commit_boundary, CommitBoundary::Committed) {
            CommitBoundary::Armed(start) => start,
            CommitBoundary::Committed => CommitStart::uncontrolled(),
            CommitBoundary::ReadOnly => {
                self.commit_boundary = CommitBoundary::ReadOnly;
                return Err(Error::new(ErrorKind::Other));
            }
        };
        commit(start).await
    }
}

impl<B: Backend> LazyAdmission for OperationContext<B> {
    fn promote_admission(&self) -> Option<AdmissionToken> {
        self.admission_token()
    }
}

/// Returns whether a foreground operation never starts an irreversible commit.
///
/// Kept exhaustive so any new [`Operation`] variant must declare whether it
/// executes inline or requires the spawned commit-boundary runner.
const fn is_read_only(operation: Operation) -> bool {
    match operation {
        Operation::OpenIndex
        | Operation::OpenBulkBuild
        | Operation::BulkBuildStatus
        | Operation::Get
        | Operation::BatchGet
        | Operation::Search
        | Operation::Verify => true,
        Operation::CreateIndex
        | Operation::DropIndex
        | Operation::Insert
        | Operation::Upsert
        | Operation::Delete
        | Operation::BatchMutate
        | Operation::StartBulkBuild
        | Operation::RunBulkBuild
        | Operation::PublishBulkBuild
        | Operation::CleanupBulkBuild
        | Operation::AbortBulkBuild
        | Operation::SplitFixup
        | Operation::MergeFixup => false,
    }
}

/// Returns whether a foreground operation may offload blocking CPU work and
/// therefore needs lazy admission handoff support.
const fn may_spawn_blocking(operation: Operation) -> bool {
    match operation {
        Operation::OpenIndex
        | Operation::CreateIndex
        | Operation::DropIndex
        | Operation::OpenBulkBuild
        | Operation::BulkBuildStatus
        | Operation::StartBulkBuild
        | Operation::AbortBulkBuild
        | Operation::Get
        | Operation::BatchGet => false,
        Operation::Search
        | Operation::Verify
        | Operation::Insert
        | Operation::Upsert
        | Operation::Delete
        | Operation::BatchMutate
        | Operation::RunBulkBuild
        | Operation::PublishBulkBuild
        | Operation::CleanupBulkBuild
        | Operation::SplitFixup
        | Operation::MergeFixup => true,
    }
}

/// Admitted operation metadata shared across the inline read-only and spawned
/// mutating runners.
struct Admitted<B: Backend> {
    operation: Operation,
    index: Option<LogicalIndexId>,
    options: OperationOptions,
    started: Instant,
    backend: Arc<B>,
}

/// Releases a `LazySlot` operation's [`InlineAdmission`] strictly after
/// [`OperationContext`] drops (enforced by field order in [`ReadContextGuard`]).
struct LazyAdmissionGuard<'a, B: Backend> {
    operation: Operation,
    started: Instant,
    admission: Option<InlineAdmission<'a, B>>,
    promoted: Option<AdmissionToken>,
    finished: bool,
}

impl<B: Backend> Drop for LazyAdmissionGuard<'_, B> {
    fn drop(&mut self) {
        let Some(admission) = self.admission.take() else {
            return;
        };
        admission.finish_with_promoted(self.promoted.take());
        if !self.finished {
            let kind = if std::thread::panicking() {
                ErrorKind::Other
            } else {
                ErrorKind::Cancelled
            };
            observe_operation(
                self.operation,
                OperationOutcome::Error(kind),
                Some(&Error::new(kind)),
                self.started,
            );
        }
    }
}

/// Observes one inline read-only operation (`Search`, `Verify`) that owns its
/// [`OperationContext`] directly on the stack, releasing or transferring
/// admission via `OnceLock` with zero shared atomics on warm inline paths.
struct ReadContextGuard<'a, B: Backend> {
    /// Declared first so `OperationContext` (including `Arc<B>`) always drops
    /// strictly before `LazyAdmissionGuard` releases `activity`.
    context: OperationContext<B>,
    admission: LazyAdmissionGuard<'a, B>,
}

impl<'a, B: Backend> ReadContextGuard<'a, B> {
    fn new(
        operation: Operation,
        started: Instant,
        context: OperationContext<B>,
        admission: InlineAdmission<'a, B>,
    ) -> Self {
        Self {
            context,
            admission: LazyAdmissionGuard {
                operation,
                started,
                admission: Some(admission),
                promoted: None,
                finished: false,
            },
        }
    }

    fn finish<T>(mut self, result: &Result<T>) {
        self.admission.promoted = self.context.take_promoted_slot();
        self.admission.finished = true;
        let operation = self.admission.operation;
        let started = self.admission.started;
        // Drops `self.context` (releasing `Arc<B>`) first, then `self.admission`
        // (releasing `InlineAdmission` and `activity`), before observing.
        drop(self);
        observe_result(operation, result, started);
    }
}

impl<B: Backend> Drop for ReadContextGuard<'_, B> {
    fn drop(&mut self) {
        if !self.admission.finished {
            self.admission.promoted = self.context.take_promoted_slot();
        }
    }
}

/// Observes one inline read-only operation on both normal completion and
/// caller-initiated future drop, retaining stack-resident foreground admission
/// for the full operation future and releasing it before observing the outcome.
struct ReadOperationGuard<'a, B: Backend> {
    operation: Operation,
    started: Instant,
    /// `Some` until `finish` or `Drop` releases admission and observes the outcome.
    admission: Option<InlineAdmission<'a, B>>,
}

impl<B: Backend> ReadOperationGuard<'_, B> {
    fn finish<T>(mut self, result: &Result<T>) {
        drop(self.admission.take());
        observe_result(self.operation, result, self.started);
    }
}

impl<B: Backend> Drop for ReadOperationGuard<'_, B> {
    fn drop(&mut self) {
        let Some(admission) = self.admission.take() else {
            return;
        };
        drop(admission);
        let kind = if std::thread::panicking() {
            ErrorKind::Other
        } else {
            ErrorKind::Cancelled
        };
        observe_operation(
            self.operation,
            OperationOutcome::Error(kind),
            Some(&Error::new(kind)),
            self.started,
        );
    }
}

/// Cancels owned work on caller drop only while commit has not started.
struct CancelBeforeCommit {
    task: Option<AbortHandle>,
    commit_cancellation: CommitCancellation,
}

impl CancelBeforeCommit {
    fn disarm(&mut self) {
        self.task = None;
    }
}

impl Drop for CancelBeforeCommit {
    fn drop(&mut self) {
        if let Some(task) = self.task.take()
            && self.commit_cancellation.cancel()
        {
            task.abort();
        }
    }
}

async fn join_task<T>(task: &mut JoinHandle<Result<T>>) -> Result<T> {
    task.await
        .map_err(|source| Error::with_source(ErrorKind::Backend, source))?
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

fn observe_result<T>(operation: Operation, result: &Result<T>, started: Instant) {
    observe_operation(
        operation,
        OperationOutcome::from_result(result),
        result.as_ref().err(),
        started,
    );
}

async fn cancel_task_before_commit<T>(
    task: &mut JoinHandle<Result<T>>,
    commit_cancellation: &CommitCancellation,
    error_kind: ErrorKind,
) -> Result<T> {
    if commit_cancellation.cancel() {
        task.abort();
        let _cancelled = task.await;
        Err(Error::new(error_kind))
    } else {
        join_task(task).await
    }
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
    partition_cache: Arc<PartitionCache>,
    foreground: Semaphore,
    foreground_waiting: Semaphore,
    /// Present only when `maintenance_workers > 0`; `None` on read-only runtimes.
    fixups: Option<Mutex<FixupQueue>>,
    fixup_available: Notify,
    maintenance_cancel: CancellationToken,
    /// Present only when `maintenance_workers > 0`; `None` on read-only runtimes.
    graph_maintenance: Option<graph_maintenance::GraphMaintenance>,
    /// ADR 0013 process-local bounded Partition Key reservation pool.
    key_pool: key_pool::PartitionKeyPool,
    /// Lock-free active operation/worker count packed with monotonic lifecycle
    /// phase bits (`PHASE_CLOSING`, `PHASE_RELEASING`, `PHASE_CLOSED`).
    activity: AtomicUsize,
    /// Monotonic non-zero IDs for `LazyInline` operations taking the cold
    /// `run_foreground` read-only path (benchmark diagnostics and tests).
    next_inline_id: AtomicU64,
    /// Count of currently promoted inline read-only operations (`0` on the
    /// inline hot path so `InlineAdmission::drop` skips the mutex with one
    /// `Acquire` load).
    promoted_inline_count: AtomicUsize,
    /// Runner-side `Arc<OwnedAdmission<B>>` handles for promoted inline reads
    /// taking the owned `run_foreground` path, retained until the corresponding
    /// [`InlineAdmission`] drops.
    promoted_inline_ids: Mutex<HashMap<u64, AdmissionToken>>,
    /// Shared backend handle borrowed via lock-free-path `try_read()` while
    /// `activity > 0` and taken once after shutdown drains `activity` to zero.
    backend: AsyncRwLock<Option<Arc<B>>>,
    terminal: Notify,
}

impl<B: Backend> RuntimeInner<B> {
    /// Reserves one `(left, right)` Partition Key pair for a split from this
    /// Runtime's bounded ADR 0013 process-local reservation pool.
    ///
    /// Callers must hold an active Runtime activity slot (such as a maintenance
    /// worker's `WorkerGuard` or an admitted foreground operation) so shutdown
    /// cannot release the backend while a refill transaction is in flight.
    pub(crate) async fn reserve_split_keys(
        &self,
        manifest: &crate::storage::values::IndexManifest,
        tree_key: &crate::storage::keys::TreeKey,
    ) -> Result<(crate::api::PartitionKey, crate::api::PartitionKey)> {
        let Some(backend) = self.accepting_backend() else {
            return Err(Error::new(ErrorKind::RuntimeClosed));
        };
        let retry = lifecycle::RetryPolicy::for_fixup(&self.config);
        self.key_pool
            .reserve_pair(
                backend.as_ref(),
                manifest,
                tree_key,
                &retry,
                Some(&self.maintenance_cancel),
            )
            .await
    }

    /// Returns the Runtime's shared snapshot-validated [`PartitionCache`].
    pub(crate) fn partition_cache_ref(&self) -> &PartitionCache {
        &self.partition_cache
    }

    /// Returns the Runtime's shutdown cancellation token for maintenance work.
    pub(crate) const fn maintenance_cancel(&self) -> &CancellationToken {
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
        work: impl AsyncFnOnce(&mut OperationContext<B>) -> Result<T>,
    ) -> Result<T> {
        let started = Instant::now();
        let (admission, backend) = match self.admit(operation, &options).await {
            Ok(admitted) => admitted,
            Err(error) => {
                observe_operation(
                    operation,
                    OperationOutcome::Error(error.kind()),
                    Some(&error),
                    started,
                );
                return Err(error);
            }
        };
        let span = trace::operation_span(operation, index);
        async move {
            let cancellation = options.cancellation().cloned();
            let deadline = options.deadline();
            let context = self.build_context(
                backend,
                options,
                CommitBoundary::ReadOnly,
                ContextAdmission::LazySlot(OnceLock::new()),
            );
            let mut guard = ReadContextGuard::new(operation, started, context, admission);
            let result = if let Err(error) = guard.context.checkpoint() {
                Err(error)
            } else if cancellation.is_none() && deadline.is_none() {
                work(&mut guard.context).await
            } else {
                tokio::select! {
                    biased;
                    () = wait_for_cancellation(cancellation.as_ref()) => Err(Error::new(ErrorKind::Cancelled)),
                    () = wait_for_deadline(deadline) => Err(Error::new(ErrorKind::DeadlineExceeded)),
                    result = work(&mut guard.context) => result,
                }
            };
            guard.finish(&result);
            result
        }
        .instrument(span)
        .await
    }

    /// Executes a non-offloading read-only foreground operation (`Get`,
    /// `BatchGet`, `OpenIndex`) inline on the caller's task, borrowing `&B`
    /// without cloning `Arc<RuntimeInner>`, `Arc<B>`, or `Arc<IndexManifest>`.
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
                observe_operation(
                    operation,
                    OperationOutcome::Error(error.kind()),
                    Some(&error),
                    started,
                );
                return Err(error);
            }
        };
        let span = trace::operation_span(operation, index);
        async move {
            // Declared before `backend` so LIFO drop always releases the
            // backend read guard before `InlineAdmission::drop` decrements `activity`.
            let guard = ReadOperationGuard {
                operation,
                started,
                admission: Some(admission),
            };
            let backend = backend;
            let cancellation = options.cancellation().cloned();
            let deadline = options.deadline();
            let result = if let Err(error) = check_control(&options) {
                Err(error)
            } else if cancellation.is_none() && deadline.is_none() {
                work(&*backend, &options).await
            } else {
                tokio::select! {
                    biased;
                    () = wait_for_cancellation(cancellation.as_ref()) => Err(Error::new(ErrorKind::Cancelled)),
                    () = wait_for_deadline(deadline) => Err(Error::new(ErrorKind::DeadlineExceeded)),
                    result = work(&*backend, &options) => result,
                }
            };
            drop(backend);
            guard.finish(&result);
            result
        }
        .instrument(span)
        .await
    }

    /// Admits one foreground operation and runs it under operation control.
    ///
    /// The Runtime handle and every [`Index`] handle share this path: it
    /// enforces the foreground admission semaphores and cancellation/deadline
    /// controls before the operation's closure starts. Read-only operations
    /// never commit and execute inline on the caller's task under an RAII
    /// guard that releases admission and observes outcomes even on drop;
    /// mutating operations spawn onto `self.executor` behind a
    /// [`CommitCancellation`] boundary so an already-started irreversible
    /// commit runs to completion. Every outcome is observed under the bounded
    /// operation label, and the closure runs inside the operation span.
    pub(crate) async fn run_foreground<T, F, Fut>(
        self: &Arc<Self>,
        operation: Operation,
        index: Option<LogicalIndexId>,
        options: OperationOptions,
        work: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(OperationContext<B>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<T>> + Send + 'static,
    {
        let started = Instant::now();
        let (admission, backend) = match self.admit(operation, &options).await {
            Ok(admitted) => admitted,
            Err(error) => {
                observe_operation(
                    operation,
                    OperationOutcome::Error(error.kind()),
                    Some(&error),
                    started,
                );
                return Err(error);
            }
        };
        let admitted = Admitted {
            operation,
            index,
            options,
            started,
            backend,
        };
        if is_read_only(operation) {
            self.run_read_only(admitted, admission, work).await
        } else {
            self.run_mutating(admitted, admission.into_owned(), work)
                .await
        }
    }

    /// Lazily allocates one shared `Arc<OwnedAdmission<B>>` for a stack-owned
    /// `LazySlot` read-only operation when it first offloads blocking CPU work.
    fn promote_slot_admission(self: &Arc<Self>) -> AdmissionToken {
        Arc::new(OwnedAdmission {
            inner: Arc::clone(self),
        })
    }

    /// Lazily promotes an inline read-only operation's stack-resident
    /// [`InlineAdmission`] into a shared `Arc<OwnedAdmission<B>>` on first
    /// blocking offload, reusing the same token across multiple offloads within
    /// one operation.
    fn promote_inline_admission(self: &Arc<Self>, inline_id: u64) -> AdmissionToken {
        let mut promoted = self
            .promoted_inline_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(promoted.entry(inline_id).or_insert_with(|| {
            self.promoted_inline_count.fetch_add(1, Ordering::Release);
            Arc::new(OwnedAdmission {
                inner: Arc::clone(self),
            })
        }))
    }

    /// Removes and returns the runner-side promoted token for `inline_id` when
    /// an inline read-only operation previously promoted admission; skips the
    /// mutex completely via a single `Acquire` load on the inline hot path.
    fn take_promoted_inline(&self, inline_id: u64) -> Option<AdmissionToken> {
        if inline_id == 0 || self.promoted_inline_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut promoted = self
            .promoted_inline_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let token = promoted.remove(&inline_id);
        if token.is_some() {
            self.promoted_inline_count.fetch_sub(1, Ordering::Release);
        }
        token
    }

    fn build_context(
        self: &Arc<Self>,
        backend: Arc<B>,
        options: OperationOptions,
        commit_boundary: CommitBoundary,
        admission: ContextAdmission,
    ) -> OperationContext<B> {
        OperationContext {
            runtime: Arc::clone(self),
            backend,
            options,
            commit_boundary,
            admission,
        }
    }

    /// Executes one admitted read-only foreground operation inline on the
    /// caller's task without outer task spawning or commit-boundary state.
    async fn run_read_only<T, F, Fut>(
        self: &Arc<Self>,
        admitted: Admitted<B>,
        mut admission: InlineAdmission<'_, B>,
        work: F,
    ) -> Result<T>
    where
        F: FnOnce(OperationContext<B>) -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let context_admission = if may_spawn_blocking(admitted.operation) {
            let inline_id = self.next_inline_id.fetch_add(1, Ordering::Relaxed);
            admission.inline_id = inline_id;
            ContextAdmission::LazyInline(inline_id)
        } else {
            ContextAdmission::None
        };
        let span = trace::operation_span(admitted.operation, admitted.index);
        async move {
            // Declare the observer guard before `context` and `work` so LIFO
            // drop order always drops the read future before releasing
            // foreground admission and observing the outcome.
            let guard = ReadOperationGuard {
                operation: admitted.operation,
                started: admitted.started,
                admission: Some(admission),
            };
            let cancellation = admitted.options.cancellation().cloned();
            let deadline = admitted.options.deadline();
            let context = self.build_context(
                admitted.backend,
                admitted.options,
                CommitBoundary::ReadOnly,
                context_admission,
            );
            let result = if let Err(error) = context.checkpoint() {
                drop(context);
                Err(error)
            } else if cancellation.is_none() && deadline.is_none() {
                work(context).await
            } else {
                tokio::select! {
                    biased;
                    () = wait_for_cancellation(cancellation.as_ref()) => Err(Error::new(ErrorKind::Cancelled)),
                    () = wait_for_deadline(deadline) => Err(Error::new(ErrorKind::DeadlineExceeded)),
                    result = work(context) => result,
                }
            };
            guard.finish(&result);
            result
        }
        .instrument(span)
        .await
    }

    /// Executes one admitted mutating foreground operation on a spawned task
    /// guarded by [`CommitCancellation`] so started commits finish cleanly even
    /// if the caller drops or cancels its future.
    async fn run_mutating<T, F, Fut>(
        self: &Arc<Self>,
        admitted: Admitted<B>,
        admission: OwnedAdmission<B>,
        work: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(OperationContext<B>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<T>> + Send + 'static,
    {
        let operation = admitted.operation;
        let started = admitted.started;
        let shared: AdmissionToken = Arc::new(admission);
        let context_admission = if may_spawn_blocking(operation) {
            ContextAdmission::Shared(Arc::clone(&shared))
        } else {
            ContextAdmission::None
        };
        let cancellation = admitted.options.cancellation().cloned();
        let deadline = admitted.options.deadline();
        let (commit_cancellation, commit_start) = CommitCancellation::pair();
        let context = self.build_context(
            admitted.backend,
            admitted.options,
            CommitBoundary::Armed(commit_start),
            context_admission,
        );
        // `observed` tracks whether the spawned task reported the operation's
        // true outcome; the caller side reports only when it won the
        // cancellation race and the aborted task never reported.
        let observed = Arc::new(AtomicBool::new(false));
        let task_observed = Arc::clone(&observed);
        let span = trace::operation_span(operation, admitted.index);
        let mut task = self.executor.spawn(
            async move {
                let mut guard_admission = Some(shared);
                let result = match context.checkpoint() {
                    Ok(()) => work(context).await,
                    Err(error) => {
                        drop(context);
                        Err(error)
                    }
                };
                drop(guard_admission.take());
                observe_result(operation, &result, started);
                task_observed.store(true, Ordering::Release);
                result
            }
            .instrument(span),
        );

        let mut caller = CancelBeforeCommit {
            task: Some(task.abort_handle()),
            commit_cancellation,
        };
        let result = if cancellation.is_none() && deadline.is_none() {
            join_task(&mut task).await
        } else {
            tokio::select! {
                biased;
                () = wait_for_cancellation(cancellation.as_ref()) => {
                    cancel_task_before_commit(
                        &mut task,
                        &caller.commit_cancellation,
                        ErrorKind::Cancelled,
                    ).await
                }
                () = wait_for_deadline(deadline) => {
                    cancel_task_before_commit(
                        &mut task,
                        &caller.commit_cancellation,
                        ErrorKind::DeadlineExceeded,
                    ).await
                }
                result = join_task(&mut task) => result,
            }
        };
        caller.disarm();
        if !observed.load(Ordering::Acquire) && result.is_err() {
            observe_result(operation, &result, started);
        }
        result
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
            inline_id: 0,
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

    async fn admit<'a>(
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

/// Zero-allocation foreground admission guard for inline read-only operations.
///
/// Releases its borrowed semaphore permit before decrementing `activity`. Can
/// transfer both permit and activity ownership to [`OwnedAdmission`] eagerly
/// for spawned mutating operations (`into_owned`) or lazily on first blocking
/// offload via `inline_id` (`RuntimeInner::promote_inline_admission`).
struct InlineAdmission<'a, B: Backend> {
    inner: &'a Arc<RuntimeInner<B>>,
    permit: Option<SemaphorePermit<'a>>,
    inline_id: u64,
}

impl<B: Backend> InlineAdmission<'_, B> {
    fn into_owned(mut self) -> OwnedAdmission<B> {
        debug_assert_eq!(self.inline_id, 0);
        if let Some(permit) = self.permit.take() {
            permit.forget();
        }
        OwnedAdmission {
            inner: Arc::clone(self.inner),
        }
    }

    /// Completes a stack-owned `LazySlot` admission: forgets the permit if a
    /// blocking offload promoted it (transferring release to `OwnedAdmission`),
    /// or releases permit and activity directly on the warm inline path.
    fn finish_with_promoted(mut self, promoted: Option<AdmissionToken>) {
        debug_assert_eq!(self.inline_id, 0);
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
        let Some(permit) = self.permit.take() else {
            return;
        };
        if let Some(token) = self.inner.take_promoted_inline(self.inline_id) {
            permit.forget();
            // Drop outside `promoted_inline_ids` so `OwnedAdmission::drop` never
            // triggers shutdown release while holding that mutex.
            drop(token);
        } else {
            drop(permit);
            self.inner.finish_activity();
        }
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

fn check_control(options: &OperationOptions) -> Result<()> {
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

async fn wait_for_cancellation(cancellation: Option<&CancellationToken>) {
    match cancellation {
        Some(cancellation) => cancellation.cancelled().await,
        None => pending().await,
    }
}

async fn wait_for_deadline(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline.into()).await,
        None => pending().await,
    }
}

#[cfg(test)]
mod tests {
    use std::future::ready;
    use std::sync::Condvar;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use tokio::sync::Notify;

    use super::*;
    use crate::storage::backend::{AdmissionBudget, Capabilities, HardLimits};
    use crate::storage::test_support::FailingTxn;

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

        fn hard_limits(&self) -> HardLimits {
            HardLimits {
                max_key_bytes: usize::MAX,
                max_value_bytes: usize::MAX,
            }
        }

        fn admission_budget(&self) -> AdmissionBudget {
            AdmissionBudget {
                max_mutations: usize::MAX,
                max_mutation_bytes: usize::MAX,
                mutation_key_overhead_bytes: 0,
            }
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                transactional_clear_range: false,
            }
        }

        async fn shutdown(&self) {
            self.shutdowns.fetch_add(1, Ordering::SeqCst);
        }

        fn begin_read(&self) -> impl Future<Output = Result<Self::ReadTxn<'_>>> + Send + '_ {
            ready(Ok(FailingTxn))
        }

        fn begin_write(&self) -> impl Future<Output = Result<Self::WriteTxn<'_>>> + Send + '_ {
            ready(Ok(FailingTxn))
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
    async fn graph_reads_and_queries_run_under_search_admission() {
        let (runtime, _drops) = test_runtime(2);
        runtime
            .run_foreground(
                Operation::Search,
                None,
                OperationOptions::default(),
                |context| async move {
                    crate::search::cache::graph::tests::exercise_runtime(&context).await
                },
            )
            .await
            .unwrap();
        runtime.shutdown().await.unwrap();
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
                    .run_foreground(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        move |context| async move {
                            let _backend = context.backend();
                            first_started.notify_one();
                            release_first.notified().await;
                            context.checkpoint()?;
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
                    .run_foreground(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        move |_context| async move {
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
            .run_foreground(
                Operation::Get,
                None,
                OperationOptions::default(),
                |_context| async { Ok(()) },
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
                    .run_foreground(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        move |_context| async move {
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
                    .run_foreground(Operation::Get, None, options, move |_context| async move {
                        second_started.store(true, Ordering::SeqCst);
                        Ok(())
                    })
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
            .run_foreground(
                Operation::Get,
                None,
                OperationOptions::default().with_deadline(Instant::now()),
                |_context| async { Ok(()) },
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
            .run_foreground(Operation::Get, None, options, |_context| async { Ok(()) })
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_caller_cancels_before_commit_boundary() {
        let (runtime, _drops) = test_runtime(1);
        let operation_started = Arc::new(Notify::new());
        let check_control = Arc::new(Notify::new());
        let commit_started = Arc::new(AtomicBool::new(false));

        let caller = tokio::spawn({
            let runtime = runtime.clone();
            let operation_started = Arc::clone(&operation_started);
            let check_control = Arc::clone(&check_control);
            let commit_started = Arc::clone(&commit_started);
            async move {
                runtime
                    .run_foreground(
                        Operation::Insert,
                        None,
                        OperationOptions::default(),
                        move |context| async move {
                            operation_started.notify_one();
                            check_control.notified().await;
                            context.checkpoint()?;
                            commit_started.store(true, Ordering::SeqCst);
                            Ok(())
                        },
                    )
                    .await
            }
        });
        operation_started.notified().await;
        caller.abort();
        caller.await.expect_err("caller task was aborted");
        // Wait until the aborted operation has fully released its foreground
        // admission before opening its gate: an aborted task can still be
        // queued for finalization, and only a returned permit proves the
        // inner task was dropped and can never poll past the gate.
        let mut spins = 0_u32;
        while runtime.handle.inner.foreground.available_permits() != 1 {
            spins += 1;
            assert!(spins < 10_000, "aborted operation was not finalized");
            tokio::task::yield_now().await;
        }
        check_control.notify_one();

        runtime
            .shutdown()
            .await
            .expect("shutdown drains cancellation");
        assert!(!commit_started.load(Ordering::SeqCst));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_caller_cancels_a_precommit_backend_wait() {
        let (runtime, _drops) = test_runtime(1);
        let waiting_for_backend = Arc::new(Notify::new());
        let backend_capacity = Arc::new(Notify::new());
        let backend_call_started = Arc::new(AtomicBool::new(false));

        let caller = tokio::spawn({
            let runtime = runtime.clone();
            let waiting_for_backend = Arc::clone(&waiting_for_backend);
            let backend_capacity = Arc::clone(&backend_capacity);
            let backend_call_started = Arc::clone(&backend_call_started);
            async move {
                runtime
                    .run_foreground(
                        Operation::Insert,
                        None,
                        OperationOptions::default(),
                        move |mut context| async move {
                            context
                                .commit(move |commit_start| async move {
                                    waiting_for_backend.notify_one();
                                    backend_capacity.notified().await;
                                    commit_start.begin()?;
                                    backend_call_started.store(true, Ordering::SeqCst);
                                    Ok(())
                                })
                                .await
                        },
                    )
                    .await
            }
        });
        waiting_for_backend.notified().await;
        caller.abort();
        caller.await.expect_err("caller task was aborted");

        tokio::time::timeout(Duration::from_secs(1), runtime.shutdown())
            .await
            .expect("shutdown does not wait for abandoned precommit work")
            .expect("shutdown succeeds");
        assert!(!backend_call_started.load(Ordering::SeqCst));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancellation_before_commit_abandons_operation() {
        let (runtime, _drops) = test_runtime(1);
        let cancellation = CancellationToken::new();
        let started = Arc::new(Notify::new());
        let check_control = Arc::new(Notify::new());
        let options = OperationOptions::default().with_cancellation(cancellation.clone());

        let operation = tokio::spawn({
            let runtime = runtime.clone();
            let started = Arc::clone(&started);
            let check_control = Arc::clone(&check_control);
            async move {
                runtime
                    .run_foreground(
                        Operation::Insert,
                        None,
                        options,
                        move |context| async move {
                            started.notify_one();
                            check_control.notified().await;
                            context.checkpoint()?;
                            Ok(())
                        },
                    )
                    .await
            }
        });
        started.notified().await;
        cancellation.cancel();
        check_control.notify_one();

        let error = operation
            .await
            .expect("caller task did not panic")
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancellation_interrupts_a_precommit_backend_wait() {
        let (runtime, _drops) = test_runtime(1);
        let cancellation = CancellationToken::new();
        let waiting_for_backend = Arc::new(Notify::new());
        let backend_capacity = Arc::new(Notify::new());
        let backend_call_started = Arc::new(AtomicBool::new(false));
        let options = OperationOptions::default().with_cancellation(cancellation.clone());

        let operation = tokio::spawn({
            let runtime = runtime.clone();
            let waiting_for_backend = Arc::clone(&waiting_for_backend);
            let backend_capacity = Arc::clone(&backend_capacity);
            let backend_call_started = Arc::clone(&backend_call_started);
            async move {
                runtime
                    .run_foreground(
                        Operation::Insert,
                        None,
                        options,
                        move |mut context| async move {
                            context
                                .commit(move |commit_start| async move {
                                    waiting_for_backend.notify_one();
                                    backend_capacity.notified().await;
                                    commit_start.begin()?;
                                    backend_call_started.store(true, Ordering::SeqCst);
                                    Ok(())
                                })
                                .await
                        },
                    )
                    .await
            }
        });
        waiting_for_backend.notified().await;
        cancellation.cancel();

        let error = tokio::time::timeout(Duration::from_secs(1), operation)
            .await
            .expect("cancelled precommit wait completes")
            .expect("caller task did not panic")
            .expect_err("operation is cancelled");
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert!(!backend_call_started.load(Ordering::SeqCst));
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn deadline_interrupts_a_precommit_backend_wait() {
        let (runtime, _drops) = test_runtime(1);
        let waiting_for_backend = Arc::new(Notify::new());
        let backend_capacity = Arc::new(Notify::new());
        let backend_call_started = Arc::new(AtomicBool::new(false));
        let options =
            OperationOptions::default().with_deadline(Instant::now() + Duration::from_millis(200));

        let operation = tokio::spawn({
            let runtime = runtime.clone();
            let waiting_for_backend = Arc::clone(&waiting_for_backend);
            let backend_capacity = Arc::clone(&backend_capacity);
            let backend_call_started = Arc::clone(&backend_call_started);
            async move {
                runtime
                    .run_foreground(
                        Operation::Insert,
                        None,
                        options,
                        move |mut context| async move {
                            context
                                .commit(move |commit_start| async move {
                                    waiting_for_backend.notify_one();
                                    backend_capacity.notified().await;
                                    commit_start.begin()?;
                                    backend_call_started.store(true, Ordering::SeqCst);
                                    Ok(())
                                })
                                .await
                        },
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(1), waiting_for_backend.notified())
            .await
            .expect("operation reaches the backend wait before its deadline");

        let error = tokio::time::timeout(Duration::from_secs(1), operation)
            .await
            .expect("expired precommit wait completes")
            .expect("caller task did not panic")
            .expect_err("operation deadline expires");
        assert_eq!(error.kind(), ErrorKind::DeadlineExceeded);
        assert!(!backend_call_started.load(Ordering::SeqCst));
        runtime.shutdown().await.expect("shutdown succeeds");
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
                    .run_foreground(
                        Operation::Insert,
                        None,
                        options,
                        move |mut context| async move {
                            context
                                .commit(move |commit_start| async move {
                                    commit_start.begin()?;
                                    commit_started.notify_one();
                                    finish_commit.notified().await;
                                    Err::<(), _>(Error::new(ErrorKind::CommitOutcomeUnknown))
                                })
                                .await
                        },
                    )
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_caller_does_not_cancel_started_commit_or_shutdown_drain() {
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
                        move |mut context| async move {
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
        caller.abort();
        caller.await.expect_err("caller task was aborted");

        let shutdown = tokio::spawn({
            let runtime = runtime.clone();
            async move { runtime.shutdown().await }
        });
        while runtime.handle.inner.phase() == Phase::Accepting {
            tokio::task::yield_now().await;
        }
        assert!(!shutdown.is_finished());
        assert!(!commit_finished.load(Ordering::SeqCst));

        finish_commit.notify_one();
        shutdown
            .await
            .expect("shutdown task did not panic")
            .expect("shutdown succeeds");
        assert!(commit_finished.load(Ordering::SeqCst));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_final_public_handle_finishes_owned_commit_cleanup() {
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
                        move |mut context| async move {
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
        caller.abort();
        caller.await.expect_err("caller task was aborted");

        finish_commit.notify_one();
        tokio::time::timeout(Duration::from_secs(1), commit_finished.notified())
            .await
            .expect("owned commit completes after final handle drop");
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
                    .run_foreground(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        move |_context| async move {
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
                    .run_foreground(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        move |_context| async move {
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
            .run_foreground(
                Operation::Get,
                None,
                OperationOptions::default(),
                |_context| async { Ok(()) },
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
                    .run_foreground(
                        Operation::Get,
                        None,
                        OperationOptions::default(),
                        move |_context| async move {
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
    async fn read_only_operations_run_inline_while_mutating_spawn() {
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
                    Operation::Search,
                    Operation::Verify,
                ] {
                    let observed = runtime
                        .run_foreground(
                            operation,
                            None,
                            OperationOptions::default(),
                            |_context| async move { Ok(tokio::task::try_id()) },
                        )
                        .await
                        .expect("read-only operation succeeds");
                    assert_eq!(
                        observed,
                        Some(caller),
                        "read-only operation {operation:?} must run inline on the caller task"
                    );
                }

                let mutating = runtime
                    .run_foreground(
                        Operation::Insert,
                        None,
                        OperationOptions::default(),
                        |_context| async move { Ok(tokio::task::try_id()) },
                    )
                    .await
                    .expect("mutating operation succeeds");
                assert_ne!(
                    mutating,
                    Some(caller),
                    "mutating operations must run on a spawned commit-boundary task"
                );
            }
        });
        check.await.expect("task did not panic");
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn read_only_context_rejects_commit() {
        let (runtime, _drops) = test_runtime(1);
        let called = Arc::new(AtomicBool::new(false));
        let called_inner = Arc::clone(&called);
        let error = runtime
            .run_foreground(
                Operation::Get,
                None,
                OperationOptions::default(),
                move |mut context| async move {
                    context
                        .commit(move |commit_start| async move {
                            called_inner.store(true, Ordering::SeqCst);
                            commit_start.begin()?;
                            Ok(())
                        })
                        .await
                },
            )
            .await
            .expect_err("read-only context rejects commit");
        assert_eq!(error.kind(), ErrorKind::Other);
        assert!(!called.load(Ordering::SeqCst));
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

                // 1. Mid-flight cancellation interrupts an inline read and observes `cancelled`.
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
                    .run_foreground(
                        Operation::Get,
                        None,
                        OperationOptions::default().with_cancellation(cancellation),
                        move |_context| async move {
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

                // 2. Mid-flight deadline interrupts an inline read and observes `deadline_exceeded`.
                let never = Arc::new(Notify::new());
                let error = runtime
                    .run_foreground(
                        Operation::BatchGet,
                        None,
                        OperationOptions::default()
                            .with_deadline(Instant::now() + Duration::from_millis(30)),
                        move |_context| async move {
                            never.notified().await;
                            Ok(())
                        },
                    )
                    .await
                    .expect_err("expired read fails");
                assert_eq!(error.kind(), ErrorKind::DeadlineExceeded);
                assert_eq!(runtime.handle.inner.foreground.available_permits(), 1);

                // 3. Dropping an in-flight inline read future releases admission
                //    synchronously and records `cancelled` through ReadOperationGuard.
                let started = Arc::new(Notify::new());
                let never = Arc::new(Notify::new());
                let mut read = Box::pin(runtime.run_foreground(
                    Operation::Search,
                    None,
                    OperationOptions::default(),
                    {
                        let started = Arc::clone(&started);
                        let never = Arc::clone(&never);
                        move |_context| async move {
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
                    .run_foreground(
                        Operation::Search,
                        None,
                        OperationOptions::default(),
                        move |context| async move {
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
    async fn lazy_inline_search_admission_avoids_promotion_when_inline_and_isolates_concurrent_offload()
     {
        let (runtime, _drops) = test_runtime(2);
        let inner = &runtime.handle.inner;
        let opts = OperationOptions::default;

        // 1. Pure inline Search never promotes InlineAdmission.
        runtime
            .run_foreground(Operation::Search, None, opts(), |ctx| async move {
                let _exec = ctx.search_execution();
                Ok(())
            })
            .await
            .expect("inline search succeeds");
        assert_eq!(inner.promoted_inline_count.load(Ordering::Acquire), 0);
        assert!(inner.promoted_inline_ids.lock().unwrap().is_empty());
        assert_eq!(inner.foreground.available_permits(), 2);

        // 2. Concurrent offloaded Search #1 + inline Search #2 under limit=2:
        //    Search #2 returns its permit immediately without disturbing Search #1,
        //    and a second offload in Search #1 reuses the same promoted entry.
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let search1 = tokio::spawn({
            let runtime = runtime.clone();
            async move {
                runtime
                    .run_foreground(Operation::Search, None, opts(), move |ctx| async move {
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
        assert_eq!(inner.promoted_inline_count.load(Ordering::Acquire), 1);
        assert_eq!(inner.foreground.available_permits(), 1);

        runtime
            .run_foreground(Operation::Search, None, opts(), |_| async { Ok(()) })
            .await
            .expect("inline search2 succeeds");
        assert_eq!(inner.foreground.available_permits(), 1);
        assert_eq!(inner.promoted_inline_count.load(Ordering::Acquire), 1);

        release_tx.send(()).expect("release search1");
        assert_eq!(search1.await.expect("join").expect("search1"), 42);
        assert_eq!(inner.promoted_inline_count.load(Ordering::Acquire), 0);
        assert!(inner.promoted_inline_ids.lock().unwrap().is_empty());
        assert_eq!(inner.foreground.available_permits(), 2);
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn read_only_runtime_skips_maintenance_allocations_and_serves_inline_reads() {
        let backend = super::writes::test_backend::MiniBackend::new();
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
        assert!(reader.handle.inner.graph_maintenance.is_none());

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
            reader
                .handle
                .inner
                .promoted_inline_count
                .load(Ordering::Acquire),
            0
        );
        assert!(
            reader
                .handle
                .inner
                .promoted_inline_ids
                .lock()
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            reader.handle.inner.foreground.available_permits(),
            reader.config().foreground_operation_limit()
        );
        reader.shutdown().await.expect("reader shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn lazy_slot_retains_admission_across_drop_without_touching_inline_map() {
        let backend = writes::test_backend::MiniBackend::new();
        let runtime = Runtime::new(
            backend,
            RuntimeConfig::read_only()
                .with_foreground_operation_limit(1)
                .expect("limit"),
        )
        .expect("runtime");
        let inner = Arc::clone(&runtime.handle.inner);
        let (admission, backend_arc) = inner
            .admit(Operation::Search, &OperationOptions::default())
            .await
            .expect("admit");
        assert_eq!(inner.foreground.available_permits(), 0);
        assert_eq!(inner.activity.load(Ordering::Acquire), 1);

        let context = inner.build_context(
            backend_arc,
            OperationOptions::default(),
            CommitBoundary::ReadOnly,
            ContextAdmission::LazySlot(OnceLock::new()),
        );
        let guard = ReadContextGuard::new(Operation::Search, Instant::now(), context, admission);
        // Simulate an offloaded blocking task promoting admission via `LazySlot`.
        let held_by_offload = guard.context.admission_token().expect("promoted");
        assert_eq!(inner.promoted_inline_count.load(Ordering::Acquire), 0);
        assert!(inner.promoted_inline_ids.lock().unwrap().is_empty());

        // Dropping the caller's ReadContextGuard must NOT release the permit or
        // activity while the offloaded task still holds its token clone.
        drop(guard);
        assert_eq!(inner.foreground.available_permits(), 0);
        assert_eq!(inner.activity.load(Ordering::Acquire), 1);

        // Once the offloaded task finishes and drops its token, both release.
        drop(held_by_offload);
        assert_eq!(inner.foreground.available_permits(), 1);
        assert_eq!(inner.activity.load(Ordering::Acquire), 0);

        runtime.shutdown().await.expect("shutdown");
    }
}
