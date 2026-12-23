//! Composable [`MemoryBackend`] test wrapper for injecting async pauses,
//! read-op fault/counting hooks, write-transaction key observation, and commit
//! pauses or injected interference without per-test `Backend` / `ReadOps` /
//! `WriteTxn` forwarding boilerplate.

#![allow(
    dead_code,
    reason = "each integration suite uses a different subset of hooks"
)]

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{Error, ErrorKind, OperationOptions, Result};
use ktann::storage::backend::{
    AdmissionBudget, Backend, CommitStart, HardLimits, Mutation, ReadOps, ReadTxn, ScanLimits,
    ScanPage, TxnPriority, WriteMode, WriteTxn,
};
use ktann::storage::keys::KeyRange;
use ktann_memory::test_support::CommitOutcome;
use ktann_memory::{MemoryBackend, MemoryReadTxn, MemoryWriteTxn};
use tokio_util::sync::CancellationToken;

pub type BoxHookFuture<'a> = Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>;
type UnitHook = Arc<dyn Fn() -> BoxHookFuture<'static> + Send + Sync>;
type BeginWriteHook = Arc<dyn Fn(TxnPriority) -> BoxHookFuture<'static> + Send + Sync>;
type ReadOpHook = Arc<dyn for<'a> Fn(ReadHookEvent<'a>) -> BoxHookFuture<'a> + Send + Sync>;
type WriteOpHook = Arc<dyn for<'a> Fn(WriteHookEvent<'a>) + Send + Sync>;
type CommitHook = Arc<dyn for<'a> Fn(&'a [Bytes]) -> BoxHookFuture<'a> + Send + Sync>;

/// Event passed to [`HookBackend::on_read_op`] before delegating to `MemoryReadTxn`.
pub enum ReadHookEvent<'a> {
    Get(&'a Bytes),
    BatchGet(&'a [Bytes]),
    Scan(&'a KeyRange),
    BatchScan(&'a [KeyRange]),
    BatchGetAndScan(&'a [Bytes], &'a [KeyRange]),
}

/// Event passed to [`HookBackend::on_write_op`] before delegating to `MemoryWriteTxn`.
///
/// `get_for_update` / `batch_get_for_update` use the trait defaults, so they
/// surface as a `Read` followed by a `Protect` of the same keys.
pub enum WriteHookEvent<'a> {
    Read(ReadHookEvent<'a>),
    Protect(&'a [Bytes]),
}

/// What stops an operation from resolving its own unknown commit outcome.
#[derive(Clone, Copy, Debug)]
pub enum RecoveryStop {
    /// The caller cancels while the first recovery transaction is opening.
    Cancel,
    /// The caller's deadline passes while the first recovery transaction is opening.
    Deadline,
    /// Every recovery transaction fails to open with this error.
    Fail(ErrorKind),
}

impl RecoveryStop {
    pub const ALL: [Self; 4] = [
        Self::Cancel,
        Self::Deadline,
        Self::Fail(ErrorKind::RetryableAbort),
        Self::Fail(ErrorKind::Backend),
    ];
}

#[derive(Default)]
struct Hooks {
    before_read: Option<UnitHook>,
    before_write: Option<BeginWriteHook>,
    after_write: Option<UnitHook>,
    read_op: Option<ReadOpHook>,
    write_op: Option<WriteOpHook>,
    commit: Option<CommitHook>,
}

/// A [`MemoryBackend`] delegator with optional async lifecycle, read-op,
/// write-op, and commit hooks.
#[derive(Clone)]
pub struct HookBackend {
    inner: MemoryBackend,
    hooks: Arc<Hooks>,
}

impl HookBackend {
    pub fn new(inner: MemoryBackend) -> Self {
        Self {
            inner,
            hooks: Arc::new(Hooks::default()),
        }
    }

    /// Wraps `memory` so that no transaction opens once one of its commits has
    /// an unknown outcome, and returns the operation control that `stop` acts
    /// on. Run only the operation under test with that control, right away.
    pub fn stopping_recovery(
        memory: MemoryBackend,
        stop: RecoveryStop,
    ) -> (Self, OperationOptions) {
        let cancel = CancellationToken::new();
        let options = match stop {
            RecoveryStop::Cancel => OperationOptions::default().with_cancellation(cancel.clone()),
            RecoveryStop::Deadline => OperationOptions::default()
                .with_deadline(Instant::now() + Duration::from_millis(250)),
            RecoveryStop::Fail(_) => OperationOptions::default(),
        };
        let history = memory.clone();
        let open = move || {
            let unknown = history.history().iter().any(|entry| {
                matches!(
                    entry.outcome,
                    CommitOutcome::UnknownApplied | CommitOutcome::UnknownNotApplied
                )
            });
            let cancel = cancel.clone();
            async move {
                if !unknown {
                    return Ok(());
                }
                match stop {
                    RecoveryStop::Cancel => cancel.cancel(),
                    RecoveryStop::Deadline => {}
                    RecoveryStop::Fail(kind) => return Err(Error::new(kind)),
                }
                std::future::pending().await
            }
        };
        let backend = Self::new(memory)
            .on_before_read(open.clone())
            .on_before_write(move |_| open());
        (backend, options)
    }

    pub fn on_before_read<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<()>> + Send + 'static,
    {
        Arc::make_mut(&mut self.hooks).before_read = Some(Arc::new(move || Box::pin(f())));
        self
    }

    /// Runs before every write transaction begins with its requested priority;
    /// an error fails the begin.
    pub fn on_before_write<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn(TxnPriority) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<()>> + Send + 'static,
    {
        Arc::make_mut(&mut self.hooks).before_write =
            Some(Arc::new(move |priority| Box::pin(f(priority))));
        self
    }

    pub fn on_after_write<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<()>> + Send + 'static,
    {
        Arc::make_mut(&mut self.hooks).after_write = Some(Arc::new(move || Box::pin(f())));
        self
    }

    pub fn on_read_op(
        mut self,
        f: impl for<'a> Fn(ReadHookEvent<'a>) -> BoxHookFuture<'a> + Send + Sync + 'static,
    ) -> Self {
        Arc::make_mut(&mut self.hooks).read_op = Some(Arc::new(f));
        self
    }

    /// Observes write-transaction point reads, scans, and point-protected keys
    /// (`protect`, `*_for_update`); `protect_range` is not observed.
    pub fn on_write_op(
        mut self,
        f: impl for<'a> Fn(WriteHookEvent<'a>) + Send + Sync + 'static,
    ) -> Self {
        Arc::make_mut(&mut self.hooks).write_op = Some(Arc::new(f));
        self
    }

    /// Runs before every write-transaction commit with the keys that
    /// transaction point-protected (`protect`, `*_for_update`; `protect_range`
    /// is not recorded); an error fails the commit without committing.
    pub fn on_commit(
        mut self,
        f: impl for<'a> Fn(&'a [Bytes]) -> BoxHookFuture<'a> + Send + Sync + 'static,
    ) -> Self {
        Arc::make_mut(&mut self.hooks).commit = Some(Arc::new(f));
        self
    }
}

impl Clone for Hooks {
    fn clone(&self) -> Self {
        Self {
            before_read: self.before_read.clone(),
            before_write: self.before_write.clone(),
            after_write: self.after_write.clone(),
            read_op: self.read_op.clone(),
            write_op: self.write_op.clone(),
            commit: self.commit.clone(),
        }
    }
}

pub struct HookReadTxn {
    inner: MemoryReadTxn,
    read_op: Option<ReadOpHook>,
}

impl HookReadTxn {
    async fn run_hook(&self, event: ReadHookEvent<'_>) -> Result<()> {
        if let Some(hook) = &self.read_op {
            hook(event).await?;
        }
        Ok(())
    }
}

impl ReadOps for HookReadTxn {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.run_hook(ReadHookEvent::Get(&key)).await?;
        self.inner.get(key).await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.run_hook(ReadHookEvent::BatchGet(&keys)).await?;
        self.inner.batch_get(keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.run_hook(ReadHookEvent::Scan(range)).await?;
        self.inner.scan(range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        self.run_hook(ReadHookEvent::BatchScan(ranges)).await?;
        self.inner.batch_scan(ranges, limits).await
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        self.run_hook(ReadHookEvent::BatchGetAndScan(&keys, ranges))
            .await?;
        self.inner.batch_get_and_scan(keys, ranges, limits).await
    }
}

impl ReadTxn for HookReadTxn {}

/// A `MemoryWriteTxn` delegator running the backend's write-op and commit hooks.
pub struct HookWriteTxn<'a> {
    inner: MemoryWriteTxn<'a>,
    hooks: Arc<Hooks>,
    /// Keys point-protected so far (including via `*_for_update`, excluding
    /// `protect_range`), recorded only when a commit hook is installed.
    protected: Vec<Bytes>,
}

impl HookWriteTxn<'_> {
    fn observe(&self, event: WriteHookEvent<'_>) {
        if let Some(hook) = &self.hooks.write_op {
            hook(event);
        }
    }
}

impl ReadOps for HookWriteTxn<'_> {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.observe(WriteHookEvent::Read(ReadHookEvent::Get(&key)));
        self.inner.get(key).await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.observe(WriteHookEvent::Read(ReadHookEvent::BatchGet(&keys)));
        self.inner.batch_get(keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.observe(WriteHookEvent::Read(ReadHookEvent::Scan(range)));
        self.inner.scan(range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        self.observe(WriteHookEvent::Read(ReadHookEvent::BatchScan(ranges)));
        self.inner.batch_scan(ranges, limits).await
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        self.observe(WriteHookEvent::Read(ReadHookEvent::BatchGetAndScan(
            &keys, ranges,
        )));
        self.inner.batch_get_and_scan(keys, ranges, limits).await
    }
}

impl WriteTxn for HookWriteTxn<'_> {
    type BulkRun = <MemoryBackend as Backend>::BulkRun;

    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        self.observe(WriteHookEvent::Protect(keys));
        if self.hooks.commit.is_some() {
            self.protected.extend_from_slice(keys);
        }
        self.inner.protect(keys)
    }

    fn protect_range(&mut self, range: &KeyRange) -> Result<()> {
        self.inner.protect_range(range)
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        self.inner.batch_mutate(mutations).await
    }

    async fn ingest_bulk_run(&mut self, run: &Self::BulkRun) -> Result<()> {
        self.inner.ingest_bulk_run(run).await
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        self.inner.clear_range(range).await
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        if let Some(hook) = &self.hooks.commit {
            hook(&self.protected).await?;
        }
        self.inner.commit_with(start).await
    }

    async fn rollback(self) {
        self.inner.rollback().await;
    }
}

impl Backend for HookBackend {
    type ReadTxn<'a> = HookReadTxn;
    type WriteTxn<'a> = HookWriteTxn<'a>;
    type BulkRun = <MemoryBackend as Backend>::BulkRun;
    type BulkRunWriter<'a> = <MemoryBackend as Backend>::BulkRunWriter<'a>;

    fn hard_limits(&self) -> HardLimits {
        self.inner.hard_limits()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.inner.admission_budget()
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        self.inner.begin_bulk_run()
    }

    async fn shutdown(&self) {
        self.inner.shutdown().await;
    }

    async fn begin_read(&self) -> Result<Self::ReadTxn<'_>> {
        self.begin_read_with(TxnPriority::Normal).await
    }

    async fn begin_read_with(&self, priority: TxnPriority) -> Result<Self::ReadTxn<'_>> {
        if let Some(hook) = &self.hooks.before_read {
            hook().await?;
        }
        Ok(HookReadTxn {
            inner: self.inner.begin_read_with(priority).await?,
            read_op: self.hooks.read_op.clone(),
        })
    }

    async fn begin_write(&self) -> Result<Self::WriteTxn<'_>> {
        self.begin_write_with(TxnPriority::Normal, WriteMode::Standard)
            .await
    }

    async fn begin_write_with(
        &self,
        priority: TxnPriority,
        mode: WriteMode,
    ) -> Result<Self::WriteTxn<'_>> {
        if let Some(hook) = &self.hooks.before_write {
            hook(priority).await?;
        }
        let inner = self.inner.begin_write_with(priority, mode).await?;
        if let Some(hook) = &self.hooks.after_write {
            hook().await?;
        }
        Ok(HookWriteTxn {
            inner,
            hooks: Arc::clone(&self.hooks),
            protected: Vec::new(),
        })
    }
}
