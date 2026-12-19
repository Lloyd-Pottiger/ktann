//! Composable [`MemoryBackend`] test wrapper for injecting async pauses,
//! read-op fault/counting hooks, and write-transaction boundaries without
//! per-test `Backend` / `ReadOps` forwarding boilerplate.

#![allow(
    dead_code,
    reason = "each integration suite uses a different subset of hooks"
)]

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use ktann::api::Result;
use ktann::storage::backend::{
    AdmissionBudget, Backend, HardLimits, ReadOps, ReadTxn, ScanLimits, ScanPage, TxnPriority,
    WriteMode,
};
use ktann::storage::keys::KeyRange;
use ktann_memory::{MemoryBackend, MemoryReadTxn, MemoryWriteTxn};

pub type BoxHookFuture<'a> = Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>;
type UnitHook = Arc<dyn Fn() -> BoxHookFuture<'static> + Send + Sync>;
type ReadOpHook = Arc<dyn for<'a> Fn(ReadHookEvent<'a>) -> BoxHookFuture<'a> + Send + Sync>;

/// Event passed to [`HookBackend::on_read_op`] before delegating to `MemoryReadTxn`.
pub enum ReadHookEvent<'a> {
    Get(&'a Bytes),
    BatchGet(&'a [Bytes]),
    Scan(&'a KeyRange),
    BatchScan(&'a [KeyRange]),
    BatchGetAndScan(&'a [Bytes], &'a [KeyRange]),
}

#[derive(Default)]
struct Hooks {
    before_read: Option<UnitHook>,
    before_write: Option<UnitHook>,
    after_write: Option<UnitHook>,
    read_op: Option<ReadOpHook>,
}

/// A [`MemoryBackend`] delegator with optional async lifecycle and read-op hooks.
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

    pub fn on_before_read<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<()>> + Send + 'static,
    {
        Arc::make_mut(&mut self.hooks).before_read = Some(Arc::new(move || Box::pin(f())));
        self
    }

    pub fn on_before_write<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<()>> + Send + 'static,
    {
        Arc::make_mut(&mut self.hooks).before_write = Some(Arc::new(move || Box::pin(f())));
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
}

impl Clone for Hooks {
    fn clone(&self) -> Self {
        Self {
            before_read: self.before_read.clone(),
            before_write: self.before_write.clone(),
            after_write: self.after_write.clone(),
            read_op: self.read_op.clone(),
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

impl Backend for HookBackend {
    type ReadTxn<'a> = HookReadTxn;
    type WriteTxn<'a> = MemoryWriteTxn<'a>;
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
            hook().await?;
        }
        let txn = self.inner.begin_write_with(priority, mode).await?;
        if let Some(hook) = &self.hooks.after_write {
            hook().await?;
        }
        Ok(txn)
    }
}
