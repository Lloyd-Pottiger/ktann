//! Transaction fencing, chunk budget bounds, cancellation, and recovery tests for Bulk Build workers.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildStatus, BulkWorkerOptions, ErrorKind, Metric, OperationOptions, Result,
    RuntimeConfig, VerifyOptions,
};
use ktann::bulk::InputSnapshot;
use ktann::runtime::Runtime;
use ktann::storage::backend::{
    AdmissionBudget, Backend, Capabilities, CommitStart, HardLimits, Mutation as RawMutation,
    ReadOps, ScanLimits, ScanPage, WriteTxn,
};
use ktann::storage::keys::KeyRange;
use ktann_memory::test_support::{CommitFault, CommitOutcome, TestConfig};
use ktann_memory::{MemoryBackend, MemoryReadTxn, MemoryWriteTxn};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::common::{assert_verified, config, construction_options, record, runtime};

pub(crate) const TEST_MAX_TXN_MUTATIONS: usize = 7;
pub(crate) const TEST_MAX_TXN_BYTES: usize = 2048;

pub(crate) async fn reservation<B: Backend>(
    runtime: &Runtime<B>,
    dir: &tempfile::TempDir,
    count: u64,
) -> (BulkBuildJob<B>, InputSnapshot) {
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config(Metric::L2, true),
        1024 * 1024,
        (0..count).map(|id| Ok(record(id))),
    )
    .unwrap();
    let job = runtime
        .start_bulk_build("bulk", &input, construction_options())
        .await
        .unwrap();
    (job, input)
}

/// Pauses one chosen commit without sleeps or scheduler assumptions.
#[derive(Default)]
pub(crate) struct Gate {
    pub(crate) remaining: AtomicUsize,
    pub(crate) commits: AtomicUsize,
    pub(crate) reached: Notify,
    pub(crate) release: Notify,
}

impl Gate {
    pub(crate) fn arm(&self, commit: usize) {
        self.remaining.store(commit, Ordering::SeqCst);
    }

    pub(crate) async fn wait(&self) {
        tokio::time::timeout(Duration::from_secs(10), self.reached.notified())
            .await
            .unwrap();
    }

    async fn pause(&self) {
        // Register the release waiter before signaling `reached` so an immediate
        // `release.notify_waiters()` or `release.notify_one()` cannot lose the wakeup.
        let release = self.release.notified();
        tokio::pin!(release);
        release.as_mut().enable();
        self.reached.notify_one();
        release.await;
    }
}

#[derive(Clone)]
pub(crate) struct Gated {
    pub(crate) memory: MemoryBackend,
    pub(crate) gate: Arc<Gate>,
}

pub(crate) struct GatedTxn<'a> {
    inner: MemoryWriteTxn<'a>,
    gate: Arc<Gate>,
}

impl Backend for Gated {
    type ReadTxn<'a> = MemoryReadTxn;
    type WriteTxn<'a> = GatedTxn<'a>;

    fn hard_limits(&self) -> HardLimits {
        self.memory.hard_limits()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.memory.admission_budget()
    }

    fn capabilities(&self) -> Capabilities {
        self.memory.capabilities()
    }

    async fn begin_read(&self) -> Result<MemoryReadTxn> {
        self.memory.begin_read().await
    }

    async fn begin_write(&self) -> Result<GatedTxn<'_>> {
        Ok(GatedTxn {
            inner: self.memory.begin_write().await?,
            gate: self.gate.clone(),
        })
    }
}

impl ReadOps for GatedTxn<'_> {
    async fn get(&mut self, k: Bytes) -> Result<Option<Bytes>> {
        self.inner.get(k).await
    }

    async fn batch_get(&mut self, k: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.inner.batch_get(k).await
    }

    async fn scan(&mut self, r: &KeyRange, l: ScanLimits) -> Result<ScanPage> {
        self.inner.scan(r, l).await
    }

    async fn batch_scan(&mut self, r: &[KeyRange], l: ScanLimits) -> Result<Vec<ScanPage>> {
        self.inner.batch_scan(r, l).await
    }
}

impl WriteTxn for GatedTxn<'_> {
    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        self.inner.protect(keys)
    }

    async fn get_for_update(&mut self, k: Bytes) -> Result<Option<Bytes>> {
        self.inner.get_for_update(k).await
    }

    async fn batch_get_for_update(&mut self, k: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.inner.batch_get_for_update(k).await
    }

    async fn put(&mut self, k: Bytes, v: Bytes) -> Result<()> {
        self.inner.put(k, v).await
    }

    async fn delete(&mut self, k: Bytes) -> Result<()> {
        self.inner.delete(k).await
    }

    async fn batch_mutate(&mut self, m: Vec<RawMutation>) -> Result<()> {
        self.inner.batch_mutate(m).await
    }

    async fn clear_range(&mut self, r: &KeyRange) -> Result<()> {
        self.inner.clear_range(r).await
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        if self
            .gate
            .remaining
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1))
            == Ok(1)
        {
            self.gate.pause().await;
        }
        let result = self.inner.commit_with(start).await;
        if result.is_ok() {
            self.gate.commits.fetch_add(1, Ordering::SeqCst);
        }
        result
    }

    async fn rollback(self) {
        self.inner.rollback().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn claims_and_chunks_respect_budgets_and_recover_unknown_outcomes() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownApplied,
        CommitFault::UnknownNotApplied,
    ] {
        for at_claim in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let memory = MemoryBackend::with_test_config(TestConfig::default());
            let rt = runtime(memory.clone());
            let (job, _) = reservation(&rt, &dir, 19).await;
            let work = dir.path().join("work");
            fs::create_dir(&work).unwrap();
            let opts = BulkWorkerOptions::new()
                .with_workspace(work)
                .unwrap()
                .with_parallelism(1)
                .unwrap()
                .with_txn_limits(24, 4096)
                .unwrap();

            let mut faults = vec![];
            if !at_claim {
                faults.push(CommitFault::Normal);
            }
            faults.push(fault);
            memory.set_fault_plan(faults).unwrap();
            let result = job.run_worker(opts.clone()).await;
            if at_claim && fault != CommitFault::Abort {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::CommitOutcomeUnknown);
                let reopened = rt.open_bulk_build("bulk").await.unwrap();
                reopened.run_worker(opts.clone()).await.unwrap();
            } else {
                result.unwrap();
            }
            assert!(matches!(
                job.status().await.unwrap(),
                BulkBuildStatus::Loaded { .. }
            ));

            // Calling run_worker again on a Loaded build writes no new backend mutations.
            let before = memory.history().len();
            job.run_worker(opts.clone()).await.unwrap();
            assert_eq!(before, memory.history().len());

            // Every committed transaction respects the configured mutation and byte bounds.
            for h in memory
                .history()
                .iter()
                .filter(|h| h.outcome == CommitOutcome::Committed)
            {
                assert!(h.mutations <= opts.max_txn_mutations());
                assert!(h.mutation_bytes <= opts.max_txn_bytes());
            }
            let index = job.publish().await.unwrap();
            assert_verified(&index, Some(19)).await;
            rt.shutdown().await.unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_mid_load_recovers_cleanly_on_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let rt = Runtime::new(
        Gated {
            memory: memory.clone(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&rt, &dir, 19).await;
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let opts = BulkWorkerOptions::new()
        .with_workspace(work)
        .unwrap()
        .with_parallelism(1)
        .unwrap()
        .with_txn_limits(TEST_MAX_TXN_MUTATIONS, TEST_MAX_TXN_BYTES)
        .unwrap();

    gate.arm(3);
    let cancel = CancellationToken::new();
    let ctrl = OperationOptions::default().with_cancellation(cancel.clone());
    let worker_job = job.clone();
    let opts_c = opts.clone();
    let pending =
        tokio::spawn(async move { worker_job.run_worker_with_control(opts_c, ctrl).await });
    gate.wait().await;
    cancel.cancel();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::Cancelled
    );

    let reopened = rt.open_bulk_build("bulk").await.unwrap();
    let index = reopened.complete(opts).await.unwrap();
    assert_verified(&index, Some(19)).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn corrupt_input_segment_fails_closed_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt = runtime(memory);
    let (job, _) = reservation(&rt, &dir, 19).await;
    let seg_path = dir.path().join("source/seg-00000000.bin");
    let orig = fs::read(&seg_path).unwrap();
    let mut damaged = orig.clone();
    *damaged.last_mut().unwrap() ^= 0xff;
    fs::write(&seg_path, damaged).unwrap();

    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let opts = BulkWorkerOptions::new().with_workspace(work).unwrap();
    assert_eq!(
        job.run_worker(opts).await.unwrap_err().kind(),
        ErrorKind::Corruption
    );
    assert_eq!(
        job.status().await.unwrap(),
        BulkBuildStatus::Failed {
            kind: ErrorKind::Corruption
        }
    );
    job.abort().await.unwrap();
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_in_flight_worker_future_cancels_background_execution() {
    for parallelism in [1, 2] {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::with_test_config(TestConfig::default());
        let gate = Arc::new(Gate::default());
        let rt = Runtime::new(
            Gated {
                memory: memory.clone(),
                gate: gate.clone(),
            },
            RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
        )
        .unwrap();
        let (job, _) = reservation(&rt, &dir, 40).await;
        let work = dir.path().join("work");
        fs::create_dir(&work).unwrap();
        let opts = BulkWorkerOptions::new()
            .with_workspace(work.clone())
            .unwrap()
            .with_parallelism(parallelism)
            .unwrap()
            .with_memory_bytes(8 * 1024)
            .unwrap()
            .with_txn_limits(TEST_MAX_TXN_MUTATIONS, TEST_MAX_TXN_BYTES)
            .unwrap();

        // Pause on commit #3 (after `claim` already committed and consumed `CancelBeforeCommit`).
        gate.arm(3);
        let fut_job = job.clone();
        let fut_opts = opts.clone();
        let mut worker_fut = Box::pin(async move { fut_job.run_worker(fut_opts).await });
        tokio::select! {
            res = &mut worker_fut => panic!("unexpected early completion: {res:?}"),
            () = gate.wait() => {}
        }
        drop(worker_fut);
        gate.release.notify_one();
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Background execution must have stopped rather than sealing `Loaded`, and the
        // cancelled attempt removes its private spill directory.
        assert!(matches!(
            job.status().await.unwrap(),
            BulkBuildStatus::Loading | BulkBuildStatus::Preparing
        ));
        tokio::time::timeout(Duration::from_secs(10), async {
            while fs::read_dir(&work).unwrap().next().is_some() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("cancelled attempt removes its spill directory");
        let index = job.complete(opts).await.unwrap();
        assert_eq!(
            index
                .verify(VerifyOptions::default())
                .await
                .unwrap()
                .objects
                .vector_records,
            40
        );
        tokio::time::timeout(Duration::from_secs(10), rt.shutdown())
            .await
            .expect("runtime shutdown must drain cancelled background worker")
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_in_flight_drop_index_and_abort_cancels_remaining_txns() {
    let mut cfg = TestConfig::default();
    cfg.capabilities.transactional_clear_range = false;
    cfg.admission_budget.max_mutations = 12;

    // 1. `Runtime::drop_index_with_control`: multi-txn point-delete loop stops on caller drop.
    {
        let memory = MemoryBackend::with_test_config(cfg);
        let gate = Arc::new(Gate::default());
        let rt = Runtime::new(
            Gated {
                memory: memory.clone(),
                gate: gate.clone(),
            },
            RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
        )
        .unwrap();
        let idx = rt
            .create_index("drop_cancel", config(Metric::L2, false))
            .await
            .unwrap();
        for id in 0..30_u64 {
            idx.insert(record(id)).await.unwrap();
        }
        drop(idx);

        // Commit #1 marks Dropping (disarming CancelBeforeCommit); pause on commit #2.
        gate.commits.store(0, Ordering::SeqCst);
        gate.arm(2);
        let parent = CancellationToken::new();
        let opts = OperationOptions::default().with_cancellation(parent.clone());
        let rt_fut = rt.clone();
        let mut drop_fut =
            Box::pin(async move { rt_fut.drop_index_with_control("drop_cancel", opts).await });
        tokio::select! {
            res = &mut drop_fut => panic!("unexpected early drop completion: {res:?}"),
            () = gate.wait() => {}
        }
        drop(drop_fut);
        gate.release.notify_one();
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(gate.commits.load(Ordering::SeqCst), 2);
        assert!(!parent.is_cancelled());
        assert_eq!(
            rt.open_index("drop_cancel").await.unwrap_err().kind(),
            ErrorKind::IndexDropping
        );
        rt.drop_index("drop_cancel").await.unwrap();
        assert_eq!(
            rt.open_index("drop_cancel").await.unwrap_err().kind(),
            ErrorKind::IndexNotFound
        );
        tokio::time::timeout(Duration::from_secs(10), rt.shutdown())
            .await
            .expect("shutdown after cancelled drop_index")
            .unwrap();
    }

    // 2. `BulkBuildJob::abort_with_control`: multi-txn abort stops on caller drop.
    {
        let dir = tempfile::tempdir().unwrap();
        let mut abort_cfg = TestConfig::default();
        abort_cfg.capabilities.transactional_clear_range = false;
        abort_cfg.admission_budget.max_mutations = 12;
        let memory = MemoryBackend::with_test_config(abort_cfg);
        let gate = Arc::new(Gate::default());
        let rt = Runtime::new(
            Gated {
                memory: memory.clone(),
                gate: gate.clone(),
            },
            RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
        )
        .unwrap();
        let (job, _) = reservation(&rt, &dir, 30).await;
        let work = dir.path().join("work_abort");
        fs::create_dir(&work).unwrap();
        job.run_worker(
            BulkWorkerOptions::new()
                .with_workspace(work)
                .unwrap()
                .with_txn_limits(4, 2048)
                .unwrap(),
        )
        .await
        .unwrap();

        gate.commits.store(0, Ordering::SeqCst);
        gate.arm(2);
        let parent = CancellationToken::new();
        let opts = OperationOptions::default().with_cancellation(parent.clone());
        let job_fut = job.clone();
        let mut abort_fut = Box::pin(async move { job_fut.abort_with_control(opts).await });
        tokio::select! {
            res = &mut abort_fut => panic!("unexpected early abort completion: {res:?}"),
            () = gate.wait() => {}
        }
        drop(abort_fut);
        gate.release.notify_one();
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(gate.commits.load(Ordering::SeqCst), 2);
        assert!(!parent.is_cancelled());
        assert_eq!(
            rt.open_index("bulk").await.unwrap_err().kind(),
            ErrorKind::IndexDropping
        );
        job.abort().await.unwrap();
        assert_eq!(
            rt.open_index("bulk").await.unwrap_err().kind(),
            ErrorKind::IndexNotFound
        );
        tokio::time::timeout(Duration::from_secs(10), rt.shutdown())
            .await
            .expect("shutdown after cancelled abort")
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_pause_does_not_lose_immediate_notify_waiters_wakeup() {
    let gate = Arc::new(Gate::default());
    for _ in 0..64 {
        let gate_c = Arc::clone(&gate);
        let paused = tokio::spawn(async move {
            gate_c.pause().await;
        });
        gate.wait().await;
        gate.release.notify_waiters();
        tokio::time::timeout(Duration::from_secs(5), paused)
            .await
            .expect("notify_waiters must not lose wakeup after gate.wait()")
            .unwrap();
    }
}
