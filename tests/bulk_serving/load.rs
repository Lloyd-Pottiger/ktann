//! Transaction fencing, chunk budget bounds, and recovery tests for Bulk Build workers.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use super::*;
use ktann::api::{BulkBuildJob, BulkBuildStatus, OperationOptions, Result};
use ktann::storage::backend::{
    AdmissionBudget, Capabilities, CommitStart, HardLimits, InsertOutcome, Mutation as RawMutation,
    ScanLimits, ScanPage,
};
use ktann::storage::keys::KeyRange;
use ktann_memory::test_support::{CommitFault, CommitOutcome, TestConfig};
use ktann_memory::{MemoryReadTxn, MemoryWriteTxn};

pub(super) const TEST_MAX_TXN_MUTATIONS: usize = 7;
pub(super) const TEST_MAX_TXN_BYTES: usize = 2048;

pub(super) async fn reservation<B: Backend>(
    runtime: &Runtime<B>,
    dir: &tempfile::TempDir,
    count: u64,
) -> (BulkBuildJob<B>, InputSnapshot) {
    reservation_config(runtime, dir, count, config(Metric::L2, true)).await
}

pub(super) async fn reservation_config<B: Backend>(
    runtime: &Runtime<B>,
    dir: &tempfile::TempDir,
    count: u64,
    config: IndexConfig,
) -> (BulkBuildJob<B>, InputSnapshot) {
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config,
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

// Pause one chosen commit or snapshot read without sleeps or scheduler assumptions.
#[derive(Default)]
pub(super) struct Gate {
    pub(super) remaining: AtomicUsize,
    pub(super) read_remaining: AtomicUsize,
    pub(super) commits: AtomicUsize,
    pub(super) reached: Notify,
    pub(super) release: Notify,
    pub(super) write_slots: Option<Arc<tokio::sync::Semaphore>>,
    pub(super) waiting_for_slot: Notify,
}

impl Gate {
    pub(super) fn arm(&self, commit: usize) {
        self.remaining.store(commit, Ordering::SeqCst);
    }

    #[allow(dead_code)]
    pub(super) fn arm_read(&self, read: usize) {
        self.read_remaining.store(read, Ordering::SeqCst);
    }

    pub(super) async fn wait(&self) {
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
pub(super) struct Gated {
    pub(super) memory: MemoryBackend,
    pub(super) gate: Arc<Gate>,
}

pub(super) struct GatedTxn<'a> {
    inner: MemoryWriteTxn<'a>,
    gate: Arc<Gate>,
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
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
        if self
            .gate
            .read_remaining
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1))
            == Ok(1)
        {
            self.gate.pause().await;
        }
        self.memory.begin_read().await
    }

    async fn begin_write(&self) -> Result<GatedTxn<'_>> {
        let permit = if let Some(slots) = &self.gate.write_slots {
            let permit = match slots.clone().try_acquire_owned() {
                Ok(permit) => permit,
                Err(_) => {
                    self.gate.waiting_for_slot.notify_one();
                    slots.clone().acquire_owned().await.unwrap()
                }
            };
            Some(permit)
        } else {
            None
        };
        Ok(GatedTxn {
            inner: self.memory.begin_write().await?,
            gate: self.gate.clone(),
            _permit: permit,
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
    async fn get_for_update(&mut self, k: Bytes) -> Result<Option<Bytes>> {
        self.inner.get_for_update(k).await
    }

    async fn batch_get_for_update(&mut self, k: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.inner.batch_get_for_update(k).await
    }

    async fn put(&mut self, k: Bytes, v: Bytes) -> Result<()> {
        self.inner.put(k, v).await
    }

    async fn insert(&mut self, k: Bytes, v: Bytes) -> Result<InsertOutcome> {
        self.inner.insert(k, v).await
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
            let verified = index.verify(VerifyOptions::default()).await.unwrap();
            assert!(verified.complete && verified.issues.is_empty());
            assert_eq!(verified.objects.vector_records, 19);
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
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(report.complete && report.issues.is_empty());
    assert_eq!(report.objects.vector_records, 19);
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sub_millisecond_unit_lease_and_tight_load_options_round_trip_across_collab_and_publish() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let rt1 = runtime(memory.clone());
    let rt2 = runtime(memory.clone());
    let (job1, _) = reservation(&rt1, &dir, 35).await;
    let job2 = rt2.open_bulk_build("bulk").await.unwrap();

    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let opts = BulkWorkerOptions::new()
        .with_workspace(work)
        .unwrap()
        .with_distributed_workers(2)
        .unwrap()
        .with_parallelism(2)
        .unwrap()
        .with_unit_lease(Duration::from_micros(50_500))
        .unwrap()
        .with_txn_limits(6, 2048)
        .unwrap();

    let (r1, r2) = tokio::join!(job1.run_worker(opts.clone()), job2.run_worker(opts.clone()));
    r1.unwrap();
    r2.unwrap();
    // Re-running with the exact sub-millisecond `unit_lease` must match persisted options.
    job1.run_worker(opts.clone()).await.unwrap();
    for h in memory
        .history()
        .iter()
        .filter(|h| h.outcome == CommitOutcome::Committed)
    {
        assert!(h.mutations <= opts.max_txn_mutations());
        assert!(h.mutation_bytes <= opts.max_txn_bytes());
    }

    let index = job1.publish().await.unwrap();
    let verified = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(verified.complete && verified.issues.is_empty());
    assert_eq!(verified.objects.vector_records, 35);
    rt1.shutdown().await.unwrap();
    rt2.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn publish_rejects_stray_keys_in_serving_range_fail_closed() {
    for stray_suffix in [&[0x02_u8][..], &[0x01_u8, 0x99][..]] {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::new();
        let rt = runtime(memory.clone());
        let (job, _) = reservation(&rt, &dir, 12).await;
        let work = dir.path().join("work");
        fs::create_dir(&work).unwrap();
        let opts = BulkWorkerOptions::new()
            .with_workspace(work)
            .unwrap()
            .with_validate_before_activate(true);
        job.run_worker(opts.clone()).await.unwrap();

        let mut raw_key = vec![0x01];
        raw_key.extend_from_slice(&job.logical_index_id().get().to_be_bytes());
        raw_key.extend_from_slice(stray_suffix);

        let mut txn = memory.begin_write().await.unwrap();
        txn.put(Bytes::from(raw_key.clone()), Bytes::from_static(b"stray"))
            .await
            .unwrap();
        txn.commit().await.unwrap();

        assert_eq!(
            job.complete(opts).await.unwrap_err().kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            job.status().await.unwrap(),
            BulkBuildStatus::Failed {
                kind: ErrorKind::Corruption
            }
        );

        let mut clean_txn = memory.begin_write().await.unwrap();
        clean_txn.delete(Bytes::from(raw_key)).await.unwrap();
        clean_txn.commit().await.unwrap();
        job.abort().await.unwrap();
        rt.shutdown().await.unwrap();
    }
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
            .with_workspace(work)
            .unwrap()
            .with_parallelism(parallelism)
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

        // Background execution must have stopped rather than sealing `Loaded`.
        assert!(matches!(
            job.status().await.unwrap(),
            BulkBuildStatus::Loading | BulkBuildStatus::Preparing
        ));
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
async fn dropping_in_flight_drop_index_abort_and_cleanup_cancels_remaining_txns() {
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

    // 3. `BulkBuildJob::cleanup_with_control`: multi-txn deferred unit cleanup stops on drop.
    {
        let dir = tempfile::tempdir().unwrap();
        let mut clean_cfg = TestConfig::default();
        clean_cfg.capabilities.transactional_clear_range = false;
        clean_cfg.admission_budget.max_mutations = 4;
        let memory = MemoryBackend::with_test_config(clean_cfg);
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
        let work = dir.path().join("work_cleanup");
        fs::create_dir(&work).unwrap();
        let worker = BulkWorkerOptions::new()
            .with_workspace(work.clone())
            .unwrap()
            .with_distributed_workers(2)
            .unwrap()
            .with_txn_limits(4, 2048)
            .unwrap();
        job.run_worker(worker).await.unwrap();

        // Hold shared lock during publish so cleanup returns BulkBuildBusy, leaving both
        // BuildWorkspace and multiple BuildUnit keys for `job.cleanup_with_control`.
        let lock_path = work.join(".ktann-build-lock");
        let shared = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        shared.try_lock_shared().unwrap();
        let idx = job.publish().await.unwrap();
        let id = idx.logical_index_id();
        drop(shared);

        // Commit #1 removes BuildWorkspace; commit #2 removes first BuildUnit batch (max 2).
        gate.commits.store(0, Ordering::SeqCst);
        gate.arm(2);
        let parent = CancellationToken::new();
        let opts = OperationOptions::default().with_cancellation(parent.clone());
        let job_fut = job.clone();
        let mut clean_fut = Box::pin(async move { job_fut.cleanup_with_control(opts).await });
        tokio::select! {
            res = &mut clean_fut => panic!("unexpected early cleanup completion: {res:?}"),
            () = gate.wait() => {}
        }
        drop(clean_fut);
        gate.release.notify_one();
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(gate.commits.load(Ordering::SeqCst), 2);
        assert!(!parent.is_cancelled());
        let unit_range = keys::KeyRange::new(
            keys::build_unit_key(id, 0, 0),
            keys::build_unit_key(id, u8::MAX, u32::MAX),
        );
        let remaining_units = {
            let mut raw = memory.begin_read().await.unwrap();
            raw.scan(
                &unit_range,
                ScanLimits {
                    item_limit: 64,
                    byte_limit: 1 << 20,
                },
            )
            .await
            .unwrap()
            .items()
            .len()
        };
        assert!(
            remaining_units > 0,
            "cancelled cleanup must leave remaining BuildUnit keys for retry"
        );
        job.cleanup().await.unwrap();
        let after_retry = {
            let mut raw = memory.begin_read().await.unwrap();
            raw.scan(
                &unit_range,
                ScanLimits {
                    item_limit: 64,
                    byte_limit: 1 << 20,
                },
            )
            .await
            .unwrap()
            .items()
            .len()
        };
        assert_eq!(after_retry, 0);
        tokio::time::timeout(Duration::from_secs(10), rt.shutdown())
            .await
            .expect("shutdown after cancelled cleanup")
            .unwrap();
    }

    // 4. `Runtime::cleanup_bulk_builds`: multi-workspace loop stops on caller drop.
    {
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
        for i in 0..3_usize {
            let name = format!("ws_clean_{i}");
            let input = InputSnapshot::create(
                &dir.path().join(format!("src_{i}")),
                config(Metric::L2, false),
                1 << 20,
                (0..12_u64).map(|id| Ok(record(id))),
            )
            .unwrap();
            let job = rt
                .start_bulk_build(&name, &input, construction_options())
                .await
                .unwrap();
            let work = dir.path().join(format!("work_{i}"));
            fs::create_dir(&work).unwrap();
            job.run_worker(
                BulkWorkerOptions::new()
                    .with_workspace(work)
                    .unwrap()
                    .with_memory_bytes(8 * 1024)
                    .unwrap(),
            )
            .await
            .unwrap();
            // Drop index directly so its BuildWorkspace record remains for namespace cleanup.
            rt.drop_index(&name).await.unwrap();
        }

        // Commit #1 reclaims workspace 0; pause on commit #2 (workspace 1) so workspace 2 remains.
        gate.commits.store(0, Ordering::SeqCst);
        gate.arm(2);
        let rt_fut = rt.clone();
        let mut page_fut = Box::pin(async move { rt_fut.cleanup_bulk_builds(10, None).await });
        tokio::select! {
            res = &mut page_fut => panic!("unexpected early cleanup_bulk_builds completion: {res:?}"),
            () = gate.wait() => {}
        }
        drop(page_fut);
        gate.release.notify_one();
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(gate.commits.load(Ordering::SeqCst), 2);
        let page = rt.cleanup_bulk_builds(10, None).await.unwrap();
        assert_eq!(page.reclaimed(), 1);
        tokio::time::timeout(Duration::from_secs(10), rt.shutdown())
            .await
            .expect("shutdown after cancelled cleanup_bulk_builds")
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

#[path = "complete.rs"]
mod complete;
