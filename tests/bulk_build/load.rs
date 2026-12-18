//! Transaction fencing, chunk budget bounds, cancellation, and recovery tests for Bulk Build workers.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildStatus, BulkWorkerOptions, Error, ErrorKind, Metric, OperationOptions,
    Record, Result, RuntimeConfig, VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::{
    AdmissionBudget, Backend, CommitStart, HardLimits, Mutation as RawMutation, ReadOps,
    ScanLimits, ScanPage, WriteTxn,
};
use ktann::storage::keys::KeyRange;
use ktann_memory::test_support::{CommitFault, CommitOutcome, TestConfig};
use ktann_memory::{MemoryBackend, MemoryReadTxn, MemoryWriteTxn};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::bulk_driver::{Engine, Faults, load};
use crate::common::{assert_verified, config, construction_options, record, runtime};

pub(crate) const TEST_MAX_TXN_MUTATIONS: usize = 7;
pub(crate) const TEST_MAX_TXN_BYTES: usize = 2048;

pub(crate) async fn reservation<B: Backend>(
    runtime: &Runtime<B>,
    count: u64,
) -> (BulkBuildJob<B>, Arc<Vec<Record>>) {
    let records: Arc<Vec<Record>> = Arc::new((0..count).map(record).collect());
    let job = runtime
        .start_bulk_build("bulk", config(Metric::L2, true))
        .await
        .unwrap();
    (job, records)
}

/// Pauses one chosen commit without sleeps or scheduler assumptions.
#[derive(Default)]
pub(crate) struct Gate {
    pub(crate) remaining: AtomicUsize,
    pub(crate) commits: AtomicUsize,
    /// Successful commits since the last completed `sync_commits` barrier.
    pub(crate) unsynced: AtomicUsize,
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
    type BulkRun = <MemoryBackend as Backend>::BulkRun;
    type BulkRunWriter<'a> = <MemoryBackend as Backend>::BulkRunWriter<'a>;

    fn hard_limits(&self) -> HardLimits {
        self.memory.hard_limits()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.memory.admission_budget()
    }

    async fn sync_commits(&self) -> ktann::api::Result<()> {
        let unsynced = self.gate.unsynced.load(Ordering::SeqCst);
        self.memory.sync_commits().await?;
        self.gate.unsynced.fetch_sub(unsynced, Ordering::SeqCst);
        Ok(())
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        self.memory.begin_bulk_run()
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
    type BulkRun = <MemoryBackend as Backend>::BulkRun;

    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        self.inner.protect(keys)
    }

    fn protect_range(&mut self, range: &KeyRange) -> Result<()> {
        self.inner.protect_range(range)
    }

    async fn get_for_update(&mut self, k: Bytes) -> Result<Option<Bytes>> {
        self.inner.get_for_update(k).await
    }

    async fn batch_get_for_update(&mut self, k: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.inner.batch_get_for_update(k).await
    }

    async fn batch_mutate(&mut self, m: Vec<RawMutation>) -> Result<()> {
        self.inner.batch_mutate(m).await
    }

    async fn ingest_bulk_run(&mut self, run: &Self::BulkRun) -> Result<()> {
        self.inner.ingest_bulk_run(run).await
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
            self.gate.unsynced.fetch_add(1, Ordering::SeqCst);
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
            let (job, records) = reservation(&rt, 19).await;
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
            let result = load(&job, Arc::clone(&records), construction_options(), &opts).await;
            let receipts = if at_claim && fault != CommitFault::Abort {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::CommitOutcomeUnknown);
                let reopened = rt.open_bulk_build("bulk").await.unwrap();
                load(&reopened, records, construction_options(), &opts)
                    .await
                    .unwrap()
            } else {
                result.unwrap()
            };
            assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);

            // Every committed transaction respects the configured mutation and byte bounds.
            for h in memory
                .history()
                .iter()
                .filter(|h| h.outcome == CommitOutcome::Committed)
            {
                assert!(h.mutations <= opts.max_txn_mutations());
                assert!(h.mutation_bytes <= opts.max_txn_bytes());
            }
            let index = job.publish(receipts).await.unwrap();
            assert_verified(&index, Some(19)).await;
            rt.shutdown().await.unwrap();
        }
    }
}

/// Every Build Unit makes the chunks it committed durable (`Backend::sync_commits`)
/// before returning its receipt, since chunk commits may be acknowledged earlier.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_unit_syncs_its_commits_before_returning_a_receipt() {
    let gate = Arc::new(Gate::default());
    let rt = Runtime::new(
        Gated {
            memory: MemoryBackend::new(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, records) = reservation(&rt, 73).await;
    let options = BulkWorkerOptions::new()
        .with_parallelism(1)
        .unwrap()
        .with_txn_limits(TEST_MAX_TXN_MUTATIONS, TEST_MAX_TXN_BYTES)
        .unwrap();
    let engine = Engine {
        workers: vec![job.clone()],
        records,
        build_options: construction_options(),
        options: vec![options],
    };
    let (prepared, grant, _initial_receipts) = engine.load(Faults::default()).await.unwrap();
    // Re-run each unit alone (bumping `UnitAttempt` to 2) so the barrier observed after
    // it returns covers exactly its own commits.
    let mut receipts = Vec::with_capacity(prepared.map.units().len());
    for unit in 0..prepared.map.units().len() as u32 {
        let before = gate.commits.load(Ordering::SeqCst);
        let out = engine.run_unit(&prepared, &grant, unit, 0).await.unwrap();
        assert_eq!(out.receipt.attempt(), 2);
        assert!(gate.commits.load(Ordering::SeqCst) > before, "unit {unit}");
        assert_eq!(gate.unsynced.load(Ordering::SeqCst), 0, "unit {unit}");
        receipts.push(out.receipt);
    }
    assert_verified(&job.publish(receipts).await.unwrap(), Some(73)).await;
    rt.shutdown().await.unwrap();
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
    let (job, records) = reservation(&rt, 19).await;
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
    let worker_job = job.with_operation(ctrl);
    let opts_c = opts.clone();
    let recs_c = Arc::clone(&records);
    let pending = tokio::spawn(async move {
        worker_job
            .complete(
                super::common::record_stream(recs_c),
                construction_options(),
                opts_c,
            )
            .await
    });
    gate.wait().await;
    cancel.cancel();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::Cancelled
    );

    let reopened = rt.open_bulk_build("bulk").await.unwrap();
    let index = reopened
        .complete(
            super::common::record_stream(records),
            construction_options(),
            opts,
        )
        .await
        .unwrap();
    assert_verified(&index, Some(19)).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failing_record_stream_fails_closed_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt = runtime(memory);
    let (job, records) = reservation(&rt, 19).await;

    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let opts = BulkWorkerOptions::new().with_workspace(work).unwrap();
    assert_eq!(
        job.complete(
            move || {
                let recs = Arc::clone(&records);
                (0..5)
                    .map(move |i| Ok(recs[i].clone()))
                    .chain(std::iter::once(Err(Error::new(ErrorKind::Corruption))))
            },
            construction_options(),
            opts,
        )
        .await
        .unwrap_err()
        .kind(),
        ErrorKind::Corruption
    );
    // Stream errors surface before any claim or write.
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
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
        let (job, records) = reservation(&rt, 40).await;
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
        let fut_recs = Arc::clone(&records);
        let mut worker_fut = Box::pin(async move {
            fut_job
                .complete(
                    super::common::record_stream(fut_recs),
                    construction_options(),
                    fut_opts,
                )
                .await
        });
        tokio::select! {
            res = &mut worker_fut => panic!("unexpected early completion: {res:?}"),
            () = gate.wait() => {}
        }
        drop(worker_fut);
        gate.release.notify_one();
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Background execution must have stopped rather than publishing, and the
        // cancelled attempt removes its private spill directory.
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
        tokio::time::timeout(Duration::from_secs(10), async {
            while fs::read_dir(&work).unwrap().next().is_some() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("cancelled attempt removes its spill directory");
        let index = job
            .complete(
                super::common::record_stream(records),
                construction_options(),
                opts,
            )
            .await
            .unwrap();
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
