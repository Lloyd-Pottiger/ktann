//! Complete worker, publication, fencing, and spill-scratch reclamation tests.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use ktann::api::{
    BulkBuildStatus, BulkWorkerOptions, ErrorKind, GetOptions, LocalGraphConfig, Metric, Mutation,
    PayloadProjection, Result, RuntimeConfig, SearchRequest,
};
use ktann::bulk::InputSnapshot;
use ktann::runtime::Runtime;
use ktann::storage::backend::{
    AdmissionBudget, Backend, Capabilities, HardLimits, ReadOps, ReadTxn, ScanLimits, ScanPage,
};
use ktann::storage::keys::KeyRange;
use ktann_memory::test_support::{CommitFault, TestConfig};
use ktann_memory::{MemoryBackend, MemoryReadTxn, MemoryWriteTxn};

use crate::bulk_driver::load;
use crate::common::{assert_verified, config, construction_options, record, runtime};
use crate::load::{Gate, Gated, TEST_MAX_TXN_BYTES, TEST_MAX_TXN_MUTATIONS, reservation};

fn worker_options(dir: &tempfile::TempDir) -> BulkWorkerOptions {
    let root = dir.path().join("work");
    if !root.exists() {
        fs::create_dir(&root).unwrap();
    }
    BulkWorkerOptions::new()
        .with_workspace(root)
        .unwrap()
        .with_parallelism(2)
        .unwrap()
        .with_memory_bytes(8 * 1024 * 1024)
        .unwrap()
        .with_scratch_bytes(64 * 1024 * 1024)
        .unwrap()
        .with_txn_limits(TEST_MAX_TXN_MUTATIONS, TEST_MAX_TXN_BYTES)
        .unwrap()
}

fn artifact_directories(root: &std::path::Path) -> usize {
    fs::read_dir(root)
        .unwrap()
        .map(|x| x.unwrap())
        .filter(|x| x.file_type().unwrap().is_dir())
        .count()
}

fn gated_runtime() -> (MemoryBackend, Arc<Gate>, Runtime<Gated>) {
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
    (memory, gate, rt)
}

/// Counts serving-data (`0x01..=0x04`) scans issued through [`ScanCountingBackend`].
#[derive(Clone, Default)]
struct ScanCounters {
    serving_scans: Arc<AtomicUsize>,
}

#[derive(Clone)]
struct ScanCountingBackend {
    inner: MemoryBackend,
    counters: ScanCounters,
}

struct ScanCountingReadTxn {
    inner: MemoryReadTxn,
    counters: ScanCounters,
}

impl ReadOps for ScanCountingReadTxn {
    async fn get(&mut self, k: Bytes) -> Result<Option<Bytes>> {
        self.inner.get(k).await
    }

    async fn batch_get(&mut self, k: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.inner.batch_get(k).await
    }

    async fn scan(&mut self, r: &KeyRange, l: ScanLimits) -> Result<ScanPage> {
        if r.start().len() >= 10 && r.start()[0] == 0x01 && (1..=4).contains(&r.start()[9]) {
            self.counters.serving_scans.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.scan(r, l).await
    }

    async fn batch_scan(&mut self, r: &[KeyRange], l: ScanLimits) -> Result<Vec<ScanPage>> {
        self.inner.batch_scan(r, l).await
    }
}

impl ReadTxn for ScanCountingReadTxn {}

impl Backend for ScanCountingBackend {
    type ReadTxn<'a> = ScanCountingReadTxn;
    type WriteTxn<'a> = MemoryWriteTxn<'a>;

    fn hard_limits(&self) -> HardLimits {
        self.inner.hard_limits()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.inner.admission_budget()
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    async fn begin_read(&self) -> Result<ScanCountingReadTxn> {
        Ok(ScanCountingReadTxn {
            inner: self.inner.begin_read().await?,
            counters: self.counters.clone(),
        })
    }

    async fn begin_write(&self) -> Result<MemoryWriteTxn<'_>> {
        self.inner.begin_write().await
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn build_publish_reopen_and_online_mutations_are_complete() {
    for count in [0, 73] {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::new();
        let first = runtime(memory.clone());
        let (job, input) = reservation(&first, &dir, count).await;
        let opts = worker_options(&dir);
        // The driver crashes after every unit committed but before publication.
        let receipts = load(&job, &input, &opts).await.unwrap();
        let id = job.logical_index_id();
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Loading);
        fs::rename(
            dir.path().join("source"),
            dir.path().join("relocated-source"),
        )
        .unwrap();
        first.shutdown().await.unwrap();

        let rt = runtime(memory.clone());
        let job = rt.open_bulk_build("bulk").await.unwrap();
        // Publication needs only the receipts, not the source.
        job.publish(receipts).await.unwrap();
        let index = job.complete(opts.clone()).await.unwrap();
        assert_eq!(index.logical_index_id(), id);
        assert_eq!(
            index.config().local_graph(),
            Some(LocalGraphConfig::default())
        );
        let reopened = rt.open_index("bulk").await.unwrap();
        assert_eq!(reopened.logical_index_id(), id);
        let hits = reopened
            .search(SearchRequest::new(record(0).vector().to_vec(), 1).unwrap())
            .await
            .unwrap();
        assert_eq!(hits.hits.len(), usize::from(count != 0));
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Published);
        assert_eq!(
            rt.open_bulk_build("bulk").await.unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            job.abort().await.unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
        assert!(dir.path().join("relocated-source/manifest.bin").exists());
        assert_verified(&index, Some(count)).await;

        for n in 0..count {
            let expected = record(n);
            let actual = index
                .get(expected.id().clone(), GetOptions::default().with_payload())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(actual.vector(), expected.vector());
            assert_eq!(
                actual.payload(),
                &expected
                    .payload()
                    .cloned()
                    .map_or(PayloadProjection::Absent, PayloadProjection::Present)
            );
        }
        index
            .batch_mutate(vec![
                Mutation::Insert(record(999)),
                Mutation::Upsert(record(1000)),
            ])
            .await
            .unwrap();
        assert!(
            index
                .get(record(999).id().clone(), GetOptions::default())
                .await
                .unwrap()
                .is_some()
        );
        assert_eq!(
            job.publish(Vec::new()).await.unwrap().logical_index_id(),
            id
        );
        rt.drop_index("bulk").await.unwrap();
        let replacement = rt
            .create_index("bulk", config(Metric::L2, true))
            .await
            .unwrap();
        assert_ne!(replacement.logical_index_id(), id);
        assert_eq!(
            job.publish(Vec::new()).await.unwrap_err().kind(),
            ErrorKind::IndexNotFound
        );
        rt.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_during_worker_execution_fences_writes_and_reclaims_workspace() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, _) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir).with_parallelism(1).unwrap();
    gate.arm(2);
    let worker = job.clone();
    let args = opts.clone();
    let pending = tokio::spawn(async move { worker.complete(args).await });
    gate.wait().await;
    job.abort().await.unwrap();
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Aborted);
    gate.release.notify_one();
    assert!(matches!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::IndexNotFound | ErrorKind::IndexDropping
    ));
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    assert!(dir.path().join("source/manifest.bin").exists());
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_outcomes_at_publication_are_idempotent() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownApplied,
        CommitFault::UnknownNotApplied,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::with_test_config(TestConfig::default());
        let rt = runtime(memory.clone());
        let (job, input) = reservation(&rt, &dir, 19).await;
        let receipts = load(&job, &input, &worker_options(&dir)).await.unwrap();
        memory.set_fault_plan(vec![fault]).unwrap();
        let index = job.publish(receipts).await.unwrap();
        assert_verified(&index, None).await;
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Published);
        rt.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_claim_and_chunk_unknown_outcomes_recover() {
    for fault in [CommitFault::UnknownApplied, CommitFault::UnknownNotApplied] {
        for position in [0, 1, 2] {
            let dir = tempfile::tempdir().unwrap();
            let memory = MemoryBackend::with_test_config(TestConfig::default());
            let rt = runtime(memory.clone());
            let (job, input) = reservation(&rt, &dir, 19).await;
            let opts = worker_options(&dir).with_parallelism(1).unwrap();
            let mut plan = vec![CommitFault::Normal; position];
            plan.push(fault);
            memory.set_fault_plan(plan).unwrap();
            let first = load(&job, &input, &opts).await;
            let receipts = if position == 0 {
                assert_eq!(first.unwrap_err().kind(), ErrorKind::CommitOutcomeUnknown);
                load(&job, &input, &opts).await.unwrap()
            } else {
                first.unwrap()
            };
            let index = job.publish(receipts).await.unwrap();
            assert_verified(&index, None).await;
            rt.shutdown().await.unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_wins_against_a_prepared_publication_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, input) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir);
    let receipts = load(&job, &input, &opts).await.unwrap();
    gate.arm(1); // hold the activation commit
    let publisher = job.clone();
    let pending = tokio::spawn(async move { publisher.publish(receipts).await });
    gate.wait().await;
    job.abort().await.unwrap();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::IndexNotFound
    );
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Aborted);
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preparation_failure_is_not_persisted_and_removes_spill_scratch() {
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let (job, _) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir)
        .with_memory_bytes(8 * 1024)
        .unwrap()
        .with_scratch_bytes(100)
        .unwrap();
    assert_eq!(
        job.complete(opts.clone()).await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    // A pure-stage failure is returned to the driver; nothing was claimed or written.
    assert_eq!(
        rt.open_bulk_build("bulk")
            .await
            .unwrap()
            .status()
            .await
            .unwrap(),
        BulkBuildStatus::Preparing
    );
    assert_eq!(
        job.publish(Vec::new()).await.unwrap_err().kind(),
        ErrorKind::BulkBuildBusy
    );
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    job.abort().await.unwrap();
    assert!(dir.path().join("source/manifest.bin").exists());
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_publishers_resolve_the_same_active_identity() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, input) = reservation(&rt, &dir, 19).await;
    let receipts = load(&job, &input, &worker_options(&dir)).await.unwrap();
    gate.arm(1);
    let (other, other_receipts) = (job.clone(), receipts.clone());
    let pending = tokio::spawn(async move { other.publish(other_receipts).await });
    gate.wait().await;
    let first = job.publish(receipts).await.unwrap();
    gate.release.notify_one();
    assert_eq!(
        first.logical_index_id(),
        pending.await.unwrap().unwrap().logical_index_id()
    );
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_worker_takeover_fences_stale_writer_lanes() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, input) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir).with_parallelism(1).unwrap();
    gate.arm(2);
    let (old, old_input, old_opts) = (job.clone(), input.clone(), opts.clone());
    let pending = tokio::spawn(async move { load(&old, &old_input, &old_opts).await });
    gate.wait().await;
    let receipts = load(&job, &input, &opts).await.unwrap();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::BulkBuildSuperseded
    );
    assert_verified(&job.publish(receipts).await.unwrap(), None).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn premature_publish_does_not_fail_an_in_progress_load() {
    for commit in [1, 2, 3] {
        let dir = tempfile::tempdir().unwrap();
        let (_, gate, rt) = gated_runtime();
        let (job, input) = reservation(&rt, &dir, 19).await;
        assert_eq!(
            job.publish(Vec::new()).await.unwrap_err().kind(),
            ErrorKind::BulkBuildBusy
        );
        let opts = worker_options(&dir).with_parallelism(1).unwrap();
        gate.arm(commit);
        let (worker, worker_input) = (job.clone(), input.clone());
        let pending = tokio::spawn(async move { load(&worker, &worker_input, &opts).await });
        gate.wait().await;
        // Before the claim commits nothing is claimed; afterwards the receipts are missing.
        assert_eq!(
            job.publish(Vec::new()).await.unwrap_err().kind(),
            if commit == 1 {
                ErrorKind::BulkBuildBusy
            } else {
                ErrorKind::InvalidArgument
            }
        );
        assert!(!matches!(
            job.status().await.unwrap(),
            BulkBuildStatus::Failed { .. }
        ));
        gate.release.notify_one();
        let receipts = pending.await.unwrap().unwrap();
        assert_verified(&job.publish(receipts).await.unwrap(), None).await;
        rt.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn complete_resumes_after_concurrent_publication_and_reclaimed_paths() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, _) = reservation(&rt, &dir, 73).await;
    let options = worker_options(&dir).with_parallelism(1).unwrap();
    gate.arm(1);
    let (worker, first_options) = (job.clone(), options.clone());
    let pending = tokio::spawn(async move { worker.complete(first_options).await });
    gate.wait().await;
    let first = job.complete(options.clone()).await.unwrap();
    gate.release.notify_one();
    assert_eq!(
        first.logical_index_id(),
        pending.await.unwrap().unwrap().logical_index_id()
    );
    fs::remove_dir_all(dir.path().join("source")).unwrap();
    fs::remove_dir_all(options.workspace().unwrap()).unwrap();
    let recovered = job.complete(options).await.unwrap();
    assert_eq!(recovered.logical_index_id(), first.logical_index_id());
    assert_verified(&recovered, Some(73)).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unkeyed_build_reports_real_stage_metrics_and_reuses_published_index() {
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config(Metric::Cosine, false),
        4_000_000,
        (0..73).rev().map(|id| Ok(record(id))),
    )
    .unwrap();
    let job = rt
        .start_bulk_build("bulk", &input, construction_options())
        .await
        .unwrap();
    let opts = worker_options(&dir);
    let (index, report) = job
        .complete_with_report(opts.clone(), Default::default())
        .await
        .unwrap();
    assert!(!report.ingest().is_zero() && !report.construct().is_zero());
    assert!(!report.emit().is_zero() && !report.publish().is_zero());
    assert!(report.in_memory_mode() && report.scratch_written_bytes() == 0);
    assert_eq!((report.records(), report.trees()), (73, 1));
    assert_eq!(report.rotation_seed(), job.index_manifest().rotation_seed());

    let (_, reused) = job
        .complete_with_report(opts, Default::default())
        .await
        .unwrap();
    assert!(reused.ingest().is_zero() && reused.construct().is_zero() && reused.emit().is_zero());
    assert_verified(&index, Some(73)).await;

    for id in 0..3 {
        let expected = record(id);
        let stored = index
            .get(expected.id().clone(), GetOptions::default().with_payload())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.vector(), expected.vector());
        assert_eq!(stored.fields(), expected.fields());
    }
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn publication_does_not_read_back_serving_data() {
    let dir = tempfile::tempdir().unwrap();
    let counters = ScanCounters::default();
    let rt = Runtime::new(
        ScanCountingBackend {
            inner: MemoryBackend::new(),
            counters: counters.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&rt, &dir, 73).await;
    let index = job.complete(worker_options(&dir)).await.unwrap();
    assert_eq!(counters.serving_scans.load(Ordering::SeqCst), 0);
    assert_verified(&index, Some(73)).await;
    rt.shutdown().await.unwrap();
}

/// A heavy tree with more leaves than one upper-tree plan may hold in `memory_bytes` plans
/// level 2 per Coarse Shard group; the deeper tree must verify and keep every record reachable.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn memory_bounded_upper_tree_plans_level2_per_shard_group() {
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config(Metric::L2, false),
        1 << 20,
        (0..1_500).map(|id| Ok(record(id))),
    )
    .unwrap();
    let job = rt
        .start_bulk_build("grouped", &input, construction_options())
        .await
        .unwrap();
    // 8 KiB allows ~26 resident leaf centroids per plan, far below this tree's leaves.
    let opts = worker_options(&dir).with_memory_bytes(8 * 1024).unwrap();
    let (index, report) = job
        .complete_with_report(opts.clone(), Default::default())
        .await
        .unwrap();
    assert!(!report.in_memory_mode());
    assert_eq!((report.records(), report.trees()), (1_500, 1));
    assert_verified(&index, Some(1_500)).await;
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);

    let options = ktann::api::SearchOptions::default()
        .with_leaf_beam_size(4_096)
        .unwrap();
    for id in (0..1_500).step_by(97) {
        let hits = index
            .search(
                SearchRequest::new(record(id).vector().to_vec(), 1)
                    .unwrap()
                    .with_options(options),
            )
            .await
            .unwrap()
            .hits;
        assert_eq!(hits[0].id(), record(id).id());
    }
    rt.shutdown().await.unwrap();
}
