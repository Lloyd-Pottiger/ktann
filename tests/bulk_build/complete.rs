//! Complete worker, multi-worker collaboration, publication, and reclamation tests.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildOptions, BulkBuildStatus, BulkWorkerOptions, ErrorKind, GetOptions,
    LocalGraphConfig, LogicalIndexId, Metric, Mutation, OperationOptions, PayloadProjection,
    Result, RuntimeConfig, SearchRequest,
};
use ktann::bulk::InputSnapshot;
use ktann::runtime::Runtime;
use ktann::storage::ReadLogicalTxn;
use ktann::storage::backend::{
    AdmissionBudget, Backend, Capabilities, HardLimits, ReadOps, ReadTxn, ScanLimits, ScanPage,
    WriteTxn,
};
use ktann::storage::keys::{self, KeyRange, LogicalKey};
use ktann::storage::values::{BuildState, BuildUnit, PersistentValue, ValueCodec, VectorRecord};
use ktann_memory::test_support::{CommitFault, TestConfig};
use ktann_memory::{MemoryBackend, MemoryReadTxn, MemoryWriteTxn};
use tokio_util::sync::CancellationToken;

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

async fn start_l2_build<B: Backend>(
    rt: &Runtime<B>,
    dir: &tempfile::TempDir,
    name: &str,
    count: u64,
) -> BulkBuildJob<B> {
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config(Metric::L2, true),
        1024 * 1024,
        (0..count).map(|id| Ok(record(id))),
    )
    .unwrap();
    rt.start_bulk_build(name, &input, construction_options())
        .await
        .unwrap()
}

async fn reset_build_state_reserved<B: Backend>(memory: &MemoryBackend, job: &BulkBuildJob<B>) {
    let mut wtxn = memory.begin_write().await.unwrap();
    let reserved = ValueCodec::bootstrap()
        .encode(&PersistentValue::BuildState(Box::new(
            BuildState::reserved(job.descriptor().clone()),
        )))
        .unwrap();
    wtxn.put(
        Bytes::from(keys::build_state_key(job.logical_index_id())),
        Bytes::from(reserved),
    )
    .await
    .unwrap();
    wtxn.commit().await.unwrap();
}

async fn set_build_phase(memory: &MemoryBackend, id: LogicalIndexId, phase: u8) {
    let state_key = Bytes::from(keys::build_state_key(id));
    let mut rtxn = memory.begin_read().await.unwrap();
    let mut raw = rtxn.get(state_key.clone()).await.unwrap().unwrap().to_vec();
    drop(rtxn);
    // Descriptor prefix: tag(1) + len(4) + source + len(4) + input(90) + sample_items(8)
    // + refinement_rounds(1).
    let source_len = u32::from_be_bytes(raw[1..5].try_into().unwrap()) as usize;
    raw[1 + 4 + source_len + 4 + 90 + 8 + 1] = phase;
    let mut wtxn = memory.begin_write().await.unwrap();
    wtxn.put(state_key, Bytes::from(raw)).await.unwrap();
    wtxn.commit().await.unwrap();
}

#[derive(Clone, Default)]
struct ScanCounters {
    serving_scans: Arc<AtomicUsize>,
    unit_scans: Arc<AtomicUsize>,
    unit_batch_get_keys: Arc<AtomicUsize>,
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
        let unit_keys = k
            .iter()
            .filter(|key| key.len() >= 10 && key[0] == 0x01 && key[9] == 0x06)
            .count();
        if unit_keys > 0 {
            self.counters
                .unit_batch_get_keys
                .fetch_add(unit_keys, Ordering::SeqCst);
        }
        self.inner.batch_get(k).await
    }

    async fn scan(&mut self, r: &KeyRange, l: ScanLimits) -> Result<ScanPage> {
        if r.start().len() >= 10 && r.start()[0] == 0x01 {
            match r.start()[9] {
                1..=4 => {
                    self.counters.serving_scans.fetch_add(1, Ordering::SeqCst);
                }
                6 => {
                    self.counters.unit_scans.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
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
async fn build_publish_reopen_cleanup_and_online_mutations_are_complete() {
    for count in [0, 73] {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::new();
        let first = runtime(memory.clone());
        let (job, _) = reservation(&first, &dir, count).await;
        let opts = worker_options(&dir);
        job.run_worker(opts.clone()).await.unwrap();
        let id = job.logical_index_id();
        assert!(matches!(
            job.status().await.unwrap(),
            BulkBuildStatus::Loaded { .. }
        ));
        fs::rename(
            dir.path().join("source"),
            dir.path().join("relocated-source"),
        )
        .unwrap();
        first.shutdown().await.unwrap();

        let rt = runtime(memory.clone());
        let job = rt.open_bulk_build("bulk").await.unwrap();
        job.run_worker(opts.clone()).await.unwrap(); // sealed Loaded survives source relocation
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
        assert_eq!(job.publish().await.unwrap().logical_index_id(), id);
        job.cleanup().await.unwrap();
        rt.drop_index("bulk").await.unwrap();
        let replacement = rt
            .create_index("bulk", config(Metric::L2, true))
            .await
            .unwrap();
        assert_ne!(replacement.logical_index_id(), id);
        assert_eq!(
            job.publish().await.unwrap_err().kind(),
            ErrorKind::IndexNotFound
        );
        rt.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sealed_backend_damage_is_terminal_and_cannot_publish() {
    for damage in ["extra", "missing", "different"] {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::new();
        let rt = runtime(memory.clone());
        let (job, _) = reservation(&rt, &dir, 19).await;
        let opts = worker_options(&dir).with_validate_before_activate(true);
        job.run_worker(opts.clone()).await.unwrap();

        let mut txn = memory.begin_write().await.unwrap();
        let target_id = record(if damage == "extra" { 999 } else { 0 }).id().clone();
        let key = Bytes::from(keys::record_key(job.logical_index_id(), &target_id).unwrap());
        if damage == "missing" {
            txn.delete(key).await.unwrap();
        } else {
            let payload = ValueCodec::for_index(job.index_manifest())
                .encode(&PersistentValue::VectorRecord(VectorRecord::new(
                    target_id,
                    record(999).vector().to_vec(),
                    record(999).fields().to_vec(),
                )))
                .unwrap();
            txn.put(key, Bytes::from(payload)).await.unwrap();
        }
        txn.commit().await.unwrap();

        assert_eq!(
            job.complete(opts.clone()).await.unwrap_err().kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            job.status().await.unwrap(),
            BulkBuildStatus::Failed {
                kind: ErrorKind::Corruption
            }
        );
        assert_eq!(
            rt.open_index("bulk").await.unwrap_err().kind(),
            ErrorKind::IndexBuilding
        );
        assert_eq!(
            job.run_worker(opts.clone()).await.unwrap_err().kind(),
            ErrorKind::Corruption
        );
        job.abort().await.unwrap();
        assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
        rt.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_validation_reuses_slices_and_rejects_worker_takeover() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, _) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir);
    let opts_val = opts.clone().with_validate_before_activate(true);
    job.run_worker(opts_val.clone()).await.unwrap();

    gate.arm(2);
    let worker = job.clone();
    let cancellation = CancellationToken::new();
    let control = OperationOptions::default().with_cancellation(cancellation.clone());
    let pending =
        tokio::spawn(async move { worker.complete_with_control(opts_val, control).await });
    gate.wait().await;
    assert_eq!(
        job.run_worker(opts.clone()).await.unwrap_err().kind(),
        ErrorKind::BulkBuildSuperseded
    );
    cancellation.cancel();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::Cancelled
    );
    assert!(matches!(
        job.status().await.unwrap(),
        BulkBuildStatus::Validating { .. }
    ));

    let index = rt
        .open_bulk_build("bulk")
        .await
        .unwrap()
        .complete(opts)
        .await
        .unwrap();
    assert_verified(&index, None).await;
    rt.shutdown().await.unwrap();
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
    let pending = tokio::spawn(async move { worker.run_worker(args).await });
    gate.wait().await;
    job.abort().await.unwrap();
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Aborted);
    gate.release.notify_one();
    assert!(matches!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::IndexNotFound | ErrorKind::IndexDropping
    ));
    let report = rt.cleanup_bulk_builds(10, None).await.unwrap();
    assert!(report.reclaimed() <= 1 && report.pending() == 0);
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    assert!(dir.path().join("source/manifest.bin").exists());
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_outcomes_at_sealing_proof_and_publication_are_idempotent() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownApplied,
        CommitFault::UnknownNotApplied,
    ] {
        for point in [0, 1, 2] {
            let dir = tempfile::tempdir().unwrap();
            let memory = MemoryBackend::with_test_config(TestConfig::default());
            let rt = runtime(memory.clone());
            let (job, _) = reservation(&rt, &dir, 19).await;
            let opts = worker_options(&dir).with_validate_before_activate(true);
            job.run_worker(opts.clone()).await.unwrap();
            let mut plan = vec![CommitFault::Normal; point];
            plan.push(fault);
            memory.set_fault_plan(plan).unwrap();
            let index = job.complete(opts).await.unwrap();
            assert_verified(&index, None).await;
            assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Published);
            rt.shutdown().await.unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_claim_and_chunk_unknown_outcomes_recover() {
    for fault in [CommitFault::UnknownApplied, CommitFault::UnknownNotApplied] {
        for position in [0, 1, 2] {
            let dir = tempfile::tempdir().unwrap();
            let memory = MemoryBackend::with_test_config(TestConfig::default());
            let rt = runtime(memory.clone());
            let (job, _) = reservation(&rt, &dir, 19).await;
            let opts = worker_options(&dir).with_parallelism(1).unwrap();
            let mut plan = vec![CommitFault::Normal; position];
            plan.push(fault);
            memory.set_fault_plan(plan).unwrap();
            let first = job.run_worker(opts.clone()).await;
            if position == 0 {
                assert_eq!(first.unwrap_err().kind(), ErrorKind::CommitOutcomeUnknown);
                job.run_worker(opts.clone()).await.unwrap();
            } else {
                first.unwrap();
            }
            let index = job.publish().await.unwrap();
            assert_verified(&index, None).await;
            assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
            rt.shutdown().await.unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_wins_against_a_prepared_publication_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, _) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir).with_validate_before_activate(true);
    job.run_worker(opts.clone()).await.unwrap();
    gate.arm(3); // begin_validation + 1 validation slice -> hold activate commit
    let publisher = job.clone();
    let pub_opts = opts.clone();
    let pending = tokio::spawn(async move { publisher.complete(pub_opts).await });
    gate.wait().await;
    job.abort().await.unwrap();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::IndexNotFound
    );
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Aborted);
    rt.cleanup_bulk_builds(10, None).await.unwrap();
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preparation_failure_is_durable_and_partial_files_are_owned_until_abort() {
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let (job, _) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir)
        .with_memory_bytes(8 * 1024)
        .unwrap()
        .with_scratch_bytes(100)
        .unwrap();
    assert_eq!(
        job.run_worker(opts.clone()).await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        rt.open_bulk_build("bulk")
            .await
            .unwrap()
            .status()
            .await
            .unwrap(),
        BulkBuildStatus::Failed {
            kind: ErrorKind::LimitExceeded
        }
    );
    assert_eq!(
        job.publish().await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 1);
    job.abort().await.unwrap();
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    assert!(dir.path().join("source/manifest.bin").exists());
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cleanup_outcome_unknown_and_pagination_are_recoverable_after_drop() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let rt = runtime(memory.clone());
    let (job, _) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir).with_memory_bytes(8 * 1024).unwrap();
    job.run_worker(opts.clone()).await.unwrap();
    rt.drop_index("bulk").await.unwrap();
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 1);
    memory
        .set_fault_plan(vec![CommitFault::UnknownApplied])
        .unwrap();
    let page = rt.cleanup_bulk_builds(1, None).await.unwrap();
    assert_eq!((page.reclaimed(), page.pending()), (1, 0));
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    assert_eq!(
        rt.cleanup_bulk_builds(1, page.next())
            .await
            .unwrap()
            .reclaimed(),
        0
    );
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_publishers_resolve_the_same_active_identity() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, _) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir).with_validate_before_activate(true);
    job.run_worker(opts.clone()).await.unwrap();
    gate.arm(2);
    let other = job.clone();
    let pending = tokio::spawn(async move { other.complete(opts).await });
    gate.wait().await;
    let first = job.publish().await.unwrap();
    gate.release.notify_one();
    assert_eq!(
        first.logical_index_id(),
        pending.await.unwrap().unwrap().logical_index_id()
    );
    job.cleanup().await.unwrap();
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_worker_takeover_fences_stale_writer_lanes() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, _) = reservation(&rt, &dir, 19).await;
    let opts = worker_options(&dir).with_parallelism(1).unwrap();
    gate.arm(2);
    let (old, old_opts) = (job.clone(), opts.clone());
    let pending = tokio::spawn(async move { old.run_worker(old_opts).await });
    gate.wait().await;
    job.run_worker(opts).await.unwrap();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::BulkBuildSuperseded
    );
    assert_verified(&job.publish().await.unwrap(), None).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn premature_publish_does_not_fail_an_in_progress_load() {
    for commit in [1, 2, 3] {
        let dir = tempfile::tempdir().unwrap();
        let (_, gate, rt) = gated_runtime();
        let (job, _) = reservation(&rt, &dir, 19).await;
        assert_eq!(
            job.publish().await.unwrap_err().kind(),
            ErrorKind::BulkBuildBusy
        );
        let opts = worker_options(&dir).with_parallelism(1).unwrap();
        gate.arm(commit);
        let worker = job.clone();
        let pending = tokio::spawn(async move { worker.run_worker(opts).await });
        gate.wait().await;
        assert_eq!(
            job.publish().await.unwrap_err().kind(),
            ErrorKind::BulkBuildBusy
        );
        assert!(!matches!(
            job.status().await.unwrap(),
            BulkBuildStatus::Failed { .. }
        ));
        gate.release.notify_one();
        pending.await.unwrap().unwrap();
        assert_verified(&job.publish().await.unwrap(), None).await;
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
async fn single_worker_caller_validates_loaded_collaborative_build_under_leases() {
    let dir = tempfile::tempdir().unwrap();
    let (memory, gate, rt) = gated_runtime();
    let (job, _) = reservation(&rt, &dir, 19).await;
    let single = worker_options(&dir).with_validate_before_activate(true);
    job.run_worker(single.clone().with_distributed_workers(2).unwrap())
        .await
        .unwrap();

    // Commit 1 freezes `Validating`; commit 2 claims the only slice. The persisted
    // collaborative workspace, not the caller's `distributed_workers = 1`, selects leases.
    gate.arm(3);
    let worker = job.clone();
    let pending = tokio::spawn(async move { worker.complete(single).await });
    gate.wait().await;
    let unit = ReadLogicalTxn::bootstrap(memory.begin_read().await.unwrap())
        .get(LogicalKey::BuildUnit {
            index: job.logical_index_id(),
            stage: 40,
            unit: 0,
        })
        .await
        .unwrap();
    assert!(
        matches!(&unit, Some(PersistentValue::BuildUnit(u)) if matches!(**u, BuildUnit::Leased { .. })),
        "{unit:?}"
    );
    gate.release.notify_one();
    assert_verified(&pending.await.unwrap().unwrap(), None).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completed_validation_publishes_without_workspace_files() {
    let dir = tempfile::tempdir().unwrap();
    let (memory, gate, rt) = gated_runtime();
    let (job, _) = reservation(&rt, &dir, 0).await;
    let options = worker_options(&dir);
    let options_val = options.clone().with_validate_before_activate(true);
    job.run_worker(options_val.clone()).await.unwrap();

    gate.arm(3); // registration + 1 validation slice precede activation
    let worker = job.clone();
    let cancellation = CancellationToken::new();
    let control = OperationOptions::default().with_cancellation(cancellation.clone());
    let pending =
        tokio::spawn(async move { worker.complete_with_control(options_val, control).await });
    gate.wait().await;
    memory.set_fault_plan(vec![CommitFault::Abort]).unwrap();
    cancellation.cancel();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::Cancelled
    );
    assert!(matches!(
        job.status().await.unwrap(),
        BulkBuildStatus::Validating { .. }
    ));
    for entry in fs::read_dir(options.workspace().unwrap()).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            fs::remove_dir_all(entry.path()).unwrap();
        }
    }
    assert_verified(&job.complete(options).await.unwrap(), None).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn collaborative_workers_execute_disjoint_units_and_reclaim_crashed_leases() {
    let dir = tempfile::tempdir().unwrap();
    let counters = ScanCounters::default();
    let backend = ScanCountingBackend {
        inner: MemoryBackend::new(),
        counters: counters.clone(),
    };
    let rt_cfg = RuntimeConfig::default().with_maintenance(0, 1).unwrap();
    let rt1 = Runtime::new(backend.clone(), rt_cfg.clone()).unwrap();
    let rt2 = Runtime::new(backend.clone(), rt_cfg.clone()).unwrap();
    let rt3 = Runtime::new(backend, rt_cfg).unwrap();

    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config(Metric::Cosine, false),
        16 << 20,
        (0..250).map(|id| Ok(record(id))),
    )
    .unwrap();
    let job1 = rt1
        .start_bulk_build(
            "collab",
            &input,
            construction_options().with_refinement_rounds(1).unwrap(),
        )
        .await
        .unwrap();
    let job2 = rt2.open_bulk_build("collab").await.unwrap();
    let job3 = rt3.open_bulk_build("collab").await.unwrap();

    let defaults = BulkWorkerOptions::new();
    let opts = worker_options(&dir)
        .with_distributed_workers(3)
        .unwrap()
        .with_parallelism(2)
        .unwrap()
        .with_unit_lease(Duration::from_millis(80))
        .unwrap()
        .with_txn_limits(defaults.max_txn_mutations(), defaults.max_txn_bytes())
        .unwrap();

    // Cancel worker 1 mid-flight to leave leased units; workers 2 & 3 reclaim and finish.
    let cancel = CancellationToken::new();
    let (c_tok, o1) = (cancel.clone(), opts.clone());
    let w1 = tokio::spawn(async move {
        let ctrl = OperationOptions::default().with_cancellation(c_tok);
        let _ = job1.run_worker_with_control(o1, ctrl).await;
    });
    tokio::time::sleep(Duration::from_millis(15)).await;
    cancel.cancel();
    let _ = w1.await;

    let (r2, r3) = tokio::join!(job2.complete(opts.clone()), job3.complete(opts));
    let idx = r2.unwrap();
    assert_eq!(idx.logical_index_id(), r3.unwrap().logical_index_id());
    assert_verified(&idx, Some(250)).await;
    // Continuous collaborative stages scan each stage once per worker rather than polling scans.
    let unit_scans = counters.unit_scans.load(Ordering::SeqCst);
    assert!(
        unit_scans > 0 && unit_scans <= 64,
        "unit_scans={unit_scans}"
    );

    rt1.shutdown().await.unwrap();
    rt2.shutdown().await.unwrap();
    rt3.shutdown().await.unwrap();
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn collaborative_heterogeneous_memory_and_corrupt_plan_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt1 = runtime(memory.clone());
    let rt2 = runtime(memory.clone());
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config(Metric::Cosine, false),
        16 << 20,
        (0..120).map(|id| Ok(record(id))),
    )
    .unwrap();

    // 1. Peers with diverging `memory_bytes` converge on one elected `plan-e1.bin`.
    let job1 = rt1
        .start_bulk_build(
            "collab-conv",
            &input,
            BulkBuildOptions::new()
                .with_sample_items(16)
                .unwrap()
                .with_refinement_rounds(4)
                .unwrap(),
        )
        .await
        .unwrap();
    let job2 = rt2.open_bulk_build("collab-conv").await.unwrap();
    let base = worker_options(&dir)
        .with_distributed_workers(2)
        .unwrap()
        .with_parallelism(2)
        .unwrap();
    let (r1, r2) = tokio::join!(
        job1.complete(base.clone().with_memory_bytes(64 * 1024).unwrap()),
        job2.complete(base.with_memory_bytes(512 * 1024).unwrap()),
    );
    let idx = r1.unwrap();
    assert_eq!(idx.logical_index_id(), r2.unwrap().logical_index_id());
    assert_verified(&idx, Some(120)).await;

    // 2. Peer with a different workspace root is rejected (`InvalidArgument`), and no `leafkeys-*` exists.
    let (dir_ws_a, dir_ws_b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let job_ws = rt1
        .start_bulk_build("ws-check", &input, construction_options())
        .await
        .unwrap();
    let opts_a = worker_options(&dir_ws_a)
        .with_distributed_workers(2)
        .unwrap()
        .with_memory_bytes(16 * 1024)
        .unwrap();
    let opts_b = worker_options(&dir_ws_b)
        .with_distributed_workers(2)
        .unwrap()
        .with_memory_bytes(16 * 1024)
        .unwrap();
    job_ws.run_worker(opts_a.clone()).await.unwrap();
    for entry in fs::read_dir(opts_a.workspace().unwrap()).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            for f in fs::read_dir(entry.path()).unwrap() {
                let name = f.unwrap().file_name().to_string_lossy().into_owned();
                assert!(!name.starts_with("leafkeys-"), "unexpected {name}");
            }
        }
    }
    reset_build_state_reserved(&memory, &job_ws).await;
    assert_eq!(
        job_ws.run_worker(opts_b).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    job_ws.abort().await.unwrap();

    // 3. Corrupt `plan-e1.bin` (`total_shards = 0` on non-empty input with valid checksum) fails closed.
    let dir_bad = tempfile::tempdir().unwrap();
    let job_bad = rt1
        .start_bulk_build("bad-plan", &input, construction_options())
        .await
        .unwrap();
    let bad_opts = worker_options(&dir_bad)
        .with_distributed_workers(2)
        .unwrap()
        .with_memory_bytes(16 * 1024)
        .unwrap();
    job_bad.run_worker(bad_opts.clone()).await.unwrap();
    for entry in fs::read_dir(bad_opts.workspace().unwrap()).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            let mut body = Vec::new();
            body.extend_from_slice(b"KTANNPL4");
            body.extend_from_slice(&16_384_u64.to_be_bytes());
            body.extend_from_slice(&[0_u8; 20]); // 5 zero u32 fields -> total_shards=0 for 120 items
            body.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(&body).to_be_bytes());
            fs::write(entry.path().join("plan-e1.bin"), body).unwrap();
        }
    }
    reset_build_state_reserved(&memory, &job_bad).await;
    assert_eq!(
        job_bad.run_worker(bad_opts).await.unwrap_err().kind(),
        ErrorKind::Corruption
    );

    rt1.shutdown().await.unwrap();
    rt2.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cleanup_recovers_from_retryable_abort_after_workspace_removal() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let rt = runtime(memory.clone());
    let (job, _) = reservation(&rt, &dir, 23).await;
    let opts = worker_options(&dir).with_memory_bytes(8 * 1024).unwrap();
    job.run_worker(opts.clone()).await.unwrap();
    rt.drop_index("bulk").await.unwrap();
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 1);

    memory
        .set_fault_plan(vec![CommitFault::Abort, CommitFault::Normal])
        .unwrap();
    job.cleanup().await.unwrap();
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn status_during_loading_is_bounded_without_scanning_build_units() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt = runtime(memory.clone());
    let (job, _) = reservation(&rt, &dir, 17).await;
    let id = job.logical_index_id();
    job.run_worker(worker_options(&dir)).await.unwrap();
    assert!(matches!(
        job.status().await.unwrap(),
        BulkBuildStatus::Loaded { .. }
    ));

    // Flip phase to Loading (1) and plant corrupt bytes under a BuildUnit key;
    // `status()` must read BuildState in O(1) without scanning `0x06` units.
    set_build_phase(&memory, id, 1).await;
    let unit_key = Bytes::from(keys::build_unit_key(id, 32, 0));
    let mut txn = memory.begin_write().await.unwrap();
    txn.put(unit_key.clone(), Bytes::from_static(b"not-scanned"))
        .await
        .unwrap();
    txn.commit().await.unwrap();
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Loading);

    let mut txn = memory.begin_write().await.unwrap();
    txn.delete(unit_key).await.unwrap();
    txn.commit().await.unwrap();
    job.abort().await.unwrap();
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn collaborative_publish_before_cleanup_verifies_cleanly_on_non_clear_range_backend() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    assert!(!memory.capabilities().transactional_clear_range);
    let rt = runtime(memory.clone());
    let job = start_l2_build(&rt, &dir, "collab-verify", 24).await;
    let opts = worker_options(&dir).with_distributed_workers(2).unwrap();
    let lock_path = opts.workspace().unwrap().join(".ktann-build-lock");
    job.run_worker(opts).await.unwrap();

    // Hold a shared workspace lock during `publish()` so post-activation `cleanup()`
    // returns `BulkBuildBusy` and leaves collaborative `0x06` units in place.
    let shared_lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
        .unwrap();
    shared_lock.try_lock_shared().unwrap();
    let index = job.publish().await.unwrap();
    let id = index.logical_index_id();

    let mut rtxn = ReadLogicalTxn::bootstrap(memory.begin_read().await.unwrap());
    assert!(
        rtxn.get(LogicalKey::BuildState(id))
            .await
            .unwrap()
            .is_none()
    );
    drop(rtxn);

    let unit_range = KeyRange::new(
        keys::build_unit_key(id, 0, 0),
        keys::build_unit_key(id, u8::MAX, u32::MAX),
    );
    let limits = ScanLimits {
        item_limit: 10,
        byte_limit: 64 * 1024,
    };
    let mut raw = memory.begin_read().await.unwrap();
    assert!(
        !raw.scan(&unit_range, limits)
            .await
            .unwrap()
            .items()
            .is_empty()
    );
    drop(raw);
    assert_verified(&index, Some(24)).await;

    drop(shared_lock);
    rt.cleanup_bulk_builds(8, None).await.unwrap();
    let mut raw = memory.begin_read().await.unwrap();
    assert!(
        raw.scan(&unit_range, limits)
            .await
            .unwrap()
            .items()
            .is_empty()
    );
    drop(raw);
    assert_verified(&index, None).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_validate_before_activate_false_skips_db_readback_and_verifies_cleanly() {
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
    let opts = worker_options(&dir);
    assert!(!opts.validate_before_activate());

    let index = job.complete(opts).await.unwrap();
    assert_eq!(counters.serving_scans.load(Ordering::SeqCst), 0);
    assert_verified(&index, Some(73)).await;

    // Explicitly opting into `validate_before_activate(true)` scans serving data.
    let dir2 = tempfile::tempdir().unwrap();
    let job2 = start_l2_build(&rt, &dir2, "bulk-val", 73).await;
    counters.serving_scans.store(0, Ordering::SeqCst);
    let opts_val = worker_options(&dir2).with_validate_before_activate(true);
    assert!(opts_val.validate_before_activate());
    let index2 = job2.complete(opts_val).await.unwrap();
    assert!(counters.serving_scans.load(Ordering::SeqCst) > 0);
    assert_verified(&index2, Some(73)).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn publish_with_validation_on_loaded_without_kv_lthash_fails_closed_without_poisoning() {
    let memory = MemoryBackend::new();
    let rt = runtime(memory.clone());

    // 1. Non-empty (disk-spill) and empty builds loaded without `expected_kv_lthash` reject
    // `validate_before_activate = true` with `InvalidArgument` without poisoning direct `publish()`.
    for (name, count, mem) in [("bulk-disk", 73, Some(8 * 1024)), ("bulk-empty", 0, None)] {
        let dir = tempfile::tempdir().unwrap();
        let job = start_l2_build(&rt, &dir, name, count).await;
        let mut opts = worker_options(&dir);
        if let Some(bytes) = mem {
            opts = opts.with_memory_bytes(bytes).unwrap();
        }
        job.run_worker(opts.clone()).await.unwrap();
        assert_eq!(
            job.complete(opts.with_validate_before_activate(true))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert!(matches!(
            job.status().await.unwrap(),
            BulkBuildStatus::Loaded { .. }
        ));
        assert_verified(&job.publish().await.unwrap(), Some(count)).await;
    }

    // 2. Collaborative peer requesting `validate_before_activate = true` cannot join an
    // active epoch claimed without `expected_kv_lthash` and does not poison the build.
    let dir_collab = tempfile::tempdir().unwrap();
    let job_collab = start_l2_build(&rt, &dir_collab, "bulk-collab-no-val", 24).await;
    let opts_collab = worker_options(&dir_collab)
        .with_distributed_workers(2)
        .unwrap();
    job_collab.run_worker(opts_collab.clone()).await.unwrap();
    set_build_phase(&memory, job_collab.logical_index_id(), 0).await;

    assert_eq!(
        job_collab
            .run_worker(opts_collab.clone().with_validate_before_activate(true))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        job_collab.status().await.unwrap(),
        BulkBuildStatus::Preparing
    );
    assert_verified(&job_collab.complete(opts_collab).await.unwrap(), Some(24)).await;
    rt.shutdown().await.unwrap();
}
