//! Complete worker, publication, fencing, and spill-scratch reclamation tests.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use ktann::api::{
    BulkBuildStatus, BulkSource, BulkWorkerOptions, ErrorKind, GetOptions, Metric, Mutation,
    PayloadProjection, Record, Result, RuntimeConfig, SampledSource, SearchRequest,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::{
    AdmissionBudget, Backend, HardLimits, ReadOps, ReadTxn, ScanLimits, ScanPage,
};
use ktann::storage::keys::KeyRange;
use ktann_memory::test_support::{CommitFault, TestConfig};
use ktann_memory::{MemoryBackend, MemoryReadTxn, MemoryWriteTxn};

use crate::bulk_driver::load;
use crate::common::{
    assert_verified, config, construction_options, record, runtime, with_contents,
};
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

/// Counts serving-data (`0x01..=0x05`) scans issued through [`ScanCountingBackend`].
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
        if r.start().len() >= 10 && r.start()[0] == 0x01 && (1..=5).contains(&r.start()[9]) {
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
    type BulkRun = <MemoryBackend as Backend>::BulkRun;
    type BulkRunWriter<'a> = <MemoryBackend as Backend>::BulkRunWriter<'a>;

    fn hard_limits(&self) -> HardLimits {
        self.inner.hard_limits()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.inner.admission_budget()
    }

    async fn sync_commits(&self) -> ktann::api::Result<()> {
        self.inner.sync_commits().await
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        self.inner.begin_bulk_run()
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
        let (job, records) = reservation(&first, count).await;
        let opts = worker_options(&dir);
        // The driver crashes after every unit committed but before publication.
        let receipts = load(&job, Arc::clone(&records), construction_options(), &opts)
            .await
            .unwrap();
        let id = job.logical_index_id();
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
        first.shutdown().await.unwrap();

        let rt = runtime(memory.clone());
        let job = rt.open_bulk_build("bulk").await.unwrap();
        // Publication needs only the receipts, not the source.
        job.publish(receipts).await.unwrap();
        let index = job
            .complete(std::iter::empty, construction_options(), opts.clone())
            .await
            .unwrap();
        assert_eq!(index.logical_index_id(), id);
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
    let (job, records) = reservation(&rt, 19).await;
    let opts = worker_options(&dir).with_parallelism(1).unwrap();
    gate.arm(2);
    let worker = job.clone();
    let args = opts.clone();
    let pending = tokio::spawn(async move {
        worker
            .complete(
                super::common::record_stream(records),
                construction_options(),
                args,
            )
            .await
    });
    gate.wait().await;
    job.abort().await.unwrap();
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Aborted);
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::IndexNotFound
    );
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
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
        let (job, records) = reservation(&rt, 19).await;
        let receipts = load(&job, records, construction_options(), &worker_options(&dir))
            .await
            .unwrap();
        memory.set_fault_plan(vec![fault]).unwrap();
        let index = job.publish(receipts).await.unwrap();
        assert_verified(&index, None).await;
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Published);
        rt.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_wins_against_a_prepared_publication_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, records) = reservation(&rt, 19).await;
    let opts = worker_options(&dir);
    let receipts = load(&job, records, construction_options(), &opts)
        .await
        .unwrap();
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
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preparation_failure_is_not_persisted_and_removes_spill_scratch() {
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let (job, records) = reservation(&rt, 19).await;
    let opts = worker_options(&dir)
        .with_memory_bytes(8 * 1024)
        .unwrap()
        .with_scratch_bytes(100)
        .unwrap();
    assert_eq!(
        job.complete(
            super::common::record_stream(records),
            construction_options(),
            opts.clone(),
        )
        .await
        .unwrap_err()
        .kind(),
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
        BulkBuildStatus::Building
    );
    assert_eq!(
        job.publish(Vec::new()).await.unwrap_err().kind(),
        ErrorKind::BulkBuildBusy
    );
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    job.abort().await.unwrap();
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_publishers_resolve_the_same_active_identity() {
    let dir = tempfile::tempdir().unwrap();
    let (_, gate, rt) = gated_runtime();
    let (job, records) = reservation(&rt, 19).await;
    let receipts = load(&job, records, construction_options(), &worker_options(&dir))
        .await
        .unwrap();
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
    let (job, records) = reservation(&rt, 19).await;
    let opts = worker_options(&dir).with_parallelism(1).unwrap();
    gate.arm(2);
    let (old, old_records, old_opts) = (job.clone(), Arc::clone(&records), opts.clone());
    let pending =
        tokio::spawn(
            async move { load(&old, old_records, construction_options(), &old_opts).await },
        );
    gate.wait().await;
    let receipts = load(&job, records, construction_options(), &opts)
        .await
        .unwrap();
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
        let (job, records) = reservation(&rt, 19).await;
        assert_eq!(
            job.publish(Vec::new()).await.unwrap_err().kind(),
            ErrorKind::BulkBuildBusy
        );
        let opts = worker_options(&dir).with_parallelism(1).unwrap();
        gate.arm(commit);
        let (worker, worker_records) = (job.clone(), records);
        let pending = tokio::spawn(async move {
            load(&worker, worker_records, construction_options(), &opts).await
        });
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
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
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
    let (job, records) = reservation(&rt, 73).await;
    let options = worker_options(&dir).with_parallelism(1).unwrap();
    gate.arm(1);
    let (worker, first_options, first_records) =
        (job.clone(), options.clone(), Arc::clone(&records));
    let pending = tokio::spawn(async move {
        worker
            .complete(
                super::common::record_stream(first_records),
                construction_options(),
                first_options,
            )
            .await
    });
    gate.wait().await;
    let first = job
        .complete(
            super::common::record_stream(records),
            construction_options(),
            options.clone(),
        )
        .await
        .unwrap();
    gate.release.notify_one();
    assert_eq!(
        first.logical_index_id(),
        pending.await.unwrap().unwrap().logical_index_id()
    );
    fs::remove_dir_all(options.workspace().unwrap()).unwrap();
    let recovered = job
        .complete(std::iter::empty, construction_options(), options)
        .await
        .unwrap();
    assert_eq!(recovered.logical_index_id(), first.logical_index_id());
    assert_verified(&recovered, Some(73)).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unkeyed_build_reports_real_stage_metrics_and_reuses_published_index() {
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let records: Arc<Vec<Record>> = Arc::new((0..73).rev().map(record).collect());
    let job = rt
        .start_bulk_build("bulk", config(Metric::Cosine, false))
        .await
        .unwrap();
    let opts = worker_options(&dir);
    let recs = Arc::clone(&records);
    let (index, report) = job
        .complete_with_report(
            super::common::record_stream(recs),
            construction_options(),
            opts.clone(),
        )
        .await
        .unwrap();
    assert!(!report.ingest().is_zero() && !report.construct().is_zero());
    assert!(!report.emit().is_zero() && !report.publish().is_zero());
    assert!(report.in_memory_mode() && report.scratch_written_bytes() == 0);
    assert_eq!((report.records(), report.trees()), (73, 1));
    assert_eq!(report.rotation_seed(), job.index_manifest().rotation_seed());

    let (_, reused) = job
        .complete_with_report(std::iter::empty, construction_options(), opts)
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
    let (job, records) = reservation(&rt, 73).await;
    let index = job
        .complete(
            super::common::record_stream(records),
            construction_options(),
            worker_options(&dir),
        )
        .await
        .unwrap();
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
    let records: Arc<Vec<Record>> = Arc::new((0..1_500).map(record).collect());
    let job = rt
        .start_bulk_build("grouped", config(Metric::L2, false))
        .await
        .unwrap();
    // 8 KiB allows ~26 resident leaf centroids per plan, far below this tree's leaves.
    let opts = worker_options(&dir).with_memory_bytes(8 * 1024).unwrap();
    let (index, report) = job
        .complete_with_report(
            super::common::record_stream(records),
            construction_options(),
            opts.clone(),
        )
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

/// A source that changes between Scatter (Pass 2) and the record pass (Pass 3) fails
/// alike in resident and spill modes with `InvalidArgument` and without publishing: a
/// changed Tree Key, leaf field, vector, or payload (added, removed, or changed)
/// disagrees with Wave 0's `ShardLocations` before the drifted record is written. The
/// unchanged source then completes in the expected mode.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn source_drift_between_passes_fails_alike_in_resident_and_spill_modes() {
    // Field 0 is in the Tree Key of keyed configs and a leaf field otherwise.
    fn drift_field(record: &Record) -> Record {
        let mut fields = record.fields().to_vec();
        fields[0] = ktann::api::Value::I64(99);
        with_contents(record, record.vector().to_vec(), fields)
    }
    fn drift_vector(record: &Record) -> Record {
        let mut vector = record.vector().to_vec();
        vector[0] += 0.5;
        with_contents(record, vector, record.fields().to_vec())
    }
    // Repeats record 6's Record ID (and contents) in place of the record it
    // replaces.
    fn drift_duplicate(_: &Record) -> Record {
        record(6)
    }
    type Drift = fn(&Record) -> Record;
    // Adds a payload to a record without one, removes an empty one, and changes
    // a non-empty one.
    fn drift_payload(record: &Record) -> Record {
        let rebuilt = Record::new(
            record.id().clone(),
            record.vector().to_vec(),
            record.fields().to_vec(),
        )
        .unwrap();
        match record.payload() {
            None => rebuilt.with_payload(Bytes::from_static(b"added")).unwrap(),
            Some(payload) if payload.is_empty() => rebuilt,
            Some(_) => rebuilt
                .with_payload(Bytes::from_static(b"changed"))
                .unwrap(),
        }
    }
    let dir = tempfile::tempdir().unwrap();
    for keyed in [true, false] {
        for (memory_bytes, resident) in [(8 << 20, true), (8 * 1024, false)] {
            let opts = worker_options(&dir)
                .with_memory_bytes(memory_bytes)
                .unwrap();
            let rt = runtime(MemoryBackend::new());
            let records: Arc<Vec<Record>> = Arc::new((0..40).map(record).collect());
            let job = rt
                .start_bulk_build("bulk", config(Metric::L2, keyed))
                .await
                .unwrap();
            // `record(i)` has no payload, an empty one, or a non-empty one for
            // `i % 3` = 0, 1, or 2.
            let drifts: [(usize, Drift); 6] = [
                (7, drift_field),
                (7, drift_vector),
                (6, drift_payload),
                (7, drift_payload),
                (8, drift_payload),
                (7, drift_duplicate),
            ];
            for (drifted_index, drift) in drifts {
                let (records, passes) = (Arc::clone(&records), Arc::new(AtomicUsize::new(0)));
                let source = move || {
                    // Passes 1 (sample) and 2 (scatter) see the original records.
                    let drifted = passes.fetch_add(1, Ordering::SeqCst) >= 2;
                    let recs = Arc::clone(&records);
                    (0..recs.len()).map(move |i| {
                        Ok(if drifted && i == drifted_index {
                            drift(&recs[i])
                        } else {
                            recs[i].clone()
                        })
                    })
                };
                let error = job
                    .complete(source, construction_options(), opts.clone())
                    .await
                    .unwrap_err();
                assert_eq!(
                    error.kind(),
                    ErrorKind::InvalidArgument,
                    "keyed: {keyed}, resident: {resident}, record {drifted_index}"
                );
                assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
                assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
            }
            let (index, report) = job
                .complete_with_report(
                    super::common::record_stream(records),
                    construction_options(),
                    opts,
                )
                .await
                .unwrap();
            assert_eq!(report.in_memory_mode(), resident);
            assert_verified(&index, Some(40)).await;
            rt.shutdown().await.unwrap();
        }
    }
}

/// Caller-supplied bounded samples skip Pass 1's full scan (strictly 2 `records()` passes),
/// reject empty/zero-estimate/malformed samples fail-closed before touching `records()`,
/// normalize filtered-empty sources, preserve duplicate-ID and Pass 2/3 drift checks, and
/// short-circuit on already-Active indexes without reading `sample()` or `records()`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn caller_supplied_sample_skips_pass_one_and_enforces_validation() {
    struct ZeroEstimateSource {
        sample: Arc<Vec<Record>>,
        record_calls: Arc<AtomicUsize>,
    }

    impl BulkSource for ZeroEstimateSource {
        type Records = std::iter::Empty<Result<Record>>;
        type Sample = std::vec::IntoIter<Result<Record>>;

        fn records(&self) -> Self::Records {
            self.record_calls.fetch_add(1, Ordering::SeqCst);
            std::iter::empty()
        }

        fn sample(&self) -> Option<(Self::Sample, u64)> {
            let items: Vec<Result<Record>> = self.sample.iter().cloned().map(Ok).collect();
            Some((items.into_iter(), 0))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let opts = worker_options(&dir);

    // 1. Happy path for both keyed (including Tree Keys absent from sample) and unkeyed builds.
    for keyed in [true, false] {
        let rt = runtime(MemoryBackend::new());
        let records: Arc<Vec<Record>> = Arc::new((0..90).map(record).collect());
        // Only even IDs (so keyed builds encounter unseen Tree Keys in `records()`).
        let sample: Arc<Vec<Record>> = Arc::new((0..90).step_by(6).map(record).collect());
        let record_passes = Arc::new(AtomicUsize::new(0));
        let sample_passes = Arc::new(AtomicUsize::new(0));
        let (recs_c, rp_c) = (Arc::clone(&records), Arc::clone(&record_passes));
        let (samp_c, sp_c) = (Arc::clone(&sample), Arc::clone(&sample_passes));
        let src = SampledSource::new(
            move || {
                rp_c.fetch_add(1, Ordering::SeqCst);
                let recs = Arc::clone(&recs_c);
                (0..recs.len()).map(move |i| Ok(recs[i].clone()))
            },
            move || {
                sp_c.fetch_add(1, Ordering::SeqCst);
                let samp = Arc::clone(&samp_c);
                (0..samp.len()).map(move |i| Ok(samp[i].clone()))
            },
            records.len() as u64,
        )
        .unwrap();

        let job = rt
            .start_bulk_build("sampled", config(Metric::L2, keyed))
            .await
            .unwrap();
        let (index, report) = job
            .complete_with_report(src, construction_options(), opts.clone())
            .await
            .unwrap();
        assert_eq!(sample_passes.load(Ordering::SeqCst), 1);
        assert_eq!(record_passes.load(Ordering::SeqCst), 2);
        assert_eq!(report.records(), 90);
        assert_verified(&index, Some(90)).await;

        // Already-Active retry must short-circuit without calling `sample()` or `records()`.
        let touched = Arc::new(AtomicUsize::new(0));
        let (t1, t2) = (Arc::clone(&touched), Arc::clone(&touched));
        let noop = SampledSource::new(
            move || {
                t1.fetch_add(1, Ordering::SeqCst);
                std::iter::empty()
            },
            move || {
                t2.fetch_add(1, Ordering::SeqCst);
                std::iter::empty()
            },
            1,
        )
        .unwrap();
        let reused = job
            .complete(noop, construction_options(), opts.clone())
            .await
            .unwrap();
        assert_eq!(reused.logical_index_id(), index.logical_index_id());
        assert_eq!(touched.load(Ordering::SeqCst), 0);
        rt.shutdown().await.unwrap();
    }

    // 2. Fail-closed sample validation, duplicate IDs, and Pass 2/3 count drift.
    let rt = runtime(MemoryBackend::new());
    let records: Arc<Vec<Record>> = Arc::new((0..40).map(record).collect());
    let valid_sample: Arc<Vec<Record>> = Arc::new((0..10).map(record).collect());
    let job = rt
        .start_bulk_build("validation", config(Metric::L2, false))
        .await
        .unwrap();

    // 2a. Empty sample fails closed before reading `records()`.
    let record_calls = Arc::new(AtomicUsize::new(0));
    let (recs_c, rc) = (Arc::clone(&records), Arc::clone(&record_calls));
    let empty_sample = SampledSource::new(
        move || {
            rc.fetch_add(1, Ordering::SeqCst);
            let r = Arc::clone(&recs_c);
            (0..r.len()).map(move |i| Ok(r[i].clone()))
        },
        std::iter::empty,
        40,
    )
    .unwrap();
    assert_eq!(
        job.complete(empty_sample, construction_options(), opts.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(record_calls.load(Ordering::SeqCst), 0);

    // 2b. Custom `BulkSource` returning `estimated_items == 0` fails closed.
    let zero_est = ZeroEstimateSource {
        sample: Arc::clone(&valid_sample),
        record_calls: Arc::clone(&record_calls),
    };
    assert_eq!(
        job.complete(zero_est, construction_options(), opts.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(record_calls.load(Ordering::SeqCst), 0);

    // 2c. Malformed sample record (wrong vector dimension) fails closed before `records()`.
    let bad_rec = Record::new(Bytes::from_static(b"bad"), vec![1.0, 2.0], vec![]).unwrap();
    let rc = Arc::clone(&record_calls);
    let malformed = SampledSource::new(
        move || {
            rc.fetch_add(1, Ordering::SeqCst);
            std::iter::empty()
        },
        move || std::iter::once(Ok(bad_rec.clone())),
        10,
    )
    .unwrap();
    assert_eq!(
        job.complete(malformed, construction_options(), opts.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(record_calls.load(Ordering::SeqCst), 0);

    // 2d. Sample stream error propagates before `records()`.
    let rc = Arc::clone(&record_calls);
    let err_sample = SampledSource::new(
        move || {
            rc.fetch_add(1, Ordering::SeqCst);
            std::iter::empty()
        },
        || std::iter::once(Err(ktann::api::Error::new(ErrorKind::Backend))),
        10,
    )
    .unwrap();
    assert_eq!(
        job.complete(err_sample, construction_options(), opts.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Backend
    );
    assert_eq!(record_calls.load(Ordering::SeqCst), 0);

    // 2e. Duplicate Record ID in `records()` fails with `RecordAlreadyExists`.
    let mut dup_recs = (*records).clone();
    dup_recs.push(record(5));
    let dup_recs = Arc::new(dup_recs);
    let vs = Arc::clone(&valid_sample);
    let dup_src = SampledSource::new(
        super::common::record_stream(dup_recs),
        super::common::record_stream(vs),
        41,
    )
    .unwrap();
    assert_eq!(
        job.complete(dup_src, construction_options(), opts.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::RecordAlreadyExists
    );

    // 2f. Pass 3 count mismatch (both shorter and longer than Pass 2) fails with `InvalidArgument`.
    for pass3_len in [39_usize, 41_usize] {
        let passes = Arc::new(AtomicUsize::new(0));
        let (recs_c, p_c) = (Arc::clone(&records), Arc::clone(&passes));
        let vs = Arc::clone(&valid_sample);
        let drift_src = SampledSource::new(
            move || {
                let pass = p_c.fetch_add(1, Ordering::SeqCst);
                let len = if pass == 0 { recs_c.len() } else { pass3_len };
                let recs = Arc::clone(&recs_c);
                (0..len).map(move |i| {
                    Ok(if i < recs.len() {
                        recs[i].clone()
                    } else {
                        record(1_000 + i as u64)
                    })
                })
            },
            super::common::record_stream(vs),
            40,
        )
        .unwrap();
        assert_eq!(
            job.complete(drift_src, construction_options(), opts.clone())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument,
            "Pass 3 len {pass3_len} must fail against 40-row Pass 2"
        );
    }

    // 2g. Non-empty sample with an empty `records()` source normalizes to an empty index.
    let vs = Arc::clone(&valid_sample);
    let filtered_empty =
        SampledSource::new(std::iter::empty, super::common::record_stream(vs), 40).unwrap();
    let (empty_index, empty_report) = job
        .complete_with_report(filtered_empty, construction_options(), opts)
        .await
        .unwrap();
    assert_eq!((empty_report.records(), empty_report.trees()), (0, 0));
    assert_verified(&empty_index, Some(0)).await;
    rt.shutdown().await.unwrap();
}

/// When a caller-supplied sample underestimates dataset size so `InMemory` is chosen before
/// Pass 2, exceeding the resident bound promotes to `Spilled` mid-scatter when a workspace is
/// configured (with zero leaked scratch dirs) and fails fast with `LimitExceeded` otherwise.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn underestimated_caller_sample_promotes_to_spill_or_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let records: Arc<Vec<Record>> = Arc::new((0..160).map(record).collect());
    let sample: Arc<Vec<Record>> = Arc::new((0..4).map(record).collect());

    // 1. With a workspace and tight `memory_bytes` (fits 4 estimated rows, not 160 actual rows),
    //    Pass 2 promotes in place to `Spilled` without re-reading `records()`.
    let rt = runtime(MemoryBackend::new());
    let job = rt
        .start_bulk_build("promote", config(Metric::L2, false))
        .await
        .unwrap();
    let tight_ws = worker_options(&dir).with_memory_bytes(24 * 1024).unwrap();
    let record_passes = Arc::new(AtomicUsize::new(0));
    let (recs_c, rp_c) = (Arc::clone(&records), Arc::clone(&record_passes));
    let src = SampledSource::new(
        move || {
            rp_c.fetch_add(1, Ordering::SeqCst);
            let r = Arc::clone(&recs_c);
            (0..r.len()).map(move |i| Ok(r[i].clone()))
        },
        super::common::record_stream(Arc::clone(&sample)),
        4,
    )
    .unwrap();
    let (index, report) = job
        .complete_with_report(src, construction_options(), tight_ws.clone())
        .await
        .unwrap();
    assert_eq!(record_passes.load(Ordering::SeqCst), 2);
    assert!(!report.in_memory_mode());
    assert!(report.scratch_written_bytes() > 0);
    assert_eq!(artifact_directories(tight_ws.workspace().unwrap()), 0);
    assert_verified(&index, Some(160)).await;
    rt.shutdown().await.unwrap();

    // 2. Without a workspace, the same underestimate fails fast with `LimitExceeded`.
    let rt = runtime(MemoryBackend::new());
    let job = rt
        .start_bulk_build("no-ws", config(Metric::L2, false))
        .await
        .unwrap();
    let tight_no_ws = BulkWorkerOptions::new()
        .with_parallelism(2)
        .unwrap()
        .with_memory_bytes(24 * 1024)
        .unwrap()
        .with_txn_limits(TEST_MAX_TXN_MUTATIONS, TEST_MAX_TXN_BYTES)
        .unwrap();
    let src = SampledSource::new(
        super::common::record_stream(Arc::clone(&records)),
        super::common::record_stream(Arc::clone(&sample)),
        4,
    )
    .unwrap();
    assert_eq!(
        job.complete(src, construction_options(), tight_no_ws)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
    rt.shutdown().await.unwrap();

    // 3. With ample `memory_bytes`, the underestimated build still fits resident with zero disk I/O.
    let rt = runtime(MemoryBackend::new());
    let job = rt
        .start_bulk_build("resident", config(Metric::L2, false))
        .await
        .unwrap();
    let ample_ws = worker_options(&dir);
    let src = SampledSource::new(
        super::common::record_stream(records),
        super::common::record_stream(sample),
        4,
    )
    .unwrap();
    let (index, report) = job
        .complete_with_report(src, construction_options(), ample_ws.clone())
        .await
        .unwrap();
    assert!(report.in_memory_mode());
    assert_eq!(report.scratch_written_bytes(), 0);
    assert_eq!(artifact_directories(ample_ws.workspace().unwrap()), 0);
    assert_verified(&index, Some(160)).await;
    rt.shutdown().await.unwrap();

    // 4. When row count and `vec` bytes fit resident memory, un-sampled large `OpaquePayload`s
    //    exceeding Wave 1's resident bound still promote to `Spilled` (or fail without workspace).
    let zero_payload_sample: Arc<Vec<Record>> = Arc::new((0..80).map(record).collect());
    let payload_bytes = Bytes::from(vec![0xAB_u8; 1024]);
    let big_payload_records: Arc<Vec<Record>> = Arc::new(
        (0..80)
            .map(|i| record(i).with_payload(payload_bytes.clone()).unwrap())
            .collect(),
    );
    let pay_ws = worker_options(&dir).with_memory_bytes(64 * 1024).unwrap();
    // Baseline: the same 80 records without payloads stay resident under the same 64 KiB budget.
    let rt = runtime(MemoryBackend::new());
    let job = rt
        .start_bulk_build("resident-no-payload", config(Metric::L2, false))
        .await
        .unwrap();
    let src = SampledSource::new(
        super::common::record_stream(Arc::clone(&zero_payload_sample)),
        super::common::record_stream(Arc::clone(&zero_payload_sample)),
        80,
    )
    .unwrap();
    let (_, baseline_report) = job
        .complete_with_report(src, construction_options(), pay_ws.clone())
        .await
        .unwrap();
    assert!(baseline_report.in_memory_mode());
    rt.shutdown().await.unwrap();

    let rt = runtime(MemoryBackend::new());
    let job = rt
        .start_bulk_build("promote-payload", config(Metric::L2, false))
        .await
        .unwrap();
    let src = SampledSource::new(
        super::common::record_stream(Arc::clone(&big_payload_records)),
        super::common::record_stream(Arc::clone(&zero_payload_sample)),
        80,
    )
    .unwrap();
    let (index, report) = job
        .complete_with_report(src, construction_options(), pay_ws.clone())
        .await
        .unwrap();
    assert!(!report.in_memory_mode());
    assert!(report.scratch_written_bytes() > 0);
    assert_eq!(artifact_directories(pay_ws.workspace().unwrap()), 0);
    assert_verified(&index, Some(80)).await;
    let fetched = index
        .get(
            big_payload_records[0].id().clone(),
            GetOptions::default().with_payload(),
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        fetched.payload(),
        &PayloadProjection::Present(payload_bytes)
    );
    rt.shutdown().await.unwrap();

    let pay_no_ws = BulkWorkerOptions::new()
        .with_parallelism(2)
        .unwrap()
        .with_memory_bytes(64 * 1024)
        .unwrap()
        .with_txn_limits(TEST_MAX_TXN_MUTATIONS, TEST_MAX_TXN_BYTES)
        .unwrap();
    let rt = runtime(MemoryBackend::new());
    let job = rt
        .start_bulk_build("promote-payload-no-ws", config(Metric::L2, false))
        .await
        .unwrap();
    let src = SampledSource::new(
        super::common::record_stream(big_payload_records),
        super::common::record_stream(zero_payload_sample),
        80,
    )
    .unwrap();
    assert_eq!(
        job.complete(src, construction_options(), pay_no_ws)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
    rt.shutdown().await.unwrap();
}
