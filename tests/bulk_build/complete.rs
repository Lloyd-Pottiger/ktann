//! Complete worker, publication, fencing, and spill-scratch reclamation tests.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{
    BulkBuildStatus, BulkSource, BulkWorkerOptions, ErrorKind, GetOptions, Metric, Mutation,
    PayloadProjection, Record, Result, RuntimeConfig, SampledSource, SearchRequest,
};
use ktann::runtime::Runtime;
use ktann_memory::MemoryBackend;
use ktann_memory::test_support::{CommitFault, TestConfig};

use crate::bulk_driver::load;
use crate::common::{
    assert_verified, config, construction_options, record, runtime, with_contents,
};
use crate::load::{Gate, TEST_MAX_TXN_BYTES, TEST_MAX_TXN_MUTATIONS, reservation};
use crate::support::hook_backend::{HookBackend, ReadHookEvent, RecoveryStop, WriteHookEvent};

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

fn spill_directories(root: &std::path::Path) -> usize {
    fs::read_dir(root)
        .unwrap()
        .map(|x| x.unwrap())
        .filter(|x| x.file_type().unwrap().is_dir())
        .count()
}

fn gated_runtime() -> (Arc<Gate>, Runtime<HookBackend>) {
    let gate = Arc::new(Gate::default());
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let rt = Runtime::new(gate.backend(memory), RuntimeConfig::read_only()).unwrap();
    (gate, rt)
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
        assert_eq!(spill_directories(opts.workspace().unwrap()), 0);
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
    let (gate, rt) = gated_runtime();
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
    assert_eq!(spill_directories(opts.workspace().unwrap()), 0);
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

/// Whatever stops the recovery of an unknown publication, `publish` reports the
/// unknown outcome promptly and a repeated call publishes the same index.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stopped_recovery_reports_the_unknown_publication() {
    for fault in [CommitFault::UnknownApplied, CommitFault::UnknownNotApplied] {
        for stop in RecoveryStop::ALL {
            let case = format!("{fault:?} {stop:?}");
            let dir = tempfile::tempdir().unwrap();
            let memory = MemoryBackend::with_test_config(TestConfig::default());
            let plain = runtime(memory.clone());
            let (job, records) = reservation(&plain, 19).await;
            let receipts = load(&job, records, construction_options(), &worker_options(&dir))
                .await
                .unwrap();
            memory.set_fault_plan(vec![fault]).unwrap();
            let (hooked, options) = HookBackend::stopping_recovery(memory.clone(), stop);
            let rt = Runtime::new(hooked, RuntimeConfig::read_only()).unwrap();
            let stopped = rt.open_bulk_build("bulk").await.unwrap();
            let result = tokio::time::timeout(
                Duration::from_secs(5),
                stopped.with_operation(options).publish(receipts.clone()),
            )
            .await
            .unwrap_or_else(|_| panic!("{case}: recovery stops promptly"));
            assert_eq!(
                result.expect_err(&case).kind(),
                ErrorKind::CommitOutcomeUnknown,
                "{case}"
            );
            rt.shutdown().await.unwrap();

            let index = job.publish(receipts).await.unwrap();
            assert_eq!(index.logical_index_id(), job.logical_index_id());
            assert_verified(&index, Some(19)).await;
            plain.shutdown().await.unwrap();
        }
    }
}

/// The local driver looks for a concurrent publication after its claim ended
/// with an unknown outcome; cancelling that read does not hide the outcome.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_complete_reports_an_unknown_claim() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let plain = runtime(memory.clone());
    let (_job, records) = reservation(&plain, 19).await;
    memory
        .set_fault_plan(vec![CommitFault::UnknownNotApplied])
        .unwrap();
    let (hooked, options) = HookBackend::stopping_recovery(memory, RecoveryStop::Cancel);
    let rt = Runtime::new(hooked, RuntimeConfig::read_only()).unwrap();
    let job = rt.open_bulk_build("bulk").await.unwrap();
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        job.with_operation(options).complete(
            super::common::record_stream(records),
            construction_options(),
            worker_options(&dir),
        ),
    )
    .await
    .expect("cancellation ends the read promptly");
    assert_eq!(result.unwrap_err().kind(), ErrorKind::CommitOutcomeUnknown);
    rt.shutdown().await.unwrap();
    plain.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_wins_against_a_prepared_publication_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let (gate, rt) = gated_runtime();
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
        ErrorKind::InvalidArgument
    );
    assert_eq!(spill_directories(opts.workspace().unwrap()), 0);
    job.abort().await.unwrap();
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_publishers_resolve_the_same_active_identity() {
    let dir = tempfile::tempdir().unwrap();
    let (gate, rt) = gated_runtime();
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
    let (gate, rt) = gated_runtime();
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
        let (gate, rt) = gated_runtime();
        let (job, records) = reservation(&rt, 19).await;
        assert_eq!(
            job.publish(Vec::new()).await.unwrap_err().kind(),
            ErrorKind::InvalidArgument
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
            ErrorKind::InvalidArgument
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
    let (gate, rt) = gated_runtime();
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
    assert!(!report.ingest.is_zero() && !report.construct.is_zero());
    assert!(!report.emit.is_zero() && !report.publish.is_zero());
    assert!(report.in_memory_mode && report.scratch_written_bytes == 0);
    assert_eq!((report.records, report.trees), (73, 1));
    assert_eq!(&report.rotation_seed, job.index_manifest().rotation_seed());

    let (_, reused) = job
        .complete_with_report(std::iter::empty, construction_options(), opts)
        .await
        .unwrap();
    assert!(reused.ingest.is_zero() && reused.construct.is_zero() && reused.emit.is_zero());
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
    // Counts serving-data (`0x01..=0x05`) scans issued by any read or write transaction.
    fn count_serving_scans(counter: &AtomicUsize, event: &ReadHookEvent<'_>) {
        let ranges = match event {
            ReadHookEvent::Scan(range) => std::slice::from_ref(*range),
            ReadHookEvent::BatchScan(ranges) | ReadHookEvent::BatchGetAndScan(_, ranges) => ranges,
            ReadHookEvent::Get(_) | ReadHookEvent::BatchGet(_) => &[],
        };
        let serving = ranges.iter().filter(|r| {
            r.start().len() >= 10 && r.start()[0] == 0x01 && (1..=5).contains(&r.start()[9])
        });
        counter.fetch_add(serving.count(), Ordering::SeqCst);
    }
    let serving_scans = Arc::new(AtomicUsize::new(0));
    let (read_counter, write_counter) = (Arc::clone(&serving_scans), Arc::clone(&serving_scans));
    let backend = HookBackend::new(MemoryBackend::new())
        .on_read_op(move |event| {
            count_serving_scans(&read_counter, &event);
            Box::pin(async { Ok(()) })
        })
        .on_write_op(move |event| {
            if let WriteHookEvent::Read(event) = event {
                count_serving_scans(&write_counter, &event);
            }
        });
    let rt = Runtime::new(backend, RuntimeConfig::read_only()).unwrap();
    let (job, records) = reservation(&rt, 73).await;
    let index = job
        .complete(
            super::common::record_stream(records),
            construction_options(),
            worker_options(&dir),
        )
        .await
        .unwrap();
    assert_eq!(serving_scans.load(Ordering::SeqCst), 0);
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
    assert!(!report.in_memory_mode);
    assert_eq!((report.records, report.trees), (1_500, 1));
    assert_verified(&index, Some(1_500)).await;
    assert_eq!(spill_directories(opts.workspace().unwrap()), 0);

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
                assert_eq!(spill_directories(opts.workspace().unwrap()), 0);
            }
            let (index, report) = job
                .complete_with_report(
                    super::common::record_stream(records),
                    construction_options(),
                    opts,
                )
                .await
                .unwrap();
            assert_eq!(report.in_memory_mode, resident);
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
        assert_eq!(report.records, 90);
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

    let record_calls = Arc::new(AtomicUsize::new(0));
    let make_counting_src =
        |make_sample: Box<dyn Fn() -> std::vec::IntoIter<Result<Record>> + Send + Sync>| {
            let rc = Arc::clone(&record_calls);
            SampledSource::new(
                move || {
                    rc.fetch_add(1, Ordering::SeqCst);
                    std::iter::empty()
                },
                make_sample,
                40,
            )
            .unwrap()
        };

    // 2a-2d: empty sample, zero estimate, wrong vector dim, and sample stream error fail closed
    // before touching `records()`.
    let bad_rec = Record::new(Bytes::from_static(b"bad"), vec![1.0, 2.0], vec![]).unwrap();
    for (src, expected_kind) in [
        (
            make_counting_src(Box::new(|| Vec::new().into_iter())),
            ErrorKind::InvalidArgument,
        ),
        (
            make_counting_src(Box::new(move || vec![Ok(bad_rec.clone())].into_iter())),
            ErrorKind::InvalidArgument,
        ),
        (
            make_counting_src(Box::new(|| {
                vec![Err(ktann::api::Error::new(ErrorKind::Backend))].into_iter()
            })),
            ErrorKind::Backend,
        ),
    ] {
        assert_eq!(
            job.complete(src, construction_options(), opts.clone())
                .await
                .unwrap_err()
                .kind(),
            expected_kind
        );
        assert_eq!(record_calls.load(Ordering::SeqCst), 0);
    }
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

    // 2e. Duplicate Record ID in `records()` fails with `RecordAlreadyExists`.
    let mut dup_recs = (*records).clone();
    dup_recs.push(record(5));
    let dup_src = SampledSource::new(
        super::common::record_stream(Arc::new(dup_recs)),
        super::common::record_stream(Arc::clone(&valid_sample)),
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
            super::common::record_stream(Arc::clone(&valid_sample)),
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
    let filtered_empty = SampledSource::new(
        std::iter::empty,
        super::common::record_stream(valid_sample),
        40,
    )
    .unwrap();
    let (empty_index, empty_report) = job
        .complete_with_report(filtered_empty, construction_options(), opts)
        .await
        .unwrap();
    assert_eq!((empty_report.records, empty_report.trees), (0, 0));
    assert_verified(&empty_index, Some(0)).await;
    rt.shutdown().await.unwrap();
}

/// When a caller-supplied sample underestimates dataset size so `InMemory` is chosen before
/// Pass 2, exceeding the resident bound promotes to `Spilled` mid-scatter when a workspace is
/// configured (with zero leaked scratch dirs) and fails fast with `LimitExceeded` otherwise.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn underestimated_caller_sample_promotes_to_spill_or_fails_closed() {
    let no_ws_opts = |mem_bytes: usize| {
        BulkWorkerOptions::new()
            .with_parallelism(2)
            .unwrap()
            .with_memory_bytes(mem_bytes)
            .unwrap()
            .with_txn_limits(TEST_MAX_TXN_MUTATIONS, TEST_MAX_TXN_BYTES)
            .unwrap()
    };
    async fn run_sampled(
        name: &str,
        records: Arc<Vec<Record>>,
        sample: Arc<Vec<Record>>,
        estimate: u64,
        worker: BulkWorkerOptions,
        expect_in_memory: bool,
        expect_payload: Option<Bytes>,
    ) {
        let rt = runtime(MemoryBackend::new());
        let job = rt
            .start_bulk_build(name, config(Metric::L2, false))
            .await
            .unwrap();
        let passes = Arc::new(AtomicUsize::new(0));
        let (recs_c, p_c) = (Arc::clone(&records), Arc::clone(&passes));
        let src = SampledSource::new(
            move || {
                p_c.fetch_add(1, Ordering::SeqCst);
                let r = Arc::clone(&recs_c);
                (0..r.len()).map(move |i| Ok(r[i].clone()))
            },
            super::common::record_stream(sample),
            estimate,
        )
        .unwrap();
        let (index, report) = job
            .complete_with_report(src, construction_options(), worker.clone())
            .await
            .unwrap();
        assert_eq!(passes.load(Ordering::SeqCst), 2);
        assert_eq!(report.in_memory_mode, expect_in_memory);
        assert_eq!(report.scratch_written_bytes == 0, expect_in_memory);
        if let Some(ws) = worker.workspace() {
            assert_eq!(spill_directories(ws), 0);
        }
        assert_verified(&index, Some(records.len() as u64)).await;
        if let Some(expected_bytes) = expect_payload {
            let fetched = index
                .get(
                    records[0].id().clone(),
                    GetOptions::default().with_payload(),
                )
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                fetched.payload(),
                &PayloadProjection::Present(expected_bytes)
            );
        }
        rt.shutdown().await.unwrap();
    }
    async fn expect_limit_exceeded(
        name: &str,
        records: Arc<Vec<Record>>,
        sample: Arc<Vec<Record>>,
        estimate: u64,
        worker: BulkWorkerOptions,
    ) {
        let rt = runtime(MemoryBackend::new());
        let job = rt
            .start_bulk_build(name, config(Metric::L2, false))
            .await
            .unwrap();
        let src = SampledSource::new(
            super::common::record_stream(records),
            super::common::record_stream(sample),
            estimate,
        )
        .unwrap();
        assert_eq!(
            job.complete(src, construction_options(), worker)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
        rt.shutdown().await.unwrap();
    }

    let dir = tempfile::tempdir().unwrap();
    let records: Arc<Vec<Record>> = Arc::new((0..160).map(record).collect());
    let sample: Arc<Vec<Record>> = Arc::new((0..4).map(record).collect());

    // 1-3. Row-count underestimate: tight workspace promotes in place, no-workspace fails closed,
    //      ample memory stays resident with zero disk I/O.
    run_sampled(
        "promote",
        Arc::clone(&records),
        Arc::clone(&sample),
        4,
        worker_options(&dir).with_memory_bytes(24 * 1024).unwrap(),
        false,
        None,
    )
    .await;
    expect_limit_exceeded(
        "no-ws",
        Arc::clone(&records),
        Arc::clone(&sample),
        4,
        no_ws_opts(24 * 1024),
    )
    .await;
    run_sampled(
        "resident",
        records,
        sample,
        4,
        worker_options(&dir),
        true,
        None,
    )
    .await;

    // 4. Un-sampled large `OpaquePayload`s exceeding Wave 1's resident bound promote to `Spilled`
    //    (baseline without payloads stays resident; no-workspace fails closed).
    let zero_payload: Arc<Vec<Record>> = Arc::new((0..80).map(record).collect());
    let payload_bytes = Bytes::from(vec![0xAB_u8; 1024]);
    let big_payload: Arc<Vec<Record>> = Arc::new(
        (0..80)
            .map(|i| record(i).with_payload(payload_bytes.clone()).unwrap())
            .collect(),
    );
    let pay_ws = worker_options(&dir).with_memory_bytes(64 * 1024).unwrap();
    run_sampled(
        "resident-no-payload",
        Arc::clone(&zero_payload),
        Arc::clone(&zero_payload),
        80,
        pay_ws.clone(),
        true,
        None,
    )
    .await;
    run_sampled(
        "promote-payload",
        Arc::clone(&big_payload),
        Arc::clone(&zero_payload),
        80,
        pay_ws,
        false,
        Some(payload_bytes),
    )
    .await;
    expect_limit_exceeded(
        "promote-payload-no-ws",
        big_payload,
        zero_payload,
        80,
        no_ws_opts(64 * 1024),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parallel_bulk_source_splits_complete_and_reject_surplus_or_duplicates() {
    struct SplitSource {
        parts: Vec<Arc<Vec<Record>>>,
        split_calls: Arc<AtomicUsize>,
    }

    impl BulkSource for SplitSource {
        type Records = std::vec::IntoIter<Result<Record>>;
        type Sample = std::vec::IntoIter<Result<Record>>;

        fn records(&self) -> Self::Records {
            let all: Vec<Result<Record>> = self
                .parts
                .iter()
                .flat_map(|p| p.iter().cloned().map(Ok))
                .collect();
            all.into_iter()
        }

        fn sample(&self) -> Option<(Self::Sample, u64)> {
            let sample: Vec<Result<Record>> = self
                .parts
                .iter()
                .flat_map(|p| p.iter().step_by(2).cloned().map(Ok))
                .collect();
            let total: u64 = self.parts.iter().map(|p| p.len() as u64).sum();
            Some((sample.into_iter(), total))
        }

        fn splits(&self) -> Option<Vec<Box<dyn Iterator<Item = Result<Record>> + Send>>> {
            self.split_calls.fetch_add(1, Ordering::SeqCst);
            Some(
                self.parts
                    .iter()
                    .map(|p| {
                        let items: Vec<Result<Record>> = p.iter().cloned().map(Ok).collect();
                        Box::new(items.into_iter())
                            as Box<dyn Iterator<Item = Result<Record>> + Send>
                    })
                    .collect(),
            )
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let opts = worker_options(&dir)
        .with_parallelism(4)
        .unwrap()
        .with_memory_bytes(2 * 1024 * 1024)
        .unwrap();
    let rt = runtime(MemoryBackend::new());

    let payload = Bytes::from(vec![0xCD_u8; 1024]);
    let p0 = Arc::new(
        (0..900)
            .map(|i| record(i).with_payload(payload.clone()).unwrap())
            .collect::<Vec<_>>(),
    );
    let p1 = Arc::new(
        (900..1800)
            .map(|i| record(i).with_payload(payload.clone()).unwrap())
            .collect::<Vec<_>>(),
    );
    let calls = Arc::new(AtomicUsize::new(0));
    let src = SplitSource {
        parts: vec![Arc::clone(&p0), Arc::clone(&p1)],
        split_calls: Arc::clone(&calls),
    };
    let job = rt
        .start_bulk_build("split-ok", config(Metric::L2, false))
        .await
        .unwrap();
    let (index, report) = job
        .complete_with_report(src, construction_options(), opts.clone())
        .await
        .unwrap();
    assert_eq!(report.records, 1800);
    assert!(!report.in_memory_mode);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_verified(&index, Some(1800)).await;

    // Duplicate Record ID spanning two splits fails closed with `RecordAlreadyExists`.
    let dup = SplitSource {
        parts: vec![
            p0,
            Arc::new(
                (899..1799)
                    .map(|i| record(i).with_payload(payload.clone()).unwrap())
                    .collect::<Vec<_>>(),
            ),
        ],
        split_calls: Arc::new(AtomicUsize::new(0)),
    };
    let dup_job = rt
        .start_bulk_build("split-dup", config(Metric::L2, false))
        .await
        .unwrap();
    assert_eq!(
        dup_job
            .complete(dup, construction_options(), opts)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::RecordAlreadyExists
    );
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_and_timed_out_spilled_complete_removes_scratch_dir_synchronously() {
    use std::time::{Duration, Instant};

    use ktann::api::OperationOptions;
    use tokio_util::sync::CancellationToken;

    // Cancel during Wave 0 (after `claim_epoch` committed and `ScratchDir` exists)
    // and during Pass 2 (before `claim_epoch`), plus expire deadline during Wave 0:
    // `complete()` must remove `ktann-bulk-*` synchronously before returning.
    for (stage_name, cancel_before_claim, use_deadline) in [
        ("pass2-cancel", true, false),
        ("wave0-cancel", false, false),
        ("wave0-deadline", false, true),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (gate, rt) = gated_runtime();
        let (job, records) = reservation(&rt, 80).await;
        // Force spilled mode so a `ktann-bulk-*` ScratchDir is created upfront.
        let opts = worker_options(&dir)
            .with_parallelism(1)
            .unwrap()
            .with_memory_bytes(8 * 1024)
            .unwrap();
        let ws = opts.workspace().unwrap().to_path_buf();

        let cancel = CancellationToken::new();
        let op_options = if use_deadline {
            OperationOptions::default().with_deadline(Instant::now() + Duration::from_millis(80))
        } else {
            OperationOptions::default().with_cancellation(cancel.clone())
        };

        let scoped_job = job.with_operation(op_options);
        let result = if cancel_before_claim {
            // Cancel during Pass 2 once `ScratchDir` is already present on disk.
            let cancel_c = cancel.clone();
            let ws_c = ws.clone();
            let pass = Arc::new(AtomicUsize::new(0));
            let source = move || {
                let p = pass.fetch_add(1, Ordering::SeqCst);
                let recs = Arc::clone(&records);
                let cancel = cancel_c.clone();
                let ws = ws_c.clone();
                (0..recs.len()).map(move |i| {
                    if p == 1 && i == 10 {
                        assert!(
                            spill_directories(&ws) >= 1,
                            "{stage_name}: ScratchDir must exist during Pass 2"
                        );
                        cancel.cancel();
                    }
                    Ok(recs[i].clone())
                })
            };
            scoped_job
                .complete(source, construction_options(), opts.clone())
                .await
        } else {
            // Gate commit 2 (first Wave 0 commit after `claim_epoch`), then cancel / expire.
            gate.arm(2);
            let worker = scoped_job.clone();
            let args = opts.clone();
            let handle = tokio::spawn(async move {
                worker
                    .complete(
                        super::common::record_stream(records),
                        construction_options(),
                        args,
                    )
                    .await
            });
            gate.wait().await;
            assert!(
                spill_directories(&ws) >= 1,
                "{stage_name}: ScratchDir must exist during Wave 0"
            );
            if use_deadline {
                tokio::time::sleep(Duration::from_millis(100)).await;
            } else {
                cancel.cancel();
            }
            gate.release.notify_one();
            handle.await.unwrap()
        };

        let expected = if use_deadline {
            ErrorKind::DeadlineExceeded
        } else {
            ErrorKind::Cancelled
        };
        assert_eq!(result.unwrap_err().kind(), expected, "{stage_name}");
        // Must ALREADY be 0 immediately upon return (no detached async removal race).
        assert_eq!(
            spill_directories(&ws),
            0,
            "{stage_name}: ScratchDir must be synchronously removed before complete() returns"
        );
        rt.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parallel_splits_abort_siblings_promptly_on_first_failure() {
    struct FailingSplitSource {
        sample: Arc<Vec<Record>>,
        pulled_splits: Arc<AtomicUsize>,
    }

    impl BulkSource for FailingSplitSource {
        type Records = std::vec::IntoIter<Result<Record>>;
        type Sample = std::vec::IntoIter<Result<Record>>;

        fn records(&self) -> Self::Records {
            self.sample
                .iter()
                .cloned()
                .map(Ok)
                .collect::<Vec<_>>()
                .into_iter()
        }

        fn sample(&self) -> Option<(Self::Sample, u64)> {
            Some((self.records(), 10_000))
        }

        fn splits(&self) -> Option<Vec<Box<dyn Iterator<Item = Result<Record>> + Send>>> {
            let mut out: Vec<Box<dyn Iterator<Item = Result<Record>> + Send>> = Vec::new();
            // Split 0 fails immediately with `Backend`.
            out.push(Box::new(std::iter::once(Err(ktann::api::Error::new(
                ErrorKind::Backend,
            )))));
            // Splits 1..32 each sleep briefly before yielding; once split 0 fails,
            // sibling workers must abort instead of draining all 31 remaining splits.
            for split_idx in 1..32_usize {
                let pulled = Arc::clone(&self.pulled_splits);
                let sample = Arc::clone(&self.sample);
                out.push(Box::new((0..sample.len()).map(move |i| {
                    if i == 0 {
                        pulled.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                    Ok(record((split_idx * 100 + i) as u64))
                })));
            }
            Some(out)
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let opts = worker_options(&dir)
        .with_parallelism(2)
        .unwrap()
        .with_memory_bytes(2 * 1024 * 1024)
        .unwrap();
    let rt = runtime(MemoryBackend::new());
    let sample = Arc::new((0..32).map(record).collect::<Vec<_>>());
    let pulled_splits = Arc::new(AtomicUsize::new(0));
    let job = rt
        .start_bulk_build("split-abort", config(Metric::L2, false))
        .await
        .unwrap();
    let err = job
        .complete(
            FailingSplitSource {
                sample,
                pulled_splits: Arc::clone(&pulled_splits),
            },
            construction_options(),
            opts.clone(),
        )
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Backend);
    assert!(
        pulled_splits.load(Ordering::SeqCst) < 8,
        "expected sibling workers to stop pulling splits after failure, pulled={}",
        pulled_splits.load(Ordering::SeqCst)
    );
    assert_eq!(spill_directories(opts.workspace().unwrap()), 0);
    rt.shutdown().await.unwrap();
}
