//! Complete worker, multi-worker collaboration, publication, and reclamation tests.

use super::*;
use ktann::api::BulkWorkerOptions;

pub(super) fn worker_options(dir: &tempfile::TempDir) -> BulkWorkerOptions {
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
        let runtime = runtime(memory.clone());
        let job = runtime.open_bulk_build("bulk").await.unwrap();
        job.run_worker(opts.clone()).await.unwrap(); // sealed Loaded state survives source relocation
        let index = job.complete(opts.clone()).await.unwrap();
        assert_eq!(index.logical_index_id(), id);
        assert_eq!(
            index.config().local_graph(),
            Some(ktann::api::LocalGraphConfig::default())
        );
        let reopened = runtime.open_index("bulk").await.unwrap();
        let hits = reopened
            .search(ktann::api::SearchRequest::new(record(0).vector().to_vec(), 1).unwrap())
            .await
            .unwrap();
        assert_eq!(hits.hits.len(), usize::from(count != 0));
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Published);
        assert_eq!(
            runtime.open_bulk_build("bulk").await.unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            job.abort().await.unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            runtime.open_index("bulk").await.unwrap().logical_index_id(),
            id
        );

        assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
        assert!(dir.path().join("relocated-source/manifest.bin").exists());
        let report = index.verify(VerifyOptions::default()).await.unwrap();
        assert!(
            report.complete && report.issues.is_empty(),
            "{:?}",
            report.issues
        );
        assert_eq!(report.objects.vector_records, count);
        for n in 0..count {
            let actual = index
                .get(record(n).id().clone(), GetOptions::default().with_payload())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(actual.vector(), record(n).vector());
            assert_eq!(
                actual.payload(),
                &record(n)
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
        runtime.drop_index("bulk").await.unwrap();
        let replacement = runtime
            .create_index("bulk", config(Metric::L2, true))
            .await
            .unwrap();
        assert_ne!(replacement.logical_index_id(), id);
        assert_eq!(
            job.publish().await.unwrap_err().kind(),
            ErrorKind::IndexNotFound
        );
        runtime.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sealed_backend_damage_is_terminal_and_cannot_publish() {
    for damage in ["extra", "missing", "different"] {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::new();
        let runtime = runtime(memory.clone());
        let (job, _) = reservation(&runtime, &dir, 19).await;
        let opts = worker_options(&dir).with_validate_before_activate(true);
        job.run_worker(opts.clone()).await.unwrap();
        let mut txn = memory.begin_write().await.unwrap();
        if damage != "missing" {
            txn.put(
                Bytes::from(
                    keys::record_key(
                        job.logical_index_id(),
                        record(if damage == "extra" { 999 } else { 0 }).id(),
                    )
                    .unwrap(),
                ),
                Bytes::from(
                    ValueCodec::for_index(job.index_manifest())
                        .encode(&PersistentValue::VectorRecord(
                            ktann::storage::values::VectorRecord::new(
                                record(if damage == "extra" { 999 } else { 0 }).id().clone(),
                                record(999).vector().to_vec(),
                                record(999).fields().to_vec(),
                            ),
                        ))
                        .unwrap(),
                ),
            )
            .await
            .unwrap();
        } else {
            txn.delete(Bytes::from(
                keys::record_key(job.logical_index_id(), record(0).id()).unwrap(),
            ))
            .await
            .unwrap();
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
            runtime.open_index("bulk").await.unwrap_err().kind(),
            ErrorKind::IndexBuilding
        );
        assert_eq!(
            job.run_worker(opts.clone()).await.unwrap_err().kind(),
            ErrorKind::Corruption
        );
        job.abort().await.unwrap();
        assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
        runtime.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_validation_reuses_slices_and_rejects_worker_takeover() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let runtime = Runtime::new(
        Gated {
            memory: memory.clone(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&runtime, &dir, 19).await;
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
    let index = runtime
        .open_bulk_build("bulk")
        .await
        .unwrap()
        .complete(opts)
        .await
        .unwrap();
    assert!(
        index
            .verify(VerifyOptions::default())
            .await
            .unwrap()
            .issues
            .is_empty()
    );
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_during_worker_execution_fences_writes_and_reclaims_workspace() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let runtime = Runtime::new(
        Gated {
            memory: memory.clone(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&runtime, &dir, 19).await;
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
    let report = runtime.cleanup_bulk_builds(10, None).await.unwrap();
    assert!(report.reclaimed() <= 1);
    assert_eq!(report.pending(), 0);
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    assert!(dir.path().join("source/manifest.bin").exists());
    runtime.shutdown().await.unwrap();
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
            let runtime = runtime(memory.clone());
            let (job, _) = reservation(&runtime, &dir, 19).await;
            let opts = worker_options(&dir).with_validate_before_activate(true);
            job.run_worker(opts.clone()).await.unwrap();
            let mut plan = vec![CommitFault::Normal; point];
            plan.push(fault);
            memory.set_fault_plan(plan).unwrap();
            let index = job.complete(opts).await.unwrap();
            assert!(
                index
                    .verify(VerifyOptions::default())
                    .await
                    .unwrap()
                    .issues
                    .is_empty()
            );
            assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Published);
            runtime.shutdown().await.unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_claim_and_chunk_unknown_outcomes_recover() {
    for fault in [CommitFault::UnknownApplied, CommitFault::UnknownNotApplied] {
        for position in [0, 1, 2] {
            let dir = tempfile::tempdir().unwrap();
            let memory = MemoryBackend::with_test_config(TestConfig::default());
            let runtime = runtime(memory.clone());
            let (job, _) = reservation(&runtime, &dir, 19).await;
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
            assert!(
                index
                    .verify(VerifyOptions::default())
                    .await
                    .unwrap()
                    .issues
                    .is_empty()
            );
            assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
            runtime.shutdown().await.unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_wins_against_a_prepared_publication_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let runtime = Runtime::new(
        Gated {
            memory: memory.clone(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&runtime, &dir, 19).await;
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
    let _ = runtime.cleanup_bulk_builds(10, None).await.unwrap();
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preparation_failure_is_durable_and_partial_files_are_owned_until_abort() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let runtime = runtime(memory.clone());
    let (job, _) = reservation(&runtime, &dir, 19).await;
    let opts = worker_options(&dir)
        .with_memory_bytes(8 * 1024) // trigger disk mode
        .unwrap()
        .with_scratch_bytes(100) // fail scratch quota
        .unwrap();
    assert_eq!(
        job.run_worker(opts.clone()).await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        runtime
            .open_bulk_build("bulk")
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
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cleanup_outcome_unknown_and_pagination_are_recoverable_after_drop() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let runtime = runtime(memory.clone());
    let (job, _) = reservation(&runtime, &dir, 19).await;
    let opts = worker_options(&dir)
        .with_memory_bytes(8 * 1024) // trigger disk mode so owned scratch files exist before cleanup
        .unwrap();
    job.run_worker(opts.clone()).await.unwrap();
    runtime.drop_index("bulk").await.unwrap();
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 1);
    memory
        .set_fault_plan(vec![CommitFault::UnknownApplied])
        .unwrap();
    let page = runtime.cleanup_bulk_builds(1, None).await.unwrap();
    assert_eq!(page.reclaimed(), 1);
    assert_eq!(page.pending(), 0);
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    assert_eq!(
        runtime
            .cleanup_bulk_builds(1, page.next())
            .await
            .unwrap()
            .reclaimed(),
        0
    );
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_publishers_resolve_the_same_active_identity() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let runtime = Runtime::new(
        Gated {
            memory: memory.clone(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&runtime, &dir, 19).await;
    let opts = worker_options(&dir).with_validate_before_activate(true);
    job.run_worker(opts.clone()).await.unwrap();
    gate.arm(2);
    let other = job.clone();
    let pending = tokio::spawn(async move { other.complete(opts).await });
    gate.wait().await;
    let first = job.publish().await.unwrap();
    gate.release.notify_one();
    let second = pending.await.unwrap().unwrap();
    assert_eq!(first.logical_index_id(), second.logical_index_id());
    job.cleanup().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_worker_takeover_fences_stale_writer_lanes() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let runtime = Runtime::new(
        Gated {
            memory: memory.clone(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&runtime, &dir, 19).await;
    let opts = worker_options(&dir).with_parallelism(1).unwrap();
    gate.arm(2);
    let old = job.clone();
    let old_options = opts.clone();
    let pending = tokio::spawn(async move { old.run_worker(old_options).await });
    gate.wait().await;
    job.run_worker(opts.clone()).await.unwrap();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::BulkBuildSuperseded
    );
    let index = job.publish().await.unwrap();
    let verified = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(verified.complete && verified.issues.is_empty());
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn premature_publish_does_not_fail_an_in_progress_load() {
    for commit in [1, 2, 3] {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::with_test_config(TestConfig::default());
        let gate = Arc::new(Gate::default());
        let runtime = Runtime::new(
            Gated {
                memory: memory.clone(),
                gate: gate.clone(),
            },
            RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
        )
        .unwrap();
        let (job, _) = reservation(&runtime, &dir, 19).await;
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
        let index = job.publish().await.unwrap();
        assert!(
            index
                .verify(VerifyOptions::default())
                .await
                .unwrap()
                .issues
                .is_empty()
        );
        runtime.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn complete_resumes_after_concurrent_publication_and_reclaimed_paths() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let runtime = Runtime::new(
        Gated {
            memory: memory.clone(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&runtime, &dir, 73).await;
    let options = worker_options(&dir).with_parallelism(1).unwrap();
    gate.arm(1);
    let worker = job.clone();
    let first_options = options.clone();
    let pending = tokio::spawn(async move { worker.complete(first_options).await });
    gate.wait().await;
    let first = job.complete(options.clone()).await.unwrap();
    gate.release.notify_one();
    let second = pending.await.unwrap().unwrap();
    assert_eq!(first.logical_index_id(), second.logical_index_id());
    fs::remove_dir_all(dir.path().join("source")).unwrap();
    fs::remove_dir_all(options.workspace().unwrap()).unwrap();
    let recovered = job.complete(options).await.unwrap();
    assert_eq!(recovered.logical_index_id(), first.logical_index_id());
    let report = recovered.verify(VerifyOptions::default()).await.unwrap();
    assert!(report.complete && report.issues.is_empty());
    assert_eq!(report.objects.vector_records, 73);
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completed_validation_publishes_without_workspace_files() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let runtime = Runtime::new(
        Gated {
            memory: memory.clone(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&runtime, &dir, 0).await;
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
    let index = job.complete(options).await.unwrap();
    assert!(
        index
            .verify(VerifyOptions::default())
            .await
            .unwrap()
            .issues
            .is_empty()
    );
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn collaborative_workers_execute_disjoint_units_and_reclaim_crashed_leases() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt1 = runtime(memory.clone());
    let rt2 = runtime(memory.clone());
    let rt3 = runtime(memory.clone());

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
            construction_options()
                .with_refinement_rounds(Some(1))
                .unwrap(),
        )
        .await
        .unwrap();
    let job2 = rt2.open_bulk_build("collab").await.unwrap();
    let job3 = rt3.open_bulk_build("collab").await.unwrap();

    let default_worker = BulkWorkerOptions::new();
    let opts = worker_options(&dir)
        .with_distributed_workers(3)
        .unwrap()
        .with_parallelism(2)
        .unwrap()
        .with_unit_lease(Duration::from_millis(80))
        .unwrap()
        .with_txn_limits(
            default_worker.max_txn_mutations(),
            default_worker.max_txn_bytes(),
        )
        .unwrap();

    // Start worker 1, cancel it mid-flight to leave leased units, and let workers 2 & 3 finish!
    let cancel = CancellationToken::new();
    let c_tok = cancel.clone();
    let o1 = opts.clone();
    let w1 = tokio::spawn(async move {
        let ctrl = OperationOptions::default().with_cancellation(c_tok);
        let _ = job1.run_worker_with_control(o1, ctrl).await;
    });
    tokio::time::sleep(Duration::from_millis(15)).await;
    cancel.cancel();
    let _ = w1.await;

    let o2 = opts.clone();
    let o3 = opts.clone();
    let (r2, r3) = tokio::join!(job2.complete(o2), job3.complete(o3));
    let idx = r2.unwrap();
    assert_eq!(idx.logical_index_id(), r3.unwrap().logical_index_id());
    let verified = idx.verify(VerifyOptions::default()).await.unwrap();
    assert!(verified.complete && verified.issues.is_empty());
    assert_eq!(verified.objects.vector_records, 250);

    rt1.shutdown().await.unwrap();
    rt2.shutdown().await.unwrap();
    rt3.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unkeyed_build_reports_real_stage_metrics_and_reuses_published_index() {
    let dir = tempfile::tempdir().unwrap();
    let runtime = runtime(MemoryBackend::new());
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config(Metric::Cosine, false),
        4_000_000,
        (0..73).rev().map(|id| Ok(record(id))),
    )
    .unwrap();
    let job = runtime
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
    assert!(report.in_memory_mode());
    assert_eq!(report.scratch_written_bytes(), 0);
    assert_eq!(report.records(), 73);
    assert_eq!(report.trees(), 1);
    assert_eq!(report.rotation_seed(), job.index_manifest().rotation_seed());

    let (_, reused) = job
        .complete_with_report(opts, Default::default())
        .await
        .unwrap();
    assert!(reused.ingest().is_zero() && reused.construct().is_zero() && reused.emit().is_zero());

    let verified = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(verified.complete && verified.issues.is_empty());
    assert_eq!(verified.objects.vector_records, 73);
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
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn collaborative_halo_heterogeneous_memory_and_corrupt_plan_fail_closed() {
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
    let job1 = rt1
        .start_bulk_build(
            "halo-conv",
            &input,
            BulkBuildOptions::new()
                .with_sample_items(16)
                .unwrap()
                .with_refinement_rounds(Some(4))
                .unwrap(),
        )
        .await
        .unwrap();
    let job2 = rt2.open_bulk_build("halo-conv").await.unwrap();

    // Collaborative peers starting concurrently from a cold workspace with diverging
    // `memory_bytes` (producing different `target_shard_rows` and `max_halo_leaves`) must
    // atomically elect one `plan-e1.bin`, converge on its bound layout, and recompute
    // identical `LeafPlan`s in memory (no `leafkeys.bin`).
    let opts1 = worker_options(&dir)
        .with_distributed_workers(2)
        .unwrap()
        .with_parallelism(2)
        .unwrap()
        .with_memory_bytes(64 * 1024)
        .unwrap();
    let opts2 = worker_options(&dir)
        .with_distributed_workers(2)
        .unwrap()
        .with_parallelism(2)
        .unwrap()
        .with_memory_bytes(512 * 1024)
        .unwrap();

    let (r1, r2) = tokio::join!(job1.complete(opts1), job2.complete(opts2));
    let idx = r1.unwrap();
    assert_eq!(idx.logical_index_id(), r2.unwrap().logical_index_id());
    let verified = idx.verify(VerifyOptions::default()).await.unwrap();
    assert!(verified.complete && verified.issues.is_empty());
    assert_eq!(verified.objects.vector_records, 120);

    // Collaborative peer with a different `workspace` root must still be rejected (`InvalidArgument`),
    // and no `leafkeys-e*.bin` file is persisted in the workspace directory.
    let dir_ws_a = tempfile::tempdir().unwrap();
    let dir_ws_b = tempfile::tempdir().unwrap();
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
    // Reset phase to Preparing so a peer attempts to join the active workspace with another root.
    let mut wtxn = memory.begin_write().await.unwrap();
    let state_key = Bytes::from(keys::build_state_key(job_ws.logical_index_id()));
    let reserved = ktann::storage::values::ValueCodec::bootstrap()
        .encode(&PersistentValue::BuildState(
            ktann::storage::values::BuildState::reserved(job_ws.descriptor().clone()),
        ))
        .unwrap();
    wtxn.put(state_key, Bytes::from(reserved)).await.unwrap();
    wtxn.commit().await.unwrap();
    assert_eq!(
        job_ws.run_worker(opts_b).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    job_ws.abort().await.unwrap();

    // Corrupt `plan-e1.bin` (`total_shards = 0` on non-empty input with valid checksum) fails closed
    // when a collaborative peer loads the shared plan file.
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
            let mut corrupt_body = Vec::new();
            corrupt_body.extend_from_slice(b"KTANNPL3");
            corrupt_body.extend_from_slice(&16_384_u64.to_be_bytes()); // target_shard_rows
            corrupt_body.extend_from_slice(&32_u32.to_be_bytes()); // max_halo_leaves
            corrupt_body.extend_from_slice(&0_u32.to_be_bytes()); // light_shard_start
            corrupt_body.extend_from_slice(&0_u32.to_be_bytes()); // light_shard_count
            corrupt_body.extend_from_slice(&0_u32.to_be_bytes()); // total_shards = 0 for 120 items!
            corrupt_body.extend_from_slice(&0_u32.to_be_bytes()); // id_bounds_len
            corrupt_body.extend_from_slice(&0_u32.to_be_bytes()); // heavy_len
            let csum = xxhash_rust::xxh3::xxh3_64(&corrupt_body);
            corrupt_body.extend_from_slice(&csum.to_be_bytes());
            fs::write(entry.path().join("plan-e1.bin"), corrupt_body).unwrap();
        }
    }
    // Reset `BuildState` to reserved (`epoch = 0`, `Preparing`) so a collaborative peer
    // starts epoch 1 and runs `ShardPlan::load` on the corrupted `plan-e1.bin`.
    let mut wtxn = memory.begin_write().await.unwrap();
    let reserved = ktann::storage::values::ValueCodec::bootstrap()
        .encode(&PersistentValue::BuildState(
            ktann::storage::values::BuildState::reserved(job_bad.descriptor().clone()),
        ))
        .unwrap();
    wtxn.put(
        Bytes::from(keys::build_state_key(job_bad.logical_index_id())),
        Bytes::from(reserved),
    )
    .await
    .unwrap();
    wtxn.commit().await.unwrap();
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
    let runtime = runtime(memory.clone());
    let (job, _) = reservation(&runtime, &dir, 23).await;
    let opts = worker_options(&dir)
        .with_memory_bytes(8 * 1024) // trigger disk mode so workspace scratch files exist
        .unwrap();
    job.run_worker(opts.clone()).await.unwrap();
    runtime.drop_index("bulk").await.unwrap();
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 1);

    // Inject a RetryableAbort on the BuildWorkspace delete transaction after filesystem
    // removal has already run outside the transaction; cleanup must retry cleanly.
    memory
        .set_fault_plan(vec![CommitFault::Abort, CommitFault::Normal])
        .unwrap();
    job.cleanup().await.unwrap();
    assert_eq!(artifact_directories(opts.workspace().unwrap()), 0);
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn status_during_loading_is_bounded_without_scanning_build_units() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let runtime = runtime(memory.clone());
    let (job, _) = reservation(&runtime, &dir, 17).await;
    let id = job.logical_index_id();
    job.run_worker(worker_options(&dir)).await.unwrap();
    assert!(matches!(
        job.status().await.unwrap(),
        BulkBuildStatus::Loaded { .. }
    ));

    // Rewrite the persisted BuildState to `Loading` and plant corrupt bytes under
    // `STAGE_EMIT_LEAVES` (`stage = 32`): `job.status()` must read `BuildState` in O(1)
    // without scanning `BuildUnit` ranges.
    let state_key = Bytes::from(keys::build_state_key(id));
    let unit_key = Bytes::from(keys::build_unit_key(id, 32, 0));
    let mut rtxn = memory.begin_read().await.unwrap();
    let mut raw = rtxn.get(state_key.clone()).await.unwrap().unwrap().to_vec();
    drop(rtxn);
    // Descriptor prefix length: 1 (tag) + 4 + source.len() + 4 + 90 (input) + 8 + 1.
    let source_len = u32::from_be_bytes(raw[1..5].try_into().unwrap()) as usize;
    let phase_offset = 1 + 4 + source_len + 4 + 90 + 8 + 1;
    // Mutable suffix begins with `[phase: 1]`.
    raw[phase_offset] = 1; // Loading
    let mut txn = memory.begin_write().await.unwrap();
    txn.put(state_key, Bytes::from(raw)).await.unwrap();
    txn.put(
        unit_key.clone(),
        Bytes::from_static(b"not-scanned-during-loading-status"),
    )
    .await
    .unwrap();
    txn.commit().await.unwrap();

    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Loading);

    // Clean up the synthetic corrupt unit key before aborting via range scan.
    let mut txn = memory.begin_write().await.unwrap();
    txn.delete(unit_key).await.unwrap();
    txn.commit().await.unwrap();
    job.abort().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn collaborative_publish_before_cleanup_verifies_cleanly_on_non_clear_range_backend() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(Metric::L2, true);
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        cfg.clone(),
        1024 * 1024,
        (0..24).map(|n| Ok(record(n))),
    )
    .unwrap();
    let memory = MemoryBackend::new();
    assert!(!memory.capabilities().transactional_clear_range);
    let runtime = runtime(memory.clone());

    let job = runtime
        .start_bulk_build("collab-verify", &input, construction_options())
        .await
        .unwrap();
    let opts = worker_options(&dir).with_distributed_workers(2).unwrap();
    let lock_path = opts.workspace().unwrap().join(".ktann-build-lock");
    job.run_worker(opts).await.unwrap();

    // Hold a shared workspace lock during `publish()` so post-activation `cleanup()`
    // returns `BulkBuildBusy` and is swallowed, leaving collaborative `0x06` units in place.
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

    let mut raw_rtxn = memory.begin_read().await.unwrap();
    let unit_range = keys::KeyRange::new(
        keys::build_unit_key(id, 0, 0),
        keys::build_unit_key(id, u8::MAX, u32::MAX),
    );
    let pre_cleanup_units = raw_rtxn
        .scan(
            &unit_range,
            ScanLimits {
                item_limit: 10,
                byte_limit: 64 * 1024,
            },
        )
        .await
        .unwrap();
    assert!(
        !pre_cleanup_units.items().is_empty(),
        "non-clear_range collaborative publish should leave 0x06 units until cleanup"
    );
    drop(raw_rtxn);

    let verified = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        verified.complete && verified.issues.is_empty(),
        "verify before cleanup must succeed: {:?}",
        verified.issues
    );
    assert_eq!(verified.objects.vector_records, 24);

    drop(shared_lock);
    runtime.cleanup_bulk_builds(8, None).await.unwrap();
    let mut raw_rtxn = memory.begin_read().await.unwrap();
    let post_cleanup_units = raw_rtxn
        .scan(
            &unit_range,
            ScanLimits {
                item_limit: 10,
                byte_limit: 64 * 1024,
            },
        )
        .await
        .unwrap();
    assert!(post_cleanup_units.items().is_empty());
    drop(raw_rtxn);

    let verified_after = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        verified_after.complete && verified_after.issues.is_empty(),
        "{:?}",
        verified_after.issues
    );
    runtime.shutdown().await.unwrap();
}

#[derive(Clone)]
struct ScanCountingBackend {
    inner: MemoryBackend,
    serving_scans: Arc<AtomicUsize>,
}

struct ScanCountingReadTxn {
    inner: MemoryReadTxn,
    serving_scans: Arc<AtomicUsize>,
}

impl ReadOps for ScanCountingReadTxn {
    async fn get(&mut self, k: Bytes) -> Result<Option<Bytes>> {
        self.inner.get(k).await
    }

    async fn batch_get(&mut self, k: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.inner.batch_get(k).await
    }

    async fn scan(&mut self, r: &KeyRange, l: ScanLimits) -> Result<ScanPage> {
        // Count scans touching serving-data key kinds (`[0x01, id, 0x01..0x05)`).
        if r.start().len() >= 10 && r.start()[0] == 0x01 && (1..=4).contains(&r.start()[9]) {
            self.serving_scans.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.scan(r, l).await
    }

    async fn batch_scan(&mut self, r: &[KeyRange], l: ScanLimits) -> Result<Vec<ScanPage>> {
        self.inner.batch_scan(r, l).await
    }
}

impl ktann::storage::backend::ReadTxn for ScanCountingReadTxn {}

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
            serving_scans: Arc::clone(&self.serving_scans),
        })
    }

    async fn begin_write(&self) -> Result<MemoryWriteTxn<'_>> {
        self.inner.begin_write().await
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_validate_before_activate_false_skips_db_readback_and_verifies_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let serving_scans = Arc::new(AtomicUsize::new(0));
    let backend = ScanCountingBackend {
        inner: MemoryBackend::new(),
        serving_scans: Arc::clone(&serving_scans),
    };
    let rt = Runtime::new(
        backend,
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let (job, _) = reservation(&rt, &dir, 73).await;
    let opts = worker_options(&dir);
    assert!(!opts.validate_before_activate());

    let index = job.complete(opts).await.unwrap();
    assert_eq!(
        serving_scans.load(Ordering::SeqCst),
        0,
        "default validate_before_activate=false must skip serving-data DB readback"
    );
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
    assert_eq!(report.objects.vector_records, 73);

    // Explicitly opting into `validate_before_activate(true)` scans serving data.
    let dir2 = tempfile::tempdir().unwrap();
    let input2 = InputSnapshot::create(
        &dir2.path().join("source"),
        config(Metric::L2, true),
        1024 * 1024,
        (0..73).map(|id| Ok(record(id))),
    )
    .unwrap();
    let job2 = rt
        .start_bulk_build("bulk-val", &input2, construction_options())
        .await
        .unwrap();
    serving_scans.store(0, Ordering::SeqCst);
    let opts_val = worker_options(&dir2).with_validate_before_activate(true);
    assert!(opts_val.validate_before_activate());
    let index2 = job2.complete(opts_val).await.unwrap();
    assert!(
        serving_scans.load(Ordering::SeqCst) > 0,
        "validate_before_activate=true must execute frozen serving-data validation scans"
    );
    let report2 = index2.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report2.complete && report2.issues.is_empty(),
        "{:?}",
        report2.issues
    );
    assert_eq!(report2.objects.vector_records, 73);
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn publish_with_validation_on_loaded_without_kv_lthash_fails_closed_without_poisoning() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt = runtime(memory.clone());

    // 1. Non-empty index loaded with default `validate_before_activate = false` (disk-spill mode).
    let (job, _) = reservation(&rt, &dir, 73).await;
    let opts_no_val = worker_options(&dir).with_memory_bytes(8 * 1024).unwrap();
    assert!(!opts_no_val.validate_before_activate());
    job.run_worker(opts_no_val.clone()).await.unwrap();

    // Requesting `validate_before_activate = true` on a `Loaded` build whose `expected_kv_lthash`
    // was skipped must fail closed with `InvalidArgument` (never false `Corruption`) and leave
    // the build unpoisoned so direct `publish()` still succeeds.
    let err = job
        .complete(opts_no_val.clone().with_validate_before_activate(true))
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    assert!(matches!(
        job.status().await.unwrap(),
        BulkBuildStatus::Loaded { .. }
    ));

    let index = job.publish().await.unwrap();
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
    assert_eq!(report.objects.vector_records, 73);

    // 2. Empty snapshot loaded with `validate_before_activate = false` obeys the same contract.
    let dir_empty = tempfile::tempdir().unwrap();
    let empty_input = InputSnapshot::create(
        &dir_empty.path().join("source"),
        config(Metric::L2, true),
        1024 * 1024,
        std::iter::empty(),
    )
    .unwrap();
    let job_empty = rt
        .start_bulk_build("bulk-empty-no-val", &empty_input, construction_options())
        .await
        .unwrap();
    let opts_empty = worker_options(&dir_empty);
    job_empty.run_worker(opts_empty.clone()).await.unwrap();
    let err_empty = job_empty
        .complete(opts_empty.with_validate_before_activate(true))
        .await
        .unwrap_err();
    assert_eq!(err_empty.kind(), ErrorKind::InvalidArgument);
    let empty_index = job_empty.publish().await.unwrap();
    let empty_report = empty_index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        empty_report.complete && empty_report.issues.is_empty(),
        "{:?}",
        empty_report.issues
    );
    assert_eq!(empty_report.objects.vector_records, 0);

    // 3. Collaborative peer requesting `validate_before_activate = true` cannot join an
    // active epoch claimed without `expected_kv_lthash` and does not poison the build.
    let dir_collab = tempfile::tempdir().unwrap();
    let collab_input = InputSnapshot::create(
        &dir_collab.path().join("source"),
        config(Metric::L2, true),
        1024 * 1024,
        (0..24).map(|id| Ok(record(id))),
    )
    .unwrap();
    let job_collab = rt
        .start_bulk_build("bulk-collab-no-val", &collab_input, construction_options())
        .await
        .unwrap();
    let opts_collab = worker_options(&dir_collab)
        .with_distributed_workers(2)
        .unwrap();
    job_collab.run_worker(opts_collab.clone()).await.unwrap();
    // Flip persisted phase from Loaded (2) to Preparing (0) with `expected_kv_lthash = None`
    // to simulate an in-flight epoch 1 claimed with `validate_before_activate = false`.
    let state_key = Bytes::from(keys::build_state_key(job_collab.logical_index_id()));
    let mut rtxn = memory.begin_read().await.unwrap();
    let mut raw = rtxn.get(state_key.clone()).await.unwrap().unwrap().to_vec();
    drop(rtxn);
    let source_len = u32::from_be_bytes(raw[1..5].try_into().unwrap()) as usize;
    let phase_offset = 1 + 4 + source_len + 4 + 90 + 8 + 1;
    raw[phase_offset] = 0; // Preparing
    let mut wtxn = memory.begin_write().await.unwrap();
    wtxn.put(state_key, Bytes::from(raw)).await.unwrap();
    wtxn.commit().await.unwrap();

    let err_join = job_collab
        .run_worker(opts_collab.clone().with_validate_before_activate(true))
        .await
        .unwrap_err();
    assert_eq!(err_join.kind(), ErrorKind::InvalidArgument);
    assert_eq!(
        job_collab.status().await.unwrap(),
        BulkBuildStatus::Preparing
    );
    // Peer with matching `validate_before_activate = false` completes and publishes cleanly.
    let collab_index = job_collab.complete(opts_collab).await.unwrap();
    let collab_report = collab_index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        collab_report.complete && collab_report.issues.is_empty(),
        "{:?}",
        collab_report.issues
    );
    assert_eq!(collab_report.objects.vector_records, 24);

    rt.shutdown().await.unwrap();
}
