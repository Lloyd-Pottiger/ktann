//! Logical Index lifecycle contract tests.

use bytes::Bytes;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, IndexName, LogicalIndexId, Metric,
    RuntimeConfig, Value,
};
use ktann::storage::backend::{Backend, WriteTxn};
use ktann::storage::keys;
use ktann::storage::values::{
    IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry, VectorRecord,
};
use ktann::storage::{ReadLogicalTxn, WriteLogicalTxn};

use crate::support::builders::seed_named_index;
use crate::support::{CommitFault, CommitOutcome, Durability, MemoryBackend, TestConfig};

fn backend(config: TestConfig) -> MemoryBackend {
    MemoryBackend::with_test_config(config)
}

fn durable_config() -> TestConfig {
    TestConfig {
        durability: Durability::Durable,
        ..TestConfig::default()
    }
}

fn config() -> IndexConfig {
    IndexConfig::new(2, Metric::L2)
        .expect("valid dimension")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("valid field"),
        ])
        .expect("valid fields")
}

fn config_with_dimension(dimension: usize) -> IndexConfig {
    IndexConfig::new(dimension, Metric::L2).expect("valid config")
}

fn make_runtime(backend: MemoryBackend) -> ktann::runtime::Runtime<MemoryBackend> {
    ktann::runtime::Runtime::new(
        backend,
        RuntimeConfig::default()
            .with_attempts(2, 4)
            .expect("valid attempts"),
    )
    .expect("test runs on a multi-thread runtime")
}

fn id(value: u64) -> LogicalIndexId {
    LogicalIndexId::new(value).expect("nonzero test id")
}

fn name(value: &str) -> IndexName {
    IndexName::new(value).expect("valid test name")
}

async fn read_manifest(backend: &MemoryBackend, name: &IndexName) -> Option<IndexManifest> {
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::bootstrap(raw);
    let entry_bytes = txn
        .get_raw(Bytes::from(keys::name_directory_key(name)))
        .await
        .expect("read name")?;
    let entry = IndexNameEntry::decode(&entry_bytes).expect("decode name entry");
    let manifest_bytes = txn
        .get_raw(Bytes::from(keys::manifest_key(entry.logical_index_id())))
        .await
        .expect("read manifest")?;
    Some(IndexManifest::decode(&manifest_bytes).expect("decode manifest"))
}

async fn read_allocator(backend: &MemoryBackend) -> u64 {
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::bootstrap(raw);
    match txn
        .get_raw(Bytes::from(keys::index_id_allocator_key()))
        .await
        .expect("read allocator")
    {
        Some(bytes) => IndexIdAllocator::decode(&bytes)
            .expect("decode allocator")
            .high_water(),
        None => 0,
    }
}

async fn seed_allocator(backend: &MemoryBackend, high_water: u64) {
    let raw = backend.begin_write().await.expect("begin write");
    let limits = backend.hard_limits();
    let budget = backend.admission_budget();
    let mut txn = WriteLogicalTxn::bootstrap(raw, limits, budget);
    txn.put_bytes(
        keys::index_id_allocator_key(),
        IndexIdAllocator::new(high_water).encode(),
    )
    .await
    .expect("put allocator");
    txn.commit().await.expect("commit allocator");
}

async fn seed_index_owned_keys(backend: &MemoryBackend, manifest: &IndexManifest, count: usize) {
    for item in 0..count {
        let record_id = Bytes::copy_from_slice(format!("record-{item:03}").as_bytes());
        let raw_key = Bytes::from(
            keys::record_key(manifest.logical_index_id(), &record_id).expect("record key"),
        );
        let raw_value = Bytes::from(
            VectorRecord::new(vec![1.0_f32, 2.0_f32], vec![Value::I64(item as i64)])
                .encode(manifest)
                .expect("encode record"),
        );
        let mut raw = backend.begin_write().await.expect("begin write");
        raw.put(raw_key, raw_value).await.expect("put record");
        raw.commit().await.expect("commit record");
    }
}

async fn assert_drop_complete(backend: &MemoryBackend, name: &IndexName) {
    assert_eq!(read_manifest(backend, name).await, None);
    assert_eq!(backend.db_key_count(), 1, "only the allocator remains");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn create_open_and_drop_basic_contract() {
    let shared = backend(durable_config());
    let runtime = make_runtime(shared.clone());

    let index = runtime
        .create_index("docs", config())
        .await
        .expect("create index");
    assert_eq!(index.logical_index_id(), id(1));
    assert_eq!(index.config(), &config());
    assert_eq!(index.name().as_str(), "docs");

    let opened = runtime.open_index("docs").await.expect("open index");
    assert_eq!(opened.logical_index_id(), index.logical_index_id());
    assert_eq!(opened.config(), index.config());

    assert_eq!(
        runtime
            .create_index("docs", config_with_dimension(3))
            .await
            .expect_err("conflicting create")
            .kind(),
        ErrorKind::IndexAlreadyExists
    );

    for changed in [
        config().with_leaf_partition_entries(1, 512).unwrap(),
        config().with_leaf_partition_entries(64, 256).unwrap(),
        config().with_internal_partition_entries(1, 512).unwrap(),
        config().with_internal_partition_entries(64, 256).unwrap(),
    ] {
        assert_eq!(
            runtime
                .create_index("docs", changed)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::IndexAlreadyExists
        );
    }

    runtime.drop_index("docs").await.expect("drop index");
    assert_drop_complete(&shared, &name("docs")).await;
    assert_eq!(
        runtime
            .open_index("docs")
            .await
            .expect_err("open missing")
            .kind(),
        ErrorKind::IndexNotFound
    );
    runtime.drop_index("docs").await.expect("idempotent drop");

    let recreated = runtime
        .create_index("docs", config())
        .await
        .expect("recreate index");
    assert_eq!(recreated.logical_index_id(), id(2));
    runtime.drop_index("docs").await.expect("drop recreated");

    // Keyed multi-field and minimal field-less configurations round-trip
    // through create, open, and drop unchanged.
    let keyed = IndexConfig::new(4, Metric::Cosine)
        .expect("valid config")
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::I64).expect("valid field"),
            FieldSchema::new("tag", DataType::String).expect("valid field"),
            FieldSchema::new("note", DataType::String).expect("valid field"),
        ])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree keys");
    let minimal = IndexConfig::new(1, Metric::InnerProduct).expect("minimal config");
    for (index_name, config) in [("keyed", keyed), ("minimal", minimal)] {
        let created = runtime
            .create_index(index_name, config.clone())
            .await
            .expect("create");
        assert_eq!(created.config(), &config);
        let opened = runtime.open_index(index_name).await.expect("open");
        assert_eq!(opened.config(), &config);
        runtime.drop_index(index_name).await.expect("drop");
        assert_drop_complete(&shared, &name(index_name)).await;
    }

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_names_and_configs_fail_before_storage_work() {
    let shared = backend(durable_config());
    let runtime = make_runtime(shared.clone());

    assert_eq!(
        runtime
            .create_index("", config())
            .await
            .expect_err("empty name")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        runtime
            .open_index("missing")
            .await
            .expect_err("missing index")
            .kind(),
        ErrorKind::IndexNotFound
    );
    assert_eq!(
        IndexConfig::new(0, Metric::L2)
            .expect_err("invalid config")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(shared.db_key_count(), 0);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn create_retries_definite_aborts_without_reallocating() {
    let shared = backend(durable_config());
    shared
        .set_fault_plan(vec![CommitFault::Abort, CommitFault::Normal])
        .expect("set plan");
    let runtime = make_runtime(shared.clone());

    let index = runtime
        .create_index("docs", config())
        .await
        .expect("create retries");
    assert_eq!(index.logical_index_id(), id(1));
    assert_eq!(read_allocator(&shared).await, 1);
    let outcomes = shared
        .history()
        .into_iter()
        .map(|entry| entry.outcome)
        .collect::<Vec<_>>();
    assert_eq!(
        outcomes,
        vec![CommitOutcome::Aborted, CommitOutcome::Committed]
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_applied_create_recovers_without_allocating_a_new_id() {
    let shared = backend(durable_config());
    shared
        .set_fault_plan(vec![CommitFault::UnknownApplied])
        .expect("set plan");
    let runtime = make_runtime(shared.clone());

    let recovered = runtime
        .create_index("docs", config())
        .await
        .expect("recover applied create");
    assert_eq!(recovered.logical_index_id(), id(1));
    assert_eq!(read_allocator(&shared).await, 1);

    let identical = runtime
        .create_index("docs", config())
        .await
        .expect("identical retry");
    assert_eq!(identical.logical_index_id(), id(1));
    assert_eq!(read_allocator(&shared).await, 1);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_not_applied_create_never_reallocates_a_missing_name() {
    let shared = backend(durable_config());
    shared
        .set_fault_plan(vec![CommitFault::UnknownNotApplied])
        .expect("set plan");
    let runtime = make_runtime(shared.clone());

    assert_eq!(
        runtime
            .create_index("docs", config())
            .await
            .expect_err("unknown create")
            .kind(),
        ErrorKind::CommitOutcomeUnknown
    );
    assert_eq!(read_allocator(&shared).await, 0);

    let retried = runtime
        .create_index("docs", config())
        .await
        .expect("retry after unknown create");
    assert_eq!(retried.logical_index_id(), id(1));
    assert_eq!(read_allocator(&shared).await, 1);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_applied_create_reports_a_later_conflicting_config() {
    let shared = backend(durable_config());
    shared
        .set_fault_plan(vec![CommitFault::UnknownApplied])
        .expect("set plan");
    let runtime = make_runtime(shared.clone());
    runtime
        .create_index("docs", config())
        .await
        .expect("applied create recovers");

    assert_eq!(
        runtime
            .create_index("docs", config_with_dimension(3))
            .await
            .expect_err("conflicting create")
            .kind(),
        ErrorKind::IndexAlreadyExists
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn clear_range_drop_is_atomic_and_recovers_unknown_outcomes() {
    let shared = backend(durable_config());
    let seeded = seed_named_index(
        &shared,
        &name("docs"),
        id(5),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    seed_index_owned_keys(&shared, &seeded, 20).await;
    shared
        .set_fault_plan(vec![CommitFault::UnknownApplied])
        .expect("set plan");
    let runtime = make_runtime(shared.clone());

    runtime.drop_index("docs").await.expect("drop");
    assert_drop_complete(&shared, &name("docs")).await;
    assert_eq!(
        shared
            .history()
            .iter()
            .filter(|entry| entry.outcome == CommitOutcome::UnknownApplied)
            .count(),
        1
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drop_recovers_when_commit_was_not_applied() {
    let shared = backend(durable_config());
    seed_named_index(
        &shared,
        &name("docs"),
        id(4),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    shared
        .set_fault_plan(vec![CommitFault::UnknownNotApplied])
        .expect("set plan");
    let runtime = make_runtime(shared.clone());

    runtime.drop_index("docs").await.expect("drop retries");
    assert_drop_complete(&shared, &name("docs")).await;
    assert_eq!(
        shared
            .history()
            .iter()
            .filter(|entry| entry.outcome == CommitOutcome::UnknownNotApplied)
            .count(),
        1
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn logical_index_id_exhaustion_is_checked_and_preserves_allocator() {
    let shared = backend(durable_config());
    seed_allocator(&shared, u64::MAX).await;
    let runtime = make_runtime(shared.clone());

    assert_eq!(
        runtime
            .create_index("docs", config())
            .await
            .expect_err("exhausted allocator")
            .kind(),
        ErrorKind::IdExhausted
    );
    assert_eq!(read_allocator(&shared).await, u64::MAX);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn durable_restart_reopens_created_and_dropped_lifecycle_states() {
    let shared = backend(durable_config());
    let runtime = make_runtime(shared.clone());
    runtime
        .create_index("docs", config())
        .await
        .expect("create");
    runtime.shutdown().await.expect("shutdown");

    let reopened_backend = shared.reopen();
    let runtime = make_runtime(reopened_backend.clone());
    let opened = runtime.open_index("docs").await.expect("reopen");
    assert_eq!(opened.logical_index_id(), id(1));

    runtime
        .drop_index("docs")
        .await
        .expect("drop after restart");
    assert_drop_complete(&reopened_backend, &name("docs")).await;

    let after_drop = reopened_backend.reopen();
    let runtime = make_runtime(after_drop);
    assert_eq!(
        runtime
            .open_index("docs")
            .await
            .expect_err("dropped state persisted")
            .kind(),
        ErrorKind::IndexNotFound
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exhausted_unknown_budget_still_recovers_a_provable_completion() {
    let shared = backend(durable_config());
    let seeded = seed_named_index(
        &shared,
        &name("docs"),
        id(6),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    seed_index_owned_keys(&shared, &seeded, 5).await;
    shared
        .set_fault_plan(vec![CommitFault::UnknownApplied])
        .expect("set plan");
    let runtime = ktann::runtime::Runtime::new(
        shared.clone(),
        RuntimeConfig::default()
            .with_attempts(2, 1)
            .expect("one foreground attempt"),
    )
    .expect("runtime");

    runtime
        .drop_index("docs")
        .await
        .expect("completion is provable");
    assert_drop_complete(&shared, &name("docs")).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exhausted_unknown_budget_returns_unknown_when_drop_is_incomplete() {
    let shared = backend(durable_config());
    seed_named_index(
        &shared,
        &name("docs"),
        id(4),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    shared
        .set_fault_plan(vec![CommitFault::UnknownNotApplied])
        .expect("set plan");
    let runtime = ktann::runtime::Runtime::new(
        shared.clone(),
        RuntimeConfig::default()
            .with_attempts(2, 1)
            .expect("one foreground attempt"),
    )
    .expect("runtime");

    assert_eq!(
        runtime
            .drop_index("docs")
            .await
            .expect_err("drop remains incomplete")
            .kind(),
        ErrorKind::CommitOutcomeUnknown
    );
    assert_eq!(
        read_manifest(&shared, &name("docs"))
            .await
            .expect("manifest remains")
            .lifecycle(),
        IndexLifecycle::Active
    );

    runtime
        .drop_index("docs")
        .await
        .expect("retry completes drop");
    assert_drop_complete(&shared, &name("docs")).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drop_removes_only_the_named_index_owned_range() {
    let shared = backend(durable_config());
    let runtime = make_runtime(shared.clone());
    let first = runtime
        .create_index("first", config())
        .await
        .expect("create first");
    let second = runtime
        .create_index("second", config())
        .await
        .expect("create second");
    assert_eq!(first.logical_index_id(), id(1));
    assert_eq!(second.logical_index_id(), id(2));

    runtime.drop_index("first").await.expect("drop first");
    assert_eq!(
        runtime
            .open_index("first")
            .await
            .expect_err("first is gone")
            .kind(),
        ErrorKind::IndexNotFound
    );
    let second = runtime.open_index("second").await.expect("second survives");
    assert_eq!(second.logical_index_id(), id(2));

    runtime.shutdown().await.expect("shutdown");
}

#[test]
fn index_handle_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ktann::api::Index<MemoryBackend>>();
}

fn bulk_options() -> ktann::api::BulkBuildOptions {
    ktann::api::BulkBuildOptions::new()
        .with_sample_items(8)
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_reservation_reopens_blocks_serving_and_never_retargets_abort() {
    use ktann::api::BulkBuildStatus;
    {
        let shared = backend(durable_config());
        let runtime = make_runtime(shared.clone());
        let job = runtime.start_bulk_build("bulk", config()).await.unwrap();
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
        assert_eq!(job.build_spec().logical_index_id(), job.logical_index_id());
        assert_eq!(
            runtime.open_index("bulk").await.unwrap_err().kind(),
            ErrorKind::IndexBuilding
        );
        assert_eq!(
            runtime
                .create_index("bulk", config())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::IndexBuilding
        );
        let repeated = runtime.start_bulk_build("bulk", config()).await.unwrap();
        assert_eq!(job.logical_index_id(), repeated.logical_index_id());
        let different_config = IndexConfig::new(8, Metric::L2).unwrap();
        assert_eq!(
            runtime
                .start_bulk_build("bulk", different_config)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::IndexAlreadyExists
        );
        runtime.shutdown().await.unwrap();
        let reopened_runtime = make_runtime(shared.clone());
        let reopened = reopened_runtime.open_bulk_build("bulk").await.unwrap();
        assert_eq!(job.logical_index_id(), reopened.logical_index_id());
        assert_eq!(reopened.config(), job.config());
        reopened.abort().await.unwrap();
        assert_drop_complete(&shared, &name("bulk")).await;
        assert_eq!(reopened.status().await.unwrap(), BulkBuildStatus::Aborted);
        let replacement = reopened_runtime
            .create_index("bulk", config())
            .await
            .unwrap();
        assert_ne!(replacement.logical_index_id(), reopened.logical_index_id());
        // Bulk Build never replaces an existing Active index, even with an identical config.
        assert_eq!(
            reopened_runtime
                .start_bulk_build("bulk", config())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::IndexAlreadyExists
        );
        reopened.abort().await.unwrap();
        assert_eq!(
            reopened_runtime
                .open_index("bulk")
                .await
                .unwrap()
                .logical_index_id(),
            replacement.logical_index_id()
        );
        assert_eq!(read_allocator(&shared).await, 2);
        reopened_runtime.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_reservation_commit_recovery_and_validation_are_atomic() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownApplied,
        CommitFault::UnknownNotApplied,
    ] {
        let shared = backend(durable_config());
        let runtime = make_runtime(shared.clone());
        let options = bulk_options();
        assert_eq!(
            options.with_sample_items(1).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            options.with_refinement_rounds(6).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(read_allocator(&shared).await, 0);
        shared.set_fault_plan(vec![fault]).unwrap();
        let started = runtime.start_bulk_build("bulk", config()).await;
        if matches!(fault, CommitFault::UnknownNotApplied) {
            assert_eq!(started.unwrap_err().kind(), ErrorKind::CommitOutcomeUnknown);
            assert_eq!(read_allocator(&shared).await, 0);
            assert_eq!(
                runtime.open_bulk_build("bulk").await.unwrap_err().kind(),
                ErrorKind::IndexNotFound
            );
        } else {
            let job = started.unwrap();
            assert_eq!(job.logical_index_id(), id(1));
            let opened = runtime.open_bulk_build("bulk").await.unwrap();
            assert_eq!(opened.logical_index_id(), job.logical_index_id());
            assert_eq!(opened.config(), job.config());
            shared
                .set_fault_plan(vec![CommitFault::UnknownApplied])
                .unwrap();
            job.abort().await.unwrap();
        }
        runtime.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_controls_cancel_before_lifecycle_changes() {
    let shared = backend(durable_config());
    let runtime = make_runtime(shared.clone());
    let cancelled = tokio_util::sync::CancellationToken::new();
    cancelled.cancel();
    let control = ktann::api::OperationOptions::default().with_cancellation(cancelled);
    assert_eq!(
        runtime
            .with_operation(control.clone())
            .start_bulk_build("bulk", config())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Cancelled
    );
    assert_eq!(read_allocator(&shared).await, 0);
    let job = runtime.start_bulk_build("bulk", config()).await.unwrap();
    assert_eq!(
        job.with_operation(control)
            .abort()
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Cancelled
    );
    assert_eq!(
        job.status().await.unwrap(),
        ktann::api::BulkBuildStatus::Building
    );
    job.abort().await.unwrap();
    assert_drop_complete(&shared, &name("bulk")).await;
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn in_flight_drop_preserves_same_name_replacement() {
    use crate::support::hook_backend::HookBackend;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    // Exercise retry after an abort, and unknown deletion with both another
    // loop attempt and exhausted-budget recovery.
    for scenario in 0..3 {
        let shared = backend(durable_config());
        let other = make_runtime(shared.clone());
        let original = other.create_index("docs", config()).await.expect("create");
        shared
            .set_fault_plan(vec![match scenario {
                0 => CommitFault::Abort,
                _ => CommitFault::UnknownApplied,
            }])
            .expect("fault plan");
        let writes = Arc::new(AtomicUsize::new(0));
        let pause_write = if scenario == 2 { usize::MAX } else { 2 };
        let pause_read = scenario == 2;
        let reached = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let (r1, rel1) = (Arc::clone(&reached), Arc::clone(&release));
        let (r2, rel2, w2) = (
            Arc::clone(&reached),
            Arc::clone(&release),
            Arc::clone(&writes),
        );
        let gate = HookBackend::new(shared.clone())
            .on_before_read(move || {
                let (r, rel) = (Arc::clone(&r1), Arc::clone(&rel1));
                async move {
                    if pause_read {
                        r.notify_one();
                        rel.notified().await;
                    }
                    Ok(())
                }
            })
            .on_before_write(move |_| {
                let (r, rel, w) = (Arc::clone(&r2), Arc::clone(&rel2), Arc::clone(&w2));
                async move {
                    if w.fetch_add(1, Ordering::SeqCst) + 1 == pause_write {
                        r.notify_one();
                        rel.notified().await;
                    }
                    Ok(())
                }
            });
        let runtime = ktann::runtime::Runtime::new(
            gate,
            RuntimeConfig::default()
                .with_attempts(2, if scenario == 2 { 1 } else { 4 })
                .expect("attempts"),
        )
        .expect("runtime");
        let drop = tokio::spawn(async move {
            let result = runtime.drop_index("docs").await;
            runtime.shutdown().await.expect("shutdown");
            result
        });
        tokio::time::timeout(std::time::Duration::from_secs(10), reached.notified())
            .await
            .expect("drop paused");
        if scenario >= 1 {
            assert!(read_manifest(&shared, &name("docs")).await.is_none());
            assert_eq!(
                shared.history().last().expect("final deletion").outcome,
                CommitOutcome::UnknownApplied
            );
        }
        other.drop_index("docs").await.expect("concurrent drop");
        let replacement = other
            .create_index("docs", config())
            .await
            .expect("recreate");
        assert_ne!(original.logical_index_id(), replacement.logical_index_id());
        let record = ktann::api::Record::new(
            Bytes::from_static(b"replacement"),
            vec![1.0, 2.0],
            vec![Value::I64(1)],
        )
        .expect("record");
        replacement.insert(record.clone()).await.expect("insert");
        release.notify_one();
        drop.await.expect("join").expect("original drop complete");
        let opened = other
            .open_index("docs")
            .await
            .expect("replacement survives");
        assert_eq!(opened.logical_index_id(), replacement.logical_index_id());
        let stored = opened
            .get(record.id().clone(), ktann::api::GetOptions::default())
            .await
            .expect("get")
            .expect("record survives");
        assert_eq!(stored.vector(), record.vector());
        assert_eq!(stored.fields(), record.fields());
        other.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn index_retains_helper_local_runtime() {
    async fn open() -> ktann::api::Index<MemoryBackend> {
        let runtime = make_runtime(backend(durable_config()));
        let created = runtime.create_index("retained", config()).await.unwrap();
        let opened = runtime.open_index("retained").await.unwrap();
        drop(runtime);
        assert!(
            created
                .get(Bytes::from_static(b"missing"), Default::default())
                .await
                .unwrap()
                .is_none()
        );
        opened
    }

    let index = open().await;
    let cloned = index.clone();
    drop(index);
    assert!(
        cloned
            .get(Bytes::from_static(b"missing"), Default::default())
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_job_retains_runtime_and_explicit_shutdown_closes_all_handles() {
    let runtime = make_runtime(backend(durable_config()));
    let job = runtime
        .start_bulk_build("retained-bulk", config())
        .await
        .unwrap();
    let reopened = runtime.open_bulk_build("retained-bulk").await.unwrap();
    let index = runtime
        .create_index("retained-index", config())
        .await
        .unwrap();
    let shutdown = runtime.clone();
    drop(runtime);
    shutdown.shutdown().await.unwrap();
    // Exporting the pure `BuildSpec` remains synchronous and available even after shutdown.
    assert_eq!(job.build_spec().logical_index_id(), job.logical_index_id());
    assert_eq!(
        job.status().await.unwrap_err().kind(),
        ErrorKind::RuntimeClosed
    );
    assert_eq!(
        reopened.status().await.unwrap_err().kind(),
        ErrorKind::RuntimeClosed
    );
    assert_eq!(
        index
            .get(Bytes::from_static(b"missing"), Default::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::RuntimeClosed
    );

    let runtime = make_runtime(backend(durable_config()));
    let job = runtime
        .start_bulk_build("retained-bulk", config())
        .await
        .unwrap();
    let reopened = runtime.open_bulk_build("retained-bulk").await.unwrap();
    let cloned = job.clone();
    drop(runtime);
    drop(job);
    assert_eq!(
        reopened.status().await.unwrap(),
        ktann::api::BulkBuildStatus::Building
    );
    drop(reopened);
    assert_eq!(
        cloned.status().await.unwrap(),
        ktann::api::BulkBuildStatus::Building
    );
    cloned.abort().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drop_unknown_outcome_shares_attempt_budget_and_honors_backoff_control() {
    use std::time::{Duration, Instant};

    use ktann::api::OperationOptions;
    use tokio_util::sync::CancellationToken;

    // 1. `Abort` and `UnknownNotApplied` share one bounded attempt budget
    //    (`foreground_attempts = 2`), executing 2 write attempts instead of up
    //    to `2 * attempts - 1 = 3`. In either order the exhausted drop reports
    //    the unknown outcome: a later abort does not settle an earlier commit.
    for faults in [
        vec![
            CommitFault::Abort,
            CommitFault::UnknownNotApplied,
            CommitFault::Abort,
        ],
        vec![
            CommitFault::UnknownNotApplied,
            CommitFault::Abort,
            CommitFault::Abort,
        ],
    ] {
        let shared = backend(durable_config());
        seed_named_index(
            &shared,
            &name("docs"),
            id(7),
            IndexLifecycle::Active,
            config(),
        )
        .await;
        shared.set_fault_plan(faults.clone()).expect("fault plan");
        shared.reset_operation_counts();
        let runtime = ktann::runtime::Runtime::new(
            shared.clone(),
            RuntimeConfig::read_only()
                .with_attempts(2, 2)
                .expect("attempts")
                .with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
                .expect("backoff"),
        )
        .expect("runtime");

        assert_eq!(
            runtime
                .drop_index("docs")
                .await
                .expect_err("exhausted unknown drop")
                .kind(),
            ErrorKind::CommitOutcomeUnknown,
            "{faults:?}"
        );
        assert_eq!(
            shared.operation_counts().begin_write,
            2,
            "{faults:?} must share one total attempt counter"
        );
        runtime.shutdown().await.expect("shutdown");
    }

    // 2. `CancellationToken` and `deadline` end the retry backoff after
    //    `CommitFault::UnknownNotApplied` promptly, but the drop has started a
    //    commit whose outcome stays unknown.
    for deadline in [false, true] {
        let shared = backend(durable_config());
        seed_named_index(
            &shared,
            &name("docs"),
            id(8),
            IndexLifecycle::Active,
            config(),
        )
        .await;
        shared
            .set_fault_plan(vec![CommitFault::UnknownNotApplied; 4])
            .expect("fault plan");
        shared.reset_operation_counts();
        let runtime = ktann::runtime::Runtime::new(
            shared.clone(),
            RuntimeConfig::read_only()
                .with_attempts(4, 4)
                .expect("attempts")
                .with_retry_backoff(Duration::from_secs(60), Duration::from_secs(60))
                .expect("backoff"),
        )
        .expect("runtime");

        let cancel = CancellationToken::new();
        let options = if deadline {
            OperationOptions::default().with_deadline(Instant::now() + Duration::from_millis(60))
        } else {
            OperationOptions::default().with_cancellation(cancel.clone())
        };
        let interrupt = async {
            while shared.operation_counts().begin_write == 0 {
                tokio::task::yield_now().await;
            }
            if !deadline {
                cancel.cancel();
            }
        };
        let scoped = runtime.with_operation(options);
        let (result, ()) = tokio::time::timeout(Duration::from_secs(2), async {
            tokio::join!(scoped.drop_index("docs"), interrupt)
        })
        .await
        .expect("unknown-drop backoff interrupted promptly");
        assert_eq!(result.unwrap_err().kind(), ErrorKind::CommitOutcomeUnknown);
        runtime.shutdown().await.expect("shutdown");
    }
}

/// Recovery of an unknown reservation reports a name that another index took,
/// but never adopts another caller's matching reservation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_reservation_recovery_classifies_a_replaced_name() {
    use crate::support::hook_backend::HookBackend;

    #[derive(Clone, Copy, Debug)]
    enum Replacement {
        Active,
        OtherConfig,
        SameConfig,
    }

    for (replacement, expected) in [
        (Replacement::Active, ErrorKind::IndexAlreadyExists),
        (Replacement::OtherConfig, ErrorKind::IndexAlreadyExists),
        (Replacement::SameConfig, ErrorKind::CommitOutcomeUnknown),
    ] {
        let shared = backend(durable_config());
        shared
            .set_fault_plan(vec![CommitFault::UnknownApplied])
            .expect("fault plan");
        let other = make_runtime(shared.clone());
        let replacer = other.clone();
        // The recovery read is the operation's only read transaction.
        let hooked = HookBackend::new(shared.clone()).on_before_read(move || {
            let other = replacer.clone();
            async move {
                other.open_bulk_build("bulk").await?.abort().await?;
                match replacement {
                    Replacement::Active => other.create_index("bulk", config()).await.map(drop),
                    Replacement::OtherConfig => other
                        .start_bulk_build("bulk", config_with_dimension(8))
                        .await
                        .map(drop),
                    Replacement::SameConfig => {
                        other.start_bulk_build("bulk", config()).await.map(drop)
                    }
                }
            }
        });
        let runtime =
            ktann::runtime::Runtime::new(hooked, RuntimeConfig::read_only()).expect("runtime");
        assert_eq!(
            runtime
                .start_bulk_build("bulk", config())
                .await
                .expect_err("replaced reservation")
                .kind(),
            expected,
            "{replacement:?}"
        );
        assert_eq!(read_allocator(&shared).await, 2, "{replacement:?}");
        runtime.shutdown().await.expect("shutdown");
        other.shutdown().await.expect("shutdown");
    }
}

/// Whatever stops the recovery of an unknown commit, the operation reports the
/// unknown outcome promptly and a repeated call converges on the same identity.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stopped_recovery_reports_the_unknown_commit() {
    use std::time::Duration;

    use crate::support::hook_backend::{HookBackend, RecoveryStop};

    #[derive(Clone, Copy, Debug)]
    enum Lifecycle {
        Create,
        StartBulkBuild,
        Drop,
        AbortBulkBuild,
    }

    for operation in [
        Lifecycle::Create,
        Lifecycle::StartBulkBuild,
        Lifecycle::Drop,
        Lifecycle::AbortBulkBuild,
    ] {
        for fault in [CommitFault::UnknownApplied, CommitFault::UnknownNotApplied] {
            for stop in RecoveryStop::ALL {
                let case = format!("{operation:?} {fault:?} {stop:?}");
                let shared = backend(durable_config());
                let plain = make_runtime(shared.clone());
                match operation {
                    Lifecycle::Create | Lifecycle::StartBulkBuild => {}
                    Lifecycle::Drop => {
                        plain.create_index("docs", config()).await.expect("create");
                    }
                    Lifecycle::AbortBulkBuild => {
                        plain
                            .start_bulk_build("docs", config())
                            .await
                            .expect("start");
                    }
                }
                shared.set_fault_plan(vec![fault]).expect("fault plan");
                let (hooked, options) = HookBackend::stopping_recovery(shared.clone(), stop);
                let runtime = ktann::runtime::Runtime::new(
                    hooked,
                    RuntimeConfig::read_only()
                        .with_attempts(3, 3)
                        .expect("attempts")
                        .with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
                        .expect("backoff"),
                )
                .expect("runtime");
                let scoped = runtime.with_operation(options.clone());
                let result = tokio::time::timeout(Duration::from_secs(5), async {
                    match operation {
                        Lifecycle::Create => scoped.create_index("docs", config()).await.map(drop),
                        Lifecycle::StartBulkBuild => {
                            scoped.start_bulk_build("docs", config()).await.map(drop)
                        }
                        Lifecycle::Drop => scoped.drop_index("docs").await,
                        Lifecycle::AbortBulkBuild => {
                            let job = runtime.open_bulk_build("docs").await?;
                            job.with_operation(options).abort().await
                        }
                    }
                })
                .await
                .unwrap_or_else(|_| panic!("{case}: recovery stops promptly"));
                assert_eq!(
                    result.expect_err(&case).kind(),
                    ErrorKind::CommitOutcomeUnknown,
                    "{case}"
                );
                runtime.shutdown().await.expect("shutdown");

                match operation {
                    Lifecycle::Create => {
                        let index = plain.create_index("docs", config()).await.expect("repeat");
                        assert_eq!(index.logical_index_id(), id(1), "{case}");
                    }
                    Lifecycle::StartBulkBuild => {
                        let job = plain
                            .start_bulk_build("docs", config())
                            .await
                            .expect("repeat");
                        assert_eq!(job.logical_index_id(), id(1), "{case}");
                    }
                    Lifecycle::Drop | Lifecycle::AbortBulkBuild => {
                        plain.drop_index("docs").await.expect("repeat");
                        assert_drop_complete(&shared, &name("docs")).await;
                    }
                }
                assert_eq!(read_allocator(&shared).await, 1, "{case}");
                plain.shutdown().await.expect("shutdown");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_outcome_recovery_reads_retry_transient_aborts() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use crate::support::hook_backend::HookBackend;

    // 1. `recover_create` retries transient `RetryableAbort` on its recovery read.
    {
        let shared = backend(durable_config());
        shared
            .set_fault_plan(vec![CommitFault::UnknownApplied])
            .expect("fault plan");
        let reads = Arc::new(AtomicUsize::new(0));
        let reads_c = Arc::clone(&reads);
        let hooked = HookBackend::new(shared.clone()).on_before_read(move || {
            let reads = Arc::clone(&reads_c);
            async move {
                if reads.fetch_add(1, Ordering::SeqCst) == 0 {
                    return Err(ktann::api::Error::new(ErrorKind::RetryableAbort));
                }
                Ok(())
            }
        });
        let runtime = ktann::runtime::Runtime::new(
            hooked,
            RuntimeConfig::read_only()
                .with_attempts(3, 3)
                .expect("attempts")
                .with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
                .expect("backoff"),
        )
        .expect("runtime");

        let recovered = runtime
            .create_index("docs", config())
            .await
            .expect("recover_create retries transient read abort");
        assert_eq!(recovered.logical_index_id(), id(1));
        assert_eq!(reads.load(Ordering::SeqCst), 2);
        runtime.shutdown().await.expect("shutdown");
    }

    // 2. `recover_drop_after_unknown` retries transient `RetryableAbort` on its recovery read.
    {
        let shared = backend(durable_config());
        seed_named_index(
            &shared,
            &name("docs"),
            id(9),
            IndexLifecycle::Active,
            config(),
        )
        .await;
        shared
            .set_fault_plan(vec![
                CommitFault::UnknownNotApplied,
                CommitFault::UnknownApplied,
            ])
            .expect("fault plan");
        let reads = Arc::new(AtomicUsize::new(0));
        let reads_c = Arc::clone(&reads);
        let hooked = HookBackend::new(shared.clone()).on_before_read(move || {
            let reads = Arc::clone(&reads_c);
            async move {
                if reads.fetch_add(1, Ordering::SeqCst) == 0 {
                    return Err(ktann::api::Error::new(ErrorKind::RetryableAbort));
                }
                Ok(())
            }
        });
        let runtime = ktann::runtime::Runtime::new(
            hooked,
            RuntimeConfig::read_only()
                .with_attempts(2, 2)
                .expect("attempts")
                .with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
                .expect("backoff"),
        )
        .expect("runtime");

        runtime
            .drop_index("docs")
            .await
            .expect("recover_drop_after_unknown retries transient read abort");
        assert_drop_complete(&shared, &name("docs")).await;
        assert_eq!(reads.load(Ordering::SeqCst), 2);
        runtime.shutdown().await.expect("shutdown");
    }
}
