//! Point and batch Vector Record read contract tests.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    DataType, Error, ErrorKind, FieldId, FieldSchema, GetOptions, IndexConfig, IndexName,
    LogicalIndexId, Metric, OperationOptions, PartitionKey, PayloadProjection, Record,
    RuntimeConfig, SearchRequest, Value, VerifyOptions,
};
use ktann::storage::WriteLogicalTxn;
use ktann::storage::backend::{
    AdmissionBudget, Backend, HardLimits, ReadOps, ReadTxn, ScanLimits, ScanPage, WriteTxn,
};
use ktann::storage::keys::{self, KeyRange};
use ktann::storage::values::{
    IndexLifecycle, IndexManifest, OpaquePayload, PersistentValue, RecordLocation, ValueCodec,
    VectorRecord,
};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::support::builders::seed_named_index;
use crate::support::{MemoryBackend, TestConfig};

fn backend(config: TestConfig) -> MemoryBackend {
    MemoryBackend::with_test_config(config)
}

fn batch_config(max_batch_size: usize) -> TestConfig {
    TestConfig {
        max_batch_size,
        ..TestConfig::default()
    }
}

fn key_limit_config(max_key_bytes: usize) -> TestConfig {
    TestConfig {
        hard_limits: HardLimits {
            max_key_bytes,
            ..TestConfig::default().hard_limits
        },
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
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields")
}

fn make_runtime(backend: MemoryBackend) -> ktann::runtime::Runtime<MemoryBackend> {
    ktann::runtime::Runtime::new(backend, RuntimeConfig::default()).expect("runtime is valid")
}

fn id(value: u64) -> LogicalIndexId {
    LogicalIndexId::new(value).expect("valid id")
}

fn name(value: &str) -> IndexName {
    IndexName::new(value).expect("valid name")
}

async fn seed_record(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    id: &[u8],
    vector: Vec<f32>,
    bucket: i64,
    payload: Option<&[u8]>,
) {
    let raw = backend.begin_write().await.expect("begin write");
    let limits = backend.hard_limits();
    let budget = backend.admission_budget();
    let mut txn = WriteLogicalTxn::for_index(raw, manifest, limits, budget);
    let id = Bytes::copy_from_slice(id);
    txn.put(
        keys::LogicalKey::Record {
            index: manifest.logical_index_id(),
            id: id.clone(),
        },
        PersistentValue::VectorRecord(VectorRecord::new(vector, vec![Value::I64(bucket)])),
    )
    .await
    .expect("put record");
    txn.put(
        keys::LogicalKey::Location {
            index: manifest.logical_index_id(),
            id: id.clone(),
        },
        PersistentValue::RecordLocation(RecordLocation::new(
            ktann::api::TreeId::new(1).expect("valid tree id"),
            PartitionKey::new(1).expect("valid partition key"),
        )),
    )
    .await
    .expect("put location");
    if let Some(payload) = payload {
        txn.put(
            keys::LogicalKey::Payload {
                index: manifest.logical_index_id(),
                id: id.clone(),
            },
            PersistentValue::OpaquePayload(
                OpaquePayload::new(Bytes::copy_from_slice(payload)).expect("valid payload"),
            ),
        )
        .await
        .expect("put payload");
    }
    txn.commit().await.expect("commit record");
}

async fn put_raw(backend: &MemoryBackend, key: Vec<u8>, value: Vec<u8>) {
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(Bytes::from(key), Bytes::from(value))
        .await
        .expect("put raw value");
    raw.commit().await.expect("commit raw value");
}

async fn put_manifest(backend: &MemoryBackend, manifest: IndexManifest) {
    let raw = backend.begin_write().await.expect("begin write");
    let limits = backend.hard_limits();
    let budget = backend.admission_budget();
    let mut txn = WriteLogicalTxn::bootstrap(raw, limits, budget);
    txn.put(
        keys::LogicalKey::Manifest(manifest.logical_index_id()),
        PersistentValue::IndexManifest(Box::new(manifest)),
    )
    .await
    .expect("put manifest");
    txn.commit().await.expect("commit manifest");
}

/// A Runtime opened on a seeded Active index with seeded records.
struct Fixture {
    runtime: ktann::runtime::Runtime<MemoryBackend>,
    index: ktann::api::Index<MemoryBackend>,
}

async fn fixture(shared: MemoryBackend) -> Fixture {
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    seed_record(
        &shared,
        &manifest,
        b"alpha",
        vec![1.0_f32, 2.0],
        1,
        Some(b"a-payload"),
    )
    .await;
    seed_record(&shared, &manifest, b"beta", vec![3.0_f32, 4.0], 2, None).await;
    seed_record(
        &shared,
        &manifest,
        b"gamma",
        vec![5.0_f32, 6.0],
        3,
        Some(b""),
    )
    .await;
    let runtime = make_runtime(shared);
    let index = runtime.open_index("docs").await.expect("open index");
    Fixture { runtime, index }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn get_returns_canonical_record_and_closed_payload_projection() {
    let fixture = fixture(backend(TestConfig::default())).await;

    let record = fixture
        .index
        .get(Bytes::from_static(b"alpha"), GetOptions::default())
        .await
        .expect("get succeeds")
        .expect("record exists");
    assert_eq!(record.id(), &Bytes::from_static(b"alpha"));
    assert_eq!(record.vector(), &[1.0_f32, 2.0]);
    assert_eq!(record.fields(), &[Value::I64(1)]);
    assert_eq!(record.payload(), &PayloadProjection::NotLoaded);

    let with_payload = fixture
        .index
        .get(
            Bytes::from_static(b"alpha"),
            GetOptions::default().with_payload(),
        )
        .await
        .expect("get succeeds")
        .expect("record exists");
    assert_eq!(
        with_payload.payload(),
        &PayloadProjection::Present(Bytes::from_static(b"a-payload"))
    );

    // A requested but absent payload is `Absent`; an existing empty payload is
    // still `Present`.
    let absent_payload = fixture
        .index
        .get(
            Bytes::from_static(b"beta"),
            GetOptions::default().with_payload(),
        )
        .await
        .expect("get succeeds")
        .expect("record exists");
    assert_eq!(absent_payload.payload(), &PayloadProjection::Absent);

    let empty_payload = fixture
        .index
        .get(
            Bytes::from_static(b"gamma"),
            GetOptions::default().with_payload(),
        )
        .await
        .expect("get succeeds")
        .expect("record exists");
    assert_eq!(
        empty_payload.payload(),
        &PayloadProjection::Present(Bytes::new())
    );

    // Absent Record IDs return `Ok(None)`.
    assert!(
        fixture
            .index
            .get(
                Bytes::from_static(b"missing"),
                GetOptions::default().with_payload()
            )
            .await
            .expect("get succeeds")
            .is_none()
    );

    fixture.runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_get_preserves_order_duplicates_and_absence() {
    let fixture = fixture(backend(TestConfig::default())).await;

    let ids = vec![
        Bytes::from_static(b"missing"),
        Bytes::from_static(b"alpha"),
        Bytes::from_static(b"alpha"),
        Bytes::from_static(b"beta"),
    ];
    let records = fixture
        .index
        .batch_get(ids, GetOptions::default().with_payload())
        .await
        .expect("batch_get succeeds");
    assert_eq!(records.len(), 4);
    assert!(records[0].is_none());
    let alpha = records[1].as_ref().expect("alpha exists");
    assert_eq!(alpha.id(), &Bytes::from_static(b"alpha"));
    assert_eq!(
        alpha.payload(),
        &PayloadProjection::Present(Bytes::from_static(b"a-payload"))
    );
    let duplicate = records[2].as_ref().expect("duplicate alpha exists");
    assert_eq!(duplicate.id(), alpha.id());
    assert_eq!(duplicate.vector(), alpha.vector());
    assert_eq!(duplicate.fields(), alpha.fields());
    assert_eq!(duplicate.payload(), alpha.payload());
    let beta = records[3].as_ref().expect("beta exists");
    assert_eq!(beta.id(), &Bytes::from_static(b"beta"));
    assert_eq!(beta.payload(), &PayloadProjection::Absent);

    // An empty batch succeeds with an empty result without backend access.
    assert!(
        fixture
            .index
            .batch_get(Vec::new(), GetOptions::default())
            .await
            .expect("empty batch succeeds")
            .is_empty()
    );

    fixture.runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_get_decodes_mixed_tree_keys() {
    let fixture = fixture(backend(TestConfig::default())).await;

    let ids = vec![
        Bytes::from_static(b"gamma"),
        Bytes::from_static(b"alpha"),
        Bytes::from_static(b"beta"),
    ];
    let records = fixture
        .index
        .batch_get(ids, GetOptions::default())
        .await
        .expect("batch_get succeeds");
    let buckets = records
        .iter()
        .map(|record| record.as_ref().expect("record exists").fields()[0].clone())
        .collect::<Vec<_>>();
    assert_eq!(buckets, vec![Value::I64(3), Value::I64(1), Value::I64(2)]);

    fixture.runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reads_use_one_consistent_backend_snapshot() {
    let shared = backend(TestConfig::default());
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    seed_record(&shared, &manifest, b"alpha", vec![1.0_f32, 2.0], 1, None).await;
    let runtime = make_runtime(shared.clone());
    let index = runtime.open_index("docs").await.expect("open index");

    // An uncommitted Record Group is invisible to the read snapshot.
    let raw = shared.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        &manifest,
        shared.hard_limits(),
        shared.admission_budget(),
    );
    let id = Bytes::from_static(b"pending");
    txn.put(
        keys::LogicalKey::Record {
            index: manifest.logical_index_id(),
            id: id.clone(),
        },
        PersistentValue::VectorRecord(VectorRecord::new(vec![7.0_f32, 8.0], vec![Value::I64(7)])),
    )
    .await
    .expect("put pending record");
    txn.put(
        keys::LogicalKey::Location {
            index: manifest.logical_index_id(),
            id: id.clone(),
        },
        PersistentValue::RecordLocation(RecordLocation::new(
            ktann::api::TreeId::new(1).expect("valid tree id"),
            PartitionKey::new(1).expect("valid partition key"),
        )),
    )
    .await
    .expect("put pending location");

    assert!(
        index
            .get(id.clone(), GetOptions::default())
            .await
            .expect("get succeeds")
            .is_none(),
        "an uncommitted Record Group is not visible to a fresh snapshot"
    );

    txn.commit().await.expect("commit pending record");
    let record = index
        .get(id, GetOptions::default())
        .await
        .expect("get succeeds")
        .expect("committed record is visible");
    assert_eq!(record.vector(), &[7.0_f32, 8.0]);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn building_manifest_fails_reads_closed() {
    let shared = backend(TestConfig::default());
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    seed_record(&shared, &manifest, b"alpha", vec![1.0_f32, 2.0], 1, None).await;
    let runtime = make_runtime(shared.clone());
    let index = runtime.open_index("docs").await.expect("open index");

    put_manifest(&shared, manifest.with_lifecycle(IndexLifecycle::Building)).await;

    let get = index
        .get(Bytes::from_static(b"alpha"), GetOptions::default())
        .await
        .expect_err("building index rejects get");
    assert_eq!(get.kind(), ErrorKind::IndexBuilding);
    let batch = index
        .batch_get(vec![Bytes::from_static(b"alpha")], GetOptions::default())
        .await
        .expect_err("building index rejects batch_get");
    assert_eq!(batch.kind(), ErrorKind::IndexBuilding);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropped_index_fails_reads_closed() {
    let shared = backend(TestConfig::default());
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    seed_record(&shared, &manifest, b"alpha", vec![1.0_f32, 2.0], 1, None).await;
    let runtime = make_runtime(shared.clone());
    let index = runtime.open_index("docs").await.expect("open index");

    runtime.drop_index("docs").await.expect("drop index");

    let get = index
        .get(Bytes::from_static(b"alpha"), GetOptions::default())
        .await
        .expect_err("dropped index rejects get");
    assert_eq!(get.kind(), ErrorKind::IndexNotFound);
    let batch = index
        .batch_get(vec![Bytes::from_static(b"alpha")], GetOptions::default())
        .await
        .expect_err("dropped index rejects batch_get");
    assert_eq!(batch.kind(), ErrorKind::IndexNotFound);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_manifest_format_fails_reads_closed() {
    let shared = backend(TestConfig::default());
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    seed_record(&shared, &manifest, b"alpha", vec![1.0_f32, 2.0], 1, None).await;
    let runtime = make_runtime(shared.clone());
    let index = runtime.open_index("docs").await.expect("open index");

    // Rewrite the Manifest bytes with an unsupported persistent format version.
    let mut bytes = ValueCodec::bootstrap()
        .encode(&PersistentValue::IndexManifest(Box::new(manifest.clone())))
        .expect("encode manifest");
    bytes[1..3].copy_from_slice(&u16::MAX.to_be_bytes());
    put_raw(
        &shared,
        keys::manifest_key(manifest.logical_index_id()),
        bytes,
    )
    .await;

    let error = index
        .get(Bytes::from_static(b"alpha"), GetOptions::default())
        .await
        .expect_err("unsupported manifest rejects get");
    assert_eq!(error.kind(), ErrorKind::UnsupportedFormat);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manifest_identity_mismatch_is_corruption() {
    let shared = backend(TestConfig::default());
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    seed_record(&shared, &manifest, b"alpha", vec![1.0_f32, 2.0], 1, None).await;
    let runtime = make_runtime(shared.clone());
    let index = runtime.open_index("docs").await.expect("open index");

    // The same Logical Index ID persists with a different immutable config.
    let different = IndexManifest::new(
        IndexLifecycle::Active,
        manifest.logical_index_id(),
        IndexConfig::new(3, Metric::L2)
            .expect("valid dimension")
            .with_fields(vec![
                FieldSchema::new("bucket", DataType::I64).expect("valid field"),
            ])
            .expect("valid fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("valid tree key fields"),
        [4; 32],
    )
    .expect("valid manifest");
    put_manifest(&shared, different).await;

    let error = index
        .get(Bytes::from_static(b"alpha"), GetOptions::default())
        .await
        .expect_err("identity mismatch is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn partial_record_groups_are_corruption() {
    let shared = backend(TestConfig::default());
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    let runtime = make_runtime(shared.clone());
    let index = runtime.open_index("docs").await.expect("open index");

    // Record without Location.
    seed_record(
        &shared,
        &manifest,
        b"record-only",
        vec![1.0_f32, 2.0],
        1,
        None,
    )
    .await;
    delete_raw(
        &shared,
        keys::location_key(
            manifest.logical_index_id(),
            &Bytes::from_static(b"record-only"),
        )
        .expect("location key"),
    )
    .await;
    let error = index
        .get(Bytes::from_static(b"record-only"), GetOptions::default())
        .await
        .expect_err("record without location is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    // Location without Record.
    let raw = shared.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        &manifest,
        shared.hard_limits(),
        shared.admission_budget(),
    );
    txn.put(
        keys::LogicalKey::Location {
            index: manifest.logical_index_id(),
            id: Bytes::from_static(b"location-only"),
        },
        PersistentValue::RecordLocation(RecordLocation::new(
            ktann::api::TreeId::new(1).expect("valid tree id"),
            PartitionKey::new(1).expect("valid partition key"),
        )),
    )
    .await
    .expect("put location");
    txn.commit().await.expect("commit location");
    let error = index
        .get(Bytes::from_static(b"location-only"), GetOptions::default())
        .await
        .expect_err("location without record is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    // Payload without Record, detected when the payload is requested.
    let raw = shared.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        &manifest,
        shared.hard_limits(),
        shared.admission_budget(),
    );
    txn.put(
        keys::LogicalKey::Payload {
            index: manifest.logical_index_id(),
            id: Bytes::from_static(b"payload-only"),
        },
        PersistentValue::OpaquePayload(
            OpaquePayload::new(Bytes::from_static(b"p")).expect("payload"),
        ),
    )
    .await
    .expect("put payload");
    txn.commit().await.expect("commit payload");
    let error = index
        .get(
            Bytes::from_static(b"payload-only"),
            GetOptions::default().with_payload(),
        )
        .await
        .expect_err("payload without record is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_record_value_trailing_bytes_is_corruption() {
    let shared = backend(TestConfig::default());
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    let runtime = make_runtime(shared.clone());
    let index = runtime.open_index("docs").await.expect("open index");

    // Trailing bytes on a VectorRecord value fail closed as Corruption.
    let mut value = ValueCodec::for_index(&manifest)
        .encode(&PersistentValue::VectorRecord(VectorRecord::new(
            vec![1.0_f32, 2.0],
            vec![Value::I64(1)],
        )))
        .expect("encode record");
    value.push(0xFF);
    put_raw(
        &shared,
        keys::record_key(manifest.logical_index_id(), &Bytes::from_static(b"shown"))
            .expect("record key"),
        value,
    )
    .await;

    let error = index
        .get(Bytes::from_static(b"shown"), GetOptions::default())
        .await
        .expect_err("trailing record bytes are corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_ids_fail_validation_with_position() {
    let fixture = fixture(backend(TestConfig::default())).await;

    let error = fixture
        .index
        .get(Bytes::new(), GetOptions::default())
        .await
        .expect_err("empty id is invalid");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.position(), None);

    let error = fixture
        .index
        .get(Bytes::from(vec![0_u8; 257]), GetOptions::default())
        .await
        .expect_err("oversized id is invalid");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    let error = fixture
        .index
        .batch_get(
            vec![Bytes::from_static(b"alpha"), Bytes::new()],
            GetOptions::default(),
        )
        .await
        .expect_err("invalid batch id fails the whole batch");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.position(), Some(1));

    fixture.runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_reads_enforce_backend_batch_and_key_limits() {
    // The backend caps one batch_get at seven keys: Manifest plus two IDs with
    // payloads (`1 + 2 * 3 = 7`) fit exactly, three IDs (`1 + 3 * 3 = 10`)
    // exceed the cap.
    let shared = backend(batch_config(7));
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    for (record_id, bucket) in [("a", 1), ("b", 2), ("c", 3)] {
        seed_record(
            &shared,
            &manifest,
            record_id.as_bytes(),
            vec![1.0_f32, 2.0],
            bucket,
            Some(b"payload"),
        )
        .await;
    }
    let runtime = make_runtime(shared);
    let index = runtime.open_index("docs").await.expect("open index");

    let boundary = index
        .batch_get(
            vec![Bytes::from_static(b"a"), Bytes::from_static(b"b")],
            GetOptions::default().with_payload(),
        )
        .await
        .expect("exactly-at-limit batch succeeds");
    assert_eq!(boundary.len(), 2);
    assert!(boundary.iter().all(Option::is_some));

    let error = index
        .batch_get(
            vec![
                Bytes::from_static(b"a"),
                Bytes::from_static(b"b"),
                Bytes::from_static(b"c"),
            ],
            GetOptions::default().with_payload(),
        )
        .await
        .expect_err("over-limit batch fails");
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);

    runtime.shutdown().await.expect("shutdown");

    // The encoded key for "abc" fits exactly; extending the Record ID by
    // one byte must exceed the backend key ceiling and fail before reading.
    let max_key_bytes = keys::record_key(id(1), &Bytes::from_static(b"abc"))
        .expect("valid record key")
        .len();
    let shared = backend(key_limit_config(max_key_bytes));
    let manifest = seed_named_index(
        &shared,
        &name("docs"),
        id(1),
        IndexLifecycle::Active,
        config(),
    )
    .await;
    seed_record(&shared, &manifest, b"abc", vec![1.0_f32, 2.0], 1, None).await;
    let runtime = make_runtime(shared);
    let index = runtime.open_index("docs").await.expect("open index");
    let error = index
        .get(Bytes::from_static(b"abcd"), GetOptions::default())
        .await
        .expect_err("oversized encoded key fails");
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    assert!(
        index
            .get(Bytes::from_static(b"abc"), GetOptions::default())
            .await
            .expect("exactly-at-limit key reads")
            .is_some()
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_and_deadline_fail_reads_before_work() {
    let fixture = fixture(backend(TestConfig::default())).await;

    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let options = OperationOptions::default().with_cancellation(cancellation);
    let error = fixture
        .index
        .with_operation(options)
        .get(Bytes::from_static(b"alpha"), GetOptions::default())
        .await
        .expect_err("cancelled get fails");
    assert_eq!(error.kind(), ErrorKind::Cancelled);

    let options = OperationOptions::default().with_deadline(Instant::now());
    let error = fixture
        .index
        .with_operation(options)
        .batch_get(vec![Bytes::from_static(b"alpha")], GetOptions::default())
        .await
        .expect_err("expired deadline fails");
    assert_eq!(error.kind(), ErrorKind::DeadlineExceeded);

    fixture.runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reads_after_shutdown_fail_closed() {
    let fixture = fixture(backend(TestConfig::default())).await;
    fixture.runtime.shutdown().await.expect("shutdown");

    let error = fixture
        .index
        .get(Bytes::from_static(b"alpha"), GetOptions::default())
        .await
        .expect_err("closed runtime rejects get");
    assert_eq!(error.kind(), ErrorKind::RuntimeClosed);
    let error = fixture
        .index
        .batch_get(vec![Bytes::from_static(b"alpha")], GetOptions::default())
        .await
        .expect_err("closed runtime rejects batch_get");
    assert_eq!(error.kind(), ErrorKind::RuntimeClosed);
}

async fn delete_raw(backend: &MemoryBackend, key: Vec<u8>) {
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.delete(Bytes::from(key))
        .await
        .expect("delete raw value");
    raw.commit().await.expect("commit raw delete");
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReadFaultPoint {
    BeginRead,
    Get,
    BatchGet,
    Scan,
    BatchScan,
    BatchGetAndScan,
}

#[derive(Default)]
struct ReadFaultState {
    target: Option<ReadFaultPoint>,
    skip: usize,
    errors: VecDeque<ErrorKind>,
    pause_on_begin_read: Option<(usize, Arc<Notify>, Arc<Notify>)>,
}

#[derive(Default)]
struct ReadFaultControls {
    begin_read_calls: AtomicUsize,
    scan_calls: AtomicUsize,
    state: Mutex<ReadFaultState>,
}

impl ReadFaultControls {
    fn check(&self, point: ReadFaultPoint) -> ktann::api::Result<()> {
        let mut state = self.state.lock().expect("fault lock poisoned");
        if state.target == Some(point) {
            if state.skip > 0 {
                state.skip -= 1;
                return Ok(());
            }
            if let Some(kind) = state.errors.pop_front() {
                return Err(Error::new(kind));
            }
        }
        Ok(())
    }

    fn take_pause(&self, call_number: usize) -> Option<(Arc<Notify>, Arc<Notify>)> {
        let mut state = self.state.lock().expect("fault lock poisoned");
        if state
            .pause_on_begin_read
            .as_ref()
            .is_some_and(|(target, _, _)| *target == call_number)
        {
            let (_, reached, release) = state.pause_on_begin_read.take().expect("pause present");
            Some((reached, release))
        } else {
            None
        }
    }
}

/// Thin test wrapper around [`MemoryBackend`] that injects deterministic read
/// faults and counts read snapshot openings while keeping `MemoryBackend`'s
/// transaction limits and snapshot isolation intact.
#[derive(Clone)]
struct FaultingReadBackend {
    inner: MemoryBackend,
    controls: Arc<ReadFaultControls>,
}

impl FaultingReadBackend {
    fn new(inner: MemoryBackend) -> Self {
        Self {
            inner,
            controls: Arc::new(ReadFaultControls::default()),
        }
    }

    fn arm(&self, point: ReadFaultPoint, count: usize, kind: ErrorKind) {
        self.arm_after(point, 0, vec![kind; count]);
    }

    fn arm_after(&self, point: ReadFaultPoint, skip: usize, errors: Vec<ErrorKind>) {
        let mut state = self.controls.state.lock().expect("fault lock poisoned");
        state.target = Some(point);
        state.skip = skip;
        state.errors = errors.into();
        state.pause_on_begin_read = None;
        self.controls.begin_read_calls.store(0, Ordering::Release);
        self.controls.scan_calls.store(0, Ordering::Release);
    }

    fn pause_before_begin_read(
        &self,
        call_number: usize,
        reached: Arc<Notify>,
        release: Arc<Notify>,
    ) {
        let mut state = self.controls.state.lock().expect("fault lock poisoned");
        state.pause_on_begin_read = Some((call_number, reached, release));
    }

    fn begin_read_calls(&self) -> usize {
        self.controls.begin_read_calls.load(Ordering::Acquire)
    }

    fn scan_calls(&self) -> usize {
        self.controls.scan_calls.load(Ordering::Acquire)
    }

    fn active_transactions(&self) -> usize {
        self.inner.active_transactions()
    }
}

struct FaultingReadTxn<'a> {
    inner: <MemoryBackend as Backend>::ReadTxn<'a>,
    controls: &'a ReadFaultControls,
}

impl ReadOps for FaultingReadTxn<'_> {
    async fn get(&mut self, key: Bytes) -> ktann::api::Result<Option<Bytes>> {
        self.controls.check(ReadFaultPoint::Get)?;
        self.inner.get(key).await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> ktann::api::Result<Vec<Option<Bytes>>> {
        self.controls.check(ReadFaultPoint::BatchGet)?;
        self.inner.batch_get(keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> ktann::api::Result<ScanPage> {
        self.controls.scan_calls.fetch_add(1, Ordering::AcqRel);
        self.controls.check(ReadFaultPoint::Scan)?;
        self.inner.scan(range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> ktann::api::Result<Vec<ScanPage>> {
        self.controls.check(ReadFaultPoint::BatchScan)?;
        self.inner.batch_scan(ranges, limits).await
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> ktann::api::Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        self.controls.check(ReadFaultPoint::BatchGetAndScan)?;
        self.inner.batch_get_and_scan(keys, ranges, limits).await
    }
}

impl ReadTxn for FaultingReadTxn<'_> {}

impl Backend for FaultingReadBackend {
    type ReadTxn<'a>
        = FaultingReadTxn<'a>
    where
        Self: 'a;

    type WriteTxn<'a>
        = <MemoryBackend as Backend>::WriteTxn<'a>
    where
        Self: 'a;

    type BulkRun = <MemoryBackend as Backend>::BulkRun;

    type BulkRunWriter<'a>
        = <MemoryBackend as Backend>::BulkRunWriter<'a>
    where
        Self: 'a;

    fn hard_limits(&self) -> HardLimits {
        self.inner.hard_limits()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.inner.admission_budget()
    }

    async fn sync_commits(&self) -> ktann::api::Result<()> {
        self.inner.sync_commits().await
    }

    fn begin_bulk_run(&self) -> ktann::api::Result<Option<Self::BulkRunWriter<'_>>> {
        self.inner.begin_bulk_run()
    }

    async fn shutdown(&self) {
        self.inner.shutdown().await;
    }

    async fn begin_read(&self) -> ktann::api::Result<Self::ReadTxn<'_>> {
        let call_number = self
            .controls
            .begin_read_calls
            .fetch_add(1, Ordering::AcqRel)
            + 1;
        if let Some((reached, release)) = self.controls.take_pause(call_number) {
            reached.notify_one();
            release.notified().await;
        }
        self.controls.check(ReadFaultPoint::BeginRead)?;
        let inner = self.inner.begin_read().await?;
        Ok(FaultingReadTxn {
            inner,
            controls: self.controls.as_ref(),
        })
    }

    async fn begin_write(&self) -> ktann::api::Result<Self::WriteTxn<'_>> {
        self.inner.begin_write().await
    }
}

fn single_txn_memory_backend() -> MemoryBackend {
    MemoryBackend::with_test_config(TestConfig {
        max_active_transactions: 1,
        ..TestConfig::default()
    })
}

fn retry_runtime(
    backend: FaultingReadBackend,
    attempts: u32,
    backoff: Duration,
) -> ktann::runtime::Runtime<FaultingReadBackend> {
    ktann::runtime::Runtime::new(
        backend,
        RuntimeConfig::default()
            .with_maintenance(0, 1)
            .expect("valid maintenance config")
            .with_attempts(attempts, attempts)
            .expect("valid attempts")
            .with_retry_backoff(backoff, backoff)
            .expect("valid backoff"),
    )
    .expect("valid runtime")
}

fn flat_config() -> IndexConfig {
    IndexConfig::new(2, Metric::L2).expect("valid config")
}

fn flat_record(id: &'static [u8], vector: [f32; 2], payload: Option<&'static [u8]>) -> Record {
    let record =
        Record::new(Bytes::from_static(id), vector.to_vec(), vec![]).expect("valid record");
    match payload {
        Some(bytes) => record
            .with_payload(Bytes::from_static(bytes))
            .expect("valid payload"),
        None => record,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn get_and_batch_get_retry_transient_retryable_abort_on_fresh_snapshot() {
    for stage in [ReadFaultPoint::BeginRead, ReadFaultPoint::BatchGet] {
        let backend = FaultingReadBackend::new(single_txn_memory_backend());
        let runtime = retry_runtime(backend.clone(), 3, Duration::from_nanos(1));
        let index = runtime
            .create_index("docs", flat_config())
            .await
            .expect("create index");
        index
            .insert(flat_record(b"alpha", [1.0, 2.0], Some(b"a-payload")))
            .await
            .expect("insert alpha");
        index
            .insert(flat_record(b"beta", [3.0, 4.0], None))
            .await
            .expect("insert beta");

        backend.arm(stage, 1, ErrorKind::RetryableAbort);
        let record = index
            .get(
                Bytes::from_static(b"alpha"),
                GetOptions::default().with_payload(),
            )
            .await
            .expect("get retries and succeeds")
            .expect("alpha exists");
        assert_eq!(record.vector(), &[1.0_f32, 2.0]);
        assert_eq!(
            record.payload(),
            &PayloadProjection::Present(Bytes::from_static(b"a-payload"))
        );
        assert_eq!(backend.begin_read_calls(), 2, "stage {stage:?}");
        assert_eq!(backend.active_transactions(), 0);

        backend.arm(stage, 1, ErrorKind::RetryableAbort);
        let batch = index
            .batch_get(
                vec![
                    Bytes::from_static(b"alpha"),
                    Bytes::from_static(b"missing"),
                    Bytes::from_static(b"beta"),
                ],
                GetOptions::default().with_payload(),
            )
            .await
            .expect("batch_get retries and succeeds");
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].as_ref().expect("alpha").vector(), &[1.0_f32, 2.0]);
        assert!(batch[1].is_none());
        assert_eq!(
            batch[2].as_ref().expect("beta").payload(),
            &PayloadProjection::Absent
        );
        assert_eq!(backend.begin_read_calls(), 2, "stage {stage:?}");
        assert_eq!(backend.active_transactions(), 0);

        runtime.shutdown().await.expect("shutdown");
    }

    // `open_index` reads namespace + Manifest via point `Get`.
    for stage in [ReadFaultPoint::BeginRead, ReadFaultPoint::Get] {
        let backend = FaultingReadBackend::new(single_txn_memory_backend());
        let runtime = retry_runtime(backend.clone(), 3, Duration::from_nanos(1));
        let _index = runtime
            .create_index("docs", flat_config())
            .await
            .expect("create index");
        backend.arm(stage, 1, ErrorKind::RetryableAbort);
        let reopened = runtime
            .open_index("docs")
            .await
            .expect("open_index retries transient RetryableAbort");
        assert_eq!(reopened.name().as_str(), "docs");
        assert_eq!(backend.begin_read_calls(), 2, "open_index stage {stage:?}");
        assert_eq!(backend.active_transactions(), 0);
        runtime.shutdown().await.expect("shutdown");
    }

    // Prove retry discards the aborted snapshot and opens a fresh snapshot that
    // observes writes committed between attempt 1 and attempt 2.
    let backend = FaultingReadBackend::new(single_txn_memory_backend());
    let runtime = retry_runtime(backend.clone(), 3, Duration::from_nanos(1));
    let index = runtime
        .create_index("fresh", flat_config())
        .await
        .expect("create index");
    index
        .insert(flat_record(b"alpha", [1.0, 2.0], None))
        .await
        .expect("insert v1");

    let reached = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    backend.arm(ReadFaultPoint::BatchGet, 1, ErrorKind::RetryableAbort);
    backend.pause_before_begin_read(2, Arc::clone(&reached), Arc::clone(&release));

    let reader = index.get(Bytes::from_static(b"alpha"), GetOptions::default());
    let writer = async {
        reached.notified().await;
        assert_eq!(
            backend.active_transactions(),
            0,
            "aborted read snapshot must be dropped before retry opens a fresh one"
        );
        index
            .upsert(flat_record(b"alpha", [9.0, 10.0], None))
            .await
            .expect("upsert v2 between read attempts");
        release.notify_one();
    };
    let (record, ()) = tokio::join!(reader, writer);
    let record = record.expect("retry succeeds").expect("alpha exists");
    assert_eq!(
        record.vector(),
        &[9.0_f32, 10.0],
        "retry must read from a fresh snapshot"
    );
    assert_eq!(backend.begin_read_calls(), 2);
    assert_eq!(backend.active_transactions(), 0);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn search_retries_transient_retryable_abort_on_fresh_snapshot() {
    // Zero-Tree-Key index exercises BeginRead, BatchGet (manifest+root and
    // rerank records), and Scan (single-leaf body scan).
    for stage in [
        ReadFaultPoint::BeginRead,
        ReadFaultPoint::BatchGet,
        ReadFaultPoint::Scan,
    ] {
        let backend = FaultingReadBackend::new(single_txn_memory_backend());
        let runtime = retry_runtime(backend.clone(), 3, Duration::from_nanos(1));
        let index = runtime
            .create_index("flat", flat_config())
            .await
            .expect("create flat index");
        index
            .insert(flat_record(b"near", [1.0, 0.0], None))
            .await
            .expect("insert near");
        index
            .insert(flat_record(b"far", [10.0, 0.0], None))
            .await
            .expect("insert far");

        backend.arm(stage, 1, ErrorKind::RetryableAbort);
        let outcome = index
            .search(SearchRequest::new([1.0_f32, 0.0], 2).expect("request"))
            .await
            .expect("flat search retries and succeeds");
        assert_eq!(outcome.hits.len(), 2);
        assert_eq!(outcome.hits[0].id().as_ref(), b"near");
        assert_eq!(outcome.hits[0].distance(), 0.0);
        assert_eq!(outcome.hits[1].id().as_ref(), b"far");
        assert_eq!(outcome.hits[1].distance(), 9.0);
        assert_eq!(backend.begin_read_calls(), 2, "flat stage {stage:?}");
        assert_eq!(backend.active_transactions(), 0);

        runtime.shutdown().await.expect("shutdown");
    }

    // Exact-rerank `BatchGet` (#2) aborting after traversal already populated
    // `PartitionCache`: retry succeeds on attempt 2 and reuses the warm cached
    // leaf body without re-scanning (`scan_calls == 1`).
    {
        let backend = FaultingReadBackend::new(single_txn_memory_backend());
        let runtime = retry_runtime(backend.clone(), 3, Duration::from_nanos(1));
        let index = runtime
            .create_index("flat-cache", flat_config())
            .await
            .expect("create flat-cache index");
        index
            .insert(flat_record(b"near", [1.0, 0.0], None))
            .await
            .expect("insert near");
        index
            .insert(flat_record(b"far", [10.0, 0.0], None))
            .await
            .expect("insert far");

        backend.arm_after(ReadFaultPoint::BatchGet, 1, vec![ErrorKind::RetryableAbort]);
        let outcome = index
            .search(SearchRequest::new([1.0_f32, 0.0], 2).expect("request"))
            .await
            .expect("rerank abort retries and reuses PartitionCache");
        assert_eq!(outcome.hits.len(), 2);
        assert_eq!(outcome.hits[0].id().as_ref(), b"near");
        assert_eq!(backend.begin_read_calls(), 2);
        assert_eq!(
            backend.scan_calls(),
            1,
            "second search attempt must reuse the cached leaf body installed on attempt 1"
        );
        assert_eq!(backend.active_transactions(), 0);

        runtime.shutdown().await.expect("shutdown");
    }

    // Multi-tree sharded index exercises BeginRead, BatchGetAndScan (coalesced
    // Manifest + Tree Manifest directory enumeration), BatchGet (multi-root
    // Headers), and BatchScan (multi-root leaf body scan).
    for stage in [
        ReadFaultPoint::BeginRead,
        ReadFaultPoint::BatchGetAndScan,
        ReadFaultPoint::BatchGet,
        ReadFaultPoint::BatchScan,
    ] {
        let backend = FaultingReadBackend::new(single_txn_memory_backend());
        let runtime = retry_runtime(backend.clone(), 3, Duration::from_nanos(1));
        let index = runtime
            .create_index("sharded", config())
            .await
            .expect("create sharded index");
        index
            .insert(
                Record::new(
                    Bytes::from_static(b"near"),
                    vec![1.0, 0.0],
                    vec![Value::I64(1)],
                )
                .expect("record"),
            )
            .await
            .expect("insert bucket 1");
        index
            .insert(
                Record::new(
                    Bytes::from_static(b"far"),
                    vec![10.0, 0.0],
                    vec![Value::I64(2)],
                )
                .expect("record"),
            )
            .await
            .expect("insert bucket 2");

        backend.arm(stage, 1, ErrorKind::RetryableAbort);
        let outcome = index
            .search(SearchRequest::new([1.0_f32, 0.0], 2).expect("request"))
            .await
            .expect("sharded search retries and succeeds");
        assert_eq!(outcome.hits.len(), 2);
        assert_eq!(outcome.hits[0].id().as_ref(), b"near");
        assert_eq!(outcome.hits[0].distance(), 0.0);
        assert_eq!(outcome.hits[1].id().as_ref(), b"far");
        assert_eq!(outcome.hits[1].distance(), 9.0);
        assert_eq!(backend.begin_read_calls(), 2, "sharded stage {stage:?}");
        assert_eq!(backend.active_transactions(), 0);

        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reads_and_search_exhaust_persistent_abort_and_never_retry_backend() {
    let backend = FaultingReadBackend::new(single_txn_memory_backend());
    let runtime = retry_runtime(backend.clone(), 3, Duration::from_nanos(1));
    let index = runtime
        .create_index("docs", flat_config())
        .await
        .expect("create index");
    index
        .insert(flat_record(b"alpha", [1.0, 0.0], None))
        .await
        .expect("insert alpha");

    for (fault, expected, attempts) in [
        (ErrorKind::RetryableAbort, ErrorKind::ContentionExhausted, 3),
        (ErrorKind::Backend, ErrorKind::Backend, 1),
        (ErrorKind::Corruption, ErrorKind::Corruption, 1),
    ] {
        for stage in [ReadFaultPoint::BeginRead, ReadFaultPoint::BatchGet] {
            backend.arm(stage, 10, fault);
            let err = index
                .get(Bytes::from_static(b"alpha"), GetOptions::default())
                .await
                .expect_err("get fails");
            assert_eq!(err.kind(), expected, "get {stage:?} {fault:?}");
            assert_eq!(backend.begin_read_calls(), attempts, "get {stage:?}");
            assert_eq!(backend.active_transactions(), 0);

            backend.arm(stage, 10, fault);
            let err = index
                .batch_get(vec![Bytes::from_static(b"alpha")], GetOptions::default())
                .await
                .expect_err("batch_get fails");
            assert_eq!(err.kind(), expected, "batch_get {stage:?} {fault:?}");
            assert_eq!(backend.begin_read_calls(), attempts, "batch_get {stage:?}");
            assert_eq!(backend.active_transactions(), 0);

            backend.arm(stage, 10, fault);
            let err = index
                .search(SearchRequest::new([1.0_f32, 0.0], 1).expect("request"))
                .await
                .expect_err("search fails");
            assert_eq!(err.kind(), expected, "search {stage:?} {fault:?}");
            assert_eq!(backend.begin_read_calls(), attempts, "search {stage:?}");
            assert_eq!(backend.active_transactions(), 0);
        }
    }

    // Non-retryable `Backend` error during leaf `Scan` fails immediately on attempt 1.
    backend.arm(ReadFaultPoint::Scan, 10, ErrorKind::Backend);
    let err = index
        .search(SearchRequest::new([1.0_f32, 0.0], 1).expect("request"))
        .await
        .expect_err("scan backend error fails without retry");
    assert_eq!(err.kind(), ErrorKind::Backend);
    assert_eq!(backend.begin_read_calls(), 1);
    assert_eq!(backend.active_transactions(), 0);

    // Index::verify remains strictly non-retrying even on RetryableAbort.
    backend.arm(ReadFaultPoint::BeginRead, 10, ErrorKind::RetryableAbort);
    let err = index
        .verify(VerifyOptions::default())
        .await
        .expect_err("verify does not retry RetryableAbort");
    assert_eq!(err.kind(), ErrorKind::RetryableAbort);
    assert_eq!(backend.begin_read_calls(), 1);
    assert_eq!(backend.active_transactions(), 0);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_and_deadline_stop_read_and_search_retries_cleanly() {
    for deadline in [false, true] {
        let backend = FaultingReadBackend::new(single_txn_memory_backend());
        let runtime = retry_runtime(backend.clone(), 8, Duration::from_secs(60));
        let index = runtime
            .create_index("docs", flat_config())
            .await
            .expect("create index");
        index
            .insert(flat_record(b"alpha", [1.0, 0.0], None))
            .await
            .expect("insert alpha");

        let expected = if deadline {
            ErrorKind::DeadlineExceeded
        } else {
            ErrorKind::Cancelled
        };

        for op in ["get", "batch_get", "search"] {
            let cancel = CancellationToken::new();
            let options = if deadline {
                OperationOptions::default()
                    .with_deadline(Instant::now() + Duration::from_millis(50))
            } else {
                OperationOptions::default().with_cancellation(cancel.clone())
            };
            backend.arm(ReadFaultPoint::BatchGet, 10, ErrorKind::RetryableAbort);

            let interrupt = async {
                while backend.begin_read_calls() == 0 {
                    tokio::task::yield_now().await;
                }
                if !deadline {
                    cancel.cancel();
                }
            };
            let operation = async {
                match op {
                    "get" => index
                        .with_operation(options)
                        .get(Bytes::from_static(b"alpha"), GetOptions::default())
                        .await
                        .map(|_| ()),
                    "batch_get" => index
                        .with_operation(options)
                        .batch_get(vec![Bytes::from_static(b"alpha")], GetOptions::default())
                        .await
                        .map(|_| ()),
                    _ => index
                        .with_operation(options)
                        .search(SearchRequest::new([1.0_f32, 0.0], 1).expect("request"))
                        .await
                        .map(|_| ()),
                }
            };
            let (result, ()) = tokio::time::timeout(Duration::from_secs(2), async {
                tokio::join!(operation, interrupt)
            })
            .await
            .expect("cancellation or deadline interrupts retry backoff promptly");
            assert_eq!(
                result.expect_err("interrupted op fails").kind(),
                expected,
                "{op} deadline={deadline}"
            );
            let attempts = backend.begin_read_calls();
            assert!(
                (1..8).contains(&attempts),
                "{op} stops retries cleanly before exhaustion (saw {attempts} attempts)"
            );
            assert_eq!(backend.active_transactions(), 0);
        }

        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn get_and_batch_get_coalesce_manifest_into_one_rtt_and_fail_closed_first() {
    let shared = backend(TestConfig::default());
    let runtime = make_runtime(shared.clone());
    let index = runtime
        .create_index("coalesced-get", flat_config())
        .await
        .expect("create index");
    index
        .insert(flat_record(b"alpha", [1.0, 2.0], Some(b"p1")))
        .await
        .expect("insert alpha");
    index
        .insert(flat_record(b"beta", [3.0, 4.0], None))
        .await
        .expect("insert beta");

    // 1. Single `get` executes in 1 `batch_get` RTT (`get == 0`).
    shared.reset_operation_counts();
    let got = index
        .get(
            Bytes::from_static(b"alpha"),
            GetOptions::default().with_payload(),
        )
        .await
        .expect("get alpha")
        .expect("alpha present");
    assert_eq!(got.vector(), &[1.0_f32, 2.0]);
    let counts = shared.operation_counts();
    assert_eq!(
        counts.get, 0,
        "Manifest coalesced into batch_get: {counts:?}"
    );
    assert_eq!(counts.batch_get, 1, "1 RTT for get: {counts:?}");

    // 2. `batch_get` executes in 1 `batch_get` RTT (`get == 0`).
    shared.reset_operation_counts();
    let batch = index
        .batch_get(
            vec![
                Bytes::from_static(b"alpha"),
                Bytes::from_static(b"missing"),
                Bytes::from_static(b"beta"),
            ],
            GetOptions::default().with_payload(),
        )
        .await
        .expect("batch_get");
    assert_eq!(batch.len(), 3);
    let counts = shared.operation_counts();
    assert_eq!(
        counts.get, 0,
        "Manifest coalesced into batch_get: {counts:?}"
    );
    assert_eq!(counts.batch_get, 1, "1 RTT for batch_get: {counts:?}");

    // 3. Corrupt record bytes + Building/absent Manifest: Manifest lifecycle
    //    errors must always win before any record key is decoded.
    let index_id = index.logical_index_id();
    let corrupt_rec_key = keys::record_key(index_id, &Bytes::from_static(b"alpha")).expect("key");
    {
        let mut raw = shared.begin_write().await.expect("begin corrupt write");
        raw.put(Bytes::from(corrupt_rec_key), Bytes::from_static(b"corrupt"))
            .await
            .expect("corrupt record");
        let building =
            IndexManifest::new(IndexLifecycle::Building, index_id, flat_config(), [0; 32])
                .expect("building manifest");
        let manifest_key = keys::manifest_key(index_id);
        let encoded_building = ValueCodec::bootstrap()
            .encode(&PersistentValue::IndexManifest(Box::new(building)))
            .expect("encode building");
        raw.put(Bytes::from(manifest_key), Bytes::from(encoded_building))
            .await
            .expect("put building");
        raw.commit().await.expect("commit building");
    }
    assert_eq!(
        index
            .get(Bytes::from_static(b"alpha"), GetOptions::default())
            .await
            .expect_err("building beats corrupt record")
            .kind(),
        ErrorKind::IndexBuilding
    );
    assert_eq!(
        index
            .batch_get(vec![Bytes::from_static(b"alpha")], GetOptions::default())
            .await
            .expect_err("building beats corrupt record in batch_get")
            .kind(),
        ErrorKind::IndexBuilding
    );

    delete_raw(&shared, keys::manifest_key(index_id)).await;
    assert_eq!(
        index
            .get(Bytes::from_static(b"alpha"), GetOptions::default())
            .await
            .expect_err("not found beats corrupt record")
            .kind(),
        ErrorKind::IndexNotFound
    );
    assert_eq!(
        index
            .batch_get(vec![Bytes::from_static(b"alpha")], GetOptions::default())
            .await
            .expect_err("not found beats corrupt record in batch_get")
            .kind(),
        ErrorKind::IndexNotFound
    );

    runtime.shutdown().await.expect("shutdown");
}
