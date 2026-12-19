//! Foreground mutation routing and retry contract tests.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, GetOptions, Index, IndexConfig, LogicalIndexId,
    Metric, Mutation, MutationOutcome, OperationOptions, PartitionKey, Record, RuntimeConfig,
    TreeId, UpsertResult, Value,
};
use ktann::runtime::Runtime;
use ktann::storage::WriteLogicalTxn;
use ktann::storage::backend::{AdmissionBudget, Backend};
use ktann::storage::keys::LogicalKey;
use ktann::storage::values::{
    ChildDelta, ChildEntry, IndexLifecycle, IndexManifest, LeafCenterValue, PartitionHeader,
    PartitionTransition, PersistentValue, StoredHeader,
};
use tokio_util::sync::CancellationToken;

use crate::support::builders::{
    create_committed_tree, header_entries, pk, put_seed, tree_id_of, tree_key,
};
use crate::support::topology_probe::{
    header_of, leaf_member_ids, location_of, populate_internal_digests, sync_internal_digests,
};
use crate::support::{CommitFault, CommitOutcome, MemoryBackend, TestConfig, read_manifest};

fn backend(config: TestConfig) -> MemoryBackend {
    MemoryBackend::with_test_config(config)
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

fn make_runtime(backend: MemoryBackend) -> Runtime<MemoryBackend> {
    Runtime::new(backend, RuntimeConfig::default()).expect("runtime is valid")
}

fn rid(value: u8) -> Bytes {
    Bytes::copy_from_slice(&[b'r', value])
}

fn record(id: &[u8], x: f32, bucket: i64) -> Record {
    Record::new(
        Bytes::copy_from_slice(id),
        Arc::from([x, 0.0_f32]),
        vec![Value::I64(bucket)],
    )
    .expect("valid record")
}

async fn make_index(runtime: &Runtime<MemoryBackend>) -> Index<MemoryBackend> {
    runtime
        .create_index("index", config())
        .await
        .expect("create index")
}

fn commit_outcomes(backend: &MemoryBackend) -> Vec<CommitOutcome> {
    backend
        .history()
        .iter()
        .map(|entry| entry.outcome)
        .collect()
}

async fn assert_record_absent(index: &Index<MemoryBackend>, id: &[u8]) {
    assert!(
        index
            .get(
                Bytes::copy_from_slice(id),
                GetOptions::default().with_payload(),
            )
            .await
            .expect("get")
            .is_none(),
        "record must be absent"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upsert_moves_across_tree_keys_preserving_membership() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    index.insert(record(&rid(1), 1.0, 1)).await.expect("insert");
    let replaced = index
        .upsert(record(&rid(1), 2.0, 7))
        .await
        .expect("cross-tree upsert");
    assert_eq!(replaced, UpsertResult::Replaced);

    let stored = index
        .get(rid(1), GetOptions::default())
        .await
        .expect("get")
        .expect("record exists");
    assert_eq!(stored.vector(), &[2.0, 0.0]);
    assert_eq!(stored.fields(), &[Value::I64(7)]);

    // Exactly one membership exists: the new tree's leaf. The source tree's
    // leaf is empty with an exact zero count.
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let location = location_of(&backend, &manifest, &rid(1))
        .await
        .expect("location exists");
    let tid_7 = tree_id_of(&backend, &manifest, &tree_key(7)).await;
    assert_eq!(location.tree_id(), tid_7);
    assert_eq!(
        leaf_member_ids(&backend, &manifest, &tree_key(1), pk(1)).await,
        BTreeSet::new()
    );
    assert_eq!(
        leaf_member_ids(&backend, &manifest, &tree_key(7), pk(1)).await,
        BTreeSet::from([rid(1)])
    );
    assert_eq!(
        header_of(&backend, &manifest, &tree_key(1), pk(1))
            .await
            .unwrap()
            .entry_count(),
        0
    );
    assert_eq!(
        header_of(&backend, &manifest, &tree_key(7), pk(1))
            .await
            .unwrap()
            .entry_count(),
        1
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_mutate_is_all_or_nothing_on_item_failure() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    index.insert(record(&rid(1), 1.0, 1)).await.expect("insert");
    let keys_before = backend.db_key_count();

    let error = index
        .batch_mutate(vec![
            Mutation::Insert(record(&rid(2), 2.0, 1)),
            Mutation::Insert(record(&rid(1), 9.0, 1)),
        ])
        .await
        .expect_err("duplicate Record ID at position 1");
    assert_eq!(error.kind(), ErrorKind::RecordAlreadyExists);
    assert_eq!(error.position(), Some(1));

    // The first item's mutation is rolled back with the failed batch, and the
    // duplicate target's committed record is unchanged.
    assert_record_absent(&index, &rid(2)).await;
    let stored = index
        .get(rid(1), GetOptions::default())
        .await
        .expect("get 1")
        .expect("record 1 exists");
    assert_eq!(stored.vector(), &[1.0, 0.0]);
    assert_eq!(stored.fields(), &[Value::I64(1)]);
    assert_eq!(backend.db_key_count(), keys_before);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mixed_batch_reports_earliest_item_error_in_input_order() {
    let backend = backend(TestConfig::default());
    let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
        .expect("runtime is valid");
    let index = make_index(&runtime).await;
    let manifest = read_manifest(&backend, index.logical_index_id()).await;

    index
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect("insert 1");
    index
        .insert(record(&rid(2), 2.0, 1))
        .await
        .expect("insert 2");

    // Overwrite rid(2)'s Record Location with malformed bytes so an Upsert on
    // rid(2) fails closed with Corruption during location decoding.
    let location = ktann::storage::keys::location_key(manifest.logical_index_id(), &rid(2))
        .expect("location key");
    let mut raw = backend.begin_write().await.expect("begin write");
    ktann::storage::backend::WriteTxn::put(
        &mut raw,
        Bytes::from(location),
        Bytes::from_static(b"malformed"),
    )
    .await
    .expect("corrupt location");
    use ktann::storage::backend::WriteTxn as _;
    raw.commit().await.expect("commit corruption");

    // Position 0 (duplicate Insert) must report before position 1 (corrupt Upsert).
    let insert_first = index
        .batch_mutate(vec![
            Mutation::Insert(record(&rid(1), 3.0, 1)),
            Mutation::Upsert(record(&rid(2), 4.0, 1)),
        ])
        .await
        .expect_err("duplicate insert at position 0");
    assert_eq!(insert_first.kind(), ErrorKind::RecordAlreadyExists);
    assert_eq!(insert_first.position(), Some(0));

    // Reversing the order must report Corruption at position 0 before position 1.
    let upsert_first = index
        .batch_mutate(vec![
            Mutation::Upsert(record(&rid(2), 4.0, 1)),
            Mutation::Insert(record(&rid(1), 3.0, 1)),
        ])
        .await
        .expect_err("corrupt upsert at position 0");
    assert_eq!(upsert_first.kind(), ErrorKind::Corruption);
    assert_eq!(upsert_first.position(), Some(0));

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn empty_batch_succeeds_without_storage_work() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;
    let keys_before = backend.db_key_count();

    let outcomes = index.batch_mutate(Vec::new()).await.expect("empty batch");
    assert_eq!(outcomes, Vec::new());
    assert_eq!(backend.db_key_count(), keys_before);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_records_fail_validation_before_storage_work() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;
    let keys_before = backend.db_key_count();

    // A wrong vector dimension is rejected before any transaction begins.
    let wrong_dimension = Record::new(rid(1), Arc::from([1.0_f32, 0.0, 0.0]), vec![Value::I64(1)])
        .expect("record shape is valid");
    let error = index
        .insert(wrong_dimension)
        .await
        .expect_err("dimension mismatch");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    // A wrong field type fails the whole batch at the item's position, and
    // the valid first item is never committed.
    let wrong_type = Record::new(rid(3), Arc::from([1.0_f32, 0.0]), vec![Value::Bool(true)])
        .expect("record shape is valid");
    let error = index
        .batch_mutate(vec![
            Mutation::Insert(record(&rid(2), 1.0, 1)),
            Mutation::Insert(wrong_type),
        ])
        .await
        .expect_err("field type mismatch");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.position(), Some(1));

    assert_record_absent(&index, &rid(2)).await;
    assert_eq!(backend.db_key_count(), keys_before);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn contention_exhaustion_is_reported_and_nothing_commits() {
    let backend = backend(TestConfig::default());
    let runtime = Runtime::new(
        backend.clone(),
        RuntimeConfig::default()
            .with_attempts(1, 3)
            .expect("valid attempts"),
    )
    .expect("runtime is valid");
    let index = make_index(&runtime).await;

    backend
        .set_fault_plan(vec![CommitFault::Abort; 8])
        .expect("fault plan");
    let error = index
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect_err("three aborted attempts exhaust the policy");
    assert_eq!(error.kind(), ErrorKind::ContentionExhausted);

    let outcomes = commit_outcomes(&backend);
    let aborted = outcomes
        .iter()
        .filter(|outcome| **outcome == CommitOutcome::Aborted)
        .count();
    assert_eq!(aborted, 3, "exactly the configured attempts ran");
    assert_record_absent(&index, &rid(1)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_and_deadline_fail_before_storage_work() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;
    let keys_before = backend.db_key_count();

    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let error = index
        .with_operation(OperationOptions::default().with_cancellation(cancellation))
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect_err("cancelled before admission");
    assert_eq!(error.kind(), ErrorKind::Cancelled);

    let error = index
        .with_operation(OperationOptions::default().with_deadline(Instant::now()))
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect_err("expired deadline");
    assert_eq!(error.kind(), ErrorKind::DeadlineExceeded);

    assert_eq!(backend.db_key_count(), keys_before);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_closed_runtime_rejects_mutations() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;
    runtime.shutdown().await.expect("shutdown");

    let error = index
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect_err("runtime closed");
    assert_eq!(error.kind(), ErrorKind::RuntimeClosed);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_building_or_dropped_index_fails_closed() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let building = make_index(&runtime).await;

    // Flip the persisted Manifest to Building underneath the open handle.
    let manifest = read_manifest(&backend, building.logical_index_id()).await;
    {
        let raw = backend.begin_write().await.expect("begin write");
        let limits = backend.hard_limits();
        let budget = backend.admission_budget();
        let mut txn = WriteLogicalTxn::bootstrap(raw, limits, budget);
        txn.put(
            LogicalKey::Manifest(manifest.logical_index_id()),
            PersistentValue::IndexManifest(Box::new(
                manifest.with_lifecycle(IndexLifecycle::Building),
            )),
        )
        .await
        .expect("put building manifest");
        txn.commit().await.expect("commit building manifest");
    }
    let error = building
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect_err("building index");
    assert_eq!(error.kind(), ErrorKind::IndexBuilding);

    // A completed drop removes the Manifest; the stale handle fails closed.
    let dropped = runtime
        .create_index("index-2", config())
        .await
        .expect("create second index");
    runtime.drop_index("index-2").await.expect("drop");
    let error = dropped
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect_err("dropped index");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backend_admission_limits_are_enforced() {
    let backend = backend(TestConfig {
        admission_budget: AdmissionBudget {
            max_mutations: 4,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        },
        ..TestConfig::default()
    });
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    let error = index
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect_err("the mutation exceeds the admission budget");
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    assert_record_absent(&index, &rid(1)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mutations_work_on_an_index_without_tree_key_fields() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index(
            "fieldless",
            IndexConfig::new(2, Metric::L2).expect("valid config"),
        )
        .await
        .expect("create index");

    let record =
        |x: f32| Record::new(rid(1), Arc::from([x, 0.0_f32]), Vec::new()).expect("valid record");
    index.insert(record(1.0)).await.expect("insert");
    let stored = index
        .get(rid(1), GetOptions::default())
        .await
        .expect("get")
        .expect("record exists");
    assert_eq!(stored.vector(), &[1.0, 0.0]);
    assert!(stored.fields().is_empty());

    assert_eq!(
        index.upsert(record(2.0)).await.expect("upsert"),
        UpsertResult::Replaced
    );
    assert!(index.delete(rid(1)).await.expect("delete"));
    assert_record_absent(&index, &rid(1)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_mutations_converge_with_exact_membership() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    // Racing first inserts on one Tree Key conflict on tree creation and the
    // leaf Header; whole-attempt retries converge both mutations.
    let mut tasks = Vec::new();
    for value in 0..8_u8 {
        let index = index.clone();
        tasks.push(tokio::spawn(async move {
            index.insert(record(&rid(value), 1.0, 1)).await
        }));
    }
    for task in tasks {
        task.await
            .expect("mutation task did not panic")
            .expect("every racing insert commits");
    }

    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let members = leaf_member_ids(&backend, &manifest, &tree_key(1), pk(1)).await;
    assert_eq!(members.len(), 8);
    assert_eq!(
        header_of(&backend, &manifest, &tree_key(1), pk(1))
            .await
            .unwrap()
            .entry_count(),
        8
    );
    for value in 0..8_u8 {
        assert!(
            index
                .get(rid(value), GetOptions::default())
                .await
                .expect("get")
                .is_some()
        );
    }
}

/// A one-dimensional L2 index: rotation is the identity at dimension 1, so
/// routing distances are plain squared differences and the seeded centroids
/// below need no numeric setup.
fn config_1d() -> IndexConfig {
    IndexConfig::new(1, Metric::L2)
        .expect("valid dimension")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("valid field"),
        ])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields")
}

fn record_1d(id: &[u8], x: f32, bucket: i64) -> Record {
    Record::new(
        Bytes::copy_from_slice(id),
        Arc::from([x]),
        vec![Value::I64(bucket)],
    )
    .expect("valid record")
}

/// One partition's ready-state Header seed entry.
fn header_entry(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    level: u32,
    count: u32,
) -> Vec<(LogicalKey, PersistentValue)> {
    let parent_hint = (partition.get() != 1).then_some(pk(1));
    header_entries(
        index,
        tree_id,
        partition,
        PartitionHeader::new(level, count, 0, parent_hint, PartitionTransition::Ready)
            .expect("header"),
    )
}

/// One Child Entry seed edge from `parent` to `child`.
fn edge_entry(
    index: LogicalIndexId,
    tree_id: TreeId,
    parent: PartitionKey,
    child: PartitionKey,
    centroid: f32,
) -> (LogicalKey, PersistentValue) {
    (
        LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: parent,
            child,
        },
        PersistentValue::ChildEntry(ChildEntry::new(vec![centroid])),
    )
}

/// Puts every seed entry and commits them in one transaction.
async fn seed_topology(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    entries: impl IntoIterator<Item = (LogicalKey, PersistentValue)>,
) {
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    for (key, value) in entries {
        stage_leaf_center(&mut txn, manifest, &key, &value).await;
        put_seed(&mut txn, key, value).await;
    }
    txn.commit().await.expect("commit topology");
}

/// Keeps a hand-staged partition's `LeafCenter` consistent with its Header:
/// a level-1 Header gets an origin center; a higher level removes any stale one.
async fn stage_leaf_center<T: ktann::storage::backend::WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    key: &LogicalKey,
    value: &PersistentValue,
) {
    let (
        LogicalKey::Header {
            index,
            tree_id,
            partition,
        },
        PersistentValue::PartitionHeader(header),
    ) = (key, value)
    else {
        return;
    };
    let center_key = LogicalKey::LeafCenter {
        index: *index,
        tree_id: *tree_id,
        partition: *partition,
    };
    if header.level() == 1 {
        let origin = vec![0.0; manifest.config().dimension()];
        txn.put(
            center_key,
            PersistentValue::LeafCenter(LeafCenterValue::quantize(&origin).expect("center")),
        )
        .await
        .expect("seed leaf center");
    } else {
        txn.delete(center_key).await.expect("drop leaf center");
    }
}

/// Seeds the grown root shape for `bucket`: root PK 1 at level 2 with leaf
/// children PK 2 (centroid 0.0) and PK 3 (centroid 10.0), each with its Header
/// and `LeafCenter` installed.
async fn seed_grown_tree(backend: &MemoryBackend, manifest: &IndexManifest, bucket: i64) -> TreeId {
    let key = tree_key(bucket);
    let tree_id = create_committed_tree(backend, manifest, &key).await;
    let index = manifest.logical_index_id();
    let pk = |value: u64| PartitionKey::new(value).expect("valid partition key");
    let mut seeded: Vec<_> = [
        header_entry(index, tree_id, pk(1), 2, 2),
        header_entry(index, tree_id, pk(2), 1, 0),
        header_entry(index, tree_id, pk(3), 1, 0),
    ]
    .into_iter()
    .flatten()
    .collect();
    seeded.push(edge_entry(index, tree_id, pk(1), pk(2), 0.0));
    seeded.push(edge_entry(index, tree_id, pk(1), pk(3), 10.0));
    populate_internal_digests(&mut seeded);
    seed_topology(backend, manifest, seeded).await;
    tree_id
}

/// Extends the seeded two-level tree to three levels by turning its two leaf
/// children into internal partitions and adding four empty leaf children.
async fn deepen_tree(backend: &MemoryBackend, manifest: &IndexManifest, bucket: i64) {
    let key = tree_key(bucket);
    let tree_id = tree_id_of(backend, manifest, &key).await;
    let index = manifest.logical_index_id();
    let pk = |value: u64| PartitionKey::new(value).expect("valid partition key");
    let mut entries: Vec<_> = [
        header_entry(index, tree_id, pk(1), 3, 2),
        header_entry(index, tree_id, pk(2), 2, 2),
        header_entry(index, tree_id, pk(3), 2, 2),
        header_entry(index, tree_id, pk(4), 1, 0),
        header_entry(index, tree_id, pk(5), 1, 0),
        header_entry(index, tree_id, pk(6), 1, 0),
        header_entry(index, tree_id, pk(7), 1, 0),
    ]
    .into_iter()
    .flatten()
    .collect();
    entries.extend([
        edge_entry(index, tree_id, pk(2), pk(4), 0.0),
        edge_entry(index, tree_id, pk(2), pk(5), 1.0),
        edge_entry(index, tree_id, pk(3), pk(6), 10.0),
        edge_entry(index, tree_id, pk(3), pk(7), 11.0),
    ]);
    populate_internal_digests(&mut entries);
    seed_topology(backend, manifest, entries).await;
    sync_internal_digests(backend, manifest, &key, &[pk(1)]).await;
}

/// Widens the seeded three-level tree so each level-two body holds 520 Child
/// Entries: at dimension 1 the 256-item scan page splits each body into three
/// backend pages, so a two-body wave distinguishes batched lockstep rounds
/// from serialized per-body page reads. Only the leaves the write beam can
/// select are seeded as write-accepting; the remaining children exist as
/// edges only.
async fn widen_tree(backend: &MemoryBackend, manifest: &IndexManifest, bucket: i64) {
    const BODY_CHILDREN: u64 = 520;
    let key = tree_key(bucket);
    let tree_id = tree_id_of(backend, manifest, &key).await;
    let index = manifest.logical_index_id();
    let pk = |value: u64| PartitionKey::new(value).expect("valid partition key");
    let mut entries: Vec<_> = [
        header_entry(index, tree_id, pk(1), 3, 2),
        header_entry(index, tree_id, pk(2), 2, BODY_CHILDREN as u32),
        header_entry(index, tree_id, pk(3), 2, BODY_CHILDREN as u32),
    ]
    .into_iter()
    .flatten()
    .collect();
    entries.push(edge_entry(index, tree_id, pk(1), pk(2), 0.0));
    entries.push(edge_entry(index, tree_id, pk(1), pk(3), 1_000.0));
    for i in 0..BODY_CHILDREN {
        entries.push(edge_entry(index, tree_id, pk(2), pk(1_000 + i), i as f32));
        entries.push(edge_entry(
            index,
            tree_id,
            pk(3),
            pk(2_000 + i),
            1_000.0 + i as f32,
        ));
    }
    // The inserted records can only select the nearest leaves at either end;
    // those need the full write-accepting seed.
    for i in 0..=8_u64 {
        for leaf in [pk(1_000 + i), pk(2_000 + i)] {
            entries.extend(header_entry(index, tree_id, leaf, 1, 0));
        }
    }
    populate_internal_digests(&mut entries);
    for chunk in entries.chunks(128) {
        seed_topology(backend, manifest, chunk.iter().cloned()).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_inserts_share_routing_and_apply_writes_once() {
    let backend = backend(TestConfig::default());
    // Exact backend operation counts are incompatible with background fixup
    // workers: the 43 inserts over-fill both seeded leaves, and a worker that
    // wakes inside the counted window adds its own reads. This test measures
    // foreground work only, so it runs without maintenance workers.
    let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
        .expect("runtime is valid");
    let index = runtime
        .create_index("batched", config_1d())
        .await
        .expect("create index");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    seed_grown_tree(&backend, &manifest, 1).await;

    const N: usize = 43;
    backend.reset_operation_counts();
    let outcomes = index
        .batch_mutate(
            (0..N as u8)
                .map(|i| {
                    let x = if i % 2 == 0 { 0.5 } else { 10.5 };
                    Mutation::Insert(record_1d(&rid(i), x, 1))
                })
                .collect(),
        )
        .await
        .expect("batch insert");
    assert_eq!(outcomes.len(), N);

    let counts = backend.operation_counts();
    // Because the fixture seeded the keyed tree directly into the backend,
    // root hint cache starts cold for bucket 1: RTT 1 coalesces Manifest
    // validation, TreeManifest(bucket=1), and Insert Record keys (zero
    // standalone `get`). Grouped descent then reads the root view in RTT 2,
    // scans the single root body, reads both Ready leaves in RTT 3 (keeping
    // all descent authority reads unprotected), and warms the target
    // LeafCenters in one coalesced batch. All are independent of batch size.
    assert_eq!(counts.get, 0, "Manifest coalesced into RTT 1: {counts:?}");
    assert_eq!(
        counts.batch_get, 4,
        "Manifest+TreeManifest, root, leaf, and warm batches: {counts:?}"
    );
    assert_eq!(counts.scan, 1, "single-body root scan: {counts:?}");
    assert_eq!(counts.batch_scan, 0, "batched scan rounds: {counts:?}");
    // The whole attempt lands in one backend write call: every record-group
    // write plus one Leaf Counter update per touched leaf join the single
    // deferred apply.
    assert_eq!(counts.batch_mutate, 1, "one write call: {counts:?}");
    // Conflicts are established by I/O-free protection of exactly the keys
    // the outcome depends on (the Manifest, routed leaf structure, incoming
    // edges, and Record IDs), never by additional reads; leaf counts change
    // through commutative adds.
    assert!(counts.protect >= 1, "protected keys: {counts:?}");

    // All records, including a partial routing group, land in the correct leaf.
    assert_eq!(
        leaf_member_ids(&backend, &manifest, &tree_key(1), pk(2))
            .await
            .len(),
        22
    );
    assert_eq!(
        leaf_member_ids(&backend, &manifest, &tree_key(1), pk(3))
            .await
            .len(),
        21
    );
    // The committed Headers carry the exact per-item arithmetic the unbatched
    // sequence produced: one count increment and one cache-epoch bump per
    // record over the seeded epoch 0.
    let header_2 = header_of(&backend, &manifest, &tree_key(1), pk(2))
        .await
        .unwrap();
    assert_eq!(header_2.entry_count(), 22);
    assert_eq!(header_2.cache_epoch(), 22);
    let header_3 = header_of(&backend, &manifest, &tree_key(1), pk(3))
        .await
        .unwrap();
    assert_eq!(header_3.entry_count(), 21);
    assert_eq!(header_3.cache_epoch(), 21);
    for i in 0..N as u8 {
        assert!(
            index
                .get(rid(i), GetOptions::default())
                .await
                .expect("get")
                .is_some()
        );
    }

    // Follow-up batch with warm root hint cache and PartitionCache skips root-view
    // discovery and LeafCenter warming (`batch_get == 2`: RTT 1 Manifest+root+records,
    // RTT 2 both leaf headers).
    backend.reset_operation_counts();
    let warm_outcomes = index
        .batch_mutate(
            (N as u8..(N as u8 + 4))
                .map(|i| {
                    let x = if i % 2 == 0 { 0.5 } else { 10.5 };
                    Mutation::Insert(record_1d(&rid(i), x, 1))
                })
                .collect(),
        )
        .await
        .expect("warm 2-level batch insert");
    assert_eq!(warm_outcomes.len(), 4);
    let warm_counts = backend.operation_counts();
    assert_eq!(warm_counts.get, 0, "warm 2-level get: {warm_counts:?}");
    assert_eq!(
        warm_counts.batch_get, 2,
        "warm 2-level batch_mutate must skip TreeManifest + LeafCenter RTTs: {warm_counts:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_routing_reads_authority_once_per_tree_level() {
    let backend = backend(TestConfig::default());
    let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
        .expect("runtime is valid");
    let index = runtime
        .create_index("deep-batched", config_1d())
        .await
        .expect("create index");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    seed_grown_tree(&backend, &manifest, 1).await;
    deepen_tree(&backend, &manifest, 1).await;

    backend.reset_operation_counts();
    index
        .batch_mutate(
            (0..16_u8)
                .map(|i| {
                    let x = match i % 4 {
                        0 => 0.1,
                        1 => 0.9,
                        2 => 10.1,
                        _ => 10.9,
                    };
                    Mutation::Insert(record_1d(&rid(i), x, 1))
                })
                .collect(),
        )
        .await
        .expect("batch insert");

    let counts = backend.operation_counts();
    // Because the fixture seeded the keyed tree directly into the backend,
    // root hint cache starts cold for bucket 1: RTT 1 coalesces Manifest
    // validation, TreeManifest(bucket=1), and Insert Record keys, followed by
    // the root view, two authority waves, and one warm batch.
    assert_eq!(counts.get, 0, "Manifest coalesced into RTT 1: {counts:?}");
    assert_eq!(
        counts.batch_get, 5,
        "Manifest+TreeManifest, root view, two authority waves, and warm batch: {counts:?}"
    );
    // The single-body root wave uses one standalone scan, and the two-body
    // level-two wave scans both bodies in one batched lockstep round instead
    // of one serialized scan per body.
    assert_eq!(counts.scan, 1, "single-body root scan: {counts:?}");
    assert_eq!(
        counts.batch_scan, 1,
        "multi-body lockstep scan rounds: {counts:?}"
    );
    assert_eq!(
        counts.batch_scan_ranges, 2,
        "batched scan ranges: {counts:?}"
    );
    for i in 0..16_u8 {
        assert!(
            index
                .get(rid(i), GetOptions::default())
                .await
                .expect("get")
                .is_some()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_routing_scans_wide_bodies_in_lockstep() {
    // Cap backend scan pages at 256 items so 520-child bodies span three
    // lockstep continuation rounds under `BODY_SCAN_LIMITS`.
    let backend = backend(TestConfig {
        max_scan_page_items: 256,
        ..TestConfig::default()
    });
    // Exact backend operation counts are incompatible with background fixup
    // workers; this test drives no maintenance, so it runs workerless.
    let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
        .expect("runtime is valid");
    let index = runtime
        .create_index("wide-batched", config_1d())
        .await
        .expect("create index");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    seed_grown_tree(&backend, &manifest, 1).await;
    widen_tree(&backend, &manifest, 1).await;

    backend.reset_operation_counts();
    index
        .batch_mutate(
            [0.0_f32, 1.0, 2.0, 3.0, 1_000.0, 1_001.0, 1_002.0, 1_003.0]
                .iter()
                .enumerate()
                .map(|(i, &x)| Mutation::Insert(record_1d(&rid(i as u8), x, 1)))
                .collect(),
        )
        .await
        .expect("batch insert");

    let counts = backend.operation_counts();
    // The single-body root wave scans its two-child body in one standalone
    // scan. Both level-two bodies hold 520 Child Entries — three 256-item pages
    // each — and their wave completes in three batched lockstep rounds (two
    // ranges each) instead of six serialized page reads.
    assert_eq!(counts.scan, 1, "single-body root scan: {counts:?}");
    assert_eq!(
        counts.batch_scan, 3,
        "multi-body lockstep scan rounds: {counts:?}"
    );
    assert_eq!(
        counts.batch_scan_ranges, 6,
        "batched scan ranges: {counts:?}"
    );

    for i in 0..8_u8 {
        assert!(
            index
                .get(rid(i), GetOptions::default())
                .await
                .expect("get")
                .is_some()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_upserts_read_locations_in_one_call() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("batched-upsert", config_1d())
        .await
        .expect("create index");

    const N: usize = 20;
    let upserts = (0..N as u8)
        .map(|i| Mutation::Upsert(record_1d(&rid(i), 1.0, 1)))
        .collect::<Vec<_>>();
    index.batch_mutate(upserts).await.expect("seed upserts");

    backend.reset_operation_counts();
    let outcomes = index
        .batch_mutate(
            (0..N as u8)
                .map(|i| Mutation::Upsert(record_1d(&rid(i), 2.0, 1)))
                .collect(),
        )
        .await
        .expect("replace upserts");
    assert_eq!(
        outcomes,
        vec![MutationOutcome::Upserted { replaced: true }; N]
    );

    // RTT 1 coalesces Manifest validation, every Record Location, and the
    // hinted leaf-root view into one batch_get; replacements read nothing
    // else (the cached root center encodes every entry).
    let counts = backend.operation_counts();
    assert_eq!(counts.get, 0, "point reads: {counts:?}");
    assert_eq!(counts.batch_get, 1, "batched reads: {counts:?}");

    for i in 0..N as u8 {
        let stored = index
            .get(rid(i), GetOptions::default())
            .await
            .expect("get")
            .expect("record exists");
        assert_eq!(stored.vector(), &[2.0]);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_deletes_read_membership_in_bounded_calls() {
    let backend = backend(TestConfig::default());
    // Exact backend operation counts are incompatible with background fixup
    // workers; this test drives no maintenance, so it runs workerless.
    let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
        .expect("runtime is valid");
    let index = runtime
        .create_index("batched-delete", config_1d())
        .await
        .expect("create index");

    const N: usize = 20;
    index
        .batch_mutate(
            (0..N as u8)
                .map(|i| Mutation::Insert(record_1d(&rid(i), 1.0, 1)))
                .collect(),
        )
        .await
        .expect("seed inserts");

    backend.reset_operation_counts();
    let outcomes = index
        .batch_mutate(
            (0..N as u8)
                .map(|i| Mutation::Delete(rid(i)))
                .chain(std::iter::once(Mutation::Delete(rid(250))))
                .collect(),
        )
        .await
        .expect("batch delete");
    assert_eq!(
        outcomes,
        vec![MutationOutcome::Deleted { existed: true }; N]
            .into_iter()
            .chain(std::iter::once(MutationOutcome::Deleted { existed: false }))
            .collect::<Vec<_>>()
    );

    let counts = backend.operation_counts();
    // RTT 1 coalesces Manifest validation with every Record Location; each
    // delete follows its cached location without reading anything else.
    assert_eq!(counts.batch_get, 1, "batched reads: {counts:?}");
    assert_eq!(counts.get, 0, "point reads: {counts:?}");
    for i in 0..N as u8 {
        assert_record_absent(&index, &rid(i)).await;
    }
}

/// Upserts and deletes read no per-record key but the Record Location: no
/// Vector Record, Leaf Entry, or source leaf `Header`/`LeafCounter`. On a warm
/// 1-level tree each takes one read round trip plus its commit, and deleting
/// an absent Record ID writes nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upserts_and_deletes_read_only_record_locations() {
    use ktann::storage::keys;

    let backend = backend(TestConfig::default());
    let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
        .expect("runtime is valid");
    let index = runtime
        .create_index("location-only", config_1d())
        .await
        .expect("create index");
    for (id, x, bucket) in [(b"a", 1.0, 1), (b"b", 2.0, 1), (b"c", 3.0, 2)] {
        index
            .insert(record_1d(id, x, bucket))
            .await
            .expect("seed insert");
    }

    // Each step: one operation, its expected outcome, and its read RTTs.
    let steps: [(Mutation, MutationOutcome); 5] = [
        (
            Mutation::Upsert(record_1d(b"a", 1.5, 1)),
            MutationOutcome::Upserted { replaced: true },
        ),
        (
            Mutation::Upsert(record_1d(b"b", 2.5, 2)),
            MutationOutcome::Upserted { replaced: true },
        ),
        (
            Mutation::Insert(record_1d(b"a", 9.0, 1)),
            MutationOutcome::Inserted,
        ),
        (
            Mutation::Delete(Bytes::from_static(b"a")),
            MutationOutcome::Deleted { existed: true },
        ),
        (
            Mutation::Delete(Bytes::from_static(b"absent")),
            MutationOutcome::Deleted { existed: false },
        ),
    ];
    for (step, (mutation, expected)) in steps.into_iter().enumerate() {
        backend.reset_operation_counts();
        backend.record_point_reads();
        let outcome = index.batch_mutate(vec![mutation]).await;
        let reads = backend.take_point_reads();
        let counts = backend.operation_counts();
        if step == 2 {
            // A duplicate insert fails from the Record Location alone.
            assert_eq!(
                outcome.expect_err("duplicate").kind(),
                ErrorKind::RecordAlreadyExists
            );
        } else {
            assert_eq!(outcome.expect("mutation"), vec![expected], "step {step}");
        }
        assert_eq!(counts.get, 0, "step {step}: {counts:?}");
        assert_eq!(counts.batch_get, 1, "step {step}: {counts:?}");
        if step == 4 {
            assert_eq!(counts.batch_mutate, 0, "absent delete writes nothing");
        }
        for key in reads {
            let decoded = keys::decode_key(&[DataType::I64], &key).expect("logical key");
            assert!(
                !matches!(
                    decoded,
                    LogicalKey::Record { .. }
                        | LogicalKey::Payload { .. }
                        | LogicalKey::LeafEntry { .. }
                ),
                "step {step} read a record-group or entry key: {decoded:?}"
            );
            // Only a target's view (the warm root, prefetched in RTT 1) may be
            // read; deletes read no partition key at all.
            if matches!(step, 3 | 4) {
                assert!(
                    matches!(
                        decoded,
                        LogicalKey::Manifest(_) | LogicalKey::Location { .. }
                    ),
                    "step {step} read {decoded:?}"
                );
            }
        }
    }
    runtime.shutdown().await.expect("shutdown");
}

/// A malformed Record Location — the only per-record key a mutation reads —
/// fails insert, upsert, and delete closed at the original batch position.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_membership_corruption_keeps_input_position_and_rolls_back() {
    use ktann::storage::backend::WriteTxn;
    use ktann::storage::keys;

    for op in 0..3 {
        let backend = backend(TestConfig::default());
        let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
            .expect("runtime");
        let index = runtime
            .create_index("corrupt-mutation", config())
            .await
            .expect("index");
        index
            .batch_mutate(vec![
                Mutation::Insert(record(&rid(1), 1.0, 1)),
                Mutation::Insert(record(&rid(2), 2.0, 1)),
            ])
            .await
            .expect("seed records");
        let key = keys::location_key(index.logical_index_id(), &rid(2)).expect("key");
        let mut raw = backend.begin_write().await.expect("transaction");
        raw.put(Bytes::from(key), Bytes::from_static(b"malformed"))
            .await
            .expect("corrupt value");
        raw.commit().await.expect("commit corruption");

        let (second, third) = match op {
            0 => (
                Mutation::Upsert(record(&rid(1), 4.0, 1)),
                Mutation::Insert(record(&rid(2), 5.0, 1)),
            ),
            1 => (
                Mutation::Upsert(record(&rid(1), 4.0, 1)),
                Mutation::Upsert(record(&rid(2), 5.0, 1)),
            ),
            _ => (Mutation::Delete(rid(1)), Mutation::Delete(rid(2))),
        };
        let error = index
            .batch_mutate(vec![
                Mutation::Insert(record(&rid(3), 3.0, 1)),
                second,
                third,
            ])
            .await
            .expect_err("batch must fail closed");
        assert_eq!(error.kind(), ErrorKind::Corruption, "op {op}");
        assert_eq!(error.position(), Some(2), "op {op}");
        assert_record_absent(&index, &rid(3)).await;
        let existing = index
            .get(rid(1), GetOptions::default())
            .await
            .expect("get")
            .expect("record");
        assert_eq!(existing.vector(), record(&rid(1), 1.0, 1).vector());
        runtime.shutdown().await.expect("shutdown");
    }
}

/// Routes entering different members of one internal split family share its
/// body scans, including when several beam paths belong to the same record.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_routing_scans_each_split_family_body_once() {
    for (capacity, beam, body_entries) in [
        (0, 1, 2),
        (0, 6, 2),
        (1, 1, 2),
        (1, 6, 2),
        (1 << 20, 1, 2),
        (1 << 20, 6, 2),
        (0, 6, 520),
        (1 << 20, 6, 520),
    ] {
        // Cap backend scan pages at 256 items so 520-child bodies span three
        // lockstep continuation rounds under `BODY_SCAN_LIMITS`.
        let backend = backend(TestConfig {
            max_scan_page_items: 256,
            ..TestConfig::default()
        });
        let runtime = Runtime::new(
            backend.clone(),
            crate::support::manual_maintenance_config()
                .with_partition_cache_bytes(capacity)
                .expect("cache capacity")
                .with_write_beam_size(beam)
                .expect("write beam"),
        )
        .expect("runtime");
        let index = runtime
            .create_index("split-family-routing", config_1d())
            .await
            .expect("index");
        let manifest = read_manifest(&backend, index.logical_index_id()).await;
        let tree_id = seed_grown_tree(&backend, &manifest, 1).await;
        deepen_tree(&backend, &manifest, 1).await;

        // Root -> source 2 and targets 3/8. Source 2 still owns leaves
        // 4/5, target 3 owns leaves 6/7, and target 8 is empty. Every
        // incoming path must see the union of those three bodies.
        let key = tree_key(1);
        let id = manifest.logical_index_id();
        let pk = |value| PartitionKey::new(value).expect("partition");
        let mut entries = header_entry(id, tree_id, pk(1), 3, 3);
        entries.push(edge_entry(id, tree_id, pk(1), pk(8), 20.0));
        for (partition, count, transition) in [
            (
                pk(2),
                body_entries,
                PartitionTransition::DrainingSplit {
                    left: pk(3),
                    right: pk(8),
                },
            ),
            (
                pk(3),
                body_entries,
                PartitionTransition::ReceivingSplit { source: pk(2) },
            ),
            (
                pk(8),
                0,
                PartitionTransition::ReceivingSplit { source: pk(2) },
            ),
        ] {
            entries.push((
                LogicalKey::Header {
                    index: id,
                    tree_id,
                    partition,
                },
                PersistentValue::PartitionHeader(StoredHeader::from(
                    PartitionHeader::new(2, count, 0, Some(pk(1)), transition).expect("header"),
                )),
            ));
        }
        // Faraway children force three scan pages without changing the
        // nearest leaves for this batch. Seed complete leaf authorities
        // so the topology remains valid even for a wider future beam.
        for offset in 2..body_entries {
            for (parent, child) in [
                (pk(2), pk(1_000 + u64::from(offset))),
                (pk(3), pk(2_000 + u64::from(offset))),
            ] {
                entries.push(edge_entry(
                    id,
                    tree_id,
                    parent,
                    child,
                    1_000.0 + offset as f32,
                ));
                entries.extend(header_entry(id, tree_id, child, 1, 0));
            }
        }
        for chunk in entries.chunks(128) {
            seed_topology(&backend, &manifest, chunk.iter().cloned()).await;
        }
        sync_internal_digests(&backend, &manifest, &key, &[pk(1), pk(2), pk(3)]).await;

        for pass in 0..2_u8 {
            backend.reset_operation_counts();
            index
                .batch_mutate(
                    [0.0, 1.0, 10.0, 11.0, 20.0]
                        .into_iter()
                        .enumerate()
                        .map(|(item, x)| Mutation::Insert(record_1d(&[pass, item as u8], x, 1)))
                        .collect(),
                )
                .await
                .expect("batch insert through split family");
            let counts = backend.operation_counts();
            let (expected_scans, expected_batch_scans, expected_batch_ranges) =
                if pass == 1 && capacity > 1 {
                    (0, 0, 0)
                } else {
                    let pages = body_entries.div_ceil(256) as usize;
                    // One standalone scan for the single-body root wave, plus
                    // batched lockstep rounds for the empty target and every
                    // page of both nonempty split-family bodies.
                    (1, pages, 1 + 2 * pages)
                };
            assert_eq!(
                counts.scan, expected_scans,
                "capacity={capacity}, beam={beam}, body_entries={body_entries}, pass={pass}: {counts:?}"
            );
            assert_eq!(
                counts.batch_scan, expected_batch_scans,
                "capacity={capacity}, beam={beam}, body_entries={body_entries}, pass={pass}: {counts:?}"
            );
            assert_eq!(
                counts.batch_scan_ranges, expected_batch_ranges,
                "capacity={capacity}, beam={beam}, body_entries={body_entries}, pass={pass}: {counts:?}"
            );
        }
        for (leaf, items) in [(4, vec![0]), (5, vec![1]), (6, vec![2]), (7, vec![3, 4])] {
            let expected = (0..2_u8)
                .flat_map(|pass| items.iter().map(move |&item| Bytes::from(vec![pass, item])))
                .collect();
            assert_eq!(
                leaf_member_ids(&backend, &manifest, &tree_key(1), pk(leaf)).await,
                expected,
                "capacity={capacity}, beam={beam}, leaf={leaf}"
            );
        }
        runtime.shutdown().await.expect("shutdown");
    }
}

/// Cached routing must preserve membership through aborts and topology changes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn write_routing_cache_reuses_only_matching_committed_bodies() {
    for capacity in [0, 1, 1 << 20] {
        let backend = backend(TestConfig::default());
        let runtime = Runtime::new(
            backend.clone(),
            crate::support::manual_maintenance_config()
                .with_partition_cache_bytes(capacity)
                .expect("cache capacity"),
        )
        .expect("runtime");
        let index = runtime
            .create_index("cached-routing", config_1d())
            .await
            .expect("index");
        let manifest = read_manifest(&backend, index.logical_index_id()).await;
        let tree_id = seed_grown_tree(&backend, &manifest, 1).await;
        backend.push_fault(CommitFault::Abort).expect("fault");
        backend.reset_operation_counts();
        index
            .insert(record_1d(b"a", 0.5, 1))
            .await
            .expect("retry insert");
        let counts = backend.operation_counts();
        assert_eq!(
            counts.scan,
            if capacity <= 1 { 2 } else { 1 },
            "capacity={capacity}: {counts:?}"
        );
        assert_eq!(counts.batch_scan, 0, "capacity={capacity}: {counts:?}");

        backend.reset_operation_counts();
        index
            .insert(record_1d(b"b", 10.5, 1))
            .await
            .expect("warm insert");
        let counts = backend.operation_counts();
        assert_eq!(
            counts.scan,
            usize::from(capacity <= 1),
            "capacity={capacity}: {counts:?}"
        );
        assert_eq!(counts.batch_scan, 0, "capacity={capacity}: {counts:?}");
        assert_eq!(
            leaf_member_ids(&backend, &manifest, &tree_key(1), pk(2)).await,
            BTreeSet::from([Bytes::from_static(b"a")])
        );
        assert_eq!(
            leaf_member_ids(&backend, &manifest, &tree_key(1), pk(3)).await,
            BTreeSet::from([Bytes::from_static(b"b")])
        );

        // A committed new child changes the parent's body and its epoch.
        let key = tree_key(1);
        let id = manifest.logical_index_id();
        let pk = |value| PartitionKey::new(value).expect("partition");
        let mut update_entries = vec![
            (
                LogicalKey::Header {
                    index: id,
                    tree_id,
                    partition: pk(1),
                },
                PersistentValue::PartitionHeader(StoredHeader::from(
                    PartitionHeader::new(2, 3, 1, None, PartitionTransition::Ready)
                        .expect("header"),
                )),
            ),
            (
                LogicalKey::ChildDelta {
                    index: id,
                    tree_id,
                    partition: pk(1),
                    epoch: 1,
                },
                PersistentValue::ChildDelta(
                    ChildDelta::new(vec![pk(4)], Vec::new()).expect("child delta"),
                ),
            ),
            edge_entry(id, tree_id, pk(1), pk(4), 20.0),
        ];
        update_entries.extend(header_entry(id, tree_id, pk(4), 1, 0));
        seed_topology(&backend, &manifest, update_entries).await;
        sync_internal_digests(&backend, &manifest, &key, &[pk(1)]).await;
        backend.reset_operation_counts();
        index
            .insert(record_1d(b"c", 20.0, 1))
            .await
            .expect("new child insert");
        let counts = backend.operation_counts();
        assert_eq!(counts.scan, 1, "capacity={capacity}: {counts:?}");
        assert_eq!(counts.batch_scan, 0, "capacity={capacity}: {counts:?}");
        assert_eq!(
            leaf_member_ids(&backend, &manifest, &tree_key(1), pk(4)).await,
            BTreeSet::from([Bytes::from_static(b"c")])
        );
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coalesced_mutation_manifest_validation_fails_closed_before_prefetched_keys() {
    use ktann::storage::backend::WriteTxn;
    use ktann::storage::keys;
    use ktann::storage::values::{IndexLifecycle, IndexManifest, PersistentValue, ValueCodec};

    let shared = backend(TestConfig::default());
    let runtime =
        Runtime::new(shared.clone(), crate::support::manual_maintenance_config()).expect("runtime");
    let cfg = config_1d();
    let index = runtime
        .create_index("mut-manifest-first", cfg.clone())
        .await
        .expect("create index");
    index
        .insert(record_1d(b"existing", 1.0, 1))
        .await
        .expect("seed insert");

    // Corrupt both Record("existing") and root Header(1) while flipping
    // Manifest to Building: insert, upsert, and delete must all fail closed
    // with IndexBuilding before inspecting any prefetched key.
    let index_id = index.logical_index_id();
    let manifest = read_manifest(&shared, index_id).await;
    let tid = tree_id_of(&shared, &manifest, &tree_key(1)).await;
    {
        let mut raw = shared.begin_write().await.expect("begin write");
        raw.put(
            Bytes::from(keys::record_key(index_id, &Bytes::from_static(b"existing")).unwrap()),
            Bytes::from_static(b"corrupt-record"),
        )
        .await
        .expect("corrupt record");
        raw.put(
            Bytes::from(keys::header_key(index_id, tid, pk(1))),
            Bytes::from_static(b"corrupt-header"),
        )
        .await
        .expect("corrupt header");
        let building = IndexManifest::new(IndexLifecycle::Building, index_id, cfg, [0; 32])
            .expect("building manifest");
        let encoded = ValueCodec::bootstrap()
            .encode(&PersistentValue::IndexManifest(Box::new(building)))
            .expect("encode");
        raw.put(
            Bytes::from(keys::manifest_key(index_id)),
            Bytes::from(encoded),
        )
        .await
        .expect("put building");
        raw.commit().await.expect("commit");
    }

    assert_eq!(
        index
            .insert(record_1d(b"new-id", 2.0, 1))
            .await
            .expect_err("insert reports Building")
            .kind(),
        ErrorKind::IndexBuilding
    );
    assert_eq!(
        index
            .upsert(record_1d(b"existing", 2.0, 1))
            .await
            .expect_err("upsert reports Building")
            .kind(),
        ErrorKind::IndexBuilding
    );
    assert_eq!(
        index
            .delete(Bytes::from_static(b"existing"))
            .await
            .expect_err("delete reports Building")
            .kind(),
        ErrorKind::IndexBuilding
    );

    // Deleting Manifest fails closed as IndexNotFound across all mutation kinds.
    {
        let mut raw = shared.begin_write().await.expect("begin delete");
        raw.delete(Bytes::from(keys::manifest_key(index_id)))
            .await
            .expect("delete manifest");
        raw.commit().await.expect("commit");
    }
    assert_eq!(
        index
            .insert(record_1d(b"new-id", 2.0, 1))
            .await
            .expect_err("insert reports NotFound")
            .kind(),
        ErrorKind::IndexNotFound
    );
    assert_eq!(
        index
            .upsert(record_1d(b"existing", 2.0, 1))
            .await
            .expect_err("upsert reports NotFound")
            .kind(),
        ErrorKind::IndexNotFound
    );
    assert_eq!(
        index
            .delete(Bytes::from_static(b"existing"))
            .await
            .expect_err("delete reports NotFound")
            .kind(),
        ErrorKind::IndexNotFound
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warm_leaf_center_cache_eliminates_post_descent_rtt_and_respects_commit_and_disablement() {
    let shared = backend(TestConfig::default());
    let runtime =
        Runtime::new(shared.clone(), crate::support::manual_maintenance_config()).expect("runtime");
    let index = runtime
        .create_index("leaf-center-cache", config_1d())
        .await
        .expect("create index");

    // 1. First insert lazily creates tree 1 and installs its committed
    //    `LeafCenter` post-commit. The next insert and new-ID upsert into the
    //    same 1-level tree execute in 1 read RTT total (`batch_get == 1`).
    index
        .insert(record_1d(b"seed-1", 1.0, 1))
        .await
        .expect("seed insert");

    shared.reset_operation_counts();
    index
        .insert(record_1d(b"warm-ins", 2.0, 1))
        .await
        .expect("warm 1-level insert");
    let counts = shared.operation_counts();
    assert_eq!(counts.get, 0, "no standalone get: {counts:?}");
    assert_eq!(
        counts.batch_get, 1,
        "1-level warm insert needs only RTT 1 (Manifest+root+Record): {counts:?}"
    );

    shared.reset_operation_counts();
    let res = index
        .upsert(record_1d(b"warm-ups-new", 3.0, 1))
        .await
        .expect("warm 1-level new-ID upsert");
    assert_eq!(res, UpsertResult::Created);
    let counts = shared.operation_counts();
    assert_eq!(counts.get, 0, "no standalone get: {counts:?}");
    assert_eq!(
        counts.batch_get, 1,
        "1-level warm new-ID upsert needs only RTT 1: {counts:?}"
    );

    // 2. Aborted lazy tree creation must never leak an uncommitted `LeafCenter`
    //    into `PartitionCache`: fail a batch whose first item lazily creates
    //    tree 99 centered at +100.0 and whose second item fails `AlreadyExists`.
    let err = index
        .batch_mutate(vec![
            Mutation::Insert(record_1d(b"aborted-t99", 100.0, 99)),
            Mutation::Insert(record_1d(b"seed-1", 0.0, 1)),
        ])
        .await
        .expect_err("duplicate id aborts batch");
    assert_eq!(err.kind(), ErrorKind::RecordAlreadyExists);

    // Now create tree 99 centered at -100.0 and insert a second record; if the
    // aborted +100.0 center had leaked, the second record's RaBitQ code would
    // mismatch the persisted LeafCenter and fail `Index::verify`.
    index
        .insert(record_1d(b"real-t99-a", -100.0, 99))
        .await
        .expect("create tree 99 at -100");
    index
        .insert(record_1d(b"real-t99-b", -99.0, 99))
        .await
        .expect("second insert into tree 99");

    // 3. Warm 2-level tree: warm internal root + cached target LeafCenters
    //    drop warm insert and new-ID upsert to 2 read RTTs total (RTT 1
    //    Manifest+root+Record, RTT 2 target leaf Header+Counter, 0 warm RTT).
    let manifest = read_manifest(&shared, index.logical_index_id()).await;
    seed_grown_tree(&shared, &manifest, 2).await;
    // First insert warms the root InternalBody and target LeafCenter.
    index
        .insert(record_1d(b"t2-cold", 0.5, 2))
        .await
        .expect("warm tree 2");
    shared.reset_operation_counts();
    index
        .insert(record_1d(b"t2-warm-ins", 0.6, 2))
        .await
        .expect("warm 2-level insert");
    let counts = shared.operation_counts();
    assert_eq!(counts.get, 0, "{counts:?}");
    assert_eq!(
        counts.batch_get, 2,
        "2-level warm insert skips post-descent warm_combined RTT: {counts:?}"
    );
    shared.reset_operation_counts();
    let res = index
        .upsert(record_1d(b"t2-warm-ups-new", 0.7, 2))
        .await
        .expect("warm 2-level new-ID upsert");
    assert_eq!(res, UpsertResult::Created);
    let counts = shared.operation_counts();
    assert_eq!(counts.get, 0, "{counts:?}");
    assert_eq!(
        counts.batch_get, 2,
        "2-level warm new-ID upsert skips post-descent warm_combined RTT: {counts:?}"
    );

    // 4. `partition_cache_bytes == 0` disables `LeafCenter` caching so
    //    `warm_combined` still reads `LeafCenter` from KV (`batch_get == 2`
    //    once root hints is warm).
    let uncached_cfg = crate::support::manual_maintenance_config()
        .with_partition_cache_bytes(0)
        .expect("zero cache");
    let uncached_rt = Runtime::new(shared.clone(), uncached_cfg).expect("uncached runtime");
    let uncached_idx = uncached_rt
        .open_index("leaf-center-cache")
        .await
        .expect("open uncached");
    // Cold root hints resolves `TreeManifest` in RTT 1, root header in RTT 2,
    // and uncached `LeafCenter` in RTT 3.
    uncached_idx
        .insert(record_1d(b"uncached-warm-hint", 3.5, 1))
        .await
        .expect("warm root hint");
    shared.reset_operation_counts();
    uncached_idx
        .insert(record_1d(b"uncached-ins", 4.0, 1))
        .await
        .expect("uncached 1-level insert");
    let counts = shared.operation_counts();
    assert_eq!(counts.get, 0, "{counts:?}");
    assert_eq!(
        counts.batch_get, 2,
        "disabled cache must still fetch LeafCenter in warm_combined: {counts:?}"
    );

    for tenant in [1_i64, 99] {
        let report = index
            .verify_tree(&[Value::I64(tenant)], ktann::api::VerifyOptions::default())
            .await
            .expect("verify tree");
        assert!(
            report.issues.is_empty(),
            "verify issues on tree {tenant}: {report:?}"
        );
    }

    uncached_rt.shutdown().await.expect("shutdown uncached");
    runtime.shutdown().await.expect("shutdown");
}
