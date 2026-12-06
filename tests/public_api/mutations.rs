//! Foreground mutation routing and retry contract tests.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, GetOptions, Index, IndexConfig, LogicalIndexId,
    Metric, Mutation, MutationOutcome, OperationOptions, PartitionKey, PayloadProjection, Record,
    RuntimeConfig, UpsertResult, Value,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::{AdmissionBudget, Backend};
use ktann::storage::keys::{LogicalKey, TreeKey};
use ktann::storage::values::{
    ChildEntry, IndexLifecycle, IndexManifest, PartitionHeader, PartitionState, PartitionSynopsis,
    PartitionTransition, PersistentValue,
};
use ktann::storage::{ReadLogicalTxn, WriteLogicalTxn, tree_manifest};
use tokio_util::sync::CancellationToken;

use crate::support::builders::{pk, tree_key};
use crate::support::topology_probe::{header_of, leaf_member_ids, location_of};
use crate::support::{CommitFault, CommitOutcome, MemoryBackend, Rng, TestConfig, read_manifest};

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

fn record_with_payload(id: &[u8], x: f32, bucket: i64, payload: &[u8]) -> Record {
    record(id, x, bucket)
        .with_payload(Bytes::copy_from_slice(payload))
        .expect("valid payload")
}

async fn make_index(runtime: &Runtime<MemoryBackend>) -> Index<MemoryBackend> {
    runtime
        .create_index("index", config())
        .await
        .expect("create index")
}

async fn tree_exists(backend: &MemoryBackend, manifest: &IndexManifest, bucket: i64) -> bool {
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, manifest);
    tree_manifest::read_tree_manifest(&mut txn, &tree_key(bucket))
        .await
        .expect("read tree manifest")
        .is_some()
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
async fn insert_commits_the_record_and_its_membership() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    index
        .insert(record_with_payload(&rid(1), 3.0, 5, b"p1"))
        .await
        .expect("insert");

    let stored = index
        .get(rid(1), GetOptions::default().with_payload())
        .await
        .expect("get")
        .expect("record exists");
    assert_eq!(stored.vector(), &[3.0, 0.0]);
    assert_eq!(stored.fields(), &[Value::I64(5)]);
    assert_eq!(
        stored.payload(),
        &PayloadProjection::Present(Bytes::from_static(b"p1"))
    );

    // The first insert lazily installed the tree with one searchable root.
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let location = location_of(&backend, &manifest, &rid(1))
        .await
        .expect("location exists");
    assert_eq!(location.tree_key(), &tree_key(5));
    assert_eq!(location.leaf(), PartitionKey::new(1).expect("pk"));
    assert_eq!(
        leaf_member_ids(&backend, &manifest, &tree_key(5), pk(1)).await,
        BTreeSet::from([rid(1)])
    );
    let header = header_of(&backend, &manifest, &tree_key(5), pk(1))
        .await
        .unwrap();
    assert_eq!(header.entry_count(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upsert_creates_then_replaces_in_place() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    let created = index
        .upsert(record_with_payload(&rid(1), 1.0, 1, b"p1"))
        .await
        .expect("upsert create");
    assert_eq!(created, UpsertResult::Created);

    let replaced = index
        .upsert(record_with_payload(&rid(1), 2.0, 1, b"p2"))
        .await
        .expect("upsert replace");
    assert_eq!(replaced, UpsertResult::Replaced);

    let stored = index
        .get(rid(1), GetOptions::default().with_payload())
        .await
        .expect("get")
        .expect("record exists");
    assert_eq!(stored.vector(), &[2.0, 0.0]);
    assert_eq!(
        stored.payload(),
        &PayloadProjection::Present(Bytes::from_static(b"p2"))
    );

    // A same-tree replacement keeps the same leaf and the exact count.
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    assert_eq!(
        leaf_member_ids(&backend, &manifest, &tree_key(1), pk(1)).await,
        BTreeSet::from([rid(1)])
    );
    assert_eq!(
        header_of(&backend, &manifest, &tree_key(1), pk(1))
            .await
            .unwrap()
            .entry_count(),
        1
    );

    // A payload-less replacement deletes the old payload.
    let replaced = index
        .upsert(record(&rid(1), 3.0, 1))
        .await
        .expect("upsert without payload");
    assert_eq!(replaced, UpsertResult::Replaced);
    let stored = index
        .get(rid(1), GetOptions::default().with_payload())
        .await
        .expect("get")
        .expect("record exists");
    assert_eq!(stored.payload(), &PayloadProjection::Absent);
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
    assert_eq!(location.tree_key(), &tree_key(7));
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
async fn delete_is_idempotent_and_removes_membership() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    index
        .insert(record_with_payload(&rid(1), 1.0, 1, b"p1"))
        .await
        .expect("insert");
    assert!(index.delete(rid(1)).await.expect("delete"));
    assert_record_absent(&index, &rid(1)).await;
    assert!(!index.delete(rid(1)).await.expect("idempotent delete"));

    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    assert_eq!(location_of(&backend, &manifest, &rid(1)).await, None);
    assert_eq!(
        leaf_member_ids(&backend, &manifest, &tree_key(1), pk(1)).await,
        BTreeSet::new()
    );
    assert_eq!(
        header_of(&backend, &manifest, &tree_key(1), pk(1))
            .await
            .unwrap()
            .entry_count(),
        0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_mutate_commits_ordered_outcomes_atomically() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    index.insert(record(&rid(1), 1.0, 1)).await.expect("insert");
    index.insert(record(&rid(3), 1.0, 1)).await.expect("insert");
    let outcomes = index
        .batch_mutate(vec![
            Mutation::Insert(record(&rid(2), 2.0, 1)),
            Mutation::Upsert(record(&rid(1), 3.0, 2)),
            Mutation::Delete(rid(3)),
            Mutation::Delete(rid(9)),
        ])
        .await
        .expect("batch");
    assert_eq!(
        outcomes,
        vec![
            MutationOutcome::Inserted,
            MutationOutcome::Upserted { replaced: true },
            MutationOutcome::Deleted { existed: true },
            MutationOutcome::Deleted { existed: false },
        ]
    );

    let stored = index
        .get(rid(1), GetOptions::default())
        .await
        .expect("get 1")
        .expect("record 1 exists");
    assert_eq!(stored.vector(), &[3.0, 0.0]);
    assert_record_absent(&index, &rid(3)).await;
    let stored = index
        .get(rid(2), GetOptions::default())
        .await
        .expect("get 2")
        .expect("record 2 exists");
    assert_eq!(stored.vector(), &[2.0, 0.0]);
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
async fn a_retryable_abort_replays_the_whole_mutation() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    backend
        .push_fault(CommitFault::Abort)
        .expect("fault fits the plan");
    index.insert(record(&rid(1), 1.0, 1)).await.expect("insert");

    // The first attempt aborted and the whole mutation replayed and committed.
    let outcomes = commit_outcomes(&backend);
    assert_eq!(
        outcomes[outcomes.len() - 2..],
        [CommitOutcome::Aborted, CommitOutcome::Committed]
    );

    let stored = index
        .get(rid(1), GetOptions::default())
        .await
        .expect("get")
        .expect("record exists");
    assert_eq!(stored.vector(), &[1.0, 0.0]);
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
async fn an_unknown_commit_outcome_is_returned_without_retry() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    // Unknown-applied: the mutation lands but the caller learns nothing.
    backend
        .set_fault_plan(vec![CommitFault::UnknownApplied])
        .expect("fault plan");
    let error = index
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect_err("unknown outcome");
    assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
    assert!(
        index
            .get(rid(1), GetOptions::default())
            .await
            .expect("get")
            .is_some(),
        "the applied mutation is committed even though its outcome is unknown"
    );

    // Unknown-not-applied: nothing lands, and the operation is not retried.
    backend
        .set_fault_plan(vec![CommitFault::UnknownNotApplied])
        .expect("fault plan");
    let history_before = backend.history().len();
    let error = index
        .insert(record(&rid(2), 2.0, 1))
        .await
        .expect_err("unknown outcome");
    assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
    assert_record_absent(&index, &rid(2)).await;
    assert_eq!(
        backend.history().len(),
        history_before + 1,
        "an unknown outcome never enters the retry loop"
    );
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
        .insert_with_control(
            record(&rid(1), 1.0, 1),
            OperationOptions::default().with_cancellation(cancellation),
        )
        .await
        .expect_err("cancelled before admission");
    assert_eq!(error.kind(), ErrorKind::Cancelled);

    let error = index
        .insert_with_control(
            record(&rid(1), 1.0, 1),
            OperationOptions::default().with_deadline(Instant::now()),
        )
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
async fn a_dropping_or_dropped_index_fails_closed() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let dropping = make_index(&runtime).await;

    // Flip the persisted Manifest to Dropping underneath the open handle.
    let manifest = read_manifest(&backend, dropping.logical_index_id()).await;
    {
        let raw = backend.begin_write().await.expect("begin write");
        let limits = backend.hard_limits();
        let budget = backend.admission_budget();
        let mut txn = WriteLogicalTxn::bootstrap(raw, limits, budget);
        txn.put(
            LogicalKey::Manifest(manifest.logical_index_id()),
            PersistentValue::IndexManifest(Box::new(
                manifest.with_lifecycle(IndexLifecycle::Dropping),
            )),
        )
        .await
        .expect("put dropping manifest");
        txn.commit().await.expect("commit dropping manifest");
    }
    let error = dropping
        .insert(record(&rid(1), 1.0, 1))
        .await
        .expect_err("dropping index");
    assert_eq!(error.kind(), ErrorKind::IndexDropping);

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
            max_mutations: 3,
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

/// Runs a seeded model history over insert, upsert, and delete with injected
/// abort faults, asserting exact membership after every committed operation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn seeded_model_history_with_abort_faults_preserves_membership() {
    let backend = backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = make_index(&runtime).await;

    // A deterministic fault plan: at most two consecutive definite aborts, so
    // every operation commits within the default attempt bound.
    let mut fault_rng = Rng(0x9e37_90ab_cdef_1235);
    let mut plan = Vec::new();
    let mut consecutive = 0_u32;
    while plan.len() < 512 {
        if consecutive < 2 && fault_rng.below(4) == 0 {
            plan.push(CommitFault::Abort);
            consecutive += 1;
        } else {
            plan.push(CommitFault::Normal);
            consecutive = 0;
        }
    }
    backend.set_fault_plan(plan).expect("fault plan");

    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    let mut model: HashMap<Bytes, (f32, i64)> = HashMap::new();
    for _ in 0..150 {
        let id = rid(rng.below(24) as u8);
        match rng.below(3) {
            0 => {
                let x = rng.below(100) as f32;
                let bucket = rng.below(3) as i64;
                match index.insert(record(&id, x, bucket)).await {
                    Ok(()) => assert!(
                        model.insert(id.clone(), (x, bucket)).is_none(),
                        "a committed insert means the model had no record"
                    ),
                    Err(error) if error.kind() == ErrorKind::RecordAlreadyExists => {
                        assert!(model.contains_key(&id));
                    }
                    Err(error) => panic!("unexpected insert error: {error:?}"),
                }
            }
            1 => {
                let x = rng.below(100) as f32;
                let bucket = rng.below(3) as i64;
                let expected = model.contains_key(&id);
                let result = index.upsert(record(&id, x, bucket)).await.expect("upsert");
                assert_eq!(result == UpsertResult::Replaced, expected);
                model.insert(id.clone(), (x, bucket));
            }
            _ => {
                let existed = index.delete(id.clone()).await.expect("delete");
                assert_eq!(existed, model.remove(&id).is_some());
            }
        }

        // Read-your-writes: the touched Record ID reflects the model.
        let stored = index
            .get(id.clone(), GetOptions::default())
            .await
            .expect("get");
        match (stored, model.get(&id)) {
            (None, None) => {}
            (Some(stored), Some((x, bucket))) => {
                assert_eq!(stored.vector(), &[*x, 0.0]);
                assert_eq!(stored.fields(), &[Value::I64(*bucket)]);
            }
            (stored, expected) => panic!("model mismatch: {stored:?} against {expected:?}"),
        }
    }

    // Final consistency pass: every modeled record reads back and each tree's
    // scanned Leaf Entry membership and exact Header count match the model.
    for value in 0..24_u8 {
        let stored = index
            .get(rid(value), GetOptions::default())
            .await
            .expect("get");
        match (stored, model.get(&rid(value))) {
            (None, None) => {}
            (Some(stored), Some((x, bucket))) => {
                assert_eq!(stored.vector(), &[*x, 0.0]);
                assert_eq!(stored.fields(), &[Value::I64(*bucket)]);
            }
            (stored, expected) => panic!("final mismatch: {stored:?} against {expected:?}"),
        }
    }
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    for bucket in 0..3_i64 {
        let expected: BTreeSet<Bytes> = model
            .iter()
            .filter(|(_, (_, b))| *b == bucket)
            .map(|(id, _)| id.clone())
            .collect();
        if expected.is_empty() && !tree_exists(&backend, &manifest, bucket).await {
            // A tree is installed lazily; an untouched bucket may have none.
            continue;
        }
        assert_eq!(
            leaf_member_ids(&backend, &manifest, &tree_key(bucket), pk(1)).await,
            expected
        );
        assert_eq!(
            header_of(&backend, &manifest, &tree_key(bucket), pk(1))
                .await
                .unwrap()
                .entry_count() as usize,
            expected.len()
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
    tree_key: &TreeKey,
    partition: PartitionKey,
    level: u32,
    count: u32,
) -> (LogicalKey, PersistentValue) {
    (
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
        PersistentValue::PartitionHeader(
            PartitionHeader::new(level, count, 0, PartitionState::Ready).expect("header"),
        ),
    )
}

/// One partition's ready State seed entry.
fn state_entry(
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> (LogicalKey, PersistentValue) {
    (
        LogicalKey::State {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
        PersistentValue::PartitionState(PartitionTransition::Ready {
            started_at_unix_millis: 0,
        }),
    )
}

/// One partition's empty Synopsis seed entry.
fn synopsis_entry(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> (LogicalKey, PersistentValue) {
    (
        LogicalKey::Synopsis {
            index: manifest.logical_index_id(),
            tree_key: tree_key.clone(),
            partition,
        },
        PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
    )
}

/// One Child Entry seed edge from `parent` to `child`.
fn edge_entry(
    index: LogicalIndexId,
    tree_key: &TreeKey,
    parent: PartitionKey,
    child: PartitionKey,
    centroid: f32,
) -> (LogicalKey, PersistentValue) {
    (
        LogicalKey::ChildEntry {
            index,
            tree_key: tree_key.clone(),
            partition: parent,
            child,
        },
        PersistentValue::ChildEntry(ChildEntry::new(child, vec![centroid])),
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
        txn.put(key, value).await.expect("seed topology");
    }
    txn.commit().await.expect("commit topology");
}

/// Seeds the grown root shape for `bucket`: root PK 1 at level 2 with leaf
/// children PK 2 (centroid 0.0) and PK 3 (centroid 10.0), each with its Header
/// and empty Synopsis installed.
async fn seed_grown_tree(backend: &MemoryBackend, manifest: &IndexManifest, bucket: i64) {
    let key = tree_key(bucket);
    let index = manifest.logical_index_id();
    let pk = |value: u64| PartitionKey::new(value).expect("valid partition key");
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    tree_manifest::create_tree(&mut txn, &key, 0)
        .await
        .expect("create tree");
    for (key, value) in [
        header_entry(index, &key, pk(1), 2, 2),
        header_entry(index, &key, pk(2), 1, 0),
        header_entry(index, &key, pk(3), 1, 0),
        state_entry(index, &key, pk(2)),
        state_entry(index, &key, pk(3)),
        edge_entry(index, &key, pk(1), pk(2), 0.0),
        edge_entry(index, &key, pk(1), pk(3), 10.0),
    ] {
        txn.put(key, value).await.expect("seed topology");
    }
    if manifest.has_synopsis() {
        for partition in [pk(2), pk(3)] {
            let (k, v) = synopsis_entry(manifest, &key, partition);
            txn.put(k, v).await.expect("seed synopsis");
        }
    }
    txn.commit().await.expect("commit topology");
}

/// Extends the seeded two-level tree to three levels by turning its two leaf
/// children into internal partitions and adding four empty leaf children.
async fn deepen_tree(backend: &MemoryBackend, manifest: &IndexManifest, bucket: i64) {
    let key = tree_key(bucket);
    let index = manifest.logical_index_id();
    let pk = |value: u64| PartitionKey::new(value).expect("valid partition key");
    let mut entries = vec![
        header_entry(index, &key, pk(1), 3, 2),
        header_entry(index, &key, pk(2), 2, 2),
        header_entry(index, &key, pk(3), 2, 2),
        header_entry(index, &key, pk(4), 1, 0),
        header_entry(index, &key, pk(5), 1, 0),
        header_entry(index, &key, pk(6), 1, 0),
        header_entry(index, &key, pk(7), 1, 0),
        state_entry(index, &key, pk(4)),
        state_entry(index, &key, pk(5)),
        state_entry(index, &key, pk(6)),
        state_entry(index, &key, pk(7)),
        edge_entry(index, &key, pk(2), pk(4), 0.0),
        edge_entry(index, &key, pk(2), pk(5), 1.0),
        edge_entry(index, &key, pk(3), pk(6), 10.0),
        edge_entry(index, &key, pk(3), pk(7), 11.0),
    ];
    if manifest.has_synopsis() {
        for partition in [pk(4), pk(5), pk(6), pk(7)] {
            entries.push(synopsis_entry(manifest, &key, partition));
        }
    }
    seed_topology(backend, manifest, entries).await;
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
    let index = manifest.logical_index_id();
    let pk = |value: u64| PartitionKey::new(value).expect("valid partition key");
    let mut entries = vec![
        header_entry(index, &key, pk(1), 3, 2),
        header_entry(index, &key, pk(2), 2, BODY_CHILDREN as u32),
        header_entry(index, &key, pk(3), 2, BODY_CHILDREN as u32),
        edge_entry(index, &key, pk(1), pk(2), 0.0),
        edge_entry(index, &key, pk(1), pk(3), 1_000.0),
    ];
    for i in 0..BODY_CHILDREN {
        entries.push(edge_entry(index, &key, pk(2), pk(1_000 + i), i as f32));
        entries.push(edge_entry(
            index,
            &key,
            pk(3),
            pk(2_000 + i),
            1_000.0 + i as f32,
        ));
    }
    // The inserted records can only select the nearest leaves at either end;
    // those need the full write-accepting seed.
    for i in 0..=8_u64 {
        for leaf in [pk(1_000 + i), pk(2_000 + i)] {
            entries.push(header_entry(index, &key, leaf, 1, 0));
            entries.push(state_entry(index, &key, leaf));
            if manifest.has_synopsis() {
                entries.push(synopsis_entry(manifest, &key, leaf));
            }
        }
    }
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
    // One grouped descent for the whole batch: one combined read for the
    // Tree Manifest and root Header, one batched Header read for both Ready
    // leaves (skipping State reads under ADR 0019), and one standalone Child
    // Entry scan for the single root body, independent of the batch size.
    assert_eq!(counts.get, 0, "plain reads: {counts:?}");
    assert_eq!(counts.batch_get, 2, "batched authority reads: {counts:?}");
    assert_eq!(counts.scan, 1, "single-body root scan: {counts:?}");
    assert_eq!(counts.batch_scan, 0, "batched scan rounds: {counts:?}");
    // The whole attempt lands in one backend write call: every record-group
    // write plus one Header and one changed Synopsis per touched leaf join
    // the single deferred apply.
    assert_eq!(counts.insert, 0, "unique inserts: {counts:?}");
    assert_eq!(counts.batch_mutate, 1, "one write call: {counts:?}");
    // The Manifest validation is the only update-protected point read: every
    // membership read rides a batch — the leaf Headers and incoming edges
    // through the route validation, the record-group checks and leaf
    // Synopses through the prefetch — and is re-read from the
    // transaction-local cache.
    assert_eq!(
        counts.get_for_update, 1,
        "point reads independent of N: {counts:?}"
    );
    // One batched update-protected read validates the routed leaves' Headers
    // and incoming edges, and one prefetches every record's Record, Location,
    // Leaf Entry, and target Synopsis keys.
    assert_eq!(
        counts.batch_get_for_update, 2,
        "batched update reads: {counts:?}"
    );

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
    // The route reads the root, both level-two candidates, and all level-one
    // candidates as three authority waves.
    assert_eq!(counts.batch_get, 3, "authority waves: {counts:?}");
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
    let backend = backend(TestConfig::default());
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

    // One batched update-protected read decides insert versus replace for the
    // whole batch, a second warms every item's membership read set, and a
    // third validates every distinct routed leaf; the membership operations
    // re-read from the transaction-local cache.
    let counts = backend.operation_counts();
    assert_eq!(counts.batch_get_for_update, 3, "batched reads: {counts:?}");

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
    // One prefetch batch warms every Record/Location pair and a second warms
    // the Leaf Entries and leaf Headers of the records that exist (the absent
    // Record ID contributes no leaf key); the per-item delete checks are then
    // cache hits.
    assert_eq!(counts.batch_get_for_update, 2, "batched reads: {counts:?}");
    // The Manifest validation is the only remaining point read.
    assert_eq!(counts.get_for_update, 1, "point reads: {counts:?}");
    for i in 0..N as u8 {
        assert_record_absent(&index, &rid(i)).await;
    }
}

/// Upsert and delete decode failures retain the original batch position.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_membership_corruption_keeps_input_position_and_rolls_back() {
    use ktann::storage::backend::WriteTxn;
    use ktann::storage::keys;

    for (delete, corrupt_location) in [(false, false), (false, true), (true, false), (true, true)] {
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
        let key = if corrupt_location {
            keys::location_key(index.logical_index_id(), &rid(2))
        } else {
            keys::record_key(index.logical_index_id(), &rid(2))
        }
        .expect("key");
        let mut raw = backend.begin_write().await.expect("transaction");
        raw.put(Bytes::from(key), Bytes::from_static(b"malformed"))
            .await
            .expect("corrupt value");
        raw.commit().await.expect("commit corruption");

        let error = index
            .batch_mutate(vec![
                Mutation::Insert(record(&rid(3), 3.0, 1)),
                if delete {
                    Mutation::Delete(rid(1))
                } else {
                    Mutation::Upsert(record(&rid(1), 4.0, 1))
                },
                if delete {
                    Mutation::Delete(rid(2))
                } else {
                    Mutation::Upsert(record(&rid(2), 5.0, 1))
                },
            ])
            .await
            .expect_err("batch must fail closed");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        assert_eq!(error.position(), Some(2));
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
        let backend = backend(TestConfig::default());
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
        seed_grown_tree(&backend, &manifest, 1).await;
        deepen_tree(&backend, &manifest, 1).await;

        // Root -> source 2 and targets 3/8. Source 2 still owns leaves
        // 4/5, target 3 owns leaves 6/7, and target 8 is empty. Every
        // incoming path must see the union of those three bodies.
        let key = tree_key(1);
        let id = manifest.logical_index_id();
        let pk = |value| PartitionKey::new(value).expect("partition");
        let mut entries = vec![
            header_entry(id, &key, pk(1), 3, 3),
            edge_entry(id, &key, pk(1), pk(8), 20.0),
        ];
        for (partition, count, transition) in [
            (
                pk(2),
                body_entries,
                PartitionTransition::DrainingSplit {
                    left: pk(3),
                    right: pk(8),
                    started_at_unix_millis: 0,
                },
            ),
            (
                pk(3),
                body_entries,
                PartitionTransition::ReceivingSplit {
                    source: pk(2),
                    started_at_unix_millis: 0,
                },
            ),
            (
                pk(8),
                0,
                PartitionTransition::ReceivingSplit {
                    source: pk(2),
                    started_at_unix_millis: 0,
                },
            ),
        ] {
            entries.push((
                LogicalKey::Header {
                    index: id,
                    tree_key: key.clone(),
                    partition,
                },
                PersistentValue::PartitionHeader(
                    PartitionHeader::new(2, count, 0, transition.state()).expect("header"),
                ),
            ));
            entries.push((
                LogicalKey::State {
                    index: id,
                    tree_key: key.clone(),
                    partition,
                },
                PersistentValue::PartitionState(transition),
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
                entries.extend([
                    edge_entry(id, &key, parent, child, 1_000.0 + offset as f32),
                    header_entry(id, &key, child, 1, 0),
                    state_entry(id, &key, child),
                ]);
                if manifest.has_synopsis() {
                    entries.push(synopsis_entry(&manifest, &key, child));
                }
            }
        }
        for chunk in entries.chunks(128) {
            seed_topology(&backend, &manifest, chunk.iter().cloned()).await;
        }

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
        seed_grown_tree(&backend, &manifest, 1).await;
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
                    tree_key: key.clone(),
                    partition: pk(1),
                },
                PersistentValue::PartitionHeader(
                    PartitionHeader::new(2, 3, 1, PartitionState::Ready).expect("header"),
                ),
            ),
            header_entry(id, &key, pk(4), 1, 0),
            state_entry(id, &key, pk(4)),
            edge_entry(id, &key, pk(1), pk(4), 20.0),
        ];
        if manifest.has_synopsis() {
            update_entries.push(synopsis_entry(&manifest, &key, pk(4)));
        }
        seed_topology(&backend, &manifest, update_entries).await;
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
