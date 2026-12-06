//! Public bounded search operation contract tests.
//!
//! Every test drives the public `Index::search` API against the deterministic
//! in-memory backend. Hits are compared with a brute-force exact-distance
//! oracle; budget usage and exhaustion flags are asserted
//! per dimension. Intermediate topology states are hand-installed through the
//! public storage API to isolate search behavior from maintenance scheduling.

use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use ktann::api::{
    CompareOp, DataType, ErrorKind, FieldId, FieldSchema, Index, IndexConfig, Metric,
    OperationOptions, Predicate, Record, SearchOptions, SearchOutcome, SearchRequest, Value,
    VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::values::{
    DrainHeader, IndexLifecycle, PartitionHeader, PartitionState, PartitionSynopsis,
    PartitionTransition, PersistentValue, RecordLocation,
};
use ktann::storage::{LogicalRange, ReadLogicalTxn, WriteLogicalTxn};
use tokio_util::sync::CancellationToken;

use crate::support::{MemoryBackend, TestConfig};

fn shared_backend(config: TestConfig) -> MemoryBackend {
    MemoryBackend::with_test_config(config)
}

/// A one-dimensional L2 index: rotation is the identity at dimension 1, so the
/// brute-force oracle needs no numeric setup. `bucket` is the Tree Key field;
/// `score` is a nullable non-key field for predicate coverage.
fn config() -> IndexConfig {
    IndexConfig::new(1, Metric::L2)
        .expect("valid config")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("valid field"),
            FieldSchema::new("score", DataType::I64)
                .expect("valid field")
                .nullable(),
        ])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields")
}

fn make_runtime(backend: MemoryBackend) -> Runtime<MemoryBackend> {
    // Search fixtures pin exact intermediate topology states; background
    // maintenance workers would advance them concurrently.
    Runtime::new(backend, crate::support::manual_maintenance_config()).expect("runtime is valid")
}

fn pk(value: u64) -> ktann::api::PartitionKey {
    ktann::api::PartitionKey::new(value).expect("test Partition Key is nonzero")
}

fn tree_key(bucket: i64) -> TreeKey {
    TreeKey::encode(&[DataType::I64], &[Value::I64(bucket)]).expect("valid tree key")
}

/// One fixture record: Record ID, stored component, Tree Key field, and the
/// nullable non-key field.
type Row = (Vec<u8>, f32, i64, Option<i64>);

fn record(row: &Row) -> Record {
    let (id, x, bucket, score) = row;
    Record::new(
        Bytes::copy_from_slice(id),
        Arc::from([*x]),
        vec![
            Value::I64(*bucket),
            score.map(Value::I64).unwrap_or(Value::Null),
        ],
    )
    .expect("valid record")
}

async fn insert_all(index: &Index<MemoryBackend>, rows: &[Row]) {
    for row in rows {
        index.insert(record(row)).await.expect("insert record");
    }
}

/// Builds a default backend/runtime/index triple; insert `rows` afterwards.
async fn setup() -> (MemoryBackend, Runtime<MemoryBackend>, Index<MemoryBackend>) {
    let backend = shared_backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("index", config())
        .await
        .expect("create index");
    (backend, runtime, index)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn empty_in_rejects_unknown_fields_before_compilation() {
    let runtime = make_runtime(shared_backend(TestConfig::default()));
    for fields in [
        vec![],
        vec![FieldSchema::new("score", DataType::I64).unwrap()],
    ] {
        let field = FieldId(u16::try_from(fields.len()).unwrap());
        let index = runtime
            .create_index(
                &format!("schema-{}", fields.len()),
                IndexConfig::new(1, Metric::L2)
                    .unwrap()
                    .with_fields(fields)
                    .unwrap(),
            )
            .await
            .unwrap();
        let invalid = Predicate::In {
            field,
            values: vec![],
        };
        for predicate in [
            invalid.clone(),
            Predicate::Not(Box::new(Predicate::Or(vec![Predicate::And(vec![invalid])]))),
        ] {
            let error = index
                .search(
                    SearchRequest::new(vec![1.0], 1)
                        .unwrap()
                        .with_predicate(predicate),
                )
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        }
    }
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn empty_in_on_valid_field_matches_no_records() {
    let (_, runtime, index) = setup().await;
    insert_all(
        &index,
        &[
            (b"value".to_vec(), 1.0, 0, Some(1)),
            (b"null".to_vec(), 2.0, 0, None),
        ],
    )
    .await;
    let outcome = index
        .search(
            SearchRequest::new(vec![1.0], 2)
                .unwrap()
                .with_predicate(Predicate::In {
                    field: FieldId(1),
                    values: vec![],
                }),
        )
        .await
        .unwrap();
    assert!(outcome.hits.is_empty());
    runtime.shutdown().await.unwrap();
}

/// The exact oracle: squared L2 accumulated in f64, ordered by `(distance,
/// Record ID)`, truncated to `k`, with the public Euclidean distance exposed.
fn brute_force(
    rows: &[Row],
    query: f32,
    k: usize,
    keep: impl Fn(&Row) -> bool,
) -> Vec<(Bytes, f64)> {
    let mut scored: Vec<(Bytes, f64)> = rows
        .iter()
        .filter(|row| keep(row))
        .map(|(id, x, _, _)| {
            let difference = f64::from(query) - f64::from(*x);
            (Bytes::copy_from_slice(id), difference * difference)
        })
        .collect();
    scored.sort_by(|left, right| {
        left.1
            .total_cmp(&right.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    scored.truncate(k);
    scored
        .into_iter()
        .map(|(id, squared)| (id, squared.sqrt()))
        .collect()
}

fn hit_parts(outcome: &SearchOutcome) -> Vec<(Bytes, f64)> {
    outcome
        .hits
        .iter()
        .map(|hit| (hit.id().clone(), hit.distance()))
        .collect()
}

fn assert_no_budget_exhaustion(outcome: &SearchOutcome) {
    assert!(
        !outcome.exhausted.scanned_tree_keys && !outcome.exhausted.visited_partitions,
        "no budget dimension is exhausted: {:?}",
        outcome.exhausted
    );
}

fn search_request(k: usize) -> SearchRequest {
    SearchRequest::new([0.0_f32], k).expect("valid request")
}

/// Four trees with two records each, ordered so the global top four are the
/// nearest record of every tree in bucket order.
fn fanout_rows() -> Vec<Row> {
    vec![
        (b"a0".to_vec(), 0.5, 0, Some(5)),
        (b"a1".to_vec(), 5.0, 0, Some(10)),
        (b"b0".to_vec(), 1.5, 1, Some(5)),
        (b"b1".to_vec(), 6.0, 1, Some(20)),
        (b"c0".to_vec(), 2.5, 2, Some(5)),
        (b"c1".to_vec(), 7.0, 2, None),
        (b"d0".to_vec(), 3.5, 3, Some(5)),
        (b"d1".to_vec(), 8.0, 3, None),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_empty_index_returns_an_empty_outcome() {
    let (_backend, runtime, index) = setup().await;

    let outcome = index.search(search_request(4)).await.expect("search");
    assert!(outcome.hits.is_empty());
    assert_eq!(outcome.usage.scanned_tree_keys, 0);
    assert_eq!(outcome.usage.visited_partitions, 0);
    assert_eq!(outcome.usage.visited_leaf_entries, 0);
    assert_eq!(outcome.usage.exact_rerank_candidates, 0);
    assert_no_budget_exhaustion(&outcome);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn search_matches_brute_force_and_reports_exact_usage() {
    let (_backend, runtime, index) = setup().await;
    let rows: Vec<Row> = (0..20_u8)
        .map(|i| {
            (
                format!("r{i:02}").into_bytes(),
                f32::from(i) + 0.5,
                1,
                Some(i64::from(i)),
            )
        })
        .collect();
    insert_all(&index, &rows).await;

    let outcome = index.search(search_request(5)).await.expect("search");
    assert_eq!(hit_parts(&outcome), brute_force(&rows, 0.0, 5, |_| true));
    assert_eq!(outcome.usage.scanned_tree_keys, 1);
    assert_eq!(outcome.usage.visited_partitions, 1);
    assert_eq!(outcome.usage.visited_leaf_entries, 20);
    assert!(outcome.usage.exact_rerank_candidates >= 5);
    assert_no_budget_exhaustion(&outcome);

    // A warm-cache rerun over an unchanged snapshot is bit-identical.
    let rerun = index.search(search_request(5)).await.expect("search");
    assert_eq!(hit_parts(&rerun), hit_parts(&outcome));
    assert_eq!(rerun.usage, outcome.usage);
    assert_eq!(rerun.exhausted, outcome.exhausted);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn packed_search_preserves_results_and_budgets_across_cache_modes() {
    let vectors: [[f32; 9]; 4] = [
        [1.0, -2.0, 3.0, 0.0, 0.5, -0.5, 4.0, -4.0, 2.0],
        [1.0, -2.0, 3.0, 0.0, 0.5, -0.5, 4.0, -4.0, 2.0],
        [-3.0, 4.0, 2.0, -1.0, 0.25, 1.0, -2.0, 3.0, 1.0],
        [2.0, 1.0, -4.0, 3.0, -0.25, 2.0, 1.0, -1.0, 4.0],
    ];
    let hit_bits = |outcome: &SearchOutcome| {
        outcome
            .hits
            .iter()
            .map(|hit| (hit.id().clone(), hit.distance().to_bits()))
            .collect::<Vec<_>>()
    };
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let backend = shared_backend(TestConfig::default());
        let setup_runtime = make_runtime(backend.clone());
        let index = setup_runtime
            .create_index(
                "cache-parity",
                IndexConfig::new(9, metric).expect("valid config"),
            )
            .await
            .expect("create index");
        for (id, vector) in [b"a", b"b", b"c", b"d"].into_iter().zip(vectors) {
            let record = Record::new(Bytes::from_static(id), Arc::from(vector), vec![])
                .expect("valid record");
            index.insert(record).await.expect("insert record");
        }
        setup_runtime
            .shutdown()
            .await
            .expect("shutdown setup runtime");

        // Reopen the same persistent index with a fresh cache in each mode.
        // The first uncached result is the control for this metric; duplicate
        // vectors exercise ties across the full leaf.
        let mut control: Option<SearchOutcome> = None;
        for capacity in [0, 1, 1 << 20] {
            let runtime_config = crate::support::manual_maintenance_config()
                .with_partition_cache_bytes(capacity)
                .expect("valid cache capacity");
            let runtime = Runtime::new(backend.clone(), runtime_config).expect("valid runtime");
            let index = runtime
                .open_index("cache-parity")
                .await
                .expect("open index");
            let mut scans = [0; 2];
            for scan_count in &mut scans {
                let options = SearchOptions::default();
                let request = SearchRequest::new(vectors[0], 2)
                    .expect("valid query")
                    .with_options(options);
                backend.reset_operation_counts();
                let outcome = index.search(request).await.expect("search");
                *scan_count = backend.operation_counts().scan;
                assert_eq!(outcome.hits.len(), 2);
                assert_eq!(outcome.usage.visited_partitions, 1);
                assert_eq!(outcome.usage.visited_leaf_entries, 4);
                if let Some(expected) = &control {
                    assert_eq!(hit_bits(&outcome), hit_bits(expected));
                    assert_eq!(outcome.usage, expected.usage);
                    assert_eq!(outcome.exhausted, expected.exhausted);
                } else {
                    control = Some(outcome);
                }
            }
            // Zero-Tree-Key startup batches Manifest + root Header
            // without a directory scan, so the cold search scans only the one
            // leaf body. A retained body removes that body scan on the rerun;
            // disabled and oversized caches must read it again.
            assert_eq!(scans[0], 1);
            assert_eq!(scans[1], scans[0] - usize::from(capacity > 1));
            runtime.shutdown().await.expect("shutdown");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tree_fanout_merges_one_deterministic_order() {
    let (_backend, runtime, index) = setup().await;
    let rows = fanout_rows();
    insert_all(&index, &rows).await;

    let outcome = index.search(search_request(4)).await.expect("search");
    assert_eq!(hit_parts(&outcome), brute_force(&rows, 0.0, 4, |_| true));
    assert_eq!(outcome.usage.scanned_tree_keys, 4);
    assert_eq!(outcome.usage.visited_partitions, 4);
    assert_eq!(outcome.usage.visited_leaf_entries, 8);
    assert_no_budget_exhaustion(&outcome);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tree_key_predicate_scans_only_the_planned_range() {
    let (_backend, runtime, index) = setup().await;
    let rows = fanout_rows();
    insert_all(&index, &rows).await;

    let request = search_request(4).with_predicate(Predicate::Compare {
        field: FieldId(0),
        op: CompareOp::Eq,
        value: Value::I64(2),
    });
    let outcome = index.search(request).await.expect("search");
    assert_eq!(
        hit_parts(&outcome),
        brute_force(&rows, 0.0, 4, |row| row.2 == 2)
    );
    // Only the equality-narrowed tree leaves the directory: one decoded key,
    // one visited partition, and the tree's two entries.
    assert_eq!(outcome.usage.scanned_tree_keys, 1);
    assert_eq!(outcome.usage.visited_partitions, 1);
    assert_eq!(outcome.usage.visited_leaf_entries, 2);
    assert_no_budget_exhaustion(&outcome);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_key_predicates_filter_exactly_and_null_never_matches() {
    let (_backend, runtime, index) = setup().await;
    let rows = fanout_rows();
    insert_all(&index, &rows).await;

    let request = search_request(4).with_predicate(Predicate::Compare {
        field: FieldId(1),
        op: CompareOp::Eq,
        value: Value::I64(5),
    });
    let outcome = index.search(request).await.expect("search");
    assert_eq!(
        hit_parts(&outcome),
        brute_force(&rows, 0.0, 4, |row| row.3 == Some(5))
    );
    assert_no_budget_exhaustion(&outcome);

    // SQL UNKNOWN never qualifies: only IsNull returns the NULL-score rows.
    let request = search_request(4).with_predicate(Predicate::IsNull(FieldId(1)));
    let outcome = index.search(request).await.expect("search");
    assert_eq!(
        hit_parts(&outcome),
        brute_force(&rows, 0.0, 4, |row| row.3.is_none())
    );
    assert_no_budget_exhaustion(&outcome);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_predicate_matching_no_tree_key_yields_an_empty_outcome() {
    let (_backend, runtime, index) = setup().await;
    let rows = fanout_rows();
    insert_all(&index, &rows).await;

    // The empty IN is FALSE, so planning proves no Tree Key can match.
    let request = search_request(4).with_predicate(Predicate::In {
        field: FieldId(0),
        values: Vec::new(),
    });
    let outcome = index.search(request).await.expect("search");
    assert!(outcome.hits.is_empty());
    assert_eq!(outcome.usage.scanned_tree_keys, 0);
    assert_eq!(outcome.usage.visited_partitions, 0);
    assert_no_budget_exhaustion(&outcome);

    // A point predicate with no stored tree scans its range without a hit.
    let request = search_request(4).with_predicate(Predicate::Compare {
        field: FieldId(0),
        op: CompareOp::Eq,
        value: Value::I64(99),
    });
    let outcome = index.search(request).await.expect("search");
    assert!(outcome.hits.is_empty());
    assert_eq!(outcome.usage.scanned_tree_keys, 0);
    assert_no_budget_exhaustion(&outcome);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_budget_dimension_reports_exactly_its_own_exhaustion() {
    let rows = fanout_rows();

    // Scanned Tree Keys: only the first two trees in canonical order are
    // materialized, so hits come from buckets 0 and 1 alone.
    let (_backend, runtime, index) = setup().await;
    insert_all(&index, &rows).await;
    let options = SearchOptions::default()
        .with_scanned_tree_keys(2)
        .expect("valid override");
    let outcome = index
        .search(search_request(4).with_options(options))
        .await
        .expect("search");
    assert_eq!(outcome.usage.scanned_tree_keys, 2);
    assert!(outcome.exhausted.scanned_tree_keys);
    assert!(!outcome.exhausted.visited_partitions);
    assert_eq!(
        hit_parts(&outcome),
        brute_force(&rows, 0.0, 4, |row| row.2 <= 1)
    );
    runtime.shutdown().await.expect("shutdown");

    // Visited partitions: roots tie at distance zero, so enumeration order
    // decides which two trees advance.
    let (_backend, runtime, index) = setup().await;
    insert_all(&index, &rows).await;
    let options = SearchOptions::default()
        .with_visited_partitions(2)
        .expect("valid override");
    let outcome = index
        .search(search_request(4).with_options(options))
        .await
        .expect("search");
    assert_eq!(outcome.usage.visited_partitions, 2);
    assert!(!outcome.exhausted.scanned_tree_keys);
    assert!(outcome.exhausted.visited_partitions);
    assert_eq!(
        hit_parts(&outcome),
        brute_force(&rows, 0.0, 4, |row| row.2 <= 1)
    );
    runtime.shutdown().await.expect("shutdown");

    // Exact rerank candidates are engine-sized (`max(16, k + ceil(k / 4))`)
    // and reported observationally: with 80 tied vectors across two trees,
    // search deterministically reranks 16 candidates for `k = 2`.
    let (_backend, runtime, index) = setup().await;
    let mut rows: Vec<Row> = Vec::new();
    for i in 0..40_u8 {
        rows.push((format!("a{i:02}").into_bytes(), 1.0, 1, None));
        rows.push((format!("b{i:02}").into_bytes(), 1.0, 2, None));
    }
    insert_all(&index, &rows).await;
    let outcome = index.search(search_request(2)).await.expect("search");
    assert_eq!(outcome.usage.exact_rerank_candidates, 16);
    assert!(!outcome.exhausted.scanned_tree_keys);
    assert!(!outcome.exhausted.visited_partitions);
    assert_eq!(outcome.hits.len(), 2);
    assert!(outcome.hits.iter().all(|hit| hit.distance() == 1.0));

    // The bounded outcome is deterministic across identical resubmissions.
    let rerun = index.search(search_request(2)).await.expect("search");
    assert_eq!(hit_parts(&rerun), hit_parts(&outcome));
    assert_eq!(rerun.usage, outcome.usage);
    assert_eq!(rerun.exhausted, outcome.exhausted);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_draining_root_split_stays_searchable_with_exact_membership() {
    let (backend, runtime, index) = setup().await;
    let rows: Vec<Row> = vec![
        (b"a".to_vec(), 1.0, 7, Some(1)),
        (b"b".to_vec(), 2.0, 7, Some(2)),
        (b"c".to_vec(), 3.0, 7, Some(3)),
    ];
    insert_all(&index, &rows).await;

    let iid = index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, iid).await;
    let key = tree_key(7);

    // Read the committed root Leaf Entries back: the RaBitQ encoding is
    // internal, so the crafted state moves the decoded envelopes rather than
    // re-encoding vectors.
    let mut entries = {
        let raw = backend.begin_read().await.expect("begin read");
        let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
        let range = LogicalRange::leaf_entries(&manifest, &key, pk(1)).expect("leaf range");
        let page = txn
            .scan(
                &range,
                None,
                ScanLimits {
                    item_limit: 16,
                    byte_limit: 1 << 20,
                },
            )
            .await
            .expect("scan root leaf");
        assert!(page.next_cursor().is_none(), "one page covers the root");
        let mut entries = std::collections::BTreeMap::new();
        for item in page.into_items() {
            let LogicalKey::LeafEntry { id, .. } = item.key() else {
                panic!("a Leaf Entry range holds only Leaf Entries");
            };
            let id = id.clone();
            let PersistentValue::LeafEntry(entry) = item.into_value() else {
                panic!("a Leaf Entry range holds only Leaf Entries");
            };
            entries.insert(id, entry);
        }
        entries
    };

    // Hand-install the committed DrainingSplit shape: the root keeps "b" and
    // drains "a" and "c" into the two published ReceivingSplit targets, with
    // every Header, State, Synopsis, and Record Location moved together.
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        &manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    let header = |partition, count, state| {
        (
            LogicalKey::Header {
                index: iid,
                tree_key: key.clone(),
                partition,
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, count, 7, state).expect("header"),
            ),
        )
    };
    let state = |partition, transition: PartitionTransition| {
        (
            LogicalKey::State {
                index: iid,
                tree_key: key.clone(),
                partition,
            },
            PersistentValue::PartitionState(transition),
        )
    };
    let synopsis = |partition, row: &Row| {
        let mut synopsis = PartitionSynopsis::empty(&manifest);
        synopsis
            .expand(&manifest, &[row.3.map(Value::I64).unwrap_or(Value::Null)])
            .expect("expand synopsis");
        (
            LogicalKey::Synopsis {
                index: iid,
                tree_key: key.clone(),
                partition,
            },
            PersistentValue::PartitionSynopsis(synopsis),
        )
    };
    let writes = [
        header(pk(1), 1, PartitionState::DrainingSplit),
        state(
            pk(1),
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
                started_at_unix_millis: 0,
            },
        ),
        header(pk(2), 1, PartitionState::ReceivingSplit),
        state(
            pk(2),
            PartitionTransition::ReceivingSplit {
                source: pk(1),
                started_at_unix_millis: 0,
            },
        ),
        synopsis(pk(2), &rows[0]),
        (
            LogicalKey::DrainHeader {
                index: iid,
                tree_key: key.clone(),
                partition: pk(2),
            },
            PersistentValue::DrainHeader(DrainHeader::empty()),
        ),
        (
            LogicalKey::DrainSynopsis {
                index: iid,
                tree_key: key.clone(),
                partition: pk(2),
            },
            PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
        ),
        header(pk(3), 1, PartitionState::ReceivingSplit),
        state(
            pk(3),
            PartitionTransition::ReceivingSplit {
                source: pk(1),
                started_at_unix_millis: 0,
            },
        ),
        synopsis(pk(3), &rows[2]),
        (
            LogicalKey::DrainHeader {
                index: iid,
                tree_key: key.clone(),
                partition: pk(3),
            },
            PersistentValue::DrainHeader(DrainHeader::empty()),
        ),
        (
            LogicalKey::DrainSynopsis {
                index: iid,
                tree_key: key.clone(),
                partition: pk(3),
            },
            PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
        ),
    ];
    for (key, value) in writes {
        txn.put(key, value).await.expect("write topology");
    }
    for (row, target) in [(&rows[0], pk(2)), (&rows[2], pk(3))] {
        let id = Bytes::copy_from_slice(&row.0);
        let entry = entries.remove(&id).expect("committed entry exists");
        txn.put(
            LogicalKey::LeafEntry {
                index: iid,
                tree_key: key.clone(),
                partition: target,
                id: id.clone(),
            },
            PersistentValue::LeafEntry(entry),
        )
        .await
        .expect("move leaf entry");
        txn.delete(LogicalKey::LeafEntry {
            index: iid,
            tree_key: key.clone(),
            partition: pk(1),
            id: id.clone(),
        })
        .await
        .expect("remove source entry");
        txn.put(
            LogicalKey::Location {
                index: iid,
                id: id.clone(),
            },
            PersistentValue::RecordLocation(RecordLocation::new(key.clone(), target)),
        )
        .await
        .expect("move record location");
    }
    txn.commit().await.expect("commit crafted split");

    // The committed intermediate state searches the root and both targets
    // with exact membership: every record is found exactly once.
    let outcome = index.search(search_request(10)).await.expect("search");
    assert_eq!(hit_parts(&outcome), brute_force(&rows, 0.0, 10, |_| true));
    assert_eq!(outcome.usage.scanned_tree_keys, 1);
    assert_eq!(outcome.usage.visited_partitions, 3);
    assert_eq!(outcome.usage.visited_leaf_entries, 3);
    assert_no_budget_exhaustion(&outcome);

    // Level-1 ReceivingSplit targets are treated as conservative MayMatch on
    // search (skipping DrainSynopsis reads) and filtered exactly via their leaf
    // bodies; the DrainingSplit root still prunes via its PartitionSynopsis.
    let request = search_request(10).with_predicate(Predicate::Compare {
        field: FieldId(1),
        op: CompareOp::Eq,
        value: Value::I64(2),
    });
    let outcome = index.search(request).await.expect("search");
    assert_eq!(
        hit_parts(&outcome),
        brute_force(&rows, 0.0, 10, |row| row.3 == Some(2))
    );
    assert_eq!(outcome.usage.visited_partitions, 3);
    assert_eq!(outcome.usage.visited_leaf_entries, 3);
    assert_no_budget_exhaustion(&outcome);

    // Querying a score outside the DrainingSplit root's monotonic Synopsis
    // (`[1, 3]`) still prunes the root without charging its entry (leaving
    // only the two conservatively-scanned ReceivingSplit targets).
    let root_pruned = index
        .search(search_request(10).with_predicate(Predicate::Compare {
            field: FieldId(1),
            op: CompareOp::Eq,
            value: Value::I64(99),
        }))
        .await
        .expect("root pruned search");
    assert!(root_pruned.hits.is_empty());
    assert_eq!(root_pruned.usage.visited_partitions, 3);
    assert_eq!(root_pruned.usage.visited_leaf_entries, 2);
    assert_no_budget_exhaustion(&root_pruned);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_and_deadline_fail_the_whole_operation() {
    let (_backend, runtime, index) = setup().await;
    insert_all(&index, &fanout_rows()).await;

    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let options = OperationOptions::default().with_cancellation(cancellation);
    let error = index
        .search_with_control(search_request(4), options)
        .await
        .expect_err("cancelled search");
    assert_eq!(error.kind(), ErrorKind::Cancelled);

    let options = OperationOptions::default().with_deadline(Instant::now());
    let error = index
        .search_with_control(search_request(4), options)
        .await
        .expect_err("expired deadline");
    assert_eq!(error.kind(), ErrorKind::DeadlineExceeded);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inconsistent_persistent_state_fails_closed() {
    // A Header count that disagrees with the decoded body is Corruption.
    let (backend, runtime, index) = setup().await;
    let rows: Vec<Row> = vec![(b"a".to_vec(), 1.0, 1, None), (b"b".to_vec(), 2.0, 1, None)];
    insert_all(&index, &rows).await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    let iid = index.logical_index_id();
    let key = tree_key(1);
    {
        let raw = backend.begin_write().await.expect("begin write");
        let mut txn = WriteLogicalTxn::for_index(
            raw,
            &manifest,
            backend.hard_limits(),
            backend.admission_budget(),
        );
        txn.put(
            LogicalKey::Header {
                index: iid,
                tree_key: key.clone(),
                partition: pk(1),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 3, 9, PartitionState::Ready).expect("header"),
            ),
        )
        .await
        .expect("write mismatched header");
        txn.commit().await.expect("commit mismatch");
    }
    let error = index
        .search(search_request(4))
        .await
        .expect_err("count mismatch is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    runtime.shutdown().await.expect("shutdown");

    // Per ADR 0019, normal search does not add synthetic Record Location reads;
    // Record–Location–Leaf divergence is audited by Index::verify, while a
    // missing or malformed Vector Record encountered by rerank fails closed.
    let (backend, runtime, index) = setup().await;
    insert_all(&index, &rows).await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    let iid = index.logical_index_id();
    {
        let raw = backend.begin_write().await.expect("begin write");
        let mut txn = WriteLogicalTxn::for_index(
            raw,
            &manifest,
            backend.hard_limits(),
            backend.admission_budget(),
        );
        txn.put(
            LogicalKey::Location {
                index: iid,
                id: Bytes::from_static(b"a"),
            },
            PersistentValue::RecordLocation(RecordLocation::new(tree_key(1), pk(99))),
        )
        .await
        .expect("write divergent location");
        txn.commit().await.expect("commit divergence");
    }
    let outcome = index
        .search(search_request(4))
        .await
        .expect("search reads only VectorRecord per ADR 0019");
    assert_eq!(outcome.hits.len(), 2);
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify runs");
    assert!(
        !report.issues.is_empty(),
        "Index::verify must report Record–Location–Leaf divergence"
    );
    let mut txn = backend.begin_write().await.expect("begin write");
    txn.delete(Bytes::from(
        keys::record_key(iid, &Bytes::from_static(b"a")).expect("record key"),
    ))
    .await
    .expect("delete record");
    txn.commit().await.expect("commit missing record");
    // Use a cold Runtime so out-of-band raw KV deletion (which does not bump
    // Header.cache_epoch) is not masked by the prior warm Ready-leaf record cache.
    runtime.shutdown().await.expect("shutdown");
    let cold_runtime = make_runtime(backend.clone());
    let cold_index = cold_runtime.open_index("index").await.expect("reopen");
    let error = cold_index
        .search(search_request(4))
        .await
        .expect_err("missing VectorRecord is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    cold_runtime.shutdown().await.expect("shutdown");

    // Malformed Leaf Entry bytes fail closed at decode time.
    let (backend, runtime, index) = setup().await;
    insert_all(&index, &rows).await;
    let iid = index.logical_index_id();
    let mut txn = backend.begin_write().await.expect("begin write");
    txn.put(
        Bytes::from(
            keys::leaf_entry_key(iid, &tree_key(1), pk(1), &Bytes::from_static(b"a"))
                .expect("leaf entry key"),
        ),
        Bytes::from_static(b"not-a-canonical-leaf-entry"),
    )
    .await
    .expect("write malformed entry");
    txn.commit().await.expect("commit malformed entry");
    let error = index
        .search(search_request(4))
        .await
        .expect_err("malformed entry is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    runtime.shutdown().await.expect("shutdown");
}

/// One Record ID reachable from two partitions at once — the leftover state
/// of a failed update in the reference corpus. Where
/// CockroachDB dedupes and reranks the true distance, KTANN fails closed: a
/// duplicate Record ID in one snapshot is Corruption, never silently
/// deduplicated (design search.md section 6).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_duplicate_record_id_across_partitions_fails_closed() {
    let (backend, runtime, index) = setup().await;
    let rows: Vec<Row> = vec![
        (b"a".to_vec(), 1.0, 7, Some(1)),
        (b"b".to_vec(), 2.0, 7, Some(2)),
        (b"c".to_vec(), 3.0, 7, Some(3)),
    ];
    insert_all(&index, &rows).await;

    let iid = index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, iid).await;
    let key = tree_key(7);

    // Read the committed root Leaf Entries back: the RaBitQ encoding is
    // internal, so the crafted state copies the decoded envelopes rather
    // than re-encoding vectors.
    let mut entries = {
        let raw = backend.begin_read().await.expect("begin read");
        let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
        let range = LogicalRange::leaf_entries(&manifest, &key, pk(1)).expect("leaf range");
        let page = txn
            .scan(
                &range,
                None,
                ScanLimits {
                    item_limit: 16,
                    byte_limit: 1 << 20,
                },
            )
            .await
            .expect("scan root leaf");
        assert!(page.next_cursor().is_none(), "one page covers the root");
        let mut entries = std::collections::BTreeMap::new();
        for item in page.into_items() {
            let LogicalKey::LeafEntry { id, .. } = item.key() else {
                panic!("a Leaf Entry range holds only Leaf Entries");
            };
            let id = id.clone();
            let PersistentValue::LeafEntry(entry) = item.into_value() else {
                panic!("a Leaf Entry range holds only Leaf Entries");
            };
            entries.insert(id, entry);
        }
        entries
    };

    // Hand-install a committed DrainingSplit shape where the failed-update
    // leftover is visible: "a" stays in the root body AND a stray copy lives
    // in the pk=2 target, while "c" drains cleanly to pk=3. Every Header,
    // State, and Synopsis is consistent; only the duplicated Record ID is
    // wrong.
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        &manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    let header = |partition, count, state| {
        (
            LogicalKey::Header {
                index: iid,
                tree_key: key.clone(),
                partition,
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, count, 7, state).expect("header"),
            ),
        )
    };
    let state = |partition, transition: PartitionTransition| {
        (
            LogicalKey::State {
                index: iid,
                tree_key: key.clone(),
                partition,
            },
            PersistentValue::PartitionState(transition),
        )
    };
    let synopsis = |partition, row: &Row| {
        let mut synopsis = PartitionSynopsis::empty(&manifest);
        synopsis
            .expand(&manifest, &[row.3.map(Value::I64).unwrap_or(Value::Null)])
            .expect("expand synopsis");
        (
            LogicalKey::Synopsis {
                index: iid,
                tree_key: key.clone(),
                partition,
            },
            PersistentValue::PartitionSynopsis(synopsis),
        )
    };
    let writes = [
        header(pk(1), 2, PartitionState::DrainingSplit),
        state(
            pk(1),
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
                started_at_unix_millis: 0,
            },
        ),
        header(pk(2), 1, PartitionState::ReceivingSplit),
        state(
            pk(2),
            PartitionTransition::ReceivingSplit {
                source: pk(1),
                started_at_unix_millis: 0,
            },
        ),
        synopsis(pk(2), &rows[0]),
        (
            LogicalKey::DrainHeader {
                index: iid,
                tree_key: key.clone(),
                partition: pk(2),
            },
            PersistentValue::DrainHeader(DrainHeader::empty()),
        ),
        (
            LogicalKey::DrainSynopsis {
                index: iid,
                tree_key: key.clone(),
                partition: pk(2),
            },
            PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
        ),
        header(pk(3), 1, PartitionState::ReceivingSplit),
        state(
            pk(3),
            PartitionTransition::ReceivingSplit {
                source: pk(1),
                started_at_unix_millis: 0,
            },
        ),
        synopsis(pk(3), &rows[2]),
        (
            LogicalKey::DrainHeader {
                index: iid,
                tree_key: key.clone(),
                partition: pk(3),
            },
            PersistentValue::DrainHeader(DrainHeader::empty()),
        ),
        (
            LogicalKey::DrainSynopsis {
                index: iid,
                tree_key: key.clone(),
                partition: pk(3),
            },
            PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
        ),
    ];
    for (key, value) in writes {
        txn.put(key, value).await.expect("write topology");
    }
    // The stray copy of "a" in pk=2: no delete at the root, no Location
    // update — the Record Location still names the root, as a torn
    // relocation would leave it.
    let id_a = Bytes::from_static(b"a");
    let entry_a = entries.remove(&id_a).expect("committed entry exists");
    txn.put(
        LogicalKey::LeafEntry {
            index: iid,
            tree_key: key.clone(),
            partition: pk(2),
            id: id_a.clone(),
        },
        PersistentValue::LeafEntry(entry_a),
    )
    .await
    .expect("copy leaf entry");
    // "c" drains cleanly: moved out of the root with its Location.
    let id_c = Bytes::from_static(b"c");
    let entry_c = entries.remove(&id_c).expect("committed entry exists");
    txn.put(
        LogicalKey::LeafEntry {
            index: iid,
            tree_key: key.clone(),
            partition: pk(3),
            id: id_c.clone(),
        },
        PersistentValue::LeafEntry(entry_c),
    )
    .await
    .expect("move leaf entry");
    txn.delete(LogicalKey::LeafEntry {
        index: iid,
        tree_key: key.clone(),
        partition: pk(1),
        id: id_c.clone(),
    })
    .await
    .expect("remove source entry");
    txn.put(
        LogicalKey::Location {
            index: iid,
            id: id_c.clone(),
        },
        PersistentValue::RecordLocation(RecordLocation::new(key.clone(), pk(3))),
    )
    .await
    .expect("move record location");
    txn.commit().await.expect("commit crafted state");

    let error = index
        .search(search_request(10))
        .await
        .expect_err("a duplicate Record ID across partitions is corruption");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backend_limits_paginate_scans_and_bound_batches() {
    // One item per backend scan page: directory enumeration and body loads
    // paginate through cursors without changing the outcome.
    let backend = shared_backend(TestConfig {
        max_scan_page_items: 1,
        ..TestConfig::default()
    });
    let runtime = make_runtime(backend);
    let index = runtime
        .create_index("index", config())
        .await
        .expect("create index");
    let rows = fanout_rows();
    insert_all(&index, &rows).await;
    let outcome = index.search(search_request(4)).await.expect("search");
    assert_eq!(hit_parts(&outcome), brute_force(&rows, 0.0, 4, |_| true));
    assert_eq!(outcome.usage.scanned_tree_keys, 4);
    assert_no_budget_exhaustion(&outcome);
    runtime.shutdown().await.expect("shutdown");

    // A backend batch ceiling that admits every mutation batch (at most 9
    // keys for the tree-creating first insert) and an 8-candidate Record-only
    // rerank batch (8 keys), but is below a 13-candidate rerank batch (13
    // keys), surfaces LimitExceeded rather than a partial result.
    let backend = shared_backend(TestConfig {
        max_batch_size: 12,
        ..TestConfig::default()
    });
    let runtime = make_runtime(backend);
    let index = runtime
        .create_index("index", config())
        .await
        .expect("create index");
    let rows: Vec<Row> = (0..8_u8)
        .map(|i| (format!("r{i:02}").into_bytes(), 1.0, 1, None))
        .collect();
    insert_all(&index, &rows).await;
    let outcome = index
        .search(search_request(8))
        .await
        .expect("8 Record-only rerank keys fit max_batch_size=12");
    assert_eq!(outcome.usage.exact_rerank_candidates, 8);
    let extra_rows: Vec<Row> = (8..13_u8)
        .map(|i| (format!("r{i:02}").into_bytes(), 1.0, 1, None))
        .collect();
    insert_all(&index, &extra_rows).await;
    let error = index
        .search(search_request(13))
        .await
        .expect_err("rerank batch exceeds the backend ceiling");
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dropping_or_dropped_index_fails_closed_for_search() {
    let backend = shared_backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let dropping = runtime
        .create_index("dropping", config())
        .await
        .expect("create index");

    // Flip the persisted Manifest to Dropping underneath the open handle.
    let manifest = crate::support::read_manifest(&backend, dropping.logical_index_id()).await;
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
        .search(search_request(4))
        .await
        .expect_err("dropping index");
    assert_eq!(error.kind(), ErrorKind::IndexDropping);

    // A completed drop removes the Manifest; the stale handle fails closed.
    let dropped = runtime
        .create_index("dropped", config())
        .await
        .expect("create second index");
    runtime.drop_index("dropped").await.expect("drop");
    let error = dropped
        .search(search_request(4))
        .await
        .expect_err("dropped index");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_requests_fail_before_admission() {
    let (_backend, runtime, index) = setup().await;
    insert_all(&index, &fanout_rows()).await;

    // The query dimension must match the Manifest.
    let request = SearchRequest::new([0.0_f32, 1.0], 4).expect("valid request");
    let error = index.search(request).await.expect_err("wrong dimension");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    // A zero-k request is rejected at construction.
    assert!(SearchRequest::new([0.0_f32], 0).is_err());
    runtime.shutdown().await.expect("shutdown");
}

/// Ready-only storage must not let a search monopolize the only worker.
/// Observe actual IO progress before cancelling, rather than cancelling admission
/// or depending on wall-clock timing. Both cache misses and warm reranking matter.
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn active_search_yields_and_cancels_with_ready_only_storage() {
    // The test driver otherwise runs on the block_on thread, outside the worker.
    tokio::spawn(async {
        let backend = shared_backend(TestConfig::default());
        let runtime = make_runtime(backend.clone());
        let index = runtime
            .create_index("cooperative", IndexConfig::new(8, Metric::L2).unwrap())
            .await
            .unwrap();
        // Exceed the 1,024-record rerank batch ceiling so warm reranking
        // spans multiple `batch_get` calls and yields between them.
        const RECORD_COUNT: usize = 1_152;
        for chunk_start in (0..RECORD_COUNT as u32).step_by(64) {
            let mutations: Vec<_> = (chunk_start..(chunk_start + 64).min(RECORD_COUNT as u32))
                .map(|id| {
                    ktann::api::Mutation::Insert(
                        Record::new(
                            Bytes::copy_from_slice(&id.to_be_bytes()),
                            vec![id as f32; 8],
                            vec![],
                        )
                        .unwrap(),
                    )
                })
                .collect();
            index.batch_mutate(mutations).await.unwrap();
        }
        for warm in [false, true] {
            if warm {
                index
                    .search(SearchRequest::new(vec![0.0; 8], RECORD_COUNT).unwrap())
                    .await
                    .unwrap();
            }
            backend.reset_operation_counts();
            let cancellation = CancellationToken::new();
            let search_index = index.clone();
            let options = OperationOptions::default().with_cancellation(cancellation.clone());
            let task = tokio::spawn(async move {
                search_index
                    .search_with_control(
                        SearchRequest::new(vec![0.0; 8], RECORD_COUNT).unwrap(),
                        options,
                    )
                    .await
            });
            loop {
                tokio::task::yield_now().await;
                assert!(
                    !task.is_finished(),
                    "search finished without allowing cancellation during IO/CPU progress"
                );
                let counts = backend.operation_counts();
                if if warm {
                    // Warm search performs only the single startup Manifest + Header
                    // `batch_get`, then cooperatively yields during cached leaf scoring
                    // and warm record reranking without issuing scans or record reads.
                    counts.batch_get == 1
                } else {
                    counts.scan >= 1
                } {
                    if warm {
                        assert_eq!(counts.scan, 0, "warm search must not scan leaf body");
                        assert_eq!(
                            counts.batch_get, 1,
                            "warm search must skip record KV batch_get"
                        );
                    } else {
                        assert_eq!(
                            counts.batch_get, 1,
                            "observer must run during the cold body scan, before reranking"
                        );
                    }
                    break;
                }
            }
            cancellation.cancel();
            assert_eq!(
                task.await.unwrap().unwrap_err().kind(),
                ErrorKind::Cancelled
            );
            assert_eq!(
                backend.active_transactions(),
                0,
                "cancelled snapshot released"
            );
        }
        // Cancellation must not damage membership, cache publication, or admission.
        let outcome = index
            .search(SearchRequest::new(vec![0.0; 8], RECORD_COUNT).unwrap())
            .await
            .unwrap();
        assert_eq!(outcome.hits.len(), RECORD_COUNT);
        assert_eq!(outcome.usage.visited_leaf_entries, RECORD_COUNT as u64);
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compound_string_numeric_tree_key_insert_get_search() {
    let runtime = make_runtime(shared_backend(TestConfig::default()));
    let config = IndexConfig::new(1, Metric::L2)
        .unwrap()
        .with_fields(vec![
            FieldSchema::new("string", DataType::String).unwrap(),
            FieldSchema::new("number", DataType::I64).unwrap(),
        ])
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0), FieldId(1)])
        .unwrap();
    let index = runtime.create_index("compound", config).await.unwrap();
    for (id, string) in [(b"empty".as_slice(), ""), (b"nul", "a\0b")] {
        let id = Bytes::copy_from_slice(id);
        let fields = vec![Value::String(string.into()), Value::I64(i64::MAX)];
        index
            .insert(Record::new(id.clone(), Arc::from([1.0]), fields.clone()).unwrap())
            .await
            .unwrap();
        let stored = index
            .get(id.clone(), Default::default())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.fields(), fields);
        let predicate = Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: fields[0].clone(),
        };
        let result = index
            .search(search_request(2).with_predicate(predicate))
            .await
            .unwrap();
        assert_eq!(result.hits.len(), 1);
        assert_eq!(result.hits[0].id(), &id);
        assert_no_budget_exhaustion(&result);
    }
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn receiving_split_leaf_merges_drain_sidecars_for_search_and_cache() {
    let backend = shared_backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index(
            "sidecar-search",
            config()
                .without_local_graph()
                .with_leaf_partition_entries(1, 2)
                .unwrap()
                .with_internal_partition_entries(1, 2)
                .unwrap(),
        )
        .await
        .expect("create");
    let rows: Vec<Row> = vec![
        (b"a".to_vec(), 0.0, 1, Some(10)),
        (b"b".to_vec(), 1.0, 1, Some(20)),
        (b"c".to_vec(), 10.0, 1, Some(30)),
        (b"d".to_vec(), 11.0, 1, Some(40)),
    ];
    insert_all(&index, &rows).await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    let retry = ktann::runtime::RetryPolicy::for_fixup(&ktann::api::RuntimeConfig::default());
    let key = tree_key(1);

    ktann::maintenance::split::begin_split(&backend, &manifest, &key, pk(1), 1_000, &retry)
        .await
        .expect("begin");
    ktann::maintenance::split::expose_targets(&backend, &manifest, &key, pk(1), 1_100, &retry)
        .await
        .expect("expose");

    // Warm the cache on the freshly exposed empty targets, then drain one batch
    // (advancing DrainHeader/DrainSynopsis only) and insert a foreground record
    // (advancing primary Header/Synopsis only). Every search must reflect both
    // unfiltered and filtered results without stale cache hits.
    let exact = || {
        search_request(10).with_options(
            SearchOptions::default().with_routing_mode(ktann::api::RoutingMode::Exact),
        )
    };
    let initial = index.search(exact()).await.expect("initial");
    assert_eq!(initial.hits.len(), 4);

    ktann::maintenance::split::drain_batch(&backend, &manifest, &key, pk(1), &retry)
        .await
        .expect("drain batch 1");
    let after_drain = index.search(exact()).await.expect("after drain");
    assert_eq!(after_drain.hits.len(), 4);

    // Filtered search must find a record whose synopsis lives only in DrainSynopsis.
    let filtered = index
        .search(exact().with_predicate(Predicate::Compare {
            field: FieldId(1),
            op: CompareOp::Eq,
            value: Value::I64(10),
        }))
        .await
        .expect("filtered drained");
    assert_eq!(filtered.hits.len(), 1);
    assert_eq!(filtered.hits[0].id().as_ref(), b"a");

    // Foreground insert into a ReceivingSplit target updates primary Header/Synopsis
    // and must invalidate the cached ReceivingSplit body too.
    let extra = (b"e".to_vec(), 0.5, 1, Some(50));
    index
        .insert(record(&extra))
        .await
        .expect("foreground insert");
    let after_insert = index
        .search(exact().with_predicate(Predicate::Compare {
            field: FieldId(1),
            op: CompareOp::Eq,
            value: Value::I64(50),
        }))
        .await
        .expect("filtered foreground");
    assert_eq!(after_insert.hits.len(), 1);
    assert_eq!(after_insert.hits[0].id().as_ref(), b"e");

    // Finish draining and complete the split; promoted Ready leaves must serve
    // all 5 records and honor filters after sidecar folding.
    while matches!(
        ktann::maintenance::split::drain_batch(&backend, &manifest, &key, pk(1), &retry)
            .await
            .expect("drain remaining"),
        ktann::maintenance::split::DrainStep::Drained { remaining, .. } if remaining > 0
    ) {}
    ktann::maintenance::split::complete_split(&backend, &manifest, &key, pk(1), 1_300, &retry)
        .await
        .expect("complete");
    let final_all = index.search(exact()).await.expect("final all");
    assert_eq!(final_all.hits.len(), 5);
    let final_filtered = index
        .search(exact().with_predicate(Predicate::Compare {
            field: FieldId(1),
            op: CompareOp::Eq,
            value: Value::I64(10),
        }))
        .await
        .expect("final filtered");
    assert_eq!(final_filtered.hits.len(), 1);
    assert_eq!(final_filtered.hits[0].id().as_ref(), b"a");
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsatisfiable_predicate_performs_zero_kv_reads() {
    let (backend, runtime, index) = setup().await;
    insert_all(&index, &fanout_rows()).await;

    let cases = [
        Predicate::In {
            field: FieldId(0),
            values: vec![],
        },
        Predicate::IsNull(FieldId(0)),
        Predicate::And(vec![
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(1),
            },
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(2),
            },
        ]),
    ];

    for predicate in cases {
        backend.reset_operation_counts();
        let outcome = index
            .search(search_request(4).with_predicate(predicate))
            .await
            .expect("unsatisfiable search succeeds");
        assert!(outcome.hits.is_empty());
        assert_eq!(outcome.usage.scanned_tree_keys, 0);
        assert_eq!(outcome.usage.visited_partitions, 0);
        assert_eq!(outcome.usage.visited_leaf_entries, 0);
        assert_eq!(outcome.usage.exact_rerank_candidates, 0);
        assert_no_budget_exhaustion(&outcome);
        let counts = backend.operation_counts();
        assert_eq!(counts.get, 0, "expected zero point gets");
        assert_eq!(counts.batch_get, 0, "expected zero batch_gets");
        assert_eq!(counts.scan, 0, "expected zero scans");
        assert_eq!(counts.batch_scan, 0, "expected zero batch_scans");
    }
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pure_tree_key_filters_use_point_reads_and_skip_leaf_synopses() {
    let (backend, runtime, index) = setup().await;
    let rows = fanout_rows();
    insert_all(&index, &rows).await;

    // Warm the Partition Cache once so subsequent reads isolate metadata I/O.
    let _ = index.search(search_request(8)).await.expect("warm cache");

    // Single exact Tree Key coalesces [Manifest, TreeManifest, RootHeader] into
    // one startup `batch_get` with 0 point gets, 0 directory scans, and 0 Synopsis reads.
    backend.reset_operation_counts();
    let eq_outcome = index
        .search(search_request(4).with_predicate(Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: Value::I64(1),
        }))
        .await
        .expect("exact tree key search");
    assert_eq!(
        hit_parts(&eq_outcome),
        brute_force(&rows, 0.0, 4, |row| row.2 == 1)
    );
    assert_eq!(eq_outcome.usage.scanned_tree_keys, 1);
    let eq_counts = backend.operation_counts();
    assert_eq!(eq_counts.scan, 0, "exact Tree Key must not scan directory");
    assert_eq!(
        eq_counts.get, 0,
        "single exact Tree Key coalesces startup reads"
    );
    // 1 coalesced startup batch_get (0 Synopsis reads, 0 warm rerank batch_gets!).
    assert_eq!(
        eq_counts.batch_get, 1,
        "single exact Tree Key uses 1 startup batch_get and warm rerank skips record batch_get"
    );

    // Multi-tenant IN uses `batch_get` for TreeManifests and 0 Synopsis reads.
    backend.reset_operation_counts();
    let in_outcome = index
        .search(search_request(8).with_predicate(Predicate::In {
            field: FieldId(0),
            values: vec![Value::I64(1), Value::I64(3)],
        }))
        .await
        .expect("multi-tenant IN search");
    assert_eq!(
        hit_parts(&in_outcome),
        brute_force(&rows, 0.0, 8, |row| row.2 == 1 || row.2 == 3)
    );
    assert_eq!(in_outcome.usage.scanned_tree_keys, 2);
    let in_counts = backend.operation_counts();
    assert_eq!(in_counts.scan, 0, "IN Tree Keys must not scan directory");
    // 1 Manifest get; both funded root Headers coalesce into one batch_get (0 Synopsis reads!).
    assert_eq!(in_counts.get, 1);
    // 1 TreeManifest batch_get + 1 funded root Header batch_get (0 warm rerank batch_gets!).
    assert_eq!(in_counts.batch_get, 2);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cross_field_tree_key_disjunction_and_negated_or_match_oracle() {
    let backend = shared_backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let cfg = IndexConfig::new(1, Metric::L2)
        .expect("valid config")
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::I64).expect("tenant"),
            FieldSchema::new("region", DataType::String).expect("region"),
            FieldSchema::new("score", DataType::I64)
                .expect("score")
                .nullable(),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0), FieldId(1)])
        .expect("tree keys");
    let index = runtime
        .create_index("cross-field-tk", cfg)
        .await
        .expect("create index");

    let fixtures = [
        ("t1-us", 1.0_f32, 1_i64, "us", Some(10_i64)),
        ("t1-eu", 2.0_f32, 1_i64, "eu", Some(20_i64)),
        ("t2-us", 3.0_f32, 2_i64, "us", Some(30_i64)),
        ("t2-eu", 4.0_f32, 2_i64, "eu", Some(40_i64)),
        ("t3-us", 5.0_f32, 3_i64, "us", Some(50_i64)),
    ];
    for (id, x, tenant, region, score) in fixtures {
        let rec = Record::new(
            Bytes::copy_from_slice(id.as_bytes()),
            Arc::from([x]),
            vec![
                Value::I64(tenant),
                Value::String(region.to_owned()),
                score.map(Value::I64).unwrap_or(Value::Null),
            ],
        )
        .expect("valid record");
        index.insert(rec).await.expect("insert");
    }

    // Warm the cache.
    let _ = index.search(search_request(8)).await.expect("warm");

    // Cross-field disjunction: must visit ONLY (1, "us") and (2, "eu").
    backend.reset_operation_counts();
    let cross = Predicate::Or(vec![
        Predicate::And(vec![
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(1),
            },
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::String("us".to_owned()),
            },
        ]),
        Predicate::And(vec![
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(2),
            },
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::String("eu".to_owned()),
            },
        ]),
    ]);
    let outcome = index
        .search(search_request(8).with_predicate(cross))
        .await
        .expect("cross-field search");
    let ids: Vec<&[u8]> = outcome.hits.iter().map(|h| h.id().as_ref()).collect();
    assert_eq!(ids, vec![b"t1-us".as_slice(), b"t2-eu".as_slice()]);
    assert_eq!(
        outcome.usage.scanned_tree_keys, 2,
        "must not touch cross-product trees (1, eu) or (2, us)"
    );
    assert_eq!(
        backend.operation_counts().scan,
        0,
        "exact cross-field pairs use batch_get"
    );

    // Negated OR on Tree Key field: NOT(tenant = 1 OR tenant = 2) selects tenant 3.
    // `NotEq` stays unbounded in directory range planning (avoiding fragmented
    // multi-range scans) and is filtered out before visiting non-matching trees.
    backend.reset_operation_counts();
    let negated_or = Predicate::Not(Box::new(Predicate::Or(vec![
        Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: Value::I64(1),
        },
        Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: Value::I64(2),
        },
    ])));
    let outcome = index
        .search(search_request(8).with_predicate(negated_or))
        .await
        .expect("negated OR search");
    let ids: Vec<&[u8]> = outcome.hits.iter().map(|h| h.id().as_ref()).collect();
    assert_eq!(ids, vec![b"t3-us".as_slice()]);
    assert_eq!(outcome.usage.scanned_tree_keys, 5);
    assert_eq!(
        outcome.usage.visited_partitions, 1,
        "only the surviving tenant 3 tree is traversed"
    );
    assert_eq!(
        backend.operation_counts().scan,
        1,
        "NotEq avoids splitting the directory into fragmented range scans"
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn zero_tree_key_startup_batches_reads_and_fails_closed_when_dropped() {
    let backend = shared_backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let cfg = IndexConfig::new(2, Metric::L2)
        .expect("valid config")
        .without_local_graph();
    let index = runtime
        .create_index("zero-tk-startup", cfg)
        .await
        .expect("create");
    for (id, v) in [("a", [1.0_f32, 0.0]), ("b", [0.0, 2.0])] {
        index
            .insert(
                Record::new(Bytes::copy_from_slice(id.as_bytes()), Arc::from(v), vec![]).unwrap(),
            )
            .await
            .expect("insert");
    }

    // Graphless index works seamlessly with SearchOptions::default() (auto Exact).
    let warm = index
        .search(SearchRequest::new([1.0_f32, 0.0], 2).unwrap())
        .await
        .expect("default options on graphless index");
    assert_eq!(warm.hits.len(), 2);

    // Warm rerun uses only 1 startup batch_get (Manifest + Root Header), with
    // 0 point gets, 0 scans, and 0 rerank record batch_gets.
    backend.reset_operation_counts();
    let rerun = index
        .search(SearchRequest::new([1.0_f32, 0.0], 2).unwrap())
        .await
        .expect("warm rerun");
    assert_eq!(rerun.hits.len(), 2);
    let counts = backend.operation_counts();
    assert_eq!(counts.get, 0, "startup must not issue individual gets");
    assert_eq!(counts.scan, 0, "warm zero-Tree-Key search issues 0 scans");
    assert_eq!(
        counts.batch_get, 1,
        "only the single startup Manifest + Header batch_get"
    );

    // Dropping the index must still fail closed with IndexNotFound on the
    // batched startup path (Manifest validated first).
    runtime.drop_index("zero-tk-startup").await.expect("drop");
    let err = index
        .search(SearchRequest::new([1.0_f32, 0.0], 2).unwrap())
        .await
        .expect_err("dropped index must fail");
    assert_eq!(err.kind(), ErrorKind::IndexNotFound);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn leaf_body_preserves_synopsis_none_non_tree_key_fields_across_cold_and_warm_cache() {
    use ktann::api::SynopsisConfig;

    let backend = shared_backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let cfg = IndexConfig::new(2, Metric::L2)
        .expect("config")
        .without_local_graph()
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::I64).expect("tenant"),
            FieldSchema::new("note", DataType::String)
                .expect("note")
                .nullable()
                .with_synopsis(SynopsisConfig::None)
                .expect("none"),
            FieldSchema::new("flag", DataType::Bool)
                .expect("flag")
                .nullable()
                .with_synopsis(SynopsisConfig::None)
                .expect("none"),
            FieldSchema::new("score", DataType::F64)
                .expect("score")
                .nullable(),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("tree key");
    let index = runtime
        .create_index("synopsis-none-leaf-cols", cfg)
        .await
        .expect("create");

    for (id, vec, note, flag, score) in [
        (
            b"r1".as_slice(),
            [1.0_f32, 0.0],
            Some("alpha"),
            Some(true),
            Some(1.5),
        ),
        (
            b"r2".as_slice(),
            [1.1_f32, 0.0],
            Some("beta"),
            Some(false),
            Some(2.5),
        ),
        (b"r3".as_slice(), [1.2_f32, 0.0], None, None, None),
    ] {
        index
            .insert(
                Record::new(
                    Bytes::copy_from_slice(id),
                    Arc::from(vec),
                    vec![
                        Value::I64(7),
                        note.map(|s| Value::string(s).unwrap())
                            .unwrap_or(Value::Null),
                        flag.map(Value::Bool).unwrap_or(Value::Null),
                        score.map(Value::F64).unwrap_or(Value::Null),
                    ],
                )
                .expect("record"),
            )
            .await
            .expect("insert");
    }

    // Verify persisted LeafEntry omits Tree Key field (field 0) and retains all
    // 3 non-Tree-Key fields (including the two SynopsisConfig::None columns).
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
    let range = LogicalRange::leaf_entries(&manifest, &tree_key(7), pk(1)).expect("range");
    let page = txn
        .scan(
            &range,
            None,
            ScanLimits {
                item_limit: 16,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("scan");
    assert_eq!(page.items().len(), 3);
    for item in page.items() {
        let PersistentValue::LeafEntry(entry) = item.value() else {
            panic!("expected leaf entry");
        };
        assert_eq!(
            entry.fields().len(),
            3,
            "persisted LeafEntry omits Tree Key and keeps all non-Tree-Key fields"
        );
    }

    // Run both cold (first search populates SoA LeafBody cache) and warm (second
    // search hits cached LeafBody with 0 leaf scans) on predicates targeting every
    // SynopsisConfig::None column plus nullable checks.
    // Tuple: (predicate, expected IDs, expected warm TreeKey-directory scans).
    let predicates: Vec<(Predicate, &[&[u8]], usize)> = vec![
        (
            Predicate::And(vec![
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(7),
                },
                Predicate::Compare {
                    field: FieldId(1),
                    op: CompareOp::Eq,
                    value: Value::string("alpha").unwrap(),
                },
                Predicate::Compare {
                    field: FieldId(2),
                    op: CompareOp::Eq,
                    value: Value::Bool(true),
                },
            ]),
            &[b"r1"],
            0,
        ),
        (Predicate::IsNull(FieldId(1)), &[b"r3"], 1),
        (
            Predicate::And(vec![
                Predicate::Compare {
                    field: FieldId(2),
                    op: CompareOp::Eq,
                    value: Value::Bool(false),
                },
                Predicate::Compare {
                    field: FieldId(3),
                    op: CompareOp::Gt,
                    value: Value::F64(2.0),
                },
            ]),
            &[b"r2"],
            1,
        ),
    ];

    for (predicate, expected, expected_warm_scans) in &predicates {
        // Cold / first pass.
        let first = index
            .search(
                SearchRequest::new([1.0_f32, 0.0], 5)
                    .unwrap()
                    .with_predicate(predicate.clone()),
            )
            .await
            .expect("search first");
        let ids: Vec<&[u8]> = first.hits.iter().map(|h| h.id().as_ref()).collect();
        assert_eq!(ids, *expected);

        // Warm pass must serve from cached LeafBody with zero leaf scans.
        backend.reset_operation_counts();
        let warm = index
            .search(
                SearchRequest::new([1.0_f32, 0.0], 5)
                    .unwrap()
                    .with_predicate(predicate.clone()),
            )
            .await
            .expect("search warm");
        let warm_ids: Vec<&[u8]> = warm.hits.iter().map(|h| h.id().as_ref()).collect();
        assert_eq!(warm_ids, *expected);
        assert_eq!(
            backend.operation_counts().scan,
            *expected_warm_scans,
            "warm leaf filter must not rescan LeafEntry range"
        );
    }

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warm_record_cache_skips_kv_record_reads_and_invalidates_on_mutations() {
    // 1. Zero-Tree-Key index: verify cold vs warm batch_get counts, same-leaf
    //    upsert invalidation, delete invalidation, and zero-capacity bypass.
    let backend = shared_backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let cfg = IndexConfig::new(2, Metric::L2)
        .expect("config")
        .without_local_graph();
    let index = runtime
        .create_index("record-cache-ready", cfg.clone())
        .await
        .expect("create");

    for i in 0..20_u32 {
        index
            .insert(
                Record::new(
                    Bytes::from(format!("r{i:02}")),
                    Arc::from([i as f32 + 1.0, 0.0]),
                    vec![],
                )
                .expect("record"),
            )
            .await
            .expect("insert");
    }

    let query = || SearchRequest::new([1.0_f32, 0.0], 5).expect("request");

    // Cold search: 1 startup batch_get (Manifest + root Header), 1 leaf scan,
    // 1 rerank record batch_get (16 candidates for k = 5).
    backend.reset_operation_counts();
    let cold = index.search(query()).await.expect("cold search");
    let cold_ops = backend.operation_counts();
    assert_eq!(cold.usage.exact_rerank_candidates, 16);
    assert_eq!(cold.hits[0].id().as_ref(), b"r00");
    assert_eq!(cold.hits[0].distance(), 0.0);
    assert_eq!(cold_ops.batch_get, 2);
    assert_eq!(cold_ops.scan, 1);
    assert_eq!(cold_ops.get, 0);

    // Warm search: ZERO LeafEntry scan AND ZERO LogicalKey::Record batch_get!
    // Only the single startup Manifest + Header batch_get remains.
    backend.reset_operation_counts();
    let warm = index.search(query()).await.expect("warm search");
    let warm_ops = backend.operation_counts();
    assert_eq!(
        warm_ops.batch_get, 1,
        "warm rerank must skip record KV reads"
    );
    assert_eq!(warm_ops.scan, 0);
    assert_eq!(warm_ops.get, 0);
    assert_eq!(warm.usage, cold.usage);
    assert_eq!(warm.hits.len(), cold.hits.len());
    for (w, c) in warm.hits.iter().zip(&cold.hits) {
        assert_eq!(w.id(), c.id());
        assert_eq!(w.distance().to_bits(), c.distance().to_bits());
    }

    // Same-leaf upsert of r00 to a far vector bumps the Ready leaf's cache_epoch
    // and invalidates immediately.
    index
        .upsert(
            Record::new(Bytes::from_static(b"r00"), Arc::from([500.0, 0.0]), vec![])
                .expect("record"),
        )
        .await
        .expect("same-leaf upsert");
    backend.reset_operation_counts();
    let after_upsert = index.search(query()).await.expect("after upsert");
    assert_eq!(after_upsert.hits[0].id().as_ref(), b"r01");
    assert_eq!(after_upsert.hits[0].distance(), 1.0);
    assert_eq!(backend.operation_counts().batch_get, 2);

    // Next search is warm again with zero record KV reads.
    backend.reset_operation_counts();
    let warm_after_upsert = index.search(query()).await.expect("warm after upsert");
    assert_eq!(warm_after_upsert.hits[0].id().as_ref(), b"r01");
    assert_eq!(backend.operation_counts().batch_get, 1);

    // Delete r01: cache_epoch bumps and invalidates immediately.
    assert!(
        index
            .delete(Bytes::from_static(b"r01"))
            .await
            .expect("delete")
    );
    backend.reset_operation_counts();
    let after_delete = index.search(query()).await.expect("after delete");
    assert_eq!(after_delete.hits[0].id().as_ref(), b"r02");
    assert_eq!(after_delete.hits[0].distance(), 2.0);
    assert_eq!(backend.operation_counts().batch_get, 2);

    runtime.shutdown().await.expect("shutdown");

    // 2. Zero-capacity cache (`partition_cache_bytes == 0`) caches zero records.
    let disabled_cfg = crate::support::manual_maintenance_config()
        .with_partition_cache_bytes(0)
        .expect("cache bytes");
    let disabled_runtime = Runtime::new(backend.clone(), disabled_cfg).expect("runtime");
    let disabled_index = disabled_runtime
        .open_index("record-cache-ready")
        .await
        .expect("open");
    for _ in 0..2 {
        backend.reset_operation_counts();
        let outcome = disabled_index
            .search(query())
            .await
            .expect("disabled search");
        assert_eq!(outcome.hits[0].id().as_ref(), b"r02");
        assert_eq!(outcome.hits[0].distance(), 2.0);
        assert_eq!(
            backend.operation_counts().batch_get,
            2,
            "partition_cache_bytes == 0 must never cache records"
        );
    }
    disabled_runtime.shutdown().await.expect("shutdown");

    // 3. Cross-leaf (cross-tree) upsert and move-back immediately invalidate via
    //    both source and destination Ready leaf epochs.
    let (_cross_backend, cross_runtime, cross_index) = setup().await;
    insert_all(
        &cross_index,
        &[
            (b"m1".to_vec(), 0.0, 1, None),
            (b"m2".to_vec(), 5.0, 1, None),
            (b"m3".to_vec(), 5.0, 2, None),
        ],
    )
    .await;
    let first = cross_index
        .search(SearchRequest::new([0.0_f32], 3).unwrap())
        .await
        .expect("first cross search");
    assert_eq!(first.hits[0].id().as_ref(), b"m1");
    assert_eq!(first.hits[0].distance(), 0.0);

    // Move m1 from tree 1 to tree 2 with a new vector (10.0).
    cross_index
        .upsert(record(&(b"m1".to_vec(), 10.0, 2, None)))
        .await
        .expect("cross-tree upsert");
    let moved = cross_index
        .search(SearchRequest::new([0.0_f32], 3).unwrap())
        .await
        .expect("after cross-tree move");
    assert_eq!(moved.hits[0].distance(), 5.0);
    assert_eq!(moved.hits[2].id().as_ref(), b"m1");
    assert_eq!(moved.hits[2].distance(), 10.0);

    // Move m1 back to tree 1 with a third vector (0.5): tree 1's epoch advanced
    // past the original cached entry so stale vector 0.0 is never served.
    cross_index
        .upsert(record(&(b"m1".to_vec(), 0.5, 1, None)))
        .await
        .expect("move back upsert");
    let returned = cross_index
        .search(SearchRequest::new([0.0_f32], 3).unwrap())
        .await
        .expect("after move back");
    assert_eq!(returned.hits[0].id().as_ref(), b"m1");
    assert_eq!(returned.hits[0].distance(), 0.5);
    cross_runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn receiving_split_and_draining_split_leaves_bypass_record_cache() {
    let (backend, runtime, index) = setup().await;
    let rows: Vec<Row> = vec![
        (b"a".to_vec(), 1.0, 7, Some(1)),
        (b"b".to_vec(), 2.0, 7, Some(2)),
        (b"c".to_vec(), 3.0, 7, Some(3)),
    ];
    insert_all(&index, &rows).await;

    let iid = index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, iid).await;
    let key = tree_key(7);
    let mut entries = {
        let mut txn =
            ReadLogicalTxn::for_index(backend.begin_read().await.expect("read"), &manifest);
        let page = txn
            .scan(
                &LogicalRange::leaf_entries(&manifest, &key, pk(1)).expect("range"),
                None,
                ScanLimits {
                    item_limit: 16,
                    byte_limit: 1 << 20,
                },
            )
            .await
            .expect("scan");
        page.into_items()
    };

    // Place root (pk(1)) into DrainingSplit with ReceivingSplit targets pk(2)
    // and pk(3): all 3 leaves are non-Ready and must bypass record caching.
    let mut write = WriteLogicalTxn::for_index(
        backend.begin_write().await.expect("write"),
        &manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    let mut mutations = write.mutations();
    let entry_c = entries.pop().expect("c");
    let entry_b = entries.pop().expect("b");
    let _entry_a = entries.pop().expect("a");
    mutations
        .delete(LogicalKey::LeafEntry {
            index: iid,
            tree_key: key.clone(),
            partition: pk(1),
            id: Bytes::from_static(b"b"),
        })
        .expect("delete b");
    mutations
        .delete(LogicalKey::LeafEntry {
            index: iid,
            tree_key: key.clone(),
            partition: pk(1),
            id: Bytes::from_static(b"c"),
        })
        .expect("delete c");
    mutations
        .put(
            LogicalKey::LeafEntry {
                index: iid,
                tree_key: key.clone(),
                partition: pk(2),
                id: Bytes::from_static(b"b"),
            },
            entry_b.into_value(),
        )
        .expect("put b");
    mutations
        .put(
            LogicalKey::LeafEntry {
                index: iid,
                tree_key: key.clone(),
                partition: pk(3),
                id: Bytes::from_static(b"c"),
            },
            entry_c.into_value(),
        )
        .expect("put c");
    mutations
        .put(
            LogicalKey::Header {
                index: iid,
                tree_key: key.clone(),
                partition: pk(1),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 1, 10, PartitionState::DrainingSplit).expect("header"),
            ),
        )
        .expect("root header");
    mutations
        .put(
            LogicalKey::State {
                index: iid,
                tree_key: key.clone(),
                partition: pk(1),
            },
            PersistentValue::PartitionState(PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
                started_at_unix_millis: 1,
            }),
        )
        .expect("root state");
    for (target, val) in [(pk(2), 2_i64), (pk(3), 3_i64)] {
        let mut syn = PartitionSynopsis::empty(&manifest);
        syn.expand(&manifest, &[Value::I64(val)]).expect("expand");
        mutations
            .put(
                LogicalKey::Header {
                    index: iid,
                    tree_key: key.clone(),
                    partition: target,
                },
                PersistentValue::PartitionHeader(
                    PartitionHeader::new(1, 0, 1, PartitionState::ReceivingSplit).expect("header"),
                ),
            )
            .expect("target header");
        mutations
            .put(
                LogicalKey::DrainHeader {
                    index: iid,
                    tree_key: key.clone(),
                    partition: target,
                },
                PersistentValue::DrainHeader(DrainHeader::new(1, 1)),
            )
            .expect("drain header");
        mutations
            .put(
                LogicalKey::Synopsis {
                    index: iid,
                    tree_key: key.clone(),
                    partition: target,
                },
                PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
            )
            .expect("target syn");
        mutations
            .put(
                LogicalKey::DrainSynopsis {
                    index: iid,
                    tree_key: key.clone(),
                    partition: target,
                },
                PersistentValue::PartitionSynopsis(syn),
            )
            .expect("drain syn");
    }
    write.apply(mutations).await.expect("apply");
    write.commit().await.expect("commit");

    // Warm leaf bodies on first search, then assert second search STILL issues
    // the rerank batch_get for all 3 records because every leaf is non-Ready.
    let req = || {
        SearchRequest::new([0.0_f32], 3)
            .unwrap()
            .with_predicate(Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(7),
            })
    };
    let first = index.search(req()).await.expect("first search");
    assert_eq!(hit_parts(&first), brute_force(&rows, 0.0, 3, |_| true));

    backend.reset_operation_counts();
    let second = index.search(req()).await.expect("second search");
    assert_eq!(hit_parts(&second), brute_force(&rows, 0.0, 3, |_| true));
    // Startup [Manifest, TreeManifest, root Header](1 batch_get) + root State(1 get)
    // + targets Header batch(1 batch_get) + targets DrainHeader batch(1 batch_get)
    // + rerank Record batch(1 batch_get) => 4 batch_gets (the 4th is records).
    assert_eq!(
        backend.operation_counts().batch_get,
        4,
        "DrainingSplit and ReceivingSplit leaves must bypass record cache"
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn corrupt_vector_record_fails_closed_and_is_never_cached() {
    let backend = shared_backend(TestConfig::default());
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index(
            "corrupt-record-cache",
            IndexConfig::new(2, Metric::L2)
                .expect("config")
                .without_local_graph(),
        )
        .await
        .expect("create");
    for (id, vec) in [(b"r0".as_slice(), [1.0_f32, 0.0]), (b"r1", [2.0, 0.0])] {
        index
            .insert(Record::new(Bytes::copy_from_slice(id), Arc::from(vec), vec![]).unwrap())
            .await
            .expect("insert");
    }

    // Corrupt r1's persisted VectorRecord raw bytes directly in the backend.
    let key =
        keys::record_key(index.logical_index_id(), &Bytes::from_static(b"r1")).expect("record key");
    let mut write = backend.begin_write().await.expect("write");
    let mut raw = write
        .get_for_update(Bytes::from(key.clone()))
        .await
        .expect("get")
        .expect("present")
        .to_vec();
    raw.push(0xaa);
    write
        .put(Bytes::from(key), Bytes::from(raw))
        .await
        .expect("put corrupt");
    write.commit().await.expect("commit");

    // Repeated searches must both fail closed with Corruption without caching.
    for _ in 0..2 {
        let err = index
            .search(SearchRequest::new([1.0_f32, 0.0], 2).unwrap())
            .await
            .expect_err("corrupt record fails closed");
        assert_eq!(err.kind(), ErrorKind::Corruption);
    }

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_exact_tree_key_startup_coalescing_preserves_absence_lifecycle_and_mixed_specialization()
 {
    let (backend, runtime, index) = setup().await;
    let rows = fanout_rows();
    insert_all(&index, &rows).await;

    // 1. Absent exact Tree Key: 1 coalesced startup batch_get, 0 gets, 0 scans,
    //    empty hits, and scanned_tree_keys == 0.
    backend.reset_operation_counts();
    let absent = index
        .search(search_request(4).with_predicate(Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: Value::I64(999),
        }))
        .await
        .expect("absent exact tree key search");
    assert!(absent.hits.is_empty());
    assert_eq!(absent.usage.scanned_tree_keys, 0);
    assert_eq!(absent.usage.visited_partitions, 0);
    assert_no_budget_exhaustion(&absent);
    let absent_counts = backend.operation_counts();
    assert_eq!(absent_counts.batch_get, 1);
    assert_eq!(absent_counts.get, 0);
    assert_eq!(absent_counts.scan, 0);

    // 2. Mixed Tree Key + leaf predicate collapsing to 1 exact Tree Key:
    //    warm first, then verify 1 startup batch_get and exact oracle parity.
    let mixed_pred = Predicate::And(vec![
        Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: Value::I64(1),
        },
        Predicate::Or(vec![
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(99),
            },
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(10),
            },
        ]),
    ]);
    let _ = index
        .search(search_request(4).with_predicate(mixed_pred.clone()))
        .await
        .expect("warm mixed");
    backend.reset_operation_counts();
    let mixed = index
        .search(search_request(4).with_predicate(mixed_pred))
        .await
        .expect("mixed exact tree key");
    assert_eq!(
        hit_parts(&mixed),
        brute_force(&rows, 0.0, 4, |row| row.2 == 1 && row.3 == Some(10))
    );
    assert_eq!(mixed.usage.scanned_tree_keys, 1);
    let mixed_counts = backend.operation_counts();
    assert_eq!(mixed_counts.batch_get, 1);
    assert_eq!(mixed_counts.get, 0);
    assert_eq!(mixed_counts.scan, 0);

    // 3. Present TreeManifest with missing RootHeader fails closed as Corruption.
    let iid = index.logical_index_id();
    let tree_1 = TreeKey::encode(&[DataType::I64], &[Value::I64(1)]).expect("tree key");
    let root_header_key = keys::header_key(iid, &tree_1, pk(1));
    {
        let mut write = backend.begin_write().await.expect("write");
        write
            .delete(Bytes::from(root_header_key))
            .await
            .expect("delete header");
        write.commit().await.expect("commit");
    }
    let corrupt_err = index
        .search(search_request(4).with_predicate(Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: Value::I64(1),
        }))
        .await
        .expect_err("missing root header under present TreeManifest is corruption");
    assert_eq!(corrupt_err.kind(), ErrorKind::Corruption);

    // 4. Manifest lifecycle error (IndexDropping) takes strict precedence over
    //    the missing RootHeader in the same coalesced startup batch_get.
    let manifest = crate::support::read_manifest(&backend, iid).await;
    let dropping = manifest.with_lifecycle(IndexLifecycle::Dropping);
    let dropping_bytes = ktann::storage::values::ValueCodec::bootstrap()
        .encode(&PersistentValue::IndexManifest(Box::new(dropping)))
        .expect("encode dropping");
    {
        let mut write = backend.begin_write().await.expect("write");
        write
            .put(
                Bytes::from(keys::manifest_key(iid)),
                Bytes::from(dropping_bytes),
            )
            .await
            .expect("put dropping");
        write.commit().await.expect("commit");
    }
    let dropping_err = index
        .search(search_request(4).with_predicate(Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: Value::I64(1),
        }))
        .await
        .expect_err("IndexDropping must beat missing RootHeader");
    assert_eq!(dropping_err.kind(), ErrorKind::IndexDropping);

    runtime.shutdown().await.expect("shutdown");
}
