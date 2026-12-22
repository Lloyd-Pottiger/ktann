//! Privacy-safe metrics and tracing audits, plus metric recording contracts.
//!
//! Drives the public API with canary-shaped sensitive data through success,
//! failure, corruption, retry, cancellation, batch mutation, maintenance, and
//! verification paths. Asserts both sides of the observability contract
//! (`docs/design/runtime-operations.md` section 5):
//! 1. No metric, trace, or error rendering leaks raw caller data, and every
//!    label and trace field stays within the bounded allowlist.
//! 2. The documented `ktann.*` counters, histograms, gauges, spans, and events
//!    record expected labels and deltas across every operation outcome.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    CompareOp, DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric, Mutation,
    OperationOptions, PartitionKey, Predicate, Record, RuntimeConfig, SearchOptions, SearchRequest,
    TreeId, UpsertResult, Value, VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann::storage::keys;
use tokio_util::sync::CancellationToken;

#[path = "support/observe.rs"]
mod observe;
#[path = "support/mod.rs"]
#[allow(dead_code)]
mod support;

use observe::{CounterSeries, audit_lock, capture};
use support::builders::{raw_put, tree_id_of, tree_key};
use support::{CommitFault, MemoryBackend, TestConfig, audit, verify};

/// Canary-shaped sensitive values covering Index Names, Tree Keys (`bucket`),
/// Record IDs, field values, payloads, and an exact f32 vector component.
const CANARIES: &[&str] = &[
    INDEX_NAME,
    DIRTY_INDEX_NAME,
    MISSING_INDEX_NAME,
    CANCEL_INDEX_NAME,
    RECORD_ID_PREFIX,
    FIELD_VALUE_PREFIX,
    PAYLOAD_PREFIX,
    VECTOR_CANARY,
];

const INDEX_NAME: &str = "canary-index-71c3f0a9";
const DIRTY_INDEX_NAME: &str = "canary-dirty-index-55b2d8e1";
const MISSING_INDEX_NAME: &str = "canary-missing-index-2e6a77b0";
const CANCEL_INDEX_NAME: &str = "canary-cancel-index-0f8d31b2";
const RECORD_ID_PREFIX: &str = "canary-record-id-";
const FIELD_VALUE_PREFIX: &str = "canary-field-value-";
const PAYLOAD_PREFIX: &str = "canary-payload-";
/// Exactly representable in f32, so a vector leak renders this exact prefix.
const VECTOR_CANARY: &str = "98304.5";

fn index_config() -> IndexConfig {
    IndexConfig::new(2, Metric::L2)
        .expect("valid dimension")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("valid field"),
            FieldSchema::new("tag", DataType::String)
                .expect("valid field")
                .nullable(),
        ])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields")
        .with_leaf_partition_entries(2, 4)
        .and_then(|config| config.with_internal_partition_entries(2, 4))
        .expect("valid partition entries")
}

fn record(n: u32, bucket: i64) -> Record {
    Record::new(
        Bytes::from(format!("{RECORD_ID_PREFIX}{n}")),
        Arc::from([f32::from(n as u16), 98304.5]),
        vec![
            Value::I64(bucket),
            Value::String(format!("{FIELD_VALUE_PREFIX}{n}")),
        ],
    )
    .expect("valid record")
    .with_payload(Bytes::from(format!("{PAYLOAD_PREFIX}{n}")))
    .expect("valid payload")
}

fn search_request(k: usize) -> SearchRequest {
    SearchRequest::new([1.0_f32, 0.5], k)
        .expect("valid request")
        .with_predicate(Predicate::Compare {
            field: FieldId(1),
            op: CompareOp::Eq,
            value: Value::String(format!("{FIELD_VALUE_PREFIX}3")),
        })
}

fn has_labels(series_labels: &[(String, String)], labels: &[(&str, &str)]) -> bool {
    labels.iter().all(|(key, value)| {
        series_labels
            .iter()
            .any(|label| label.0 == *key && label.1 == *value)
    })
}

fn counter(snapshot: &[CounterSeries], name: &str, labels: &[(&str, &str)]) -> u64 {
    snapshot
        .iter()
        .filter(|(series, series_labels, _)| series == name && has_labels(series_labels, labels))
        .map(|(_, _, value)| *value)
        .sum()
}

fn delta(
    before: &[CounterSeries],
    after: &[CounterSeries],
    name: &str,
    labels: &[(&str, &str)],
) -> u64 {
    counter(after, name, labels) - counter(before, name, labels)
}

fn has_series(series: &[(String, Vec<(String, String)>)], name: &str, labels: &[(&str, &str)]) {
    let mut expected: Vec<(String, String)> = labels
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
        .collect();
    expected.sort();
    assert!(
        series
            .iter()
            .any(|(series_name, series_labels)| series_name == name && *series_labels == expected),
        "missing series {name} with labels {labels:?}; captured: {series:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreground_batches_offer_only_coalesced_actionable_partitions() {
    let _serial = audit_lock().await;
    let capture = capture();

    let backend = MemoryBackend::with_test_config(TestConfig::default());
    let config = RuntimeConfig::default()
        .with_maintenance(1, 16)
        .expect("valid runtime config");
    let runtime = Runtime::new(backend, config).expect("runtime");
    let index = runtime
        .create_index("actionable-fixups", index_config())
        .await
        .expect("create index");

    // 4 entries stay within the leaf max of 4: zero fixup offers.
    let before_healthy = capture.metric_counters();
    let healthy = (0..4_u32)
        .map(|id| Mutation::Insert(record(id, 8)))
        .collect();
    index.batch_mutate(healthy).await.expect("healthy batch");
    let after_healthy = capture.metric_counters();
    for outcome in ["enqueued", "duplicate", "saturated"] {
        assert_eq!(
            delta(
                &before_healthy,
                &after_healthy,
                "ktann.fixup.admission",
                &[("outcome", outcome)],
            ),
            0,
            "a healthy final Header must not be offered",
        );
    }

    // 5 entries cross the leaf max of 4: coalesced to exactly one enqueued offer.
    let before_actionable = capture.metric_counters();
    let oversized = (10..15_u32)
        .map(|id| Mutation::Insert(record(id, 9)))
        .collect();
    index
        .batch_mutate(oversized)
        .await
        .expect("oversized batch");
    let after_actionable = capture.metric_counters();
    assert_eq!(
        delta(
            &before_actionable,
            &after_actionable,
            "ktann.fixup.admission",
            &[("outcome", "enqueued")],
        ),
        1,
        "one committed batch offers one partition once",
    );
    for outcome in ["duplicate", "saturated"] {
        assert_eq!(
            delta(
                &before_actionable,
                &after_actionable,
                "ktann.fixup.admission",
                &[("outcome", outcome)],
            ),
            0,
            "batch-local coalescing happens before queue admission",
        );
    }

    runtime.shutdown().await.expect("shutdown");
}

/// Maintenance reports corruption at every layer that meets it, naming only
/// numeric identifiers: a hinted partition that does not decode, a Fixup that
/// reads corrupt entries, and a corrupt Manifest that fails the whole scan.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn maintenance_reports_corruption_without_caller_data() {
    let _serial = audit_lock().await;
    let capture = capture();
    let backend = MemoryBackend::with_test_config(TestConfig::default());
    let seed = Runtime::new(backend.clone(), RuntimeConfig::read_only()).expect("runtime");
    let index = seed
        .create_index(DIRTY_INDEX_NAME, index_config())
        .await
        .expect("create index");
    let index_id = index.logical_index_id();
    // Two oversized, hinted root leaves of different trees, one without a
    // decodable Header and one holding a corrupt record.
    for n in 0..10_u32 {
        index
            .insert(record(n, i64::from(n / 5)))
            .await
            .expect("insert");
    }
    seed.shutdown().await.expect("shutdown");
    let root = PartitionKey::new(1).expect("root");
    let manifest = support::read_manifest(&backend, index_id).await;
    let undecodable = tree_id_of(&backend, &manifest, &tree_key(0)).await;
    let unsplittable = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    raw_put(
        &backend,
        keys::header_key(index_id, undecodable, root),
        Bytes::from_static(b"junk"),
    )
    .await;
    raw_put(
        &backend,
        keys::record_key(index_id, &Bytes::from(format!("{RECORD_ID_PREFIX}5")))
            .expect("record key"),
        Bytes::from_static(b"junk"),
    )
    .await;

    // Waits until a sweep reports corruption with exactly these identifiers.
    let reported = async |partition: Option<TreeId>| {
        let mut expected = vec![
            ("logical_index_id", index_id.get().to_string()),
            ("error_kind", "corruption".to_owned()),
            ("message", "ktann.fixup failed".to_owned()),
        ];
        if let Some(tree_id) = partition {
            expected.push(("tree_id", tree_id.get().to_string()));
            expected.push(("partition_key", root.get().to_string()));
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while !capture.events().iter().any(|fields| {
            fields.len() == expected.len()
                && expected
                    .iter()
                    .all(|(name, value)| fields.iter().any(|(n, v)| n == name && v == value))
        }) {
            assert!(
                Instant::now() < deadline,
                "missing event {expected:?}; captured: {:?}",
                capture.events()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    capture.clear();
    let runtime = Runtime::new(
        backend.clone(),
        RuntimeConfig::default()
            .with_maintenance(1, 16)
            .and_then(|config| config.with_background_hint_sweep(Some(Duration::from_millis(20))))
            .expect("valid runtime config"),
    )
    .expect("runtime");
    runtime
        .open_index(DIRTY_INDEX_NAME)
        .await
        .expect("open index");
    reported(Some(undecodable)).await;
    reported(Some(unsplittable)).await;
    raw_put(
        &backend,
        keys::manifest_key(index_id),
        Bytes::from_static(b"junk"),
    )
    .await;
    reported(None).await;
    runtime.shutdown().await.expect("shutdown");

    capture.assert_no_canaries(CANARIES);
    capture.assert_labels_bounded();
    capture.assert_trace_fields_bounded();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn telemetry_redaction_and_metric_contract_cover_all_paths() {
    let _serialize = audit_lock().await;
    let capture = capture();
    capture.clear();
    let before_a = capture.metric_counters();

    // Phase A: success paths, budget exhaustion, maintenance settle, and verify.
    let backend = MemoryBackend::with_test_config(TestConfig::default());
    let runtime = Runtime::new(
        backend.clone(),
        RuntimeConfig::default()
            .with_maintenance(2, 16)
            .expect("valid runtime config"),
    )
    .expect("runtime");
    let index = runtime
        .create_index(INDEX_NAME, index_config())
        .await
        .expect("create index");
    runtime.open_index(INDEX_NAME).await.expect("open index");

    for n in 0..3 {
        index.insert(record(n, 7)).await.expect("insert");
    }
    let replaced = index.upsert(record(0, 7)).await.expect("upsert");
    assert!(matches!(replaced, UpsertResult::Replaced));
    let batch_one: Vec<_> = (3..7).map(|n| Mutation::Insert(record(n, 7))).collect();
    assert_eq!(
        index.batch_mutate(batch_one).await.expect("batch 1").len(),
        4
    );
    let batch_two: Vec<_> = (7..21).map(|n| Mutation::Insert(record(n, 7))).collect();
    assert_eq!(
        index.batch_mutate(batch_two).await.expect("batch 2").len(),
        14
    );
    assert!(
        index
            .delete(Bytes::from(format!("{RECORD_ID_PREFIX}9")))
            .await
            .expect("delete")
    );

    let duplicate = index.insert(record(1, 7)).await.expect_err("duplicate");
    assert_eq!(duplicate.kind(), ErrorKind::RecordAlreadyExists);
    let missing = runtime
        .open_index(MISSING_INDEX_NAME)
        .await
        .expect_err("missing index");
    assert_eq!(missing.kind(), ErrorKind::IndexNotFound);

    index
        .get(
            Bytes::from(format!("{RECORD_ID_PREFIX}1")),
            Default::default(),
        )
        .await
        .expect("get")
        .expect("record exists");
    assert!(
        index
            .get(Bytes::from("canary-record-id-absent"), Default::default())
            .await
            .expect("get miss")
            .is_none()
    );
    let batch = index
        .batch_get(
            vec![
                Bytes::from(format!("{RECORD_ID_PREFIX}2")),
                Bytes::from("canary-record-id-absent"),
            ],
            Default::default(),
        )
        .await
        .expect("batch get");
    assert_eq!(batch.len(), 2);

    // Wait for demand-driven maintenance to split (both atomic leaf splits and
    // multi-step internal split once leaf count exceeds internal max=4) and
    // settle all 20 live records.
    audit::settle(&index, &backend, 20).await;

    // Two filtered searches exercise exact leaf filtering + cache miss/hit; the tight
    // budget search deterministically exhausts `visited_partitions`.
    index
        .search(search_request(3))
        .await
        .expect("settled search");
    index
        .search(search_request(3))
        .await
        .expect("cached search");
    let constrained = SearchRequest::new([1.0_f32, 0.5], 3)
        .expect("valid request")
        .with_options(
            SearchOptions::default()
                .with_visited_partitions(1)
                .expect("valid budget"),
        );
    let tight = index.search(constrained).await.expect("constrained search");
    assert!(tight.exhausted.visited_partitions);

    let report = verify(&index).await;
    assert!(
        report.complete,
        "healthy index verifies complete: {report:?}"
    );
    runtime.shutdown().await.expect("shutdown");

    // --- Phase A exact counter delta assertions ---
    let after_a = capture.metric_counters();
    let bumped = |name: &str, labels: &[(&str, &str)]| delta(&before_a, &after_a, name, labels);

    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "create_index"), ("outcome", "ok")]
        ),
        1
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "open_index"), ("outcome", "ok")]
        ),
        1
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "open_index"), ("outcome", "index_not_found")]
        ),
        1
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "insert"), ("outcome", "ok")]
        ),
        3
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[
                ("operation", "insert"),
                ("outcome", "record_already_exists")
            ]
        ),
        1
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "upsert"), ("outcome", "ok")]
        ),
        1
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "delete"), ("outcome", "ok")]
        ),
        1
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "batch_mutate"), ("outcome", "ok")]
        ),
        2
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "get"), ("outcome", "ok")]
        ),
        2
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "batch_get"), ("outcome", "ok")]
        ),
        1
    );
    assert_eq!(
        bumped(
            "ktann.operation.total",
            &[("operation", "verify"), ("outcome", "ok")]
        ),
        1
    );
    assert!(
        bumped(
            "ktann.operation.total",
            &[("operation", "search"), ("outcome", "ok")]
        ) >= 3
    );
    assert_eq!(
        bumped(
            "ktann.search.budget.exhausted",
            &[("dimension", "scanned_tree_keys")]
        ),
        0
    );
    assert_eq!(
        bumped(
            "ktann.search.budget.exhausted",
            &[("dimension", "visited_partitions")]
        ),
        1
    );
    assert!(bumped("ktann.fixup.admission", &[("outcome", "enqueued")]) >= 1);
    assert!(bumped("ktann.fixup.execution", &[("outcome", "settled")]) >= 1);
    assert!(
        bumped(
            "ktann.write.attempts",
            &[("operation", "batch_mutate"), ("outcome", "committed")]
        ) >= 2
    );
    assert_eq!(
        bumped(
            "ktann.write.attempts",
            &[("operation", "insert"), ("outcome", "failed")]
        ),
        1
    );
    assert!(
        bumped(
            "ktann.write.mutations",
            &[("operation", "batch_mutate"), ("outcome", "committed")]
        ) > 0
    );
    assert!(
        bumped(
            "ktann.write.mutation_bytes",
            &[("operation", "batch_mutate"), ("outcome", "committed")]
        ) > 0
    );
    for result in ["exposed", "drained", "completed"] {
        assert!(
            bumped(
                "ktann.fixup.steps",
                &[("kind", "split"), ("result", result)]
            ) >= 1,
            "missing split step {result}"
        );
    }
    assert_eq!(
        bumped("ktann.verify.reports", &[("outcome", "complete")]),
        1
    );
    let cache_lookups: u64 = ["hit", "miss", "stale_miss"]
        .iter()
        .map(|result| {
            bumped(
                "ktann.cache.lookup",
                &[("level", "leaf"), ("result", result)],
            )
        })
        .sum();
    assert!(cache_lookups >= 1, "searches record cache lookups");

    // Phase B: retry, commit-unknown, corruption, and cancellation paths.
    let backend = MemoryBackend::with_test_config(TestConfig::default());
    let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
        .expect("runtime");
    let dirty = runtime
        .create_index(DIRTY_INDEX_NAME, index_config())
        .await
        .expect("create dirty index");
    for n in 12..14 {
        dirty.insert(record(n, 3)).await.expect("insert");
    }

    backend.push_fault(CommitFault::Abort).expect("fault");
    dirty
        .insert(record(14, 3))
        .await
        .expect("insert after retry");

    backend
        .push_fault(CommitFault::UnknownApplied)
        .expect("fault");
    let unknown = dirty
        .insert(record(15, 3))
        .await
        .expect_err("unknown outcome");
    assert_eq!(unknown.kind(), ErrorKind::CommitOutcomeUnknown);

    let mut malformed = keys::manifest_key(dirty.logical_index_id());
    malformed.push(0x00);
    raw_put(&backend, malformed, Bytes::from_static(b"garbage")).await;
    let dirty_report = verify(&dirty).await;
    assert_eq!(dirty_report.issues.len(), 1);

    raw_put(
        &backend,
        keys::manifest_key(dirty.logical_index_id()),
        Bytes::from_static(b"garbage"),
    )
    .await;
    assert_eq!(
        dirty
            .search(search_request(2))
            .await
            .expect_err("corrupt search")
            .kind(),
        ErrorKind::Corruption
    );
    assert_eq!(
        dirty
            .get(
                Bytes::from(format!("{RECORD_ID_PREFIX}12")),
                Default::default(),
            )
            .await
            .expect_err("corrupt get")
            .kind(),
        ErrorKind::Corruption
    );
    assert_eq!(
        dirty
            .verify(VerifyOptions::default())
            .await
            .expect_err("corrupt verify")
            .kind(),
        ErrorKind::Corruption
    );

    let cancellable = runtime
        .create_index(CANCEL_INDEX_NAME, index_config())
        .await
        .expect("create cancellable index");
    let token = CancellationToken::new();
    token.cancel();
    assert_eq!(
        cancellable
            .with_operation(OperationOptions::default().with_cancellation(token))
            .search(search_request(2))
            .await
            .expect_err("cancelled search")
            .kind(),
        ErrorKind::Cancelled
    );
    assert_eq!(
        cancellable
            .with_operation(OperationOptions::default().with_deadline(Instant::now()))
            .search(search_request(2))
            .await
            .expect_err("expired search")
            .kind(),
        ErrorKind::DeadlineExceeded
    );
    runtime.shutdown().await.expect("shutdown");

    // --- Privacy & allowlist audit across all captured metrics and traces ---
    capture.assert_no_canaries(CANARIES);
    capture.assert_labels_bounded();
    capture.assert_trace_fields_bounded();

    // --- Documented histogram, gauge, failure-outcome, and trace presence ---
    let series = capture.metric_labels();
    for (operation, outcome) in [
        ("insert", "commit_outcome_unknown"),
        ("search", "corruption"),
        ("get", "corruption"),
        ("verify", "corruption"),
        ("search", "cancelled"),
        ("search", "deadline_exceeded"),
    ] {
        has_series(
            &series,
            "ktann.operation.total",
            &[("operation", operation), ("outcome", outcome)],
        );
    }
    has_series(
        &series,
        "ktann.operation.duration",
        &[("operation", "insert"), ("outcome", "ok")],
    );
    has_series(
        &series,
        "ktann.operation.duration",
        &[("operation", "search"), ("outcome", "ok")],
    );
    has_series(&series, "ktann.write.retries", &[("operation", "insert")]);
    has_series(
        &series,
        "ktann.write.attempts",
        &[("operation", "insert"), ("outcome", "retryable_abort")],
    );
    has_series(
        &series,
        "ktann.write.attempts",
        &[
            ("operation", "insert"),
            ("outcome", "commit_outcome_unknown"),
        ],
    );
    has_series(
        &series,
        "ktann.write.commit.duration",
        &[("operation", "batch_mutate"), ("outcome", "committed")],
    );
    for dimension in [
        "scanned_tree_keys",
        "visited_partitions",
        "exact_rerank_candidates",
    ] {
        has_series(
            &series,
            "ktann.search.budget.usage",
            &[("dimension", dimension)],
        );
    }
    has_series(&series, "ktann.search.leaf_entries", &[]);
    for stage in ["approximate_selection", "exact_reranking"] {
        has_series(&series, "ktann.search.stage.duration", &[("stage", stage)]);
    }
    for stage in ["routing", "prefetch", "apply"] {
        has_series(
            &series,
            "ktann.mutation.stage.duration",
            &[("stage", stage)],
        );
    }
    has_series(
        &series,
        "ktann.cache.lookup",
        &[("level", "leaf"), ("result", "hit")],
    );
    has_series(
        &series,
        "ktann.cache.lookup",
        &[("level", "leaf"), ("result", "miss")],
    );
    has_series(
        &series,
        "ktann.cache.install",
        &[("level", "leaf"), ("result", "installed")],
    );
    has_series(&series, "ktann.cache.bytes", &[]);
    has_series(&series, "ktann.fixup.drain.entries", &[("kind", "split")]);
    assert!(series.iter().any(|(name, _)| name == "ktann.fixup.backlog"));
    has_series(
        &series,
        "ktann.verify.issues",
        &[("kind", "invalid_encoding")],
    );

    let spans = capture.spans();
    let events = capture.events();
    assert!(
        spans.iter().any(|fields| {
            fields
                .iter()
                .any(|(field, value)| field == "operation" && value == "search")
                && fields.iter().any(|(field, _)| field == "logical_index_id")
        }),
        "missing search operation span"
    );
    assert!(
        spans.iter().any(|fields| {
            fields.iter().any(|(field, value)| {
                field == "tree_id"
                    && !value.is_empty()
                    && value.bytes().all(|byte| byte.is_ascii_digit())
            })
        }),
        "missing fixup span with a numeric Tree ID"
    );
    for error_kind in ["commit_outcome_unknown", "corruption"] {
        assert!(
            events.iter().any(|fields| {
                fields
                    .iter()
                    .any(|(field, value)| field == "error_kind" && value == error_kind)
            }),
            "missing failure event with error_kind {error_kind}"
        );
    }
    assert!(
        events.iter().any(|fields| {
            fields
                .iter()
                .any(|(field, value)| field == "operation" && value == "insert")
                && fields.iter().any(|(field, _)| field == "attempt")
        }),
        "missing retry event"
    );
}
