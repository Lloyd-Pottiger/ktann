//! `Index::verify`, `verify_tree`, and `verify_partition` against a local
//! FoundationDB 7.3 cluster.
//!
//! Covers single-snapshot full verification, scoped single-tree and
//! single-partition audits, and `VerifyMode::Quiescent` snapshot renewal.

use std::sync::Arc;

use bytes::Bytes;
use foundationdb::Database;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric, Mutation, PartitionKey, Record,
    RuntimeConfig, Value, VerifyMode, VerifyOptions, merge_verify_shards,
};
use ktann::runtime::Runtime;
use ktann_foundationdb::{BackendNamespace, FoundationDbBackend};

mod support;

use support::{boot_foundationdb, clear_test_keys};

fn config() -> IndexConfig {
    IndexConfig::new(2, Metric::L2)
        .expect("valid config")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("valid field"),
        ])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields")
}

fn record(id: u8) -> Record {
    Record::new(
        Bytes::copy_from_slice(&[b'r', id]),
        Arc::from([f32::from(id), 1.0]),
        vec![Value::I64(i64::from(id % 3))],
    )
    .expect("valid record")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires a local FoundationDB 7.3 client and cluster"]
async fn foundationdb_verify_completes_within_one_snapshot() {
    let _network = boot_foundationdb();
    let cluster_file = std::env::var("FDB_CLUSTER_FILE").ok();
    let backend = FoundationDbBackend::new(
        Database::new(cluster_file.as_deref()).expect("open FoundationDB"),
        BackendNamespace::new("ktann-issue-35-verify").expect("namespace"),
    );
    clear_test_keys(&backend).await;

    let runtime = Runtime::new(
        backend,
        RuntimeConfig::default()
            .with_maintenance(0, 1)
            .expect("valid maintenance config"),
    )
    .expect("runtime");
    let index = runtime
        .create_index("verify", config())
        .await
        .expect("create index");
    index
        .batch_mutate((0..12_u8).map(|id| Mutation::Insert(record(id))).collect())
        .await
        .expect("batch insert");

    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(
        report.complete && report.issues.is_empty(),
        "issues: {:?}",
        report.issues
    );
    assert_eq!(report.objects.vector_records, 12);
    assert_eq!(report.objects.record_locations, 12);
    assert_eq!(report.objects.entries, 12);

    // Scoped single-tree and single-partition audits complete cleanly inside
    // one short FoundationDB snapshot.
    let tree_report = index
        .verify_tree(&[Value::I64(0)], VerifyOptions::default())
        .await
        .expect("verify_tree");
    assert!(
        tree_report.complete && tree_report.issues.is_empty(),
        "tree issues: {:?}",
        tree_report.issues
    );
    assert_eq!(tree_report.topology.trees, 1);
    assert_eq!(tree_report.objects.entries, 4);

    let part_report = index
        .verify_partition(
            &[Value::I64(0)],
            PartitionKey::new(1).expect("nonzero partition key"),
            VerifyOptions::default(),
        )
        .await
        .expect("verify_partition");
    assert!(
        part_report.complete && part_report.issues.is_empty(),
        "partition issues: {:?}",
        part_report.issues
    );
    assert_eq!(part_report.objects.vector_records, 4);
    assert_eq!(part_report.objects.record_locations, 4);
    assert_eq!(part_report.objects.entries, 4);

    // Quiescent mode completes cleanly across multi-page snapshot renewals.
    let quiescent = index
        .verify(VerifyOptions::default().with_mode(VerifyMode::Quiescent))
        .await
        .expect("quiescent verify");
    assert!(
        quiescent.complete && quiescent.issues.is_empty(),
        "quiescent issues: {:?}",
        quiescent.issues
    );
    assert_eq!(quiescent.objects, report.objects);

    // Distributed range-sharded verification matches full verify end-to-end.
    let plan = index
        .plan_verify_shards(&[Bytes::from_static(b"r\x06")], 4)
        .await
        .expect("plan verify shards");
    let mut summaries = Vec::with_capacity(plan.len());
    for range in plan {
        let encoded_range = range.to_bytes().expect("encode range");
        let decoded_range =
            ktann::api::VerifyShardRange::from_bytes(&encoded_range).expect("decode range");
        let summary = index
            .verify_shard(
                decoded_range,
                VerifyOptions::default().with_mode(VerifyMode::Quiescent),
            )
            .await
            .expect("verify shard");
        let encoded_summary = summary.to_bytes().expect("encode summary");
        summaries.push(
            ktann::api::VerifyShardSummary::from_bytes(&encoded_summary).expect("decode summary"),
        );
    }
    let sharded = merge_verify_shards(summaries).expect("merge verify shards");
    assert!(
        sharded.complete && sharded.issues.is_empty(),
        "sharded issues: {:?}",
        sharded.issues
    );
    assert_eq!(sharded.objects, report.objects);
    assert_eq!(sharded.topology, report.topology);

    // A dropped index fails closed rather than auditing a missing Manifest.
    runtime.drop_index("verify").await.expect("drop index");
    let error = index
        .verify(VerifyOptions::default())
        .await
        .expect_err("dropped index");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);

    runtime.shutdown().await.expect("shutdown");

    // The runtime consumed and released its backend; clean up through a
    // fresh handle on the same namespace.
    let cleanup = FoundationDbBackend::new(
        Database::new(cluster_file.as_deref()).expect("reopen database"),
        BackendNamespace::new("ktann-issue-35-verify").expect("namespace"),
    );
    clear_test_keys(&cleanup).await;
}
