//! Real-adapter routing comparisons use one persisted immutable fixture.
#![cfg(feature = "rocksdb")]
use serde_json::{Value, json};
use std::path::Path;
use std::process::{Command, Output};

fn run(root: &Path, label: &str, beam: u32, reuse: bool) -> Output {
    let experiment = json!({"build_memory_bytes": 33554432});
    Command::new(env!("CARGO_BIN_EXE_ktann-bench"))
        .args([
            "run",
            "--backend",
            "rocksdb",
            "--profile",
            "smoke",
            "--scenario",
            "quality-routing-smoke",
            "--leaf-beam-size",
            &beam.to_string(),
            "--partition-cache-bytes",
            "0",
            "--warmup-operations",
            "0",
            "--measured-operations",
            "32",
            "--refinement-rounds",
            "0",
            "--routing-experiment",
        ])
        .arg(experiment.to_string())
        .arg("--rocksdb-path")
        .arg(root.join("fixture"))
        .args(["--reuse-index", if reuse { "true" } else { "false" }])
        .arg("--output")
        .arg(root.join(format!("{label}.json")))
        .output()
        .unwrap()
}

#[test]
fn reused_fixture_shares_layout_and_keeps_diagnostics_out_of_measurement() {
    let root = tempfile::tempdir().unwrap();
    let mut fingerprint = None;
    let mut rerank = None;
    for (ordinal, (label, beam)) in [("beam4", 4_u32), ("beam8", 8_u32)].iter().enumerate() {
        let output = run(root.path(), label, *beam, ordinal > 0);
        assert!(
            output.status.success(),
            "{label}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let suite: Value = serde_json::from_slice(
            &std::fs::read(root.path().join(format!("{label}.json"))).unwrap(),
        )
        .unwrap();
        let report = &suite["reports"][0];
        assert_eq!(report["configuration"]["measured_operations"], 32);
        assert_eq!(
            report["configuration"]["routing_experiment"]["build_memory_bytes"],
            33554432
        );
        let budgets = &report["configuration"]["search_budgets"];
        assert_eq!(rerank.get_or_insert_with(|| budgets.clone()), budgets);
        let sweep = &report["measurements"]["values"];
        let identity = &sweep["routing_setup"]["leaf_layout_sha256"];
        assert_eq!(
            fingerprint.get_or_insert_with(|| identity.clone()),
            identity
        );
        assert_eq!(sweep["construction"].is_null(), ordinal > 0);
        if ordinal == 0 {
            let settings = &sweep["construction"]["bulk"];
            assert_eq!(settings["worker_memory_bytes"], 33554432, "{settings}");
            assert_eq!(settings["refinement_rounds"], 0, "{settings}");
        }
        let point = &sweep["points"][0]["measurements"];
        assert_eq!(point["per_query_recall"].as_array().unwrap().len(), 32);
        assert!(point["routing"]["distances"].as_u64().unwrap() > 0);
        let diagnostics = &point["quality_diagnostics"];
        assert_eq!(diagnostics["queries"].as_array().unwrap().len(), 8);
        for quality in diagnostics["queries"].as_array().unwrap() {
            let truth_leaves = quality["truth_leaves"].as_array().unwrap();
            assert!(!truth_leaves.is_empty());
            let scanned = truth_leaves
                .iter()
                .filter(|leaf| leaf["scanned"] == true)
                .count();
            let returned = truth_leaves
                .iter()
                .filter(|leaf| leaf["returned"] == true)
                .count();
            assert_eq!(
                scanned as f64 / truth_leaves.len() as f64,
                quality["true_neighbor_leaf_coverage"].as_f64().unwrap()
            );
            assert_eq!(
                returned as f64 / truth_leaves.len() as f64,
                quality["final_recall"].as_f64().unwrap()
            );
            for leaf in truth_leaves {
                assert!(leaf["entries"].as_u64().unwrap() > 0);
            }
            let values: Vec<f64> = [
                "true_neighbor_leaf_coverage",
                "rerank_candidate_coverage",
                "final_recall",
            ]
            .iter()
            .map(|name| quality[name].as_f64().unwrap())
            .collect();
            assert!(
                values.windows(2).all(|pair| pair[0] >= pair[1]),
                "{quality}"
            );
        }
    }
}

#[test]
fn rejects_invalid_experiment_before_backend_setup() {
    for config in [
        r#"{"routing_working_bytes":0}"#,
        r#"{"build_memory_bytes":0}"#,
        r#"{"sample_items":1}"#,
        r#"{"build_scratch_bytes":0}"#,
        r#"{"unknown":1}"#,
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_ktann-bench"))
            .args([
                "run",
                "--backend",
                "rocksdb",
                "--scenario",
                "quality-routing-smoke",
                "--routing-experiment",
                config,
            ])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{config}");
        assert!(!String::from_utf8_lossy(&output.stderr).contains("dataset load started"));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn leaf_layout_fingerprint_supports_sparse_bit_partitioned_keys_and_single_leaf_root() {
    use std::sync::Arc;

    use bytes::Bytes;
    use ktann::api::{
        BulkBuildOptions, BulkWorkerOptions, IndexConfig, Metric, Record, RuntimeConfig,
        SearchOptions, SearchRequest,
    };
    use ktann::runtime::Runtime;
    use ktann_rocksdb::{BackendNamespace, RocksDbBackend};

    let dir = tempfile::tempdir().unwrap();
    let mut options = rocksdb::Options::default();
    options.create_if_missing(true);
    let database = Arc::new(ktann_rocksdb::open_database(&options, dir.path().join("db")).unwrap());
    let backend =
        RocksDbBackend::new(database, BackendNamespace::new("fingerprint").unwrap()).unwrap();
    let runtime = Runtime::new(
        backend,
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();

    // 1. Single-leaf root (`tree.root()` is level 1 with no `ChildEntry`).
    let single_cfg = IndexConfig::new(4, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(2, 8)
        .unwrap();
    let single_records: Arc<Vec<Record>> = Arc::new(
        (0..4_u32)
            .map(|i| {
                Record::new(
                    Bytes::copy_from_slice(&i.to_be_bytes()),
                    vec![i as f32, 1.0, 0.0, 0.0],
                    vec![],
                )
                .unwrap()
            })
            .collect(),
    );
    let single_job = runtime
        .start_bulk_build("single", single_cfg, single_records.len() as u64, [1; 32])
        .await
        .unwrap();
    let single_recs = Arc::clone(&single_records);
    let single_index = single_job
        .complete(
            move || {
                let recs = Arc::clone(&single_recs);
                (0..recs.len()).map(move |i| Ok(recs[i].clone()))
            },
            BulkBuildOptions::new().with_refinement_rounds(0).unwrap(),
            BulkWorkerOptions::new(),
        )
        .await
        .unwrap();
    let single_fp = ktann::benchmark::leaf_layout_fingerprint(&single_index)
        .await
        .unwrap();
    assert_eq!(
        single_fp,
        ktann::benchmark::leaf_layout_fingerprint(&single_index)
            .await
            .unwrap()
    );

    // 2. Multi-shard Bulk Build with bit-partitioned `PartitionKey`s (`high_water >> 262,144`).
    let multi_cfg = IndexConfig::new(4, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(2, 4)
        .unwrap()
        .with_internal_partition_entries(2, 8)
        .unwrap();
    let multi_records: Arc<Vec<Record>> = Arc::new(
        (0..256_u32)
            .map(|i| {
                Record::new(
                    Bytes::copy_from_slice(&i.to_be_bytes()),
                    vec![(i % 16) as f32, (i / 16) as f32, (i % 5) as f32, 1.0],
                    vec![],
                )
                .unwrap()
            })
            .collect(),
    );
    let multi_job = runtime
        .start_bulk_build("multi", multi_cfg, multi_records.len() as u64, [2; 32])
        .await
        .unwrap();
    let multi_recs = Arc::clone(&multi_records);
    let work = dir.path().join("work");
    std::fs::create_dir(&work).unwrap();
    let multi_index = multi_job
        .complete(
            move || {
                let recs = Arc::clone(&multi_recs);
                (0..recs.len()).map(move |i| Ok(recs[i].clone()))
            },
            BulkBuildOptions::new()
                .with_sample_items(256)
                .unwrap()
                .with_refinement_rounds(0)
                .unwrap(),
            BulkWorkerOptions::new()
                .with_memory_bytes(32 * 1024)
                .unwrap()
                .with_workspace(work)
                .unwrap(),
        )
        .await
        .unwrap();

    // Confirm multi-shard bit-partitioned leaves exceed the old dense-slot ceiling (`262,144`).
    let (_, diagnostics) = ktann::benchmark::search_diagnostics(
        &multi_index,
        SearchRequest::new(vec![0.0, 0.0, 0.0, 1.0], 10)
            .unwrap()
            .with_options(SearchOptions::default().with_leaf_beam_size(128).unwrap()),
        Vec::new(),
    )
    .await
    .unwrap();
    assert!(
        diagnostics.leaves.iter().any(|pk| pk.get() > 262_144),
        "expected sparse bit-partitioned leaf PartitionKey > 262,144, got {:?}",
        diagnostics.leaves
    );

    let multi_fp = ktann::benchmark::leaf_layout_fingerprint(&multi_index)
        .await
        .unwrap();
    assert_eq!(
        multi_fp,
        ktann::benchmark::leaf_layout_fingerprint(&multi_index)
            .await
            .unwrap()
    );

    runtime.shutdown().await.unwrap();
}
