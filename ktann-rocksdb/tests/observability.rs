//! RocksDB adapter metric assertions.
//!
//! The adapter emits its blocking-admission and commit observations through
//! the `metrics` facade under the `ktann.*` namespace with only the bounded
//! `backend` and `outcome` labels (design `runtime-operations.md` section 5).

use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use ktann::storage::backend::{Backend, ReadOps, WriteTxn};
use ktann_rocksdb::{BackendNamespace, RocksDbBackend, RocksDbConfig};
use metrics_util::debugging::{DebuggingRecorder, Snapshotter};

mod support;

use support::open_database_with;

fn snapshotter() -> &'static Snapshotter {
    static SNAPSHOTTER: OnceLock<Snapshotter> = OnceLock::new();
    SNAPSHOTTER.get_or_init(|| {
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        recorder.install().expect("global recorder installs once");
        snapshotter
    })
}

/// Captured series as `(name, sorted (label, value) pairs)`.
fn series(snapshotter: &Snapshotter) -> Vec<(String, Vec<(String, String)>)> {
    snapshotter
        .snapshot()
        .into_vec()
        .into_iter()
        .map(|(key, _unit, _description, _value)| {
            let mut labels: Vec<(String, String)> = key
                .key()
                .labels()
                .map(|label| (label.key().to_owned(), label.value().to_owned()))
                .collect();
            labels.sort();
            (key.key().name().to_owned(), labels)
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rocksdb_adapter_emits_bounded_backend_metrics() {
    let snapshotter = snapshotter();
    let directory = tempfile::tempdir().expect("temporary database directory");
    let mut options = rocksdb::Options::default();
    options.create_if_missing(true);
    let mut table = rocksdb::BlockBasedOptions::default();
    table.disable_cache();
    options.set_block_based_table_factory(&table);
    let database = open_database_with(&directory.path().join("database"), &options);
    let backend = Arc::new(RocksDbBackend::with_config(
        database.clone(),
        BackendNamespace::new("ktann-observability").expect("namespace"),
        RocksDbConfig::default()
            .with_blocking_resource_limit(1)
            .expect("limit 1"),
    ));

    let mut write = backend.begin_write().await.expect("begin write");
    write
        .put(Bytes::from_static(b"key"), Bytes::from_static(b"value"))
        .await
        .expect("put");
    write.commit().await.expect("commit");
    database.flush().expect("flush");

    // Drive concurrent blocking reads and writes against a 1-permit pool so
    // `ktann.backend.blocking.wait` (recorded only on contended waits) is
    // reliably observed alongside `blocking.held` and `commit`.
    let mut handles = Vec::new();
    for i in 0..8_u32 {
        let backend = Arc::clone(&backend);
        handles.push(tokio::spawn(async move {
            for round in 0..4_u32 {
                let mut read = backend.begin_read().await.expect("begin read");
                assert_eq!(
                    read.get(Bytes::from_static(b"key"))
                        .await
                        .expect("snapshot get"),
                    Some(Bytes::from_static(b"value")),
                );
                drop(read);
                let mut w = backend.begin_write().await.expect("begin write");
                w.put(
                    Bytes::from(format!("w/{i}/{round}")),
                    Bytes::from_static(b"v"),
                )
                .await
                .expect("put");
                w.commit().await.expect("commit");
            }
        }));
    }
    for handle in handles {
        handle.await.expect("task completes");
    }
    Arc::try_unwrap(backend)
        .expect("sole owner")
        .shutdown()
        .await;

    let series = series(snapshotter);
    let expected: &[(&str, &[(&str, &str)])] = &[
        (
            "ktann.backend.commit",
            &[("backend", "rocksdb"), ("outcome", "committed")],
        ),
        ("ktann.backend.blocking.wait", &[("backend", "rocksdb")]),
        ("ktann.backend.blocking.held", &[("backend", "rocksdb")]),
    ];
    for (name, expected_labels) in expected {
        let mut sorted: Vec<(String, String)> = expected_labels
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect();
        sorted.sort();
        assert!(
            series
                .iter()
                .any(|(series_name, labels)| series_name == name && *labels == sorted),
            "missing series {name} with labels {expected_labels:?}; captured: {series:?}"
        );
    }
    // Every emitted label stays within the documented allowlist.
    for (name, labels) in &series {
        assert!(name.starts_with("ktann."), "metric {name} leaves namespace");
        for (key, value) in labels {
            let bounded = match key.as_str() {
                "backend" => value == "rocksdb",
                "outcome" => matches!(
                    value.as_str(),
                    "committed" | "retryable" | "unknown" | "failed"
                ),
                _ => false,
            };
            assert!(bounded, "metric {name} has unbounded label {key}={value}");
        }
    }
}
