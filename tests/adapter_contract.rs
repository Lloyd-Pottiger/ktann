//! Shared adapter bulk-load, graph-update, and oracle ground-truth verification.

#[path = "support/bulk_load_adapter.rs"]
mod bulk_load_adapter;
#[path = "support/fixtures.rs"]
mod fixtures;
#[path = "support/oracle.rs"]
#[allow(dead_code)]
mod oracle;

use std::collections::BTreeSet;

use bulk_load_adapter::graph_history;
use bytes::Bytes;
use ktann::api::Metric;
use ktann_memory::{MemoryBackend, test_support::CommitFault};
fn backend() -> MemoryBackend {
    let mut config = ktann_memory::test_support::TestConfig::default();
    config.hard_limits.max_key_bytes = 10_000;
    config.hard_limits.max_value_bytes = 100_000;
    MemoryBackend::with_test_config(config)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn memory_graph_updates_and_commit_recovery() {
    let root = tempfile::tempdir().unwrap();
    let backend = backend();
    bulk_load_adapter::exercise(|| backend.clone(), root.path()).await;
    for (name, fault) in [
        ("abort", CommitFault::Abort),
        ("unknown-applied", CommitFault::UnknownApplied),
        ("unknown-not-applied", CommitFault::UnknownNotApplied),
    ] {
        let backend = self::backend();
        bulk_load_adapter::exercise_updates(
            &|| backend.clone(),
            &root.path().join(name),
            &|_, attempt| {
                if attempt == 0 {
                    backend.push_fault(fault).unwrap();
                }
            },
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_maintenance_commit_faults() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownApplied,
        CommitFault::UnknownNotApplied,
    ] {
        let backend = self::backend();
        graph_history::exercise(|| backend.clone(), &|phase, attempt| {
            if phase == "topology-finished" {
                backend.set_fault_plan(Vec::new()).unwrap();
            } else if attempt == 0 {
                backend.push_fault(fault).unwrap();
            }
        })
        .await;
    }
}

#[test]
fn siftsmall_ground_truth_matches_oracle() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/datadriven/data");
    let base = fixtures::read_vectors(&directory, "siftsmall_base.fvecs");
    let queries = fixtures::read_vectors(&directory, "siftsmall_query.fvecs");
    let ground_truth = fixtures::read_ivecs(&directory, "siftsmall_groundtruth.ivecs");
    let ids: Vec<_> = (0..base.len())
        .map(|id| Bytes::from(format!("r{id:06}")))
        .collect();
    assert_eq!(ground_truth.len(), queries.len());

    // Twenty queries keep the brute-force cost bounded in debug builds while
    // any systematic distance error would surface in the first one.
    for (ordinal, (query, expected)) in queries.iter().zip(&ground_truth).enumerate().take(20) {
        assert_eq!(expected.len(), 100, "query {ordinal} ground truth width");
        let truth = oracle::truth_vectors(&ids, &base, Metric::L2, query, 100);
        let predicted: BTreeSet<&Bytes> = truth.iter().map(|(id, _)| id).collect();
        assert_eq!(predicted.len(), 100, "query {ordinal} oracle width");
        for neighbor in expected {
            let index = usize::try_from(*neighbor).expect("non-negative neighbor index");
            let id = &ids[index];
            assert!(
                predicted.contains(id),
                "query {ordinal}: oracle top-100 missed published neighbor {neighbor}"
            );
        }
    }
}
