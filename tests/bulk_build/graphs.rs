//! Writable graph publication, resource budget, and mutation tests through public entrypoints.

use std::fs;

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkBuildStatus, BulkWorkerOptions, DataType, ErrorKind, FieldSchema,
    GetOptions, IndexConfig, LocalGraphConfig, Metric, Mutation, MutationOutcome, PartitionKey,
    Record, RoutingMode, SearchOptions, SearchRequest, UpsertResult, Value,
};
use ktann::bulk::InputSnapshot;
use ktann::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann_memory::MemoryBackend;

use crate::common::{assert_verified, config, construction_options, record, runtime};

fn worker(dir: &tempfile::TempDir) -> BulkWorkerOptions {
    let root = dir.path().join("work");
    fs::create_dir(&root).unwrap();
    BulkWorkerOptions::new().with_workspace(root).unwrap()
}

/// Records whose `leaf-max = 2` Bulk Build layout places `>= GRAPH_MIN_NODES`
/// leaves under one root, so the root persists a local graph.
const GRAPH_RECORDS: u64 = 2_560;

fn graph_bearing_config(metric: Metric) -> IndexConfig {
    IndexConfig::new(3, metric)
        .unwrap()
        .with_leaf_partition_entries(1, 2)
        .and_then(|config| config.with_internal_partition_entries(64, 2048))
        .unwrap()
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).unwrap(),
            FieldSchema::new("name", DataType::String).unwrap(),
        ])
        .unwrap()
        .with_local_graph(LocalGraphConfig::new(4, 32, [1; 32]).unwrap())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_publication_preserves_membership_and_supports_mutations() {
    // Cover empty and singleton forests once alongside unrefined (0) and refined (2)
    // multi-partition forests across all three distance metrics.
    for (metric, rounds, count) in [
        (Metric::L2, 0_u8, 0_u64),
        (Metric::L2, 0, 1),
        (Metric::L2, 0, 73),
        (Metric::L2, 2, 73),
        (Metric::Cosine, 2, 73),
        (Metric::InnerProduct, 2, 73),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let backend = MemoryBackend::new();
        let runtime = runtime(backend.clone());
        let config =
            config(metric, true).with_local_graph(LocalGraphConfig::new(2, 8, [9; 32]).unwrap());
        let input = InputSnapshot::create(
            &dir.path().join("source"),
            config,
            1 << 20,
            (0..count).map(|id| Ok(record(id))),
        )
        .unwrap();
        let request = construction_options()
            .with_refinement_rounds(rounds)
            .unwrap();
        let job = runtime
            .start_bulk_build("graph", &input, request)
            .await
            .unwrap();
        assert_eq!(
            runtime.open_index("graph").await.unwrap_err().kind(),
            ErrorKind::IndexBuilding
        );
        let options = worker(&dir);
        job.run_worker(options.clone()).await.unwrap();
        assert!(matches!(
            job.status().await.unwrap(),
            BulkBuildStatus::Loaded { .. }
        ));
        // Accepted Serving bytes survive loss of the source and a worker takeover.
        fs::remove_dir_all(dir.path().join("source")).unwrap();
        job.run_worker(options.clone()).await.unwrap();
        let index = job.complete(options.clone()).await.unwrap();
        assert_verified(&index, Some(count)).await;
        // All internal partitions here have <= 4 children (< GRAPH_MIN_NODES),
        // so zero GraphDescriptor or GraphChunk keys may be persisted.
        let mut raw = backend.begin_read().await.unwrap();
        let page = raw
            .scan(
                &keys::index_range(index.logical_index_id()),
                ScanLimits {
                    item_limit: 10_000,
                    byte_limit: 16 << 20,
                },
            )
            .await
            .unwrap();
        for item in page.items() {
            let decoded = keys::decode_key(&[DataType::String, DataType::I64], item.key()).unwrap();
            assert!(
                !matches!(
                    decoded,
                    LogicalKey::GraphDescriptor { .. } | LogicalKey::GraphChunk { .. }
                ),
                "below-threshold internal partition must not persist graph key: {decoded:?}"
            );
        }
        drop(raw);
        assert!(index.batch_mutate(Vec::new()).await.unwrap().is_empty());
        assert!(!index.delete(Bytes::from_static(b"missing")).await.unwrap());
        index.insert(record(999)).await.unwrap();
        let replacement = Record::new(
            record(999).id().clone(),
            vec![3.0, 4.0, 5.0],
            vec![Value::I64(1), Value::string("replacement").unwrap()],
        )
        .unwrap();
        assert_eq!(
            index.upsert(replacement).await.unwrap(),
            UpsertResult::Replaced
        );
        assert_eq!(
            index
                .get(record(999).id().clone(), GetOptions::default())
                .await
                .unwrap()
                .unwrap()
                .vector(),
            &[3.0, 4.0, 5.0]
        );
        assert!(index.delete(record(999).id().clone()).await.unwrap());
        let outcomes = index
            .batch_mutate(vec![
                Mutation::Insert(record(1000)),
                Mutation::Upsert(record(1001)),
                Mutation::Delete(Bytes::from_static(b"missing")),
            ])
            .await
            .unwrap();
        assert_eq!(
            outcomes,
            vec![
                MutationOutcome::Inserted,
                MutationOutcome::Upserted { replaced: false },
                MutationOutcome::Deleted { existed: false },
            ]
        );
        let index = runtime.open_index("graph").await.unwrap();
        assert_eq!(
            index
                .get(record(1000).id().clone(), GetOptions::default())
                .await
                .unwrap()
                .unwrap()
                .vector(),
            record(1000).vector()
        );
        assert_verified(&index, Some(count + 2)).await;
        for mode in [RoutingMode::Exact, RoutingMode::PartitionLocalHnsw] {
            let result = index
                .search(
                    SearchRequest::new(vec![1.0, 1.0, 1.0], 100)
                        .unwrap()
                        .with_options(
                            SearchOptions::default()
                                .with_leaf_beam_size(100)
                                .unwrap()
                                .with_routing_mode(mode),
                        ),
                )
                .await
                .unwrap();
            assert_eq!(result.hits.len(), count as usize + 2);
            assert!(result.hits.iter().any(|hit| hit.id() == record(1000).id()));
            assert!(result.hits.iter().any(|hit| hit.id() == record(1001).id()));
        }
        assert_eq!(
            runtime
                .open_index("graph")
                .await
                .unwrap()
                .logical_index_id(),
            index.logical_index_id()
        );
        assert_eq!(
            job.complete(options).await.unwrap().logical_index_id(),
            index.logical_index_id()
        );
        runtime.drop_index("graph").await.unwrap();
        runtime.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_preparation_failure_is_terminal_hidden_and_identity_bound() {
    for refinement in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let runtime = runtime(MemoryBackend::new());
        let config = graph_bearing_config(Metric::L2);
        let input = InputSnapshot::create(
            &dir.path().join("source"),
            config,
            1 << 20,
            (0..GRAPH_RECORDS).map(|id| Ok(record(id))),
        )
        .unwrap();
        let request = construction_options()
            .with_refinement_rounds(if refinement { 2 } else { 0 })
            .unwrap();
        let job = runtime
            .start_bulk_build("graph", &input, request)
            .await
            .unwrap();
        let different = request
            .with_refinement_rounds(if refinement { 0 } else { 2 })
            .unwrap();
        assert!(
            runtime
                .start_bulk_build("graph", &input, different)
                .await
                .is_err()
        );
        let options = if refinement {
            worker(&dir).with_memory_bytes(1).unwrap()
        } else {
            worker(&dir).with_graph_memory_bytes(1).unwrap()
        };
        assert_eq!(
            job.run_worker(options.clone()).await.unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            job.status().await.unwrap(),
            BulkBuildStatus::Failed {
                kind: ErrorKind::LimitExceeded
            }
        );
        assert_eq!(
            runtime.open_index("graph").await.unwrap_err().kind(),
            ErrorKind::IndexBuilding
        );
        assert_eq!(
            job.run_worker(options).await.unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        job.abort().await.unwrap();
        runtime.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_graph_chunk_in_sealed_backend_fails_closed_before_publish() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let runtime = runtime(memory.clone());
    let config = graph_bearing_config(Metric::L2);
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config,
        1 << 20,
        (0..GRAPH_RECORDS).map(|id| Ok(record(id))),
    )
    .unwrap();
    let job = runtime
        .start_bulk_build(
            "graph",
            &input,
            construction_options().with_refinement_rounds(0).unwrap(),
        )
        .await
        .unwrap();
    let options = worker(&dir).with_validate_before_activate(true);
    job.run_worker(options.clone()).await.unwrap();
    let mut txn = memory.begin_write().await.unwrap();
    let tree = TreeKey::encode(&[], &[]).unwrap();
    txn.delete(Bytes::from(keys::graph_chunk_key(
        job.logical_index_id(),
        &tree,
        PartitionKey::new(1).unwrap(),
        0,
    )))
    .await
    .unwrap();
    txn.commit().await.unwrap();
    assert_eq!(
        job.complete(options).await.unwrap_err().kind(),
        ErrorKind::Corruption
    );
    assert_eq!(
        runtime.open_index("graph").await.unwrap_err().kind(),
        ErrorKind::IndexBuilding
    );
    job.abort().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn high_parallelism_single_tree_graph_build_uses_full_worker_budget() {
    let dir = tempfile::tempdir().unwrap();
    let backend = MemoryBackend::new();
    let runtime = runtime(backend.clone());
    // Single unkeyed 32D tree spanning two segments and two ID buckets (`16,500 > 16,384`)
    // with `>= GRAPH_MIN_NODES` leaves under one root internal node. Under
    // static `graph_memory_bytes / (tree_conc * graph_threads)` subdivision with
    // `parallelism = 16`, a `2 MiB` ceiling collapsed to `128 KiB`/thread and failed with
    // `LimitExceeded`. Dynamic `GraphMemoryBudget` grants the root partition up to the full
    // ceiling while keeping total concurrent graph memory bounded.
    let dim = 32;
    let config = IndexConfig::new(dim, Metric::Cosine)
        .unwrap()
        .with_leaf_partition_entries(4, 12)
        .unwrap()
        .with_internal_partition_entries(64, 4096)
        .unwrap()
        .with_local_graph(LocalGraphConfig::new(16, 16, [7; 32]).unwrap());
    let count: u64 = 16_500;
    let mut vec_buf = vec![0.0_f32; dim];
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        config,
        1 << 30,
        (0..count).map(|id| {
            let bucket = (id as usize) % dim;
            vec_buf.fill(0.01);
            vec_buf[bucket] = 1.0 + ((id / dim as u64) as f32) * 0.001;
            Ok(Record::new(
                Bytes::from(format!("r{id:08}")),
                vec_buf.clone(),
                Vec::new(),
            )
            .unwrap())
        }),
    )
    .unwrap();
    let job = runtime
        .start_bulk_build(
            "single_tree_graph_budget",
            &input,
            BulkBuildOptions::new()
                .with_sample_items(1024)
                .unwrap()
                .with_refinement_rounds(0)
                .unwrap(),
        )
        .await
        .unwrap();
    let options = worker(&dir)
        .with_parallelism(16)
        .unwrap()
        .with_graph_memory_bytes(2 * 1024 * 1024)
        .unwrap()
        .with_memory_bytes(512 * 1024 * 1024)
        .unwrap();
    let index = job.complete(options).await.unwrap();
    assert_verified(&index, Some(count)).await;
    // Confirm the single root internal partition actually built and persisted a local graph.
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let mut raw = backend.begin_read().await.unwrap();
    assert!(
        raw.get(Bytes::from(keys::graph_descriptor_key(
            index.logical_index_id(),
            &tree,
            PartitionKey::new(1).unwrap(),
        )))
        .await
        .unwrap()
        .is_some(),
        "root internal partition must persist a GraphDescriptor"
    );
    drop(raw);
    runtime.shutdown().await.unwrap();
}
