//! Writable graph publication and operation capabilities through public entrypoints.
use super::*;
use ktann::api::{
    BulkBuildOptions, BulkBuildStatus, BulkWorkerOptions, LocalGraphConfig, SearchRequest,
};

fn worker(dir: &tempfile::TempDir) -> BulkWorkerOptions {
    let root = dir.path().join("work");
    fs::create_dir(&root).unwrap();
    BulkWorkerOptions::new().with_workspace(root).unwrap()
}

fn graph_bearing_config(metric: Metric) -> IndexConfig {
    IndexConfig::new(3, metric)
        .unwrap()
        .with_leaf_partition_entries(1, 2)
        .and_then(|config| config.with_internal_partition_entries(64, 128))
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
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        // Empty and singleton forests have no internal graph. Cover their lifecycle
        // once per refinement mode; exercise graph-bearing forests for every metric.
        let counts: &[u64] = if metric == Metric::L2 {
            &[0, 1, 73]
        } else {
            &[73]
        };
        for rounds in [0_u8, 2] {
            for &count in counts {
                let dir = tempfile::tempdir().unwrap();
                let backend = MemoryBackend::new();
                let runtime = runtime(backend.clone());
                let config = config(metric, true)
                    .with_local_graph(LocalGraphConfig::new(2, 8, [9; 32]).unwrap());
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
                let verification = index.verify(VerifyOptions::default()).await.unwrap();
                assert!(
                    verification.complete && verification.issues.is_empty(),
                    "{:?}",
                    verification.issues
                );
                assert_eq!(verification.objects.vector_records, count);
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
                    let decoded =
                        keys::decode_key(&[DataType::String, DataType::I64], item.key()).unwrap();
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
                    ktann::api::UpsertResult::Replaced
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
                        ktann::api::MutationOutcome::Inserted,
                        ktann::api::MutationOutcome::Upserted { replaced: false },
                        ktann::api::MutationOutcome::Deleted { existed: false },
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
                let verification = index.verify(VerifyOptions::default()).await.unwrap();
                assert!(
                    verification.complete && verification.issues.is_empty(),
                    "{verification:?}"
                );
                assert_eq!(verification.objects.vector_records, count + 2);
                for mode in [
                    ktann::api::RoutingMode::Exact,
                    ktann::api::RoutingMode::PartitionLocalHnsw { ef_search: 64 },
                ] {
                    let result = index
                        .search(
                            SearchRequest::new(vec![1.0, 1.0, 1.0], 100)
                                .unwrap()
                                .with_options(
                                    ktann::api::SearchOptions::default()
                                        .with_leaf_beam_size(100)
                                        .unwrap()
                                        .with_routing_mode(mode)
                                        .unwrap(),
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
            (0..160).map(|id| Ok(record(id))),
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
        (0..160).map(|id| Ok(record(id))),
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
    let tree = ktann::storage::keys::TreeKey::encode(&[], &[]).unwrap();
    txn.delete(Bytes::from(keys::graph_chunk_key(
        job.logical_index_id(),
        &tree,
        ktann::api::PartitionKey::new(1).unwrap(),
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
    let runtime = runtime(backend);
    // Single unkeyed 512D tree with ~5,500–6,000 leaves under one root internal node
    // and multiple ID buckets (`id_buckets = 2`). Under static `graph_memory_bytes /
    // (tree_conc * graph_threads)` subdivision, `32 MiB` with `parallelism = 16`
    // collapsed to `16 MiB` per thread and failed with `LimitExceeded` (`min_need
    // ≈ 20+ MiB`). Dynamic `GraphMemoryBudget` grants the root partition up to the
    // full `32 MiB` ceiling while keeping total concurrent graph memory bounded.
    let dim = 512;
    let config = IndexConfig::new(dim, Metric::Cosine)
        .unwrap()
        .with_leaf_partition_entries(2, 4)
        .unwrap()
        .with_internal_partition_entries(64, 16_384)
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
        .with_graph_memory_bytes(32 * 1024 * 1024)
        .unwrap()
        .with_memory_bytes(512 * 1024 * 1024)
        .unwrap();
    let index = job.complete(options).await.unwrap();
    let verification = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        verification.complete && verification.issues.is_empty(),
        "{:?}",
        verification.issues
    );
    assert_eq!(verification.objects.vector_records, count);
    runtime.shutdown().await.unwrap();
}
