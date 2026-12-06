//! Real-adapter persistence, reopen recovery, and update checks for sharded Bulk Build.

use std::path::Path;

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkBuildStatus, BulkWorkerOptions, DataType, ErrorKind, FieldId,
    FieldSchema, IndexConfig, Metric, Record, RuntimeConfig, Value,
};
use ktann::bulk::InputSnapshot;
use ktann::runtime::Runtime;
use ktann::storage::backend::Backend;

#[path = "graph_updates.rs"]
mod graph_updates;

#[path = "graph_history.rs"]
pub mod graph_history;

/// Exercises worker execution, reopen recovery, verification, and online
/// mutations across real storage adapters.
pub async fn exercise<B: Backend>(backend: impl Fn() -> B, directory: &Path) {
    for (name, graph, metric) in [
        ("ordinary", false, Metric::L2),
        ("graph-l2", true, Metric::L2),
        ("graph-cosine", true, Metric::Cosine),
        ("graph-ip", true, Metric::InnerProduct),
    ] {
        let path = directory.join(name);
        std::fs::create_dir(&path).unwrap();
        exercise_mode(&backend, &path, graph, metric, false, &|_, _| {}).await;
    }
    exercise_updates(&backend, &directory.join("graph-updates"), &|_, _| {}).await;
    graph_history::exercise(&backend, &|_, _| {}).await;
}

/// The same graph-update corpus is used by all adapters; Memory adds commit faults.
pub async fn exercise_updates<B: Backend>(
    backend: &impl Fn() -> B,
    directory: &Path,
    fault: &dyn Fn(&'static str, usize),
) {
    std::fs::create_dir(directory).unwrap();
    exercise_mode(backend, directory, true, Metric::L2, true, fault).await;
}

async fn exercise_mode<B: Backend>(
    backend: &impl Fn() -> B,
    directory: &Path,
    graph: bool,
    metric: Metric,
    updates: bool,
    fault: &dyn Fn(&'static str, usize),
) {
    let dim: usize = if updates { 32 } else { 2 };
    let vector_for = |id: u64| -> Vec<f32> {
        if !updates {
            return vec![id as f32, 1.0];
        }
        if id < 8 {
            let mut v = vec![0.0_f32; dim];
            v[0] = id as f32 * 0.001;
            v[1] = 1.0;
            return v;
        }
        let mut v = Vec::with_capacity(dim);
        let mut state = (id + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for _ in 0..dim {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let coord = (z >> 40) as f32 / (1_u32 << 24) as f32;
            v.push(2.0 + coord * 10.0);
        }
        v
    };
    let config = IndexConfig::new(dim, metric)
        .unwrap()
        .with_leaf_partition_entries(if updates { 1 } else { 4 }, if updates { 2 } else { 16 })
        .and_then(|config| {
            config.with_internal_partition_entries(2, if updates { 4096 } else { 4 })
        })
        .unwrap()
        .with_fields(vec![FieldSchema::new("bucket", DataType::I64).unwrap()])
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0)])
        .unwrap();
    let config = if graph {
        config.with_local_graph(
            ktann::api::LocalGraphConfig::new(
                if updates { 16 } else { 4 },
                if updates { 64 } else { 16 },
                [3; 32],
            )
            .unwrap(),
        )
    } else {
        config.without_local_graph()
    };
    let record_count: u64 = if updates { 4000 } else { 128 };
    let source = InputSnapshot::create(
        &directory.join("source"),
        config,
        2 * 1024 * 1024,
        (0..record_count).map(|id| {
            let bucket = if updates { 0 } else { (id % 2) as i64 };
            Record::new(
                Bytes::copy_from_slice(&id.to_be_bytes()),
                vector_for(id),
                vec![Value::I64(bucket)],
            )
            .and_then(|r| r.with_payload(Bytes::from_static(b"data")))
        }),
    )
    .unwrap();
    let tree = BulkBuildOptions::new().with_sample_items(16).unwrap();
    let runtime = Runtime::new(
        backend(),
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let job = runtime
        .start_bulk_build("bulk-loader", &source, tree)
        .await
        .unwrap();
    let id = job.logical_index_id();
    let root = directory.join("worker");
    std::fs::create_dir(&root).unwrap();
    let worker = BulkWorkerOptions::new()
        .with_workspace(root)
        .unwrap()
        .with_memory_bytes(if updates {
            64 * 1024 * 1024
        } else {
            8 * 1024 // Exercise disk BuildUnit path on real adapters too!
        })
        .unwrap()
        .with_scratch_bytes(32 * 1024 * 1024)
        .unwrap()
        .with_txn_limits(
            if updates { 512 } else { 32 },
            if updates { 256 * 1024 } else { 8192 },
        )
        .unwrap();
    job.run_worker(worker.clone()).await.unwrap();
    runtime.shutdown().await.unwrap();

    let runtime = Runtime::new(
        backend(),
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let reopened = runtime.open_bulk_build("bulk-loader").await.unwrap();
    assert_eq!(reopened.logical_index_id(), id);
    reopened.run_worker(worker.clone()).await.unwrap();
    assert!(matches!(
        reopened.status().await.unwrap(),
        BulkBuildStatus::Loaded { entries } if entries > record_count
    ));
    assert_eq!(
        runtime.open_index("bulk-loader").await.unwrap_err().kind(),
        ErrorKind::IndexBuilding
    );

    let raw = backend();
    let index = reopened.complete(worker.clone()).await.unwrap();
    let verified = index
        .verify(ktann::api::VerifyOptions::default())
        .await
        .unwrap();
    assert!(
        verified.complete && verified.issues.is_empty(),
        "{:?}",
        verified.issues
    );
    assert_eq!(verified.objects.vector_records, record_count);
    if updates {
        graph_updates::exercise(&raw, &index, id, fault).await;
    }

    let mut query_vec = vec![0.0_f32; dim];
    // For InnerProduct over `[id, 1.0]`, `[0.0, 1.0]` ties all 128 vectors at -1.0;
    // `[1.0, 1.0]` gives strictly distinct MIPS scores `-(id + 1.0)`.
    if metric == Metric::InnerProduct && !updates {
        query_vec[0] = 1.0;
    }
    query_vec[1] = 1.0;
    let modes = if graph {
        vec![
            (ktann::api::RoutingMode::Exact, None),
            (
                ktann::api::RoutingMode::PartitionLocalHnsw,
                Some(if updates { 128 } else { 1 }),
            ),
        ]
    } else {
        vec![(ktann::api::RoutingMode::Exact, None)]
    };
    for (mode, ef_search) in modes {
        for _ in 0..2 {
            let mut search_opts = ktann::api::SearchOptions::default().with_routing_mode(mode);
            if let Some(ef_search) = ef_search {
                search_opts = search_opts.with_ef_search(ef_search).unwrap();
            }
            if updates {
                search_opts = search_opts.with_leaf_beam_size(128).unwrap();
            }
            let result = index
                .search(
                    ktann::api::SearchRequest::new(query_vec.clone(), 8)
                        .unwrap()
                        .with_options(search_opts),
                )
                .await
                .unwrap();
            let actual: Vec<_> = result
                .hits
                .iter()
                .map(|hit| {
                    (
                        u64::from_be_bytes(hit.id().as_ref().try_into().unwrap()),
                        hit.distance(),
                    )
                })
                .collect();
            let mut expected: Vec<_> = (0..record_count)
                .map(|id| {
                    let v = vector_for(id);
                    let distance = match metric {
                        Metric::L2 => v
                            .iter()
                            .zip(&query_vec)
                            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                            .sum::<f64>()
                            .sqrt(),
                        Metric::Cosine => {
                            let dot: f64 = v
                                .iter()
                                .zip(&query_vec)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            let norm = v.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
                            1.0 - dot / norm
                        }
                        Metric::InnerProduct => -v
                            .iter()
                            .zip(&query_vec)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum::<f64>(),
                        _ => unreachable!(),
                    };
                    (id, distance)
                })
                .collect();
            expected.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            assert_eq!(actual.len(), 8);
            for (actual, expected) in actual.iter().zip(expected.iter().take(8)) {
                assert_eq!(actual.0, expected.0);
                assert!((actual.1 - expected.1).abs() < 1e-12);
            }
        }
    }

    if graph {
        let id = Bytes::from_static(b"post-publication");
        let mut insert_vec = vec![0.0_f32; dim];
        insert_vec[0] = 0.25;
        insert_vec[1] = 1.0;
        index
            .insert(Record::new(id.clone(), insert_vec, vec![Value::I64(0)]).unwrap())
            .await
            .unwrap();
        let mut upsert_vec = vec![0.0_f32; dim];
        upsert_vec[0] = 0.5;
        upsert_vec[1] = 1.0;
        index
            .upsert(Record::new(id.clone(), upsert_vec, vec![Value::I64(0)]).unwrap())
            .await
            .unwrap();
        assert!(index.delete(id).await.unwrap());
        let report = index
            .verify(ktann::api::VerifyOptions::default())
            .await
            .unwrap();
        assert!(report.complete && report.issues.is_empty());
    }
    assert_eq!(reopened.status().await.unwrap(), BulkBuildStatus::Published);
    runtime.drop_index("bulk-loader").await.unwrap();
    assert_eq!(
        runtime
            .cleanup_bulk_builds(10, None)
            .await
            .unwrap()
            .pending(),
        0
    );
    runtime.shutdown().await.unwrap();
}
