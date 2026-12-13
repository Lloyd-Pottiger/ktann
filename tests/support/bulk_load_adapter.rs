//! Real-adapter persistence, reopen recovery, and update checks for sharded Bulk Build.

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkBuildStatus, BulkWorkerOptions, DataType, ErrorKind, FieldId,
    FieldSchema, IndexConfig, Metric, Record, RuntimeConfig, Value,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::Backend;

#[path = "bulk_driver.rs"]
pub mod bulk_driver;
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
    let records: Arc<Vec<Record>> = Arc::new(
        (0..record_count)
            .map(|id| {
                let bucket = if updates { 0 } else { (id % 2) as i64 };
                Record::new(
                    Bytes::copy_from_slice(&id.to_be_bytes()),
                    vector_for(id),
                    vec![Value::I64(bucket)],
                )
                .and_then(|r| r.with_payload(Bytes::from_static(b"data")))
                .unwrap()
            })
            .collect(),
    );
    let tree = BulkBuildOptions::new().with_sample_items(16).unwrap();
    let runtime = Runtime::new(
        backend(),
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let job = runtime
        .start_bulk_build("bulk-loader", config, record_count, [7; 32])
        .await
        .unwrap();
    let id = job.logical_index_id();
    let root = directory.join("worker");
    std::fs::create_dir(&root).unwrap();
    let worker = BulkWorkerOptions::new()
        .with_workspace(root.clone())
        .unwrap()
        .with_memory_bytes(if updates {
            64 * 1024 * 1024
        } else {
            8 * 1024 // Exercise the spill path on real adapters too.
        })
        .unwrap()
        .with_scratch_bytes(32 * 1024 * 1024)
        .unwrap()
        .with_txn_limits(
            if updates { 512 } else { 32 },
            if updates { 256 * 1024 } else { 8192 },
        )
        .unwrap();
    // An engine runs every unit, then its driver crashes before publication.
    let engine = bulk_driver::Engine {
        workers: vec![job.clone()],
        records: Arc::clone(&records),
        build_options: tree,
        options: vec![worker.clone()],
    };
    let (prepared, grant, receipts) = engine.load(bulk_driver::Faults::default()).await.unwrap();
    runtime.shutdown().await.unwrap();

    let runtime = Runtime::new(
        backend(),
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let reopened = runtime.open_bulk_build("bulk-loader").await.unwrap();
    assert_eq!(reopened.logical_index_id(), id);
    assert_eq!(reopened.status().await.unwrap(), BulkBuildStatus::Building);
    assert_eq!(
        runtime.open_index("bulk-loader").await.unwrap_err().kind(),
        ErrorKind::IndexBuilding
    );
    // The durable grant lets a recovered driver re-run units idempotently.
    let engine = bulk_driver::Engine {
        workers: vec![reopened.clone()],
        ..engine
    };
    for spec in prepared.map.units() {
        let rerun = engine
            .run_unit(&prepared, &grant, spec.id, 0)
            .await
            .unwrap();
        assert!(receipts.contains(&rerun.receipt));
    }

    let raw = backend();
    reopened.publish(receipts).await.unwrap();
    let recs = Arc::clone(&records);
    let index = reopened
        .complete(
            move || {
                let r = Arc::clone(&recs);
                (0..r.len()).map(move |i| Ok(r[i].clone()))
            },
            tree,
            worker.clone(),
        )
        .await
        .unwrap();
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
        exercise_decoupled_graph_updates(&raw, &index, id, fault).await;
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
    // Every attempt removes its private spill directory when it ends.
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
    runtime.shutdown().await.unwrap();
}

/// Exercises decoupled asynchronous local-HNSW updates, `ChildDelta` catch-up,
/// and commit-fault recovery on a bulk-loaded Local Graph Index across every
/// storage adapter (`MemoryBackend`, `RocksDbBackend`, `FoundationDbBackend`).
async fn exercise_decoupled_graph_updates<B: Backend>(
    backend: &B,
    index: &ktann::api::Index<B>,
    index_id: ktann::api::LogicalIndexId,
    fault: &dyn Fn(&'static str, usize),
) {
    use ktann::api::{
        IndexConfig, PartitionKey, RoutingMode, SearchOptions, SearchRequest, VerifyOptions,
    };
    use ktann::maintenance::fixup;
    use ktann::runtime::{GraphMaintenance, RetryPolicy};
    use ktann::storage::ReadLogicalTxn;
    use ktann::storage::keys::{LogicalKey, TreeKey};
    use ktann::storage::topology;
    use ktann::storage::values::{PartitionState, PersistentValue, graph_drift_soft};

    let mut read = ReadLogicalTxn::bootstrap(backend.begin_read().await.unwrap());
    let Some(PersistentValue::IndexManifest(manifest)) =
        read.get(LogicalKey::Manifest(index_id)).await.unwrap()
    else {
        panic!("missing manifest");
    };
    drop(read);
    let tree = TreeKey::encode(&[DataType::I64], &[Value::I64(0)]).unwrap();
    let root = PartitionKey::new(1).unwrap();
    let dim = manifest.config().dimension();

    let header_of = |pk: PartitionKey| {
        let manifest = manifest.clone();
        let tree = tree.clone();
        async move {
            let mut read =
                ReadLogicalTxn::for_index(backend.begin_read().await.unwrap(), &manifest);
            let [header_key, counter_key] = topology::header_keys(index_id, &tree, pk);
            let header = read.get(header_key).await.unwrap();
            let counter = read.get(counter_key).await.unwrap();
            topology::compose_header(header, counter).unwrap()
        }
    };
    let root_before = header_of(root).await.expect("root header");
    assert_eq!(root_before.level(), 2);
    assert_eq!(root_before.graph_epoch(), 1);
    assert_eq!(root_before.cache_epoch(), 1);

    // Warm the handle's PartitionCache at (cache_epoch = 1, graph_epoch = 1).
    let mut query = vec![0.0_f32; dim];
    query[1] = 1.0;
    let hnsw_opts = SearchOptions::default()
        .with_routing_mode(RoutingMode::PartitionLocalHnsw)
        .with_ef_search(64)
        .unwrap()
        .with_leaf_beam_size(32)
        .unwrap();
    let _ = index
        .search(
            SearchRequest::new(query.clone(), 4)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap();

    // Insert temporary records far from the query to force enough leaf splits
    // that root pk(1) accumulates `ChildDelta`s and crosses `graph_drift_soft`
    // at its updated post-split `entry_count`.
    let mut temp_ids = Vec::new();
    let mut seq = 0_u64;
    let runtime_config = RuntimeConfig::default().with_maintenance(0, 1).unwrap();
    let retry = RetryPolicy::for_fixup(&runtime_config);
    let graph_maint =
        GraphMaintenance::new(&runtime_config, tokio_util::sync::CancellationToken::new());

    let advance_under_fault = |pk: PartitionKey, phase: &'static str, attempt: usize| {
        let manifest = manifest.clone();
        let tree = tree.clone();
        let graph_maint = &graph_maint;
        async move {
            for round in 0..16_usize {
                fault(phase, attempt.saturating_add(round));
                let res = fixup::advance_partition(
                    backend,
                    &manifest,
                    &tree,
                    pk,
                    &retry,
                    Some(graph_maint),
                )
                .await;
                match res {
                    Ok(()) => return,
                    Err(err)
                        if matches!(
                            err.kind(),
                            ErrorKind::RetryableAbort
                                | ErrorKind::CommitOutcomeUnknown
                                | ErrorKind::ContentionExhausted
                        ) => {}
                    Err(err) => panic!("{phase} unexpected error: {err:?}"),
                }
            }
            panic!("{phase} did not converge under fault");
        }
    };

    let mut splits_done = 0_usize;
    let mut fault_attempt = 0_usize;
    loop {
        let current = header_of(root).await.expect("root header");
        if current.child_edits().saturating_sub(current.graph_edits())
            >= graph_drift_soft(current.entry_count())
        {
            break;
        }
        assert!(splits_done < 128, "root did not cross soft drift threshold");
        // Insert 3 far-away records targeting the same leaf to exceed max_leaf = 2.
        let mut batch_ids = Vec::new();
        for k in 0..3_u64 {
            let rid = Bytes::from(format!("tmp-graph-update-{seq}"));
            seq += 1;
            let mut v = vec![500.0 + (splits_done as f32) * 10.0; dim];
            v[0] += k as f32 * 0.01;
            index
                .insert(Record::new(rid.clone(), v, vec![Value::I64(0)]).unwrap())
                .await
                .unwrap();
            batch_ids.push(rid);
        }
        // Find the overfull leaf owning `batch_ids[0]` via RecordLocation.
        let mut read = ReadLogicalTxn::for_index(backend.begin_read().await.unwrap(), &manifest);
        let Some(PersistentValue::RecordLocation(loc)) = read
            .get(LogicalKey::Location {
                index: index_id,
                id: batch_ids[0].clone(),
            })
            .await
            .unwrap()
        else {
            panic!("missing location");
        };
        drop(read);
        let leaf = loc.leaf();
        temp_ids.extend(batch_ids);

        // Drive leaf split to completion; root pk(1)'s graph stays untouched at epoch 1!
        for _ in 0..16 {
            let Some(h) = header_of(leaf).await else {
                break;
            };
            if h.state() == PartitionState::Ready
                && h.entry_count() <= IndexConfig::max_partition_entries(manifest.config(), 1)
            {
                break;
            }
            advance_under_fault(leaf, "leaf-split", fault_attempt).await;
            fault_attempt += 1;
        }
        splits_done += 1;
    }

    let root_drifted = header_of(root).await.expect("drifted root header");
    assert!(root_drifted.cache_epoch() > root_before.cache_epoch());
    assert_eq!(
        root_drifted.graph_epoch(),
        1,
        "leaf splits must never synchronously rewrite parent graph"
    );
    assert!(
        root_drifted
            .child_edits()
            .saturating_sub(root_drifted.graph_edits())
            >= graph_drift_soft(root_drifted.entry_count()),
        "root must cross soft drift threshold"
    );

    // Warm search catches up via `ChildDelta` with zero graph rewrite.
    let _ = index
        .search(
            SearchRequest::new(query.clone(), 4)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap();

    // Asynchronous graph rebuild updates `graph_epoch` without bumping `cache_epoch`.
    advance_under_fault(root, "graph-rebuild", 0).await;
    let root_rebuilt = header_of(root).await.expect("rebuilt root header");
    assert_eq!(
        root_rebuilt.cache_epoch(),
        root_drifted.cache_epoch(),
        "async graph publish must not bump cache_epoch"
    );
    assert_eq!(root_rebuilt.graph_epoch(), root_drifted.cache_epoch());
    assert_eq!(root_rebuilt.graph_edits(), root_drifted.child_edits());

    // Delete temporary records so caller's exact `0..record_count` check matches.
    for rid in temp_ids {
        assert!(index.delete(rid).await.unwrap());
    }
    let verified = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        verified.complete && verified.issues.is_empty(),
        "{:?}",
        verified.issues
    );
}
