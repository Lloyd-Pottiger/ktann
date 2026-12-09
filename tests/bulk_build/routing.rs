//! Production routing through published graph indexes and multi-level filtered search.
//!
//! Routing quality is not an exactness promise; exact oracle checks apply only
//! where configured beams cover every eligible partition.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bytes::Bytes;
use ktann::api::{
    BulkWorkerOptions, CompareOp, DataType, ErrorKind, FieldId, FieldSchema, IndexConfig,
    LocalGraphConfig, Metric, OperationOptions, PartitionKey, Predicate, Record, Result,
    RoutingMode, RuntimeConfig, SearchOptions, SearchOutcome, SearchRequest, Value,
    VerifyIssueKind, VerifyOptions,
};
use ktann::bulk::InputSnapshot;
use ktann::runtime::Runtime;
use ktann::storage::backend::{
    AdmissionBudget, Backend, Capabilities, HardLimits, ReadOps, ScanLimits, WriteTxn,
};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::values::{ChildEntry, PersistentValue, ValueCodec};
use ktann::storage::{LogicalRange, ReadLogicalTxn};
use ktann_memory::MemoryBackend;
use tokio_util::sync::CancellationToken;

use crate::common::{assert_verified, config, construction_options, runtime};

const EXACT: (RoutingMode, Option<usize>) = (RoutingMode::Exact, None);
pub(crate) const HNSW: (RoutingMode, Option<usize>) = (RoutingMode::PartitionLocalHnsw, Some(1));

fn vector(id: u64) -> Vec<f32> {
    // Repeated vectors exercise centroid and final-hit ties independently of IDs.
    let group = id / 3;
    vec![
        group as f32 + 1.0,
        (group % 7) as f32 + 1.0,
        (group % 11) as f32 + 1.0,
    ]
}

fn row(id: u64) -> Record {
    Record::new(
        Bytes::copy_from_slice(&id.to_be_bytes()),
        vector(id),
        vec![Value::I64((id % 3) as i64), Value::string("a").unwrap()],
    )
    .unwrap()
}

async fn build(
    backend: MemoryBackend,
    metric: Metric,
    keyed: bool,
    count: u64,
) -> Runtime<MemoryBackend> {
    let dir = tempfile::tempdir().unwrap();
    let runtime = runtime(backend);
    let input = InputSnapshot::create(
        &dir.path().join("input"),
        config(metric, keyed).with_local_graph(LocalGraphConfig::new(2, 8, [41; 32]).unwrap()),
        1 << 20,
        (0..count).map(|id| Ok(row(id))),
    )
    .unwrap();
    let job = runtime
        .start_bulk_build("routing", &input, construction_options())
        .await
        .unwrap();
    let worker = BulkWorkerOptions::new();
    job.run_worker(worker.clone()).await.unwrap();
    let index = job.complete(worker).await.unwrap();
    assert_verified(&index, None).await;
    runtime
}

pub(crate) async fn build_graph_bearing(
    backend: MemoryBackend,
    metric: Metric,
    count: u64,
    min_internal: u32,
    max_internal: u32,
) -> Runtime<MemoryBackend> {
    let dir = tempfile::tempdir().unwrap();
    let runtime = runtime(backend);
    let cfg = IndexConfig::new(3, metric)
        .unwrap()
        .with_leaf_partition_entries(1, 2)
        .and_then(|c| c.with_internal_partition_entries(min_internal, max_internal))
        .unwrap()
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).unwrap(),
            FieldSchema::new("name", DataType::String).unwrap(),
        ])
        .unwrap()
        .with_local_graph(LocalGraphConfig::new(4, 32, [41; 32]).unwrap());
    let input = InputSnapshot::create(
        &dir.path().join("input"),
        cfg,
        1 << 20,
        (0..count).map(|id| Ok(row(id))),
    )
    .unwrap();
    let job = runtime
        .start_bulk_build("routing", &input, construction_options())
        .await
        .unwrap();
    let worker = BulkWorkerOptions::new();
    job.run_worker(worker.clone()).await.unwrap();
    let index = job.complete(worker).await.unwrap();
    assert_verified(&index, None).await;
    runtime
}

pub(crate) fn request(
    routing: (RoutingMode, Option<usize>),
    beam: u32,
    filtered: bool,
) -> SearchRequest {
    let mut options = SearchOptions::default()
        .with_routing_mode(routing.0)
        .with_leaf_beam_size(beam)
        .unwrap();
    if let Some(ef_search) = routing.1 {
        options = options.with_ef_search(ef_search).unwrap();
    }
    let request = SearchRequest::new(vec![1.0, 2.0, 3.0], 9)
        .unwrap()
        .with_options(options);
    if filtered {
        request.with_predicate(Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: Value::I64(1),
        })
    } else {
        request
    }
}

fn signature(outcome: &SearchOutcome) -> Vec<(Vec<u8>, u64)> {
    outcome
        .hits
        .iter()
        .map(|hit| (hit.id().to_vec(), hit.distance().to_bits()))
        .collect()
}

// Independent original-vector oracle, with no routing/core helper calls.
fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f64 {
    let dot = || {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>()
    };
    match metric {
        Metric::L2 => a
            .iter()
            .zip(b)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            .sqrt(),
        Metric::InnerProduct => -dot(),
        Metric::Cosine => {
            let norm = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
            1.0 - dot() / (norm(a) * norm(b))
        }
        _ => unreachable!(),
    }
}

fn assert_valid(outcome: &SearchOutcome, metric: Metric, filtered: bool) {
    let mut seen = HashSet::new();
    for hit in &outcome.hits {
        let id = u64::from_be_bytes(hit.id().as_ref().try_into().unwrap());
        assert!(seen.insert(id));
        if filtered {
            assert_eq!(id % 3, 1);
        }
        let expected = distance(metric, &[1.0, 2.0, 3.0], &vector(id));
        assert!((hit.distance() - expected).abs() <= 1e-12 * expected.abs().max(1.0));
    }
    assert!(outcome.hits.windows(2).all(|pair| {
        pair[0].distance() < pair[1].distance()
            || (pair[0].distance() == pair[1].distance() && pair[0].id() < pair[1].id())
    }));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn public_modes_metrics_filters_ties_and_cache_turnover() {
    // Cover all three metrics and both keyed/unkeyed tree layouts across all cache
    // capacities, filter modes, beams, and routing modes.
    for (metric, keyed) in [
        (Metric::L2, false),
        (Metric::L2, true),
        (Metric::Cosine, false),
        (Metric::InnerProduct, true),
    ] {
        let memory = MemoryBackend::new();
        let builder = build(memory.clone(), metric, keyed, 129).await;
        let mut baselines = Vec::new();
        for cache_bytes in [0, 32 * 1024, 16 * 1024 * 1024] {
            let runtime = Runtime::new(
                memory.clone(),
                RuntimeConfig::default()
                    .with_maintenance(0, 1)
                    .unwrap()
                    .with_partition_cache_bytes(cache_bytes)
                    .unwrap(),
            )
            .unwrap();
            let index = runtime.open_index("routing").await.unwrap();
            let mut signatures = Vec::new();
            for filtered in [false, true] {
                for beam in [2, 128] {
                    for mode in [EXACT, HNSW] {
                        let cold = index.search(request(mode, beam, filtered)).await.unwrap();
                        let warm = index.search(request(mode, beam, filtered)).await.unwrap();
                        assert_valid(&cold, metric, filtered);
                        assert_eq!(signature(&cold), signature(&warm));
                        assert_eq!(cold.usage, warm.usage);
                        assert_eq!(cold.exhausted, warm.exhausted);
                        // Wide local beams enumerate every child in this fixture.
                        // This is a deterministic exhaustive case, not an ANN recall assertion.
                        if beam == 128 {
                            let mut oracle: Vec<_> = (0..129_u64)
                                .filter(|id| !filtered || id % 3 == 1)
                                .map(|id| (id, distance(metric, &[1.0, 2.0, 3.0], &vector(id))))
                                .collect();
                            oracle
                                .sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0)));
                            let ids: Vec<_> = cold
                                .hits
                                .iter()
                                .map(|hit| {
                                    u64::from_be_bytes(hit.id().as_ref().try_into().unwrap())
                                })
                                .collect();
                            assert_eq!(ids, oracle.iter().take(9).map(|x| x.0).collect::<Vec<_>>());
                        }
                        signatures.push((signature(&cold), cold.usage, cold.exhausted));
                    }
                }
            }
            if baselines.is_empty() {
                baselines = signatures;
            } else {
                assert_eq!(baselines, signatures);
            }
            runtime.shutdown().await.unwrap();
        }
        builder.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn validation_empty_leaf_only_budgets_and_control() {
    assert_eq!(SearchOptions::default().routing_mode(), None);
    assert_eq!(SearchOptions::default().ef_search(), None);
    assert_eq!(
        SearchOptions::default()
            .with_ef_search(0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    let ordinary = runtime(MemoryBackend::new());
    let index = ordinary
        .create_index("ordinary", config(Metric::L2, false).without_local_graph())
        .await
        .unwrap();
    // Graphless indexes succeed with SearchOptions::default() (auto selects Exact).
    assert!(
        index
            .search(SearchRequest::new(vec![1.0, 2.0, 3.0], 9).unwrap())
            .await
            .unwrap()
            .hits
            .is_empty()
    );
    assert_eq!(
        index
            .search(request(HNSW, 2, false))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        index
            .search(
                SearchRequest::new(vec![1.0, 2.0, 3.0], 9)
                    .unwrap()
                    .with_options(SearchOptions::default().with_ef_search(16).unwrap()),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    ordinary.shutdown().await.unwrap();
    for count in [0, 1, 73] {
        let memory = MemoryBackend::new();
        let builder = build(memory.clone(), Metric::L2, true, count).await;
        let index = builder.open_index("routing").await.unwrap();
        assert_eq!(
            index
                .search(
                    SearchRequest::new(vec![1.0, 2.0, 3.0], 9)
                        .unwrap()
                        .with_options(
                            SearchOptions::default()
                                .with_routing_mode(RoutingMode::Exact)
                                .with_ef_search(16)
                                .unwrap(),
                        ),
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        for mode in [
            EXACT,
            HNSW,
            (RoutingMode::PartitionLocalHnsw, Some(usize::MAX)),
        ] {
            let result = index.search(request(mode, 128, false)).await.unwrap();
            assert_eq!(result.hits.len(), (count as usize).min(9));
            let mut limited_options = SearchOptions::default()
                .with_routing_mode(mode.0)
                .with_leaf_beam_size(2)
                .unwrap()
                .with_visited_partitions(1)
                .unwrap();
            if let Some(ef_search) = mode.1 {
                limited_options = limited_options.with_ef_search(ef_search).unwrap();
            }
            let limited = request(mode, 2, false).with_options(limited_options);
            let result = index.search(limited).await.unwrap();
            if count == 73 {
                assert_eq!(result.usage.visited_partitions, 1);
                assert!(result.exhausted.visited_partitions);
            }
            let cancellation = CancellationToken::new();
            cancellation.cancel();
            assert_eq!(
                index
                    .search_with_control(
                        request(mode, 2, false),
                        OperationOptions::default().with_cancellation(cancellation)
                    )
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::Cancelled
            );
            assert_eq!(
                index
                    .search_with_control(
                        request(mode, 2, false),
                        OperationOptions::default().with_deadline(Instant::now())
                    )
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::DeadlineExceeded
            );
        }
        let bounded = Runtime::new(
            memory,
            RuntimeConfig::default()
                .with_maintenance(0, 1)
                .unwrap()
                .with_routing_working_bytes(1)
                .unwrap(),
        )
        .unwrap();
        let index = bounded.open_index("routing").await.unwrap();
        for mode in [EXACT, HNSW] {
            let result = index.search(request(mode, 2, false)).await;
            if count == 73 {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::LimitExceeded);
            } else {
                assert_eq!(result.unwrap().hits.len(), count as usize);
            }
        }
        bounded.shutdown().await.unwrap();
        builder.shutdown().await.unwrap();
    }
}

/// Removes a mandatory graph immediately after a search acquires its snapshot.
/// The old snapshot must succeed; a later cold search must fail closed.
pub(crate) struct SnapshotCut {
    pub(crate) memory: MemoryBackend,
    pub(crate) delete: Arc<Mutex<Option<Bytes>>>,
}

impl Backend for SnapshotCut {
    type ReadTxn<'a> = <MemoryBackend as Backend>::ReadTxn<'a>;
    type WriteTxn<'a> = <MemoryBackend as Backend>::WriteTxn<'a>;

    fn hard_limits(&self) -> HardLimits {
        self.memory.hard_limits()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.memory.admission_budget()
    }

    fn capabilities(&self) -> Capabilities {
        self.memory.capabilities()
    }

    async fn begin_read(&self) -> Result<Self::ReadTxn<'_>> {
        let snapshot = self.memory.begin_read().await?;
        let delete = self.delete.lock().unwrap().take();
        if let Some(key) = delete {
            let mut write = self.memory.begin_write().await?;
            write.delete(key).await?;
            write.commit().await?;
        }
        Ok(snapshot)
    }

    async fn begin_write(&self) -> Result<Self::WriteTxn<'_>> {
        self.memory.begin_write().await
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn public_search_graph_reads_share_snapshot_and_missing_graph_is_corruption() {
    for mode in [EXACT, HNSW] {
        let memory = MemoryBackend::new();
        let builder = build_graph_bearing(memory.clone(), Metric::L2, 160, 64, 128).await;
        let delete = Arc::new(Mutex::new(None));
        let runtime = Runtime::new(
            SnapshotCut {
                memory: memory.clone(),
                delete: delete.clone(),
            },
            RuntimeConfig::default()
                .with_maintenance(0, 1)
                .unwrap()
                .with_partition_cache_bytes(0)
                .unwrap(),
        )
        .unwrap();
        let index = runtime.open_index("routing").await.unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let key = Bytes::from(keys::graph_chunk_key(
            index.logical_index_id(),
            &tree,
            PartitionKey::new(1).unwrap(),
            0,
        ));
        *delete.lock().unwrap() = Some(key);
        let result = index.search(request(mode, 128, false)).await.unwrap();
        assert_eq!(result.hits.len(), 9);
        assert!(delete.lock().unwrap().is_none());
        match mode.0 {
            RoutingMode::PartitionLocalHnsw => {
                assert_eq!(
                    index
                        .search(request(mode, 128, false))
                        .await
                        .unwrap_err()
                        .kind(),
                    ErrorKind::Corruption
                );
            }
            RoutingMode::Exact => {
                // ADR 0019 #2c: Exact routing reads SoA Child Entries directly
                // without loading GraphDescriptor/GraphChunk; Index::verify and
                // PartitionLocalHnsw audit persisted graph integrity.
                let exact = index.search(request(mode, 128, false)).await.unwrap();
                assert_eq!(exact.hits.len(), 9);
                let report = index.verify(VerifyOptions::default()).await.unwrap();
                assert!(report.complete && !report.issues.is_empty());
            }
            _ => unreachable!(),
        }
        runtime.shutdown().await.unwrap();
        builder.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn public_shared_beam_preserves_concentrated_parent_candidates() {
    let memory = MemoryBackend::new();
    let runtime = build(memory.clone(), Metric::L2, false, 129).await;
    let index = runtime.open_index("routing").await.unwrap();
    let mut txn = ReadLogicalTxn::bootstrap(memory.begin_read().await.unwrap());
    let Some(PersistentValue::IndexManifest(manifest)) = txn
        .get(LogicalKey::Manifest(index.logical_index_id()))
        .await
        .unwrap()
    else {
        panic!("manifest")
    };
    let mut txn = ReadLogicalTxn::for_index(memory.begin_read().await.unwrap(), &manifest);
    let page = txn
        .scan(
            &LogicalRange::index(&manifest),
            None,
            ScanLimits {
                item_limit: 10_000,
                byte_limit: 4 << 20,
            },
        )
        .await
        .unwrap();
    assert!(page.next_cursor().is_none());
    let mut children = BTreeMap::<PartitionKey, Vec<(PartitionKey, f64)>>::new();
    let mut levels = BTreeMap::new();
    let mut leaves = BTreeMap::<PartitionKey, Vec<u64>>::new();
    let mut root = None;
    for item in page.into_items() {
        match (item.key(), item.value()) {
            (LogicalKey::TreeManifest { .. }, PersistentValue::TreeManifest(tree)) => {
                root = Some(tree.root());
            }
            (LogicalKey::Header { partition, .. }, PersistentValue::PartitionHeader(header)) => {
                levels.insert(*partition, header.level());
            }
            (
                LogicalKey::ChildEntry {
                    partition: parent,
                    child: child_pk,
                    ..
                },
                PersistentValue::ChildEntry(child),
            ) => {
                // Zero queries remain zero under rotation. This oracle evaluates stored
                // centroid norms directly, independently of the engine routing kernel.
                let score = child.centroid().iter().map(|&x| f64::from(x).powi(2)).sum();
                children
                    .entry(*parent)
                    .or_default()
                    .push((*child_pk, score));
            }
            (LogicalKey::LeafEntry { partition, id, .. }, PersistentValue::LeafEntry(_)) => {
                leaves
                    .entry(*partition)
                    .or_default()
                    .push(u64::from_be_bytes(id.as_ref().try_into().unwrap()));
            }
            _ => {}
        }
    }
    let mut frontier = vec![root.unwrap()];
    let mut concentrated = false;
    while levels[&frontier[0]] > 1 {
        let next_level = levels[&frontier[0]] - 1;
        let width = (4_usize >> (next_level - 1)).max(1);
        let mut all = Vec::new();
        for parent in &frontier {
            all.extend(
                children[parent]
                    .iter()
                    .map(|&(child, distance)| (child, distance, *parent)),
            );
        }
        all.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0)));
        all.truncate(width);
        let mut counts = BTreeMap::<PartitionKey, usize>::new();
        for &(_, _, parent) in &all {
            *counts.entry(parent).or_default() += 1;
        }
        if frontier.len() > 1 && counts.values().any(|&n| n > width.div_ceil(frontier.len())) {
            concentrated = true;
        }
        frontier = all.into_iter().map(|(child, _, _)| child).collect();
    }
    assert!(
        concentrated,
        "fixture must require more than a divided per-parent beam"
    );
    let mut expected: Vec<_> = frontier
        .iter()
        .flat_map(|leaf| &leaves[leaf])
        .copied()
        .collect();
    expected.sort_by(|a, b| {
        distance(Metric::L2, &[0.0; 3], &vector(*a))
            .partial_cmp(&distance(Metric::L2, &[0.0; 3], &vector(*b)))
            .unwrap()
            .then(a.cmp(b))
    });
    for mode in [RoutingMode::Exact, RoutingMode::PartitionLocalHnsw] {
        let outcome = index
            .search(
                SearchRequest::new(vec![0.0; 3], 32).unwrap().with_options(
                    SearchOptions::default()
                        .with_routing_mode(mode)
                        .with_leaf_beam_size(4)
                        .unwrap(),
                ),
            )
            .await
            .unwrap();
        let actual: Vec<_> = outcome
            .hits
            .iter()
            .map(|hit| u64::from_be_bytes(hit.id().as_ref().try_into().unwrap()))
            .collect();
        assert_eq!(actual, expected);
    }
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warm_public_routing_reuses_bodies_without_changing_logical_work() {
    let memory = MemoryBackend::new();
    let builder = build_graph_bearing(memory.clone(), Metric::L2, 160, 64, 128).await;
    for mode in [EXACT, HNSW] {
        let runtime = Runtime::new(
            memory.clone(),
            RuntimeConfig::default()
                .with_maintenance(0, 1)
                .unwrap()
                .with_partition_cache_bytes(16 << 20)
                .unwrap(),
        )
        .unwrap();
        let index = runtime.open_index("routing").await.unwrap();
        memory.reset_operation_counts();
        let cold = index.search(request(mode, 4, false)).await.unwrap();
        let cold_reads = memory.operation_counts();
        memory.reset_operation_counts();
        let warm = index.search(request(mode, 4, false)).await.unwrap();
        let warm_reads = memory.operation_counts();
        assert_eq!(signature(&cold), signature(&warm));
        assert_eq!(cold.usage, warm.usage);
        assert!(cold_reads.scan + cold_reads.batch_scan > warm_reads.scan + warm_reads.batch_scan);
        assert_eq!(
            cold_reads.batch_get,
            warm_reads.batch_get + 1,
            "warm search keeps snapshot Header authority while skipping the Ready-leaf record rerank batch_get"
        );
        match mode.0 {
            RoutingMode::PartitionLocalHnsw => {
                assert!(
                    warm_reads.batch_get > 0 && warm_reads.get == cold_reads.get,
                    "cold graph loads read the GraphDescriptor inside their body scan, so warm hits keep Header/Manifest authority and skip only scans"
                );
                assert_eq!(warm_reads.scan + warm_reads.batch_scan, 0);
            }
            RoutingMode::Exact => {
                assert_eq!(
                    cold_reads.get, warm_reads.get,
                    "ADR 0019 #2c Exact never issues cold GraphDescriptor KV gets"
                );
                assert_eq!(warm_reads.scan + warm_reads.batch_scan, 0);
            }
            _ => unreachable!(),
        }
        // ADR 0019 #2c: warm InternalGraph entries installed by HNSW are reused
        // directly by Exact queries with zero body scans or GraphDescriptor reads.
        if matches!(mode.0, RoutingMode::PartitionLocalHnsw) {
            let hnsw_all = index
                .search(request(
                    (RoutingMode::PartitionLocalHnsw, Some(64)),
                    128,
                    false,
                ))
                .await
                .unwrap();
            memory.reset_operation_counts();
            let exact_on_warm_graph = index.search(request(EXACT, 128, false)).await.unwrap();
            let exact_reads = memory.operation_counts();
            assert_eq!(signature(&exact_on_warm_graph), signature(&hnsw_all));
            assert_eq!(exact_reads.scan + exact_reads.batch_scan, 0);
        }
        runtime.shutdown().await.unwrap();
    }
    builder.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn verify_detects_unvisited_multi_parent_dag_edge() {
    let memory = MemoryBackend::new();
    let runtime = build(memory.clone(), Metric::L2, false, 129).await;
    let index = runtime.open_index("routing").await.unwrap();
    let mut txn = ReadLogicalTxn::bootstrap(memory.begin_read().await.unwrap());
    let Some(PersistentValue::IndexManifest(manifest)) = txn
        .get(LogicalKey::Manifest(index.logical_index_id()))
        .await
        .unwrap()
    else {
        panic!("manifest")
    };
    let codec = ValueCodec::for_index(&manifest);
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let mut raw = memory.begin_read().await.unwrap();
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
    let mut level2_children: BTreeMap<PartitionKey, Vec<(PartitionKey, ChildEntry)>> =
        BTreeMap::new();
    let mut levels: BTreeMap<PartitionKey, u32> = BTreeMap::new();
    for item in page.items() {
        let key = keys::decode_key(&[], item.key()).unwrap();
        match key {
            LogicalKey::Header { partition, .. } => {
                if let PersistentValue::PartitionHeader(header) =
                    codec.decode(&key, item.value().clone()).unwrap()
                {
                    levels.insert(partition, header.level());
                }
            }
            LogicalKey::ChildEntry {
                partition, child, ..
            } => {
                if let PersistentValue::ChildEntry(entry) =
                    codec.decode(&key, item.value().clone()).unwrap()
                {
                    level2_children
                        .entry(partition)
                        .or_default()
                        .push((child, entry));
                }
            }
            _ => {}
        }
    }
    drop(raw);
    let parents: Vec<PartitionKey> = level2_children
        .keys()
        .copied()
        .filter(|pk| levels.get(pk) == Some(&2))
        .collect();
    assert!(parents.len() >= 2, "fixture must have >= 2 level-2 parents");
    let dst_parent = parents[0];
    let (borrowed_pk, borrowed_child) = level2_children[&parents[1]][0].clone();
    // Inject a second incoming ChildEntry for `borrowed_child` under `dst_parent`.
    let dup_key = Bytes::from(keys::child_entry_key(
        index.logical_index_id(),
        &tree,
        dst_parent,
        borrowed_pk,
    ));
    let dup_val = Bytes::from(
        codec
            .encode(&PersistentValue::ChildEntry(borrowed_child))
            .unwrap(),
    );
    let mut write = memory.begin_write().await.unwrap();
    write.put(dup_key, dup_val).await.unwrap();
    write.commit().await.unwrap();

    // Index::verify audits every edge offline and reports Membership on the multi-parent child.
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(report.complete);
    assert!(
        report
            .issues
            .iter()
            .any(|issue| issue.kind == VerifyIssueKind::Membership
                && issue.partition_key == borrowed_pk),
        "expected Membership issue for multi-parent DAG child {borrowed_pk:?}: {report:?}"
    );
    runtime.shutdown().await.unwrap();
}

/// Records are permuted independently of the numeric filter on a deep multi-level
/// bulk-built 1D tree. Because the leaf beam exceeds the sparse match count,
/// retained filtered traversal must backtrack across levels and recover exact truth.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_search_finds_sparse_matches_across_tree_levels() {
    const COUNT: u64 = 512;
    const K: usize = 5;
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let cfg = IndexConfig::new(1, Metric::L2)
        .unwrap()
        .with_fields(vec![FieldSchema::new("id", DataType::I64).unwrap()])
        .unwrap()
        .with_leaf_partition_entries(2, 8)
        .unwrap()
        .with_internal_partition_entries(2, 4)
        .unwrap();
    let vector = |id: u64| ((id * 73) % COUNT) as f32;
    let input = InputSnapshot::create(
        &dir.path().join("input"),
        cfg,
        1 << 20,
        (0..COUNT).map(|id| {
            Record::new(
                Bytes::copy_from_slice(&id.to_be_bytes()),
                vec![vector(id)],
                vec![Value::I64(i64::try_from(id).unwrap())],
            )
        }),
    )
    .unwrap();
    let index = rt
        .start_bulk_build("filtered", &input, construction_options())
        .await
        .unwrap()
        .complete(BulkWorkerOptions::new())
        .await
        .unwrap();

    let threshold = COUNT - K as u64;
    let mut truth: Vec<_> = (threshold..COUNT).collect();
    truth.sort_by(|&a, &b| {
        (vector(a) - 250.5)
            .abs()
            .total_cmp(&(vector(b) - 250.5).abs())
            .then(a.cmp(&b))
    });
    let truth: Vec<_> = truth
        .into_iter()
        .take(K)
        .map(|id| Bytes::copy_from_slice(&id.to_be_bytes()))
        .collect();
    let predicate = Predicate::Compare {
        field: FieldId(0),
        op: CompareOp::GreaterOrEqual,
        value: Value::I64(i64::try_from(threshold).unwrap()),
    };
    for (mode, ef_search) in [
        (None, None),
        (Some(RoutingMode::Exact), None),
        (Some(RoutingMode::PartitionLocalHnsw), None),
        (Some(RoutingMode::PartitionLocalHnsw), Some(2)),
    ] {
        let mut options = SearchOptions::default()
            .with_leaf_beam_size(8)
            .unwrap()
            .with_visited_partitions(1024)
            .unwrap();
        if let Some(mode) = mode {
            options = options.with_routing_mode(mode);
        }
        if let Some(ef_search) = ef_search {
            options = options.with_ef_search(ef_search).unwrap();
        }
        let result = index
            .search(
                SearchRequest::new(vec![250.5], K)
                    .unwrap()
                    .with_options(options)
                    .with_predicate(predicate.clone()),
            )
            .await
            .unwrap();
        let actual: Vec<_> = result.hits.iter().map(|hit| hit.id().clone()).collect();
        assert_eq!(actual, truth);
        assert!(!result.exhausted.visited_partitions);
    }
    rt.shutdown().await.unwrap();
}
