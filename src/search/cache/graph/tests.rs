use std::collections::BTreeMap;

use super::*;
use crate::api::{IndexConfig, LocalGraphConfig, LogicalIndexId, Metric};
use crate::search::local_hnsw::{exact_search, persistence::build_records, tests::TestGraph};
use crate::storage::keys;
use crate::storage::test_support::{MockReadTxn, pk};
use crate::storage::values::expect_header;
use crate::storage::values::{GraphChunk, IndexLifecycle, PartitionState, ValueCodec};

const W: usize = 16 * 1024 * 1024;

impl GraphRead {
    /// Unit tests execute pure restoration inline; the runtime test covers CPU dispatch.
    fn restore(
        self,
        cache: &PartitionCache,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<RoutingGraph> {
        check()?;
        match self {
            Self::Cached(graph) => Ok(graph),
            Self::Load(load) => load.restore(cache, check),
        }
    }
}

/// Exercises the real runtime CPU boundary with typed snapshot reads, fused cold
/// restore+search, inline warm search, and QueryWorkspace reuse.
pub(crate) async fn exercise_runtime<B: crate::storage::backend::Backend>(
    context: &crate::runtime::OperationContext<B>,
) -> Result<()> {
    let fixture = Fixture::new(Metric::L2, 1, 1);
    let query = [0.3_f32, 0.1, 0.2];
    let execution = context.search_execution();
    let cache = context.partition_cache();
    let mut expected = None;
    let mut workspace = QueryWorkspace::default();
    let mut first_candidates_ptr = None;
    for _ in 0..2 {
        workspace = execution
            .route_search_graph(
                &mut fixture.txn(),
                &cache,
                &fixture.manifest,
                crate::runtime::routing_graph::SearchGraphRequest {
                    body: BodyRequest {
                        tree_key: &fixture.tree,
                        partition: pk(1),
                        header: &fixture.header,
                    },
                    retained_bytes: 1024,
                    query: &query,
                    beam: 7,
                    ef_search: 12,
                },
                workspace,
            )
            .await?;
        let hits = workspace.candidates().to_vec();
        if let Some(prev_ptr) = first_candidates_ptr {
            assert_eq!(workspace.candidates_ptr(), prev_ptr);
        } else {
            first_candidates_ptr = Some(workspace.candidates_ptr());
        }
        if let Some(expected) = &expected {
            assert_eq!(&hits, expected);
        }
        expected = Some(hits);
    }
    Ok(())
}

/// The same fixture supports changed epochs/projections and independent index identities.
struct Fixture {
    manifest: IndexManifest,
    tree: TreeKey,
    header: PartitionHeader,
    children: Vec<ChildEntry>,
    data: BTreeMap<Vec<u8>, Vec<u8>>,
}

impl Fixture {
    fn new(metric: Metric, epoch: u64, index: u64) -> Self {
        Self::with_size(metric, epoch, index, 64, 2)
    }

    fn with_size(metric: Metric, epoch: u64, index: u64, count: u32, m: u32) -> Self {
        Self::with_dim_and_size(metric, epoch, index, 3, count, m)
    }

    fn with_dim_and_size(
        metric: Metric,
        epoch: u64,
        index: u64,
        dim: usize,
        count: u32,
        m: u32,
    ) -> Self {
        let config = IndexConfig::new(dim, metric)
            .unwrap()
            .with_internal_partition_entries(1, count.max(2))
            .unwrap()
            .with_local_graph(LocalGraphConfig::new(m, 4 * m, [9; 32]).unwrap());
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(index).unwrap(),
            config,
            [7; 32],
        )
        .unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let header = PartitionHeader::new(2, count, epoch, PartitionState::Ready).unwrap();
        let children: Vec<_> = (0..count)
            .map(|i| {
                let mut vec = Vec::with_capacity(dim);
                let mut state = (u64::from(i) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ epoch.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                for _ in 0..dim {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^= z >> 31;
                    vec.push((z >> 40) as f32 / (1_u32 << 24) as f32);
                }
                ChildEntry::new(pk(u64::from(i) + 2), vec)
            })
            .collect();
        let kernel = MetricKernel::new(dim, metric).unwrap();
        let body = InternalBody::try_from_child_entries(&children, dim, &|| Ok(())).unwrap();
        let records = build_records(
            &body,
            kernel,
            GraphSource {
                index: manifest.logical_index_id(),
                tree: &tree,
                parent: pk(1),
                header,
                parameters: manifest.config().local_graph().unwrap().parameters(),
            },
            W,
            &|| Ok(()),
        )
        .unwrap()
        .records;
        let mut fixture = Self {
            manifest,
            tree,
            header,
            children,
            data: BTreeMap::new(),
        };
        fixture.put(
            keys::header_key(fixture.index(), &fixture.tree, pk(1)),
            PersistentValue::PartitionHeader(header),
        );
        for entry in fixture.children.clone() {
            fixture.put(
                keys::child_entry_key(fixture.index(), &fixture.tree, pk(1), entry.child()),
                PersistentValue::ChildEntry(entry),
            );
        }
        fixture.put(
            keys::graph_descriptor_key(fixture.index(), &fixture.tree, pk(1)),
            PersistentValue::GraphDescriptor(records.descriptor.clone()),
        );
        for (ordinal, chunk) in records.chunks() {
            fixture.put(
                keys::graph_chunk_key(fixture.index(), &fixture.tree, pk(1), ordinal),
                PersistentValue::GraphChunk(chunk),
            );
        }
        fixture
    }

    fn index(&self) -> LogicalIndexId {
        self.manifest.logical_index_id()
    }

    fn put(&mut self, key: Vec<u8>, value: PersistentValue) {
        self.data.insert(
            key,
            ValueCodec::for_index(&self.manifest)
                .encode(&value)
                .unwrap(),
        );
    }

    fn txn(&self) -> ReadLogicalTxn<'_, MockReadTxn> {
        ReadLogicalTxn::for_index(MockReadTxn::new(self.data.clone()), &self.manifest)
    }

    async fn read(
        &self,
        cache: &PartitionCache,
        limit: usize,
        retained: usize,
    ) -> Result<GraphRead> {
        let mut txn = self.txn();
        let header = expect_header(
            txn.get(LogicalKey::Header {
                index: self.index(),
                tree_key: self.tree.clone(),
                partition: pk(1),
            })
            .await?,
        )?
        .ok_or_else(corrupt)?;
        read_graph(
            &mut txn,
            cache,
            &self.manifest,
            BodyRequest {
                tree_key: &self.tree,
                partition: pk(1),
                header: &header,
            },
            limit,
            retained,
            &|| Ok(()),
        )
        .await
    }

    async fn load(&self, cache: &PartitionCache) -> RoutingGraph {
        self.read(cache, W, 0)
            .await
            .unwrap()
            .restore(cache, &|| Ok(()))
            .unwrap()
    }
}

/// Forces continuations on both families and can expire the snapshot mid-graph.
struct PagedRead {
    raw: MockReadTxn,
    fail_at_scan: Option<usize>,
}

impl ReadOps for PagedRead {
    async fn get(&mut self, key: bytes::Bytes) -> Result<Option<bytes::Bytes>> {
        self.raw.get(key).await
    }

    async fn batch_get(&mut self, keys: Vec<bytes::Bytes>) -> Result<Vec<Option<bytes::Bytes>>> {
        self.raw.batch_get(keys).await
    }

    async fn scan(
        &mut self,
        range: &keys::KeyRange,
        mut limits: ScanLimits,
    ) -> Result<crate::storage::backend::ScanPage> {
        if self.fail_at_scan == Some(self.raw.scans) {
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        limits.item_limit = 1;
        self.raw.scan(range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[keys::KeyRange],
        mut limits: ScanLimits,
    ) -> Result<Vec<crate::storage::backend::ScanPage>> {
        if self.fail_at_scan.is_some_and(|at| self.raw.scans >= at) {
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        limits.item_limit = 1;
        self.raw.batch_scan(ranges, limits).await
    }
}

#[tokio::test]
async fn pagination_and_snapshot_expiry_never_publish_partial_graphs() {
    let fixture = Fixture::with_dim_and_size(Metric::L2, 1, 1, 16, 3000, 16);
    let chunk_count = fixture
        .data
        .keys()
        .filter(|k| {
            matches!(
                keys::decode_key(&[], &bytes::Bytes::copy_from_slice(k)),
                Ok(LogicalKey::GraphChunk { .. })
            )
        })
        .count();
    assert!(chunk_count > 1, "fixture must span multiple graph chunks");
    for fail_at_scan in [Some(2), None] {
        let cache = PartitionCache::new(W as u64);
        let raw = PagedRead {
            raw: MockReadTxn::new(fixture.data.clone()),
            fail_at_scan,
        };
        let mut txn = ReadLogicalTxn::for_index(raw, &fixture.manifest);
        let result = read_graph(
            &mut txn,
            &cache,
            &fixture.manifest,
            BodyRequest {
                tree_key: &fixture.tree,
                partition: pk(1),
                header: &fixture.header,
            },
            W,
            0,
            &|| Ok(()),
        )
        .await;
        if fail_at_scan.is_some() {
            assert_eq!(result.err().unwrap().kind(), ErrorKind::RetryableAbort);
            assert_eq!(cache.len(), 0);
        } else {
            let graph = result.unwrap().restore(&cache, &|| Ok(())).unwrap();
            let raw = txn.into_raw().raw;
            assert!(
                raw.batch_scan_sizes.contains(&2),
                "cold graph load must pipeline ChildEntry and GraphChunk ranges via batch_scan"
            );
            assert!(raw.scans > 3001, "multiple graph pages were read");
            assert_eq!(
                graph.search(&[0.3; 16], 7, 12, &|| Ok(())).unwrap().0.len(),
                7
            );
        }
    }
}

#[tokio::test]
async fn concurrent_cold_fills_and_shared_warm_queries_survive_eviction() {
    let fixture = Fixture::new(Metric::L2, 1, 1);
    let measure = PartitionCache::new(W as u64);
    let bytes = body_entry_bytes(
        fixture.tree.as_bytes().len(),
        fixture.load(&measure).await.body.bytes,
    );
    let cache = Arc::new(PartitionCache::new(bytes));
    let mut cold = Vec::new();
    for _ in 0..4 {
        cold.push(fixture.read(&cache, W, 0).await.unwrap());
    }
    let ready = Arc::new(std::sync::Barrier::new(4));
    let hits = std::thread::scope(|scope| {
        let tasks: Vec<_> = cold
            .into_iter()
            .map(|input| {
                let cache = Arc::clone(&cache);
                let ready = Arc::clone(&ready);
                scope.spawn(move || {
                    ready.wait();
                    input
                        .restore(&cache, &|| Ok(()))
                        .unwrap()
                        .search(&[0.3, 0.1, 0.2], 7, 12, &|| Ok(()))
                        .unwrap()
                        .0
                })
            })
            .collect();
        tasks
            .into_iter()
            .map(|task| task.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(hits.iter().all(|result| *result == hits[0]));
    assert_eq!(cache.total_bytes(), bytes);
    let mut warm = Vec::new();
    for _ in 0..4 {
        warm.push(fixture.load(&cache).await);
    }
    assert!(
        warm.iter()
            .all(|graph| Arc::ptr_eq(&graph.body, &warm[0].body))
    );
    for index in 2..=6 {
        Fixture::new(Metric::L2, 1, index).load(&cache).await;
    }
    assert!(matches!(
        fixture.read(&cache, W, 0).await.unwrap(),
        GraphRead::Load(_)
    ));
    std::thread::scope(|scope| {
        for graph in warm {
            let expected = &hits[0];
            scope.spawn(move || {
                assert_eq!(
                    &graph.search(&[0.3, 0.1, 0.2], 7, 12, &|| Ok(())).unwrap().0,
                    expected
                )
            });
        }
    });
    assert_eq!(
        fixture
            .load(&cache)
            .await
            .search(&[0.3, 0.1, 0.2], 7, 12, &|| Ok(()))
            .unwrap()
            .0,
        hits[0]
    );
}

#[tokio::test]
async fn restored_queries_match_native_search_for_all_metrics() {
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let fixture = Fixture::new(metric, 1, 1);
        let cache = PartitionCache::new(W as u64);
        let loaded = fixture.load(&cache).await;
        let kernel = MetricKernel::new(3, metric).unwrap();
        let parameters = fixture
            .manifest
            .config()
            .local_graph()
            .unwrap()
            .parameters();
        let body = InternalBody::try_from_child_entries(&fixture.children, 3, &|| Ok(())).unwrap();
        let core = TestGraph::build(
            body,
            kernel,
            parameters,
            &fixture.tree,
            pk(1),
            W,
            &|| Ok(()),
        )
        .unwrap();
        let mut scratch = Workspace::new(64, 12).unwrap();
        let query = [0.3, 0.1, 0.2];
        let (expected, stats) = core
            .search(&query, 7, 12, W, &mut scratch, &|| Ok(()))
            .unwrap();
        let (actual, restored_stats) = loaded.search(&query, 7, 12, &|| Ok(())).unwrap();
        let mut actual_sorted = actual.clone();
        actual_sorted.sort_unstable_by(|a, b| {
            crate::search::numeric::compare_finite(a.1, b.1).then_with(|| a.0.cmp(&b.0))
        });
        assert_eq!(
            actual_sorted,
            expected
                .iter()
                .map(|hit| (fixture.children[hit.node as usize].child(), hit.distance))
                .collect::<Vec<_>>()
        );
        assert_eq!(stats.distances, restored_stats.distances);
        let mut txn = fixture.txn();
        let warm = read_graph(
            &mut txn,
            &cache,
            &fixture.manifest,
            BodyRequest {
                tree_key: &fixture.tree,
                partition: pk(1),
                header: &fixture.header,
            },
            W,
            0,
            &|| Ok(()),
        )
        .await
        .unwrap();
        assert!(matches!(warm, GraphRead::Cached(_)));
        let raw = txn.into_raw();
        assert_eq!(
            raw.gets, 0,
            "ADR 0019 #2d warm graph hit skips GraphDescriptor KV read on matching snapshot Header epoch"
        );
        assert_eq!(raw.scans, 0);
        let warm = warm.restore(&cache, &|| Ok(())).unwrap();
        let bytes = body_entry_bytes(fixture.tree.as_bytes().len(), warm.body.bytes);
        assert_eq!(cache.total_bytes(), bytes);
        assert_eq!(warm.search(&query, 7, 12, &|| Ok(())).unwrap().0, actual);
    }
}

#[tokio::test]
async fn admission_charges_distinct_cold_and_warm_memory_models() {
    let fixture = Fixture::new(Metric::L2, 1, 1);
    let cold_cache = PartitionCache::new(0);
    let mut cold_low = 1;
    let mut high = W;
    while cold_low < high {
        let middle = (cold_low + high) / 2;
        match fixture.read(&cold_cache, middle, 0).await {
            Ok(_) => high = middle,
            Err(error) => {
                assert_eq!(error.kind(), ErrorKind::LimitExceeded);
                cold_low = middle + 1;
            }
        }
    }
    for capacity in [0, 1, W as u64] {
        let cache = PartitionCache::new(capacity);
        let held = fixture
            .read(&cache, cold_low, 0)
            .await
            .unwrap()
            .restore(&cache, &|| Ok(()))
            .unwrap();
        assert_eq!(cache.len(), usize::from(capacity == W as u64));
        if capacity != W as u64 {
            assert_eq!(
                fixture
                    .read(&cache, cold_low - 1, 0)
                    .await
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::LimitExceeded
            );
            assert_eq!(
                fixture
                    .read(&cache, cold_low, 1)
                    .await
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::LimitExceeded
            );
            fixture.read(&cache, cold_low + 100, 100).await.unwrap();
        }
        assert!(
            !held
                .search(&[0.3, 0.1, 0.2], 32, 32, &|| Ok(()))
                .unwrap()
                .0
                .is_empty()
        );
    }

    // Warm hits must charge only resident body + query workspace/overhead,
    // strictly below the cold decode/restore bound.
    let warm_cache = PartitionCache::new(W as u64);
    let held = fixture.load(&warm_cache).await;
    let mut warm_low = 1;
    let mut warm_high = cold_low;
    while warm_low < warm_high {
        let middle = (warm_low + warm_high) / 2;
        match fixture.read(&warm_cache, middle, 0).await {
            Ok(_) => warm_high = middle,
            Err(error) => {
                assert_eq!(error.kind(), ErrorKind::LimitExceeded);
                warm_low = middle + 1;
            }
        }
    }
    assert!(
        warm_low < cold_low,
        "warm admission ({warm_low}) must be strictly smaller than cold restore admission ({cold_low})"
    );
    let warm_read = fixture.read(&warm_cache, warm_low, 0).await.unwrap();
    assert!(matches!(warm_read, GraphRead::Cached(_)));
    let warm_graph = warm_read.restore(&warm_cache, &|| Ok(())).unwrap();
    assert!(
        !warm_graph
            .search(&[0.3, 0.1, 0.2], 32, 32, &|| Ok(()))
            .unwrap()
            .0
            .is_empty()
    );
    assert_eq!(
        fixture
            .read(&warm_cache, warm_low - 1, 0)
            .await
            .err()
            .unwrap()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        fixture
            .read(&warm_cache, warm_low, 1)
            .await
            .err()
            .unwrap()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert!(matches!(
        fixture
            .read(&warm_cache, warm_low + 100, 100)
            .await
            .unwrap(),
        GraphRead::Cached(_)
    ));

    let bytes = body_entry_bytes(fixture.tree.as_bytes().len(), held.body.bytes);
    let exact_capacity = PartitionCache::new(bytes);
    fixture.load(&exact_capacity).await;
    assert_eq!(exact_capacity.total_bytes(), bytes);
    let too_small = PartitionCache::new(bytes - 1);
    fixture.load(&too_small).await;
    assert_eq!(too_small.len(), 0);
}

#[tokio::test]
async fn historical_reads_and_racing_fills_preserve_newer_epoch_and_held_graphs() {
    let old = Fixture::new(Metric::L2, 1, 1);
    let new = Fixture::new(Metric::L2, 2, 1);
    let cache = PartitionCache::new(W as u64);
    let old_input = old.read(&cache, W, 0).await.unwrap();
    let held_new = new.load(&cache).await;
    let held_old = old_input.restore(&cache, &|| Ok(())).unwrap();
    assert_eq!(held_old.body.epoch, 1);
    assert_eq!(held_new.body.epoch, 2);
    assert!(matches!(
        new.read(&cache, W, 0).await.unwrap(),
        GraphRead::Cached(_)
    ));
    assert!(matches!(
        old.read(&cache, W, 0).await.unwrap(),
        GraphRead::Load(_)
    ));
    let other_index = Fixture::new(Metric::L2, 1, 2);
    assert!(matches!(
        other_index.read(&cache, W, 0).await.unwrap(),
        GraphRead::Load(_)
    ));
    // Queries retain a valid native owner after the cache and its other handles die.
    drop(cache);
    std::thread::scope(|scope| {
        for held in [held_old, held_new] {
            scope.spawn(move || {
                assert_eq!(
                    held.search(&[0.3, 0.1, 0.2], 7, 12, &|| Ok(()))
                        .unwrap()
                        .0
                        .len(),
                    7
                )
            });
        }
    });
}

#[tokio::test]
async fn corrupt_or_cancelled_inputs_never_publish_partial_bodies() {
    for case in 0..6 {
        let mut fixture = Fixture::new(Metric::L2, 1, 1);
        let descriptor_key = keys::graph_descriptor_key(fixture.index(), &fixture.tree, pk(1));
        let chunk_key = keys::graph_chunk_key(fixture.index(), &fixture.tree, pk(1), 0);
        match case {
            0 => {
                fixture.data.remove(&descriptor_key);
            }
            1 => {
                fixture.data.remove(&chunk_key);
            }
            2 => {
                let bytes = fixture.data.get_mut(&chunk_key).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
            }
            3 => fixture.put(
                keys::header_key(fixture.index(), &fixture.tree, pk(1)),
                PersistentValue::PartitionHeader(
                    PartitionHeader::new(1, 64, 1, PartitionState::Ready).unwrap(),
                ),
            ),
            4 => fixture.put(
                keys::graph_chunk_key(fixture.index(), &fixture.tree, pk(1), 1),
                PersistentValue::GraphChunk(GraphChunk(bytes::Bytes::from_static(b"extra"))),
            ),
            _ => {}
        }
        let cache = PartitionCache::new(W as u64);
        let result = match fixture.read(&cache, W, 0).await {
            Ok(input) => input
                .restore(&cache, &|| {
                    if case == 5 {
                        Err(Error::new(ErrorKind::Cancelled))
                    } else {
                        Ok(())
                    }
                })
                .map(|_| ()),
            Err(error) => Err(error),
        };
        assert_eq!(
            result.err().unwrap().kind(),
            if case == 5 {
                ErrorKind::Cancelled
            } else {
                ErrorKind::Corruption
            }
        );
        assert_eq!(cache.len(), 0, "case {case}");
    }
}

#[tokio::test]
async fn warm_hit_skips_descriptor_and_binding_tampering_is_caught_by_verify_and_maintenance() {
    let mut fixture = Fixture::new(Metric::L2, 1, 1);
    let cache = PartitionCache::new(W as u64);
    let loaded = fixture.load(&cache).await;

    // Warm hit validates against snapshot Header without issuing a GraphDescriptor read.
    let mut warm_txn = fixture.txn();
    let warm = read_graph(
        &mut warm_txn,
        &cache,
        &fixture.manifest,
        BodyRequest {
            tree_key: &fixture.tree,
            partition: pk(1),
            header: &fixture.header,
        },
        W,
        0,
        &|| Ok(()),
    )
    .await
    .unwrap();
    assert!(matches!(warm, GraphRead::Cached(_)));
    let raw = warm_txn.into_raw();
    assert_eq!(raw.gets, 0);
    assert_eq!(raw.scans, 0);

    // Same-epoch snapshot Header disagreement on count, threshold, or level still fails closed.
    for bad_header in [
        PartitionHeader::new(2, 63, 1, PartitionState::Ready).unwrap(),
        PartitionHeader::new(2, 65, 1, PartitionState::Ready).unwrap(),
        PartitionHeader::new(3, 64, 1, PartitionState::Ready).unwrap(),
    ] {
        let mut txn = fixture.txn();
        let error = read_graph(
            &mut txn,
            &cache,
            &fixture.manifest,
            BodyRequest {
                tree_key: &fixture.tree,
                partition: pk(1),
                header: &bad_header,
            },
            W,
            0,
            &|| Ok(()),
        )
        .await
        .err()
        .unwrap();
        assert_eq!(error.kind(), ErrorKind::Corruption);
    }

    // ADR 0019: Cold search defers 50 MiB centroid identity hashing to Index::verify
    // and maintenance transitions. Tampered GraphDescriptor binding or ChildEntry
    // centroids still restore panic-free on search, and fail closed in validate_encoded
    // (Index::verify) and admit_cached_validation (maintenance).
    let descriptor_key = keys::graph_descriptor_key(fixture.index(), &fixture.tree, pk(1));
    let codec = ValueCodec::for_index(&fixture.manifest);
    let PersistentValue::GraphDescriptor(mut descriptor) = codec
        .decode(
            &LogicalKey::GraphDescriptor {
                index: fixture.index(),
                tree_key: fixture.tree.clone(),
                partition: pk(1),
            },
            bytes::Bytes::copy_from_slice(&fixture.data[&descriptor_key]),
        )
        .unwrap()
    else {
        panic!()
    };
    descriptor.binding[0] ^= 1;
    fixture.put(
        descriptor_key,
        PersistentValue::GraphDescriptor(descriptor.clone()),
    );

    let cold_cache = PartitionCache::new(W as u64);
    let restored = fixture.load(&cold_cache).await;
    assert_eq!(cold_cache.len(), 1);
    let kernel = MetricKernel::new(3, Metric::L2).unwrap();
    let body = InternalBody::try_from_child_entries(&fixture.children, 3, &|| Ok(())).unwrap();
    let source = GraphSource {
        index: fixture.index(),
        tree: &fixture.tree,
        parent: pk(1),
        header: fixture.header,
        parameters: fixture
            .manifest
            .config()
            .local_graph()
            .unwrap()
            .parameters(),
    };
    assert_eq!(
        crate::search::local_hnsw::persistence::admit_cached_validation(
            &body,
            kernel,
            source,
            &descriptor,
            restored.partition(),
            W,
            &|| Ok(()),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Corruption,
        "maintenance must still reject search-cached graph with tampered binding"
    );

    // Tampered chunk checksum still fails closed on cold search load and projections upgrade.
    let chunk_key = keys::graph_chunk_key(fixture.index(), &fixture.tree, pk(1), 0);
    *fixture
        .data
        .get_mut(&chunk_key)
        .unwrap()
        .last_mut()
        .unwrap() ^= 1;
    let upgrade_cache = PartitionCache::new(W as u64);
    upgrade_cache.install(
        CacheKey::new(
            fixture.index(),
            fixture.tree.clone(),
            pk(1),
            PartitionKind::Internal,
        ),
        Arc::new(CachedBody::from_internal_body(
            fixture.header.cache_epoch(),
            loaded.children().clone(),
        )),
    );
    let upgrade_err = match fixture.read(&upgrade_cache, W, 0).await {
        Ok(input) => input.restore(&upgrade_cache, &|| Ok(())).err().unwrap(),
        Err(error) => error,
    };
    assert_eq!(upgrade_err.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn projection_cache_upgrades_to_graph_and_ignores_same_epoch_projection_fill() {
    let fixture = Fixture::new(Metric::L2, 1, 1);
    let source_cache = PartitionCache::new(W as u64);
    let graph = fixture.load(&source_cache).await;
    let key = CacheKey::new(
        fixture.manifest.logical_index_id(),
        fixture.tree.clone(),
        pk(1),
        PartitionKind::Internal,
    );
    let projections = Arc::new(CachedBody::from_internal_body(
        fixture.header.cache_epoch(),
        graph.children().clone(),
    ));
    let cache = PartitionCache::new(W as u64);
    cache.install(key.clone(), Arc::clone(&projections));
    let upgraded = fixture.load(&cache).await;
    assert_eq!(upgraded.children(), graph.children());
    let complete = cache.lookup(&key, fixture.header.cache_epoch()).unwrap();
    assert!(matches!(&complete.entries, BodyEntries::InternalGraph(_)));

    // An exact-routing scan can have started before the graph was published.
    // Its later same-epoch fill must retain the complete graph and projections.
    cache.install(key.clone(), projections);
    let retained = cache.lookup(&key, fixture.header.cache_epoch()).unwrap();
    assert!(Arc::ptr_eq(&complete, &retained));
    let loaded = fixture.read(&cache, W, 0).await.unwrap();
    assert!(matches!(loaded, GraphRead::Cached(_)));

    let next_epoch = fixture.header.cache_epoch() + 1;
    cache.install(
        key.clone(),
        Arc::new(CachedBody::from_internal_body(
            next_epoch,
            graph.children().clone(),
        )),
    );
    let newer = cache.lookup(&key, next_epoch).unwrap();
    assert!(matches!(&newer.entries, BodyEntries::Internal(_)));
}

#[tokio::test]
async fn query_workspace_reuses_and_grows_across_graphs_and_skips_exhaustive() {
    let small = Fixture::with_size(Metric::L2, 1, 1, 64, 4);
    let medium = Fixture::with_size(Metric::L2, 2, 1, 128, 4);
    let large = Fixture::with_size(Metric::L2, 3, 1, 256, 4);
    let cache = PartitionCache::new(W as u64);
    let small_graph = small.load(&cache).await;
    let medium_graph = medium.load(&cache).await;
    let large_graph = large.load(&cache).await;
    let query = [0.3_f32, 0.1, 0.2];
    let mut workspace = QueryWorkspace::default();

    // `beam >= n` must short-circuit without allocating a Workspace.
    let stats = medium_graph
        .search_with_workspace(&query, 128, 12, &mut workspace, &|| Ok(()))
        .unwrap();
    let mut exhaustive = workspace.candidates().to_vec();
    exhaustive.sort_unstable_by(|a, b| {
        crate::search::numeric::compare_finite(a.1, b.1).then_with(|| a.0.cmp(&b.0))
    });
    assert_eq!(stats.distances, 128);
    assert_eq!(stats.visits, 0);
    assert!(
        workspace.inner.is_none(),
        "exhaustive beam >= n must not allocate a Workspace"
    );
    let candidates_ptr = workspace.candidates_ptr();
    let medium_body =
        InternalBody::try_from_child_entries(&medium.children, 3, &|| Ok(())).unwrap();
    let exact_expected: Vec<_> = exact_search(
        &medium_body,
        MetricKernel::new(3, Metric::L2).unwrap(),
        &query,
        128,
        W,
        &|| Ok(()),
    )
    .unwrap()
    .into_iter()
    .map(|hit| {
        (
            medium_graph.children().keys()[hit.node as usize],
            hit.distance,
        )
    })
    .collect();
    assert_eq!(exhaustive, exact_expected);

    // First non-exhaustive visit allocates one workspace and reuses the
    // existing candidate buffer without reallocating.
    medium_graph
        .search_with_workspace(&query, 7, 12, &mut workspace, &|| Ok(()))
        .unwrap();
    let (cap_n, visited_ptr) = {
        let ws = workspace.inner.as_ref().expect("allocated workspace");
        (ws.max_nodes(), ws.visited_ptr())
    };
    assert_eq!(cap_n, 128);
    assert_eq!(workspace.candidates_ptr(), candidates_ptr);
    assert_eq!(
        workspace.candidates(),
        medium_graph.search(&query, 7, 12, &|| Ok(())).unwrap().0
    );

    small_graph
        .search_with_workspace(&query, 5, 10, &mut workspace, &|| Ok(()))
        .unwrap();
    assert_eq!(
        workspace.candidates(),
        small_graph.search(&query, 5, 10, &|| Ok(())).unwrap().0
    );
    assert_eq!(workspace.candidates_ptr(), candidates_ptr);
    {
        let ws = workspace.inner.as_ref().expect("reused workspace");
        assert_eq!(ws.max_nodes(), cap_n);
        assert_eq!(ws.visited_ptr(), visited_ptr);
    }

    // Growing `n` within the same 64-node word boundary (70 -> 128) prepares
    // in place via `Workspace::prepare` without reallocating the visited bitset
    // or candidate scratch buffer.
    let mid70 = Fixture::with_size(Metric::L2, 4, 1, 70, 4)
        .load(&cache)
        .await;
    let mut inplace_ws = QueryWorkspace::default();
    mid70
        .search_with_workspace(&query, 7, 12, &mut inplace_ws, &|| Ok(()))
        .unwrap();
    let ptr_70 = inplace_ws.inner.as_ref().unwrap().visited_ptr();
    let cand_ptr_70 = inplace_ws.candidates_ptr();
    assert_eq!(inplace_ws.inner.as_ref().unwrap().max_nodes(), 70);
    medium_graph
        .search_with_workspace(&query, 7, 12, &mut inplace_ws, &|| Ok(()))
        .unwrap();
    assert_eq!(inplace_ws.inner.as_ref().unwrap().max_nodes(), 128);
    assert_eq!(
        inplace_ws.inner.as_ref().unwrap().visited_ptr(),
        ptr_70,
        "Workspace::prepare must grow max_nodes in place without reallocating visited"
    );
    assert_eq!(
        inplace_ws.candidates_ptr(),
        cand_ptr_70,
        "reusable candidates buffer must not reallocate on equal beam"
    );

    // A larger graph grows cleanly in place and matches fresh-workspace search.
    large_graph
        .search_with_workspace(&query, 7, 12, &mut workspace, &|| Ok(()))
        .unwrap();
    assert_eq!(
        workspace.candidates(),
        large_graph.search(&query, 7, 12, &|| Ok(())).unwrap().0
    );
    assert_eq!(workspace.candidates_ptr(), candidates_ptr);
    let grown = workspace.inner.as_ref().expect("grown workspace");
    assert_eq!(grown.max_nodes(), 256);
}

#[tokio::test]
async fn oversized_query_workspace_shrinks_cleanly_under_tight_admit_ceiling() {
    let small = Fixture::with_size(Metric::L2, 1, 1, 64, 4);
    let large = Fixture::with_size(Metric::L2, 2, 1, 1024, 4);
    let cache = PartitionCache::new(W as u64);
    let small_graph = small.load(&cache).await;
    let large_graph = large.load(&cache).await;
    let query = [0.3_f32, 0.1, 0.2];
    let beam = 7;
    let ef = 12;

    let mut workspace = QueryWorkspace::default();
    large_graph
        .search_with_workspace(&query, beam, 256, &mut workspace, &|| Ok(()))
        .unwrap();
    let large_ws_bytes = workspace.allocated_bytes();
    let small_ws_bound = crate::search::local_hnsw::graph::workspace_bound(64).unwrap();
    let fresh_small_ws_bytes = Workspace::new(64, ef).unwrap().allocated_bytes();
    let cand_bytes = beam * size_of::<(PartitionKey, f64)>();
    assert!(
        large_ws_bytes > small_ws_bound,
        "larger parent workspace ({large_ws_bytes}) must exceed small workspace_bound ({small_ws_bound})"
    );

    // Choose a `working_bytes` ceiling 1 byte too tight to reuse the 1024-node
    // workspace, while still roomy enough for a fresh 64-node workspace + candidates.
    let body_bytes = small_graph.body.bytes as usize;
    let tight_working_bytes = body_bytes + large_ws_bytes - 1;
    let tight_small = RoutingGraph {
        body: Arc::clone(&small_graph.body),
        working_bytes: tight_working_bytes,
    };

    tight_small
        .search_with_workspace(&query, beam, ef, &mut workspace, &|| Ok(()))
        .unwrap();
    assert_eq!(
        workspace.candidates(),
        small_graph.search(&query, beam, ef, &|| Ok(())).unwrap().0
    );
    let shrunk_ws = workspace.inner.as_ref().expect("shrunk workspace");
    assert_eq!(shrunk_ws.max_nodes(), 64);
    assert!(workspace.allocated_bytes() <= small_ws_bound + cand_bytes);

    // Oversized candidate buffer from an exhaustive scan (1024 * 16 = 16 KiB)
    // must also shrink cleanly under a tight ceiling without breaking search.
    let mut wide_cand_ws = QueryWorkspace::default();
    large_graph
        .search_with_workspace(&query, 1024, 12, &mut wide_cand_ws, &|| Ok(()))
        .unwrap();
    let wide_cand_bytes = wide_cand_ws.allocated_bytes();
    assert!(wide_cand_bytes >= 1024 * size_of::<(PartitionKey, f64)>());
    let tight_for_cand = RoutingGraph {
        body: Arc::clone(&small_graph.body),
        working_bytes: body_bytes + fresh_small_ws_bytes + cand_bytes,
    };
    tight_for_cand
        .search_with_workspace(&query, beam, ef, &mut wide_cand_ws, &|| Ok(()))
        .unwrap();
    assert!(wide_cand_ws.allocated_bytes() <= fresh_small_ws_bytes + cand_bytes);

    // Below `body_bytes + fresh_small_ws_bytes + cand_bytes`, both reused and fresh fail closed.
    let too_tight = RoutingGraph {
        body: Arc::clone(&small_graph.body),
        working_bytes: body_bytes + fresh_small_ws_bytes + cand_bytes - 1,
    };
    assert_eq!(
        too_tight
            .search_with_workspace(&query, beam, ef, &mut workspace, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        too_tight
            .search_with_workspace(&query, beam, ef, &mut QueryWorkspace::default(), &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
}

#[tokio::test]
async fn cold_restore_drops_workspace_only_when_it_exceeds_restore_headroom() {
    use crate::runtime::routing_graph::{RoutingExecution, SearchGraphRequest};

    let small = Fixture::with_size(Metric::L2, 1, 1, 64, 4);
    let large = Fixture::with_size(Metric::L2, 2, 1, 1024, 4);
    let query = [0.3_f32, 0.1, 0.2];
    let beam = 7;
    let ef = 12;

    // Populate a large QueryWorkspace (1024 nodes, ef=256) and measure the
    // exact cold-restore phase footprint of `small`.
    let warm_large_cache = PartitionCache::new(W as u64);
    let large_graph = large.load(&warm_large_cache).await;
    let mut large_ws = QueryWorkspace::default();
    large_graph
        .search_with_workspace(&query, beam, 256, &mut large_ws, &|| Ok(()))
        .unwrap();
    let large_ws_bytes = large_ws.allocated_bytes();
    let large_visited_ptr = large_ws.inner.as_ref().unwrap().visited_ptr();

    let cold_cache = PartitionCache::new(0);
    let GraphRead::Load(probe_load) = small.read(&cold_cache, W, 0).await.unwrap() else {
        panic!("expected cold GraphLoad");
    };
    let restore_phase = probe_load.restore_phase_bytes;
    let exact_fit_working = restore_phase + large_ws_bytes;

    // 1. Exact headroom (`working_bytes == restore_phase + large_ws_bytes`):
    //    workspace fits during restore_uninstalled and MUST be retained in place!
    let exec_fit = RoutingExecution::inline_for_tests(exact_fit_working);
    let retained_ws = exec_fit
        .route_search_graph(
            &mut small.txn(),
            &cold_cache,
            &small.manifest,
            SearchGraphRequest {
                body: BodyRequest {
                    tree_key: &small.tree,
                    partition: pk(1),
                    header: &small.header,
                },
                retained_bytes: 0,
                query: &query,
                beam,
                ef_search: ef,
            },
            large_ws,
        )
        .await
        .unwrap();
    assert_eq!(retained_ws.inner.as_ref().unwrap().max_nodes(), 1024);
    assert_eq!(
        retained_ws.inner.as_ref().unwrap().visited_ptr(),
        large_visited_ptr,
        "workspace fitting restore headroom must be retained across cold restore"
    );

    // 2. 1 byte tighter (`working_bytes == restore_phase + large_ws_bytes - 1`):
    //    retaining `large_ws` across restore_uninstalled would exceed
    //    `routing_working_bytes`, so `execute_prefetched_graph` MUST drop it
    //    before restoring and allocate a fresh 64-node workspace afterward!
    let exec_tight = RoutingExecution::inline_for_tests(exact_fit_working - 1);
    let dropped_ws = exec_tight
        .route_search_graph(
            &mut small.txn(),
            &cold_cache,
            &small.manifest,
            SearchGraphRequest {
                body: BodyRequest {
                    tree_key: &small.tree,
                    partition: pk(1),
                    header: &small.header,
                },
                retained_bytes: 0,
                query: &query,
                beam,
                ef_search: ef,
            },
            retained_ws,
        )
        .await
        .unwrap();
    assert_eq!(
        dropped_ws.inner.as_ref().unwrap().max_nodes(),
        64,
        "oversized workspace exceeding restore headroom must be dropped before cold restore"
    );
}

#[tokio::test]
async fn below_graph_min_nodes_rejects_read_graph_fail_closed() {
    let fixture = Fixture::new(Metric::L2, 1, 1);
    let cache = PartitionCache::new(W as u64);
    let below_header = PartitionHeader::new(
        2,
        crate::storage::values::GRAPH_MIN_NODES - 1,
        1,
        PartitionState::Ready,
    )
    .unwrap();
    let mut txn = fixture.txn();
    let error = read_graph(
        &mut txn,
        &cache,
        &fixture.manifest,
        BodyRequest {
            tree_key: &fixture.tree,
            partition: pk(1),
            header: &below_header,
        },
        W,
        0,
        &|| Ok(()),
    )
    .await
    .err()
    .unwrap();
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn graph_batch_reclaims_trailing_cold_buffers_on_retained_growth() {
    let mut fixture = Fixture::new(Metric::L2, 1, 1);
    let dim = fixture.manifest.config().dimension();
    let kernel = MetricKernel::new(dim, Metric::L2).unwrap();
    let params = fixture
        .manifest
        .config()
        .local_graph()
        .unwrap()
        .parameters();
    let body = InternalBody::try_from_child_entries(&fixture.children, dim, &|| Ok(())).unwrap();
    for parent in [pk(2), pk(3)] {
        let records = build_records(
            &body,
            kernel,
            GraphSource {
                index: fixture.index(),
                tree: &fixture.tree,
                parent,
                header: fixture.header,
                parameters: params,
            },
            W,
            &|| Ok(()),
        )
        .unwrap()
        .records;
        fixture.put(
            keys::header_key(fixture.index(), &fixture.tree, parent),
            PersistentValue::PartitionHeader(fixture.header),
        );
        for entry in fixture.children.clone() {
            fixture.put(
                keys::child_entry_key(fixture.index(), &fixture.tree, parent, entry.child()),
                PersistentValue::ChildEntry(entry),
            );
        }
        fixture.put(
            keys::graph_descriptor_key(fixture.index(), &fixture.tree, parent),
            PersistentValue::GraphDescriptor(records.descriptor.clone()),
        );
        for (ordinal, chunk) in records.chunks() {
            fixture.put(
                keys::graph_chunk_key(fixture.index(), &fixture.tree, parent, ordinal),
                PersistentValue::GraphChunk(chunk),
            );
        }
    }

    let requests: Vec<_> = [pk(1), pk(2), pk(3)]
        .into_iter()
        .map(|partition| GraphBatchRequest {
            tree_key: &fixture.tree,
            partition,
            header: fixture.header,
        })
        .collect();
    let cold_cache = PartitionCache::new(0);
    let mut probe_txn = fixture.txn();
    let probe = GraphBatch::prepare(
        &mut probe_txn,
        &cold_cache,
        &fixture.manifest,
        &requests,
        W,
        0,
        &|| Ok(()),
    )
    .await
    .unwrap();
    let spec_metrics = |slot: &PreparedGraphSlot<'_>| -> (usize, usize) {
        let PreparedGraphSlot::ColdPending(spec) = slot else {
            panic!("expected ColdPending slot");
        };
        (spec.cold_restore_bytes, spec.buffered_bytes)
    };
    let (cold0, _) = spec_metrics(&probe.slots[0]);
    let (cold1, buf1) = spec_metrics(&probe.slots[1]);
    let (cold2, buf2) = spec_metrics(&probe.slots[2]);
    let max_cold = cold0.max(cold1).max(cold2);
    // Choose a working ceiling where all 3 cold graphs pack into one 6-leg
    // batch_scan under `retained == 0`, while growing `retained_now` to
    // `buf1 + buf2` on slot 1 fits serial slot 1 & slot 2 but forces slot 2's
    // speculative buffer to be reclaimed back to `ColdPending`.
    let working_limit = max_cold + buf1 + buf2;
    let grown_retained = buf1 + buf2;
    assert!(grown_retained + cold1 + buf2 > working_limit);

    let mut txn = fixture.txn();
    let mut batch = GraphBatch::prepare(
        &mut txn,
        &cold_cache,
        &fixture.manifest,
        &requests,
        working_limit,
        0,
        &|| Ok(()),
    )
    .await
    .unwrap();

    // Slot 0 packs all 3 cold graphs into one 6-leg lockstep batch_scan.
    let read0 = batch
        .next_read(&mut txn, working_limit, 0, 3, |_| Ok(0), &|| Ok(()))
        .await
        .unwrap();
    assert_eq!(batch.buffered_bytes, buf1 + buf2);
    let _g0 = read0.restore(&cold_cache, &|| Ok(())).unwrap();

    // Slot 1 observes unexpected caller retained growth: serial execution fits
    // (`grown_retained + cold1 <= working_limit`), so `admit_or_reclaim` must
    // drop trailing slot 2 back to `ColdPending` instead of returning LimitExceeded.
    let read1 = batch
        .next_read(
            &mut txn,
            working_limit,
            0,
            2,
            |_| Ok(grown_retained),
            &|| Ok(()),
        )
        .await
        .unwrap();
    assert_eq!(batch.buffered_bytes, 0);
    assert!(matches!(batch.slots[2], PreparedGraphSlot::ColdPending(_)));
    let _g1 = read1.restore(&cold_cache, &|| Ok(())).unwrap();

    // Slot 2 rescans cleanly with zero extra GraphDescriptor reads.
    let read2 = batch
        .next_read(
            &mut txn,
            working_limit,
            0,
            1,
            |_| Ok(grown_retained),
            &|| Ok(()),
        )
        .await
        .unwrap();
    let _g2 = read2.restore(&cold_cache, &|| Ok(())).unwrap();

    let raw = txn.into_raw();
    assert_eq!(raw.gets, 0);
    assert_eq!(
        raw.batch_sizes,
        vec![3],
        "reclaimed slot must reuse its prepared GraphDescriptor without re-reading it"
    );
    assert_eq!(
        raw.batch_scan_sizes,
        vec![6, 2],
        "initial 3-graph subwave + 1 rescan of the reclaimed trailing slot"
    );

    // Genuine LimitExceeded (`retained_now + cold1 > working_limit`) still
    // fails closed even after reclaiming all trailing speculative buffers.
    let mut txn_fail = fixture.txn();
    let mut batch_fail = GraphBatch::prepare(
        &mut txn_fail,
        &cold_cache,
        &fixture.manifest,
        &requests,
        working_limit,
        0,
        &|| Ok(()),
    )
    .await
    .unwrap();
    let _ = batch_fail
        .next_read(&mut txn_fail, working_limit, 0, 3, |_| Ok(0), &|| Ok(()))
        .await
        .unwrap();
    let err = batch_fail
        .next_read(
            &mut txn_fail,
            working_limit,
            0,
            2,
            |_| Ok(working_limit - cold1 + 1),
            &|| Ok(()),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    assert_eq!(batch_fail.buffered_bytes, 0);
}
