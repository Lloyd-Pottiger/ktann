use std::collections::BTreeMap;

use super::*;
use crate::api::{IndexConfig, LocalGraphConfig, LogicalIndexId, Metric};
use crate::search::local_hnsw::persistence::build_records;
use crate::search::local_hnsw::tests::{TestGraph, exact_search};
use crate::search::rabitq::CentroidQuery;
use crate::storage::ReadLogicalTxn;
use crate::storage::keys::{self, LogicalKey};
use crate::storage::test_support::{MockReadTxn, pk};
use crate::storage::values::{
    ChildEntry, GRAPH_MIN_NODES, GraphChunk, IndexLifecycle, PartitionTransition, PersistentValue,
    StoredHeader, ValueCodec,
};

const W: usize = 16 * 1024 * 1024;

async fn read_graph<T: LogicalReader>(
    txn: &mut T,
    cache: &PartitionCache,
    manifest: &IndexManifest,
    request: BodyRequest<'_>,
    working_bytes: usize,
    retained_bytes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<GraphRead> {
    let mut batch = GraphBatch::prepare(
        txn,
        cache,
        manifest,
        &[request],
        working_bytes,
        retained_bytes,
        check,
    )
    .await?;
    batch
        .next_read(
            txn,
            BatchMemory::fixed(working_bytes, retained_bytes, 0),
            check,
        )
        .await
}

impl RoutingGraph {
    fn search(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<(Vec<(PartitionKey, f64)>, Stats)> {
        let mut workspace = QueryWorkspace::default();
        let stats = self.search_with_workspace(
            &CentroidQuery::new(query)?,
            beam,
            ef,
            SearchMode::Query,
            &mut workspace,
            check,
        )?;
        Ok((workspace.candidates, stats))
    }
}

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
            Self::Load(load) => {
                let (key, body, routing) = load.restore_uninstalled(check)?;
                check()?;
                cache.install(key, body);
                Ok(routing)
            }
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
    for _ in 0..2 {
        let read = fixture
            .read(&cache, execution.working_byte_limit(), 1024)
            .await?;
        workspace = execution
            .route_search_graph_read(
                &cache,
                read,
                &CentroidQuery::new(&query).unwrap(),
                7,
                12,
                workspace,
            )
            .await?;
        let hits = workspace.candidates().to_vec();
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
    children: Vec<(PartitionKey, ChildEntry)>,
    data: BTreeMap<Vec<u8>, Vec<u8>>,
}

impl Fixture {
    fn new(metric: Metric, epoch: u64, index: u64) -> Self {
        Self::with_size(metric, epoch, index, GRAPH_MIN_NODES, 2)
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
        let epoch = epoch.max(1);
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
                (pk(u64::from(i) + 2), ChildEntry::new(vec))
            })
            .collect();
        let body = InternalBody::try_from_child_entries(&children, dim, &|| Ok(())).unwrap();
        let header = PartitionHeader::new_internal(
            2,
            count,
            epoch,
            None,
            PartitionTransition::Ready,
            u64::from(count),
            epoch,
            u64::from(count),
            body.child_digest(),
        )
        .unwrap();
        let mut fixture = Self {
            manifest,
            tree,
            header,
            children,
            data: BTreeMap::new(),
        };
        fixture.add_parent(pk(1));
        fixture
    }

    fn add_parent(&mut self, parent: PartitionKey) {
        let dim = self.manifest.config().dimension();
        let kernel = MetricKernel::new(dim, self.manifest.config().metric()).unwrap();
        let body = InternalBody::try_from_child_entries(&self.children, dim, &|| Ok(())).unwrap();
        let records = build_records(
            &body,
            kernel,
            GraphSource {
                index: self.index(),
                tree: &self.tree,
                parent,
                header: self.header,
                parameters: self.manifest.config().local_graph().unwrap().parameters(),
            },
            W,
            &|| Ok(()),
        )
        .unwrap()
        .records;
        self.put(
            keys::header_key(self.index(), &self.tree, parent),
            PersistentValue::PartitionHeader(StoredHeader::from(self.header)),
        );
        for (child, entry) in self.children.clone() {
            self.put(
                keys::child_entry_key(self.index(), &self.tree, parent, child),
                PersistentValue::ChildEntry(entry),
            );
        }
        self.put(
            keys::graph_descriptor_key(self.index(), &self.tree, parent),
            PersistentValue::GraphDescriptor(records.descriptor.clone()),
        );
        for (ordinal, chunk) in records.chunks() {
            self.put(
                keys::graph_chunk_key(self.index(), &self.tree, parent, ordinal),
                PersistentValue::GraphChunk(chunk),
            );
        }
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
        let header =
            crate::storage::topology::read_header(&mut txn, self.index(), &self.tree, pk(1))
                .await?;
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
        let raw = MockReadTxn::new(fixture.data.clone())
            .with_scan_item_cap(1)
            .with_fail_at_scan(fail_at_scan);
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
            let raw = txn.into_raw();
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
        fixture.load(&measure).await.body.bytes(),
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
        let mut scratch = Workspace::new(GRAPH_MIN_NODES as usize, 12).unwrap();
        let query = [0.3, 0.1, 0.2];
        let (expected, stats) = core
            .search(&query, 7, 12, &mut scratch, &|| Ok(()))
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
                .map(|hit| (fixture.children[hit.node as usize].0, hit.distance))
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
        let bytes = body_entry_bytes(fixture.tree.as_bytes().len(), warm.body.bytes());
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

    let bytes = body_entry_bytes(fixture.tree.as_bytes().len(), held.body.bytes());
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
    assert_eq!(held_old.body.epoch(), 1);
    assert_eq!(held_new.body.epoch(), 2);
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
                PersistentValue::PartitionHeader(StoredHeader::from(
                    PartitionHeader::new(1, 64, 1, None, PartitionTransition::Ready).unwrap(),
                )),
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

    // Same-epoch snapshot Header disagreement on count, digest, or level fails closed.
    for bad_header in [
        PartitionHeader::new_internal(
            2,
            GRAPH_MIN_NODES - 1,
            1,
            None,
            PartitionTransition::Ready,
            u64::from(GRAPH_MIN_NODES) - 1,
            1,
            u64::from(GRAPH_MIN_NODES) - 1,
            fixture.header.child_digest(),
        )
        .unwrap(),
        PartitionHeader::new_internal(
            2,
            GRAPH_MIN_NODES + 1,
            1,
            None,
            PartitionTransition::Ready,
            u64::from(GRAPH_MIN_NODES) + 1,
            1,
            u64::from(GRAPH_MIN_NODES) + 1,
            fixture.header.child_digest(),
        )
        .unwrap(),
        PartitionHeader::new_internal(
            3,
            GRAPH_MIN_NODES,
            1,
            None,
            PartitionTransition::Ready,
            u64::from(GRAPH_MIN_NODES),
            1,
            u64::from(GRAPH_MIN_NODES),
            fixture.header.child_digest(),
        )
        .unwrap(),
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

    // Tampered GraphDescriptor binding fails closed immediately on cold search
    // restore (offline `base_keys` binding is verified in `restore_graph_from_bytes`).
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
    fixture.put(descriptor_key, PersistentValue::GraphDescriptor(descriptor));

    let cold_cache = PartitionCache::new(W as u64);
    let binding_err = match fixture.read(&cold_cache, W, 0).await {
        Ok(input) => input.restore(&cold_cache, &|| Ok(())).err().unwrap(),
        Err(error) => error,
    };
    assert_eq!(binding_err.kind(), ErrorKind::Corruption);
    assert_eq!(cold_cache.len(), 0, "corrupt graph must never be cached");

    // Tampered chunk checksum still fails closed on cold search load and projections upgrade.
    let chunk_key = keys::graph_chunk_key(fixture.index(), &fixture.tree, pk(1), 0);
    *fixture
        .data
        .get_mut(&chunk_key)
        .unwrap()
        .last_mut()
        .unwrap() ^= 1;
    let upgrade_cache = PartitionCache::new(W as u64);
    let body = InternalBody::try_from_child_entries(&fixture.children, 3, &|| Ok(())).unwrap();
    upgrade_cache.install(
        CacheKey::new(
            fixture.index(),
            fixture.tree.clone(),
            pk(1),
            PartitionKind::Internal,
        ),
        Arc::new(CachedBody::from_internal_body(
            fixture.header.cache_epoch(),
            2,
            body,
        )),
    );
    let upgrade_err = match fixture.read(&upgrade_cache, W, 0).await {
        Ok(input) => input.restore(&upgrade_cache, &|| Ok(())).err().unwrap(),
        Err(error) => error,
    };
    assert_eq!(upgrade_err.kind(), ErrorKind::Corruption);
    let _ = loaded;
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
    let body = graph.partition().compact_internal_body().unwrap();
    let projections = Arc::new(CachedBody::from_internal_body(
        fixture.header.cache_epoch(),
        2,
        body.clone(),
    ));
    let cache = PartitionCache::new(W as u64);
    cache.install(key.clone(), Arc::clone(&projections));
    let upgraded = fixture.load(&cache).await;
    assert_eq!(upgraded.partition().compact_internal_body().unwrap(), body);
    let complete = cache
        .lookup_batch(1, |_| (key.as_ref(), fixture.header.cache_epoch()))
        .pop()
        .flatten()
        .unwrap();
    assert!(matches!(complete.entries(), BodyEntries::InternalGraph(_)));

    // An exact-routing scan can have started before the graph was published.
    // Its later same-epoch fill must retain the complete graph and projections.
    cache.install(key.clone(), projections);
    let retained = cache
        .lookup_batch(1, |_| (key.as_ref(), fixture.header.cache_epoch()))
        .pop()
        .flatten()
        .unwrap();
    assert!(Arc::ptr_eq(&complete, &retained));
    let loaded = fixture.read(&cache, W, 0).await.unwrap();
    assert!(matches!(loaded, GraphRead::Cached(_)));

    let next_epoch = fixture.header.cache_epoch() + 1;
    cache.install(
        key.clone(),
        Arc::new(CachedBody::from_internal_body(next_epoch, 2, body.clone())),
    );
    let newer = cache
        .lookup_batch(1, |_| (key.as_ref(), next_epoch))
        .pop()
        .flatten()
        .unwrap();
    assert!(matches!(newer.entries(), BodyEntries::Internal { .. }));
}

#[tokio::test]
async fn query_workspace_reuses_and_grows_across_graphs_and_skips_exhaustive() {
    let small = Fixture::with_size(Metric::L2, 1, 1, GRAPH_MIN_NODES, 4);
    let medium = Fixture::with_size(Metric::L2, 1, 2, 2 * GRAPH_MIN_NODES, 4);
    let large = Fixture::with_size(Metric::L2, 1, 3, 4 * GRAPH_MIN_NODES, 4);
    let cache = PartitionCache::new(W as u64);
    let small_graph = small.load(&cache).await;
    let medium_graph = medium.load(&cache).await;
    let large_graph = large.load(&cache).await;
    let query = [0.3_f32, 0.1, 0.2];
    let mut workspace = QueryWorkspace::default();
    const MEDIUM: usize = 2 * GRAPH_MIN_NODES as usize;

    // `beam >= n` must short-circuit without allocating a Workspace.
    let stats = medium_graph
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            MEDIUM,
            12,
            SearchMode::Query,
            &mut workspace,
            &|| Ok(()),
        )
        .unwrap();
    let mut exhaustive = workspace.candidates().to_vec();
    exhaustive.sort_unstable_by(|a, b| {
        crate::search::numeric::compare_finite(a.1, b.1).then_with(|| a.0.cmp(&b.0))
    });
    assert_eq!(stats.distances, MEDIUM);
    assert_eq!(stats.visits, 0);
    assert!(
        workspace.inner.is_none(),
        "exhaustive beam >= n must not allocate a Workspace"
    );
    let medium_body =
        InternalBody::try_from_child_entries(&medium.children, 3, &|| Ok(())).unwrap();
    let exact_expected: Vec<_> = exact_search(
        &medium_body,
        MetricKernel::new(3, Metric::L2).unwrap(),
        &query,
        MEDIUM,
    )
    .into_iter()
    .map(|hit| (medium_body.keys()[hit.node as usize], hit.distance))
    .collect();
    assert_eq!(exhaustive, exact_expected);

    // First non-exhaustive visit allocates one workspace.
    medium_graph
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            7,
            12,
            SearchMode::Query,
            &mut workspace,
            &|| Ok(()),
        )
        .unwrap();
    let cap_n = workspace
        .inner
        .as_ref()
        .expect("allocated workspace")
        .max_nodes();
    assert_eq!(cap_n, MEDIUM);
    assert_eq!(
        workspace.candidates(),
        medium_graph.search(&query, 7, 12, &|| Ok(())).unwrap().0
    );

    small_graph
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            5,
            10,
            SearchMode::Query,
            &mut workspace,
            &|| Ok(()),
        )
        .unwrap();
    assert_eq!(
        workspace.candidates(),
        small_graph.search(&query, 5, 10, &|| Ok(())).unwrap().0
    );
    assert_eq!(
        workspace
            .inner
            .as_ref()
            .expect("reused workspace")
            .max_nodes(),
        cap_n
    );

    // Growing `n` (`GRAPH_MIN_NODES + 6` -> `2 * GRAPH_MIN_NODES`) prepares the retained workspace for the larger graph.
    let mid70 = Fixture::with_size(Metric::L2, 1, 4, GRAPH_MIN_NODES + 6, 4)
        .load(&cache)
        .await;
    let mut inplace_ws = QueryWorkspace::default();
    mid70
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            7,
            12,
            SearchMode::Query,
            &mut inplace_ws,
            &|| Ok(()),
        )
        .unwrap();
    assert_eq!(
        inplace_ws.inner.as_ref().unwrap().max_nodes(),
        GRAPH_MIN_NODES as usize + 6
    );
    medium_graph
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            7,
            12,
            SearchMode::Query,
            &mut inplace_ws,
            &|| Ok(()),
        )
        .unwrap();
    assert_eq!(inplace_ws.inner.as_ref().unwrap().max_nodes(), MEDIUM);

    // A larger graph grows cleanly in place and matches fresh-workspace search.
    large_graph
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            7,
            12,
            SearchMode::Query,
            &mut workspace,
            &|| Ok(()),
        )
        .unwrap();
    assert_eq!(
        workspace.candidates(),
        large_graph.search(&query, 7, 12, &|| Ok(())).unwrap().0
    );
    let grown = workspace.inner.as_ref().expect("grown workspace");
    assert_eq!(grown.max_nodes(), 4 * GRAPH_MIN_NODES as usize);
}

#[tokio::test]
async fn oversized_query_workspace_shrinks_cleanly_under_tight_admit_ceiling() {
    let small = Fixture::with_size(Metric::L2, 1, 1, GRAPH_MIN_NODES, 4);
    let large = Fixture::with_size(Metric::L2, 1, 2, 8 * GRAPH_MIN_NODES, 4);
    let cache = PartitionCache::new(W as u64);
    let small_graph = small.load(&cache).await;
    let large_graph = large.load(&cache).await;
    let query = [0.3_f32, 0.1, 0.2];
    let beam = 7;
    let ef = 12;

    let mut workspace = QueryWorkspace::default();
    large_graph
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            beam,
            8 * GRAPH_MIN_NODES as usize,
            SearchMode::Query,
            &mut workspace,
            &|| Ok(()),
        )
        .unwrap();
    let large_ws_bytes = workspace.allocated_bytes();
    let small_ws_bound =
        crate::search::local_hnsw::graph::workspace_bound(GRAPH_MIN_NODES as usize).unwrap();
    let fresh_small_ws_bytes = Workspace::new(GRAPH_MIN_NODES as usize, ef)
        .unwrap()
        .allocated_bytes();
    let cand_bytes = beam * size_of::<(PartitionKey, f64)>();
    assert!(
        large_ws_bytes > small_ws_bound,
        "larger parent workspace ({large_ws_bytes}) must exceed small workspace_bound ({small_ws_bound})"
    );

    // Choose a `working_bytes` ceiling 1 byte too tight to reuse the large
    // workspace, while still roomy enough for a fresh minimum-size workspace + candidates.
    let body_bytes = small_graph.body.bytes() as usize;
    let tight_working_bytes = body_bytes + large_ws_bytes - 1;
    let tight_small = RoutingGraph {
        body: Arc::clone(&small_graph.body),
        working_bytes: tight_working_bytes,
    };

    tight_small
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            beam,
            ef,
            SearchMode::Query,
            &mut workspace,
            &|| Ok(()),
        )
        .unwrap();
    assert_eq!(
        workspace.candidates(),
        small_graph.search(&query, beam, ef, &|| Ok(())).unwrap().0
    );
    let shrunk_ws = workspace.inner.as_ref().expect("shrunk workspace");
    assert_eq!(shrunk_ws.max_nodes(), GRAPH_MIN_NODES as usize);
    assert!(workspace.allocated_bytes() <= small_ws_bound + cand_bytes);

    // Oversized candidate buffer from an exhaustive scan over the large graph
    // must also shrink cleanly under a tight ceiling without breaking search.
    let mut wide_cand_ws = QueryWorkspace::default();
    large_graph
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            8 * GRAPH_MIN_NODES as usize,
            12,
            SearchMode::Query,
            &mut wide_cand_ws,
            &|| Ok(()),
        )
        .unwrap();
    let wide_cand_bytes = wide_cand_ws.allocated_bytes();
    assert!(wide_cand_bytes >= 8 * GRAPH_MIN_NODES as usize * size_of::<(PartitionKey, f64)>());
    let tight_for_cand = RoutingGraph {
        body: Arc::clone(&small_graph.body),
        working_bytes: body_bytes + fresh_small_ws_bytes + cand_bytes,
    };
    tight_for_cand
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            beam,
            ef,
            SearchMode::Query,
            &mut wide_cand_ws,
            &|| Ok(()),
        )
        .unwrap();
    assert!(wide_cand_ws.allocated_bytes() <= fresh_small_ws_bytes + cand_bytes);

    // Below `body_bytes + fresh_small_ws_bytes + cand_bytes`, both reused and fresh fail closed.
    let too_tight = RoutingGraph {
        body: Arc::clone(&small_graph.body),
        working_bytes: body_bytes + fresh_small_ws_bytes + cand_bytes - 1,
    };
    assert_eq!(
        too_tight
            .search_with_workspace(
                &CentroidQuery::new(&query).unwrap(),
                beam,
                ef,
                SearchMode::Query,
                &mut workspace,
                &|| Ok(())
            )
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        too_tight
            .search_with_workspace(
                &CentroidQuery::new(&query).unwrap(),
                beam,
                ef,
                SearchMode::Query,
                &mut QueryWorkspace::default(),
                &|| Ok(())
            )
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
}

#[tokio::test]
async fn cold_restore_drops_workspace_only_when_it_exceeds_restore_headroom() {
    use crate::runtime::routing_graph::RoutingExecution;

    let small = Fixture::with_size(Metric::L2, 1, 1, GRAPH_MIN_NODES, 4);
    let large = Fixture::with_size(Metric::L2, 2, 1, 8 * GRAPH_MIN_NODES, 4);
    let query = [0.3_f32, 0.1, 0.2];
    let warm_cache = PartitionCache::new(W as u64);
    let mut large_ws = QueryWorkspace::default();
    large
        .load(&warm_cache)
        .await
        .search_with_workspace(
            &CentroidQuery::new(&query).unwrap(),
            7,
            8 * GRAPH_MIN_NODES as usize,
            SearchMode::Query,
            &mut large_ws,
            &|| Ok(()),
        )
        .unwrap();
    let large_ws_bytes = large_ws.allocated_bytes();

    let cold_cache = PartitionCache::new(0);
    let GraphRead::Load(probe) = small.read(&cold_cache, W, 0).await.unwrap() else {
        panic!("expected cold GraphLoad");
    };
    let exact_fit = probe.restore_phase_bytes + large_ws_bytes;
    let run = |working_bytes, ws| {
        let exec = RoutingExecution::for_tests(working_bytes);
        let small = &small;
        let cold_cache = &cold_cache;
        async move {
            let read = small.read(cold_cache, working_bytes, 0).await.unwrap();
            exec.route_search_graph_read(
                cold_cache,
                read,
                &CentroidQuery::new(&query).unwrap(),
                7,
                12,
                ws,
            )
            .await
            .unwrap()
        }
    };

    // Exact headroom retains the workspace in place; 1 byte tighter drops it before restore.
    let retained = run(exact_fit, large_ws).await;
    assert_eq!(
        retained.inner.as_ref().unwrap().max_nodes(),
        8 * GRAPH_MIN_NODES as usize
    );

    let dropped = run(exact_fit - 1, retained).await;
    assert_eq!(
        dropped.inner.as_ref().unwrap().max_nodes(),
        GRAPH_MIN_NODES as usize
    );
}

#[tokio::test]
async fn below_graph_min_nodes_rejects_read_graph_fail_closed() {
    let fixture = Fixture::new(Metric::L2, 1, 1);
    let cache = PartitionCache::new(W as u64);
    let below_header =
        PartitionHeader::new(2, GRAPH_MIN_NODES - 1, 1, None, PartitionTransition::Ready).unwrap();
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
async fn graph_batch_coalesces_cold_runs_and_falls_back_on_tight_headroom() {
    let mut fixture = Fixture::new(Metric::L2, 1, 1);
    fixture.add_parent(pk(2));
    fixture.add_parent(pk(3));
    let requests: Vec<_> = [pk(1), pk(2), pk(3)]
        .into_iter()
        .map(|partition| BodyRequest {
            tree_key: &fixture.tree,
            partition,
            header: &fixture.header,
        })
        .collect();
    let cold_cache = PartitionCache::new(0);

    // 1. Ample headroom: no point reads; one coalesced 6-leg batch_scan(6)
    //    reads every descriptor with its chunks and Child Entries.
    const AMPLE: usize = 4 * W;
    let mut txn = fixture.txn();
    let mut batch = GraphBatch::prepare(
        &mut txn,
        &cold_cache,
        &fixture.manifest,
        &requests,
        AMPLE,
        0,
        &|| Ok(()),
    )
    .await
    .unwrap();
    let max_cold = batch
        .slots
        .iter()
        .map(|slot| match slot {
            GraphSlot::Cold(spec) => spec.restore.peak,
            GraphSlot::Warm(..) => panic!("expected Cold slot"),
        })
        .max()
        .unwrap();
    for _ in 0..3 {
        let read = batch
            .next_read(&mut txn, BatchMemory::fixed(AMPLE, 0, 0), &|| Ok(()))
            .await
            .unwrap();
        assert!(matches!(read, GraphRead::Load(_)));
        read.restore(&cold_cache, &|| Ok(())).unwrap();
    }
    // Child Entry legs page at the body scan item limit; any continuation
    // pages of all three parents stay coalesced.
    let child_pages = (GRAPH_MIN_NODES as usize).div_ceil(BODY_SCAN_LIMITS.item_limit);
    let mut coalesced = vec![6];
    coalesced.resize(child_pages, 3);
    let raw = txn.into_raw();
    assert_eq!(
        (raw.gets, raw.batch_sizes, raw.batch_scan_sizes),
        (0, Vec::<usize>::new(), coalesced)
    );

    // 2. Tight headroom (`working_limit == max_cold`): scans fall back cleanly
    //    to 1-at-a-time.
    let mut tight_txn = fixture.txn();
    let mut tight = GraphBatch::prepare(
        &mut tight_txn,
        &cold_cache,
        &fixture.manifest,
        &requests,
        max_cold,
        0,
        &|| Ok(()),
    )
    .await
    .unwrap();
    for _ in 0..3 {
        tight
            .next_read(&mut tight_txn, BatchMemory::fixed(max_cold, 0, 0), &|| {
                Ok(())
            })
            .await
            .unwrap()
            .restore(&cold_cache, &|| Ok(()))
            .unwrap();
    }
    let tight_raw = tight_txn.into_raw();
    assert!(tight_raw.batch_sizes.is_empty());
    assert_eq!(tight_raw.batch_scan_sizes, vec![2, 2, 2]);

    // 3. Mixed warm/cold: warm pk(2) reads no graph record and breaks the run.
    let warm_cache = PartitionCache::new(W as u64);
    let warm_read = read_graph(
        &mut fixture.txn(),
        &warm_cache,
        &fixture.manifest,
        BodyRequest {
            tree_key: &fixture.tree,
            partition: pk(2),
            header: &fixture.header,
        },
        W,
        0,
        &|| Ok(()),
    )
    .await
    .unwrap();
    warm_read.restore(&warm_cache, &|| Ok(())).unwrap();
    let mut mixed_txn = fixture.txn();
    let mut mixed = GraphBatch::prepare(
        &mut mixed_txn,
        &warm_cache,
        &fixture.manifest,
        &requests,
        W,
        0,
        &|| Ok(()),
    )
    .await
    .unwrap();
    let r0 = mixed
        .next_read(&mut mixed_txn, BatchMemory::fixed(W, 0, 0), &|| Ok(()))
        .await
        .unwrap();
    let r1 = mixed
        .next_read(&mut mixed_txn, BatchMemory::fixed(W, 0, 0), &|| Ok(()))
        .await
        .unwrap();
    let r2 = mixed
        .next_read(&mut mixed_txn, BatchMemory::fixed(W, 0, 0), &|| Ok(()))
        .await
        .unwrap();
    assert!(matches!(
        (r0, r1, r2),
        (GraphRead::Load(_), GraphRead::Cached(_), GraphRead::Load(_))
    ));
    let mixed_raw = mixed_txn.into_raw();
    assert_eq!(
        (mixed_raw.batch_sizes, mixed_raw.batch_scan_sizes),
        (Vec::<usize>::new(), vec![2, 2])
    );

    // 4. Genuine LimitExceeded (`retained_now + cold > working_limit`) fails closed.
    let mut fail_txn = fixture.txn();
    let mut fail = GraphBatch::prepare(
        &mut fail_txn,
        &cold_cache,
        &fixture.manifest,
        &requests,
        max_cold,
        0,
        &|| Ok(()),
    )
    .await
    .unwrap();
    let err = fail
        .next_read(
            &mut fail_txn,
            BatchMemory::fixed(max_cold, 1, 0),
            &|| Ok(()),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
}
