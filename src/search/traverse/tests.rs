//! Traversal contracts spanning scheduling, snapshot reads and candidate collection.

/// Inline test execution + cache pair isolating traversal scheduling without a runtime.
struct GraphExecution {
    cache: PartitionCache,
    execution: RoutingExecution<'static>,
}

/// A shallow tree's leaf sorts before a taller tree's non-root graph body.
struct MixedDepthGraph {
    manifest: IndexManifest,
    kernel: VectorKernel,
    trees: [TreeKey; 2],
    items: Vec<(Vec<u8>, Vec<u8>)>,
}

const GRAPH_ROUTING_MODES: [RoutingMode; 2] = [RoutingMode::Exact, RoutingMode::PartitionLocalHnsw];

impl MixedDepthGraph {
    fn new() -> Self {
        use crate::storage::values::GRAPH_MIN_NODES;

        let manifest = local_graph_manifest();
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let mut fixture = Fixture::new(&manifest);
        let a = fixture.tree(0);
        let b = fixture.tree(1);
        let node_count = GRAPH_MIN_NODES;
        // After both roots, the shallow leaf sorts ahead of B's internal body.
        // Each internal partition carries GRAPH_MIN_NODES children so persisted
        // HNSW graphs are mandatory; 63 distant siblings stay outside beam=1.
        for (tree, parent, level, child, distance) in
            [(&a, 1, 2, 2, 0.0), (&b, 1, 3, 2, 10.0), (&b, 2, 2, 3, 1.0)]
        {
            fixture.header(tree, parent, level, node_count, PartitionState::Ready);
            let mut children = Vec::with_capacity(node_count as usize);
            children.push(ChildEntry::new(pk(child), vec![distance, 0.0]));
            fixture.child(tree, parent, child, [distance, 0.0]);
            for extra in 1..u64::from(node_count) {
                let sibling_pk = 100 + extra;
                let sibling_dist = 1_000.0 + extra as f32;
                children.push(ChildEntry::new(pk(sibling_pk), vec![sibling_dist, 0.0]));
                fixture.child(tree, parent, sibling_pk, [sibling_dist, 0.0]);
            }
            fixture.persist_local_graph(tree, parent, level, &children, &kernel);
        }
        fixture.header(&a, 2, 1, 1, PartitionState::Ready);
        fixture.entry(&a, 0, 2, "a", 0, [0.0, 0.0]);
        fixture.header(&b, 3, 1, 1, PartitionState::Ready);
        fixture.entry(&b, 1, 3, "b", 0, [1.0, 0.0]);
        let items = fixture.items;
        Self {
            manifest,
            kernel,
            trees: [a, b],
            items,
        }
    }

    /// Gives each case its own cache, optionally primed by searching only the taller tree.
    async fn execution(&self, mode: RoutingMode, warm: bool) -> GraphExecution {
        let execution = GraphExecution {
            cache: PartitionCache::new(1 << 20),
            execution: RoutingExecution::inline_for_tests(16 << 20),
        };
        if warm {
            self.search(&execution, &self.trees[1..], mode, 10)
                .await
                .unwrap();
            execution.execution.reset_graph_visits();
        }
        execution
    }

    async fn search(
        &self,
        execution: &GraphExecution,
        trees: &[TreeKey],
        mode: RoutingMode,
        partition_budget: u32,
    ) -> Result<TraversalOutcome> {
        let mut txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(self.items.clone()), &self.manifest);
        let mut coop = super::CoopBudget::new();
        super::traverse(
            &mut txn,
            &execution.cache,
            &self.kernel,
            TraversalRequest::new(&QUERY, trees, None, budgets(partition_budget, 10), 1)
                .unwrap()
                .with_routing_mode(mode)
                .with_ef_search(32)
                .unwrap(),
            &execution.execution,
            &mut coop,
        )
        .await
    }
}

#[tokio::test]
async fn mixed_depth_graph_prefetch_preserves_routing_and_budgets() {
    let fixture = MixedDepthGraph::new();
    for mode in GRAPH_ROUTING_MODES {
        for warm in [false, true] {
            for (budget, expected_ids, graph_visits) in [
                (3, vec![b"a".as_slice()], 2),
                (4, vec![b"a".as_slice()], 3),
                (5, vec![b"a".as_slice(), b"b".as_slice()], 3),
            ] {
                let execution = fixture.execution(mode, warm).await;
                let outcome = fixture
                    .search(&execution, &fixture.trees, mode, budget)
                    .await
                    .unwrap();
                assert_eq!(outcome.visited_partitions(), budget);
                assert_eq!(outcome.partition_budget_exhausted, budget < 5);
                assert_eq!(outcome.visited_leaf_entries(), expected_ids.len() as u64);
                assert_eq!(candidate_ids(&outcome), expected_ids);
                let expected_graph_visits = match mode {
                    RoutingMode::Exact => 0,
                    RoutingMode::PartitionLocalHnsw => graph_visits,
                };
                assert_eq!(execution.execution.graph_visits(), expected_graph_visits);
            }
        }
    }

    // ADR 0019 #2c: Exact reuses warm InternalGraph projections installed by HNSW
    // with zero body scans and zero local-graph visits.
    let warmed = fixture
        .execution(RoutingMode::PartitionLocalHnsw, true)
        .await;
    let mut txn =
        ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &fixture.manifest);
    let mut coop = super::CoopBudget::new();
    let outcome = super::traverse(
        &mut txn,
        &warmed.cache,
        &fixture.kernel,
        TraversalRequest::new(&QUERY, &fixture.trees[1..], None, budgets(10, 10), 1)
            .unwrap()
            .with_routing_mode(RoutingMode::Exact),
        &warmed.execution,
        &mut coop,
    )
    .await
    .unwrap();
    assert_eq!(candidate_ids(&outcome), vec![b"b".as_slice()]);
    assert_eq!(warmed.execution.graph_visits(), 0);
    assert_eq!(txn.into_raw().scans, 0);
}

#[tokio::test]
async fn mixed_depth_graph_prefetch_rejects_missing_descriptor() {
    for mode in GRAPH_ROUTING_MODES {
        // Cold HNSW miss must reject a missing GraphDescriptor with Corruption,
        // while ADR 0019 #2c Exact routes directly via SoA Child Entries without
        // reading GraphDescriptor or restoring HNSW.
        let mut cold_fixture = MixedDepthGraph::new();
        let cold_execution = cold_fixture.execution(mode, false).await;
        let descriptor = keys::graph_descriptor_key(id(1), &cold_fixture.trees[1], pk(2));
        cold_fixture.items.retain(|(key, _)| *key != descriptor);
        let cold_result = cold_fixture
            .search(&cold_execution, &cold_fixture.trees, mode, 10)
            .await;
        match mode {
            RoutingMode::PartitionLocalHnsw => {
                assert_eq!(cold_result.unwrap_err().kind(), ErrorKind::Corruption);
            }
            RoutingMode::Exact => {
                let outcome = cold_result.unwrap();
                assert_eq!(
                    candidate_ids(&outcome),
                    vec![b"a".as_slice(), b"b".as_slice()]
                );
                assert_eq!(cold_execution.execution.graph_visits(), 0);
                continue;
            }
        }

        // Per ADR 0019 #2d, a warm InternalGraph hit validated by the snapshot
        // Header's cache_epoch skips the GraphDescriptor KV read. Advancing the
        // Header epoch forces a cache miss that rejects the missing descriptor.
        let mut warm_fixture = MixedDepthGraph::new();
        let warm_execution = warm_fixture.execution(mode, true).await;
        let descriptor = keys::graph_descriptor_key(id(1), &warm_fixture.trees[1], pk(2));
        warm_fixture.items.retain(|(key, _)| *key != descriptor);
        let outcome = warm_fixture
            .search(&warm_execution, &warm_fixture.trees, mode, 10)
            .await
            .unwrap();
        assert_eq!(
            candidate_ids(&outcome),
            vec![b"a".as_slice(), b"b".as_slice()]
        );

        let header_key = keys::header_key(id(1), &warm_fixture.trees[1], pk(2));
        let codec = ValueCodec::for_index(&warm_fixture.manifest);
        let bumped = codec
            .encode(&PersistentValue::PartitionHeader(
                PartitionHeader::new(
                    2,
                    crate::storage::values::GRAPH_MIN_NODES,
                    1,
                    PartitionState::Ready,
                )
                .unwrap(),
            ))
            .unwrap();
        for (key, value) in &mut warm_fixture.items {
            if *key == header_key {
                *value = bumped.clone();
            }
        }
        let error = warm_fixture
            .search(&warm_execution, &warm_fixture.trees, mode, 10)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Corruption);
    }
}

#[tokio::test]
async fn mixed_depth_graph_prefetch_enforces_working_resource_admission() {
    let fixture = MixedDepthGraph::new();
    for mode in GRAPH_ROUTING_MODES {
        for warm in [false, true] {
            let execution = fixture.execution(mode, warm).await;
            let tight = RoutingExecution::inline_for_tests(1);
            // Start after the roots so their admission cannot mask a bypass at the mixed frontier.
            let mut state = super::Traversal::seed(&[], 10, None).unwrap();
            // Equal distances still order the leaf before the internal partition by tree.
            for (tree, level) in [(0, 1), (1, 2)] {
                state.frontier.inject(tree, pk(2), level).unwrap();
            }
            let request = TraversalRequest::new(&QUERY, &fixture.trees, None, budgets(10, 10), 128)
                .unwrap()
                .with_routing_mode(mode);
            let query = super::RaBitQQuery::new(&QUERY, Metric::L2).unwrap();
            let context = super::VisitContext {
                input_bytes: 0,
                execution: &tight,
                manifest: &fixture.manifest,
                cache: &execution.cache,
                kernel: fixture.kernel.metric_kernel(),
                query: &query,
                request,
            };
            let mut txn = ReadLogicalTxn::for_index(
                MockReadTxn::new(fixture.items.clone()),
                &fixture.manifest,
            );
            let mut coop = super::CoopBudget::new();
            assert_eq!(
                state
                    .run(&mut txn, &context, &mut coop)
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::LimitExceeded
            );
            assert_eq!(state.visited_leaf_entries, 1);
        }
    }
}

async fn traverse<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    kernel: &VectorKernel,
    request: TraversalRequest<'_>,
) -> Result<TraversalOutcome> {
    let execution = RoutingExecution::inline_for_tests(256 * 1024 * 1024);
    let mut coop = super::CoopBudget::new();
    super::traverse(txn, cache, kernel, request, &execution, &mut coop).await
}

use bytes::Bytes;

use crate::api::{
    CompareOp, DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric, Predicate, Result,
    SearchBudgets, Value,
};
use crate::storage::ReadLogicalTxn;
use crate::storage::keys::{self, TreeKey};
use crate::storage::test_support::{MockReadTxn, id, pk};
use crate::storage::values::{
    ChildEntry, DrainHeader, IndexLifecycle, IndexManifest, LeafEntry, PartitionHeader,
    PartitionState, PartitionSynopsis, PartitionTransition, PersistentValue, TreeManifest,
    ValueCodec,
};

use super::super::cache::PartitionCache;
use super::super::numeric::VectorKernel;
use super::super::predicate::{CompiledFilter, CompiledPredicate};
use super::super::rabitq::RaBitQ;
use super::{
    DEFAULT_LEAF_BEAM, ReadOps, RoutingExecution, RoutingMode, TraversalOutcome, TraversalRequest,
};

const DIMENSION: usize = 2;
const SEED: [u8; 32] = [9; 32];
/// The test query: at the L2 origin a stored vector's rough distance is
/// approximately its squared norm, so well-separated norms give a known
/// deterministic candidate order.
const QUERY: [f32; DIMENSION] = [0.0, 0.0];

fn manifest() -> IndexManifest {
    let fields = vec![
        FieldSchema::new("k", DataType::I64).expect("valid field"),
        FieldSchema::new("x", DataType::I64).expect("valid field"),
    ];
    let config = IndexConfig::new(DIMENSION, Metric::L2)
        .expect("valid config")
        .without_local_graph()
        .with_fields(fields)
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields");
    IndexManifest::new(IndexLifecycle::Active, id(1), config, SEED).expect("valid manifest")
}

fn local_graph_manifest() -> IndexManifest {
    let base = manifest();
    IndexManifest::new(
        IndexLifecycle::Active,
        id(1),
        base.config()
            .clone()
            .with_local_graph(crate::api::LocalGraphConfig::new(4, 32, SEED).unwrap()),
        SEED,
    )
    .expect("valid local-graph manifest")
}

fn tree_key(value: i64) -> TreeKey {
    TreeKey::encode(&[DataType::I64], &[Value::I64(value)]).expect("canonical tree key")
}

/// The Tree Manifest every fixture tree uses: ample reserved Partition Keys.
fn test_tree_manifest() -> TreeManifest {
    TreeManifest::new(pk(1_000))
}

fn tree_ref(key: &TreeKey) -> TreeKey {
    key.clone()
}

fn budgets(partitions: u32, _rerank: u32) -> SearchBudgets {
    SearchBudgets::new(1_024, partitions).expect("valid budgets")
}

fn encode(manifest: &IndexManifest, value: &PersistentValue) -> Vec<u8> {
    ValueCodec::for_index(manifest)
        .encode(value)
        .expect("encode value")
}

/// Accumulates encoded fixture state for one Logical Index.
struct Fixture<'a> {
    manifest: &'a IndexManifest,
    items: Vec<(Vec<u8>, Vec<u8>)>,
}

impl<'a> Fixture<'a> {
    fn new(manifest: &'a IndexManifest) -> Self {
        Self {
            manifest,
            items: Vec::new(),
        }
    }

    fn push(&mut self, key: Vec<u8>, value: PersistentValue) {
        self.items.push((key, encode(self.manifest, &value)));
    }

    /// Installs the Tree Manifest directory entry and returns the key.
    fn tree(&mut self, value: i64) -> TreeKey {
        let key = tree_key(value);
        self.push(
            keys::tree_manifest_key(self.manifest.logical_index_id(), &key),
            PersistentValue::TreeManifest(test_tree_manifest()),
        );
        key
    }

    fn header(
        &mut self,
        tree: &TreeKey,
        partition: u64,
        level: u32,
        count: u32,
        state: PartitionState,
    ) {
        self.push(
            keys::header_key(self.manifest.logical_index_id(), tree, pk(partition)),
            PersistentValue::PartitionHeader(
                PartitionHeader::new(level, count, 0, state).expect("valid header"),
            ),
        );
        if level == 1 && state == PartitionState::ReceivingSplit {
            self.push(
                keys::drain_header_key(self.manifest.logical_index_id(), tree, pk(partition)),
                PersistentValue::DrainHeader(DrainHeader::empty()),
            );
            if self.manifest.has_synopsis() {
                self.push(
                    keys::drain_synopsis_key(self.manifest.logical_index_id(), tree, pk(partition)),
                    PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(self.manifest)),
                );
            }
        }
    }

    fn state(&mut self, tree: &TreeKey, partition: u64, transition: PartitionTransition) {
        self.push(
            keys::state_key(self.manifest.logical_index_id(), tree, pk(partition)),
            PersistentValue::PartitionState(transition),
        );
    }

    /// Installs the exact incremental Synopsis for non-Tree-Key leaf field values `x`.
    fn synopsis(&mut self, tree: &TreeKey, _tree_value: i64, partition: u64, xs: &[i64]) {
        let mut synopsis = PartitionSynopsis::empty(self.manifest);
        for &x in xs {
            synopsis
                .expand(self.manifest, &[Value::I64(x)])
                .expect("expand synopsis");
        }
        self.push(
            keys::synopsis_key(self.manifest.logical_index_id(), tree, pk(partition)),
            PersistentValue::PartitionSynopsis(synopsis),
        );
    }

    fn entry(
        &mut self,
        tree: &TreeKey,
        _tree_value: i64,
        partition: u64,
        record_id: &str,
        x: i64,
        vector: [f32; DIMENSION],
    ) {
        let record_id = Bytes::copy_from_slice(record_id.as_bytes());
        let code = RaBitQ::quantize(&vector).expect("quantize");
        let entry = LeafEntry::new(record_id.clone(), vec![Value::I64(x)], code);
        self.push(
            keys::leaf_entry_key(
                self.manifest.logical_index_id(),
                tree,
                pk(partition),
                &record_id,
            )
            .expect("leaf entry key"),
            PersistentValue::LeafEntry(entry),
        );
    }

    fn child(&mut self, tree: &TreeKey, parent: u64, child: u64, centroid: [f32; DIMENSION]) {
        self.push(
            keys::child_entry_key(
                self.manifest.logical_index_id(),
                tree,
                pk(parent),
                pk(child),
            ),
            PersistentValue::ChildEntry(ChildEntry::new(pk(child), centroid)),
        );
    }

    /// Builds and persists a local-HNSW descriptor and chunks for a `Ready`
    /// internal partition whose `children` have already been pushed via `child`.
    fn persist_local_graph(
        &mut self,
        tree: &TreeKey,
        parent: u64,
        level: u32,
        children: &[ChildEntry],
        kernel: &VectorKernel,
    ) {
        let index = self.manifest.logical_index_id();
        let header = PartitionHeader::new(
            level,
            u32::try_from(children.len()).expect("child count fits u32"),
            0,
            PartitionState::Ready,
        )
        .expect("valid header");
        let body = crate::search::cache::InternalBody::try_from_child_entries(
            children,
            DIMENSION,
            &|| Ok(()),
        )
        .expect("valid internal body");
        let records = crate::search::local_hnsw::persistence::build_records(
            &body,
            kernel.metric_kernel(),
            crate::search::local_hnsw::persistence::GraphSource {
                index,
                tree,
                parent: pk(parent),
                header,
                parameters: self
                    .manifest
                    .config()
                    .local_graph()
                    .expect("local graph enabled")
                    .parameters(),
            },
            16 << 20,
            &|| Ok(()),
        )
        .expect("build local graph records")
        .records;
        self.push(
            keys::graph_descriptor_key(index, tree, pk(parent)),
            PersistentValue::GraphDescriptor(records.descriptor.clone()),
        );
        for (ordinal, chunk) in records.chunks() {
            self.push(
                keys::graph_chunk_key(index, tree, pk(parent), ordinal),
                PersistentValue::GraphChunk(chunk),
            );
        }
    }

    fn raw_entry(&mut self, tree: &TreeKey, partition: u64, record_id: &str, value: Vec<u8>) {
        let record_id = Bytes::copy_from_slice(record_id.as_bytes());
        self.items.push((
            keys::leaf_entry_key(
                self.manifest.logical_index_id(),
                tree,
                pk(partition),
                &record_id,
            )
            .expect("leaf entry key"),
            value,
        ));
    }

    fn raw_child(&mut self, tree: &TreeKey, parent: u64, child: u64, value: Vec<u8>) {
        self.items.push((
            keys::child_entry_key(
                self.manifest.logical_index_id(),
                tree,
                pk(parent),
                pk(child),
            ),
            value,
        ));
    }
}

fn compile_expr(predicate: Predicate, manifest: &IndexManifest) -> CompiledPredicate {
    match CompiledFilter::compile(predicate, manifest).expect("compile predicate") {
        CompiledFilter::Expr(compiled) => compiled,
        CompiledFilter::MatchAll | CompiledFilter::Unsatisfiable => {
            panic!("expected residual expression predicate")
        }
    }
}

async fn run(
    items: Vec<(Vec<u8>, Vec<u8>)>,
    manifest: &IndexManifest,
    trees: &[TreeKey],
    predicate: Option<Predicate>,
    budgets: SearchBudgets,
    beam: u32,
) -> Result<TraversalOutcome> {
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(items), manifest);
    let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel");
    let compiled = predicate.map(|predicate| compile_expr(predicate, manifest));
    let cache = PartitionCache::new(1 << 20);
    traverse(
        &mut txn,
        &cache,
        &kernel,
        TraversalRequest::new(&QUERY, trees, compiled.as_ref(), budgets, beam)
            .expect("valid request"),
    )
    .await
}

fn candidate_ids(outcome: &TraversalOutcome) -> Vec<&[u8]> {
    let mut candidates: Vec<_> = outcome.candidates().iter().collect();
    candidates.sort_unstable();
    candidates
        .into_iter()
        .map(|candidate| candidate.record_id().as_ref())
        .collect()
}

fn assert_corruption(result: Result<TraversalOutcome>) {
    assert_eq!(
        result.err().map(|error| error.kind()),
        Some(ErrorKind::Corruption)
    );
}

/// Runs the default corruption traversal: no predicate, generous
/// budgets, and the default beam.
async fn assert_corrupt(
    items: Vec<(Vec<u8>, Vec<u8>)>,
    manifest: &IndexManifest,
    trees: &[TreeKey],
) {
    assert_corruption(
        run(
            items,
            manifest,
            trees,
            None,
            budgets(16, 64),
            DEFAULT_LEAF_BEAM,
        )
        .await,
    );
}

#[tokio::test]
async fn traversal_reads_each_header_once_across_cache_modes() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 2, 2, PartitionState::Ready);
    fixture.child(&tree, 1, 2, [1.0, 0.0]);
    fixture.child(&tree, 1, 3, [2.0, 0.0]);
    for (partition, record_id, vector) in [(2, "a", [1.0, 0.0]), (3, "b", [2.0, 0.0])] {
        fixture.header(&tree, partition, 1, 1, PartitionState::Ready);
        fixture.entry(&tree, 1, partition, record_id, 1, vector);
    }
    let trees = [tree_ref(&tree)];
    let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel");
    for capacity in [0, 1, 1 << 20] {
        let cache = PartitionCache::new(capacity);
        for pass in 0..2 {
            let mut txn =
                ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
            let outcome = traverse(
                &mut txn,
                &cache,
                &kernel,
                TraversalRequest::new(&QUERY, &trees, None, budgets(8, 8), DEFAULT_LEAF_BEAM)
                    .expect("valid request"),
            )
            .await
            .expect("traverse");
            let raw = txn.into_raw();
            assert_eq!(
                raw.gets + raw.batch_sizes.iter().sum::<usize>(),
                3,
                "one Header read per visited partition: capacity={capacity}, pass={pass}"
            );
            let expected_scans = if capacity > 1 && pass == 1 { 0 } else { 3 };
            assert_eq!(
                raw.scans, expected_scans,
                "body scans: capacity={capacity}, pass={pass}"
            );
            assert_eq!(
                candidate_ids(&outcome),
                vec![b"a".as_slice(), b"b".as_slice()]
            );
            assert_eq!(outcome.visited_partitions(), 3);
            assert_eq!(outcome.visited_leaf_entries(), 2);
            assert!(!outcome.partition_budget_exhausted());
        }
    }
}

#[tokio::test]
async fn metadata_batches_are_bounded_and_read_each_key_once() {
    let manifest = manifest();
    let children = super::PARTITION_METADATA_BATCH as u32 + 6;
    let predicate = compile_expr(
        Predicate::Compare {
            field: FieldId(1),
            op: CompareOp::Eq,
            value: Value::I64(1),
        },
        &manifest,
    );
    for (level, predicate) in [(2, None), (1, None), (1, Some(&predicate))] {
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, level + 1, children, PartitionState::Ready);
        for partition in 2..u64::from(children) + 2 {
            fixture.child(&tree, 1, partition, [partition as f32, 0.0]);
            fixture.header(&tree, partition, level, 0, PartitionState::Ready);
            if level == 1 {
                fixture.synopsis(&tree, 1, partition, &[]);
            }
        }
        let trees = [tree_ref(&tree)];
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel");
        for capacity in [0, 1 << 20] {
            let cache = PartitionCache::new(capacity);
            for pass in 0..2 {
                let mut txn =
                    ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
                let outcome = traverse(
                    &mut txn,
                    &cache,
                    &kernel,
                    TraversalRequest::new(
                        &QUERY,
                        &trees,
                        predicate,
                        budgets(children + 2, 8),
                        4096,
                    )
                    .expect("valid request"),
                )
                .await
                .expect("traverse empty beam");
                assert_eq!(outcome.visited_partitions(), children + 1);
                assert!(!outcome.partition_budget_exhausted());
                let raw = txn.into_raw();
                assert!(
                    raw.batch_scan_sizes
                        .iter()
                        .all(|&size| { size <= super::BODY_PREFETCH_BATCH })
                );
                assert_eq!(raw.gets, 1, "only the root needs an individual Header read");
                // Cold/uncached filtered waves pair (Header, Synopsis); warm cached
                // passes skip KV Synopsis reads via epoch-validated PartitionCache hits.
                let keys_per_partition = if predicate.is_some() && (capacity == 0 || pass == 0) {
                    2
                } else {
                    1
                };
                assert_eq!(
                    raw.batch_sizes.iter().sum::<usize>(),
                    children as usize * keys_per_partition
                );
                assert!(
                    raw.batch_sizes
                        .iter()
                        .all(|&size| size <= super::PARTITION_METADATA_BATCH * keys_per_partition)
                );
                assert!(
                    raw.batch_sizes.len() == 2,
                    "partition metadata requests are coalesced"
                );
            }
        }
    }
}

#[tokio::test]
async fn metadata_batch_does_not_read_beyond_partition_budget() {
    let manifest = manifest();
    for level in [1, 2] {
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, level + 1, 3, PartitionState::Ready);
        for partition in 2..5 {
            fixture.child(&tree, 1, partition, [partition as f32, 0.0]);
        }
        fixture.header(&tree, 2, level, 0, PartitionState::Ready);
        fixture.header(&tree, 3, level, 0, PartitionState::Ready);
        // The last selected child is corrupt (missing Header), but it is not
        // encountered until the query can fund all four partition visits.
        for limit in 1..4 {
            let outcome = run(
                fixture.items.clone(),
                &manifest,
                &[tree_ref(&tree)],
                None,
                budgets(limit, 8),
                DEFAULT_LEAF_BEAM,
            )
            .await
            .expect("unfunded missing Header is not read");
            assert_eq!(outcome.visited_partitions(), limit);
            assert!(outcome.partition_budget_exhausted());
        }
        assert_corruption(
            run(
                fixture.items,
                &manifest,
                &[tree_ref(&tree)],
                None,
                budgets(4, 8),
                DEFAULT_LEAF_BEAM,
            )
            .await,
        );
    }
}

#[tokio::test]
async fn filtered_metadata_batch_validates_only_funded_synopses() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 2, 2, PartitionState::Ready);
    for partition in 2..4 {
        fixture.child(&tree, 1, partition, [partition as f32, 0.0]);
        fixture.header(&tree, partition, 1, 0, PartitionState::Ready);
    }
    fixture.synopsis(&tree, 1, 2, &[]);
    // The second leaf is corrupt, but must not be read until funded.
    for limit in [2, 3] {
        let result = run(
            fixture.items.clone(),
            &manifest,
            &[tree_ref(&tree)],
            Some(Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(1),
            }),
            budgets(limit, 8),
            DEFAULT_LEAF_BEAM,
        )
        .await;
        if limit == 2 {
            let outcome = result.expect("unfunded Synopsis is not read");
            assert_eq!(outcome.visited_partitions(), 2);
            assert!(outcome.partition_budget_exhausted());
        } else {
            assert_corruption(result);
        }
    }
}

#[tokio::test]
async fn empty_tree_visits_only_the_root() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 1, 0, PartitionState::Ready);
    fixture.synopsis(&tree, 1, 1, &[]);

    let outcome = run(
        fixture.items,
        &manifest,
        &[tree_ref(&tree)],
        None,
        budgets(8, 8),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(outcome.visited_partitions(), 1);
    assert_eq!(outcome.visited_leaf_entries(), 0);
    assert!(!outcome.partition_budget_exhausted());
    assert!(outcome.into_candidates().candidates().is_empty());
}

#[tokio::test]
async fn trees_advance_fairly_under_one_shared_budget() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let first = fixture.tree(1);
    fixture.header(&first, 1, 1, 2, PartitionState::Ready);
    fixture.synopsis(&first, 1, 1, &[0, 0]);
    fixture.entry(&first, 1, 1, "a4", 0, [2.0, 0.0]);
    fixture.entry(&first, 1, 1, "a16", 0, [4.0, 0.0]);
    let second = fixture.tree(2);
    fixture.header(&second, 1, 1, 2, PartitionState::Ready);
    fixture.synopsis(&second, 2, 1, &[0, 0]);
    fixture.entry(&second, 2, 1, "b1", 0, [1.0, 0.0]);
    fixture.entry(&second, 2, 1, "b9", 0, [3.0, 0.0]);
    let trees = vec![tree_ref(&first), tree_ref(&second)];

    // Both roots are seeded up front and every leaf is visited under a
    // generous budget; global selection owns their eventual ranking.
    let outcome = run(
        fixture.items.clone(),
        &manifest,
        &trees,
        None,
        budgets(16, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    let mut ids = candidate_ids(&outcome);
    ids.sort_unstable();
    assert_eq!(ids, vec![b"a16".as_slice(), b"a4", b"b1", b"b9"]);
    assert_eq!(outcome.visited_partitions(), 2);
    assert!(!outcome.partition_budget_exhausted());

    // Roots tie at distance zero, so enumeration order decides which tree
    // advances when the Partition budget funds only one visit.
    let outcome = run(
        fixture.items,
        &manifest,
        &trees,
        None,
        budgets(1, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(
        candidate_ids(&outcome),
        vec![b"a4".as_slice(), b"a16".as_slice()]
    );
    assert_eq!(outcome.visited_partitions(), 1);
    assert!(outcome.partition_budget_exhausted());
}

#[tokio::test]
async fn internal_distance_ties_break_to_the_smaller_partition_key() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    // A depth-2 tree whose two leaf children share one centroid, so the
    // expansion tie is decided by Partition Key alone.
    fixture.header(&tree, 1, 2, 2, PartitionState::Ready);
    fixture.header(&tree, 2, 1, 1, PartitionState::Ready);
    fixture.header(&tree, 3, 1, 1, PartitionState::Ready);
    fixture.synopsis(&tree, 1, 2, &[0]);
    fixture.synopsis(&tree, 1, 3, &[0]);
    fixture.child(&tree, 1, 2, [1.0, 0.0]);
    fixture.child(&tree, 1, 3, [1.0, 0.0]);
    fixture.entry(&tree, 1, 2, "p2", 0, [1.0, 0.0]);
    fixture.entry(&tree, 1, 3, "p3", 0, [2.0, 0.0]);
    let trees = vec![tree_ref(&tree)];

    // The exact natural partition count completes without exhaustion.
    let outcome = run(
        fixture.items.clone(),
        &manifest,
        &trees,
        None,
        budgets(3, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(
        candidate_ids(&outcome),
        vec![b"p2".as_slice(), b"p3".as_slice()]
    );
    assert_eq!(outcome.visited_partitions(), 3);
    assert!(!outcome.partition_budget_exhausted());

    // One visit fewer admits the tied children in Partition Key order.
    let outcome = run(
        fixture.items,
        &manifest,
        &trees,
        None,
        budgets(2, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(candidate_ids(&outcome), vec![b"p2".as_slice()]);
    assert_eq!(outcome.visited_partitions(), 2);
    assert!(outcome.partition_budget_exhausted());
}

#[tokio::test]
async fn empty_leaf_does_not_increase_entry_usage() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 2, 2, PartitionState::Ready);
    fixture.header(&tree, 2, 1, 0, PartitionState::Ready);
    fixture.header(&tree, 3, 1, 1, PartitionState::Ready);
    fixture.synopsis(&tree, 1, 2, &[]);
    fixture.synopsis(&tree, 1, 3, &[0]);
    fixture.child(&tree, 1, 2, [0.0, 0.0]);
    fixture.child(&tree, 1, 3, [2.0, 0.0]);
    fixture.entry(&tree, 1, 3, "x", 0, [1.0, 0.0]);

    let outcome = run(
        fixture.items,
        &manifest,
        &[tree_ref(&tree)],
        None,
        budgets(16, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(candidate_ids(&outcome), vec![b"x".as_slice()]);
    assert_eq!(outcome.visited_partitions(), 3);
    assert_eq!(outcome.visited_leaf_entries(), 1);
}

#[tokio::test]
async fn beam_prunes_leaf_visits_without_budget_exhaustion() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    // A depth-3 tree: root pk1; internals pk2, pk3; leaves pk4..pk7.
    fixture.header(&tree, 1, 3, 2, PartitionState::Ready);
    fixture.header(&tree, 2, 2, 2, PartitionState::Ready);
    fixture.header(&tree, 3, 2, 2, PartitionState::Ready);
    for leaf in [4_u64, 5, 6, 7] {
        fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
        fixture.synopsis(&tree, 1, leaf, &[0]);
    }
    fixture.child(&tree, 1, 2, [0.0, 0.0]);
    fixture.child(&tree, 1, 3, [10.0, 0.0]);
    fixture.child(&tree, 2, 4, [0.0, 0.0]);
    fixture.child(&tree, 2, 5, [1.0, 0.0]);
    fixture.child(&tree, 3, 6, [10.0, 0.0]);
    fixture.child(&tree, 3, 7, [11.0, 0.0]);
    fixture.entry(&tree, 1, 4, "e4", 0, [1.0, 0.0]);
    fixture.entry(&tree, 1, 5, "e5", 0, [2.0, 0.0]);
    fixture.entry(&tree, 1, 6, "e6", 0, [3.0, 0.0]);
    fixture.entry(&tree, 1, 7, "e7", 0, [4.0, 0.0]);
    let trees = vec![tree_ref(&tree)];

    // A wide beam admits every body.
    let outcome = run(
        fixture.items.clone(),
        &manifest,
        &trees,
        None,
        budgets(16, 64),
        4,
    )
    .await
    .expect("traverse");
    assert_eq!(
        candidate_ids(&outcome),
        vec![
            b"e4".as_slice(),
            b"e5".as_slice(),
            b"e6".as_slice(),
            b"e7".as_slice()
        ]
    );
    assert_eq!(outcome.visited_partitions(), 7);
    assert!(!outcome.partition_budget_exhausted());

    // Beam 2 admits one level-2 internal and two leaves: pk3's subtree is
    // pruned by the beam, not by any budget.
    let outcome = run(
        fixture.items.clone(),
        &manifest,
        &trees,
        None,
        budgets(16, 64),
        2,
    )
    .await
    .expect("traverse");
    assert_eq!(
        candidate_ids(&outcome),
        vec![b"e4".as_slice(), b"e5".as_slice()]
    );
    assert_eq!(outcome.visited_partitions(), 4);
    assert!(!outcome.partition_budget_exhausted());

    // Beam 1 is a greedy single path to the nearest leaf.
    let outcome = run(fixture.items, &manifest, &trees, None, budgets(16, 64), 1)
        .await
        .expect("traverse");
    assert_eq!(candidate_ids(&outcome), vec![b"e4".as_slice()]);
    assert_eq!(outcome.visited_partitions(), 3);
    assert!(!outcome.partition_budget_exhausted());
}

#[tokio::test]
async fn beam_selects_children_globally_across_same_level_parents() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 3, 2, PartitionState::Ready);
    fixture.header(&tree, 2, 2, 4, PartitionState::Ready);
    fixture.header(&tree, 3, 2, 4, PartitionState::Ready);
    fixture.child(&tree, 1, 2, [0.0, 0.0]);
    fixture.child(&tree, 1, 3, [1.0, 0.0]);

    for (leaf, distance, record_id) in [
        (4, 2.0, "a2"),
        (5, 3.0, "a3"),
        (6, 4.0, "a4"),
        (7, 5.0, "a5"),
    ] {
        fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
        fixture.child(&tree, 2, leaf, [distance, 0.0]);
        fixture.entry(&tree, 1, leaf, record_id, 0, [distance, 0.0]);
    }
    for (leaf, distance, record_id) in [
        (8, 0.1, "b01"),
        (9, 0.2, "b02"),
        (10, 6.0, "b6"),
        (11, 7.0, "b7"),
    ] {
        fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
        fixture.child(&tree, 3, leaf, [distance, 0.0]);
        fixture.entry(&tree, 1, leaf, record_id, 0, [distance, 0.0]);
    }

    let outcome = run(
        fixture.items,
        &manifest,
        &[tree_ref(&tree)],
        None,
        budgets(16, 64),
        4,
    )
    .await
    .expect("traverse");
    assert_eq!(
        candidate_ids(&outcome),
        vec![
            b"b01".as_slice(),
            b"b02".as_slice(),
            b"a2".as_slice(),
            b"a3".as_slice(),
        ]
    );
    assert_eq!(outcome.visited_partitions(), 7);
    assert!(!outcome.partition_budget_exhausted());
}

#[tokio::test]
async fn synopsis_pruning_skips_provably_nonmatching_leaves() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 2, 2, PartitionState::Ready);
    fixture.header(&tree, 2, 1, 2, PartitionState::Ready);
    fixture.header(&tree, 3, 1, 2, PartitionState::Ready);
    fixture.child(&tree, 1, 2, [0.0, 0.0]);
    fixture.child(&tree, 1, 3, [10.0, 0.0]);
    fixture.synopsis(&tree, 1, 2, &[1, 2]);
    fixture.synopsis(&tree, 1, 3, &[100, 101]);
    fixture.entry(&tree, 1, 2, "p", 1, [1.0, 0.0]);
    fixture.entry(&tree, 1, 2, "q", 2, [2.0, 0.0]);
    fixture.entry(&tree, 1, 3, "r", 100, [3.0, 0.0]);
    fixture.entry(&tree, 1, 3, "s", 101, [4.0, 0.0]);
    let trees = vec![tree_ref(&tree)];

    // pk2's synopsis proves no entry can equal 100: its entries are never
    // read nor charged. pk3 is MayMatch and filters exactly.
    let predicate = Predicate::Compare {
        field: FieldId(1),
        op: CompareOp::Eq,
        value: Value::I64(100),
    };
    let outcome = run(
        fixture.items.clone(),
        &manifest,
        &trees,
        Some(predicate),
        budgets(16, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(candidate_ids(&outcome), vec![b"r".as_slice()]);
    assert_eq!(outcome.visited_partitions(), 3);
    assert_eq!(outcome.visited_leaf_entries(), 2);
    assert!(!outcome.partition_budget_exhausted());

    // A predicate that always holds over pk2's synopsis is AllMatch:
    // evaluation is skipped but every entry is still charged and admitted.
    let always = Predicate::And(vec![
        Predicate::Compare {
            field: FieldId(1),
            op: CompareOp::GreaterOrEqual,
            value: Value::I64(1),
        },
        Predicate::Compare {
            field: FieldId(1),
            op: CompareOp::LessOrEqual,
            value: Value::I64(2),
        },
    ]);
    let outcome = run(
        fixture.items,
        &manifest,
        &trees,
        Some(always),
        budgets(16, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(
        candidate_ids(&outcome),
        vec![b"p".as_slice(), b"q".as_slice()]
    );
    assert_eq!(outcome.visited_leaf_entries(), 2);
}

#[tokio::test]
async fn candidate_cap_preserves_record_id_ties_and_reports_truncation() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 1, 3, PartitionState::Ready);
    fixture.synopsis(&tree, 1, 1, &[0, 0, 0]);
    // The candidate pool owns ranking; this checks traversal supplies the codes,
    // Record IDs and cap, then forwards the selected pool and truncation signal.
    fixture.entry(&tree, 1, 1, "b", 0, [1.0, 0.0]);
    fixture.entry(&tree, 1, 1, "a", 0, [1.0, 0.0]);
    fixture.entry(&tree, 1, 1, "c", 0, [3.0, 0.0]);

    // A single-candidate global rerank cap retains the deterministic tie winner.
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
    let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel");
    let cache = PartitionCache::new(1 << 20);
    let trees = [tree_ref(&tree)];
    let outcome = traverse(
        &mut txn,
        &cache,
        &kernel,
        TraversalRequest::new(&QUERY, &trees, None, budgets(16, 1), DEFAULT_LEAF_BEAM)
            .expect("valid request")
            .with_rerank_capacity(1)
            .expect("positive capacity"),
    )
    .await
    .expect("traverse");
    assert_eq!(candidate_ids(&outcome), vec![b"a".as_slice()]);
    assert_eq!(outcome.visited_leaf_entries(), 3);
    let selected = outcome.into_candidates().select().unwrap();
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].record_id().as_ref(), b"a");
}

#[tokio::test]
async fn non_root_split_family_searches_source_and_targets() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    // Transient fanout three: the draining source and both receiving
    // targets are reachable through the parent's current Child Entries.
    fixture.header(&tree, 1, 2, 3, PartitionState::Ready);
    fixture.child(&tree, 1, 2, [2.0, 0.0]);
    fixture.child(&tree, 1, 3, [0.0, 0.0]);
    fixture.child(&tree, 1, 4, [4.0, 0.0]);
    fixture.header(&tree, 2, 1, 1, PartitionState::DrainingSplit);
    fixture.state(
        &tree,
        2,
        PartitionTransition::DrainingSplit {
            left: pk(3),
            right: pk(4),
            started_at_unix_millis: 0,
        },
    );
    fixture.header(&tree, 3, 1, 1, PartitionState::ReceivingSplit);
    fixture.state(
        &tree,
        3,
        PartitionTransition::ReceivingSplit {
            source: pk(2),
            started_at_unix_millis: 0,
        },
    );
    fixture.header(&tree, 4, 1, 1, PartitionState::ReceivingSplit);
    fixture.state(
        &tree,
        4,
        PartitionTransition::ReceivingSplit {
            source: pk(2),
            started_at_unix_millis: 0,
        },
    );
    for leaf in [2_u64, 3, 4] {
        fixture.synopsis(&tree, 1, leaf, &[0]);
    }
    fixture.entry(&tree, 1, 2, "b", 0, [2.0, 0.0]);
    fixture.entry(&tree, 1, 3, "a", 0, [1.0, 0.0]);
    fixture.entry(&tree, 1, 4, "c", 0, [3.0, 0.0]);

    let outcome = run(
        fixture.items,
        &manifest,
        &[tree_ref(&tree)],
        None,
        budgets(16, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(
        candidate_ids(&outcome),
        vec![b"a".as_slice(), b"b".as_slice(), b"c".as_slice()]
    );
    assert_eq!(outcome.visited_partitions(), 4);
    assert_eq!(outcome.visited_leaf_entries(), 3);
    assert!(!outcome.partition_budget_exhausted());
}

#[tokio::test]
async fn splitting_root_searches_only_the_root_body() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 1, 1, PartitionState::Splitting);
    fixture.state(
        &tree,
        1,
        PartitionTransition::Splitting {
            left: pk(2),
            right: pk(3),
            started_at_unix_millis: 0,
        },
    );
    fixture.synopsis(&tree, 1, 1, &[0]);
    fixture.entry(&tree, 1, 1, "root", 0, [1.0, 0.0]);
    // Unexposed targets exist physically but stay unreachable to search.
    fixture.header(&tree, 2, 1, 1, PartitionState::ReceivingSplit);
    fixture.synopsis(&tree, 1, 2, &[0]);
    fixture.entry(&tree, 1, 2, "hidden", 0, [0.5, 0.0]);

    let outcome = run(
        fixture.items,
        &manifest,
        &[tree_ref(&tree)],
        None,
        budgets(16, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(candidate_ids(&outcome), vec![b"root".as_slice()]);
    assert_eq!(outcome.visited_partitions(), 1);
    assert_eq!(outcome.visited_leaf_entries(), 1);
}

#[tokio::test]
async fn draining_root_searches_root_and_both_targets() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 1, 1, PartitionState::DrainingSplit);
    fixture.state(
        &tree,
        1,
        PartitionTransition::DrainingSplit {
            left: pk(2),
            right: pk(3),
            started_at_unix_millis: 0,
        },
    );
    for (target, record_id, vector) in [(2_u64, "a", [1.0, 0.0]), (3_u64, "c", [3.0, 0.0])] {
        fixture.header(&tree, target, 1, 1, PartitionState::ReceivingSplit);
        fixture.state(
            &tree,
            target,
            PartitionTransition::ReceivingSplit {
                source: pk(1),
                started_at_unix_millis: 0,
            },
        );
        fixture.synopsis(&tree, 1, target, &[0]);
        fixture.entry(&tree, 1, target, record_id, 0, vector);
    }
    fixture.synopsis(&tree, 1, 1, &[0]);
    fixture.entry(&tree, 1, 1, "b", 0, [2.0, 0.0]);

    let outcome = run(
        fixture.items,
        &manifest,
        &[tree_ref(&tree)],
        None,
        budgets(16, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    let mut ids = candidate_ids(&outcome);
    ids.sort_unstable();
    assert_eq!(ids, vec![b"a".as_slice(), b"b", b"c"]);
    assert_eq!(outcome.visited_partitions(), 3);
    assert_eq!(outcome.visited_leaf_entries(), 3);
    assert!(!outcome.partition_budget_exhausted());
}

#[tokio::test]
async fn merging_source_is_searched_like_an_ordinary_partition() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 2, 2, PartitionState::Ready);
    fixture.child(&tree, 1, 2, [0.0, 0.0]);
    fixture.child(&tree, 1, 3, [2.0, 0.0]);
    fixture.header(&tree, 2, 1, 1, PartitionState::Merging);
    fixture.state(
        &tree,
        2,
        PartitionTransition::Merging {
            started_at_unix_millis: 0,
        },
    );
    fixture.synopsis(&tree, 1, 2, &[0]);
    fixture.entry(&tree, 1, 2, "a", 0, [1.0, 0.0]);
    fixture.header(&tree, 3, 1, 1, PartitionState::Ready);
    fixture.synopsis(&tree, 1, 3, &[0]);
    fixture.entry(&tree, 1, 3, "b", 0, [2.0, 0.0]);

    let outcome = run(
        fixture.items,
        &manifest,
        &[tree_ref(&tree)],
        None,
        budgets(16, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traverse");
    assert_eq!(
        candidate_ids(&outcome),
        vec![b"a".as_slice(), b"b".as_slice()]
    );
    assert_eq!(outcome.visited_partitions(), 3);
    assert_eq!(outcome.visited_leaf_entries(), 2);
}

#[tokio::test]
async fn missing_or_inconsistent_partition_headers_are_corruption() {
    for (case, root_level, child_level) in [
        ("missing root Header", None, None),
        ("missing child Header", Some(2), None),
        ("child level mismatch", Some(2), Some(2)),
    ] {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        if let Some(level) = root_level {
            fixture.header(&tree, 1, level, 1, PartitionState::Ready);
            fixture.child(&tree, 1, 2, [0.0, 0.0]);
        }
        if let Some(level) = child_level {
            fixture.header(&tree, 2, level, 0, PartitionState::Ready);
        }
        let outcome = run(
            fixture.items,
            &manifest,
            &[tree_ref(&tree)],
            None,
            budgets(16, 64),
            DEFAULT_LEAF_BEAM,
        )
        .await;
        assert_eq!(
            outcome.err().map(|error| error.kind()),
            Some(ErrorKind::Corruption),
            "{case}"
        );
    }
}

#[tokio::test]
async fn second_incoming_child_entry_is_corruption() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 3, 2, PartitionState::Ready);
    fixture.header(&tree, 2, 2, 1, PartitionState::Ready);
    fixture.header(&tree, 3, 2, 1, PartitionState::Ready);
    fixture.header(&tree, 4, 1, 0, PartitionState::Ready);
    fixture.child(&tree, 1, 2, [0.0, 0.0]);
    fixture.child(&tree, 1, 3, [1.0, 0.0]);
    fixture.child(&tree, 2, 4, [0.0, 0.0]);
    // A second incoming Child Entry for one non-root partition.
    fixture.child(&tree, 3, 4, [0.0, 0.0]);

    assert_corrupt(fixture.items, &manifest, &[tree_ref(&tree)]).await;
}

#[tokio::test]
async fn root_target_or_merge_states_are_corruption() {
    for state in [PartitionState::ReceivingSplit, PartitionState::Merging] {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 1, 0, state);

        assert_corrupt(fixture.items, &manifest, &[tree_ref(&tree)]).await;
    }
}

#[tokio::test]
async fn draining_root_requires_its_matching_state() {
    // The State value is missing entirely.
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 1, 0, PartitionState::DrainingSplit);
    assert_corrupt(fixture.items.clone(), &manifest, &[tree_ref(&tree)]).await;

    // Adding a State value with a different discriminator must also fail.
    fixture.state(
        &tree,
        1,
        PartitionTransition::Ready {
            started_at_unix_millis: 0,
        },
    );
    assert_corrupt(fixture.items, &manifest, &[tree_ref(&tree)]).await;
}

#[tokio::test]
async fn missing_synopsis_with_predicate_is_corruption() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 2, 1, PartitionState::Ready);
    fixture.child(&tree, 1, 2, [0.0, 0.0]);
    fixture.header(&tree, 2, 1, 1, PartitionState::Ready);
    fixture.entry(&tree, 1, 2, "x", 0, [1.0, 0.0]);

    let predicate = Predicate::Compare {
        field: FieldId(1),
        op: CompareOp::Eq,
        value: Value::I64(0),
    };
    assert_corruption(
        run(
            fixture.items,
            &manifest,
            &[tree_ref(&tree)],
            Some(predicate),
            budgets(16, 64),
            DEFAULT_LEAF_BEAM,
        )
        .await,
    );
}

#[tokio::test]
async fn malformed_entry_values_are_corruption() {
    // A truncated canonical Leaf Entry payload breaks the codec frame.
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 1, 1, PartitionState::Ready);
    fixture.synopsis(&tree, 1, 1, &[0, 1]);
    let mut value = encode(
        &manifest,
        &PersistentValue::LeafEntry(LeafEntry::new(
            Bytes::from_static(b"x"),
            vec![Value::I64(0)],
            RaBitQ::quantize(&[1.0, 0.0]).expect("quantize"),
        )),
    );
    value.pop();
    fixture.raw_entry(&tree, 1, "x", value);
    assert_corrupt(fixture.items.clone(), &manifest, &[tree_ref(&tree)]).await;

    // A conservative MayMatch synopsis requires loading the body. Even
    // though the entry's field would fail the exact predicate, its damaged
    // code must still be rejected before filtering can discard it.
    assert_corruption(
        run(
            fixture.items,
            &manifest,
            &[tree_ref(&tree)],
            Some(Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(1),
            }),
            budgets(16, 64),
            DEFAULT_LEAF_BEAM,
        )
        .await,
    );

    // A truncated canonical Child Entry payload likewise fails closed.
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 2, 1, PartitionState::Ready);
    let mut value = encode(
        &manifest,
        &PersistentValue::ChildEntry(ChildEntry::new(pk(2), vec![0.0, 0.0])),
    );
    value.pop();
    fixture.raw_child(&tree, 1, 2, value);
    assert_corrupt(fixture.items, &manifest, &[tree_ref(&tree)]).await;
}

#[tokio::test]
async fn duplicate_record_ids_across_leaves_are_corruption() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let first = fixture.tree(1);
    fixture.header(&first, 1, 1, 1, PartitionState::Ready);
    fixture.synopsis(&first, 1, 1, &[0]);
    fixture.entry(&first, 1, 1, "dup", 0, [1.0, 0.0]);
    let second = fixture.tree(2);
    fixture.header(&second, 1, 1, 1, PartitionState::Ready);
    fixture.synopsis(&second, 2, 1, &[0]);
    fixture.entry(&second, 2, 1, "dup", 0, [2.0, 0.0]);

    let outcome = run(
        fixture.items,
        &manifest,
        &[tree_ref(&first), tree_ref(&second)],
        None,
        budgets(16, 64),
        DEFAULT_LEAF_BEAM,
    )
    .await
    .expect("traversal succeeds before candidate selection");
    assert_eq!(
        outcome
            .into_candidates()
            .select()
            .err()
            .map(|error| error.kind()),
        Some(ErrorKind::Corruption)
    );
}

/// Exercises the production policy directly, without benchmark features.
async fn filtered_search(
    fixture: &Fixture<'_>,
    trees: &[TreeKey],
    visits: u32,
    beam: u32,
    working_bytes: usize,
    mode: RoutingMode,
) -> Result<TraversalOutcome> {
    let mut txn =
        ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), fixture.manifest);
    let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
    let predicate = compile_expr(
        Predicate::Compare {
            field: FieldId(1),
            op: CompareOp::Eq,
            value: Value::I64(100),
        },
        fixture.manifest,
    );
    let cache = PartitionCache::new(1 << 20);
    let execution = RoutingExecution::inline_for_tests(working_bytes);
    let mut coop = super::CoopBudget::new();
    super::traverse(
        &mut txn,
        &cache,
        &kernel,
        TraversalRequest::new(&QUERY, trees, Some(&predicate), budgets(visits, 64), beam)
            .unwrap()
            .with_routing_mode(mode),
        &execution,
        &mut coop,
    )
    .await
}

#[tokio::test]
async fn filtered_tree_allowances_are_independent_and_share_the_visit_budget() {
    for matching in [false, true] {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let a = fixture.tree(1);
        let b = fixture.tree(2);
        fixture.header(&a, 1, 2, 2, PartitionState::Ready);
        for leaf in [2, 3] {
            fixture.child(&a, 1, leaf, [leaf as f32, 0.0]);
            fixture.header(&a, leaf, 1, 1, PartitionState::Ready);
            fixture.synopsis(&a, 1, leaf, &[100]);
            fixture.entry(&a, 1, leaf, &format!("a{leaf}"), 100, [leaf as f32, 0.0]);
        }
        fixture.header(&b, 1, 3, 2, PartitionState::Ready);
        for (parent, leaf) in [(2, 4), (3, 5)] {
            let value = if matching && leaf == 5 { 100 } else { 0 };
            fixture.child(&b, 1, parent, [parent as f32, 0.0]);
            fixture.header(&b, parent, 2, 1, PartitionState::Ready);
            fixture.child(&b, parent, leaf, [leaf as f32, 0.0]);
            fixture.header(&b, leaf, 1, 1, PartitionState::Ready);
            // MayMatch does not prove an entry actually passes the predicate.
            fixture.synopsis(&b, 2, leaf, &[0, 200]);
            fixture.entry(&b, 2, leaf, &format!("b{leaf}"), value, [leaf as f32, 0.0]);
        }
        let trees = [tree_ref(&a), tree_ref(&b)];
        let result = filtered_search(&fixture, &trees, 7, 1, 1 << 20, RoutingMode::Exact)
            .await
            .unwrap();
        assert_eq!(result.visited_partitions(), 7);
        assert_eq!(result.visited_leaf_entries(), 3);
        assert!(!result.partition_budget_exhausted());
        assert_eq!(
            candidate_ids(&result),
            if matching {
                vec![b"a2".as_slice(), b"b5".as_slice()]
            } else {
                vec![b"a2".as_slice()]
            }
        );
        let limited = filtered_search(&fixture, &trees, 5, 1, 1 << 20, RoutingMode::Exact)
            .await
            .unwrap();
        assert_eq!(limited.visited_partitions(), 5);
        assert!(limited.partition_budget_exhausted());
    }
}

#[tokio::test]
async fn filtered_pending_growth_obeys_routing_working_bytes() {
    let manifest = manifest();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    fixture.header(&tree, 1, 2, 200, PartitionState::Ready);
    for child in 2..202 {
        fixture.child(&tree, 1, child, [child as f32, 0.0]);
    }
    // With accurate 24 B/entry accounting, retaining all 200 children exceeds 16 KiB.
    let result = filtered_search(
        &fixture,
        &[tree_ref(&tree)],
        200,
        1,
        16 << 10,
        RoutingMode::Exact,
    )
    .await;
    assert_eq!(result.unwrap_err().kind(), ErrorKind::LimitExceeded);
}

#[tokio::test]
async fn graph_exact_filtering_retains_children_for_replacement() {
    use crate::storage::values::GRAPH_MIN_NODES;

    let manifest = local_graph_manifest();
    let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    let node_count = GRAPH_MIN_NODES;
    fixture.header(&tree, 1, 2, node_count, PartitionState::Ready);
    let mut children = Vec::with_capacity(node_count as usize);
    for (leaf, value, distance) in [(2, 0, 1.0), (3, 100, 10.0)] {
        children.push(ChildEntry::new(pk(leaf), vec![distance, 0.0]));
        fixture.child(&tree, 1, leaf, [distance, 0.0]);
        fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
        fixture.synopsis(&tree, 1, leaf, &[value]);
        fixture.entry(&tree, 1, leaf, &format!("r{leaf}"), value, [distance, 0.0]);
    }
    for extra in 4..(2 + u64::from(node_count)) {
        let distance = 100.0 + extra as f32;
        children.push(ChildEntry::new(pk(extra), vec![distance, 0.0]));
        fixture.child(&tree, 1, extra, [distance, 0.0]);
        fixture.header(&tree, extra, 1, 1, PartitionState::Ready);
        fixture.synopsis(&tree, 1, extra, &[0]);
        fixture.entry(&tree, 1, extra, &format!("r{extra}"), 0, [distance, 0.0]);
    }
    fixture.persist_local_graph(&tree, 1, 2, &children, &kernel);
    let result = filtered_search(
        &fixture,
        &[tree_ref(&tree)],
        3,
        1,
        16 << 20,
        RoutingMode::Exact,
    )
    .await
    .unwrap();
    assert_eq!(candidate_ids(&result), vec![b"r3".as_slice()]);
    assert_eq!(result.visited_partitions(), 3);
    assert!(!result.partition_budget_exhausted());
    // `EffectiveLeaves` is orthogonal to `RoutingMode`: explicit
    // `PartitionLocalHnsw` with custom `ef_search` also falls back lazily on
    // filtered queries when HNSW-selected leaves run dry before `leaf_beam`.
    let graph = filtered_search(
        &fixture,
        &[tree_ref(&tree)],
        3,
        1,
        16 << 20,
        RoutingMode::PartitionLocalHnsw,
    )
    .await
    .unwrap();
    assert_eq!(candidate_ids(&graph), vec![b"r3".as_slice()]);
    assert_eq!(graph.visited_partitions(), 3);
    assert!(!graph.partition_budget_exhausted());
}

#[tokio::test]
async fn below_graph_min_nodes_routes_via_exact_scan_without_graph_descriptor() {
    use crate::api::LocalGraphConfig;
    use crate::storage::values::GRAPH_MIN_NODES;

    let base = manifest();
    let manifest = IndexManifest::new(
        IndexLifecycle::Active,
        id(1),
        base.config()
            .clone()
            .with_local_graph(LocalGraphConfig::new(4, 32, SEED).unwrap()),
        SEED,
    )
    .unwrap();
    let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
    let mut fixture = Fixture::new(&manifest);
    let tree = fixture.tree(1);
    let count = GRAPH_MIN_NODES - 1;
    fixture.header(&tree, 1, 2, count, PartitionState::Ready);
    for offset in 0..u64::from(count) {
        let leaf = offset + 2;
        let distance = (offset + 1) as f32;
        fixture.child(&tree, 1, leaf, [distance, 0.0]);
        fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
        fixture.entry(&tree, 1, leaf, &format!("r{leaf}"), 0, [distance, 0.0]);
    }
    let execution = GraphExecution {
        cache: PartitionCache::new(1 << 20),
        execution: RoutingExecution::inline_for_tests(16 << 20),
    };
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
    let mut coop = super::CoopBudget::new();
    let outcome = super::traverse(
        &mut txn,
        &execution.cache,
        &kernel,
        TraversalRequest::new(&QUERY, &[tree_ref(&tree)], None, budgets(10, 10), 2)
            .unwrap()
            .with_routing_mode(RoutingMode::PartitionLocalHnsw)
            .with_ef_search(32)
            .unwrap(),
        &execution.execution,
        &mut coop,
    )
    .await
    .unwrap();
    assert_eq!(
        candidate_ids(&outcome),
        vec![b"r2".as_slice(), b"r3".as_slice()]
    );
    assert_eq!(
        execution.execution.graph_visits(),
        0,
        "internal partitions below GRAPH_MIN_NODES must route via exact scan"
    );
}

mod filtered_tests {
    use super::*;

    async fn search(
        fixture: &Fixture<'_>,
        tree: &TreeKey,
        visits: u32,
        beam: u32,
    ) -> Result<TraversalOutcome> {
        filtered_search(
            fixture,
            &[tree_ref(tree)],
            visits,
            beam,
            1 << 20,
            RoutingMode::Exact,
        )
        .await
    }

    /// The matching leaf is below an internal branch discarded by ordinary beam=1.
    fn two_branches(fixture: &mut Fixture<'_>, matching: bool) -> TreeKey {
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 3, 2, PartitionState::Ready);
        for (parent, leaf, distance, value) in
            [(2, 4, 0.0, 0), (3, 5, 10.0, if matching { 100 } else { 0 })]
        {
            fixture.child(&tree, 1, parent, [distance, 0.0]);
            fixture.header(&tree, parent, 2, 1, PartitionState::Ready);
            fixture.child(&tree, parent, leaf, [distance, 0.0]);
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, leaf, &[value]);
            fixture.entry(&tree, 1, leaf, &format!("r{leaf}"), value, [distance, 0.0]);
        }
        tree
    }

    #[tokio::test]
    async fn may_match_without_hits_does_not_consume_leaf_allowance() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 2, 3, PartitionState::Ready);
        for leaf in 2..=4 {
            fixture.child(&tree, 1, leaf, [leaf as f32, 0.0]);
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            // Historical extrema permit 100, but only the final leaf has a match.
            fixture.synopsis(&tree, 1, leaf, &[0, 200]);
            fixture.entry(
                &tree,
                1,
                leaf,
                &format!("r{leaf}"),
                if leaf == 4 { 100 } else { 0 },
                [leaf as f32, 0.0],
            );
        }
        let result = search(&fixture, &tree, 10, 1).await.unwrap();
        assert_eq!(candidate_ids(&result), vec![b"r4".as_slice()]);
        assert_eq!(result.visited_leaf_entries(), 3);
        assert!(!result.partition_budget_exhausted());
    }

    #[tokio::test]
    async fn effective_leaves_resume_parents_and_obey_total_limits() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = two_branches(&mut fixture, true);
        let result = search(&fixture, &tree, 10, 1).await.unwrap();
        assert_eq!(candidate_ids(&result), vec![b"r5".as_slice()]);
        assert_eq!(result.visited_partitions(), 5);
        assert!(!result.partition_budget_exhausted());
        let limited = search(&fixture, &tree, 3, 1).await.unwrap();
        assert!(limited.candidates().is_empty());
        assert_eq!(limited.visited_partitions(), 3);
        assert!(limited.partition_budget_exhausted());
    }

    #[tokio::test]
    async fn all_rejected_leaves_finish_naturally_at_the_visit_limit() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = two_branches(&mut fixture, false);
        let result = search(&fixture, &tree, 5, 1).await.unwrap();
        assert_eq!(result.visited_partitions(), 5);
        assert!(result.candidates().is_empty());
        assert!(!result.partition_budget_exhausted());
    }

    #[tokio::test]
    async fn effective_leaves_refill_only_the_remaining_allowance() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 2, 4, PartitionState::Ready);
        for leaf in 2..=5 {
            let value = if leaf == 2 { 0 } else { 100 };
            fixture.child(&tree, 1, leaf, [leaf as f32, 0.0]);
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, leaf, &[0, 200]);
            fixture.entry(
                &tree,
                1,
                leaf,
                &format!("r{leaf}"),
                value,
                [leaf as f32, 0.0],
            );
        }
        for visits in [4, 10] {
            let result = search(&fixture, &tree, visits, 2).await.unwrap();
            assert_eq!(
                candidate_ids(&result),
                vec![b"r3".as_slice(), b"r4".as_slice()]
            );
            assert_eq!(result.visited_partitions(), 4);
            assert_eq!(result.visited_leaf_entries(), 3);
            assert!(!result.partition_budget_exhausted());
        }
    }

    #[tokio::test]
    async fn effective_leaf_target_does_not_skip_root_split_targets() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 1, 0, PartitionState::DrainingSplit);
        fixture.state(
            &tree,
            1,
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
                started_at_unix_millis: 0,
            },
        );
        fixture.synopsis(&tree, 1, 1, &[]);
        for leaf in [2, 3] {
            fixture.header(&tree, leaf, 1, 1, PartitionState::ReceivingSplit);
            fixture.state(
                &tree,
                leaf,
                PartitionTransition::ReceivingSplit {
                    source: pk(1),
                    started_at_unix_millis: 0,
                },
            );
            fixture.synopsis(&tree, 1, leaf, &[100]);
            fixture.entry(&tree, 1, leaf, &format!("r{leaf}"), 100, [leaf as f32, 0.0]);
        }
        let result = search(&fixture, &tree, 10, 1).await.unwrap();
        assert_eq!(result.candidates().len(), 2);
        assert_eq!(result.visited_partitions(), 3);
        assert!(!result.partition_budget_exhausted());
        let limited = search(&fixture, &tree, 2, 1).await.unwrap();
        assert_eq!(limited.candidates().len(), 1);
        assert!(limited.partition_budget_exhausted());
    }

    #[tokio::test]
    async fn per_tree_predicates_skip_synopsis_reads_on_match_all_trees() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let a = fixture.tree(1);
        let b = fixture.tree(2);
        // Tree A collapses to MatchAll: deliberately omit leaf Synopsis so any
        // Synopsis read on Tree A fails closed with Corruption.
        fixture.header(&a, 1, 2, 1, PartitionState::Ready);
        fixture.child(&a, 1, 2, [1.0, 0.0]);
        fixture.header(&a, 2, 1, 1, PartitionState::Ready);
        fixture.entry(&a, 1, 2, "a1", 5, [1.0, 0.0]);
        // Tree B carries a residual filter `x = 100` requiring Synopsis lookup.
        fixture.header(&b, 1, 2, 1, PartitionState::Ready);
        fixture.child(&b, 1, 2, [2.0, 0.0]);
        fixture.header(&b, 2, 1, 1, PartitionState::Ready);
        fixture.synopsis(&b, 2, 2, &[100]);
        fixture.entry(&b, 2, 2, "b1", 100, [2.0, 0.0]);

        let trees = [tree_ref(&a), tree_ref(&b)];
        let residual = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        let per_tree = [None, Some(residual)];
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel");
        let cache = PartitionCache::new(1 << 20);
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &trees,
                super::super::TraversalPredicates::PerTree(&per_tree),
                budgets(16, 16),
                DEFAULT_LEAF_BEAM,
            )
            .expect("valid request"),
        )
        .await
        .expect("per-tree traversal succeeds without reading MatchAll synopsis");
        assert_eq!(
            candidate_ids(&outcome),
            vec![b"a1".as_slice(), b"b1".as_slice()]
        );
        // 1 root batch (Header(A,1), Header(B,1) — zero speculative Synopsis reads
        // on internal roots!) + 1 leaf batch (Header(A,2), Header(B,2), Synopsis(B,2)):
        // zero Synopsis reads for MatchAll tree A or internal root B.
        let raw = txn.into_raw();
        assert_eq!(raw.gets, 0);
        assert_eq!(raw.batch_sizes, vec![2, 3]);
    }

    #[tokio::test]
    async fn funded_multi_tree_root_batching_respects_draining_budget_and_order() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let a = fixture.tree(1);
        let b = fixture.tree(2);
        let c = fixture.tree(3);

        // Tree A root is DrainingSplit (consumes 3 visits: root + left + right).
        fixture.header(&a, 1, 1, 1, PartitionState::DrainingSplit);
        fixture.state(
            &a,
            1,
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
                started_at_unix_millis: 0,
            },
        );
        fixture.synopsis(&a, 1, 1, &[100]);
        fixture.entry(&a, 1, 1, "a1", 100, [1.0, 0.0]);
        for (leaf, id_str, dist) in [(2_u64, "a2", 2.0), (3_u64, "a3", 3.0)] {
            fixture.header(&a, leaf, 1, 1, PartitionState::ReceivingSplit);
            fixture.state(
                &a,
                leaf,
                PartitionTransition::ReceivingSplit {
                    source: pk(1),
                    started_at_unix_millis: 0,
                },
            );
            fixture.synopsis(&a, 1, leaf, &[100]);
            fixture.entry(&a, 1, leaf, id_str, 100, [dist, 0.0]);
        }

        // Tree B root is a DrainingSplit leaf (consumes 3 visits).
        fixture.header(&b, 1, 1, 1, PartitionState::DrainingSplit);
        fixture.state(
            &b,
            1,
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
                started_at_unix_millis: 0,
            },
        );
        fixture.synopsis(&b, 2, 1, &[100]);
        fixture.entry(&b, 2, 1, "b1", 100, [4.0, 0.0]);
        for (leaf, id_str, dist) in [(2_u64, "b2", 5.0), (3_u64, "b3", 6.0)] {
            fixture.header(&b, leaf, 1, 1, PartitionState::ReceivingSplit);
            fixture.state(
                &b,
                leaf,
                PartitionTransition::ReceivingSplit {
                    source: pk(1),
                    started_at_unix_millis: 0,
                },
            );
            fixture.synopsis(&b, 2, leaf, &[100]);
            fixture.entry(&b, 2, leaf, id_str, 100, [dist, 0.0]);
        }

        // Tree C root is deliberately missing its Header (corrupt) to prove
        // `min(roots, remaining / 3)` never prefetches unfunded roots.
        let trees = [tree_ref(&a), tree_ref(&b), tree_ref(&c)];
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel");
        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
        let cache = PartitionCache::new(1 << 20);
        // Budget = 6 funds `min(3, 6 / 3) = 2` roots (A and B); both drain
        // all 6 visits so unfunded corrupt tree C is never read.
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &trees,
                Some(&predicate),
                budgets(6, 16),
                DEFAULT_LEAF_BEAM,
            )
            .expect("valid request"),
        )
        .await
        .expect("funded roots batch without reading unfunded corrupt tree C");
        assert_eq!(outcome.visited_partitions(), 6);
        assert!(outcome.partition_budget_exhausted());
        assert_eq!(
            candidate_ids(&outcome),
            vec![b"a1".as_slice(), b"a2", b"a3", b"b1", b"b2", b"b3",]
        );
        let raw = txn.into_raw();
        // Only the two DrainingSplit State reads use single `get`.
        assert_eq!(raw.gets, 2);
        // Batches: 1 root Header batch (2) + 1 level-1 root Synopsis batch (2),
        // then for A's 2 targets: primary (Header+Synopsis = 4) + DrainHeader batch (2, no DrainSynopsis),
        // then for B's 2 targets: primary (4) + DrainHeader batch (2).
        // Tree B's prefetched root metadata carries over without re-reading.
        assert_eq!(raw.batch_sizes, vec![2, 2, 4, 2, 4, 2]);
    }

    #[tokio::test]
    async fn visit_beam_batches_receiving_split_drain_sidecars_in_one_batch_get() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 2, 3, PartitionState::Ready);
        for (leaf, state, dist, val) in [
            (2_u64, PartitionState::ReceivingSplit, 1.0, 100),
            (3_u64, PartitionState::Ready, 2.0, 100),
            (4_u64, PartitionState::ReceivingSplit, 3.0, 100),
        ] {
            fixture.child(&tree, 1, leaf, [dist, 0.0]);
            fixture.header(&tree, leaf, 1, 1, state);
            if state == PartitionState::ReceivingSplit {
                fixture.state(
                    &tree,
                    leaf,
                    PartitionTransition::ReceivingSplit {
                        source: pk(9),
                        started_at_unix_millis: 0,
                    },
                );
            }
            fixture.synopsis(&tree, 1, leaf, &[val]);
            fixture.entry(&tree, 1, leaf, &format!("r{leaf}"), val, [dist, 0.0]);
        }

        let trees = [tree_ref(&tree)];
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel");
        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );

        // Unfiltered: 1 root get, 1 primary Header batch (3), 1 combined DrainHeader batch (2).
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
        let cache = PartitionCache::new(1 << 20);
        let unfiltered = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, None, budgets(16, 16), DEFAULT_LEAF_BEAM)
                .expect("valid request"),
        )
        .await
        .expect("unfiltered receiving-split beam");
        assert_eq!(
            candidate_ids(&unfiltered),
            vec![b"r2".as_slice(), b"r3", b"r4"]
        );
        let raw = txn.into_raw();
        assert_eq!(raw.gets, 1);
        assert_eq!(raw.batch_sizes, vec![3, 2]);

        // Filtered: 1 root get, 1 primary (Header+Synopsis) batch (6),
        // 1 combined DrainHeader batch (2; ReceivingSplit skips DrainSynopsis on search).
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
        let cache = PartitionCache::new(1 << 20);
        let filtered = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &trees,
                Some(&predicate),
                budgets(16, 16),
                DEFAULT_LEAF_BEAM,
            )
            .expect("valid request"),
        )
        .await
        .expect("filtered receiving-split beam");
        assert_eq!(
            candidate_ids(&filtered),
            vec![b"r2".as_slice(), b"r3", b"r4"]
        );
        let raw = txn.into_raw();
        assert_eq!(raw.gets, 1);
        assert_eq!(raw.batch_sizes, vec![6, 2]);
    }

    #[tokio::test]
    async fn unselected_duplicate_sibling_is_deferred_to_verify_while_selected_fails_closed() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 3, 2, PartitionState::Ready);
        fixture.header(&tree, 2, 2, 3, PartitionState::Ready);
        fixture.header(&tree, 3, 2, 3, PartitionState::Ready);
        fixture.child(&tree, 1, 2, [0.0, 0.0]);
        fixture.child(&tree, 1, 3, [1.0, 0.0]);

        // Both level-2 parents are visited under leaf_beam=4 (level-2 beam=2).
        // The four nearest leaves have unique parents; distant duplicate pk(5)
        // is shared by both parents outside top-4.
        fixture.child(&tree, 2, 4, [0.5, 0.0]);
        fixture.child(&tree, 2, 7, [0.6, 0.0]);
        fixture.child(&tree, 2, 5, [50.0, 0.0]);
        fixture.child(&tree, 3, 6, [1.0, 0.0]);
        fixture.child(&tree, 3, 8, [1.1, 0.0]);
        fixture.child(&tree, 3, 5, [51.0, 0.0]);
        for (leaf, dist, id_str) in [
            (4_u64, 0.5, "n1"),
            (7, 0.6, "n2"),
            (6, 1.0, "n3"),
            (8, 1.1, "n4"),
            (5, 50.0, "dup"),
        ] {
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            fixture.entry(&tree, 1, leaf, id_str, 0, [dist, 0.0]);
        }

        // Leaf beam 4 visits both level-2 parents, selects top-4 leaves
        // (pk4, pk7, pk6, pk8), and does not fail on unselected duplicate pk5.
        let narrow = run(
            fixture.items.clone(),
            &manifest,
            &[tree_ref(&tree)],
            None,
            budgets(16, 16),
            4,
        )
        .await
        .expect("unselected sibling duplicate does not abort narrow beam");
        assert_eq!(
            candidate_ids(&narrow),
            vec![b"n1".as_slice(), b"n2", b"n3", b"n4"]
        );

        // Wide beam selects both incoming edges to pk5 and fails closed as Corruption.
        assert_corrupt(fixture.items, &manifest, &[tree_ref(&tree)]).await;
    }

    #[tokio::test]
    async fn empty_internal_body_skips_scan_on_graphless_index() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 2, 0, PartitionState::Ready);

        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel");
        let cache = PartitionCache::new(1 << 20);
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                None,
                budgets(8, 8),
                DEFAULT_LEAF_BEAM,
            )
            .expect("valid request"),
        )
        .await
        .expect("empty internal root succeeds");
        assert_eq!(outcome.visited_partitions(), 1);
        assert!(outcome.candidates().is_empty());
        assert_eq!(txn.into_raw().scans, 0);
    }

    #[tokio::test]
    async fn prefetched_root_header_skips_root_header_kv_read() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        let root_header = PartitionHeader::new(2, 2, 0, PartitionState::Ready).expect("header");
        // Omit root Header from KV storage: traversal must consume the prefetched header.
        fixture.child(&tree, 1, 2, [1.0, 0.0]);
        fixture.child(&tree, 1, 3, [2.0, 0.0]);
        fixture.header(&tree, 2, 1, 1, PartitionState::Ready);
        fixture.entry(&tree, 1, 2, "a", 1, [1.0, 0.0]);
        fixture.header(&tree, 3, 1, 1, PartitionState::Ready);
        fixture.entry(&tree, 1, 3, "b", 1, [2.0, 0.0]);

        let trees = [tree_ref(&tree)];
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel");
        let cache = PartitionCache::new(1 << 20);
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, None, budgets(8, 8), DEFAULT_LEAF_BEAM)
                .expect("valid request")
                .with_prefetched_root_header(Some(root_header)),
        )
        .await
        .expect("traversal uses prefetched root header");
        assert_eq!(
            candidate_ids(&outcome),
            vec![b"a".as_slice(), b"b".as_slice()]
        );
        let raw = txn.into_raw();
        assert_eq!(raw.gets, 0, "root Header should not trigger a point get");
        assert_eq!(
            raw.batch_sizes,
            vec![2],
            "only the two leaf Headers are fetched"
        );
    }

    /// ReadOps wrapper around `MockReadTxn` that records every raw key passed
    /// to `batch_get` and range starts to `scan`/`batch_scan` so tests can verify
    /// FDB consecutive-key adjacency and exact fallback scan counts directly.
    struct RecordingReadTxn {
        inner: MockReadTxn,
        get_keys: Vec<Vec<u8>>,
        batch_keys: Vec<Vec<Vec<u8>>>,
        scanned_starts: Vec<Vec<u8>>,
    }

    impl RecordingReadTxn {
        fn new(items: impl IntoIterator<Item = (Vec<u8>, Vec<u8>)>) -> Self {
            Self {
                inner: MockReadTxn::new(items),
                get_keys: Vec::new(),
                batch_keys: Vec::new(),
                scanned_starts: Vec::new(),
            }
        }

        fn scan_count_with_prefix(&self, prefix: &[u8]) -> usize {
            self.scanned_starts
                .iter()
                .filter(|start| start.as_slice() == prefix)
                .count()
        }
    }

    impl ReadOps for RecordingReadTxn {
        async fn get(&mut self, key: bytes::Bytes) -> Result<Option<bytes::Bytes>> {
            self.get_keys.push(key.to_vec());
            self.inner.get(key).await
        }

        async fn batch_get(
            &mut self,
            keys: Vec<bytes::Bytes>,
        ) -> Result<Vec<Option<bytes::Bytes>>> {
            self.batch_keys
                .push(keys.iter().map(|k| k.to_vec()).collect());
            self.inner.batch_get(keys).await
        }

        async fn scan(
            &mut self,
            range: &crate::storage::keys::KeyRange,
            limits: crate::storage::backend::ScanLimits,
        ) -> Result<crate::storage::backend::ScanPage> {
            self.scanned_starts.push(range.start().to_vec());
            self.inner.scan(range, limits).await
        }

        async fn batch_scan(
            &mut self,
            ranges: &[crate::storage::keys::KeyRange],
            limits: crate::storage::backend::ScanLimits,
        ) -> Result<Vec<crate::storage::backend::ScanPage>> {
            for range in ranges {
                self.scanned_starts.push(range.start().to_vec());
            }
            self.inner.batch_scan(ranges, limits).await
        }
    }

    #[tokio::test]
    async fn synopsis_cache_hit_stale_epoch_and_cold_fdb_coalescing_parity() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 2, 4, PartitionState::Ready);
        // Leaves 2 & 4 are NoMatch (value=10); leaf 3 & 5 match (value=100).
        for (leaf, val, dist) in [(2, 10, 1.0), (3, 100, 2.0), (4, 10, 3.0), (5, 100, 4.0)] {
            fixture.child(&tree, 1, leaf, [dist, 0.0]);
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, leaf, &[val]);
            fixture.entry(&tree, 1, leaf, &format!("r{leaf}"), val, [dist, 0.0]);
        }
        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        let trees = [tree_ref(&tree)];
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();

        // 1. Uncached cold baseline (`capacity = 0`) decodes raw synopses without caching.
        let mut uncached_txn =
            ReadLogicalTxn::for_index(RecordingReadTxn::new(fixture.items.clone()), &manifest);
        let uncached_cache = PartitionCache::new(0);
        let uncached = traverse(
            &mut uncached_txn,
            &uncached_cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, Some(&predicate), budgets(16, 16), 4).unwrap(),
        )
        .await
        .unwrap();
        let uncached_raw = uncached_txn.into_raw();
        assert_eq!(candidate_ids(&uncached), vec![b"r3".as_slice(), b"r5"]);
        assert_eq!(uncached.visited_partitions(), 5);
        assert_eq!(uncached.visited_leaf_entries(), 2);
        // Cold batch_get_raw must place (Header, Synopsis) immediately adjacent
        // for every leaf so FDB coalesces each pair into one range read.
        assert_eq!(uncached_raw.batch_keys.len(), 1);
        assert_eq!(uncached_raw.batch_keys[0].len(), 8);
        for (idx, leaf) in [2_u64, 3, 4, 5].into_iter().enumerate() {
            assert_eq!(
                uncached_raw.batch_keys[0][idx * 2],
                keys::header_key(id(1), &tree, pk(leaf))
            );
            assert_eq!(
                uncached_raw.batch_keys[0][idx * 2 + 1],
                keys::synopsis_key(id(1), &tree, pk(leaf))
            );
        }

        // 2. Cold caching pass installs all 4 synopses (including NoMatch leaves).
        let cache = PartitionCache::new(1 << 20);
        let mut cold_txn =
            ReadLogicalTxn::for_index(RecordingReadTxn::new(fixture.items.clone()), &manifest);
        let cold = traverse(
            &mut cold_txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, Some(&predicate), budgets(16, 16), 4).unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(candidate_ids(&cold), candidate_ids(&uncached));
        assert_eq!(cold.visited_partitions(), uncached.visited_partitions());
        assert_eq!(cold.visited_leaf_entries(), uncached.visited_leaf_entries());
        assert_eq!(cold_txn.into_raw().batch_keys[0].len(), 8);

        // 3. Warm pass skips ALL KV Synopsis reads (only 4 Headers fetched!).
        let mut warm_txn =
            ReadLogicalTxn::for_index(RecordingReadTxn::new(fixture.items.clone()), &manifest);
        let warm = traverse(
            &mut warm_txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, Some(&predicate), budgets(16, 16), 4).unwrap(),
        )
        .await
        .unwrap();
        let warm_raw = warm_txn.into_raw();
        assert_eq!(candidate_ids(&warm), candidate_ids(&uncached));
        assert_eq!(warm.visited_partitions(), uncached.visited_partitions());
        assert_eq!(warm.visited_leaf_entries(), uncached.visited_leaf_entries());
        assert_eq!(warm_raw.batch_keys.len(), 1);
        assert_eq!(warm_raw.batch_keys[0].len(), 4);
        for (idx, leaf) in [2_u64, 3, 4, 5].into_iter().enumerate() {
            assert_eq!(
                warm_raw.batch_keys[0][idx],
                keys::header_key(id(1), &tree, pk(leaf))
            );
        }
        assert_eq!(warm_raw.inner.scans, 0);
        assert!(warm_raw.inner.batch_scan_sizes.is_empty());

        // 4. Stale epoch on leaf 2: bump leaf 2 epoch to 1 and make it match.
        let mut updated = fixture.items.clone();
        let codec = ValueCodec::for_index(&manifest);
        let h2_key = keys::header_key(id(1), &tree, pk(2));
        let s2_key = keys::synopsis_key(id(1), &tree, pk(2));
        let e2_key = keys::leaf_entry_key(id(1), &tree, pk(2), &Bytes::from_static(b"r2")).unwrap();
        let new_h2 = codec
            .encode(&PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 1, 1, PartitionState::Ready).unwrap(),
            ))
            .unwrap();
        let mut new_s2 = PartitionSynopsis::empty(&manifest);
        new_s2.expand(&manifest, &[Value::I64(100)]).unwrap();
        let new_s2 = codec
            .encode(&PersistentValue::PartitionSynopsis(new_s2))
            .unwrap();
        let new_e2 = codec
            .encode(&PersistentValue::LeafEntry(LeafEntry::new(
                Bytes::from_static(b"r2"),
                vec![Value::I64(100)],
                RaBitQ::quantize(&[1.0, 0.0]).unwrap(),
            )))
            .unwrap();
        for (k, v) in &mut updated {
            if *k == h2_key {
                *v = new_h2.clone();
            } else if *k == s2_key {
                *v = new_s2.clone();
            } else if *k == e2_key {
                *v = new_e2.clone();
            }
        }
        let mut stale_txn =
            ReadLogicalTxn::for_index(RecordingReadTxn::new(updated.clone()), &manifest);
        let stale = traverse(
            &mut stale_txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, Some(&predicate), budgets(16, 16), 4).unwrap(),
        )
        .await
        .unwrap();
        let stale_raw = stale_txn.into_raw();
        assert_eq!(candidate_ids(&stale), vec![b"r2".as_slice(), b"r3", b"r5"]);
        // Primary batch fetches 4 Headers; single stale follow-up dispatches to
        // `get_raw` for ONLY stale leaf 2's Synopsis!
        assert_eq!(stale_raw.batch_keys.len(), 1);
        assert_eq!(stale_raw.batch_keys[0].len(), 4);
        assert_eq!(
            stale_raw.get_keys,
            vec![keys::header_key(id(1), &tree, pk(1)), s2_key]
        );

        // 5. Subsequent search hits the refreshed epoch-1 synopsis with zero KV Synopsis reads.
        let mut refreshed_txn =
            ReadLogicalTxn::for_index(RecordingReadTxn::new(updated), &manifest);
        let refreshed = traverse(
            &mut refreshed_txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, Some(&predicate), budgets(16, 16), 4).unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(candidate_ids(&refreshed), candidate_ids(&stale));
        assert_eq!(refreshed_txn.into_raw().batch_keys.len(), 1);
    }

    #[tokio::test]
    async fn hnsw_non_root_internal_headers_batch_and_warm_beam_shortcut() {
        use crate::storage::values::GRAPH_MIN_NODES;

        let manifest = local_graph_manifest();
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        // 3-level tree: root (level 3) -> 4 graph-bearing level-2 internals -> 64 leaves each.
        fixture.header(&tree, 1, 3, 4, PartitionState::Ready);
        let mut next_pk = 10_u64;
        for parent_idx in 0..4_u64 {
            let parent = 2 + parent_idx;
            let parent_dist = (parent_idx + 1) as f32;
            fixture.child(&tree, 1, parent, [parent_dist, 0.0]);
            fixture.header(&tree, parent, 2, GRAPH_MIN_NODES, PartitionState::Ready);
            let mut children = Vec::with_capacity(GRAPH_MIN_NODES as usize);
            for offset in 0..u64::from(GRAPH_MIN_NODES) {
                let leaf = next_pk;
                next_pk += 1;
                let dist = parent_dist * 10.0 + offset as f32;
                children.push(ChildEntry::new(pk(leaf), vec![dist, 0.0]));
                fixture.child(&tree, parent, leaf, [dist, 0.0]);
                fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
                fixture.entry(
                    &tree,
                    1,
                    leaf,
                    &format!("p{parent}_l{leaf}"),
                    1,
                    [dist, 0.0],
                );
            }
            fixture.persist_local_graph(&tree, parent, 2, &children, &kernel);
        }

        let cache = PartitionCache::new(32 << 20);
        let execution = RoutingExecution::inline_for_tests(32 << 20);
        let trees = [tree_ref(&tree)];

        // Cold HNSW search with leaf_beam=8 (level-2 beam=4, level-1 beam=8 < 64):
        // all 4 level-2 internal Headers MUST be fetched in ONE batch_get (size 4),
        // not 4 serial point gets!
        let mut cold_txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
        let mut coop = super::super::CoopBudget::new();
        let cold = super::super::traverse(
            &mut cold_txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, None, budgets(64, 64), 8)
                .unwrap()
                .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                .with_ef_search(32)
                .unwrap(),
            &execution,
            &mut coop,
        )
        .await
        .unwrap();
        assert_eq!(execution.graph_visits(), 4);
        assert_eq!(cold.visited_partitions(), 1 + 4 + 8);
        let cold_raw = cold_txn.into_raw();
        // Gets = 1 root Header (ZERO serial level-2 Header or GraphDescriptor gets!).
        // Batches = 4 level-2 Headers + 4 cold GraphDescriptors + 8 leaf Headers.
        // Batch scans = 8 legs (4 * (ChildEntry, GraphChunk)) + 8 leaves.
        assert_eq!(cold_raw.gets, 1);
        assert_eq!(cold_raw.batch_sizes, vec![4, 4, 8]);
        assert_eq!(cold_raw.batch_scan_sizes, vec![8, 8]);

        // Warm HNSW search: 1 root get, 0 GraphDescriptor gets, 1 level-2 Header batch(4), 1 leaf Header batch(8).
        execution.reset_graph_visits();
        let mut warm_txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
        let warm = super::super::traverse(
            &mut warm_txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, None, budgets(64, 64), 8)
                .unwrap()
                .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                .with_ef_search(32)
                .unwrap(),
            &execution,
            &mut coop,
        )
        .await
        .unwrap();
        assert_eq!(candidate_ids(&warm), candidate_ids(&cold));
        assert_eq!(execution.graph_visits(), 4);
        let warm_raw = warm_txn.into_raw();
        assert_eq!(
            warm_raw.gets, 1,
            "only root Header uses single get when warm"
        );
        assert_eq!(warm_raw.batch_sizes, vec![4, 8]);
        assert_eq!(warm_raw.scans, 0);

        // Warm `beam >= n`: leaf_beam=128 >= GRAPH_MIN_NODES(64) routes through
        // `route_search_graph` (which enforces `routing_working_bytes` admission and
        // delegates to `RoutingGraph::search_with_workspace`'s exhaustive path).
        execution.reset_graph_visits();
        let mut wide_txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
        let wide = super::super::traverse(
            &mut wide_txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, None, budgets(512, 64), 128)
                .unwrap()
                .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                .with_ef_search(32)
                .unwrap(),
            &execution,
            &mut coop,
        )
        .await
        .unwrap();
        assert_eq!(
            execution.graph_visits(),
            4,
            "warm InternalGraph with beam >= n must route through route_search_graph"
        );
        assert_eq!(wide.visited_partitions(), 1 + 4 + 128);
        let wide_raw = wide_txn.into_raw();
        assert_eq!(wide_raw.gets, 1, "zero GraphDescriptor gets on warm graphs");
        assert_eq!(wide_raw.batch_sizes, vec![4, 128]);
        assert_eq!(
            wide_raw.scans, 120,
            "only the 120 newly reached leaves scan; all 4 warm InternalGraphs and 8 warm leaves hit cache"
        );

        // Warm `beam >= n` MUST enforce `routing_working_bytes` admission instead
        // of bypassing `GraphMemoryModel::warm_search`.
        let tight_execution = RoutingExecution::inline_for_tests(1_024);
        let mut tight_txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
        let err = super::super::traverse(
            &mut tight_txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, None, budgets(512, 64), 128)
                .unwrap()
                .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                .with_ef_search(32)
                .unwrap(),
            &tight_execution,
            &mut coop,
        )
        .await
        .expect_err("tight routing_working_bytes must fail closed on warm beam >= n");
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    }

    #[tokio::test]
    async fn multi_tree_root_batch_coalesces_ready_body_scans() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let mut trees = Vec::new();
        for t in 1..=16_i64 {
            let tree = fixture.tree(t);
            fixture.header(&tree, 1, 1, 1, PartitionState::Ready);
            fixture.entry(&tree, t, 1, &format!("t{t}"), 1, [t as f32, 0.0]);
            trees.push(tree);
        }
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let cache = PartitionCache::new(1 << 20);
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, None, budgets(64, 64), DEFAULT_LEAF_BEAM)
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(outcome.visited_partitions(), 16);
        assert_eq!(outcome.candidates().len(), 16);
        let raw = txn.into_raw();
        assert_eq!(raw.gets, 0, "all 16 root Headers must batch");
        assert_eq!(raw.batch_sizes, vec![16]);
        assert_eq!(raw.batch_scan_sizes, vec![16]);
        assert_eq!(
            raw.scans, 16,
            "every cold Ready root body scan must come from that single batch_scan"
        );
    }

    #[tokio::test]
    async fn lazy_hnsw_first_filtered_search_and_exact_fallback() {
        use crate::storage::values::GRAPH_MIN_NODES;

        let manifest = local_graph_manifest();
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let node_count = GRAPH_MIN_NODES;

        // Build a graph root where leaf 2 (nearest, dist=1) has value=10,
        // leaf 3 (dist=10) has value=100, and leaves 4..66 (dist=100+) have value=0.
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 2, node_count, PartitionState::Ready);
        let mut children = Vec::with_capacity(node_count as usize);
        for (leaf, value, dist) in [(2_u64, 10_i64, 1.0_f32), (3, 100, 10.0)] {
            children.push(ChildEntry::new(pk(leaf), vec![dist, 0.0]));
            fixture.child(&tree, 1, leaf, [dist, 0.0]);
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, leaf, &[value]);
            fixture.entry(&tree, 1, leaf, &format!("r{leaf}"), value, [dist, 0.0]);
        }
        for extra in 4..(2 + u64::from(node_count)) {
            let dist = 100.0 + extra as f32;
            children.push(ChildEntry::new(pk(extra), vec![dist, 0.0]));
            fixture.child(&tree, 1, extra, [dist, 0.0]);
            fixture.header(&tree, extra, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, extra, &[0]);
            fixture.entry(&tree, 1, extra, &format!("r{extra}"), 0, [dist, 0.0]);
        }
        fixture.persist_local_graph(&tree, 1, 2, &children, &kernel);

        let trees = [tree_ref(&tree)];
        let cache = PartitionCache::new(16 << 20);
        let execution = RoutingExecution::inline_for_tests(16 << 20);
        let mut coop = super::super::CoopBudget::new();

        // 1. High-selectivity filter (matches nearest HNSW leaf 2): completes via
        //    HNSW in 2 visits with ZERO Exact fallback!
        let high_sel = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(10),
            },
            &manifest,
        );
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
        let hit = super::super::traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, Some(&high_sel), budgets(10, 16), 1)
                .unwrap()
                .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                .with_ef_search(8)
                .unwrap(),
            &execution,
            &mut coop,
        )
        .await
        .unwrap();
        assert_eq!(execution.graph_visits(), 1);
        assert_eq!(candidate_ids(&hit), vec![b"r2".as_slice()]);
        assert_eq!(hit.visited_partitions(), 2);
        assert!(!hit.partition_budget_exhausted());

        // 2. Selective filter (misses nearest HNSW leaf 2, matches leaf 3):
        //    HNSW runs first, leaf 2 runs dry, lazy Exact fallback reuses the
        //    warm cached InternalGraph (0 extra KV scans for root!), skips leaf 2
        //    without revisiting or false Corruption, and finds r3 in 3 visits!
        let low_sel = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        execution.reset_graph_visits();
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
        let fallback = super::super::traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(&QUERY, &trees, Some(&low_sel), budgets(10, 16), 1)
                .unwrap()
                .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                .with_ef_search(8)
                .unwrap(),
            &execution,
            &mut coop,
        )
        .await
        .unwrap();
        assert_eq!(execution.graph_visits(), 1);
        assert_eq!(candidate_ids(&fallback), vec![b"r3".as_slice()]);
        assert_eq!(
            fallback.visited_partitions(),
            3,
            "root must not be double-charged during lazy Exact fallback"
        );
        assert!(!fallback.partition_budget_exhausted());
        let raw = txn.into_raw();
        assert_eq!(
            raw.scans, 1,
            "warm InternalGraph avoids rescanning root; only cold leaf 3 scans"
        );
    }

    #[tokio::test]
    async fn effective_leaves_wave_floor_and_anti_starvation() {
        let manifest = manifest();
        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();

        // 1. Wave floor prevents geometric Zeno collapse on 50% selectivity:
        //    100 leaves, every odd leaf matches; leaf_beam = 40.
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 2, 100, PartitionState::Ready);
        for i in 0..100_u64 {
            let leaf = 2 + i;
            let val = if i % 2 == 1 { 100 } else { 0 };
            fixture.child(&tree, 1, leaf, [(i + 1) as f32, 0.0]);
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, leaf, &[0, 200]);
            fixture.entry(
                &tree,
                1,
                leaf,
                &format!("r{leaf}"),
                val,
                [(i + 1) as f32, 0.0],
            );
        }
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
        let cache = PartitionCache::new(1 << 20);
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                Some(&predicate),
                budgets(200, 64),
                40,
            )
            .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(outcome.candidates().len(), 40);
        // Exact 40 matching leaves are at ordinals 1,3,...,79 -> 80 leaf visits + 1 root = 81.
        assert_eq!(outcome.visited_partitions(), 81);
        assert_eq!(outcome.visited_leaf_entries(), 80);
        assert!(!outcome.partition_budget_exhausted());
        let raw = txn.into_raw();
        // Old geometric shrinking (40->20->10->5->3->1->1) took 7 batches;
        // adaptive wave floor finishes in 2 metadata batches!
        assert!(
            raw.batch_sizes.len() <= 2,
            "expected <= 2 metadata batches, got {:?}",
            raw.batch_sizes
        );

        // 2. Anti-starvation: parent 2 (dist=1) has 20 non-matching leaves (dist=1..20),
        //    parent 3 (dist=2.5) has a matching leaf (dist=2.6). With leaf_beam=2,
        //    parent 3 MUST expand before draining all 20 far leaves of parent 2!
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 3, 2, PartitionState::Ready);
        fixture.child(&tree, 1, 2, [1.0, 0.0]);
        fixture.header(&tree, 2, 2, 20, PartitionState::Ready);
        for i in 0..20_u64 {
            let leaf = 10 + i;
            let dist = 1.0 + i as f32;
            fixture.child(&tree, 2, leaf, [dist, 0.0]);
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, leaf, &[0]);
            fixture.entry(&tree, 1, leaf, &format!("miss{i}"), 0, [dist, 0.0]);
        }
        fixture.child(&tree, 1, 3, [2.5, 0.0]);
        fixture.header(&tree, 3, 2, 1, PartitionState::Ready);
        fixture.child(&tree, 3, 100, [2.6, 0.0]);
        fixture.header(&tree, 100, 1, 1, PartitionState::Ready);
        fixture.synopsis(&tree, 1, 100, &[100]);
        fixture.entry(&tree, 1, 100, "near_hit", 100, [2.6, 0.0]);

        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
        let cache = PartitionCache::new(1 << 20);
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                Some(&predicate),
                budgets(10, 16),
                2,
            )
            .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(candidate_ids(&outcome), vec![b"near_hit".as_slice()]);
    }

    #[tokio::test]
    async fn traversal_tags_ready_leaf_provenance_only_for_ready_leaves() {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 2, 2, PartitionState::Ready);
        fixture.child(&tree, 1, 2, [1.0, 0.0]);
        fixture.header(&tree, 2, 1, 1, PartitionState::Merging);
        fixture.entry(&tree, 1, 2, "m1", 1, [1.0, 0.0]);
        fixture.child(&tree, 1, 3, [2.0, 0.0]);
        fixture.header(&tree, 3, 1, 1, PartitionState::Ready);
        fixture.entry(&tree, 1, 3, "m2", 1, [2.0, 0.0]);

        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let cache = PartitionCache::new(1 << 20);
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                None,
                budgets(16, 16),
                DEFAULT_LEAF_BEAM,
            )
            .unwrap(),
        )
        .await
        .unwrap();
        let selected = outcome.into_candidates().select().unwrap();
        assert_eq!(selected.len(), 2);
        let m1 = selected
            .iter()
            .find(|c| c.record_id().as_ref() == b"m1")
            .expect("merging leaf candidate");
        let m2 = selected
            .iter()
            .find(|c| c.record_id().as_ref() == b"m2")
            .expect("ready leaf candidate");
        assert_eq!(
            m1.ready_leaf(),
            None,
            "Merging leaf candidates must bypass record caching"
        );
        assert_eq!(
            m2.ready_leaf(),
            Some(crate::search::candidates::ReadyLeafRef {
                tree: 0,
                partition: pk(3),
                epoch: 0,
            })
        );
    }

    #[tokio::test]
    async fn lazy_hnsw_three_level_root_fallback_avoids_starvation() {
        use crate::storage::values::GRAPH_MIN_NODES;

        let manifest = local_graph_manifest();
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let node_count = GRAPH_MIN_NODES;

        // 3-level LocalGraphIndex:
        // - Root (pk=1, level=3, 64 children with HNSW graph):
        //   * pk=10 (dist=1.0): 40 non-matching leaves (dist=1.0..40.0, x=10).
        //     (< GRAPH_MIN_NODES, so pk=10 has NO level-1 fallback; only Root has
        //     a level-2 fallback parent!)
        //   * pk=11 (centroid dist=20.0, farther than pk=10's next remaining leaf
        //     at 17.0, so `drained_cap` — not just distance comparison — must
        //     promote it): holds 1 matching boundary leaf pk=2000 at dist=10.0
        //     (closer than pk=10's 24 remaining far leaves 17.0..40.0).
        //   * pk=12..74 (dist=100+): distant siblings to meet GRAPH_MIN_NODES.
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 3, node_count, PartitionState::Ready);

        let mut root_children = Vec::with_capacity(node_count as usize);
        // pk=10 (nearest level-2 parent, 40 non-matching leaves at dist=1..40).
        root_children.push(ChildEntry::new(pk(10), vec![1.0, 0.0]));
        fixture.child(&tree, 1, 10, [1.0, 0.0]);
        fixture.header(&tree, 10, 2, 40, PartitionState::Ready);
        for i in 0..40_u64 {
            let leaf = 1_000 + i;
            let dist = 1.0 + i as f32;
            fixture.child(&tree, 10, leaf, [dist, 0.0]);
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, leaf, &[10]);
            fixture.entry(&tree, 1, leaf, &format!("miss{i}"), 10, [dist, 0.0]);
        }

        // pk=11 (second level-2 parent, centroid 20.0 > 17.0, near leaf at 10.0).
        root_children.push(ChildEntry::new(pk(11), vec![20.0, 0.0]));
        fixture.child(&tree, 1, 11, [20.0, 0.0]);
        fixture.header(&tree, 11, 2, 1, PartitionState::Ready);
        fixture.child(&tree, 11, 2_000, [10.0, 0.0]);
        fixture.header(&tree, 2_000, 1, 1, PartitionState::Ready);
        fixture.synopsis(&tree, 1, 2_000, &[100]);
        fixture.entry(&tree, 1, 2_000, "target", 100, [10.0, 0.0]);

        // Remaining 62 distant level-2 siblings.
        for extra in 2..u64::from(node_count) {
            let parent_pk = 10 + extra;
            let leaf_pk = 3_000 + extra;
            let dist = 100.0 + extra as f32;
            root_children.push(ChildEntry::new(pk(parent_pk), vec![dist, 0.0]));
            fixture.child(&tree, 1, parent_pk, [dist, 0.0]);
            fixture.header(&tree, parent_pk, 2, 1, PartitionState::Ready);
            fixture.child(&tree, parent_pk, leaf_pk, [dist, 0.0]);
            fixture.header(&tree, leaf_pk, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, leaf_pk, &[0]);
            fixture.entry(&tree, 1, leaf_pk, &format!("far{extra}"), 0, [dist, 0.0]);
        }

        fixture.persist_local_graph(&tree, 1, 3, &root_children, &kernel);

        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        let cache = PartitionCache::new(1 << 20);
        let execution = RoutingExecution::inline_for_tests(16 << 20);
        let mut coop = super::super::CoopBudget::new();
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);

        // With budget=25 (< 1 + 1 + 40 = 42), draining all 40 leaves under pk=10
        // before triggering Root's level-2 fallback would exhaust the budget and
        // miss "target". Anti-starvation must trigger Root's fallback after Wave 1
        // (16 non-matching leaves) and immediately promote pk=11!
        let outcome = super::super::traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                Some(&predicate),
                budgets(25, 16),
                1,
            )
            .unwrap()
            .with_routing_mode(RoutingMode::PartitionLocalHnsw)
            .with_ef_search(1)
            .unwrap(),
            &execution,
            &mut coop,
        )
        .await
        .unwrap();
        assert_eq!(candidate_ids(&outcome), vec![b"target".as_slice()]);
        assert!(!outcome.partition_budget_exhausted());
        assert_eq!(
            outcome.visited_partitions(),
            18,
            "Root fallback must expand pk=11 before draining all 40 leaves under pk=10"
        );
    }

    #[test]
    fn hnsw_internal_cache_lookup_records_single_metric_per_visit() {
        use crate::storage::values::GRAPH_MIN_NODES;
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        let manifest = local_graph_manifest();
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let node_count = GRAPH_MIN_NODES;
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 3, 2, PartitionState::Ready);
        for parent_idx in 0..2_u64 {
            let parent_pk = 10 + parent_idx;
            fixture.child(&tree, 1, parent_pk, [1.0 + parent_idx as f32, 0.0]);
            fixture.header(&tree, parent_pk, 2, node_count, PartitionState::Ready);
            let mut children = Vec::with_capacity(node_count as usize);
            for i in 0..u64::from(node_count) {
                let leaf_pk = (parent_idx + 1) * 1_000 + i;
                let dist = 1.0 + (i as f32) * 0.5;
                children.push(ChildEntry::new(pk(leaf_pk), vec![dist, 0.0]));
                fixture.child(&tree, parent_pk, leaf_pk, [dist, 0.0]);
                fixture.header(&tree, leaf_pk, 1, 1, PartitionState::Ready);
                fixture.entry(&tree, 1, leaf_pk, &format!("r_{leaf_pk}"), 1, [dist, 0.0]);
            }
            fixture.persist_local_graph(&tree, parent_pk, 2, &children, &kernel);
        }

        let internal_lookups = |recorder: &DebuggingRecorder| -> (u64, u64) {
            let snapshot = recorder.snapshotter().snapshot().into_vec();
            let mut hits = 0_u64;
            let mut misses = 0_u64;
            for (key, _, _, value) in snapshot {
                if key.key().name() != "ktann.cache.lookup" {
                    continue;
                }
                let mut is_internal = false;
                let mut result = "";
                for label in key.key().labels() {
                    match label.key() {
                        "level" if label.value() == "internal" => is_internal = true,
                        "result" => result = label.value(),
                        _ => {}
                    }
                }
                if is_internal && let DebugValue::Counter(count) = value {
                    match result {
                        "hit" => hits += count,
                        "miss" => misses += count,
                        _ => {}
                    }
                }
            }
            (hits, misses)
        };

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let cache = PartitionCache::new(16 << 20);
        let execution = RoutingExecution::inline_for_tests(16 << 20);

        // Pass 1 (cold, beam=4 < 64): 1 root (exact, miss) + 2 HNSW internals (1 miss each) = 3 misses, 0 hits.
        let rec1 = DebuggingRecorder::new();
        metrics::with_local_recorder(&rec1, || {
            rt.block_on(async {
                let mut txn =
                    ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
                let mut coop = super::super::CoopBudget::new();
                super::super::traverse(
                    &mut txn,
                    &cache,
                    &kernel,
                    TraversalRequest::new(&QUERY, &[tree_ref(&tree)], None, budgets(64, 16), 4)
                        .unwrap()
                        .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                        .with_ef_search(8)
                        .unwrap(),
                    &execution,
                    &mut coop,
                )
                .await
                .unwrap();
            });
        });
        assert_eq!(
            internal_lookups(&rec1),
            (0, 3),
            "cold HNSW wave must emit exactly 1 internal cache miss per internal partition"
        );

        // Pass 2 (warm, beam=4 < 64): 1 root hit + 2 HNSW internal hits = 3 hits, 0 misses.
        let rec2 = DebuggingRecorder::new();
        metrics::with_local_recorder(&rec2, || {
            rt.block_on(async {
                let mut txn =
                    ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
                let mut coop = super::super::CoopBudget::new();
                super::super::traverse(
                    &mut txn,
                    &cache,
                    &kernel,
                    TraversalRequest::new(&QUERY, &[tree_ref(&tree)], None, budgets(64, 16), 4)
                        .unwrap()
                        .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                        .with_ef_search(8)
                        .unwrap(),
                    &execution,
                    &mut coop,
                )
                .await
                .unwrap();
            });
        });
        assert_eq!(
            internal_lookups(&rec2),
            (3, 0),
            "warm HNSW wave must emit exactly 1 internal cache hit per internal partition"
        );

        // Pass 3 (warm, beam=128 >= 64 via route_search_graph): 1 root hit + 2 graph hits = 3 hits, 0 misses.
        let rec3 = DebuggingRecorder::new();
        metrics::with_local_recorder(&rec3, || {
            rt.block_on(async {
                let mut txn =
                    ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
                let mut coop = super::super::CoopBudget::new();
                super::super::traverse(
                    &mut txn,
                    &cache,
                    &kernel,
                    TraversalRequest::new(&QUERY, &[tree_ref(&tree)], None, budgets(256, 16), 128)
                        .unwrap()
                        .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                        .with_ef_search(8)
                        .unwrap(),
                    &execution,
                    &mut coop,
                )
                .await
                .unwrap();
            });
        });
        assert_eq!(
            internal_lookups(&rec3),
            (3, 0),
            "warm beam >= n via route_search_graph must emit exactly 1 internal cache hit per internal partition"
        );

        // Pass 4 (cold cache, beam=128 >= 64 via route_search_graph): read_graph records the
        // single miss per HNSW internal -> 3 misses, 0 hits.
        let cold_cache = PartitionCache::new(16 << 20);
        let rec4 = DebuggingRecorder::new();
        metrics::with_local_recorder(&rec4, || {
            rt.block_on(async {
                let mut txn =
                    ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items.clone()), &manifest);
                let mut coop = super::super::CoopBudget::new();
                super::super::traverse(
                    &mut txn,
                    &cold_cache,
                    &kernel,
                    TraversalRequest::new(&QUERY, &[tree_ref(&tree)], None, budgets(256, 16), 128)
                        .unwrap()
                        .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                        .with_ef_search(8)
                        .unwrap(),
                    &execution,
                    &mut coop,
                )
                .await
                .unwrap();
            });
        });
        assert_eq!(
            internal_lookups(&rec4),
            (0, 3),
            "cold beam >= n fallthrough must not double-count internal cache misses"
        );
    }

    #[tokio::test]
    async fn lazy_hnsw_high_selectivity_multi_parent_drains_queued_leaves_without_fallback() {
        use crate::storage::values::GRAPH_MIN_NODES;

        let manifest = local_graph_manifest();
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let node_count = GRAPH_MIN_NODES;

        // 3-level Local Graph Index mirroring Cohere 1M:
        // Root (level 3, 3 children) -> 3 level-2 HNSW parents (64 leaves each).
        // With leaf_beam=8, all 3 parents emit 8 HNSW leaves (24 queued).
        // Make the single closest leaf non-matching (87.5% Wave-1 hit rate: 7/8):
        // Wave 2 MUST drain from the 16 remaining queued HNSW leaves with ZERO
        // Exact fallback scans on any level-2 parent!
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 3, 3, PartitionState::Ready);
        for parent_idx in 0..3_u64 {
            let parent_pk = 2 + parent_idx;
            let base_dist = (parent_idx + 1) as f32 * 100.0;
            fixture.child(&tree, 1, parent_pk, [base_dist, 0.0]);
            fixture.header(&tree, parent_pk, 2, node_count, PartitionState::Ready);
            let mut children = Vec::with_capacity(node_count as usize);
            for offset in 0..u64::from(node_count) {
                let leaf_pk = (parent_idx + 1) * 1_000 + offset;
                let dist = base_dist + offset as f32;
                let value = if parent_idx == 0 && offset == 0 {
                    0
                } else {
                    100
                };
                children.push(ChildEntry::new(pk(leaf_pk), vec![dist, 0.0]));
                fixture.child(&tree, parent_pk, leaf_pk, [dist, 0.0]);
                fixture.header(&tree, leaf_pk, 1, 1, PartitionState::Ready);
                fixture.synopsis(&tree, 1, leaf_pk, &[value]);
                fixture.entry(
                    &tree,
                    1,
                    leaf_pk,
                    &format!("p{parent_pk}_l{leaf_pk}"),
                    value,
                    [dist, 0.0],
                );
            }
            fixture.persist_local_graph(&tree, parent_pk, 2, &children, &kernel);
        }

        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        // Zero-capacity cache ensures any Exact fallback re-scans ChildEntries.
        let cache = PartitionCache::new(0);
        let execution = RoutingExecution::inline_for_tests(32 << 20);
        let mut coop = super::super::CoopBudget::new();
        let mut txn = ReadLogicalTxn::for_index(RecordingReadTxn::new(fixture.items), &manifest);

        let outcome = super::super::traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                Some(&predicate),
                budgets(64, 16),
                8,
            )
            .unwrap()
            .with_routing_mode(RoutingMode::PartitionLocalHnsw)
            .with_ef_search(16)
            .unwrap(),
            &execution,
            &mut coop,
        )
        .await
        .unwrap();

        assert_eq!(execution.graph_visits(), 3);
        assert_eq!(outcome.candidates().len(), 8);
        assert_eq!(outcome.visited_partitions(), 1 + 3 + 9);
        assert!(!outcome.partition_budget_exhausted());

        let raw = txn.into_raw();
        for parent_pk in [2_u64, 3, 4] {
            let prefix = keys::child_entry_range(id(1), &tree, pk(parent_pk));
            assert_eq!(
                raw.scan_count_with_prefix(prefix.start()),
                1,
                "parent pk={parent_pk} must only scan once for HNSW load (zero premature Exact fallback)"
            );
        }
    }

    #[tokio::test]
    async fn lazy_hnsw_low_selectivity_triggers_incremental_nearest_first_fallback() {
        use crate::storage::values::GRAPH_MIN_NODES;

        let manifest = local_graph_manifest();
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let node_count = GRAPH_MIN_NODES;

        let build_fixture = |p0_matches: u64, p1_matches: u64| -> (Fixture, TreeKey) {
            let mut fixture = Fixture::new(&manifest);
            let tree = fixture.tree(1);
            fixture.header(&tree, 1, 3, 3, PartitionState::Ready);
            // leaf_beam = 6 -> beam_width(6, 2) = 3, so all three level-2 HNSW
            // parents enter `fallback_parents[(1, 0)]` after Wave 0.
            // Each parent's 6 nearest leaves (offsets 0..6, returned by HNSW) miss;
            // offsets 6..6+match_count sit right behind them so Exact fallback uncovers
            // them ahead of distant tail leaves (offsets 12..64 placed at 500+).
            for (parent_idx, base_dist, match_count) in [
                (0_u64, 10.0_f32, p0_matches),
                (1, 50.0, p1_matches),
                (2, 200.0, 0),
            ] {
                let parent_pk = 2 + parent_idx;
                fixture.child(&tree, 1, parent_pk, [base_dist, 0.0]);
                fixture.header(&tree, parent_pk, 2, node_count, PartitionState::Ready);
                let mut children = Vec::with_capacity(node_count as usize);
                for offset in 0..u64::from(node_count) {
                    let leaf_pk = (parent_idx + 1) * 1_000 + offset;
                    let dist = if offset < 12 {
                        base_dist + offset as f32
                    } else {
                        500.0 + (parent_idx * 100 + offset) as f32
                    };
                    let value = if offset >= 6 && offset < 6 + match_count {
                        100
                    } else {
                        0
                    };
                    children.push(ChildEntry::new(pk(leaf_pk), vec![dist, 0.0]));
                    fixture.child(&tree, parent_pk, leaf_pk, [dist, 0.0]);
                    fixture.header(&tree, leaf_pk, 1, 1, PartitionState::Ready);
                    fixture.synopsis(&tree, 1, leaf_pk, &[value]);
                    fixture.entry(
                        &tree,
                        1,
                        leaf_pk,
                        &format!("p{parent_pk}_o{offset}"),
                        value,
                        [dist, 0.0],
                    );
                }
                fixture.persist_local_graph(&tree, parent_pk, 2, &children, &kernel);
            }
            (fixture, tree)
        };

        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        let cache = PartitionCache::new(0);
        let execution = RoutingExecution::inline_for_tests(32 << 20);
        let mut coop = super::super::CoopBudget::new();

        // Case 1: All 6 matches live in nearest parent pk=2's unemitted tail.
        // Incremental fallback must Exact-scan ONLY pk=2, leaving pk=3 and pk=4 at 1 scan (HNSW only).
        let (fixture_p0, tree) = build_fixture(6, 0);
        let mut txn = ReadLogicalTxn::for_index(RecordingReadTxn::new(fixture_p0.items), &manifest);
        let outcome_p0 = super::super::traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                Some(&predicate),
                budgets(128, 16),
                6,
            )
            .unwrap()
            .with_routing_mode(RoutingMode::PartitionLocalHnsw)
            .with_ef_search(8)
            .unwrap(),
            &execution,
            &mut coop,
        )
        .await
        .unwrap();
        assert_eq!(outcome_p0.candidates().len(), 6);
        assert!(!outcome_p0.partition_budget_exhausted());
        let raw_p0 = txn.into_raw();
        assert_eq!(
            raw_p0.scan_count_with_prefix(keys::child_entry_range(id(1), &tree, pk(2)).start()),
            2,
            "nearest parent pk=2 must trigger Exact fallback"
        );
        assert_eq!(
            raw_p0.scan_count_with_prefix(keys::child_entry_range(id(1), &tree, pk(3)).start()),
            1,
            "second parent pk=3 must NOT fall back when pk=2 satisfies leaf_beam"
        );
        assert_eq!(
            raw_p0.scan_count_with_prefix(keys::child_entry_range(id(1), &tree, pk(4)).start()),
            1,
            "third parent pk=4 must NOT fall back when pk=2 satisfies leaf_beam"
        );

        // Case 2: pk=2 holds only 3 matches and pk=3 holds 3 matches in its unemitted tail.
        // Fallback expands pk=2 first, then incrementally expands pk=3, while pk=4 stays untouched.
        let (fixture_p0_p1, tree) = build_fixture(3, 3);
        let mut txn =
            ReadLogicalTxn::for_index(RecordingReadTxn::new(fixture_p0_p1.items), &manifest);
        let outcome_p0_p1 = super::super::traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                Some(&predicate),
                budgets(256, 16),
                6,
            )
            .unwrap()
            .with_routing_mode(RoutingMode::PartitionLocalHnsw)
            .with_ef_search(8)
            .unwrap(),
            &execution,
            &mut coop,
        )
        .await
        .unwrap();
        assert_eq!(outcome_p0_p1.candidates().len(), 6);
        assert!(!outcome_p0_p1.partition_budget_exhausted());
        let raw_p0_p1 = txn.into_raw();
        assert_eq!(
            raw_p0_p1.scan_count_with_prefix(keys::child_entry_range(id(1), &tree, pk(2)).start()),
            2,
            "nearest parent pk=2 must fall back first"
        );
        assert_eq!(
            raw_p0_p1.scan_count_with_prefix(keys::child_entry_range(id(1), &tree, pk(3)).start()),
            2,
            "second parent pk=3 must fall back incrementally once pk=2 runs dry"
        );
        assert_eq!(
            raw_p0_p1.scan_count_with_prefix(keys::child_entry_range(id(1), &tree, pk(4)).start()),
            1,
            "distant parent pk=4 must remain untouched once pk=2 + pk=3 satisfy leaf_beam"
        );
    }

    #[tokio::test]
    async fn effective_leaves_farther_than_parent_expands_level_three_ancestor() {
        let manifest = manifest();
        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();

        // 4-level tree:
        // - Root (pk=1, level 4) -> A (pk=2, level 3, dist=1.0), B (pk=3, level 3, dist=4.5)
        // - A -> A1 (pk=10, level 2, dist=1.0) -> 20 leaves at dist 1.0..=20.0:
        //   first 3 match (effective=3), 4th misses (wasted=1 < leaf_beam=4 so drained_cap=false),
        //   remaining leaves sit at dist 5.0..=20.0 (> B's dist 4.5).
        // - B -> B1 (pk=11, level 2, dist=4.5) -> leaf pk=200 at dist 4.6 (matches!).
        // Any pending ancestor closer than the next queued leaf (including level >= 3)
        // must expand before traversal scans A1's dist-5+ leaves.
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 4, 2, PartitionState::Ready);

        fixture.child(&tree, 1, 2, [1.0, 0.0]);
        fixture.header(&tree, 2, 3, 1, PartitionState::Ready);
        fixture.child(&tree, 2, 10, [1.0, 0.0]);
        fixture.header(&tree, 10, 2, 20, PartitionState::Ready);
        for i in 0..20_u64 {
            let leaf = 100 + i;
            let dist = (i + 1) as f32;
            let val = if i < 3 { 100 } else { 0 };
            fixture.child(&tree, 10, leaf, [dist, 0.0]);
            fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
            fixture.synopsis(&tree, 1, leaf, &[val]);
            fixture.entry(&tree, 1, leaf, &format!("a_{i}"), val, [dist, 0.0]);
        }

        fixture.child(&tree, 1, 3, [4.5, 0.0]);
        fixture.header(&tree, 3, 3, 1, PartitionState::Ready);
        fixture.child(&tree, 3, 11, [4.5, 0.0]);
        fixture.header(&tree, 11, 2, 1, PartitionState::Ready);
        fixture.child(&tree, 11, 200, [4.6, 0.0]);
        fixture.header(&tree, 200, 1, 1, PartitionState::Ready);
        fixture.synopsis(&tree, 1, 200, &[100]);
        fixture.entry(&tree, 1, 200, "from_level3_b", 100, [4.6, 0.0]);

        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(fixture.items), &manifest);
        let cache = PartitionCache::new(1 << 20);
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                Some(&predicate),
                budgets(16, 16),
                4,
            )
            .unwrap(),
        )
        .await
        .unwrap();

        let ids = candidate_ids(&outcome);
        assert!(
            ids.contains(&b"from_level3_b".as_slice()),
            "generalized farther_than_parent must expand level-3 ancestor B before A1's dist-5+ leaves; got {ids:?}"
        );
        assert_eq!(outcome.candidates().len(), 4);
        assert_eq!(
            outcome.visited_partitions(),
            10,
            "expected root + A + A1 + 4 wave-1 leaves + B + B1 + leaf 200 = 10 visits"
        );
        assert!(!outcome.partition_budget_exhausted());
    }

    #[tokio::test]
    async fn receiving_split_leaf_is_may_match_without_drain_synopsis_and_uses_two_rtts_when_single()
     {
        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 2, 2, PartitionState::Ready);

        // Leaf 2: ReceivingSplit with 0 primary entries, 1 drained entry (x=100),
        // primary Synopsis proving x=10 (would be NoMatch!), and NO DrainSynopsis key.
        fixture.child(&tree, 1, 2, [1.0, 0.0]);
        fixture.push(
            keys::header_key(id(1), &tree, pk(2)),
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 0, 5, PartitionState::ReceivingSplit).unwrap(),
            ),
        );
        fixture.push(
            keys::drain_header_key(id(1), &tree, pk(2)),
            PersistentValue::DrainHeader(DrainHeader::new(1, 2)),
        );
        fixture.synopsis(&tree, 1, 2, &[10]);
        fixture.entry(&tree, 1, 2, "drained_match", 100, [1.0, 0.0]);

        // Leaf 3: empty ReceivingSplit (0 primary + 0 drained) must still skip its body scan.
        fixture.child(&tree, 1, 3, [2.0, 0.0]);
        fixture.push(
            keys::header_key(id(1), &tree, pk(3)),
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 0, 1, PartitionState::ReceivingSplit).unwrap(),
            ),
        );
        fixture.push(
            keys::drain_header_key(id(1), &tree, pk(3)),
            PersistentValue::DrainHeader(DrainHeader::empty()),
        );
        fixture.synopsis(&tree, 1, 3, &[100]);

        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let cache = PartitionCache::new(1 << 20);

        let mut txn =
            ReadLogicalTxn::for_index(RecordingReadTxn::new(fixture.items.clone()), &manifest);
        let outcome = traverse(
            &mut txn,
            &cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&tree)],
                Some(&predicate),
                budgets(16, 16),
                DEFAULT_LEAF_BEAM,
            )
            .unwrap(),
        )
        .await
        .expect("ReceivingSplit must not read DrainSynopsis");
        assert_eq!(candidate_ids(&outcome), vec![b"drained_match".as_slice()]);
        assert_eq!(outcome.visited_partitions(), 3);
        assert_eq!(outcome.visited_leaf_entries(), 1);
        let raw = txn.into_raw();
        // Empty leaf 3 body must NOT be scanned.
        assert_eq!(
            raw.scan_count_with_prefix(keys::leaf_entry_range(id(1), &tree, pk(3)).start()),
            0,
            "empty ReceivingSplit leaf must skip body scan after folding DrainHeader"
        );
        // Zero merged synopsis installed into PartitionCache for ReceivingSplit leaves.
        assert_eq!(
            cache.has_synopsis_batch(id(1), &[(&tree, pk(2)), (&tree, pk(3))]),
            vec![false, false],
            "ReceivingSplit leaves must not install merged synopses into PartitionCache"
        );

        // Single warm-synopsis ReceivingSplit leaf (VisitBatch::Single): must take
        // exactly 2 single gets (`Header`, then `DrainHeader`) and ZERO `Synopsis` or
        // `DrainSynopsis` reads.
        let mut single_fixture = Fixture::new(&manifest);
        let single_tree = single_fixture.tree(1);
        single_fixture.header(&single_tree, 1, 2, 1, PartitionState::Ready);
        single_fixture.child(&single_tree, 1, 2, [1.0, 0.0]);
        single_fixture.push(
            keys::header_key(id(1), &single_tree, pk(2)),
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 0, 5, PartitionState::ReceivingSplit).unwrap(),
            ),
        );
        single_fixture.push(
            keys::drain_header_key(id(1), &single_tree, pk(2)),
            PersistentValue::DrainHeader(DrainHeader::new(1, 2)),
        );
        single_fixture.entry(&single_tree, 1, 2, "single_match", 100, [1.0, 0.0]);

        let warm_cache = PartitionCache::new(1 << 20);
        let mut seeded_syn = PartitionSynopsis::empty(&manifest);
        seeded_syn.expand(&manifest, &[Value::I64(10)]).unwrap();
        warm_cache.install_synopsis_batch(vec![crate::search::cache::CachedSynopsisInstall {
            index: id(1),
            tree_key: single_tree.clone(),
            partition: pk(2),
            epoch: 4,
            synopsis: std::sync::Arc::new(seeded_syn),
        }]);
        let mut single_txn =
            ReadLogicalTxn::for_index(RecordingReadTxn::new(single_fixture.items), &manifest);
        let single_out = traverse(
            &mut single_txn,
            &warm_cache,
            &kernel,
            TraversalRequest::new(
                &QUERY,
                &[tree_ref(&single_tree)],
                Some(&predicate),
                budgets(16, 16),
                DEFAULT_LEAF_BEAM,
            )
            .unwrap(),
        )
        .await
        .expect("single warm-synopsis ReceivingSplit succeeds without Synopsis/DrainSynopsis");
        assert_eq!(candidate_ids(&single_out), vec![b"single_match".as_slice()]);
        let single_raw = single_txn.into_raw();
        assert!(
            single_raw.batch_keys.is_empty(),
            "single-leaf ReceivingSplit uses single get_raw per round"
        );
        assert_eq!(
            single_raw.get_keys,
            vec![
                keys::header_key(id(1), &single_tree, pk(1)),
                keys::header_key(id(1), &single_tree, pk(2)),
                keys::drain_header_key(id(1), &single_tree, pk(2)),
            ],
            "single warm ReceivingSplit leaf must read only Header then DrainHeader (2 RTTs, no Synopsis)"
        );
    }

    #[test]
    fn root_batch_batches_stale_level1_synopses_without_double_miss_or_internal_synopsis() {
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        let manifest = manifest();
        let mut fixture = Fixture::new(&manifest);
        let t_internal = fixture.tree(1);
        let t_warm = fixture.tree(2);
        let t_stale_a = fixture.tree(3);
        let t_stale_b = fixture.tree(4);

        // Tree 1: level-2 internal root (NO Synopsis key on root).
        fixture.header(&t_internal, 1, 2, 1, PartitionState::Ready);
        fixture.child(&t_internal, 1, 2, [1.0, 0.0]);
        fixture.header(&t_internal, 2, 1, 1, PartitionState::Ready);
        fixture.synopsis(&t_internal, 1, 2, &[100]);
        fixture.entry(&t_internal, 1, 2, "int_match", 100, [1.0, 0.0]);

        // Trees 2, 3, 4: level-1 leaf roots.
        for (tree, tv, epoch, name, dist) in [
            (&t_warm, 2, 1_u64, "warm_match", 2.0),
            (&t_stale_a, 3, 2_u64, "stale_a_match", 3.0),
            (&t_stale_b, 4, 2_u64, "stale_b_match", 4.0),
        ] {
            fixture.push(
                keys::header_key(id(1), tree, pk(1)),
                PersistentValue::PartitionHeader(
                    PartitionHeader::new(1, 1, epoch, PartitionState::Ready).unwrap(),
                ),
            );
            fixture.synopsis(tree, tv, 1, &[100]);
            fixture.entry(tree, tv, 1, name, 100, [dist, 0.0]);
        }

        let cache = PartitionCache::new(1 << 20);
        let mut matching_syn = PartitionSynopsis::empty(&manifest);
        matching_syn.expand(&manifest, &[Value::I64(100)]).unwrap();
        let mut old_syn = PartitionSynopsis::empty(&manifest);
        old_syn.expand(&manifest, &[Value::I64(10)]).unwrap();
        cache.install_synopsis_batch(vec![
            crate::search::cache::CachedSynopsisInstall {
                index: id(1),
                tree_key: t_warm.clone(),
                partition: pk(1),
                epoch: 1,
                synopsis: std::sync::Arc::new(matching_syn),
            },
            crate::search::cache::CachedSynopsisInstall {
                index: id(1),
                tree_key: t_stale_a.clone(),
                partition: pk(1),
                epoch: 1,
                synopsis: std::sync::Arc::new(old_syn.clone()),
            },
            crate::search::cache::CachedSynopsisInstall {
                index: id(1),
                tree_key: t_stale_b.clone(),
                partition: pk(1),
                epoch: 1,
                synopsis: std::sync::Arc::new(old_syn),
            },
        ]);

        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let trees = [
            tree_ref(&t_internal),
            tree_ref(&t_warm),
            tree_ref(&t_stale_a),
            tree_ref(&t_stale_b),
        ];

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let recorder = DebuggingRecorder::new();
        let (outcome, raw) = metrics::with_local_recorder(&recorder, || {
            rt.block_on(async {
                let mut txn = ReadLogicalTxn::for_index(
                    RecordingReadTxn::new(fixture.items.clone()),
                    &manifest,
                );
                let out = traverse(
                    &mut txn,
                    &cache,
                    &kernel,
                    TraversalRequest::new(
                        &QUERY,
                        &trees,
                        Some(&predicate),
                        budgets(32, 32),
                        DEFAULT_LEAF_BEAM,
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
                (out, txn.into_raw())
            })
        });

        assert_eq!(
            candidate_ids(&outcome),
            vec![
                b"int_match".as_slice(),
                b"warm_match",
                b"stale_a_match",
                b"stale_b_match",
            ]
        );
        // Zero single `get`s for stale root synopses!
        assert!(
            raw.get_keys.is_empty(),
            "stale root synopses must batch instead of issuing serial get_raw: {:?}",
            raw.get_keys
        );
        // Batch 0: 4 root Headers only (NO speculative Synopsis for internal root!).
        // Batch 1: 2 stale level-1 root Synopses coalesced into ONE batch_get!
        // Batch 2: single leaf (Header + Synopsis) for t_internal's child pk(2).
        assert_eq!(raw.batch_keys.len(), 3);
        assert_eq!(
            raw.batch_keys[0],
            vec![
                keys::header_key(id(1), &t_internal, pk(1)),
                keys::header_key(id(1), &t_warm, pk(1)),
                keys::header_key(id(1), &t_stale_a, pk(1)),
                keys::header_key(id(1), &t_stale_b, pk(1)),
            ]
        );
        assert_eq!(
            raw.batch_keys[1],
            vec![
                keys::synopsis_key(id(1), &t_stale_a, pk(1)),
                keys::synopsis_key(id(1), &t_stale_b, pk(1)),
            ]
        );
        assert_eq!(
            raw.batch_keys[2],
            vec![
                keys::header_key(id(1), &t_internal, pk(2)),
                keys::synopsis_key(id(1), &t_internal, pk(2)),
            ]
        );

        // Verify synopsis lookup metrics: exactly 1 hit (t_warm) and 2 stale_misses
        // (t_stale_a, t_stale_b) — zero double-miss and zero lookup for internal root!
        let mut syn_hits = 0_u64;
        let mut syn_stale = 0_u64;
        let mut syn_miss = 0_u64;
        for (key, _, _, value) in recorder.snapshotter().snapshot().into_vec() {
            if key.key().name() != "ktann.cache.lookup" {
                continue;
            }
            let mut is_synopsis = false;
            let mut result = "";
            for label in key.key().labels() {
                match label.key() {
                    "level" if label.value() == "synopsis" => is_synopsis = true,
                    "result" => result = label.value(),
                    _ => {}
                }
            }
            if is_synopsis && let DebugValue::Counter(count) = value {
                match result {
                    "hit" => syn_hits += count,
                    "stale_miss" => syn_stale += count,
                    "miss" => syn_miss += count,
                    _ => {}
                }
            }
        }
        assert_eq!(
            (syn_hits, syn_stale, syn_miss),
            (1, 2, 0),
            "expected exactly 1 hit and 2 stale_misses with zero double-miss"
        );
    }

    #[test]
    fn synopsis_none_only_predicate_skips_synopsis_reads_and_scans_64_row_chunks() {
        use crate::api::SynopsisConfig;
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        // Mixed-synopsis schema: FieldId(0) Tree Key, FieldId(1) MinMax, FieldId(2) None.
        let fields = vec![
            FieldSchema::new("k", DataType::I64).expect("tree key"),
            FieldSchema::new("indexed", DataType::I64).expect("indexed"),
            FieldSchema::new("unindexed", DataType::I64)
                .expect("unindexed")
                .nullable()
                .with_synopsis(SynopsisConfig::None)
                .expect("none synopsis"),
        ];
        let config = IndexConfig::new(DIMENSION, Metric::L2)
            .expect("config")
            .without_local_graph()
            .with_fields(fields)
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("tree keys");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, SEED).unwrap();
        assert!(manifest.has_synopsis());

        let mut fixture = Fixture::new(&manifest);
        let t_internal = fixture.tree(1);
        let t_leaf_root = fixture.tree(2);

        // Tree 1: level-2 internal root -> level-1 leaf with 70 rows (crosses 64-row chunk boundary).
        fixture.header(&t_internal, 1, 2, 1, PartitionState::Ready);
        fixture.child(&t_internal, 1, 2, [1.0, 0.0]);
        fixture.header(&t_internal, 2, 1, 70, PartitionState::Ready);
        let mut leaf_syn = PartitionSynopsis::empty(&manifest);
        for row in 0_i64..70 {
            let rec_id = Bytes::from(format!("r_{row:03}"));
            let unindexed = if row == 0 || row == 63 || row == 64 || row == 69 {
                Value::I64(7)
            } else if row % 5 == 0 {
                Value::Null
            } else {
                Value::I64(100 + row)
            };
            leaf_syn
                .expand(&manifest, &[Value::I64(10), unindexed.clone()])
                .unwrap();
            let code = RaBitQ::quantize(&[1.0 + row as f32 * 0.01, 0.0]).unwrap();
            let entry = LeafEntry::new(rec_id.clone(), vec![Value::I64(10), unindexed], code);
            fixture.push(
                keys::leaf_entry_key(id(1), &t_internal, pk(2), &rec_id).unwrap(),
                PersistentValue::LeafEntry(entry),
            );
        }
        fixture.push(
            keys::synopsis_key(id(1), &t_internal, pk(2)),
            PersistentValue::PartitionSynopsis(leaf_syn),
        );

        // Tree 2: level-1 leaf root with 1 matching row.
        fixture.header(&t_leaf_root, 1, 1, 1, PartitionState::Ready);
        let mut root_syn = PartitionSynopsis::empty(&manifest);
        root_syn
            .expand(&manifest, &[Value::I64(10), Value::I64(7)])
            .unwrap();
        fixture.push(
            keys::synopsis_key(id(1), &t_leaf_root, pk(1)),
            PersistentValue::PartitionSynopsis(root_syn),
        );
        let root_id = Bytes::from_static(b"root_match");
        let root_code = RaBitQ::quantize(&[0.5, 0.0]).unwrap();
        fixture.push(
            keys::leaf_entry_key(id(1), &t_leaf_root, pk(1), &root_id).unwrap(),
            PersistentValue::LeafEntry(LeafEntry::new(
                root_id,
                vec![Value::I64(10), Value::I64(7)],
                root_code,
            )),
        );

        let none_only = compile_expr(
            Predicate::Compare {
                field: FieldId(2),
                op: CompareOp::Eq,
                value: Value::I64(7),
            },
            &manifest,
        );
        assert!(!none_only.uses_synopsis());

        let min_max_impossible = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(999),
            },
            &manifest,
        );
        assert!(min_max_impossible.uses_synopsis());

        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let trees = [tree_ref(&t_internal), tree_ref(&t_leaf_root)];
        let cache = PartitionCache::new(1 << 20);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let recorder = DebuggingRecorder::new();
        let (outcome, raw) = metrics::with_local_recorder(&recorder, || {
            rt.block_on(async {
                let mut txn = ReadLogicalTxn::for_index(
                    RecordingReadTxn::new(fixture.items.clone()),
                    &manifest,
                );
                let out = traverse(
                    &mut txn,
                    &cache,
                    &kernel,
                    TraversalRequest::new(
                        &QUERY,
                        &trees,
                        Some(&none_only),
                        budgets(16, 16),
                        DEFAULT_LEAF_BEAM,
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
                (out, txn.into_raw())
            })
        });

        assert_eq!(
            candidate_ids(&outcome),
            vec![
                b"root_match".as_slice(),
                b"r_000",
                b"r_063",
                b"r_064",
                b"r_069",
            ]
        );
        assert_eq!(outcome.visited_leaf_entries(), 71);
        let syn_keys = [
            keys::synopsis_key(id(1), &t_internal, pk(2)),
            keys::synopsis_key(id(1), &t_leaf_root, pk(1)),
        ];
        for key in raw
            .get_keys
            .iter()
            .chain(raw.batch_keys.iter().flat_map(|batch| batch.iter()))
        {
            assert!(
                !syn_keys.contains(key),
                "SynopsisConfig::None-only predicate must never read Synopsis KV keys"
            );
        }
        let syn_cache_lookups: u64 = recorder
            .snapshotter()
            .snapshot()
            .into_vec()
            .into_iter()
            .filter_map(|(key, _, _, value)| {
                let is_syn = key.key().name() == "ktann.cache.lookup"
                    && key
                        .key()
                        .labels()
                        .any(|label| label.key() == "level" && label.value() == "synopsis");
                match (is_syn, value) {
                    (true, DebugValue::Counter(count)) => Some(count),
                    _ => None,
                }
            })
            .sum();
        assert_eq!(
            syn_cache_lookups, 0,
            "SynopsisConfig::None-only predicate must skip synopsis cache lookups"
        );

        // Contrast: MinMax-referencing predicate DOES read Synopses and prunes both leaves.
        let (pruned, pruned_raw) = rt.block_on(async {
            let mut txn =
                ReadLogicalTxn::for_index(RecordingReadTxn::new(fixture.items.clone()), &manifest);
            let out = traverse(
                &mut txn,
                &cache,
                &kernel,
                TraversalRequest::new(
                    &QUERY,
                    &trees,
                    Some(&min_max_impossible),
                    budgets(16, 16),
                    DEFAULT_LEAF_BEAM,
                )
                .unwrap(),
            )
            .await
            .unwrap();
            (out, txn.into_raw())
        });
        assert!(pruned.candidates().is_empty());
        assert_eq!(pruned.visited_leaf_entries(), 0);
        let read_syn_count = pruned_raw
            .get_keys
            .iter()
            .chain(pruned_raw.batch_keys.iter().flat_map(|batch| batch.iter()))
            .filter(|key| syn_keys.contains(key))
            .count();
        assert_eq!(read_syn_count, 2);
    }

    #[test]
    fn multi_parent_cold_graph_wave_batches_descriptors_scans_and_respects_bounds() {
        use std::sync::Arc;

        use crate::search::cache::{CacheKey, CachedBody, PartitionKind};
        use crate::storage::values::GRAPH_MIN_NODES;
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        let manifest = local_graph_manifest();
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let mut fixture = Fixture::new(&manifest);
        let tree = fixture.tree(1);
        fixture.header(&tree, 1, 3, 4, PartitionState::Ready);
        let mut parent_children: Vec<Vec<ChildEntry>> = Vec::new();
        let mut next_pk = 10_u64;
        for parent_idx in 0..4_u64 {
            let parent = 2 + parent_idx;
            let parent_dist = (parent_idx + 1) as f32;
            fixture.child(&tree, 1, parent, [parent_dist, 0.0]);
            fixture.header(&tree, parent, 2, GRAPH_MIN_NODES, PartitionState::Ready);
            let mut children = Vec::with_capacity(GRAPH_MIN_NODES as usize);
            for offset in 0..u64::from(GRAPH_MIN_NODES) {
                let leaf = next_pk;
                next_pk += 1;
                let dist = parent_dist * 10.0 + offset as f32;
                children.push(ChildEntry::new(pk(leaf), vec![dist, 0.0]));
                fixture.child(&tree, parent, leaf, [dist, 0.0]);
                fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
                fixture.entry(
                    &tree,
                    1,
                    leaf,
                    &format!("p{parent}_l{leaf}"),
                    1,
                    [dist, 0.0],
                );
            }
            fixture.persist_local_graph(&tree, parent, 2, &children, &kernel);
            parent_children.push(children);
        }

        let internal_lookups = |recorder: &DebuggingRecorder| -> (u64, u64) {
            let mut hits = 0_u64;
            let mut misses = 0_u64;
            for (key, _, _, value) in recorder.snapshotter().snapshot().into_vec() {
                if key.key().name() != "ktann.cache.lookup" {
                    continue;
                }
                let mut is_internal = false;
                let mut result = "";
                for label in key.key().labels() {
                    match label.key() {
                        "level" if label.value() == "internal" => is_internal = true,
                        "result" => result = label.value(),
                        _ => {}
                    }
                }
                if is_internal && let DebugValue::Counter(count) = value {
                    match result {
                        "hit" => hits += count,
                        "miss" => misses += count,
                        _ => {}
                    }
                }
            }
            (hits, misses)
        };

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let trees = [tree_ref(&tree)];
        let run_once =
            |items: Vec<(Vec<u8>, Vec<u8>)>, cache: &PartitionCache, working_bytes: usize| {
                rt.block_on(async {
                    let execution = RoutingExecution::inline_for_tests(working_bytes);
                    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(items), &manifest);
                    let mut coop = super::super::CoopBudget::new();
                    let outcome = super::super::traverse(
                        &mut txn,
                        cache,
                        &kernel,
                        TraversalRequest::new(&QUERY, &trees, None, budgets(64, 64), 8)
                            .unwrap()
                            .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                            .with_ef_search(32)
                            .unwrap(),
                        &execution,
                        &mut coop,
                    )
                    .await;
                    (outcome, txn.into_raw(), execution.graph_visits())
                })
            };

        // 1. Mixed cold wave: parent pk=2 pre-populated as `Internal` projections
        //    only (reused without re-scanning ChildEntry) + 3 full misses.
        //    All 4 GraphDescriptors batch into ONE batch_get(4), all 7 missing
        //    ranges (1 GraphChunk + 3*(ChildEntry+GraphChunk)) pipeline in ONE
        //    batch_scan(7), and internal lookup metrics record 1 hit + 4 misses.
        let mixed_cache = PartitionCache::new(32 << 20);
        mixed_cache.install(
            CacheKey::new(id(1), tree.clone(), pk(2), PartitionKind::Internal),
            Arc::new(CachedBody::internal(0, parent_children[0].clone())),
        );
        let rec = DebuggingRecorder::new();
        let (mixed_res, mixed_raw, mixed_visits) = metrics::with_local_recorder(&rec, || {
            run_once(fixture.items.clone(), &mixed_cache, 32 << 20)
        });
        let mixed_out = mixed_res.expect("mixed cold graph batch succeeds");
        let expected_ids = candidate_ids(&mixed_out);
        assert_eq!(mixed_visits, 4);
        assert_eq!(mixed_raw.gets, 1, "only root Header uses point get");
        assert_eq!(mixed_raw.batch_sizes, vec![4, 4, 8]);
        assert_eq!(
            mixed_raw.batch_scan_sizes,
            vec![7, 8],
            "1 Internal upgrade + 3 full misses must coalesce into one 7-leg batch_scan"
        );
        assert_eq!(
            internal_lookups(&rec),
            (1, 4),
            "1 Internal hit (upgraded) + 1 root miss + 3 cold graph misses, zero double-counting"
        );

        // 2. Tight `routing_working_bytes`: binary-search the exact single-graph
        //    minimum where traversal succeeds. At `min_working`, all 4 descriptors
        //    still batch in ONE batch_get(4) while cold scans split cleanly into
        //    working-memory-bounded sub-waves (<= 2 legs each) with identical hits.
        let mut lo = 1_usize;
        let mut hi = 256 * 1024_usize;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let probe_cache = PartitionCache::new(0);
            match run_once(fixture.items.clone(), &probe_cache, mid).0 {
                Ok(_) => hi = mid,
                Err(err) => {
                    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
                    lo = mid + 1;
                }
            }
        }
        let tight_cache = PartitionCache::new(32 << 20);
        let (tight_res, tight_raw, tight_visits) =
            run_once(fixture.items.clone(), &tight_cache, lo);
        let tight_out = tight_res.expect("minimum working_bytes succeeds via sub-waves");
        assert_eq!(tight_visits, 4);
        assert_eq!(candidate_ids(&tight_out), expected_ids);
        assert_eq!(tight_raw.gets, 1);
        assert_eq!(tight_raw.batch_sizes, vec![4, 4, 8]);
        assert_eq!(
            tight_raw.batch_scan_sizes,
            vec![2, 2, 2, 2, 8],
            "tight working_bytes must split cold scans into single-graph sub-waves"
        );
        // 1 byte below `lo` fails closed with LimitExceeded and caches 0 level-2 graphs.
        let fail_cache = PartitionCache::new(32 << 20);
        let (limit_err, _, _) = run_once(fixture.items.clone(), &fail_cache, lo - 1);
        assert_eq!(limit_err.unwrap_err().kind(), ErrorKind::LimitExceeded);

        // 3. Fail-closed Corruption: missing GraphDescriptor or tampered GraphChunk
        //    on a later parent fails closed and publishes zero level-2 graphs.
        for tamper_chunk in [false, true] {
            let mut bad_items = fixture.items.clone();
            if tamper_chunk {
                let chunk_key = keys::graph_chunk_key(id(1), &tree, pk(4), 0);
                let (_, val) = bad_items
                    .iter_mut()
                    .find(|(k, _)| *k == chunk_key)
                    .expect("chunk key present");
                *val.last_mut().unwrap() ^= 1;
            } else {
                let desc_key = keys::graph_descriptor_key(id(1), &tree, pk(4));
                bad_items.retain(|(k, _)| *k != desc_key);
            }
            let corrupt_cache = PartitionCache::new(32 << 20);
            let (err, _, _) = run_once(bad_items, &corrupt_cache, 32 << 20);
            assert_eq!(err.unwrap_err().kind(), ErrorKind::Corruption);
            for parent_pk in 2..=5_u64 {
                assert!(
                    corrupt_cache
                        .lookup(
                            &CacheKey::new(
                                id(1),
                                tree.clone(),
                                pk(parent_pk),
                                PartitionKind::Internal
                            ),
                            0,
                        )
                        .is_none(),
                    "failed cold batch must not publish graph pk={parent_pk}"
                );
            }
        }
    }

    #[tokio::test]
    async fn multi_parent_cold_graph_wave_never_spurious_limits_under_pending_vec_growth() {
        use crate::storage::values::GRAPH_MIN_NODES;

        let manifest = local_graph_manifest();
        let kernel = VectorKernel::new(DIMENSION, Metric::L2, SEED).unwrap();
        let predicate = compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(100),
            },
            &manifest,
        );

        // Scenario A: 4 trees with level-2 HNSW roots (`leaf_beam = 1`, filtered):
        // all 4 cold roots batch in one RootBatch and each opens a brand-new
        // `(1, tree)` `PendingBucket` pushing 1 child (`MIN_NON_ZERO_CAP = 4`).
        let mut multi_tree_fixture = Fixture::new(&manifest);
        let mut multi_trees = Vec::new();
        for tree_idx in 0..4_i64 {
            let tree = multi_tree_fixture.tree(tree_idx + 1);
            multi_tree_fixture.header(&tree, 1, 2, GRAPH_MIN_NODES, PartitionState::Ready);
            let mut children = Vec::with_capacity(GRAPH_MIN_NODES as usize);
            for offset in 0..u64::from(GRAPH_MIN_NODES) {
                let leaf = 10 + offset;
                let dist = (tree_idx + 1) as f32 * 10.0 + offset as f32;
                children.push(ChildEntry::new(pk(leaf), vec![dist, 0.0]));
                multi_tree_fixture.child(&tree, 1, leaf, [dist, 0.0]);
                multi_tree_fixture.header(&tree, leaf, 1, 1, PartitionState::Ready);
                multi_tree_fixture.synopsis(&tree, 1, leaf, &[100]);
                multi_tree_fixture.entry(
                    &tree,
                    1,
                    leaf,
                    &format!("t{tree_idx}_l{leaf}"),
                    100,
                    [dist, 0.0],
                );
            }
            multi_tree_fixture.persist_local_graph(&tree, 1, 2, &children, &kernel);
            multi_trees.push(tree);
        }
        let multi_tree_refs: Vec<_> = multi_trees.iter().map(tree_ref).collect();

        // Scenario B: 1 tree with level-3 root -> 4 level-2 HNSW parents
        // (`leaf_beam = 10`, filtered `EffectiveLeaves`): all 4 parents push 10
        // leaves into the same `(1, 0)` `PendingBucket` (`0->4->8->16->32->64`,
        // hitting the exact `C=32, admitted=10 -> +768 B` doubling jump) AND push
        // 4 `HnswFallbackParent`s into `fallback_parents`.
        let mut single_tree_fixture = Fixture::new(&manifest);
        let single_tree = single_tree_fixture.tree(1);
        single_tree_fixture.header(&single_tree, 1, 3, 4, PartitionState::Ready);
        let mut next_pk = 10_u64;
        for parent_idx in 0..4_u64 {
            let parent = 2 + parent_idx;
            let parent_dist = (parent_idx + 1) as f32;
            single_tree_fixture.child(&single_tree, 1, parent, [parent_dist, 0.0]);
            single_tree_fixture.header(
                &single_tree,
                parent,
                2,
                GRAPH_MIN_NODES,
                PartitionState::Ready,
            );
            let mut children = Vec::with_capacity(GRAPH_MIN_NODES as usize);
            for offset in 0..u64::from(GRAPH_MIN_NODES) {
                let leaf = next_pk;
                next_pk += 1;
                let dist = parent_dist * 10.0 + offset as f32;
                children.push(ChildEntry::new(pk(leaf), vec![dist, 0.0]));
                single_tree_fixture.child(&single_tree, parent, leaf, [dist, 0.0]);
                single_tree_fixture.header(&single_tree, leaf, 1, 1, PartitionState::Ready);
                single_tree_fixture.synopsis(&single_tree, 1, leaf, &[100]);
                single_tree_fixture.entry(
                    &single_tree,
                    1,
                    leaf,
                    &format!("p{parent}_l{leaf}"),
                    100,
                    [dist, 0.0],
                );
            }
            single_tree_fixture.persist_local_graph(&single_tree, parent, 2, &children, &kernel);
        }
        let single_tree_refs = [tree_ref(&single_tree)];

        let scenarios = [
            (
                "multi_tree_min_cap_4",
                multi_tree_fixture.items.as_slice(),
                multi_tree_refs.as_slice(),
                1_u32,
            ),
            (
                "single_tree_bucket_doubling",
                single_tree_fixture.items.as_slice(),
                single_tree_refs.as_slice(),
                10_u32,
            ),
        ];

        for (label, fixture_items, trees_slice, leaf_beam) in scenarios {
            let run_with_limit = |working_bytes: usize| {
                let items = fixture_items.to_vec();
                let manifest = &manifest;
                let kernel = &kernel;
                let pred = Some(&predicate);
                async move {
                    let cache = PartitionCache::new(0);
                    let execution = RoutingExecution::inline_for_tests(working_bytes);
                    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(items), manifest);
                    let mut coop = super::super::CoopBudget::new();
                    let outcome = super::super::traverse(
                        &mut txn,
                        &cache,
                        kernel,
                        TraversalRequest::new(
                            &QUERY,
                            trees_slice,
                            pred,
                            budgets(128, 32),
                            leaf_beam,
                        )
                        .unwrap()
                        .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                        .with_ef_search(16)
                        .unwrap(),
                        &execution,
                        &mut coop,
                    )
                    .await;
                    (outcome, txn.into_raw())
                }
            };

            let baseline = run_with_limit(32 << 20).await.0.unwrap();
            let baseline_ids = candidate_ids(&baseline);

            // Find exact minimum working_bytes where traversal succeeds (sub-wave size 1).
            let mut lo = 1_usize;
            let mut hi = 256 * 1024_usize;
            while lo < hi {
                let mid = (lo + hi) / 2;
                match run_with_limit(mid).await.0 {
                    Ok(_) => hi = mid,
                    Err(err) => {
                        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
                        lo = mid + 1;
                    }
                }
            }

            // Sweep budgets from `lo` upward across the 1->2->3->4 sub-wave packing
            // transitions in 128-byte increments: every budget >= `lo` must succeed
            // monotonically (zero spurious `LimitExceeded` when speculative trailing
            // `ColdReady` buffers overlap `PendingBucket` / `fallback_parents` growth).
            let mut saw_batched_scan = false;
            for delta in (0..=40_960_usize).step_by(128) {
                let budget = lo + delta;
                let (res, raw) = run_with_limit(budget).await;
                let out = res.unwrap_or_else(|err| {
                    panic!(
                        "{label}: spurious {err:?} at working_bytes={budget} (min={lo}, +{delta})"
                    )
                });
                assert_eq!(candidate_ids(&out), baseline_ids);
                if raw.batch_scan_sizes.iter().any(|&legs| legs >= 4) {
                    saw_batched_scan = true;
                }
            }
            assert!(
                saw_batched_scan,
                "{label}: sweep must cross into multi-parent batched cold scans"
            );
        }
    }
}
