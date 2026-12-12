//! Traversal contracts spanning scheduling, snapshot reads, batching, caching,
//! filtered `EffectiveLeaves`, local-HNSW routing, and fail-closed corruption.

use crate::search::rabitq::CentroidQuery;
use crate::storage::values::PartitionCentroid;
use std::borrow::Cow;
use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;
use metrics_util::debugging::DebuggingRecorder;

use crate::api::{
    CompareOp, DEFAULT_EF_SEARCH, DataType, ErrorKind, FieldId, FieldSchema, IndexConfig,
    LocalGraphConfig, LogicalIndexId, Metric, PartitionKey, Predicate, Result, SearchBudgets,
    SynopsisConfig, Value,
};
use crate::observe::test_support::{counter_sum, snapshot_counters};
use crate::search::cache::{
    CacheKey, CachedBody, CachedSynopsisInstall, InternalBody, PartitionCache, PartitionKind,
};
use crate::search::candidates::LeafRef;
use crate::search::local_hnsw::persistence::{self, GraphSource};
use crate::search::numeric::VectorKernel;
use crate::search::plan::TreePredicates;
use crate::search::predicate::{CompiledFilter, CompiledPredicate};
use crate::search::rabitq::{LeafCenter, ValidatedRaBitQ};
use crate::storage::ReadLogicalTxn;
use crate::storage::keys::{self, TreeKey};
use crate::storage::test_support::{MockReadTxn, id, pk};
use crate::storage::values::{
    ChildEntry, GRAPH_MIN_NODES, IndexLifecycle, IndexManifest, LeafCenterValue, LeafEntry,
    PartitionHeader, PartitionState, PartitionSynopsis, PartitionTransition, PersistentValue,
    StoredHeader, TreeManifest, ValueCodec,
};

use super::{
    BODY_PREFETCH_BATCH, CoopBudget, PARTITION_METADATA_BATCH, RaBitQQuery, RoutingExecution,
    RoutingMode, Traversal, TraversalOutcome, TraversalRequest, VisitContext,
};

const DIMENSION: usize = 2;
/// Leaf beam for traversal fixtures; equals the runtime default.
const LEAF_BEAM: u32 = 192;
const SEED: [u8; 32] = [9; 32];
/// The test query: at the L2 origin a stored vector's distance is its squared
/// norm, so well-separated norms give a known deterministic candidate set.
const QUERY: [f32; DIMENSION] = [0.0, 0.0];
const GRAPH_ROUTING_MODES: [RoutingMode; 2] = [RoutingMode::Exact, RoutingMode::PartitionLocalHnsw];
const DEFAULT_CACHE_BYTES: u64 = 1 << 20;
const DEFAULT_WORKING_BYTES: usize = 256 << 20;

fn graphless_manifest_with_leaf_bounds(min_leaf: u32, max_leaf: u32) -> IndexManifest {
    let fields = vec![
        FieldSchema::new("k", DataType::I64).expect("valid field"),
        FieldSchema::new("x", DataType::I64).expect("valid field"),
    ];
    let config = IndexConfig::new(DIMENSION, Metric::L2)
        .expect("valid config")
        .without_local_graph()
        .with_leaf_partition_entries(min_leaf, max_leaf)
        .expect("valid leaf bounds")
        .with_fields(fields)
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields");
    IndexManifest::new(IndexLifecycle::Active, id(1), config, SEED).expect("valid manifest")
}

fn graphless_manifest() -> IndexManifest {
    // Fixture leaf helpers populate 1-entry leaves; set min_leaf = 1 so full
    // synthetic leaves earn 1.0 credit, while dedicated fractional-credit tests
    // use `graphless_manifest_with_leaf_bounds(64, 512)`.
    graphless_manifest_with_leaf_bounds(1, 2)
}

fn local_graph_manifest() -> IndexManifest {
    let base = graphless_manifest();
    IndexManifest::new(
        IndexLifecycle::Active,
        id(1),
        base.config()
            .clone()
            .with_local_graph(LocalGraphConfig::new(4, 32, SEED).expect("valid local graph")),
        SEED,
    )
    .expect("valid local-graph manifest")
}

fn tree_key(value: i64) -> TreeKey {
    TreeKey::encode(&[DataType::I64], &[Value::I64(value)]).expect("canonical tree key")
}

fn budgets(partitions: u32) -> SearchBudgets {
    SearchBudgets::new(1_024, partitions).expect("valid budgets")
}

fn encode(manifest: &IndexManifest, value: &PersistentValue) -> Vec<u8> {
    ValueCodec::for_index(manifest)
        .encode(value)
        .expect("encode value")
}

fn compile_expr(predicate: Predicate, manifest: &IndexManifest) -> CompiledPredicate {
    match CompiledFilter::compile(predicate, manifest).expect("compile predicate") {
        CompiledFilter::Expr(compiled) => compiled,
        CompiledFilter::MatchAll | CompiledFilter::Unsatisfiable => {
            panic!("expected residual expression predicate")
        }
    }
}

fn quantize(vector: [f32; DIMENSION]) -> Bytes {
    ValidatedRaBitQ::encode_origin(&vector)
        .map(ValidatedRaBitQ::into_bytes)
        .expect("quantize")
}

/// Sorts expected Record IDs into [`candidate_ids`] order.
fn sorted(mut ids: Vec<&[u8]>) -> Vec<&[u8]> {
    ids.sort_unstable();
    ids
}

/// The certified candidates' Record IDs in ascending byte order.
fn candidate_ids(outcome: &TraversalOutcome) -> Vec<Vec<u8>> {
    let mut ids: Vec<Vec<u8>> = outcome
        .candidates()
        .iter()
        .map(|candidate| candidate.record_id().to_vec())
        .collect();
    ids.sort_unstable();
    ids
}

fn assert_corruption(result: Result<TraversalOutcome>) {
    assert_eq!(
        result.err().map(|error| error.kind()),
        Some(ErrorKind::Corruption)
    );
}

fn current_thread_rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread tokio runtime")
}

fn with_metrics<R>(f: impl FnOnce() -> R) -> (R, DebuggingRecorder) {
    let recorder = DebuggingRecorder::new();
    let result = metrics::with_local_recorder(&recorder, f);
    (result, recorder)
}

fn cache_lookup_counts(recorder: &DebuggingRecorder, level: &str) -> (u64, u64, u64) {
    let counters = snapshot_counters(&recorder.snapshotter());
    (
        counter_sum(
            &counters,
            "ktann.cache.lookup",
            &[("level", level), ("result", "hit")],
        ),
        counter_sum(
            &counters,
            "ktann.cache.lookup",
            &[("level", level), ("result", "stale_miss")],
        ),
        counter_sum(
            &counters,
            "ktann.cache.lookup",
            &[("level", level), ("result", "miss")],
        ),
    )
}

async fn min_working_bytes<F, Fut>(mut probe: F) -> usize
where
    F: FnMut(usize) -> Fut,
    Fut: Future<Output = Result<TraversalOutcome>>,
{
    let (mut lo, mut hi) = (1_usize, 8 << 20_usize);
    while lo < hi {
        let mid = (lo + hi) / 2;
        match probe(mid).await {
            Ok(_) => hi = mid,
            Err(err) => {
                assert_eq!(err.kind(), ErrorKind::LimitExceeded);
                lo = mid + 1;
            }
        }
    }
    lo
}

/// Owned key-value fixture and traversal runner for one Logical Index.
struct Fixture {
    manifest: IndexManifest,
    kernel: VectorKernel,
    items: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Fixture {
    fn with_manifest(manifest: IndexManifest) -> Self {
        Self {
            manifest,
            kernel: VectorKernel::new(DIMENSION, Metric::L2, SEED).expect("valid kernel"),
            items: Vec::new(),
        }
    }

    fn graphless() -> Self {
        Self::with_manifest(graphless_manifest())
    }

    fn graphless_with_max_internal(max_internal: u32) -> Self {
        let base = graphless_manifest();
        let config = base
            .config()
            .clone()
            .with_internal_partition_entries(2, max_internal)
            .expect("valid internal partition entries");
        Self::with_manifest(
            IndexManifest::new(IndexLifecycle::Active, id(1), config, SEED)
                .expect("valid manifest"),
        )
    }

    fn graphless_with_leaf_bounds(min_leaf: u32, max_leaf: u32) -> Self {
        Self::with_manifest(graphless_manifest_with_leaf_bounds(min_leaf, max_leaf))
    }

    fn local_graph() -> Self {
        Self::with_manifest(local_graph_manifest())
    }

    fn index(&self) -> LogicalIndexId {
        self.manifest.logical_index_id()
    }

    fn eq_x(&self, value: i64) -> CompiledPredicate {
        compile_expr(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(value),
            },
            &self.manifest,
        )
    }

    fn build_synopsis(&self, xs: &[i64]) -> PartitionSynopsis {
        let mut synopsis = PartitionSynopsis::empty(&self.manifest);
        for &x in xs {
            synopsis
                .expand(&self.manifest, &[Value::I64(x)])
                .expect("expand synopsis");
        }
        synopsis
    }

    fn install_synopses(&self, cache: &PartitionCache, entries: &[(&TreeKey, u64, u64, &[i64])]) {
        let installs = entries
            .iter()
            .map(|&(tree, partition, epoch, xs)| CachedSynopsisInstall {
                index: self.index(),
                tree_key: tree.clone(),
                partition: pk(partition),
                epoch,
                synopsis: Arc::new(self.build_synopsis(xs)),
            })
            .collect();
        cache.install_synopsis_batch(installs);
    }

    fn push(&mut self, key: Vec<u8>, value: PersistentValue) {
        self.items.push((key, encode(&self.manifest, &value)));
    }

    fn upsert(&mut self, key: Vec<u8>, value: PersistentValue) {
        let encoded = encode(&self.manifest, &value);
        if let Some((_, slot)) = self.items.iter_mut().find(|(k, _)| *k == key) {
            *slot = encoded;
        } else {
            self.items.push((key, encoded));
        }
    }

    /// Installs a Tree Manifest with ample reserved Partition Keys and returns its key.
    fn tree(&mut self, value: i64) -> TreeKey {
        let key = tree_key(value);
        self.push(
            keys::tree_manifest_key(self.index(), &key),
            PersistentValue::TreeManifest(TreeManifest::new(pk(1_000))),
        );
        key
    }

    /// Writes one partition's complete view with an explicit transition: its
    /// Header and, for a leaf, its Leaf Counter.
    fn header_transition(
        &mut self,
        tree: &TreeKey,
        partition: u64,
        level: u32,
        count: u32,
        epoch: u64,
        transition: PartitionTransition,
    ) {
        let parent_hint = (partition != 1).then_some(pk(1));
        let (stored, counter) = PartitionHeader::new(level, count, epoch, parent_hint, transition)
            .expect("valid header")
            .into_stored();
        self.upsert(
            keys::header_key(self.index(), tree, pk(partition)),
            PersistentValue::PartitionHeader(stored),
        );
        if let Some(counter) = counter {
            self.upsert(
                keys::leaf_counter_key(self.index(), tree, pk(partition)),
                PersistentValue::LeafCounter(counter),
            );
            let dimension = self.manifest.config().dimension();
            self.upsert(
                keys::leaf_center_key(self.index(), tree, pk(partition)),
                PersistentValue::LeafCenter(LeafCenterValue::new(
                    LeafCenter::origin(dimension).expect("origin center"),
                )),
            );
        }
    }

    /// Writes one partition's complete view in `state`.
    fn header_only(
        &mut self,
        tree: &TreeKey,
        partition: u64,
        level: u32,
        count: u32,
        epoch: u64,
        state: PartitionState,
    ) {
        let transition = match state {
            PartitionState::Ready => PartitionTransition::Ready,
            PartitionState::ReceivingSplit => {
                PartitionTransition::ReceivingSplit { source: pk(999) }
            }
            PartitionState::DrainingSplit => PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
            },
            PartitionState::Merging => PartitionTransition::Merging,
        };
        self.header_transition(tree, partition, level, count, epoch, transition);
    }

    /// Writes one partition's complete view at epoch 0.
    fn header(
        &mut self,
        tree: &TreeKey,
        partition: u64,
        level: u32,
        count: u32,
        state: PartitionState,
    ) {
        self.header_only(tree, partition, level, count, 0, state);
    }

    fn synopsis(&mut self, tree: &TreeKey, partition: u64, xs: &[i64]) {
        let syn = self.build_synopsis(xs);
        self.upsert(
            keys::synopsis_key(self.index(), tree, pk(partition)),
            PersistentValue::PartitionSynopsis(syn),
        );
    }

    fn entry(
        &mut self,
        tree: &TreeKey,
        partition: u64,
        record_id: &str,
        x: i64,
        vector: [f32; DIMENSION],
    ) {
        let record_id = Bytes::copy_from_slice(record_id.as_bytes());
        let entry = LeafEntry::new(vec![Value::I64(x)], quantize(vector));
        self.upsert(
            keys::leaf_entry_key(self.index(), tree, pk(partition), &record_id)
                .expect("leaf entry key"),
            PersistentValue::LeafEntry(entry),
        );
    }

    fn child(&mut self, tree: &TreeKey, parent: u64, child: u64, centroid: [f32; DIMENSION]) {
        self.push(
            keys::child_entry_key(self.index(), tree, pk(parent), pk(child)),
            PersistentValue::ChildEntry(ChildEntry::new(centroid)),
        );
        // Keep synthetic internal Header's homomorphic `child_digest` consistent
        // with every inserted ChildEntry.
        let hkey = keys::header_key(self.index(), tree, pk(parent));
        if let Some((_, raw_val)) = self.items.iter().find(|(k, _)| *k == hkey) {
            let codec = ValueCodec::for_index(&self.manifest);
            let lkey = crate::storage::keys::LogicalKey::Header {
                index: self.index(),
                tree_key: tree.clone(),
                partition: pk(parent),
            };
            if let Ok(PersistentValue::PartitionHeader(StoredHeader::Internal(header))) =
                codec.decode(&lkey, Bytes::copy_from_slice(raw_val))
            {
                let digest = u128::from_be_bytes(header.child_digest())
                    .wrapping_add(crate::storage::values::child_entry_digest_u128(
                        pk(child),
                        &PartitionCentroid::new(&centroid).unwrap(),
                    ))
                    .to_be_bytes();
                let updated = PartitionHeader::new_internal(
                    header.level(),
                    header.entry_count(),
                    header.cache_epoch(),
                    header.parent_hint(),
                    header.transition(),
                    header.child_edits(),
                    header.graph_epoch(),
                    header.graph_edits(),
                    digest,
                )
                .expect("valid updated internal header");
                self.upsert(
                    hkey,
                    PersistentValue::PartitionHeader(StoredHeader::from(updated)),
                );
            }
        }
    }

    /// Creates a `Ready` single-entry leaf (without synopsis) linked to `parent`.
    fn child_leaf(&mut self, tree: &TreeKey, parent: u64, leaf: u64, rid: &str, x: i64, dist: f32) {
        self.child(tree, parent, leaf, [dist, 0.0]);
        self.header(tree, leaf, 1, 1, PartitionState::Ready);
        self.entry(tree, leaf, rid, x, [dist, 0.0]);
    }

    /// Creates a `Ready` single-entry leaf with exact synopsis `&[x]` linked to `parent`.
    fn child_leaf_syn(
        &mut self,
        tree: &TreeKey,
        parent: u64,
        leaf: u64,
        rid: &str,
        x: i64,
        dist: f32,
    ) {
        self.child_leaf(tree, parent, leaf, rid, x, dist);
        self.synopsis(tree, leaf, &[x]);
    }

    /// Creates a `Ready` single-entry leaf with conservative `MayMatch` synopsis `&[0, 200]`.
    fn child_leaf_may(
        &mut self,
        tree: &TreeKey,
        parent: u64,
        leaf: u64,
        rid: &str,
        x: i64,
        dist: f32,
    ) {
        self.child_leaf(tree, parent, leaf, rid, x, dist);
        self.synopsis(tree, leaf, &[0, 200]);
    }

    /// Installs a level-1 `DrainingSplit` root and two `ReceivingSplit` targets (pk 2 and 3).
    fn draining_root(
        &mut self,
        tree: &TreeKey,
        root_entry: Option<(&str, i64, f32)>,
        targets: [(&str, i64, f32); 2],
    ) {
        self.header_transition(
            tree,
            1,
            1,
            u32::from(root_entry.is_some()),
            0,
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
            },
        );
        match root_entry {
            Some((rid, val, dist)) => {
                self.synopsis(tree, 1, &[val]);
                self.entry(tree, 1, rid, val, [dist, 0.0]);
            }
            None => self.synopsis(tree, 1, &[]),
        }
        for (offset, (rid, val, dist)) in targets.into_iter().enumerate() {
            let leaf = 2 + offset as u64;
            self.header_transition(
                tree,
                leaf,
                1,
                1,
                0,
                PartitionTransition::ReceivingSplit { source: pk(1) },
            );
            self.synopsis(tree, leaf, &[val]);
            self.entry(tree, leaf, rid, val, [dist, 0.0]);
        }
    }

    /// Builds and persists a local-HNSW descriptor and chunks for a `Ready` internal partition.
    fn persist_local_graph(
        &mut self,
        tree: &TreeKey,
        parent: u64,
        level: u32,
        children: &[(PartitionKey, ChildEntry)],
    ) {
        let index = self.index();
        let body = InternalBody::try_from_child_entries(children, DIMENSION, &|| Ok(()))
            .expect("valid internal body");
        let count = u32::try_from(children.len()).expect("child count fits u32");
        let parent_hint = (parent != 1).then_some(pk(1));
        let header = PartitionHeader::new_internal(
            level,
            count,
            1,
            parent_hint,
            PartitionTransition::Ready,
            u64::from(count),
            1,
            u64::from(count),
            body.child_digest(),
        )
        .expect("valid header");
        self.upsert(
            keys::header_key(index, tree, pk(parent)),
            PersistentValue::PartitionHeader(StoredHeader::from(header)),
        );
        let records = persistence::build_records(
            &body,
            self.kernel.metric_kernel(),
            GraphSource {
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

    /// Populates a `Ready` level-2 HNSW parent with `GRAPH_MIN_NODES` linked leaves and
    /// persists its local HNSW graph.
    fn hnsw_leaf_parent(
        &mut self,
        tree: &TreeKey,
        parent: u64,
        mut leaf_fn: impl FnMut(u64) -> (u64, f32, i64, bool, String),
    ) -> Vec<(PartitionKey, ChildEntry)> {
        self.header(tree, parent, 2, GRAPH_MIN_NODES, PartitionState::Ready);
        let mut children = Vec::with_capacity(GRAPH_MIN_NODES as usize);
        for offset in 0..u64::from(GRAPH_MIN_NODES) {
            let (leaf, dist, val, with_syn, name) = leaf_fn(offset);
            children.push((pk(leaf), ChildEntry::new(vec![dist, 0.0])));
            if with_syn {
                self.child_leaf_syn(tree, parent, leaf, &name, val, dist);
            } else {
                self.child_leaf(tree, parent, leaf, &name, val, dist);
            }
        }
        self.persist_local_graph(tree, parent, 2, &children);
        children
    }

    fn raw_entry(&mut self, tree: &TreeKey, partition: u64, record_id: &str, value: Vec<u8>) {
        let record_id = Bytes::copy_from_slice(record_id.as_bytes());
        self.items.push((
            keys::leaf_entry_key(self.index(), tree, pk(partition), &record_id)
                .expect("leaf entry key"),
            value,
        ));
    }

    fn raw_child(&mut self, tree: &TreeKey, parent: u64, child: u64, value: Vec<u8>) {
        self.items.push((
            keys::child_entry_key(self.index(), tree, pk(parent), pk(child)),
            value,
        ));
    }

    fn one<'a>(&'a self, tree: &'a TreeKey, visits: u32, beam: u32) -> Query<'a> {
        self.query(std::slice::from_ref(tree), visits, beam)
    }

    fn query<'a>(&'a self, trees: &'a [TreeKey], visits: u32, beam: u32) -> Query<'a> {
        self.query_items(&self.items, trees, visits, beam)
    }

    fn query_items<'a>(
        &'a self,
        items: &'a [(Vec<u8>, Vec<u8>)],
        trees: &'a [TreeKey],
        visits: u32,
        beam: u32,
    ) -> Query<'a> {
        Query {
            manifest: &self.manifest,
            kernel: &self.kernel,
            items,
            trees,
            predicates: TreePredicates::None,
            visits,
            beam,
            mode: RoutingMode::Exact,
            ef_search: None,
            rerank_capacity: None,
            prefetched_root: None,
            cache: None,
            cache_bytes: DEFAULT_CACHE_BYTES,
            working_bytes: DEFAULT_WORKING_BYTES,
            record_keys: false,
        }
    }

    /// Runs an `EffectiveLeaves` search for `x = 100` in Exact mode with 1 MiB working bytes.
    async fn filtered(
        &self,
        trees: &[TreeKey],
        visits: u32,
        beam: u32,
    ) -> Result<TraversalOutcome> {
        let pred = self.eq_x(100);
        self.query(trees, visits, beam)
            .pred(&pred)
            .working_bytes(8 << 20)
            .outcome()
            .await
    }

    async fn assert_corrupt(&self, trees: &[TreeKey]) {
        assert_corruption(self.query(trees, 16, LEAF_BEAM).outcome().await);
    }
}

/// Fluent traversal request builder over a [`Fixture`].
struct Query<'a> {
    manifest: &'a IndexManifest,
    kernel: &'a VectorKernel,
    items: &'a [(Vec<u8>, Vec<u8>)],
    trees: &'a [TreeKey],
    predicates: TreePredicates<'a>,
    visits: u32,
    beam: u32,
    mode: RoutingMode,
    ef_search: Option<usize>,
    rerank_capacity: Option<usize>,
    prefetched_root: Option<PartitionHeader>,
    cache: Option<&'a PartitionCache>,
    cache_bytes: u64,
    working_bytes: usize,
    record_keys: bool,
}

impl<'a> Query<'a> {
    fn pred(mut self, predicate: &'a CompiledPredicate) -> Self {
        self.predicates = TreePredicates::Shared(Cow::Borrowed(predicate));
        self
    }

    fn opt_pred(mut self, predicate: Option<&'a CompiledPredicate>) -> Self {
        if let Some(predicate) = predicate {
            self.predicates = TreePredicates::Shared(Cow::Borrowed(predicate));
        }
        self
    }

    fn per_tree(mut self, predicates: Vec<Option<CompiledPredicate>>) -> Self {
        self.predicates = TreePredicates::PerTree(predicates);
        self
    }

    fn mode(mut self, mode: RoutingMode) -> Self {
        self.mode = mode;
        self
    }

    fn hnsw(mut self, ef_search: usize) -> Self {
        self.mode = RoutingMode::PartitionLocalHnsw;
        self.ef_search = Some(ef_search);
        self
    }

    fn ef_search(mut self, ef_search: usize) -> Self {
        self.ef_search = Some(ef_search);
        self
    }

    fn cache(mut self, cache: &'a PartitionCache) -> Self {
        self.cache = Some(cache);
        self
    }

    fn no_cache(mut self) -> Self {
        self.cache = None;
        self.cache_bytes = 0;
        self
    }

    fn working_bytes(mut self, bytes: usize) -> Self {
        self.working_bytes = bytes;
        self
    }

    fn rerank_cap(mut self, capacity: usize) -> Self {
        self.rerank_capacity = Some(capacity);
        self
    }

    fn prefetched_root(mut self, header: PartitionHeader) -> Self {
        self.prefetched_root = Some(header);
        self
    }

    fn record_keys(mut self) -> Self {
        self.record_keys = true;
        self
    }

    async fn run(self) -> (Result<TraversalOutcome>, MockReadTxn) {
        let owned_cache;
        let cache = match self.cache {
            Some(cache) => cache,
            None => {
                owned_cache = PartitionCache::new(self.cache_bytes);
                &owned_cache
            }
        };
        let mock = if self.record_keys {
            MockReadTxn::new(self.items.to_vec()).with_key_recording()
        } else {
            MockReadTxn::new(self.items.to_vec())
        };
        let mut txn = ReadLogicalTxn::for_index(mock, self.manifest);
        let execution = RoutingExecution::for_tests(self.working_bytes);
        let mut coop = CoopBudget::new();
        let req = TraversalRequest {
            routing: &QUERY,
            trees: self.trees,
            predicates: &self.predicates,
            prefetched_root_header: self.prefetched_root,
            budgets: budgets(self.visits),
            rerank_capacity: self.rerank_capacity.unwrap_or(64),
            leaf_beam: self.beam,
            routing_mode: self.mode,
            ef_search: self.ef_search.unwrap_or(DEFAULT_EF_SEARCH),
        };
        let outcome = super::traverse(
            &mut txn,
            cache,
            self.kernel.metric_kernel(),
            req,
            &execution,
            &mut coop,
            Default::default(),
        )
        .await;
        (outcome, txn.into_raw())
    }

    async fn outcome(self) -> Result<TraversalOutcome> {
        self.run().await.0
    }

    async fn ok(self) -> TraversalOutcome {
        self.run().await.0.expect("traversal succeeds")
    }
}

/// Builds a 3-level Local Graph Index with 4 level-2 HNSW parents (`pk=2..=5`), each holding
/// `GRAPH_MIN_NODES` leaves.
fn four_parent_hnsw_fixture(
    leaf_val: i64,
    with_syn: bool,
) -> (Fixture, TreeKey, Vec<Vec<(PartitionKey, ChildEntry)>>) {
    let mut f = Fixture::local_graph();
    let tree = f.tree(1);
    f.header(&tree, 1, 3, 4, PartitionState::Ready);
    let mut parent_children = Vec::with_capacity(4);
    let mut next_pk = 10_u64;
    for parent_idx in 0..4_u64 {
        let parent = 2 + parent_idx;
        let parent_dist = (parent_idx + 1) as f32;
        f.child(&tree, 1, parent, [parent_dist, 0.0]);
        let children = f.hnsw_leaf_parent(&tree, parent, |offset| {
            let leaf = next_pk;
            next_pk += 1;
            let dist = parent_dist * 10.0 + offset as f32;
            (leaf, dist, leaf_val, with_syn, format!("p{parent}_l{leaf}"))
        });
        parent_children.push(children);
    }
    (f, tree, parent_children)
}

/// Builds a 3-level Local Graph Index with 3 level-2 HNSW parents (`pk=2..=4`), each holding
/// `GRAPH_MIN_NODES` leaves configured by `leaf_spec(parent_idx, offset) -> (dist, x)`.
fn three_parent_hnsw_fixture(
    parent_dists: [f32; 3],
    mut leaf_spec: impl FnMut(u64, u64) -> (f32, i64),
) -> (Fixture, TreeKey) {
    let mut f = Fixture::local_graph();
    let tree = f.tree(1);
    f.header(&tree, 1, 3, 3, PartitionState::Ready);
    for (parent_idx, base_dist) in parent_dists.into_iter().enumerate() {
        let parent_idx = parent_idx as u64;
        let parent = 2 + parent_idx;
        f.child(&tree, 1, parent, [base_dist, 0.0]);
        f.hnsw_leaf_parent(&tree, parent, |offset| {
            let leaf = (parent_idx + 1) * 10_000 + offset;
            let (dist, val) = leaf_spec(parent_idx, offset);
            (leaf, dist, val, true, format!("p{parent}_o{offset}"))
        });
    }
    (f, tree)
}

// =========================================================================
// 1. Mixed-depth graph prefetch: routing, budgets, descriptors & admission
// =========================================================================

/// A shallow tree's leaf sorts before a taller tree's non-root graph body.
struct MixedDepthGraph {
    fixture: Fixture,
    trees: [TreeKey; 2],
}

impl MixedDepthGraph {
    fn new() -> Self {
        let mut f = Fixture::local_graph();
        let a = f.tree(0);
        let b = f.tree(1);
        // After both roots, the shallow leaf sorts ahead of B's internal body.
        // Each internal carries GRAPH_MIN_NODES children so persisted HNSW graphs
        // are mandatory; distant siblings stay outside beam=1.
        for (tree, parent, level, child, dist) in
            [(&a, 1, 2, 2, 0.0), (&b, 1, 3, 2, 10.0), (&b, 2, 2, 3, 1.0)]
        {
            f.header(tree, parent, level, GRAPH_MIN_NODES, PartitionState::Ready);
            let mut children = Vec::with_capacity(GRAPH_MIN_NODES as usize);
            children.push((pk(child), ChildEntry::new(vec![dist, 0.0])));
            f.child(tree, parent, child, [dist, 0.0]);
            for extra in 1..u64::from(GRAPH_MIN_NODES) {
                let sib_pk = 100 + extra;
                let sib_dist = 1_000.0 + extra as f32;
                children.push((pk(sib_pk), ChildEntry::new(vec![sib_dist, 0.0])));
                f.child(tree, parent, sib_pk, [sib_dist, 0.0]);
            }
            f.persist_local_graph(tree, parent, level, &children);
        }
        f.header(&a, 2, 1, 1, PartitionState::Ready);
        f.entry(&a, 2, "a", 0, [0.0, 0.0]);
        f.header(&b, 3, 1, 1, PartitionState::Ready);
        f.entry(&b, 3, "b", 0, [1.0, 0.0]);
        Self {
            fixture: f,
            trees: [a, b],
        }
    }

    async fn cache(&self, mode: RoutingMode, warm: bool) -> PartitionCache {
        let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
        if warm {
            self.search(&cache, &self.trees[1..], mode, 10)
                .await
                .0
                .unwrap();
        }
        cache
    }

    async fn search(
        &self,
        cache: &PartitionCache,
        trees: &[TreeKey],
        mode: RoutingMode,
        visits: u32,
    ) -> (Result<TraversalOutcome>, MockReadTxn) {
        self.fixture
            .query(trees, visits, 1)
            .mode(mode)
            .ef_search(32)
            .cache(cache)
            .working_bytes(16 << 20)
            .run()
            .await
    }
}

#[tokio::test]
async fn mixed_depth_graph_prefetch_preserves_routing_budgets_and_admission() {
    let g = MixedDepthGraph::new();
    for mode in GRAPH_ROUTING_MODES {
        for warm in [false, true] {
            for (budget, expected_ids) in [
                (3, vec![b"a".as_slice()]),
                (4, vec![b"a".as_slice()]),
                (5, vec![b"a".as_slice(), b"b".as_slice()]),
            ] {
                let cache = g.cache(mode, warm).await;
                let out = g.search(&cache, &g.trees, mode, budget).await.0.unwrap();
                assert_eq!(out.visited_partitions(), budget);
                assert_eq!(out.partition_budget_exhausted, budget < 5);
                assert_eq!(out.visited_leaf_entries(), expected_ids.len() as u64);
                assert_eq!(candidate_ids(&out), expected_ids);
            }

            // Working-resource admission at the mixed frontier (leaf before internal):
            // leaf visits before the internal partition trips `routing_working_bytes = 1`.
            let cache = g.cache(mode, warm).await;
            let tight = RoutingExecution::for_tests(1);
            let mut state = Traversal::seed(
                &[],
                16_384,
                super::super::candidates::GlobalCandidatePool::new(10, 8).unwrap(),
                None,
            )
            .unwrap();
            for (tree, level) in [(0, 1), (1, 2)] {
                state.frontier.inject(tree, pk(2), level).unwrap();
            }
            let req = TraversalRequest {
                routing: &QUERY,
                trees: &g.trees,
                predicates: &TreePredicates::None,
                prefetched_root_header: None,
                budgets: budgets(10),
                rerank_capacity: 64,
                leaf_beam: 128,
                routing_mode: mode,
                ef_search: DEFAULT_EF_SEARCH,
            };
            let query = RaBitQQuery::new(&QUERY, Metric::L2).unwrap();
            let routing_query = CentroidQuery::new(&QUERY).unwrap();
            let ctx = VisitContext {
                input_bytes: 0,
                execution: &tight,
                manifest: &g.fixture.manifest,
                cache: &cache,
                kernel: g.fixture.kernel.metric_kernel(),
                query: &query,
                routing_query: &routing_query,
                request: req,
            };
            let mut txn = ReadLogicalTxn::for_index(
                MockReadTxn::new(g.fixture.items.clone()),
                &g.fixture.manifest,
            );
            let mut coop = CoopBudget::new();
            assert_eq!(
                state
                    .run(&mut txn, &ctx, &mut coop)
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::LimitExceeded
            );
            assert_eq!(state.visited_leaf_entries, 1);
        }
    }

    // ADR 0019 #2c: Exact reuses warm InternalGraph projections installed by HNSW with 0 scans.
    let warmed = g.cache(RoutingMode::PartitionLocalHnsw, true).await;
    let (out, raw) = g
        .search(&warmed, &g.trees[1..], RoutingMode::Exact, 10)
        .await;
    assert_eq!(candidate_ids(&out.unwrap()), vec![b"b".as_slice()]);
    assert_eq!(raw.scans, 0);
}

#[tokio::test]
async fn mixed_depth_graph_prefetch_rejects_missing_descriptor_and_stale_epoch() {
    for mode in GRAPH_ROUTING_MODES {
        // Cold HNSW miss rejects missing GraphDescriptor with Corruption; ADR 0019 #2c Exact
        // routes via SoA Child Entries without reading GraphDescriptor.
        let mut cold = MixedDepthGraph::new();
        let cold_cache = cold.cache(mode, false).await;
        let desc = keys::graph_descriptor_key(id(1), &cold.trees[1], pk(2));
        cold.fixture.items.retain(|(k, _)| *k != desc);
        let cold_res = cold.search(&cold_cache, &cold.trees, mode, 10).await.0;
        match mode {
            RoutingMode::PartitionLocalHnsw => assert_corruption(cold_res),
            RoutingMode::Exact => {
                assert_eq!(
                    candidate_ids(&cold_res.unwrap()),
                    vec![b"a".as_slice(), b"b".as_slice()]
                );
                continue;
            }
        }

        // ADR 0019 #2d: warm InternalGraph hit validated by snapshot Header epoch skips
        // GraphDescriptor KV read; bumping Header epoch forces a miss -> Corruption.
        let mut warm = MixedDepthGraph::new();
        let warm_cache = warm.cache(mode, true).await;
        warm.fixture.items.retain(|(k, _)| *k != desc);
        let out = warm
            .search(&warm_cache, &warm.trees, mode, 10)
            .await
            .0
            .unwrap();
        assert_eq!(candidate_ids(&out), vec![b"a".as_slice(), b"b".as_slice()]);

        let b = warm.trees[1].clone();
        warm.fixture
            .header_only(&b, 2, 2, GRAPH_MIN_NODES, 1, PartitionState::Ready);
        assert_corruption(warm.search(&warm_cache, &warm.trees, mode, 10).await.0);
    }
}

#[tokio::test]
async fn graph_parent_small_for_exploration_width_routes_exact_without_graph_reads() {
    // Every graph-bearing parent has GRAPH_MIN_NODES children, and the search
    // routes through a local graph only when it holds at least eight times
    // max(beam, ef_search). Dropping all descriptors separates the two paths:
    // only graph routing reads them.
    let mut f = MixedDepthGraph::new();
    let descriptors = [(0, 1), (1, 1), (1, 2)]
        .map(|(tree, parent)| keys::graph_descriptor_key(id(1), &f.trees[tree], pk(parent)));
    f.fixture.items.retain(|(k, _)| !descriptors.contains(k));
    let width = (GRAPH_MIN_NODES / 8) as usize;
    for (ef_search, graph_routed) in [(width, true), (width + 1, false)] {
        let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
        let (out, _) = f
            .fixture
            .query(&f.trees, 10, 1)
            .mode(RoutingMode::PartitionLocalHnsw)
            .ef_search(ef_search)
            .cache(&cache)
            .working_bytes(16 << 20)
            .run()
            .await;
        if graph_routed {
            assert_corruption(out);
        } else {
            assert_eq!(
                candidate_ids(&out.unwrap()),
                vec![b"a".as_slice(), b"b".as_slice()]
            );
        }
    }
}

// =========================================================================
// 2. Metadata batching, caching, KV call shapes, and root batching
// =========================================================================

#[tokio::test]
async fn traversal_reads_each_header_once_across_cache_modes() {
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.header(&tree, 1, 2, 2, PartitionState::Ready);
    f.child_leaf(&tree, 1, 2, "a", 1, 1.0);
    f.child_leaf(&tree, 1, 3, "b", 1, 2.0);
    let trees = [tree];
    for capacity in [0, 1, DEFAULT_CACHE_BYTES] {
        let cache = PartitionCache::new(capacity);
        for pass in 0..2 {
            let (out, raw) = f.query(&trees, 8, LEAF_BEAM).cache(&cache).run().await;
            let out = out.expect("traverse");
            // Each visited partition's view is read once: the root's as its
            // `Header` and `LeafCounter` pair (its level is unknown before
            // reading), each edge-proven leaf's as its `LeafCounter` alone.
            assert_eq!(
                raw.gets + raw.batch_sizes.iter().sum::<usize>(),
                4,
                "one view read per visited partition: capacity={capacity}, pass={pass}"
            );
            let expected_scans = if capacity > 1 && pass == 1 { 0 } else { 3 };
            assert_eq!(
                raw.scans, expected_scans,
                "capacity={capacity}, pass={pass}"
            );
            assert_eq!(candidate_ids(&out), vec![b"a".as_slice(), b"b".as_slice()]);
            assert_eq!(out.visited_partitions(), 3);
            assert_eq!(out.visited_leaf_entries(), 2);
            assert!(!out.partition_budget_exhausted());
        }
    }
}

#[tokio::test]
async fn metadata_batches_are_bounded_and_read_each_key_once() {
    let children = PARTITION_METADATA_BATCH as u32 + 6;
    let pred_holder = Fixture::graphless().eq_x(1);
    for (level, pred) in [(2, None), (1, None), (1, Some(&pred_holder))] {
        let mut f = Fixture::graphless_with_max_internal(64);
        let tree = f.tree(1);
        f.header(&tree, 1, level + 1, children, PartitionState::Ready);
        for partition in 2..u64::from(children) + 2 {
            f.child(&tree, 1, partition, [partition as f32, 0.0]);
            f.header(&tree, partition, level, 0, PartitionState::Ready);
            if level == 1 {
                f.synopsis(&tree, partition, &[]);
            }
        }
        let trees = [tree];
        for capacity in [0, DEFAULT_CACHE_BYTES] {
            let cache = PartitionCache::new(capacity);
            for pass in 0..2 {
                let (out, raw) = f
                    .query(&trees, children + 2, 4_096)
                    .opt_pred(pred)
                    .cache(&cache)
                    .run()
                    .await;
                let out = out.expect("traverse empty beam");
                assert_eq!(out.visited_partitions(), children + 1);
                assert!(!out.partition_budget_exhausted());
                assert!(
                    raw.batch_scan_sizes
                        .iter()
                        .all(|&s| s <= BODY_PREFETCH_BATCH)
                );
                assert_eq!(raw.gets, 0, "the root view is one Header/LeafCounter batch");
                // Each child reads one view key (an internal `Header`, a leaf
                // `LeafCounter`), and a cold filtered leaf also its `Synopsis`.
                let keys_per = 1 + usize::from(pred.is_some() && (capacity == 0 || pass == 0));
                assert_eq!(
                    raw.batch_sizes.iter().sum::<usize>(),
                    2 + children as usize * keys_per
                );
                assert!(
                    raw.batch_sizes
                        .iter()
                        .all(|&s| s <= PARTITION_METADATA_BATCH * keys_per)
                );
                assert_eq!(
                    raw.batch_sizes.len(),
                    3,
                    "one root batch, then coalesced child metadata batches"
                );
            }
        }
    }
}

#[tokio::test]
async fn metadata_batch_respects_partition_budget_for_headers_and_synopses() {
    // Unfunded missing Header (levels 1 and 2) is never read until funded.
    for level in [1, 2] {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, level + 1, 3, PartitionState::Ready);
        for partition in 2..5 {
            f.child(&tree, 1, partition, [partition as f32, 0.0]);
        }
        f.header(&tree, 2, level, 0, PartitionState::Ready);
        f.header(&tree, 3, level, 0, PartitionState::Ready);
        let trees = [tree];
        for limit in 1..4 {
            let out = f.query(&trees, limit, LEAF_BEAM).ok().await;
            assert_eq!(out.visited_partitions(), limit);
            assert!(out.partition_budget_exhausted());
        }
        assert_corruption(f.query(&trees, 4, LEAF_BEAM).outcome().await);
    }

    // Unfunded missing Synopsis under an active predicate is never read until funded.
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.header(&tree, 1, 2, 2, PartitionState::Ready);
    for partition in 2..4 {
        f.child(&tree, 1, partition, [partition as f32, 0.0]);
        f.header(&tree, partition, 1, 0, PartitionState::Ready);
    }
    f.synopsis(&tree, 2, &[]);
    let pred = f.eq_x(1);
    let trees = [tree];
    let funded = f.query(&trees, 2, LEAF_BEAM).pred(&pred).ok().await;
    assert_eq!(funded.visited_partitions(), 2);
    assert!(funded.partition_budget_exhausted());
    assert_corruption(f.query(&trees, 3, LEAF_BEAM).pred(&pred).outcome().await);
}

#[tokio::test]
async fn prefetched_root_header_and_empty_internal_skip_redundant_kv_reads() {
    // Empty internal root skips its body scan on a graphless index.
    let mut empty = Fixture::graphless();
    let empty_tree = empty.tree(1);
    empty.header(&empty_tree, 1, 2, 0, PartitionState::Ready);
    let (out, raw) = empty.query(&[empty_tree], 8, LEAF_BEAM).run().await;
    let out = out.expect("empty internal root succeeds");
    assert_eq!(out.visited_partitions(), 1);
    assert!(out.candidates().is_empty());
    assert_eq!(raw.scans, 0);

    // Prefetched root Header avoids reading the root Header from KV (omitted from KV to prove it).
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    let root_digest = [(pk(2), [1.0_f32, 0.0]), (pk(3), [2.0_f32, 0.0])]
        .into_iter()
        .fold(0_u128, |digest, (child, centroid)| {
            digest.wrapping_add(crate::storage::values::child_entry_digest_u128(
                child,
                &PartitionCentroid::new(&centroid).unwrap(),
            ))
        })
        .to_be_bytes();
    let root_header = PartitionHeader::new_internal(
        2,
        2,
        0,
        None,
        PartitionTransition::Ready,
        2,
        0,
        0,
        root_digest,
    )
    .expect("header");
    f.child_leaf(&tree, 1, 2, "a", 1, 1.0);
    f.child_leaf(&tree, 1, 3, "b", 1, 2.0);
    let (out, raw) = f
        .query(&[tree], 8, LEAF_BEAM)
        .prefetched_root(root_header)
        .run()
        .await;
    assert_eq!(
        candidate_ids(&out.expect("uses prefetched root header")),
        vec![b"a".as_slice(), b"b".as_slice()]
    );
    assert_eq!(raw.gets, 0, "root Header should not trigger a point get");
    assert_eq!(
        raw.batch_sizes,
        vec![2],
        "only the two edge-proven leaf counters fetch"
    );
}

#[tokio::test]
async fn multi_tree_root_batching_coalesces_scans_and_respects_draining_budget() {
    // 1. 16 Ready level-1 roots coalesce into one Header/LeafCounter batch_get
    //    and one body batch_scan.
    let mut ready = Fixture::graphless();
    let ready_trees: Vec<_> = (1..=16_i64)
        .map(|t| {
            let tree = ready.tree(t);
            ready.header(&tree, 1, 1, 1, PartitionState::Ready);
            ready.entry(&tree, 1, &format!("t{t}"), 1, [t as f32, 0.0]);
            tree
        })
        .collect();
    let (out, raw) = ready.query(&ready_trees, 64, LEAF_BEAM).run().await;
    let out = out.unwrap();
    assert_eq!(out.visited_partitions(), 16);
    assert_eq!(out.candidates().len(), 16);
    assert_eq!(raw.gets, 0, "all 16 root Headers must batch");
    assert_eq!(raw.batch_sizes, vec![32]);
    assert_eq!(raw.batch_scan_sizes, vec![16]);
    assert_eq!(raw.scans, 16);

    // 2. Funded root batching `min(roots, remaining / 3)`: trees A & B are DrainingSplit
    //    (3 visits each), tree C is missing its Header (corrupt). Budget=6 funds only A & B.
    let mut drain = Fixture::graphless();
    let (a, b, c) = (drain.tree(1), drain.tree(2), drain.tree(3));
    drain.draining_root(
        &a,
        Some(("a1", 100, 1.0)),
        [("a2", 100, 2.0), ("a3", 100, 3.0)],
    );
    drain.draining_root(
        &b,
        Some(("b1", 100, 4.0)),
        [("b2", 100, 5.0), ("b3", 100, 6.0)],
    );
    let pred = drain.eq_x(100);
    let (out, raw) = drain
        .query(&[a, b, c], 6, LEAF_BEAM)
        .pred(&pred)
        .run()
        .await;
    let out = out.expect("funded roots never read unfunded corrupt tree C");
    assert_eq!(out.visited_partitions(), 6);
    assert!(out.partition_budget_exhausted());
    assert_eq!(
        candidate_ids(&out),
        vec![b"a1".as_slice(), b"a2", b"a3", b"b1", b"b2", b"b3"]
    );
    assert_eq!(
        raw.gets, 0,
        "inline DrainingSplit transition needs zero extra single gets"
    );
    assert!(!raw.batch_sizes.is_empty());
}

#[tokio::test]
async fn receiving_split_leaves_batch_counters_and_prune_with_their_synopses() {
    // 1. Beam batching: mixed ReceivingSplit, Ready, and non-root DrainingSplit
    //    leaves read their Header and Leaf Counter together.
    let mut beam = Fixture::graphless();
    let tree = beam.tree(1);
    beam.header(&tree, 1, 2, 4, PartitionState::Ready);
    for (leaf, transition, dist) in [
        (
            2_u64,
            PartitionTransition::ReceivingSplit { source: pk(5) },
            1.0,
        ),
        (3, PartitionTransition::Ready, 2.0),
        (
            4,
            PartitionTransition::ReceivingSplit { source: pk(5) },
            3.0,
        ),
        (
            5,
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(4),
            },
            4.0,
        ),
    ] {
        beam.child(&tree, 1, leaf, [dist, 0.0]);
        beam.header_transition(&tree, leaf, 1, 1, 0, transition);
        beam.synopsis(&tree, leaf, &[100]);
        beam.entry(&tree, leaf, &format!("r{leaf}"), 100, [dist, 0.0]);
    }
    let pred = beam.eq_x(100);
    let trees = [tree];
    // The root view batch precedes the leaf wave's (LeafCounter[, Synopsis])
    // batch: a leaf's transition never affects its visit.
    for (opt_p, expected_batches) in [(None, vec![2, 4]), (Some(&pred), vec![2, 8])] {
        let (out, raw) = beam
            .query(&trees, 16, LEAF_BEAM)
            .opt_pred(opt_p)
            .run()
            .await;
        let out = out.expect("receiving-split beam succeeds");
        assert_eq!(
            candidate_ids(&out),
            vec![b"r2".as_slice(), b"r3", b"r4", b"r5"]
        );
        assert_eq!(out.visited_partitions(), 5);
        assert_eq!(out.visited_leaf_entries(), 4);
        assert_eq!(raw.gets, 0);
        assert_eq!(raw.batch_sizes, expected_batches);
    }

    // 2. A ReceivingSplit leaf prunes and caches with its own Synopsis exactly
    //    like a Ready leaf: a synopsis that excludes the predicate skips the
    //    body scan.
    let mut pruning = Fixture::graphless();
    let tree = pruning.tree(1);
    pruning.header(&tree, 1, 2, 2, PartitionState::Ready);
    for (leaf, rid, x, dist) in [(2_u64, "match", 100, 1.0), (3, "miss", 10, 2.0)] {
        pruning.child(&tree, 1, leaf, [dist, 0.0]);
        pruning.header_transition(
            &tree,
            leaf,
            1,
            1,
            0,
            PartitionTransition::ReceivingSplit { source: pk(5) },
        );
        pruning.synopsis(&tree, leaf, &[x]);
        pruning.entry(&tree, leaf, rid, x, [dist, 0.0]);
    }
    let pred = pruning.eq_x(100);
    let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
    let (out, raw) = pruning
        .one(&tree, 16, LEAF_BEAM)
        .pred(&pred)
        .cache(&cache)
        .record_keys()
        .run()
        .await;
    let out = out.expect("ReceivingSplit search succeeds");
    assert_eq!(candidate_ids(&out), vec![b"match".as_slice()]);
    assert_eq!(
        raw.scan_count_with_prefix(keys::leaf_entry_range(id(1), &tree, pk(3)).start()),
        0,
        "a synopsis-pruned ReceivingSplit leaf skips its body scan"
    );
    assert_eq!(
        cache.has_synopsis_batch(id(1), &[(&tree, pk(2)), (&tree, pk(3))]),
        vec![true, true],
        "ReceivingSplit leaves cache their synopses"
    );
}

// =========================================================================
// 3. Fairness, ordering, beam selection, and candidate cap
// =========================================================================

#[tokio::test]
async fn trees_advance_fairly_under_one_shared_budget() {
    let mut f = Fixture::graphless();
    let first = f.tree(1);
    f.header(&first, 1, 1, 2, PartitionState::Ready);
    f.synopsis(&first, 1, &[0, 0]);
    f.entry(&first, 1, "a4", 0, [2.0, 0.0]);
    f.entry(&first, 1, "a16", 0, [4.0, 0.0]);
    let second = f.tree(2);
    f.header(&second, 1, 1, 2, PartitionState::Ready);
    f.synopsis(&second, 1, &[0, 0]);
    f.entry(&second, 1, "b1", 0, [1.0, 0.0]);
    f.entry(&second, 1, "b9", 0, [3.0, 0.0]);
    let trees = [first, second];

    let all = f.query(&trees, 16, LEAF_BEAM).ok().await;
    let mut ids = candidate_ids(&all);
    ids.sort_unstable();
    assert_eq!(ids, vec![b"a16".as_slice(), b"a4", b"b1", b"b9"]);
    assert_eq!(all.visited_partitions(), 2);
    assert!(!all.partition_budget_exhausted());

    // Roots tie at distance 0, so enumeration order decides when budget funds 1 visit.
    let one = f.query(&trees, 1, LEAF_BEAM).ok().await;
    assert_eq!(candidate_ids(&one), vec![b"a16".as_slice(), b"a4"]);
    assert_eq!(one.visited_partitions(), 1);
    assert!(one.partition_budget_exhausted());
}

#[tokio::test]
async fn internal_distance_ties_break_to_the_smaller_partition_key() {
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.header(&tree, 1, 2, 2, PartitionState::Ready);
    for (leaf, rid, vector) in [(2, "p2", [1.0, 0.0]), (3, "p3", [2.0, 0.0])] {
        f.child(&tree, 1, leaf, [1.0, 0.0]);
        f.header(&tree, leaf, 1, 1, PartitionState::Ready);
        f.synopsis(&tree, leaf, &[0]);
        f.entry(&tree, leaf, rid, 0, vector);
    }
    let trees = [tree];

    let full = f.query(&trees, 3, LEAF_BEAM).ok().await;
    assert_eq!(candidate_ids(&full), vec![b"p2".as_slice(), b"p3"]);
    assert_eq!(full.visited_partitions(), 3);
    assert!(!full.partition_budget_exhausted());

    let limited = f.query(&trees, 2, LEAF_BEAM).ok().await;
    assert_eq!(candidate_ids(&limited), vec![b"p2".as_slice()]);
    assert_eq!(limited.visited_partitions(), 2);
    assert!(limited.partition_budget_exhausted());
}

#[tokio::test]
async fn beam_selects_children_globally_and_prunes_without_exhaustion() {
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.header(&tree, 1, 3, 2, PartitionState::Ready);
    f.header(&tree, 2, 2, 4, PartitionState::Ready);
    f.header(&tree, 3, 2, 4, PartitionState::Ready);
    f.child(&tree, 1, 2, [0.0, 0.0]);
    f.child(&tree, 1, 3, [1.0, 0.0]);
    for (parent, leaf, dist, rid) in [
        (2, 4, 2.0, "a2"),
        (2, 5, 3.0, "a3"),
        (2, 6, 4.0, "a4"),
        (2, 7, 5.0, "a5"),
        (3, 8, 0.1, "b01"),
        (3, 9, 0.2, "b02"),
        (3, 10, 6.0, "b6"),
        (3, 11, 7.0, "b7"),
    ] {
        f.child_leaf(&tree, parent, leaf, rid, 0, dist);
    }
    let trees = [tree];

    for (beam, expected_visits, expected_ids) in [
        (
            8,
            11,
            vec![
                b"b01".as_slice(),
                b"b02",
                b"a2",
                b"a3",
                b"a4",
                b"a5",
                b"b6",
                b"b7",
            ],
        ),
        // Beam 4 visits both level-2 parents and selects the top-4 leaves globally across them.
        (4, 7, vec![b"b01".as_slice(), b"b02", b"a2", b"a3"]),
        // Beam 2 admits only level-2 parent pk2; pk3's subtree is pruned without exhaustion.
        (2, 4, vec![b"a2".as_slice(), b"a3"]),
        // Beam 1 is a greedy single path to the nearest leaf under pk2.
        (1, 3, vec![b"a2".as_slice()]),
    ] {
        let out = f.query(&trees, 16, beam).ok().await;
        let mut expected_ids = expected_ids;
        expected_ids.sort_unstable();
        assert_eq!(candidate_ids(&out), expected_ids, "beam={beam}");
        assert_eq!(out.visited_partitions(), expected_visits, "beam={beam}");
        assert!(!out.partition_budget_exhausted(), "beam={beam}");
    }
}

#[tokio::test]
async fn tied_entries_are_all_certified_for_exact_record_id_tie_breaking() {
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.header(&tree, 1, 1, 3, PartitionState::Ready);
    f.synopsis(&tree, 1, &[0, 0, 0]);
    f.entry(&tree, 1, "b", 0, [1.0, 0.0]);
    f.entry(&tree, 1, "a", 0, [1.0, 0.0]);
    f.entry(&tree, 1, "c", 0, [3.0, 0.0]);

    // With certification rank 1, both entries tied at the nearest distance
    // stay certified so exact reranking breaks the tie by Record ID; the
    // farther "c" may remain only if its bounds overlap.
    let out = f.query(&[tree], 16, LEAF_BEAM).rerank_cap(1).ok().await;
    let ids = candidate_ids(&out);
    assert!(ids.starts_with(&[b"a".to_vec(), b"b".to_vec()]), "{ids:?}");
    assert_eq!(out.visited_leaf_entries(), 3);
    let (selected, truncated) = out.into_candidates().select().unwrap();
    assert!(!truncated);
    assert!(selected.len() >= 2);
}

// =========================================================================
// 4. Corruption fail-closed contracts
// =========================================================================

#[tokio::test]
async fn corrupt_topology_headers_states_synopses_and_entries_fail_closed() {
    // Missing/inconsistent partition headers.
    for (case, root_level, child_level) in [
        ("missing root Header", None, None),
        ("missing child Header", Some(2), None),
        ("child level mismatch", Some(2), Some(2)),
    ] {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        if let Some(level) = root_level {
            f.header(&tree, 1, level, 1, PartitionState::Ready);
            f.child(&tree, 1, 2, [0.0, 0.0]);
        }
        if let Some(level) = child_level {
            f.header(&tree, 2, level, 0, PartitionState::Ready);
        }
        assert_eq!(
            f.query(&[tree], 16, LEAF_BEAM)
                .outcome()
                .await
                .err()
                .map(|e| e.kind()),
            Some(ErrorKind::Corruption),
            "{case}"
        );
    }

    // Second incoming Child Entry for one non-root partition.
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 3, 2, PartitionState::Ready);
        f.header(&tree, 2, 2, 1, PartitionState::Ready);
        f.header(&tree, 3, 2, 1, PartitionState::Ready);
        f.header(&tree, 4, 1, 0, PartitionState::Ready);
        for (p, c, d) in [(1, 2, 0.0), (1, 3, 1.0), (2, 4, 0.0), (3, 4, 0.0)] {
            f.child(&tree, p, c, [d, 0.0]);
        }
        f.assert_corrupt(&[tree]).await;
    }

    // Illegal root states (ReceivingSplit / Merging) and illegal parent_hint invariants.
    for state in [PartitionState::ReceivingSplit, PartitionState::Merging] {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 1, 0, state);
        f.assert_corrupt(&[tree]).await;
    }
    // Root with non-zero parent_hint or non-root with zero parent_hint fails closed.
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.upsert(
            keys::header_key(f.index(), &tree, pk(1)),
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(1, 0, 0, Some(pk(2)), PartitionTransition::Ready).unwrap(),
            )),
        );
        f.assert_corrupt(&[tree]).await;
    }
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 2, 1, PartitionState::Ready);
        f.child(&tree, 1, 2, [0.0, 0.0]);
        f.upsert(
            keys::header_key(f.index(), &tree, pk(2)),
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).unwrap(),
            )),
        );
        f.assert_corrupt(&[tree]).await;
    }

    // Missing Synopsis under an active predicate.
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 2, 1, PartitionState::Ready);
        f.child_leaf(&tree, 1, 2, "x", 0, 1.0);
        let pred = f.eq_x(0);
        assert_corruption(f.query(&[tree], 16, LEAF_BEAM).pred(&pred).outcome().await);
    }

    // Truncated Leaf Entry (unfiltered and MayMatch filtered) and truncated Child Entry.
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 1, 1, PartitionState::Ready);
        f.synopsis(&tree, 1, &[0, 1]);
        let mut value = encode(
            &f.manifest,
            &PersistentValue::LeafEntry(LeafEntry::new(vec![Value::I64(0)], quantize([1.0, 0.0]))),
        );
        value.pop();
        f.raw_entry(&tree, 1, "x", value);
        let trees = [tree];
        f.assert_corrupt(&trees).await;
        let pred = f.eq_x(1);
        assert_corruption(f.query(&trees, 16, LEAF_BEAM).pred(&pred).outcome().await);

        let mut cf = Fixture::graphless();
        let tree = cf.tree(1);
        cf.header(&tree, 1, 2, 1, PartitionState::Ready);
        let mut value = encode(
            &cf.manifest,
            &PersistentValue::ChildEntry(ChildEntry::new(vec![0.0, 0.0])),
        );
        value.pop();
        cf.raw_child(&tree, 1, 2, value);
        cf.assert_corrupt(&[tree]).await;
    }
}

#[tokio::test]
async fn duplicate_record_ids_across_leaves_are_corruption() {
    let mut f = Fixture::graphless();
    let first = f.tree(1);
    f.header(&first, 1, 1, 1, PartitionState::Ready);
    f.synopsis(&first, 1, &[0]);
    f.entry(&first, 1, "dup", 0, [1.0, 0.0]);
    let second = f.tree(2);
    f.header(&second, 1, 1, 1, PartitionState::Ready);
    f.synopsis(&second, 1, &[0]);
    f.entry(&second, 1, "dup", 0, [2.0, 0.0]);

    let out = f.query(&[first, second], 16, LEAF_BEAM).ok().await;
    assert_eq!(
        out.into_candidates().select().err().map(|e| e.kind()),
        Some(ErrorKind::Corruption)
    );
}

#[tokio::test]
async fn unselected_duplicate_sibling_is_deferred_to_verify_while_selected_fails_closed() {
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.header(&tree, 1, 3, 2, PartitionState::Ready);
    f.header(&tree, 2, 2, 3, PartitionState::Ready);
    f.header(&tree, 3, 2, 3, PartitionState::Ready);
    f.child(&tree, 1, 2, [0.0, 0.0]);
    f.child(&tree, 1, 3, [1.0, 0.0]);
    // Distant duplicate leaf pk(5) sits outside top-4 under both level-2 parents.
    for (p, c, d) in [
        (2, 4, 0.5),
        (2, 7, 0.6),
        (2, 5, 50.0),
        (3, 6, 1.0),
        (3, 8, 1.1),
        (3, 5, 51.0),
    ] {
        f.child(&tree, p, c, [d, 0.0]);
    }
    for (leaf, dist, rid) in [
        (4_u64, 0.5, "n1"),
        (7, 0.6, "n2"),
        (6, 1.0, "n3"),
        (8, 1.1, "n4"),
        (5, 50.0, "dup"),
    ] {
        f.header(&tree, leaf, 1, 1, PartitionState::Ready);
        f.entry(&tree, leaf, rid, 0, [dist, 0.0]);
    }
    let trees = [tree];

    let narrow = f.query(&trees, 16, 4).ok().await;
    assert_eq!(
        candidate_ids(&narrow),
        vec![b"n1".as_slice(), b"n2", b"n3", b"n4"]
    );
    f.assert_corrupt(&trees).await;
}

// =========================================================================
// 5. Filtered EffectiveLeaves, per-tree predicates & SynopsisConfig::None
// =========================================================================

#[tokio::test]
async fn filtered_tree_allowances_are_independent_and_share_the_visit_budget() {
    for matching in [false, true] {
        let mut f = Fixture::graphless();
        let (a, b) = (f.tree(1), f.tree(2));
        f.header(&a, 1, 2, 2, PartitionState::Ready);
        for leaf in [2_u64, 3] {
            f.child_leaf_syn(&a, 1, leaf, &format!("a{leaf}"), 100, leaf as f32);
        }
        f.header(&b, 1, 3, 2, PartitionState::Ready);
        for (parent, leaf) in [(2_u64, 4_u64), (3, 5)] {
            let val = if matching && leaf == 5 { 100 } else { 0 };
            f.child(&b, 1, parent, [parent as f32, 0.0]);
            f.header(&b, parent, 2, 1, PartitionState::Ready);
            f.child_leaf_may(&b, parent, leaf, &format!("b{leaf}"), val, leaf as f32);
        }
        let trees = [a, b];
        let res = f.filtered(&trees, 7, 1).await.unwrap();
        assert_eq!(res.visited_partitions(), 7);
        assert_eq!(res.visited_leaf_entries(), 3);
        assert!(!res.partition_budget_exhausted());
        assert_eq!(
            candidate_ids(&res),
            if matching {
                vec![b"a2".as_slice(), b"b5"]
            } else {
                vec![b"a2".as_slice()]
            }
        );
        let limited = f.filtered(&trees, 5, 1).await.unwrap();
        assert_eq!(limited.visited_partitions(), 5);
        assert!(limited.partition_budget_exhausted());
    }
}

#[tokio::test]
async fn filtered_pending_growth_obeys_routing_working_bytes() {
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.header(&tree, 1, 2, 200, PartitionState::Ready);
    for child in 2..202 {
        f.child(&tree, 1, child, [child as f32, 0.0]);
    }
    let pred = f.eq_x(100);
    // Retaining all 200 children exceeds 16 KiB under 24 B/entry accounting.
    let err = f
        .query(&[tree], 200, 1)
        .pred(&pred)
        .working_bytes(16 << 10)
        .outcome()
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
}

#[tokio::test]
async fn effective_leaves_allowance_refill_and_parent_resumption() {
    // 1. MayMatch leaves without hits do not consume effective-leaf allowance.
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 2, 3, PartitionState::Ready);
        for leaf in 2..=4_u64 {
            let val = if leaf == 4 { 100 } else { 0 };
            f.child_leaf_may(&tree, 1, leaf, &format!("r{leaf}"), val, leaf as f32);
        }
        let res = f.filtered(&[tree], 10, 1).await.unwrap();
        assert_eq!(candidate_ids(&res), vec![b"r4".as_slice()]);
        assert_eq!(res.visited_leaf_entries(), 3);
        assert!(!res.partition_budget_exhausted());
    }

    // 2. Refill visits only the remaining effective-leaf allowance for AllMatch
    //    leaves (leaf 2 misses, 3 & 4 hit; AllMatch leaf 5 is never visited
    //    even under generous visit budgets).
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 2, 4, PartitionState::Ready);
        f.child_leaf_may(&tree, 1, 2, "r2", 0, 2.0);
        for leaf in 3..=5_u64 {
            f.child_leaf_syn(&tree, 1, leaf, &format!("r{leaf}"), 100, leaf as f32);
        }
        let trees = [tree];
        for visits in [4, 10] {
            let res = f.filtered(&trees, visits, 2).await.unwrap();
            assert_eq!(candidate_ids(&res), vec![b"r3".as_slice(), b"r4"]);
            assert_eq!(res.visited_partitions(), 4);
            assert_eq!(res.visited_leaf_entries(), 3);
            assert!(!res.partition_budget_exhausted());
        }
    }

    // 3. Parent resumption across branches discarded by ordinary beam=1, visit-limit exhaustion,
    //    and natural completion when all leaves are rejected at the exact visit limit.
    for matching in [true, false] {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 3, 2, PartitionState::Ready);
        for (parent, leaf, dist, val) in
            [(2, 4, 0.0, 0), (3, 5, 10.0, if matching { 100 } else { 0 })]
        {
            f.child(&tree, 1, parent, [dist, 0.0]);
            f.header(&tree, parent, 2, 1, PartitionState::Ready);
            f.child_leaf_syn(&tree, parent, leaf, &format!("r{leaf}"), val, dist);
        }
        let trees = [tree];
        let full = f
            .filtered(&trees, if matching { 10 } else { 5 }, 1)
            .await
            .unwrap();
        assert_eq!(full.visited_partitions(), 5);
        assert!(!full.partition_budget_exhausted());
        assert_eq!(
            candidate_ids(&full),
            if matching {
                vec![b"r5".as_slice()]
            } else {
                vec![]
            }
        );
        if matching {
            let limited = f.filtered(&trees, 3, 1).await.unwrap();
            assert!(limited.candidates().is_empty());
            assert_eq!(limited.visited_partitions(), 3);
            assert!(limited.partition_budget_exhausted());
        }
    }
}

#[tokio::test]
async fn effective_leaf_target_does_not_skip_root_split_targets() {
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.draining_root(&tree, None, [("r2", 100, 2.0), ("r3", 100, 3.0)]);
    let trees = [tree];

    let full = f.filtered(&trees, 10, 1).await.unwrap();
    assert_eq!(full.candidates().len(), 2);
    assert_eq!(full.visited_partitions(), 3);
    assert!(!full.partition_budget_exhausted());

    let limited = f.filtered(&trees, 2, 1).await.unwrap();
    assert_eq!(limited.candidates().len(), 1);
    assert!(limited.partition_budget_exhausted());
}

#[tokio::test]
async fn effective_leaves_wave_floor_anti_starvation_and_level_three_expansion() {
    // 1. Wave floor prevents geometric Zeno collapse on 50% selectivity (100 leaves, beam=40).
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 2, 100, PartitionState::Ready);
        for i in 0..100_u64 {
            let leaf = 2 + i;
            let val = if i % 2 == 1 { 100 } else { 0 };
            f.child_leaf_may(&tree, 1, leaf, &format!("r{leaf}"), val, (i + 1) as f32);
        }
        let pred = f.eq_x(100);
        let (out, raw) = f.query(&[tree], 200, 40).pred(&pred).run().await;
        let out = out.unwrap();
        assert_eq!(out.candidates().len(), 40);
        assert_eq!(out.visited_partitions(), 81);
        assert_eq!(out.visited_leaf_entries(), 80);
        assert!(!out.partition_budget_exhausted());
        // After the root view batch, the leaf waves finish in at most two
        // metadata batches AND at most two leaf body batch_scans (no geometric
        // 40 -> 20 -> 10 -> 5 -> ... collapse).
        assert_eq!(raw.batch_sizes[0], 2, "root view batch");
        assert!(
            raw.batch_sizes.len() <= 3,
            "adaptive wave floor finishes in <= 2 leaf metadata batches, got {:?}",
            raw.batch_sizes
        );
        // Root body scan + Wave 1 (40 leaves) + Wave 2 (40 leaves) => <= 2 leaf
        // body batch_scans (excluding single-leg root scan if recorded via scan).
        assert!(
            raw.batch_scan_sizes.len() <= 2,
            "MayMatch sub-batching must finish in <= 2 body batch_scans, got {:?}",
            raw.batch_scan_sizes
        );
    }

    // 2. Anti-starvation: parent 3 (dist=2.5) expands before draining parent 2's 20 far misses.
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 3, 2, PartitionState::Ready);
        f.child(&tree, 1, 2, [1.0, 0.0]);
        f.header(&tree, 2, 2, 20, PartitionState::Ready);
        for i in 0..20_u64 {
            f.child_leaf_syn(&tree, 2, 10 + i, &format!("miss{i}"), 0, 1.0 + i as f32);
        }
        f.child(&tree, 1, 3, [2.5, 0.0]);
        f.header(&tree, 3, 2, 1, PartitionState::Ready);
        f.child_leaf_syn(&tree, 3, 100, "near_hit", 100, 2.6);
        let out = f.filtered(&[tree], 10, 2).await.unwrap();
        assert_eq!(candidate_ids(&out), vec![b"near_hit".as_slice()]);
    }

    // 3. Generalized farther-than-parent expands level-3 ancestor B (dist=4.5) before scanning
    //    A1's dist-5+ leaves even when wasted=1 < leaf_beam=4 (drained_cap=false).
    {
        let mut f = Fixture::graphless();
        let tree = f.tree(1);
        f.header(&tree, 1, 4, 2, PartitionState::Ready);
        f.child(&tree, 1, 2, [1.0, 0.0]);
        f.header(&tree, 2, 3, 1, PartitionState::Ready);
        f.child(&tree, 2, 10, [1.0, 0.0]);
        f.header(&tree, 10, 2, 20, PartitionState::Ready);
        for i in 0..20_u64 {
            let val = if i < 3 { 100 } else { 0 };
            f.child_leaf_syn(&tree, 10, 100 + i, &format!("a_{i}"), val, (i + 1) as f32);
        }
        f.child(&tree, 1, 3, [4.5, 0.0]);
        f.header(&tree, 3, 3, 1, PartitionState::Ready);
        f.child(&tree, 3, 11, [4.5, 0.0]);
        f.header(&tree, 11, 2, 1, PartitionState::Ready);
        f.child_leaf_syn(&tree, 11, 200, "from_level3_b", 100, 4.6);

        let out = f.filtered(&[tree], 16, 4).await.unwrap();
        assert!(candidate_ids(&out).contains(&b"from_level3_b".to_vec()));
        assert_eq!(out.candidates().len(), 4);
        assert_eq!(out.visited_partitions(), 10);
        assert!(!out.partition_budget_exhausted());
    }
}

#[tokio::test]
async fn may_match_refill_waves_batch_body_scans_in_constant_rounds_and_match_warm_cache() {
    // 10% match density across 64-entry leaves (6 matching entries / 64) under
    // min_leaf=64 earns ~501/1024 (~0.49) credit per leaf, so beam=20 needs ~41
    // leaves. Wave 1 visits 20 leaves; Wave 2 must scan the remaining ~21
    // MayMatch leaves in ONE lockstep body batch_scan rather than a geometric
    // tail, and warm vs cold results must be bit-identical.
    let mut f = Fixture::graphless_with_leaf_bounds(64, 512);
    let tree = f.tree(1);
    let leaf_count = 60_u64;
    f.header(&tree, 1, 2, leaf_count as u32, PartitionState::Ready);
    for i in 0..leaf_count {
        let leaf = 2 + i;
        let dist = (i + 1) as f32;
        f.child(&tree, 1, leaf, [dist, 0.0]);
        f.header(&tree, leaf, 1, 64, PartitionState::Ready);
        f.synopsis(&tree, leaf, &[0, 200]);
        for j in 0..64_u32 {
            let val = if j < 6 { 100 } else { 0 };
            f.entry(
                &tree,
                leaf,
                &format!("l{leaf}_e{j}"),
                val,
                [dist, j as f32 * 0.01],
            );
        }
    }

    let pred = f.eq_x(100);
    let cache = PartitionCache::new(16 << 20);
    let (cold, cold_raw) = f
        .query(std::slice::from_ref(&tree), 200, 20)
        .pred(&pred)
        .cache(&cache)
        .run()
        .await;
    let cold = cold.unwrap();
    let (warm, warm_raw) = f
        .query(std::slice::from_ref(&tree), 200, 20)
        .pred(&pred)
        .cache(&cache)
        .run()
        .await;
    let warm = warm.unwrap();

    assert!(
        (36..55).contains(&cold.visited_partitions()),
        "10% density with beam=20 should expand past 20 leaves without scanning all 60, got {}",
        cold.visited_partitions()
    );
    assert!(
        cold_raw.batch_scan_sizes.len() <= 3,
        "MayMatch refill waves must complete in O(1) body batch_scans, got {:?}",
        cold_raw.batch_scan_sizes
    );
    assert!(warm_raw.batch_scan_sizes.is_empty());
    assert_eq!(cold.visited_partitions(), warm.visited_partitions());
    assert_eq!(cold.visited_leaf_entries(), warm.visited_leaf_entries());
    assert_eq!(candidate_ids(&cold), candidate_ids(&warm));
}

#[tokio::test]
async fn receiving_split_single_entry_leaf_does_not_claim_full_leaf_credit() {
    // Under default min_leaf=64, a 1-entry ReceivingSplit target earns only
    // ~279/1024 credit even when its single entry matches. With beam=1,
    // traversal must not stop after the 1-entry split target and must continue
    // to the next matching Ready leaf.
    let mut f = Fixture::graphless_with_leaf_bounds(64, 512);
    let tree = f.tree(1);
    f.header(&tree, 1, 2, 2, PartitionState::Ready);

    // Leaf 2: 1-entry ReceivingSplit target (dist=1.0) with 1 matching entry.
    f.child(&tree, 1, 2, [1.0, 0.0]);
    f.header_transition(
        &tree,
        2,
        1,
        1,
        0,
        PartitionTransition::ReceivingSplit { source: pk(99) },
    );
    f.synopsis(&tree, 2, &[100]);
    f.entry(&tree, 2, "split_hit", 100, [1.0, 0.0]);

    // Leaf 3: full 64-entry Ready leaf (dist=2.0) with all entries matching.
    f.child(&tree, 1, 3, [2.0, 0.0]);
    f.header(&tree, 3, 1, 64, PartitionState::Ready);
    f.synopsis(&tree, 3, &[100]);
    for j in 0..64_u32 {
        f.entry(&tree, 3, &format!("ready_{j}"), 100, [2.0, j as f32 * 0.01]);
    }

    let pred = f.eq_x(100);
    let out = f.query(&[tree], 10, 1).pred(&pred).ok().await;
    let ids = candidate_ids(&out);
    assert!(ids.contains(&b"split_hit".to_vec()));
    assert!(ids.contains(&b"ready_0".to_vec()));
    assert_eq!(out.visited_partitions(), 3);
    assert!(!out.partition_budget_exhausted());
}

#[tokio::test]
async fn fractional_credit_anti_starvation_expands_sibling_branch_under_low_match_density() {
    // Parent 2 (dist=1.0) holds 20 far leaves where each 64-entry leaf has only
    // 1 matching entry (~279/1024 credit, wasting ~745/1024 per leaf). With
    // beam=2 (target_credit=2048), Wave 1 (2 leaves) + Wave 2 (2 leaves, capped
    // at leaf_beam while sibling parent 3 remains unexpanded) waste 2980 >= 2048
    // and trigger anti-starvation on Wave 3 to expand sibling parent 3
    // (dist=20.0) well before draining parent 2's remaining 16 leaves.
    let mut f = Fixture::graphless_with_leaf_bounds(64, 512);
    let tree = f.tree(1);
    f.header(&tree, 1, 3, 2, PartitionState::Ready);

    f.child(&tree, 1, 2, [1.0, 0.0]);
    f.header(&tree, 2, 2, 20, PartitionState::Ready);
    for i in 0..20_u64 {
        let leaf = 10 + i;
        let dist = 1.0 + i as f32;
        f.child(&tree, 2, leaf, [dist, 0.0]);
        f.header(&tree, leaf, 1, 64, PartitionState::Ready);
        f.synopsis(&tree, leaf, &[0, 200]);
        for j in 0..64_u32 {
            let val = if j == 0 { 100 } else { 0 };
            f.entry(&tree, leaf, &format!("p2_l{i}_e{j}"), val, [dist, j as f32]);
        }
    }

    f.child(&tree, 1, 3, [20.0, 0.0]);
    f.header(&tree, 3, 2, 1, PartitionState::Ready);
    // Parent 3's centroid (20.0) is farther than parent 2's remaining leaves
    // (5.0..20.0), so only anti-starvation can expand it; once expanded, its
    // child leaf (2.5) sorts ahead of parent 2's remaining leaves.
    f.child(&tree, 3, 100, [2.5, 0.0]);
    f.header(&tree, 100, 1, 64, PartitionState::Ready);
    f.synopsis(&tree, 100, &[100]);
    for j in 0..64_u32 {
        f.entry(
            &tree,
            100,
            &format!("p3_hit_{j}"),
            100,
            [0.5, j as f32 * 0.001],
        );
    }

    let pred = f.eq_x(100);
    // 1(root) + 1(p2) + 4(p2 leaves) + 1(p3) + 1(p3 leaf) = 8 visits, well
    // below draining parent 2's 20 low-density leaves.
    let out = f.query(&[tree], 10, 2).pred(&pred).ok().await;
    assert!(
        candidate_ids(&out).contains(&b"p3_hit_0".to_vec()),
        "anti-starvation must expand sibling parent 3 when 1-match leaves dominate parent 2"
    );
    assert_eq!(out.visited_partitions(), 8);
    assert!(!out.partition_budget_exhausted());
}

#[tokio::test]
async fn multi_tree_filtered_fanout_under_heterogeneous_selectivities_is_fair_and_cache_invariant()
{
    // Tree A has 100%-matching 64-entry leaves (finishes in Wave 1 at beam=2);
    // Tree B has 1/64-matching leaves (~0.27 credit/leaf) and continues across
    // refill waves without being starved by Tree A or causing Tree A to
    // over-scan past beam=2.
    let mut f = Fixture::graphless_with_leaf_bounds(64, 512);
    let (tree_a, tree_b) = (f.tree(1), f.tree(2));

    f.header(&tree_a, 1, 2, 6, PartitionState::Ready);
    for i in 0..6_u64 {
        let leaf = 2 + i;
        let dist = 1.0 + i as f32;
        f.child(&tree_a, 1, leaf, [dist, 0.0]);
        f.header(&tree_a, leaf, 1, 64, PartitionState::Ready);
        f.synopsis(&tree_a, leaf, &[100]);
        for j in 0..64_u32 {
            f.entry(
                &tree_a,
                leaf,
                &format!("a_l{i}_e{j}"),
                100,
                [dist, j as f32 * 0.01],
            );
        }
    }

    f.header(&tree_b, 1, 2, 10, PartitionState::Ready);
    for i in 0..10_u64 {
        let leaf = 2 + i;
        let dist = 1.0 + i as f32;
        f.child(&tree_b, 1, leaf, [dist, 0.0]);
        f.header(&tree_b, leaf, 1, 64, PartitionState::Ready);
        f.synopsis(&tree_b, leaf, &[0, 200]);
        for j in 0..64_u32 {
            let val = if j == 0 { 100 } else { 0 };
            f.entry(
                &tree_b,
                leaf,
                &format!("b_l{i}_e{j}"),
                val,
                [dist, j as f32 * 0.01],
            );
        }
    }

    let pred = f.eq_x(100);
    let cache = PartitionCache::new(16 << 20);
    let trees = [tree_a, tree_b];
    let (cold, _) = f
        .query(&trees, 64, 2)
        .pred(&pred)
        .rerank_cap(256)
        .cache(&cache)
        .run()
        .await;
    let cold = cold.unwrap();
    let (warm, warm_raw) = f
        .query(&trees, 64, 2)
        .pred(&pred)
        .rerank_cap(256)
        .cache(&cache)
        .run()
        .await;
    let warm = warm.unwrap();

    let ids = candidate_ids(&cold);
    // Tree A stops at beam=2 (leaves 0 and 1 only; leaf 2 never visited).
    assert!(ids.contains(&b"a_l0_e0".to_vec()));
    assert!(ids.contains(&b"a_l1_e0".to_vec()));
    assert!(!ids.contains(&b"a_l2_e0".to_vec()));
    // Tree B expands across refill waves (8 leaves * 279 = 2232 >= 2048):
    // 2 roots + 2 Tree-A leaves + 8 Tree-B leaves = 12 partitions.
    assert!(ids.contains(&b"b_l7_e0".to_vec()));
    assert_eq!(cold.visited_partitions(), 12);
    assert!(!cold.partition_budget_exhausted());
    assert!(warm_raw.batch_scan_sizes.is_empty());
    assert_eq!(cold.visited_partitions(), warm.visited_partitions());
    assert_eq!(cold.visited_leaf_entries(), warm.visited_leaf_entries());
    assert_eq!(ids, candidate_ids(&warm));
}

#[tokio::test]
async fn per_tree_predicates_skip_synopsis_reads_on_match_all_trees() {
    let mut f = Fixture::graphless();
    let (a, b) = (f.tree(1), f.tree(2));
    // Tree A collapses to MatchAll: omit Synopsis so any Synopsis read fails closed.
    f.header(&a, 1, 2, 1, PartitionState::Ready);
    f.child_leaf(&a, 1, 2, "a1", 5, 1.0);
    // Tree B carries a residual filter requiring Synopsis lookup.
    f.header(&b, 1, 2, 1, PartitionState::Ready);
    f.child_leaf_syn(&b, 1, 2, "b1", 100, 2.0);

    let pred = f.eq_x(100);
    let (out, raw) = f
        .query(&[a, b], 16, LEAF_BEAM)
        .per_tree(vec![None, Some(pred)])
        .run()
        .await;
    assert_eq!(
        candidate_ids(&out.expect("MatchAll tree skips Synopsis reads")),
        vec![b"a1".as_slice(), b"b1"]
    );
    assert_eq!(raw.gets, 0);
    // Two root views (Header and LeafCounter each), two edge-proven leaf
    // counters, and only tree B's leaf Synopsis.
    assert_eq!(raw.batch_sizes.iter().sum::<usize>(), 7);
}

#[test]
fn synopsis_none_only_predicate_skips_synopsis_reads_and_scans_64_row_chunks() {
    // Mixed-synopsis schema: FieldId(0) Tree Key, FieldId(1) MinMax, FieldId(2) None.
    let fields = vec![
        FieldSchema::new("k", DataType::I64).expect("tree key"),
        FieldSchema::new("indexed", DataType::I64).expect("indexed"),
        FieldSchema::new("unindexed", DataType::I64)
            .expect("unindexed")
            .nullable()
            .with_synopsis(SynopsisConfig::None),
    ];
    let config = IndexConfig::new(DIMENSION, Metric::L2)
        .unwrap()
        .without_local_graph()
        .with_fields(fields)
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0)])
        .unwrap();
    let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, SEED).unwrap();
    assert!(manifest.has_synopsis());

    let mut f = Fixture::with_manifest(manifest);
    let (t_internal, t_leaf_root) = (f.tree(1), f.tree(2));
    let push_row = |f: &mut Fixture,
                    tree: &TreeKey,
                    part: u64,
                    syn: &mut PartitionSynopsis,
                    rid: Bytes,
                    unindexed: Value,
                    dist: f32| {
        syn.expand(&f.manifest, &[Value::I64(10), unindexed.clone()])
            .unwrap();
        f.push(
            keys::leaf_entry_key(id(1), tree, pk(part), &rid).unwrap(),
            PersistentValue::LeafEntry(LeafEntry::new(
                vec![Value::I64(10), unindexed],
                quantize([dist, 0.0]),
            )),
        );
    };

    // Tree 1: level-2 root -> 70-row leaf crossing the 64-row chunk boundary.
    f.header(&t_internal, 1, 2, 1, PartitionState::Ready);
    f.child(&t_internal, 1, 2, [1.0, 0.0]);
    f.header(&t_internal, 2, 1, 70, PartitionState::Ready);
    let mut leaf_syn = PartitionSynopsis::empty(&f.manifest);
    for row in 0_i64..70 {
        let unindexed = if matches!(row, 0 | 63 | 64 | 69) {
            Value::I64(7)
        } else if row % 5 == 0 {
            Value::Null
        } else {
            Value::I64(100 + row)
        };
        push_row(
            &mut f,
            &t_internal,
            2,
            &mut leaf_syn,
            Bytes::from(format!("r_{row:03}")),
            unindexed,
            1.0 + row as f32 * 0.01,
        );
    }
    f.push(
        keys::synopsis_key(id(1), &t_internal, pk(2)),
        PersistentValue::PartitionSynopsis(leaf_syn),
    );

    // Tree 2: level-1 leaf root with 1 matching row.
    f.header(&t_leaf_root, 1, 1, 1, PartitionState::Ready);
    let mut root_syn = PartitionSynopsis::empty(&f.manifest);
    push_row(
        &mut f,
        &t_leaf_root,
        1,
        &mut root_syn,
        Bytes::from_static(b"root_match"),
        Value::I64(7),
        0.5,
    );
    f.push(
        keys::synopsis_key(id(1), &t_leaf_root, pk(1)),
        PersistentValue::PartitionSynopsis(root_syn),
    );

    let none_only = compile_expr(
        Predicate::Compare {
            field: FieldId(2),
            op: CompareOp::Eq,
            value: Value::I64(7),
        },
        &f.manifest,
    );
    let min_max_impossible = f.eq_x(999);
    assert!(!none_only.uses_synopsis() && min_max_impossible.uses_synopsis());

    let trees = [t_internal.clone(), t_leaf_root.clone()];
    let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
    let rt = current_thread_rt();
    let run_pred = |pred: &CompiledPredicate| {
        let (out, raw) = rt.block_on(
            f.query(&trees, 16, LEAF_BEAM)
                .pred(pred)
                .cache(&cache)
                .record_keys()
                .run(),
        );
        (out.unwrap(), raw)
    };
    let syn_keys = [
        keys::synopsis_key(id(1), &t_internal, pk(2)),
        keys::synopsis_key(id(1), &t_leaf_root, pk(1)),
    ];
    let count_syn_reads = |r: &MockReadTxn| {
        r.get_keys
            .iter()
            .chain(r.batch_keys.iter().flat_map(|b| b.iter()))
            .filter(|key| syn_keys.contains(key))
            .count()
    };

    let ((out, raw), rec) = with_metrics(|| run_pred(&none_only));
    assert_eq!(
        candidate_ids(&out),
        sorted(vec![
            b"root_match".as_slice(),
            b"r_000",
            b"r_063",
            b"r_064",
            b"r_069"
        ])
    );
    assert_eq!(out.visited_leaf_entries(), 71);
    assert_eq!(count_syn_reads(&raw), 0);
    assert_eq!(cache_lookup_counts(&rec, "synopsis"), (0, 0, 0));

    // Contrast: MinMax-referencing predicate DOES read Synopses and prunes both leaves.
    let (pruned, pruned_raw) = run_pred(&min_max_impossible);
    assert!(pruned.candidates().is_empty());
    assert_eq!(pruned.visited_leaf_entries(), 0);
    assert_eq!(count_syn_reads(&pruned_raw), 2);
}

// =========================================================================
// 6. Synopsis cache hit, stale epoch, and cold FDB coalescing
// =========================================================================

#[tokio::test]
async fn synopsis_cache_hit_stale_epoch_and_cold_fdb_coalescing_parity() {
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.header(&tree, 1, 2, 4, PartitionState::Ready);
    // Leaves 2 & 4 are NoMatch (x=10); leaves 3 & 5 match (x=100).
    for (leaf, val, dist) in [(2_u64, 10, 1.0), (3, 100, 2.0), (4, 10, 3.0), (5, 100, 4.0)] {
        f.child_leaf_syn(&tree, 1, leaf, &format!("r{leaf}"), val, dist);
    }
    let pred = f.eq_x(100);
    async fn run_pass(
        f: &Fixture,
        tree: &TreeKey,
        pred: &CompiledPredicate,
        cache: &PartitionCache,
    ) -> (TraversalOutcome, MockReadTxn) {
        let (out, raw) = f
            .one(tree, 16, 4)
            .pred(pred)
            .cache(cache)
            .record_keys()
            .run()
            .await;
        (out.unwrap(), raw)
    }

    let view_keys = |partition: u64| {
        vec![
            keys::header_key(id(1), &tree, pk(partition)),
            keys::leaf_counter_key(id(1), &tree, pk(partition)),
        ]
    };

    // 1. Uncached cold baseline: after the root view batch, each edge-proven
    //    leaf reads (LeafCounter, Synopsis) in one batch.
    let (uncached, uncached_raw) = run_pass(&f, &tree, &pred, &PartitionCache::new(0)).await;
    assert_eq!(candidate_ids(&uncached), vec![b"r3".as_slice(), b"r5"]);
    assert_eq!(uncached.visited_partitions(), 5);
    assert_eq!(uncached.visited_leaf_entries(), 2);
    assert_eq!(uncached_raw.batch_keys.len(), 2);
    assert_eq!(uncached_raw.batch_keys[0], view_keys(1));
    assert_eq!(uncached_raw.batch_keys[1].len(), 8);
    for (idx, leaf) in [2_u64, 3, 4, 5].into_iter().enumerate() {
        let expected = [
            keys::leaf_counter_key(id(1), &tree, pk(leaf)),
            keys::synopsis_key(id(1), &tree, pk(leaf)),
        ];
        assert_eq!(uncached_raw.batch_keys[1][idx * 2..idx * 2 + 2], expected);
    }

    // 2. Cold caching pass installs all 4 synopses (including NoMatch leaves).
    let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
    let (cold, cold_raw) = run_pass(&f, &tree, &pred, &cache).await;
    assert_eq!(candidate_ids(&cold), candidate_ids(&uncached));
    assert_eq!(cold.visited_partitions(), uncached.visited_partitions());
    assert_eq!(cold.visited_leaf_entries(), uncached.visited_leaf_entries());
    assert_eq!(cold_raw.batch_keys[1].len(), 8);

    // 3. Warm pass skips all KV Synopsis reads and body scans.
    let (warm, warm_raw) = run_pass(&f, &tree, &pred, &cache).await;
    assert_eq!(candidate_ids(&warm), candidate_ids(&uncached));
    assert_eq!(warm.visited_partitions(), uncached.visited_partitions());
    assert_eq!(warm.visited_leaf_entries(), uncached.visited_leaf_entries());
    assert_eq!(
        warm_raw.batch_keys,
        vec![
            view_keys(1),
            [2_u64, 3, 4, 5]
                .into_iter()
                .map(|leaf| keys::leaf_counter_key(id(1), &tree, pk(leaf)))
                .collect(),
        ]
    );
    assert_eq!(warm_raw.scans, 0);
    assert!(warm_raw.batch_scan_sizes.is_empty());

    // 4. Stale epoch on leaf 2: bump epoch to 1 and make it match; only leaf 2's Synopsis
    //    follows up via a single point read.
    f.header_only(&tree, 2, 1, 1, 1, PartitionState::Ready);
    f.synopsis(&tree, 2, &[100]);
    f.entry(&tree, 2, "r2", 100, [1.0, 0.0]);
    let (stale, stale_raw) = run_pass(&f, &tree, &pred, &cache).await;
    assert_eq!(candidate_ids(&stale), vec![b"r2".as_slice(), b"r3", b"r5"]);
    assert_eq!(stale_raw.batch_keys.len(), 2);
    assert_eq!(stale_raw.batch_keys[1].len(), 4);
    assert_eq!(
        stale_raw.get_keys,
        vec![keys::synopsis_key(id(1), &tree, pk(2))]
    );

    // 5. Subsequent search hits the refreshed epoch-1 synopsis with zero KV Synopsis reads.
    let (refreshed, refreshed_raw) = run_pass(&f, &tree, &pred, &cache).await;
    assert_eq!(candidate_ids(&refreshed), candidate_ids(&stale));
    assert_eq!(refreshed_raw.batch_keys.len(), 2);
    assert!(refreshed_raw.get_keys.is_empty());
}

#[test]
fn root_batch_batches_stale_level1_synopses_without_double_miss_or_internal_synopsis() {
    let mut f = Fixture::graphless();
    let (t_internal, t_warm, t_stale_a, t_stale_b) = (f.tree(1), f.tree(2), f.tree(3), f.tree(4));

    // Tree 1: level-2 internal root (no Synopsis key on root).
    f.header(&t_internal, 1, 2, 1, PartitionState::Ready);
    f.child_leaf_syn(&t_internal, 1, 2, "int_match", 100, 1.0);

    // Trees 2, 3, 4: level-1 leaf roots.
    for (tree, epoch, name, dist) in [
        (&t_warm, 1_u64, "warm_match", 2.0),
        (&t_stale_a, 2, "stale_a_match", 3.0),
        (&t_stale_b, 2, "stale_b_match", 4.0),
    ] {
        f.header_only(tree, 1, 1, 1, epoch, PartitionState::Ready);
        f.synopsis(tree, 1, &[100]);
        f.entry(tree, 1, name, 100, [dist, 0.0]);
    }

    let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
    f.install_synopses(
        &cache,
        &[
            (&t_warm, 1, 1, &[100]),
            (&t_stale_a, 1, 1, &[10]),
            (&t_stale_b, 1, 1, &[10]),
        ],
    );
    let pred = f.eq_x(100);
    let trees = [t_internal.clone(), t_warm, t_stale_a, t_stale_b];
    let rt = current_thread_rt();
    let ((out, raw), rec) = with_metrics(|| {
        rt.block_on(
            f.query(&trees, 32, LEAF_BEAM)
                .pred(&pred)
                .cache(&cache)
                .record_keys()
                .run(),
        )
    });
    assert_eq!(
        candidate_ids(&out.unwrap()),
        sorted(vec![
            b"int_match".as_slice(),
            b"warm_match",
            b"stale_a_match",
            b"stale_b_match",
        ])
    );
    assert!(raw.get_keys.is_empty());
    let internal_root_syn = keys::synopsis_key(id(1), &t_internal, pk(1));
    assert!(
        !raw.batch_keys
            .iter()
            .flatten()
            .any(|k| *k == internal_root_syn),
        "internal root must never fetch a Synopsis key"
    );
    assert_eq!(
        cache_lookup_counts(&rec, "synopsis"),
        (1, 2, 0),
        "expected exactly 1 hit and 2 stale_misses with zero double-miss"
    );
}

// =========================================================================
// 7. Partition-local HNSW routing, lazy fallback, metrics & cold-wave bounds
// =========================================================================

#[tokio::test]
async fn below_graph_min_nodes_routes_via_exact_scan_without_graph_descriptor() {
    let mut f = Fixture::local_graph();
    let tree = f.tree(1);
    let count = GRAPH_MIN_NODES - 1;
    f.header(&tree, 1, 2, count, PartitionState::Ready);
    for offset in 0..u64::from(count) {
        let leaf = offset + 2;
        f.child_leaf(&tree, 1, leaf, &format!("r{leaf}"), 0, (offset + 1) as f32);
    }
    let out = f.query(&[tree], 10, 2).hnsw(32).ok().await;
    assert_eq!(candidate_ids(&out), vec![b"r2".as_slice(), b"r3"]);
}

#[tokio::test]
async fn lazy_hnsw_filtered_search_and_exact_replacement_fallback() {
    let mut f = Fixture::local_graph();
    let tree = f.tree(1);
    // Leaf 2 (dist=1) has x=10, leaf 3 (dist=10) has x=100, extras (dist=100+) have x=0.
    f.hnsw_leaf_parent(&tree, 1, |offset| {
        let leaf = 2 + offset;
        let (dist, val) = match leaf {
            2 => (1.0, 10),
            3 => (10.0, 100),
            _ => (100.0 + leaf as f32, 0),
        };
        (leaf, dist, val, true, format!("r{leaf}"))
    });
    let trees = [tree];
    let low_sel = f.eq_x(100);
    let high_sel = f.eq_x(10);

    // 1. Both Exact and cold PartitionLocalHnsw retain/replace children to find r3 in 3 visits.
    for mode in GRAPH_ROUTING_MODES {
        let out = f
            .query(&trees, 3, 1)
            .pred(&low_sel)
            .mode(mode)
            .working_bytes(16 << 20)
            .ok()
            .await;
        assert_eq!(candidate_ids(&out), vec![b"r3".as_slice()]);
        assert_eq!(out.visited_partitions(), 3);
        assert!(!out.partition_budget_exhausted());
    }

    // 2. High-selectivity filter (x=10) matches nearest HNSW leaf 2 in 2 visits (0 fallback)
    //    and warms the InternalGraph cache.
    let cache = PartitionCache::new(16 << 20);
    let hit = f
        .query(&trees, 10, 1)
        .pred(&high_sel)
        .hnsw(8)
        .cache(&cache)
        .working_bytes(16 << 20)
        .ok()
        .await;
    assert_eq!(candidate_ids(&hit), vec![b"r2".as_slice()]);
    assert_eq!(hit.visited_partitions(), 2);
    assert!(!hit.partition_budget_exhausted());

    // 3. Selective filter (x=100) misses nearest HNSW leaf 2, triggers lazy Exact fallback
    //    reusing the warm InternalGraph (0 root rescans, only cold leaf 3 scans), and finds r3
    //    without double-charging root or triggering false duplicate Corruption.
    let (fallback, raw) = f
        .query(&trees, 10, 1)
        .pred(&low_sel)
        .hnsw(8)
        .cache(&cache)
        .working_bytes(16 << 20)
        .run()
        .await;
    let fallback = fallback.unwrap();
    assert_eq!(candidate_ids(&fallback), vec![b"r3".as_slice()]);
    assert_eq!(fallback.visited_partitions(), 3);
    assert!(!fallback.partition_budget_exhausted());
    assert_eq!(
        raw.scans, 1,
        "warm InternalGraph avoids rescanning root; only cold leaf 3 scans"
    );
}

#[tokio::test]
async fn lazy_hnsw_multi_parent_drains_queued_leaves_and_falls_back_nearest_first() {
    // 1. High selectivity (7/8 Wave-1 hits): Wave 2 drains remaining queued HNSW leaves with
    //    ZERO premature Exact fallback scans on any level-2 parent.
    let (high, tree) = three_parent_hnsw_fixture([100.0, 200.0, 300.0], |parent_idx, offset| {
        let base = (parent_idx + 1) as f32 * 100.0;
        let val = if parent_idx == 0 && offset == 0 {
            0
        } else {
            100
        };
        (base + offset as f32, val)
    });
    let pred = high.eq_x(100);
    let (high_out, high_raw) = high
        .one(&tree, 64, 8)
        .pred(&pred)
        .hnsw(16)
        .no_cache()
        .working_bytes(32 << 20)
        .record_keys()
        .run()
        .await;
    let high_out = high_out.unwrap();
    assert_eq!(high_out.candidates().len(), 8);
    assert_eq!(high_out.visited_partitions(), 1 + 3 + 9);
    assert!(!high_out.partition_budget_exhausted());
    for parent in [2_u64, 3, 4] {
        assert_eq!(
            high_raw
                .scan_count_with_prefix(keys::child_entry_range(id(1), &tree, pk(parent)).start()),
            1,
            "parent pk={parent} must scan once for HNSW load (zero premature Exact fallback)"
        );
    }

    // 2. Low selectivity triggers incremental nearest-first Exact fallback:
    //    Case (6, 0) falls back ONLY on pk=2; Case (3, 3) falls back on pk=2 then pk=3,
    //    leaving distant pk=4 untouched at 1 scan.
    for (p0_matches, p1_matches, visits, expected_scans) in [
        (6_u64, 0_u64, 128_u32, [2_usize, 1, 1]),
        (3, 3, 256, [2, 2, 1]),
    ] {
        let counts = [p0_matches, p1_matches, 0];
        let parent_dists = [10.0_f32, 50.0, 200.0];
        let (low, tree) = three_parent_hnsw_fixture(parent_dists, |parent_idx, offset| {
            let dist = if offset < 12 {
                parent_dists[parent_idx as usize] + offset as f32
            } else {
                500.0 + (parent_idx * 100 + offset) as f32
            };
            let val = if offset >= 6 && offset < 6 + counts[parent_idx as usize] {
                100
            } else {
                0
            };
            (dist, val)
        });
        let (out, raw) = low
            .one(&tree, visits, 6)
            .pred(&pred)
            .hnsw(8)
            .no_cache()
            .working_bytes(32 << 20)
            .record_keys()
            .run()
            .await;
        let out = out.unwrap();
        assert_eq!(out.candidates().len(), 6);
        assert!(!out.partition_budget_exhausted());
        let scans: Vec<_> = [2_u64, 3, 4]
            .into_iter()
            .map(|p| {
                raw.scan_count_with_prefix(keys::child_entry_range(id(1), &tree, pk(p)).start())
            })
            .collect();
        assert_eq!(scans, expected_scans);
    }
}

#[tokio::test]
async fn lazy_hnsw_three_level_root_fallback_avoids_starvation() {
    let mut f = Fixture::local_graph();
    let tree = f.tree(1);
    f.header(&tree, 1, 3, GRAPH_MIN_NODES, PartitionState::Ready);

    let mut root_children = Vec::with_capacity(GRAPH_MIN_NODES as usize);
    // pk=10 (dist=1.0): 40 non-matching leaves (< GRAPH_MIN_NODES, so only Root has fallback).
    root_children.push((pk(10), ChildEntry::new(vec![1.0, 0.0])));
    f.child(&tree, 1, 10, [1.0, 0.0]);
    f.header(&tree, 10, 2, 40, PartitionState::Ready);
    for i in 0..40_u64 {
        f.child_leaf_syn(
            &tree,
            10,
            100_000 + i,
            &format!("miss{i}"),
            10,
            1.0 + i as f32,
        );
    }
    // pk=11 (centroid 20.0 > next leaf 17.0, so drained_cap promotes it): matching leaf at 10.0.
    root_children.push((pk(11), ChildEntry::new(vec![20.0, 0.0])));
    f.child(&tree, 1, 11, [20.0, 0.0]);
    f.header(&tree, 11, 2, 1, PartitionState::Ready);
    f.child_leaf_syn(&tree, 11, 200_000, "target", 100, 10.0);
    // Distant level-2 siblings to meet GRAPH_MIN_NODES; leaf keys stay above
    // every level-2 Partition Key.
    for extra in 2..u64::from(GRAPH_MIN_NODES) {
        let parent_pk = 10 + extra;
        let dist = 100.0 + extra as f32;
        root_children.push((pk(parent_pk), ChildEntry::new(vec![dist, 0.0])));
        f.child(&tree, 1, parent_pk, [dist, 0.0]);
        f.header(&tree, parent_pk, 2, 1, PartitionState::Ready);
        f.child_leaf_syn(
            &tree,
            parent_pk,
            300_000 + extra,
            &format!("far{extra}"),
            0,
            dist,
        );
    }
    f.persist_local_graph(&tree, 1, 3, &root_children);

    let pred = f.eq_x(100);
    let out = f
        .query(&[tree], 25, 1)
        .pred(&pred)
        .hnsw(1)
        .working_bytes(16 << 20)
        .ok()
        .await;
    assert_eq!(candidate_ids(&out), vec![b"target".as_slice()]);
    assert!(!out.partition_budget_exhausted());
    assert_eq!(
        out.visited_partitions(),
        16,
        "Root fallback must expand pk=11 before draining all 40 leaves under pk=10"
    );
}

#[test]
fn hnsw_internal_cache_lookup_records_single_metric_per_visit() {
    let mut f = Fixture::local_graph();
    let tree = f.tree(1);
    f.header(&tree, 1, 3, 2, PartitionState::Ready);
    for parent_idx in 0..2_u64 {
        let parent = 10 + parent_idx;
        f.child(&tree, 1, parent, [1.0 + parent_idx as f32, 0.0]);
        f.hnsw_leaf_parent(&tree, parent, |i| {
            let leaf = (parent_idx + 1) * 10_000 + i;
            (leaf, 1.0 + i as f32 * 0.5, 1, false, format!("r_{leaf}"))
        });
    }

    let rt = current_thread_rt();
    let trees = [tree];
    let run_pass = |cache: &PartitionCache, visits: u32, beam: u32| -> (u64, u64) {
        let (_, rec) = with_metrics(|| {
            rt.block_on(
                f.query(&trees, visits, beam)
                    .hnsw(8)
                    .cache(cache)
                    .working_bytes(16 << 20)
                    .ok(),
            );
        });
        let (hits, _, misses) = cache_lookup_counts(&rec, "internal");
        (hits, misses)
    };

    // Each parent holds GRAPH_MIN_NODES = 1024 children. Beam 4 routes both
    // parents through their graphs (1024 >= 8 * max(4, 8)); beam 256 routes them
    // Exact through the body path (1024 < 8 * 256). The root has no graph.
    let warm = PartitionCache::new(16 << 20);
    // Cold graph routing: 1 root + 2 graph parents -> 3 misses.
    assert_eq!(run_pass(&warm, 64, 4), (0, 3));
    // Warm graph routing: 1 root + 2 graph parents -> 3 hits.
    assert_eq!(run_pass(&warm, 64, 4), (3, 0));
    // Exact body path reuses the cached graph bodies -> 3 hits.
    assert_eq!(run_pass(&warm, 512, 256), (3, 0));
    // A cold Exact body path loads misses without a second cache probe.
    assert_eq!(run_pass(&PartitionCache::new(16 << 20), 512, 256), (0, 3));
}

#[tokio::test]
async fn hnsw_non_root_internal_headers_batch_and_warm_beam_shortcut() {
    let (f, tree, _) = four_parent_hnsw_fixture(1, false);
    let cache = PartitionCache::new(32 << 20);
    let trees = [tree];

    let (cold, cold_raw) = f
        .query(&trees, 64, 16)
        .hnsw(32)
        .cache(&cache)
        .working_bytes(32 << 20)
        .run()
        .await;
    let cold = cold.unwrap();
    assert_eq!(cold.visited_partitions(), 1 + 4 + 16);
    assert_eq!(
        cold_raw.gets, 0,
        "the root view and all Headers are batch reads"
    );
    assert!(cold_raw.batch_sizes.contains(&4));

    // Warm HNSW search performs 0 scans and matches cold candidates identically.
    let (warm, warm_raw) = f
        .query(&trees, 64, 16)
        .hnsw(32)
        .cache(&cache)
        .working_bytes(32 << 20)
        .run()
        .await;
    assert_eq!(candidate_ids(&warm.unwrap()), candidate_ids(&cold));
    assert_eq!(warm_raw.gets, 0);
    assert_eq!(warm_raw.scans, 0);

    // Warm `beam >= n` reuses warm graphs/leaves and still enforces `routing_working_bytes`.
    let (wide, wide_raw) = f
        .query(&trees, 512, 128)
        .hnsw(32)
        .cache(&cache)
        .working_bytes(32 << 20)
        .run()
        .await;
    assert_eq!(wide.unwrap().visited_partitions(), 1 + 4 + 128);
    assert_eq!(wide_raw.gets, 0);
    assert_eq!(wide_raw.scans, 128 - 16);

    let err = f
        .query(&trees, 512, 128)
        .hnsw(32)
        .cache(&cache)
        .working_bytes(1_024)
        .outcome()
        .await
        .expect_err("tight routing_working_bytes must fail closed on warm beam >= n");
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
}

#[tokio::test]
async fn traversal_tags_leaf_provenance_in_every_leaf_state() {
    let mut f = Fixture::graphless();
    let tree = f.tree(1);
    f.header(&tree, 1, 2, 2, PartitionState::Ready);
    f.child(&tree, 1, 2, [1.0, 0.0]);
    f.header(&tree, 2, 1, 1, PartitionState::Merging);
    f.entry(&tree, 2, "m1", 1, [1.0, 0.0]);
    f.child_leaf(&tree, 1, 3, "m2", 1, 2.0);

    let out = f.query(&[tree], 16, LEAF_BEAM).ok().await;
    let selected = out.into_candidates().select().unwrap().0;
    assert_eq!(selected.len(), 2);
    let m1 = selected
        .iter()
        .find(|c| c.record_id().as_ref() == b"m1")
        .unwrap();
    let m2 = selected
        .iter()
        .find(|c| c.record_id().as_ref() == b"m2")
        .unwrap();
    // Every membership change advances the leaf epoch, so a `Merging` leaf's
    // records share the epoch-validated record cache like a `Ready` leaf's.
    assert_eq!(
        m1.leaf_ref(),
        LeafRef {
            tree: 0,
            partition: pk(2),
            epoch: 0,
        }
    );
    assert_eq!(
        m2.leaf_ref(),
        LeafRef {
            tree: 0,
            partition: pk(3),
            epoch: 0,
        }
    );
}

#[test]
fn multi_parent_cold_graph_wave_batches_descriptors_scans_and_respects_bounds() {
    let (f, tree, parent_children) = four_parent_hnsw_fixture(1, false);
    let trees = [tree.clone()];
    let rt = current_thread_rt();
    let run_wave = |items: &[(Vec<u8>, Vec<u8>)], cache: &PartitionCache, working_bytes: usize| {
        rt.block_on(
            f.query_items(items, &trees, 64, 16)
                .hnsw(32)
                .cache(cache)
                .working_bytes(working_bytes)
                .run(),
        )
    };

    // 1. Mixed cold wave: pk=2 pre-cached as `Internal` projections + 3 full misses.
    let mixed_cache = PartitionCache::new(32 << 20);
    mixed_cache.install(
        CacheKey::new(id(1), tree.clone(), pk(2), PartitionKind::Internal),
        Arc::new(CachedBody::from_internal_body(
            1,
            2,
            InternalBody::try_from_child_entries(&parent_children[0], DIMENSION, &|| Ok(()))
                .unwrap(),
        )),
    );
    let ((mixed_res, mixed_raw), rec) = with_metrics(|| run_wave(&f.items, &mixed_cache, 32 << 20));
    let mixed_out = mixed_res.expect("mixed cold graph batch succeeds");
    let expected_ids = candidate_ids(&mixed_out);
    assert_eq!(mixed_raw.gets, 0);
    assert!(mixed_raw.batch_scan_sizes.iter().any(|&legs| legs >= 7));
    let (hits, _, misses) = cache_lookup_counts(&rec, "internal");
    assert_eq!((hits, misses), (1, 4));

    // 2. Minimum `routing_working_bytes` falls back cleanly while preserving exact results.
    let lo = rt.block_on(min_working_bytes(|mid| {
        f.query(&trees, 64, 16)
            .hnsw(32)
            .no_cache()
            .working_bytes(mid)
            .outcome()
    }));
    let (tight_res, tight_raw) = run_wave(&f.items, &PartitionCache::new(32 << 20), lo);
    assert_eq!(candidate_ids(&tight_res.unwrap()), expected_ids);
    assert_eq!(tight_raw.gets, 0);
    assert_eq!(
        run_wave(&f.items, &PartitionCache::new(32 << 20), lo - 1)
            .0
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );

    // 3. Fail-closed Corruption (missing descriptor or tampered chunk) publishes 0 graphs.
    for tamper_chunk in [false, true] {
        let mut bad_items = f.items.clone();
        if tamper_chunk {
            let chunk_key = keys::graph_chunk_key(id(1), &tree, pk(4), 0);
            *bad_items
                .iter_mut()
                .find(|(k, _)| *k == chunk_key)
                .unwrap()
                .1
                .last_mut()
                .unwrap() ^= 1;
        } else {
            let desc_key = keys::graph_descriptor_key(id(1), &tree, pk(4));
            bad_items.retain(|(k, _)| *k != desc_key);
        }
        let corrupt_cache = PartitionCache::new(32 << 20);
        assert_corruption(run_wave(&bad_items, &corrupt_cache, 32 << 20).0);
        for parent_pk in 2..=5_u64 {
            let key = CacheKey::new(id(1), tree.clone(), pk(parent_pk), PartitionKind::Internal);
            assert!(
                corrupt_cache
                    .lookup_batch(1, |_| (key.as_ref(), 0))
                    .pop()
                    .flatten()
                    .is_none()
            );
        }
    }
}

#[tokio::test]
async fn multi_parent_cold_graph_wave_never_spurious_limits_under_pending_vec_growth() {
    // Scenario A: 4 trees with level-2 HNSW roots (`leaf_beam = 1`, filtered).
    let mut multi = Fixture::local_graph();
    let multi_trees: Vec<_> = (0..4_i64)
        .map(|tree_idx| {
            let tree = multi.tree(tree_idx + 1);
            multi.hnsw_leaf_parent(&tree, 1, |offset| {
                let leaf = 10 + offset;
                let dist = (tree_idx + 1) as f32 * 10.0 + offset as f32;
                (leaf, dist, 100, true, format!("t{tree_idx}_l{leaf}"))
            });
            tree
        })
        .collect();

    // Scenario B: 1 tree, 4 level-2 HNSW parents (`leaf_beam = 10`, filtered).
    let (single, single_tree, _) = four_parent_hnsw_fixture(100, true);
    let single_trees = [single_tree];
    let pred = multi.eq_x(100);

    for (label, fixture, trees, leaf_beam) in [
        (
            "multi_tree_min_cap_4",
            &multi,
            multi_trees.as_slice(),
            1_u32,
        ),
        (
            "single_tree_bucket_doubling",
            &single,
            single_trees.as_slice(),
            10_u32,
        ),
    ] {
        let run_wave = |working_bytes| {
            fixture
                .query(trees, 128, leaf_beam)
                .pred(&pred)
                .hnsw(16)
                .no_cache()
                .working_bytes(working_bytes)
                .run()
        };
        let baseline = run_wave(32 << 20).await.0.unwrap();
        let baseline_ids = candidate_ids(&baseline);
        let lo = min_working_bytes(|mid| async move { run_wave(mid).await.0 }).await;
        let mut saw_batched_scan = false;
        for delta in (0..=40_960_usize).step_by(128) {
            let (res, raw) = run_wave(lo + delta).await;
            let out = res.unwrap_or_else(|err| {
                panic!(
                    "{label}: spurious {err:?} at working_bytes={} (min={lo}, +{delta})",
                    lo + delta
                )
            });
            assert_eq!(candidate_ids(&out), baseline_ids);
            saw_batched_scan |= raw.batch_scan_sizes.iter().any(|&legs| legs >= 4);
        }
        assert!(
            saw_batched_scan,
            "{label}: sweep must cross into multi-parent batched cold scans"
        );
    }
}

#[tokio::test]
async fn three_level_fanout_aware_beam_and_small_effective_leaves_refill() {
    let build_fixture = |max_internal: u32, matching_from: u64| {
        let mut f = Fixture::graphless_with_max_internal(max_internal);
        let tree = f.tree(1);
        f.header(&tree, 1, 3, 40, PartitionState::Ready);
        for i in 1..=40_u64 {
            let parent = 10 + i;
            let leaf = 1_000 + i;
            f.child(&tree, 1, parent, [i as f32, 0.0]);
            f.header(&tree, parent, 2, 1, PartitionState::Ready);
            let val = if i >= matching_from { 100 } else { 0 };
            f.child_leaf_may(&tree, parent, leaf, &format!("r{i}"), val, i as f32);
        }
        (f, tree)
    };

    // 1. Unfiltered 3-level traversal scales L2 fan-out with `max_internal`:
    //    leaf_beam = 64 -> narrow (64) visits 32 L2s (1 + 32 + 32 = 65);
    //    default wide (16,384) visits 9 L2s (1 + 9 + 9 = 19).
    let (narrow, narrow_tree) = build_fixture(64, 1);
    let narrow_out = narrow
        .query(&[narrow_tree], 1_024, 64)
        .run()
        .await
        .0
        .unwrap();
    assert_eq!(narrow_out.visited_partitions(), 1 + 32 + 32);

    let (wide, wide_tree) = build_fixture(16_384, 1);
    let wide_out = wide.query(&[wide_tree], 1_024, 64).run().await.0.unwrap();
    assert_eq!(wide_out.visited_partitions(), 1 + 9 + 9);

    // 2. Filtered `EffectiveLeaves` on wide 3-level tree: Wave 1 expands 9 L2
    //    parents; when their 9 leaves miss, the L2 refill promotes a 2-parent
    //    wave (not another full L2 beam), finding r10 & r11 and stopping at budget.
    let (filtered, ftree) = build_fixture(16_384, 10);
    let pred = filtered.eq_x(100);
    // Budget 1 + 9 L2 + 9 leaves + 2 refill L2 + 2 refill leaves = 23 visits.
    let (res, raw) = filtered
        .query(&[ftree], 23, 64)
        .pred(&pred)
        .no_cache()
        .run()
        .await;
    let out = res.unwrap();
    assert_eq!(candidate_ids(&out), sorted(vec![b"r10", b"r11"]));
    assert_eq!(out.visited_partitions(), 23);
    // Metadata batch key counts: root (2) -> Wave-1 L2s (9) -> Wave-1 leaves
    // (9 * 2 = 18) -> refill L2s (2) -> refill leaves (2 * 2 = 4).
    assert_eq!(raw.batch_sizes, vec![2, 9, 18, 2, 4]);
}
