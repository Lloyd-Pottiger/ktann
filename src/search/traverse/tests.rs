//! Traversal contracts spanning scheduling, snapshot reads, batching, caching,
//! filtered `EffectiveLeaves`, and fail-closed corruption.

use std::borrow::Cow;

use bytes::Bytes;

use crate::api::{
    CompareOp, DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric,
    Predicate, Result, SearchBudgets, TreeId, Value,
};
use crate::search::cache::{MIN_LEG_PAGE_BYTES, PartitionCache, max_round_legs, take_wave_peaks};
use crate::search::candidates::LeafRef;
use crate::search::numeric::VectorKernel;
use crate::search::plan::TreePredicates;
use crate::search::predicate::{CompiledFilter, CompiledPredicate};
use crate::search::rabitq::{CentroidQuery, LeafCenter, ValidatedRaBitQ};
use crate::storage::ReadLogicalTxn;
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{self, TreeKey};
use crate::storage::test_support::{MockReadTxn, id, pk, tid};
use crate::storage::values::{
    ChildEntry, IndexLifecycle, IndexManifest, LeafCenterValue, LeafEntry, PartitionCentroid,
    PartitionHeader, PartitionState, PartitionTransition, PersistentValue, StoredHeader,
    TreeManifest, TreeReverse, ValueCodec,
};

use super::{
    BODY_PREFETCH_BATCH, CoopBudget, PARTITION_METADATA_BATCH, RaBitQQuery, Traversal,
    TraversalOutcome, TraversalRequest, VisitContext,
};

const DIMENSION: usize = 2;
/// Leaf beam for traversal fixtures, independent of the runtime default.
const LEAF_BEAM: u32 = 192;
const SEED: [u8; 32] = [9; 32];
/// The test query: at the L2 origin a stored vector's distance is its squared
/// norm, so well-separated norms give a known deterministic candidate set.
const QUERY: [f32; DIMENSION] = [0.0, 0.0];
const DEFAULT_CACHE_BYTES: u64 = 1 << 20;
const DEFAULT_WORKING_BYTES: usize = 256 << 20;

fn manifest_with_leaf_bounds(min_leaf: u32, max_leaf: u32) -> IndexManifest {
    let fields = vec![
        FieldSchema::new("k", DataType::I64).expect("valid field"),
        FieldSchema::new("x", DataType::I64).expect("valid field"),
    ];
    let config = IndexConfig::new(DIMENSION, Metric::L2)
        .expect("valid config")
        .with_leaf_partition_entries(min_leaf, max_leaf)
        .expect("valid leaf bounds")
        .with_fields(fields)
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields");
    IndexManifest::new(IndexLifecycle::Active, id(1), config, SEED).expect("valid manifest")
}

fn default_manifest() -> IndexManifest {
    // Fixture leaf helpers populate 1-entry leaves; set min_leaf = 1 so full
    // synthetic leaves earn 1.0 credit, while dedicated fractional-credit tests
    // use `manifest_with_leaf_bounds(64, 512)`.
    manifest_with_leaf_bounds(1, 2)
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

    fn new() -> Self {
        Self::with_manifest(default_manifest())
    }

    fn with_max_internal(max_internal: u32) -> Self {
        let base = default_manifest();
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

    fn with_leaf_bounds(min_leaf: u32, max_leaf: u32) -> Self {
        Self::with_manifest(manifest_with_leaf_bounds(min_leaf, max_leaf))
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

    /// Installs a Tree Manifest + TreeReverse with a deterministic TreeId and returns its TreeId.
    fn tree(&mut self, value: i64) -> TreeId {
        let key = tree_key(value);
        let tree_id = tid(u64::try_from(value + 1).expect("test tree value >= 0"));
        self.push(
            keys::tree_manifest_key(self.index(), &key),
            PersistentValue::TreeManifest(TreeManifest::new(tree_id, pk(1))),
        );
        self.push(
            keys::tree_reverse_key(self.index(), tree_id),
            PersistentValue::TreeReverse(TreeReverse::new(key)),
        );
        tree_id
    }

    /// Writes one partition's complete view with an explicit transition: its
    /// Header and, for a leaf, its Leaf Counter.
    fn header_transition(
        &mut self,
        tree: &TreeId,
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
            keys::header_key(self.index(), *tree, pk(partition)),
            PersistentValue::PartitionHeader(stored),
        );
        if let Some(counter) = counter {
            self.upsert(
                keys::leaf_counter_key(self.index(), *tree, pk(partition)),
                PersistentValue::LeafCounter(counter),
            );
            let dimension = self.manifest.config().dimension();
            self.upsert(
                keys::leaf_center_key(self.index(), *tree, pk(partition)),
                PersistentValue::LeafCenter(LeafCenterValue::new(
                    LeafCenter::origin(dimension).expect("origin center"),
                )),
            );
        }
    }

    /// Writes one partition's complete view in `state`.
    fn header_only(
        &mut self,
        tree: &TreeId,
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
        tree: &TreeId,
        partition: u64,
        level: u32,
        count: u32,
        state: PartitionState,
    ) {
        self.header_only(tree, partition, level, count, 0, state);
    }

    fn entry(
        &mut self,
        tree: &TreeId,
        partition: u64,
        record_id: &str,
        x: i64,
        vector: [f32; DIMENSION],
    ) {
        let record_id = Bytes::copy_from_slice(record_id.as_bytes());
        let entry = LeafEntry::new(vec![Value::I64(x)], quantize(vector));
        self.upsert(
            keys::leaf_entry_key(self.index(), *tree, pk(partition), &record_id)
                .expect("leaf entry key"),
            PersistentValue::LeafEntry(entry),
        );
    }

    fn child(&mut self, tree: &TreeId, parent: u64, child: u64, centroid: [f32; DIMENSION]) {
        self.push(
            keys::child_entry_key(self.index(), *tree, pk(parent), pk(child)),
            PersistentValue::ChildEntry(ChildEntry::new(centroid)),
        );
        // Keep synthetic internal Header's homomorphic `child_digest` consistent
        // with every inserted ChildEntry.
        let hkey = keys::header_key(self.index(), *tree, pk(parent));
        if let Some((_, raw_val)) = self.items.iter().find(|(k, _)| *k == hkey) {
            let codec = ValueCodec::for_index(&self.manifest);
            let lkey = crate::storage::keys::LogicalKey::Header {
                index: self.index(),
                tree_id: *tree,
                partition: pk(parent),
            };
            if let Ok(PersistentValue::PartitionHeader(StoredHeader::Internal(header))) =
                codec.decode(&lkey, Bytes::copy_from_slice(raw_val))
            {
                let digest = (MultisetDigest::from_be_bytes(header.child_digest())
                    + crate::storage::values::child_entry_digest(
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

    /// Creates a `Ready` single-entry leaf linked to `parent`.
    fn child_leaf(&mut self, tree: &TreeId, parent: u64, leaf: u64, rid: &str, x: i64, dist: f32) {
        self.child(tree, parent, leaf, [dist, 0.0]);
        self.header(tree, leaf, 1, 1, PartitionState::Ready);
        self.entry(tree, leaf, rid, x, [dist, 0.0]);
    }

    fn raw_entry(&mut self, tree: &TreeId, partition: u64, record_id: &str, value: Vec<u8>) {
        let record_id = Bytes::copy_from_slice(record_id.as_bytes());
        self.items.push((
            keys::leaf_entry_key(self.index(), *tree, pk(partition), &record_id)
                .expect("leaf entry key"),
            value,
        ));
    }

    fn raw_child(&mut self, tree: &TreeId, parent: u64, child: u64, value: Vec<u8>) {
        self.items.push((
            keys::child_entry_key(self.index(), *tree, pk(parent), pk(child)),
            value,
        ));
    }

    fn one<'a>(&'a self, tree: &'a TreeId, visits: u32, beam: u32) -> Query<'a> {
        self.query(std::slice::from_ref(tree), visits, beam)
    }

    fn query<'a>(&'a self, trees: &'a [TreeId], visits: u32, beam: u32) -> Query<'a> {
        self.query_items(&self.items, trees, visits, beam)
    }

    fn query_items<'a>(
        &'a self,
        items: &'a [(Vec<u8>, Vec<u8>)],
        trees: &'a [TreeId],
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
            rerank_capacity: None,
            prefetched_root: None,
            cache: None,
            cache_bytes: DEFAULT_CACHE_BYTES,
            working_bytes: DEFAULT_WORKING_BYTES,
        }
    }

    /// Runs an `EffectiveLeaves` search for `x = 100` with 8 MiB working bytes.
    async fn filtered(&self, trees: &[TreeId], visits: u32, beam: u32) -> Result<TraversalOutcome> {
        let pred = self.eq_x(100);
        self.query(trees, visits, beam)
            .pred(&pred)
            .working_bytes(8 << 20)
            .outcome()
            .await
    }

    async fn assert_corrupt(&self, trees: &[TreeId]) {
        assert_corruption(self.query(trees, 16, LEAF_BEAM).outcome().await);
    }
}

/// Fluent traversal request builder over a [`Fixture`].
struct Query<'a> {
    manifest: &'a IndexManifest,
    kernel: &'a VectorKernel,
    items: &'a [(Vec<u8>, Vec<u8>)],
    trees: &'a [TreeId],
    predicates: TreePredicates<'a>,
    visits: u32,
    beam: u32,
    rerank_capacity: Option<usize>,
    prefetched_root: Option<PartitionHeader>,
    cache: Option<&'a PartitionCache>,
    cache_bytes: u64,
    working_bytes: usize,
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

    async fn run(self) -> (Result<TraversalOutcome>, MockReadTxn) {
        let owned_cache;
        let cache = match self.cache {
            Some(cache) => cache,
            None => {
                owned_cache = PartitionCache::new(self.cache_bytes);
                &owned_cache
            }
        };
        let mock = MockReadTxn::new(self.items.to_vec());
        let mut txn = ReadLogicalTxn::for_index(mock, self.manifest);
        let mut coop = CoopBudget::new();
        let roots = vec![pk(1); self.trees.len()];
        let req = TraversalRequest {
            routing: &QUERY,
            trees: self.trees,
            roots: &roots,
            predicates: &self.predicates,
            prefetched_root_header: self.prefetched_root,
            budgets: budgets(self.visits),
            rerank_capacity: self.rerank_capacity.unwrap_or(64),
            leaf_beam: self.beam,
        };
        let outcome = super::traverse(
            &mut txn,
            cache,
            self.kernel.metric_kernel(),
            req,
            self.working_bytes,
            &|| Ok(()),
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

// =========================================================================
// 1. Mixed-depth routing, budgets, and working-memory admission
// =========================================================================

#[tokio::test]
async fn mixed_depth_traversal_preserves_routing_budgets_and_admission() {
    let mut f = Fixture::new();
    let a = f.tree(0);
    let b = f.tree(1);
    f.header(&a, 1, 2, 1, PartitionState::Ready);
    f.child_leaf(&a, 1, 2, "a", 0, 0.0);
    f.header(&b, 1, 3, 1, PartitionState::Ready);
    f.child(&b, 1, 2, [10.0, 0.0]);
    f.header(&b, 2, 2, 1, PartitionState::Ready);
    f.child_leaf(&b, 2, 3, "b", 0, 1.0);
    let trees = [a, b];

    // Levels descend top-down across trees, so tree B's level-2 parent is
    // expanded before the forest-wide level-1 beam picks among both trees'
    // leaves (`a` at 0.0 beats `b` at 1.0 for `leaf_beam = 1`).
    for warm in [false, true] {
        for (budget, beam, visited, exhausted, expected_ids) in [
            (3, 1, 3, true, vec![]),
            (4, 1, 4, false, vec![b"a".as_slice()]),
            (5, 1, 4, false, vec![b"a".as_slice()]),
            (4, 2, 4, true, vec![b"a".as_slice()]),
            (5, 2, 5, false, vec![b"a".as_slice(), b"b".as_slice()]),
        ] {
            let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
            if warm {
                f.query(&trees[1..], 10, 1)
                    .cache(&cache)
                    .working_bytes(16 << 20)
                    .ok()
                    .await;
            }
            let out = f
                .query(&trees, budget, beam)
                .cache(&cache)
                .working_bytes(16 << 20)
                .ok()
                .await;
            assert_eq!(out.visited_partitions(), visited);
            assert_eq!(out.partition_budget_exhausted, exhausted);
            assert_eq!(out.visited_leaf_entries(), expected_ids.len() as u64);
            assert_eq!(candidate_ids(&out), expected_ids);
        }
    }

    // Working-resource admission at a mixed root frontier (tree A root leaf
    // before tree B root internal): leaf visits before the internal partition
    // trips `routing_working_bytes = 1`.
    let mut mixed = Fixture::new();
    let ma = mixed.tree(0);
    let mb = mixed.tree(1);
    mixed.header(&ma, 1, 1, 1, PartitionState::Ready);
    mixed.entry(&ma, 1, "a", 0, [0.0, 0.0]);
    mixed.header(&mb, 1, 2, 2, PartitionState::Ready);
    mixed.child_leaf(&mb, 1, 2, "b", 0, 1.0);
    mixed.child_leaf(&mb, 1, 3, "c", 0, 2.0);
    let mixed_trees = [ma, mb];
    let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
    let mut state = Traversal::seed(
        &mixed_trees,
        &[pk(1), pk(1)],
        4_096,
        None,
        super::super::candidates::GlobalCandidatePool::new(10, 8).unwrap(),
        None,
    )
    .unwrap();
    let roots = vec![pk(1); mixed_trees.len()];
    let req = TraversalRequest {
        routing: &QUERY,
        trees: &mixed_trees,
        roots: &roots,
        predicates: &TreePredicates::None,
        prefetched_root_header: None,
        budgets: budgets(10),
        rerank_capacity: 64,
        leaf_beam: 128,
    };
    let query = RaBitQQuery::new(&QUERY, Metric::L2).unwrap();
    let routing_query = CentroidQuery::new(&QUERY).unwrap();
    let check = || Ok(());
    let ctx = VisitContext {
        input_bytes: 0,
        working_byte_limit: 1,
        check: &check,
        manifest: &mixed.manifest,
        cache: &cache,
        kernel: mixed.kernel.metric_kernel(),
        query: &query,
        routing_query: &routing_query,
        request: req,
    };
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(mixed.items.clone()), &mixed.manifest);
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

// =========================================================================
// 2. Metadata batching, caching, KV call shapes, and root batching
// =========================================================================

#[tokio::test]
async fn traversal_reads_each_header_once_across_cache_modes() {
    let mut f = Fixture::new();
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
    let pred_holder = Fixture::new().eq_x(1);
    for (level, pred) in [(2, None), (1, None), (1, Some(&pred_holder))] {
        let mut f = Fixture::with_max_internal(64);
        let tree = f.tree(1);
        f.header(&tree, 1, level + 1, children, PartitionState::Ready);
        for partition in 2..u64::from(children) + 2 {
            f.child(&tree, 1, partition, [partition as f32, 0.0]);
            f.header(&tree, partition, level, 0, PartitionState::Ready);
        }
        let trees = [tree];
        for capacity in [0, DEFAULT_CACHE_BYTES] {
            let cache = PartitionCache::new(capacity);
            for _pass in 0..2 {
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
                // Each child reads exactly one view key (an internal `Header`
                // or a leaf `LeafCounter`), filtered or unfiltered.
                assert_eq!(raw.batch_sizes.iter().sum::<usize>(), 2 + children as usize);
                assert!(
                    raw.batch_sizes
                        .iter()
                        .all(|&s| s <= PARTITION_METADATA_BATCH)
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
async fn metadata_batch_respects_partition_budget_for_headers() {
    // Unfunded missing Header (levels 1 and 2) is never read until funded.
    for level in [1, 2] {
        let mut f = Fixture::new();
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
}

#[tokio::test]
async fn prefetched_root_header_and_empty_internal_skip_redundant_kv_reads() {
    // Empty internal root skips its body scan.
    let mut empty = Fixture::new();
    let empty_tree = empty.tree(1);
    empty.header(&empty_tree, 1, 2, 0, PartitionState::Ready);
    let (out, raw) = empty.query(&[empty_tree], 8, LEAF_BEAM).run().await;
    let out = out.expect("empty internal root succeeds");
    assert_eq!(out.visited_partitions(), 1);
    assert!(out.candidates().is_empty());
    assert_eq!(raw.scans, 0);

    // Prefetched root Header avoids reading the root Header from KV (omitted from KV to prove it).
    let mut f = Fixture::new();
    let tree = f.tree(1);
    let root_digest = [(pk(2), [1.0_f32, 0.0]), (pk(3), [2.0_f32, 0.0])]
        .into_iter()
        .fold(MultisetDigest::ZERO, |digest, (child, centroid)| {
            digest
                + crate::storage::values::child_entry_digest(
                    child,
                    &PartitionCentroid::new(&centroid).unwrap(),
                )
        })
        .to_be_bytes();
    let root_header =
        PartitionHeader::new_internal(2, 2, 0, None, PartitionTransition::Ready, root_digest)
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
    let mut ready = Fixture::new();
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

    // 2. Funded root batching respects exact remaining budget without touching
    //    unfunded corrupt trailing trees.
    let mut partial = Fixture::new();
    let (a, b, c) = (partial.tree(1), partial.tree(2), partial.tree(3));
    partial.header(&a, 1, 1, 1, PartitionState::Ready);
    partial.entry(&a, 1, "a1", 100, [1.0, 0.0]);
    partial.header(&b, 1, 1, 1, PartitionState::Ready);
    partial.entry(&b, 1, "b1", 100, [2.0, 0.0]);
    let (out, raw) = partial.query(&[a, b, c], 2, LEAF_BEAM).run().await;
    let out = out.expect("funded roots never read unfunded corrupt tree C");
    assert_eq!(out.visited_partitions(), 2);
    assert!(out.partition_budget_exhausted());
    assert_eq!(candidate_ids(&out), vec![b"a1".as_slice(), b"b1"]);
    assert_eq!(raw.gets, 0);
    assert_eq!(raw.batch_sizes, vec![4]);
}

#[tokio::test]
async fn receiving_split_leaves_batch_counters_and_filter_exactly() {
    // 1. Beam batching: mixed ReceivingSplit, Ready, and non-root DrainingSplit
    //    leaves read only their LeafCounter in one batch, filtered or unfiltered.
    let mut beam = Fixture::new();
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
        beam.entry(&tree, leaf, &format!("r{leaf}"), 100, [dist, 0.0]);
    }
    let pred = beam.eq_x(100);
    let trees = [tree];
    // The root view batch precedes the leaf wave's LeafCounter batch: a leaf's
    // transition never affects its visit, and filtered queries read zero extra
    // metadata keys.
    for opt_p in [None, Some(&pred)] {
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
        assert_eq!(raw.batch_sizes, vec![2, 4]);
    }

    // 2. ReceivingSplit leaves evaluate exact predicates and cache their bodies
    //    identically to Ready leaves.
    let mut filtered = Fixture::new();
    let tree = filtered.tree(1);
    filtered.header(&tree, 1, 2, 2, PartitionState::Ready);
    for (leaf, rid, x, dist) in [(2_u64, "match", 100, 1.0), (3, "miss", 10, 2.0)] {
        filtered.child(&tree, 1, leaf, [dist, 0.0]);
        filtered.header_transition(
            &tree,
            leaf,
            1,
            1,
            0,
            PartitionTransition::ReceivingSplit { source: pk(5) },
        );
        filtered.entry(&tree, leaf, rid, x, [dist, 0.0]);
    }
    let pred = filtered.eq_x(100);
    let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
    let (out, _) = filtered
        .one(&tree, 16, LEAF_BEAM)
        .pred(&pred)
        .cache(&cache)
        .run()
        .await;
    assert_eq!(
        candidate_ids(&out.expect("ReceivingSplit search succeeds")),
        vec![b"match".as_slice()]
    );
}

// =========================================================================
// 3. Fairness, ordering, beam selection, and candidate cap
// =========================================================================

#[tokio::test]
async fn trees_advance_fairly_under_one_shared_budget() {
    let mut f = Fixture::new();
    let first = f.tree(1);
    f.header(&first, 1, 1, 2, PartitionState::Ready);
    f.entry(&first, 1, "a4", 0, [2.0, 0.0]);
    f.entry(&first, 1, "a16", 0, [4.0, 0.0]);
    let second = f.tree(2);
    f.header(&second, 1, 1, 2, PartitionState::Ready);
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
    let mut f = Fixture::new();
    let tree = f.tree(1);
    f.header(&tree, 1, 2, 2, PartitionState::Ready);
    for (leaf, rid, vector) in [(2, "p2", [1.0, 0.0]), (3, "p3", [2.0, 0.0])] {
        f.child(&tree, 1, leaf, [1.0, 0.0]);
        f.header(&tree, leaf, 1, 1, PartitionState::Ready);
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
    let mut f = Fixture::new();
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
    let mut f = Fixture::new();
    let tree = f.tree(1);
    f.header(&tree, 1, 1, 3, PartitionState::Ready);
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
async fn corrupt_topology_headers_states_and_entries_fail_closed() {
    // Missing/inconsistent partition headers.
    for (case, root_level, child_level) in [
        ("missing root Header", None, None),
        ("missing child Header", Some(2), None),
        ("child level mismatch", Some(2), Some(2)),
    ] {
        let mut f = Fixture::new();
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
        let mut f = Fixture::new();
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
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.header(&tree, 1, 1, 0, state);
        f.assert_corrupt(&[tree]).await;
    }
    // Root with non-zero parent_hint or non-root with zero parent_hint fails closed.
    {
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.upsert(
            keys::header_key(f.index(), tree, pk(1)),
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(1, 0, 0, Some(pk(2)), PartitionTransition::Ready).unwrap(),
            )),
        );
        f.assert_corrupt(&[tree]).await;
    }
    {
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.header(&tree, 1, 2, 1, PartitionState::Ready);
        f.child(&tree, 1, 2, [0.0, 0.0]);
        f.upsert(
            keys::header_key(f.index(), tree, pk(2)),
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).unwrap(),
            )),
        );
        f.assert_corrupt(&[tree]).await;
    }

    // Truncated Leaf Entry (unfiltered and filtered) and truncated Child Entry.
    {
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.header(&tree, 1, 1, 1, PartitionState::Ready);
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

        let mut cf = Fixture::new();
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
    let mut f = Fixture::new();
    let first = f.tree(1);
    f.header(&first, 1, 1, 1, PartitionState::Ready);
    f.entry(&first, 1, "dup", 0, [1.0, 0.0]);
    let second = f.tree(2);
    f.header(&second, 1, 1, 1, PartitionState::Ready);
    f.entry(&second, 1, "dup", 0, [2.0, 0.0]);

    let out = f.query(&[first, second], 16, LEAF_BEAM).ok().await;
    assert_eq!(
        out.into_candidates().select().err().map(|e| e.kind()),
        Some(ErrorKind::Corruption)
    );
}

#[tokio::test]
async fn unselected_duplicate_sibling_is_deferred_to_verify_while_selected_fails_closed() {
    let mut f = Fixture::new();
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
// 5. Filtered EffectiveLeaves, per-tree predicates & 64-row chunk masks
// =========================================================================

#[tokio::test]
async fn filtered_forest_shares_one_effective_leaf_target() {
    // Tree A's nearest leaf matches; tree B's leaves sit under two level-2
    // parents. One forest-wide `leaf_beam = 1` target stops after A's match
    // instead of also chasing B's own effective leaf.
    let mut f = Fixture::new();
    let (a, b) = (f.tree(1), f.tree(2));
    f.header(&a, 1, 2, 2, PartitionState::Ready);
    for leaf in [2_u64, 3] {
        f.child_leaf(&a, 1, leaf, &format!("a{leaf}"), 100, leaf as f32);
    }
    f.header(&b, 1, 3, 2, PartitionState::Ready);
    for (parent, leaf) in [(2_u64, 4_u64), (3, 5)] {
        f.child(&b, 1, parent, [parent as f32, 0.0]);
        f.header(&b, parent, 2, 1, PartitionState::Ready);
        f.child_leaf(&b, parent, leaf, &format!("b{leaf}"), 100, leaf as f32);
    }
    let trees = [a, b];
    // 2 roots + B's initial level-2 beam (1 parent) + A's nearest leaf.
    let res = f.filtered(&trees, 7, 1).await.unwrap();
    assert_eq!(res.visited_partitions(), 4);
    assert_eq!(res.visited_leaf_entries(), 1);
    assert!(!res.partition_budget_exhausted());
    assert_eq!(candidate_ids(&res), vec![b"a2".as_slice()]);
    let limited = f.filtered(&trees, 3, 1).await.unwrap();
    assert_eq!(limited.visited_partitions(), 3);
    assert!(limited.partition_budget_exhausted());
}

#[tokio::test]
async fn selecting_more_tree_keys_does_not_multiply_leaf_work() {
    // T two-level trees with 20 one-entry leaves each: the forest-wide beam
    // visits every mandatory root plus `leaf_beam` leaves in both modes,
    // choosing the globally nearest leaves across trees.
    for tree_count in [1_i64, 10, 50] {
        let mut f = Fixture::with_leaf_bounds(1, 8);
        let mut trees = Vec::new();
        for value in 0..tree_count {
            let tree = f.tree(value);
            f.header(&tree, 1, 2, 20, PartitionState::Ready);
            for leaf in 0..20_u64 {
                let dist = leaf as f32 + value as f32 * 0.01;
                f.child_leaf(&tree, 1, 100 + leaf, &format!("t{value}l{leaf}"), 100, dist);
            }
            trees.push(tree);
        }
        let expected = (tree_count as u32) + 4;
        let unfiltered = f.query(&trees, 4096, 4).ok().await;
        let filtered = f.filtered(&trees, 4096, 4).await.unwrap();
        for out in [&unfiltered, &filtered] {
            assert_eq!(out.visited_partitions(), expected);
            assert_eq!(out.visited_leaf_entries(), 4);
            assert!(!out.partition_budget_exhausted());
        }
        let nearest: Vec<String> = (0..4)
            .map(|i| {
                let (tree, leaf) = (i % tree_count, i / tree_count);
                format!("t{tree}l{leaf}")
            })
            .collect();
        let mut nearest: Vec<&[u8]> = nearest.iter().map(|id| id.as_bytes()).collect();
        nearest.sort_unstable();
        assert_eq!(candidate_ids(&unfiltered), nearest);
        assert_eq!(candidate_ids(&filtered), nearest);
    }
}

#[tokio::test]
async fn filtered_pending_growth_obeys_routing_working_bytes() {
    let mut f = Fixture::new();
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
    // 1. Filtered leaves without hits do not consume effective-leaf allowance.
    {
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.header(&tree, 1, 2, 3, PartitionState::Ready);
        for leaf in 2..=4_u64 {
            let val = if leaf == 4 { 100 } else { 0 };
            f.child_leaf(&tree, 1, leaf, &format!("r{leaf}"), val, leaf as f32);
        }
        let res = f.filtered(&[tree], 10, 1).await.unwrap();
        assert_eq!(candidate_ids(&res), vec![b"r4".as_slice()]);
        assert_eq!(res.visited_leaf_entries(), 3);
        assert!(!res.partition_budget_exhausted());
    }

    // 2. Refill stops once the effective-leaf target is met (leaf 2 misses,
    //    3..=6 hit; after Wave 1 (2, 3) earns 1/2 credit per leaf, Wave 2
    //    batches leaves 4 & 5 to satisfy remaining allowance and never visits
    //    leaf 6 even under generous visit budgets).
    {
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.header(&tree, 1, 2, 5, PartitionState::Ready);
        f.child_leaf(&tree, 1, 2, "r2", 0, 2.0);
        for leaf in 3..=6_u64 {
            f.child_leaf(&tree, 1, leaf, &format!("r{leaf}"), 100, leaf as f32);
        }
        let trees = [tree];
        for visits in [5, 10] {
            let res = f.filtered(&trees, visits, 2).await.unwrap();
            assert_eq!(candidate_ids(&res), vec![b"r3".as_slice(), b"r4", b"r5"]);
            assert_eq!(res.visited_partitions(), 5);
            assert_eq!(res.visited_leaf_entries(), 4);
            assert!(!res.partition_budget_exhausted());
        }
    }

    // 3. Parent resumption across branches discarded by ordinary beam=1, visit-limit exhaustion,
    //    and natural completion when all leaves are rejected at the exact visit limit.
    for matching in [true, false] {
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.header(&tree, 1, 3, 2, PartitionState::Ready);
        for (parent, leaf, dist, val) in
            [(2, 4, 0.0, 0), (3, 5, 10.0, if matching { 100 } else { 0 })]
        {
            f.child(&tree, 1, parent, [dist, 0.0]);
            f.header(&tree, parent, 2, 1, PartitionState::Ready);
            f.child_leaf(&tree, parent, leaf, &format!("r{leaf}"), val, dist);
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
async fn effective_leaves_wave_floor_anti_starvation_and_level_three_expansion() {
    // 1. Wave floor prevents geometric Zeno collapse on 50% selectivity (100 leaves, beam=40).
    {
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.header(&tree, 1, 2, 100, PartitionState::Ready);
        for i in 0..100_u64 {
            let leaf = 2 + i;
            let val = if i % 2 == 1 { 100 } else { 0 };
            f.child_leaf(&tree, 1, leaf, &format!("r{leaf}"), val, (i + 1) as f32);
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
            "filtered sub-batching must finish in <= 2 body batch_scans, got {:?}",
            raw.batch_scan_sizes
        );
    }

    // 2. Anti-starvation: parent 3 (dist=2.5) expands before draining parent 2's 20 far misses.
    {
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.header(&tree, 1, 3, 2, PartitionState::Ready);
        f.child(&tree, 1, 2, [1.0, 0.0]);
        f.header(&tree, 2, 2, 20, PartitionState::Ready);
        for i in 0..20_u64 {
            f.child_leaf(&tree, 2, 10 + i, &format!("miss{i}"), 0, 1.0 + i as f32);
        }
        f.child(&tree, 1, 3, [2.5, 0.0]);
        f.header(&tree, 3, 2, 1, PartitionState::Ready);
        f.child_leaf(&tree, 3, 100, "near_hit", 100, 2.6);
        let out = f.filtered(&[tree], 10, 2).await.unwrap();
        assert_eq!(candidate_ids(&out), vec![b"near_hit".as_slice()]);
    }

    // 3. Generalized farther-than-parent expands level-3 ancestor B (dist=4.5) before scanning
    //    A1's dist-5+ leaves even when wasted=1 < leaf_beam=4 (drained_cap=false).
    {
        let mut f = Fixture::new();
        let tree = f.tree(1);
        f.header(&tree, 1, 4, 2, PartitionState::Ready);
        f.child(&tree, 1, 2, [1.0, 0.0]);
        f.header(&tree, 2, 3, 1, PartitionState::Ready);
        f.child(&tree, 2, 10, [1.0, 0.0]);
        f.header(&tree, 10, 2, 20, PartitionState::Ready);
        for i in 0..20_u64 {
            let val = if i < 3 { 100 } else { 0 };
            f.child_leaf(&tree, 10, 100 + i, &format!("a_{i}"), val, (i + 1) as f32);
        }
        f.child(&tree, 1, 3, [4.5, 0.0]);
        f.header(&tree, 3, 3, 1, PartitionState::Ready);
        f.child(&tree, 3, 11, [4.5, 0.0]);
        f.header(&tree, 11, 2, 1, PartitionState::Ready);
        f.child_leaf(&tree, 11, 200, "from_level3_b", 100, 4.6);

        let out = f.filtered(&[tree], 16, 4).await.unwrap();
        assert!(candidate_ids(&out).contains(&b"from_level3_b".to_vec()));
        assert_eq!(out.candidates().len(), 4);
        // 1(root) + 1(pk=2) + 1(pk=10) + 4(Wave 1 leaves) + 1(pk=3) + 1(pk=11)
        // + 2(Wave 2 sub-batch: leaf 200 + leaf 104 under 768/1024 estimated credit).
        assert_eq!(out.visited_partitions(), 11);
        assert!(!out.partition_budget_exhausted());
    }
}

/// The schema of [`field_heavy_fixture`]: Tree Key `k` plus `x` and two
/// string fields.
fn string_fields_fixture() -> Fixture {
    let fields = vec![
        FieldSchema::new("k", DataType::I64).expect("valid field"),
        FieldSchema::new("x", DataType::I64).expect("valid field"),
        FieldSchema::new("b1", DataType::String).expect("valid field"),
        FieldSchema::new("b2", DataType::String).expect("valid field"),
    ];
    let config = IndexConfig::new(DIMENSION, Metric::L2)
        .and_then(|config| config.with_leaf_partition_entries(1, 64))
        .and_then(|config| config.with_fields(fields))
        .and_then(|config| config.with_tree_key_fields(vec![FieldId(0)]))
        .expect("valid config");
    let manifest =
        IndexManifest::new(IndexLifecycle::Active, id(1), config, SEED).expect("manifest");
    Fixture::with_manifest(manifest)
}

impl Fixture {
    /// Adds a two-level tree for Tree Key `value` of `leaves` leaves at cache
    /// epoch 0, leaf `i` at distance `i + 1 + offset`, each of `entries`
    /// entries (entry `j` with `x = j % 8`) with two `blob`-byte string fields;
    /// returns the tree and its smallest leaf body's raw bytes.
    fn string_tree(
        &mut self,
        value: i64,
        leaves: u64,
        entries: u32,
        blob: usize,
        offset: f32,
    ) -> (TreeId, usize) {
        let tree = self.tree(value);
        self.header(&tree, 1, 2, leaves as u32, PartitionState::Ready);
        for i in 0..leaves {
            let leaf = 2 + i;
            let dist = (i + 1) as f32 + offset;
            self.child(&tree, 1, leaf, [dist, 0.0]);
            self.header(&tree, leaf, 1, entries, PartitionState::Ready);
            for j in 0..entries {
                let blob = Value::String("b".repeat(blob));
                let entry = LeafEntry::new(
                    vec![Value::I64(i64::from(j % 8)), blob.clone(), blob],
                    quantize([dist, j as f32 * 0.01]),
                );
                let record_id = Bytes::from(format!("l{leaf}e{j}"));
                self.upsert(
                    keys::leaf_entry_key(self.index(), tree, pk(leaf), &record_id).expect("key"),
                    PersistentValue::LeafEntry(entry),
                );
            }
        }
        let leaf_raw = |leaf: u64| -> usize {
            let range_start = keys::leaf_center_key(self.index(), tree, pk(leaf));
            self.items
                .iter()
                .filter(|(k, _)| k.starts_with(&range_start[..range_start.len() - 1]))
                .filter(|(k, _)| k.len() >= range_start.len())
                .map(|(k, v)| k.len() + v.len())
                .sum()
        };
        let min_leaf_raw = (2..2 + leaves).map(leaf_raw).min().unwrap();
        (tree, min_leaf_raw)
    }
}

/// A two-level tree of `leaves` field-heavy leaves (`entries` entries of about
/// 2 KiB of string fields each) at cache epoch 0, with the smallest leaf body's
/// raw bytes and the largest raw item.
fn field_heavy_fixture(leaves: u64, entries: u32) -> (Fixture, TreeId, usize, usize) {
    let mut f = string_fields_fixture();
    let (tree, min_leaf_raw) = f.string_tree(0, leaves, entries, 1_024, 0.0);
    let max_item = f
        .items
        .iter()
        .map(|(k, v)| k.len() + v.len())
        .max()
        .unwrap();
    (f, tree, min_leaf_raw, max_item)
}

/// Asserts the actual-byte bounds of `raw`'s body waves under a `cap` that
/// exceeds every decoded body, given the fixture's largest raw item: every
/// round, the speculative one included, starts at most `max_round_legs` legs
/// and reads at most `max(2 * cap, MIN_LEG_PAGE_BYTES)` plus one first item per
/// leg; a
/// wave group enters every lockstep round holding at most `cap` decoded bytes
/// and leaves it holding at most that plus the round's decoded growth (these
/// entries decode to less than twice their raw bytes). Consumes this thread's
/// wave peaks.
fn assert_wave_bounds(raw: &MockReadTxn, cap: usize, max_item: usize) {
    for (&legs, &bytes) in raw.batch_scan_sizes.iter().zip(&raw.batch_scan_bytes) {
        assert!(legs <= max_round_legs(cap), "{legs} legs in one round");
        let bound = (2 * cap).max(MIN_LEG_PAGE_BYTES) + legs * max_item;
        assert!(bytes <= bound, "{legs} legs read {bytes} > {bound}");
    }
    let max_round = raw.batch_scan_bytes.iter().copied().max().unwrap_or(0);
    let (held, entering) = take_wave_peaks();
    assert!(
        entering <= cap,
        "a group entered a round holding {entering}"
    );
    assert!(
        held <= cap + 2 * max_round,
        "a group held {held} after a round"
    );
}

/// Cold waves of field-heavy leaves, many times the wave byte cap in total,
/// hold and read within the cap's actual-byte bounds. Speculative first pages
/// share twice the cap, so every leaf is partially read; the group then keeps
/// the request-order prefix whose projected decoded bytes fit the cap, and the
/// rest re-read at most once each, sized by their own measured figures.
#[tokio::test]
async fn field_heavy_cold_waves_hold_and_read_within_the_wave_byte_cap() {
    let leaves = 32_u64;
    let (f, tree, min_leaf_raw, max_item) = field_heavy_fixture(leaves, 64);
    let cap = 1 << 20;
    take_wave_peaks();
    let (outcome, raw) = f
        .one(&tree, 200, leaves as u32)
        .rerank_cap(1)
        .working_bytes(cap)
        .run()
        .await;
    assert_eq!(outcome.unwrap().visited_partitions(), 1 + leaves as u32);
    assert!(
        leaves as usize * min_leaf_raw > 4 * cap,
        "the fixture must exceed the cap"
    );
    assert_wave_bounds(&raw, cap, max_item);
    // No quadratic re-reading: the root's page plus, per leaf, at most its
    // discarded speculative page and one complete re-read.
    assert!(
        raw.scans <= 1 + 2 * leaves as usize,
        "{} scans for {leaves} leaves",
        raw.scans
    );
}

/// Field-heavy leaves resident in the cache at an older epoch skip speculation
/// and miss the exact-epoch lookup; their reload waves measure their actual
/// decoded bytes and stay within the cap's bounds.
#[tokio::test]
async fn stale_resident_field_heavy_leaves_reload_within_the_wave_byte_cap() {
    let (leaves, entries) = (32_u64, 64_u32);
    let (mut f, tree, min_leaf_raw, max_item) = field_heavy_fixture(leaves, entries);
    let cache = PartitionCache::new(64 << 20);
    let (warm, _) = f
        .one(&tree, 200, leaves as u32)
        .rerank_cap(1)
        .cache(&cache)
        .run()
        .await;
    assert_eq!(warm.unwrap().visited_partitions(), 1 + leaves as u32);
    for leaf in 2..2 + leaves {
        f.header_only(&tree, leaf, 1, entries, 1, PartitionState::Ready);
    }

    let cap = 1 << 20;
    take_wave_peaks();
    let (outcome, raw) = f
        .one(&tree, 200, leaves as u32)
        .rerank_cap(1)
        .cache(&cache)
        .working_bytes(cap)
        .run()
        .await;
    assert_eq!(outcome.unwrap().visited_partitions(), 1 + leaves as u32);
    assert!(
        raw.batch_get_and_scan_sizes
            .iter()
            .all(|&(_, spec)| spec == 0),
        "resident leaves are not speculated"
    );
    assert!(
        leaves as usize * min_leaf_raw > 4 * cap,
        "the fixture must exceed the cap"
    );
    assert_wave_bounds(&raw, cap, max_item);
}

/// Under a filtered `EffectiveLeaves` search, stale resident field-heavy leaves
/// in a later sub-batch than stale light ones reload within the cap's bounds:
/// each wave measures its own legs, whatever earlier sub-batches held.
#[tokio::test]
async fn stale_heavy_leaves_in_later_filtered_sub_batches_reload_within_the_cap() {
    let (light_leaves, heavy_leaves, entries) = (4_u64, 32_u64, 64_u32);
    let mut f = string_fields_fixture();
    let (light, _) = f.string_tree(0, light_leaves, entries, 0, 0.0);
    let (heavy, min_heavy_raw) = f.string_tree(1, heavy_leaves, entries, 1_024, 10.0);
    let max_item = f
        .items
        .iter()
        .map(|(k, v)| k.len() + v.len())
        .max()
        .unwrap();
    let trees = [light, heavy];
    let leaves = (light_leaves + heavy_leaves) as u32;
    let cache = PartitionCache::new(64 << 20);
    let (warm, _) = f
        .query(&trees, 400, leaves)
        .rerank_cap(1)
        .cache(&cache)
        .run()
        .await;
    assert_eq!(warm.unwrap().visited_partitions(), 2 + leaves);
    for (tree, count) in [(light, light_leaves), (heavy, heavy_leaves)] {
        for leaf in 2..2 + count {
            f.header_only(&tree, leaf, 1, entries, 1, PartitionState::Ready);
        }
    }

    // No entry matches, so the first sub-batch (the light leaves at the
    // beam's estimated credit) leaves the heavy ones to later sub-batches.
    let cap = 512 << 10;
    let pred = f.eq_x(100);
    take_wave_peaks();
    let (outcome, raw) = f
        .query(&trees, 400, light_leaves as u32)
        .pred(&pred)
        .rerank_cap(1)
        .cache(&cache)
        .working_bytes(cap)
        .run()
        .await;
    assert_eq!(outcome.unwrap().visited_partitions(), 2 + leaves);
    assert!(
        raw.batch_get_and_scan_sizes
            .iter()
            .all(|&(_, spec)| spec == 0),
        "resident leaves are not speculated"
    );
    assert!(
        heavy_leaves as usize * min_heavy_raw > 4 * cap,
        "the heavy leaves must exceed the cap"
    );
    assert_wave_bounds(&raw, cap, max_item);
}

/// In a mixed forest, field-light leaves of one tree resident at the current
/// epoch interleave in distance order with cold field-heavy leaves of another.
/// The hits are visited in order between the misses' groups and hold no wave
/// bytes, and the heavy misses stay within the cap's bounds.
#[tokio::test]
async fn resident_light_leaves_interleave_with_cold_heavy_leaves_within_the_cap() {
    let (light_leaves, heavy_leaves, entries) = (96_u64, 32_u64, 64_u32);
    let mut f = string_fields_fixture();
    let (light, _) = f.string_tree(0, light_leaves, entries, 0, 0.5);
    let (heavy, min_heavy_raw) = f.string_tree(1, heavy_leaves, entries, 1_024, 0.0);
    let max_item = f
        .items
        .iter()
        .map(|(k, v)| k.len() + v.len())
        .max()
        .unwrap();
    let cache = PartitionCache::new(64 << 20);
    let warm = f
        .one(&light, 200, light_leaves as u32)
        .rerank_cap(1)
        .cache(&cache)
        .ok()
        .await;
    assert_eq!(warm.visited_partitions(), 1 + light_leaves as u32);

    let cap = 1 << 20;
    let trees = [light, heavy];
    let leaves = (light_leaves + heavy_leaves) as u32;
    take_wave_peaks();
    let (outcome, raw) = f
        .query(&trees, 400, leaves)
        .rerank_cap(1)
        .cache(&cache)
        .working_bytes(cap)
        .run()
        .await;
    assert_eq!(outcome.unwrap().visited_partitions(), 2 + leaves);
    assert!(
        heavy_leaves as usize * min_heavy_raw > 4 * cap,
        "the heavy leaves must exceed the cap"
    );
    let spec_legs: usize = raw.batch_get_and_scan_sizes.iter().map(|&(_, n)| n).sum();
    assert_eq!(
        spec_legs, heavy_leaves as usize,
        "exactly the cold heavy leaves are speculated; the light ones are resident"
    );
    assert_wave_bounds(&raw, cap, max_item);
}

/// A field-heavy root leaf loaded in the roots batch does not throttle the
/// later cold beam of light leaves: speculation is admitted by count, up to the
/// cap's `max_round_legs` (32 under a 1 MiB cap), and the rest of the beam
/// loads in one further lockstep round.
#[tokio::test]
async fn early_heavy_leaf_does_not_throttle_later_cold_speculation() {
    let (light_leaves, entries) = (64_u64, 64_u32);
    let mut f = string_fields_fixture();
    let heavy = f.tree(0);
    f.header(&heavy, 1, 1, entries, PartitionState::Ready);
    for j in 0..entries {
        let blob = Value::String("b".repeat(1_024));
        let entry = LeafEntry::new(
            vec![Value::I64(0), blob.clone(), blob],
            quantize([0.5, j as f32 * 0.01]),
        );
        let record_id = Bytes::from(format!("h{j}"));
        f.upsert(
            keys::leaf_entry_key(f.index(), heavy, pk(1), &record_id).expect("key"),
            PersistentValue::LeafEntry(entry),
        );
    }
    let (light, _) = f.string_tree(1, light_leaves, entries, 0, 0.0);

    let cap = 1 << 20;
    let trees = [heavy, light];
    let (outcome, raw) = f
        .query(&trees, 400, light_leaves as u32)
        .rerank_cap(1)
        .working_bytes(cap)
        .run()
        .await;
    assert_eq!(
        outcome.unwrap().visited_partitions(),
        2 + light_leaves as u32
    );
    // Rounds: the roots batch's, the speculated half of the beam, and one
    // lockstep round for the other half. The roots' metadata wave carries no
    // speculative legs.
    let max_legs = max_round_legs(cap);
    assert_eq!(max_legs as u64, light_leaves / 2);
    assert_eq!(raw.batch_scan_sizes, vec![2, max_legs, max_legs]);
    assert_eq!(
        raw.batch_get_and_scan_sizes,
        vec![(4, 0), (light_leaves as usize, max_legs)]
    );
}

/// The deterministic observable outcome of a traversal: candidates in pool
/// order with their bounds and provenance, then budget usage and truncation.
type OutcomeSignature = (Vec<(Vec<u8>, u64, LeafRef)>, u32, u64, bool);

fn signature(outcome: &TraversalOutcome) -> OutcomeSignature {
    let candidates = outcome
        .candidates()
        .iter()
        .map(|c| {
            (
                c.record_id().to_vec(),
                c.optimistic().to_bits(),
                c.leaf_ref(),
            )
        })
        .collect();
    (
        candidates,
        outcome.visited_partitions(),
        outcome.visited_leaf_entries(),
        outcome.partition_budget_exhausted(),
    )
}

/// Wave grouping and cache warmth never change results: a tiny cap that loads
/// cold field-heavy waves in many request-order groups, an uncapped wave, and
/// a warm cache produce identical candidates (in pool order, so the same visit
/// order), budget usage, and truncation, for unfiltered, filtered, and
/// budget-truncated searches.
#[tokio::test]
async fn capped_wave_groups_match_uncapped_and_warm_results() {
    let leaves = 32_u32;
    let (f, tree, _, _) = field_heavy_fixture(u64::from(leaves), 64);
    let pred = f.eq_x(3);
    for (visits, predicate) in [
        (200, None),
        (200, Some(&pred)),
        (20, None),
        (20, Some(&pred)),
    ] {
        let query = |working_bytes: usize| {
            f.one(&tree, visits, leaves)
                .opt_pred(predicate)
                .rerank_cap(2)
                .working_bytes(working_bytes)
        };
        let (capped, capped_raw) = query(1 << 20).run().await;
        let capped = signature(&capped.unwrap());
        let cache = PartitionCache::new(64 << 20);
        let (uncapped, uncapped_raw) = query(DEFAULT_WORKING_BYTES).cache(&cache).run().await;
        let (warm, warm_raw) = query(DEFAULT_WORKING_BYTES).cache(&cache).run().await;
        assert!(
            capped_raw.scans > uncapped_raw.scans,
            "the tiny cap must split waves into groups"
        );
        assert_eq!(warm_raw.scans, 0, "the warm search reads no body");
        assert_eq!(capped, signature(&uncapped.unwrap()));
        assert_eq!(capped, signature(&warm.unwrap()));
        assert_eq!(capped.3, visits < leaves + 1);
    }
}

#[tokio::test]
async fn may_match_refill_waves_batch_body_scans_in_constant_rounds_and_match_warm_cache() {
    // 10% match density across 64-entry leaves (6 matching entries / 64) under
    // min_leaf=64 earns ~501/1024 (~0.49) credit per leaf, so beam=20 needs ~41
    // leaves. Wave 1 visits 20 leaves; Wave 2 must scan the remaining ~21
    // filtered leaves in ONE lockstep body batch_scan rather than a geometric
    // tail, and warm vs cold results must be bit-identical.
    let mut f = Fixture::with_leaf_bounds(64, 512);
    let tree = f.tree(1);
    let leaf_count = 60_u64;
    f.header(&tree, 1, 2, leaf_count as u32, PartitionState::Ready);
    for i in 0..leaf_count {
        let leaf = 2 + i;
        let dist = (i + 1) as f32;
        f.child(&tree, 1, leaf, [dist, 0.0]);
        f.header(&tree, leaf, 1, 64, PartitionState::Ready);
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
        "filtered refill waves must complete in O(1) body batch_scans, got {:?}",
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
    let mut f = Fixture::with_leaf_bounds(64, 512);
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
    f.entry(&tree, 2, "split_hit", 100, [1.0, 0.0]);

    // Leaf 3: full 64-entry Ready leaf (dist=2.0) with all entries matching.
    f.child(&tree, 1, 3, [2.0, 0.0]);
    f.header(&tree, 3, 1, 64, PartitionState::Ready);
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
    let mut f = Fixture::with_leaf_bounds(64, 512);
    let tree = f.tree(1);
    f.header(&tree, 1, 3, 2, PartitionState::Ready);

    f.child(&tree, 1, 2, [1.0, 0.0]);
    f.header(&tree, 2, 2, 20, PartitionState::Ready);
    for i in 0..20_u64 {
        let leaf = 10 + i;
        let dist = 1.0 + i as f32;
        f.child(&tree, 2, leaf, [dist, 0.0]);
        f.header(&tree, leaf, 1, 64, PartitionState::Ready);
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
    // 1(root) + 1(p2) + 4(p2 leaves) + 1(p3) + 3(Wave 3 sub-batch: p3 leaf + 2 p2 leaves)
    // = 10 visits, well below draining parent 2's 20 low-density leaves.
    let out = f.query(&[tree], 10, 2).pred(&pred).ok().await;
    assert!(
        candidate_ids(&out).contains(&b"p3_hit_0".to_vec()),
        "anti-starvation must expand sibling parent 3 when 1-match leaves dominate parent 2"
    );
    assert_eq!(out.visited_partitions(), 10);
    assert!(!out.partition_budget_exhausted());
}

#[tokio::test]
async fn multi_tree_filtered_fanout_under_heterogeneous_selectivities_is_cache_invariant() {
    // Tree A has 100%-matching 64-entry leaves; tree B has 1/64-matching
    // leaves (~0.27 credit/leaf). Both feed one forest-wide beam=2 target in
    // global distance order, so B's sparse matches neither starve nor inflate
    // A's work.
    let mut f = Fixture::with_leaf_bounds(64, 512);
    let (tree_a, tree_b) = (f.tree(1), f.tree(2));

    f.header(&tree_a, 1, 2, 6, PartitionState::Ready);
    for i in 0..6_u64 {
        let leaf = 2 + i;
        let dist = 1.0 + i as f32;
        f.child(&tree_a, 1, leaf, [dist, 0.0]);
        f.header(&tree_a, leaf, 1, 64, PartitionState::Ready);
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
    // Wave 1 (a_l0 + b_l0) earns 1024 + 279; the refill wave (a_l1 + b_l1)
    // completes the 2048 target: 2 roots + 4 interleaved leaves.
    for id in ["a_l0_e0", "a_l1_e0", "b_l0_e0", "b_l1_e0"] {
        assert!(ids.contains(&id.as_bytes().to_vec()), "{id}");
    }
    assert!(!ids.contains(&b"a_l2_e0".to_vec()));
    assert!(!ids.contains(&b"b_l2_e0".to_vec()));
    assert_eq!(cold.visited_partitions(), 6);
    assert!(!cold.partition_budget_exhausted());
    assert!(warm_raw.batch_scan_sizes.is_empty());
    assert_eq!(cold.visited_partitions(), warm.visited_partitions());
    assert_eq!(cold.visited_leaf_entries(), warm.visited_leaf_entries());
    assert_eq!(ids, candidate_ids(&warm));
}

#[tokio::test]
async fn per_tree_predicates_apply_only_to_residual_trees() {
    let mut f = Fixture::new();
    let (a, b) = (f.tree(1), f.tree(2));
    // Tree A collapses to MatchAll (`None`); tree B carries a residual filter.
    f.header(&a, 1, 2, 1, PartitionState::Ready);
    f.child_leaf(&a, 1, 2, "a1", 5, 1.0);
    f.header(&b, 1, 2, 1, PartitionState::Ready);
    f.child_leaf(&b, 1, 2, "b1", 100, 2.0);

    let pred = f.eq_x(100);
    let (out, raw) = f
        .query(&[a, b], 16, LEAF_BEAM)
        .per_tree(vec![None, Some(pred)])
        .run()
        .await;
    assert_eq!(
        candidate_ids(&out.expect("per-tree predicates succeed")),
        vec![b"a1".as_slice(), b"b1"]
    );
    assert_eq!(raw.gets, 0);
    // Two root views (Header and LeafCounter each) plus two edge-proven leaf counters.
    assert_eq!(raw.batch_sizes.iter().sum::<usize>(), 6);
}

#[tokio::test]
async fn filtered_leaf_scan_handles_nullable_64_row_chunk_boundaries() {
    let fields = vec![
        FieldSchema::new("k", DataType::I64).expect("tree key"),
        FieldSchema::new("indexed", DataType::I64).expect("indexed"),
        FieldSchema::new("extra", DataType::I64)
            .expect("extra")
            .nullable(),
    ];
    let config = IndexConfig::new(DIMENSION, Metric::L2)
        .unwrap()
        .with_fields(fields)
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0)])
        .unwrap();
    let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, SEED).unwrap();

    let mut f = Fixture::with_manifest(manifest);
    let (t_internal, t_leaf_root) = (f.tree(1), f.tree(2));
    let push_row =
        |f: &mut Fixture, tree: &TreeId, part: u64, rid: Bytes, extra: Value, dist: f32| {
            f.push(
                keys::leaf_entry_key(id(1), *tree, pk(part), &rid).unwrap(),
                PersistentValue::LeafEntry(LeafEntry::new(
                    vec![Value::I64(10), extra],
                    quantize([dist, 0.0]),
                )),
            );
        };

    // Tree 1: level-2 root -> 70-row leaf crossing the 64-row chunk boundary.
    f.header(&t_internal, 1, 2, 1, PartitionState::Ready);
    f.child(&t_internal, 1, 2, [1.0, 0.0]);
    f.header(&t_internal, 2, 1, 70, PartitionState::Ready);
    for row in 0_i64..70 {
        let extra = if matches!(row, 0 | 63 | 64 | 69) {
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
            Bytes::from(format!("r_{row:03}")),
            extra,
            1.0 + row as f32 * 0.01,
        );
    }

    // Tree 2: level-1 leaf root with 1 matching row.
    f.header(&t_leaf_root, 1, 1, 1, PartitionState::Ready);
    push_row(
        &mut f,
        &t_leaf_root,
        1,
        Bytes::from_static(b"root_match"),
        Value::I64(7),
        0.5,
    );

    let pred = compile_expr(
        Predicate::Compare {
            field: FieldId(2),
            op: CompareOp::Eq,
            value: Value::I64(7),
        },
        &f.manifest,
    );

    let trees = [t_internal, t_leaf_root];
    let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
    let (out, raw) = f
        .query(&trees, 16, LEAF_BEAM)
        .pred(&pred)
        .cache(&cache)
        .run()
        .await;
    let out = out.unwrap();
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
    // After the two roots' view wave, the single cold leaf pipelines its
    // LeafCounter and LeafCenter..LeafEntries scan in one `batch_get_and_scan`
    // round trip (zero standalone point get).
    assert_eq!(raw.gets, 0);
    assert_eq!(raw.batch_get_and_scan_sizes, vec![(4, 0), (1, 1)]);
}

#[tokio::test]
async fn speculative_cold_leaf_fetch_pipelines_in_one_rtt_and_matches_warm_cache() {
    let mut f = Fixture::new();
    let tree = f.tree(1);
    // 2-level tree with 3 non-empty leaves + 1 empty draining leaf.
    f.header(&tree, 1, 2, 4, PartitionState::Ready);
    f.child_leaf(&tree, 1, 2, "a", 1, 0.0);
    f.child_leaf(&tree, 1, 3, "b", 1, 1.0);
    f.child_leaf(&tree, 1, 4, "c", 2, 2.0);
    // Empty draining leaf (entry_count == 0, LeafCenter present).
    f.child(&tree, 1, 5, [3.0, 0.0]);
    f.header(&tree, 5, 1, 0, PartitionState::DrainingSplit);
    let trees = [tree];

    // 1. Cold pass: after the root view wave, all 4 leaves pipeline
    //    LeafCounter + body scan in 1 RTT.
    let cache = PartitionCache::new(DEFAULT_CACHE_BYTES);
    let (cold, cold_raw) = f.query(&trees, 16, 4).cache(&cache).run().await;
    let cold = cold.expect("cold traversal");
    assert_eq!(cold_raw.batch_get_and_scan_sizes, vec![(2, 0), (4, 4)]);
    assert_eq!(cold_raw.batch_scan_sizes, vec![4]);
    assert_eq!(cold.visited_partitions(), 5);
    assert_eq!(cold.visited_leaf_entries(), 3);
    assert_eq!(
        candidate_ids(&cold),
        vec![b"a".as_slice(), b"b".as_slice(), b"c".as_slice()]
    );

    // 2. Warm pass: cached leaves skip speculative scans; only the uncached
    //    empty draining leaf (never installed) is speculatively scanned, and
    //    warm leaves issue zero body scans.
    let (warm, warm_raw) = f.query(&trees, 16, 4).cache(&cache).run().await;
    let warm = warm.expect("warm traversal");
    assert_eq!(warm_raw.batch_get_and_scan_sizes, vec![(2, 0), (4, 1)]);
    assert_eq!(warm_raw.scans, 1);
    assert_eq!(candidate_ids(&warm), candidate_ids(&cold));
    assert_eq!(warm.visited_partitions(), cold.visited_partitions());
    assert_eq!(warm.visited_leaf_entries(), cold.visited_leaf_entries());

    // 3. Stale warm leaf: bump leaf 2's cache_epoch while cache holds old epoch.
    //    `probe_leaf_batch` reports it resident, so RTT 1 reads LeafCounter only, then
    //    RTT 2 cleanly falls back to `batch_scan` for the single stale miss.
    let stale_counter = crate::storage::values::LeafCounter::new(1, 99);
    f.items.push((
        crate::storage::keys::leaf_counter_key(f.manifest.logical_index_id(), tree, pk(2)),
        crate::storage::values::ValueCodec::for_index(&f.manifest)
            .encode(&crate::storage::values::PersistentValue::LeafCounter(
                stale_counter,
            ))
            .expect("encode counter"),
    ));
    let (stale, stale_raw) = f.query(&trees, 16, 4).cache(&cache).run().await;
    let stale = stale.expect("stale-warm fallback");
    assert_eq!(stale_raw.batch_get_and_scan_sizes, vec![(2, 0), (4, 1)]);
    assert_eq!(
        stale_raw.scans, 2,
        "1 speculative empty leaf + 1 stale miss"
    );
    assert_eq!(candidate_ids(&stale), candidate_ids(&cold));

    // 4. Filtered EffectiveLeaves parity between cache=0 (cold pipelined) and
    //    warm cache.
    let pred = f.eq_x(1);
    let zero_cache = PartitionCache::new(0);
    let (cold_f, cold_f_raw) = f
        .query(&trees, 16, 4)
        .pred(&pred)
        .cache(&zero_cache)
        .run()
        .await;
    let cold_f = cold_f.expect("cold filtered");
    assert_eq!(cold_f_raw.batch_get_and_scan_sizes, vec![(2, 0), (4, 4)]);
    let (warm_f, _) = f.query(&trees, 16, 4).pred(&pred).cache(&cache).run().await;
    let warm_f = warm_f.expect("warm filtered");
    assert_eq!(candidate_ids(&cold_f), candidate_ids(&warm_f));
    assert_eq!(cold_f.visited_partitions(), warm_f.visited_partitions());
    assert_eq!(cold_f.visited_leaf_entries(), warm_f.visited_leaf_entries());

    // 5. Corrupt LeafCounter in an earlier slot still fails closed as
    //    Corruption even when later cold leaves were speculatively prefetched.
    f.items.push((
        crate::storage::keys::leaf_counter_key(f.manifest.logical_index_id(), tree, pk(2)),
        vec![0xff],
    ));
    let (err, _) = f.query(&trees, 16, 4).cache(&zero_cache).run().await;
    assert_eq!(
        err.expect_err("corrupt counter").kind(),
        ErrorKind::Corruption
    );
}

#[tokio::test]
async fn traversal_tags_leaf_provenance_in_every_leaf_state() {
    let mut f = Fixture::new();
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

#[tokio::test]
async fn three_level_fanout_aware_beam_and_small_effective_leaves_refill() {
    let build_fixture = |max_internal: u32, matching_from: u64| {
        let mut f = Fixture::with_max_internal(max_internal);
        let tree = f.tree(1);
        f.header(&tree, 1, 3, 40, PartitionState::Ready);
        for i in 1..=40_u64 {
            let parent = 10 + i;
            let leaf = 1_000 + i;
            f.child(&tree, 1, parent, [i as f32, 0.0]);
            f.header(&tree, parent, 2, 1, PartitionState::Ready);
            let val = if i >= matching_from { 100 } else { 0 };
            f.child_leaf(&tree, parent, leaf, &format!("r{i}"), val, i as f32);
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
    // (9 LeafCounters) -> refill L2s (2) -> refill leaves (2 LeafCounters).
    assert_eq!(raw.batch_sizes, vec![2, 9, 9, 2, 2]);
}

#[tokio::test]
async fn speculative_cold_leaf_wave_completes_512_leaves_in_one_rtt_and_respects_working_bytes() {
    let mut f = Fixture::with_manifest(manifest_with_leaf_bounds(64, 512));
    let tree = f.tree(1);
    let leaves = BODY_PREFETCH_BATCH as u32;
    assert_eq!(leaves, 512);
    f.header(&tree, 1, 2, leaves, PartitionState::Ready);
    for idx in 0..leaves {
        let part = u64::from(idx) + 2;
        f.child_leaf(&tree, 1, part, &format!("r{idx:03}"), 1, idx as f32);
    }
    let trees = [tree];

    // 1. Default working memory: all 512 cold leaves pipeline LeafCounter +
    //    body scan in one `batch_get_and_scan` wave with zero follow-up body
    //    `batch_scan` rounds.
    let zero_cache = PartitionCache::new(0);
    let (out, raw) = f
        .query(&trees, leaves + 1, leaves)
        .cache(&zero_cache)
        .run()
        .await;
    let out = out.expect("512 cold leaves succeed in one wave");
    assert_eq!(out.visited_partitions(), leaves + 1);
    assert_eq!(out.visited_leaf_entries(), u64::from(leaves));
    assert_eq!(raw.batch_get_and_scan_sizes, vec![(2, 0), (512, 512)]);
    assert_eq!(raw.batch_scan_sizes, vec![512]);
    assert_eq!(raw.scans, 1 + 512, "1 root internal scan + 512 leaf scans");

    // 2. Tight `working_byte_limit`: speculation and each lockstep round start
    //    at most `max_round_legs` (256 under an 8 MiB cap) legs, so the other
    //    half of the tiny leaves loads in one further round, with the same
    //    outcome.
    let tight_cap = 8 * 1024 * 1024;
    assert_eq!(max_round_legs(tight_cap), 256);
    let (tight_out, tight_raw) = f
        .query(&trees, leaves + 1, leaves)
        .cache(&zero_cache)
        .working_bytes(tight_cap)
        .run()
        .await;
    let tight_out = tight_out.expect("tight working_byte_limit still succeeds");
    assert_eq!(tight_out.visited_partitions(), leaves + 1);
    assert_eq!(tight_out.visited_leaf_entries(), u64::from(leaves));
    assert_eq!(candidate_ids(&tight_out), candidate_ids(&out));
    assert_eq!(tight_raw.batch_get_and_scan_sizes, vec![(2, 0), (512, 256)]);
    assert_eq!(tight_raw.batch_scan_sizes, vec![256, 256]);
}
