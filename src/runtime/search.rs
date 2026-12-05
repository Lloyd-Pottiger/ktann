//! The public bounded approximate-search operation.
//!
//! One search runs over one consistent backend snapshot (design `search.md`
//! section 6 and ADR 0011): the persisted Active Manifest is validated and
//! bound, Tree Keys are enumerated under the scanned-key budget, every
//! eligible tree is traversed under the partition budget with
//! snapshot-validated cache reads, the global bounded rough-distance heap
//! retains the top-M candidates, and the survivors' Vector Records are
//! batch-loaded and exactly reranked — all from the same snapshot.
//!
//! Request validation, query preprocessing, predicate NNF compilation, and Tree
//! Key planning are pure functions of the handle's immutable Manifest and run
//! in a single pass before foreground admission in [`PreparedSearch`]. An
//! unsatisfiable filter or empty Tree Key plan returns an empty outcome with
//! zero storage reads. For zero-Tree-Key indexes, Manifest validation and root
//! Header prefetch coalesce into one two-key `batch_get` while still validating
//! the Manifest first.
//!
//! A transient [`ErrorKind::RetryableAbort`] discards the aborted snapshot and
//! retries the complete search on a fresh snapshot under the Runtime's bounded
//! [`RetryPolicy`], borrowing the already-built [`PreparedSearch`] without
//! repeating preprocessing and benefiting from any partitions already installed
//! into [`PartitionCache`]. Non-retryable errors — including
//! [`ErrorKind::Backend`] such as FoundationDB `1007 transaction_too_old` —
//! propagate immediately without retrying.
//!
//! The response reports the actual budget usage and every exhausted dimension.
//! Success deliberately makes no exact-global-top-k, completeness,
//! continuation, or monotonic-across-budgets guarantee.

use std::sync::Arc;
use std::time::Instant;

use crate::api::{
    Error, ErrorKind, PartitionKey, Result, RoutingMode, SearchBudgetExhaustion, SearchBudgetUsage,
    SearchBudgets, SearchOutcome, SearchRequest,
};
use crate::observe::labels::SearchStage;
use crate::observe::metrics;
use crate::search::CoopBudget;
use crate::search::cache::PartitionCache;
#[cfg(feature = "benchmark")]
use crate::search::candidates::LeafCandidate;
use crate::search::candidates::exact_rerank_capacity;
use crate::search::numeric::{MetricKernel, VectorKernel};
use crate::search::plan::{TreeKeyEnumeration, TreeKeyPlan, enumerate_tree_keys, plan_tree_keys};
use crate::search::predicate::CompiledFilter;
use crate::search::rerank::exact_rerank_validated;
#[cfg(feature = "benchmark")]
use crate::search::traverse::traverse_with_leaf_observer;
use crate::search::traverse::{TraversalRequest, traverse};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{Backend, ReadOps, ScanLimits};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::values::{IndexManifest, PartitionHeader, PersistentValue, ValueCodec};

use super::OperationContext;
use super::lifecycle::RetryPolicy;
use super::reads::{open_validated_read, retry_read, validate_raw_active_manifest};

/// The page bounds for Tree Manifest directory enumeration.
///
/// The scanned Tree Key budget bounds the whole enumeration; these bounds
/// only keep one directory page small. Manifest keys and values are fixed
/// small records, so a 1 MiB page never truncates a legal item.
const DIRECTORY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 256,
    byte_limit: 1_024 * 1_024,
};

/// Observation hooks for untimed search diagnostics, compiled only under the
/// `benchmark` feature so default production builds include zero observer code.
#[cfg(feature = "benchmark")]
pub(crate) trait SearchObserver: Send {
    /// Called after one Leaf Partition body is scanned.
    fn on_leaf(&mut self, _partition: PartitionKey) {}

    /// Called with the ordered candidates sent to exact reranking.
    fn on_rerank_candidates(&mut self, _candidates: &[LeafCandidate]) {}
}

/// A validated search request prepared for snapshot execution.
///
/// Construction validates the request against the handle's immutable Manifest
/// in a single pass, resolves the effective Search Budgets, routing policy, and
/// beam width, preprocesses the routing vector and Cosine exact-rerank norm
/// once, compiles the Filter Predicate into NNF without cloning the AST, and
/// builds the Tree Key plan. Every captured input is immutable, so the
/// prepared artifacts stay valid for the snapshot that later revalidates the
/// same Manifest identity.
pub(crate) struct PreparedSearch {
    vector: Vec<f32>,
    k: usize,
    routing_mode: RoutingMode,
    ef_search: usize,
    budgets: SearchBudgets,
    rerank_capacity: usize,
    leaf_beam: u32,
    kernel: MetricKernel,
    exact_query_norm: f64,
    routing: Arc<[f32]>,
    filter: CompiledFilter,
    plan: Option<TreeKeyPlan>,
}

impl PreparedSearch {
    /// Validates and compiles one search request for `manifest` using the
    /// cached `kernel` in a single pass.
    pub(crate) fn new(
        manifest: &IndexManifest,
        kernel: &VectorKernel,
        defaults: SearchBudgets,
        default_leaf_beam: u32,
        request: SearchRequest,
    ) -> Result<Self> {
        let config = manifest.config();
        let (vector, k, predicate, options) = request.into_parts();
        let budgets = SearchRequest::validate_shape(vector.len(), options, config, defaults)?;
        let (routing_mode, ef_search) = options.resolve_routing(config.local_graph().is_some())?;
        let rerank_capacity = exact_rerank_capacity(k)?;
        let filter = match predicate {
            Some(predicate) => CompiledFilter::compile(predicate, manifest)?,
            None => CompiledFilter::MatchAll,
        };
        let leaf_beam = options.resolved_leaf_beam_size(default_leaf_beam);
        let (routing, exact_query_norm) = kernel.preprocess_validated_query(&vector)?;
        let plan = if config.tree_key_fields().is_empty() {
            None
        } else {
            Some(plan_tree_keys(manifest, &filter)?)
        };
        Ok(Self {
            vector,
            k,
            routing_mode,
            ef_search,
            budgets,
            rerank_capacity,
            leaf_beam,
            kernel: kernel.metric_kernel(),
            exact_query_norm,
            routing: Arc::from(routing),
            filter,
            plan,
        })
    }
}

/// Runs one prepared search against one consistent backend snapshot, retrying
/// transient [`ErrorKind::RetryableAbort`] failures on a fresh snapshot under
/// `retry` without repeating request preparation.
///
/// Every stage — Manifest validation, Tree Key enumeration, traversal with
/// synopsis pruning and candidate selection, and exact Vector Record loading
/// and reranking — reads from the same snapshot within each attempt.
/// Cancellation and deadline are checked between stages and before retries; a
/// search never commits, so a cancelled or expired operation is simply an
/// error.
pub(crate) async fn search<B: Backend>(
    context: &OperationContext<B>,
    handle_manifest: &IndexManifest,
    prepared: PreparedSearch,
    retry: RetryPolicy,
) -> Result<SearchOutcome> {
    if let Some(empty) = early_empty_search(context, &prepared)? {
        return Ok(empty);
    }
    let backend = context.backend_ref();
    let cache = context.partition_cache_ref();
    let prepared = &prepared;
    retry_read(context, retry, || async move {
        search_attempt(
            context,
            backend,
            cache,
            handle_manifest,
            prepared,
            #[cfg(feature = "benchmark")]
            None,
        )
        .await
    })
    .await
}

/// Runs one prepared search against one consistent backend snapshot while
/// notifying `observer` at leaf and rerank-selection boundaries.
#[cfg(feature = "benchmark")]
pub(crate) async fn search_with_observer<B: Backend, O: SearchObserver>(
    context: &OperationContext<B>,
    handle_manifest: &IndexManifest,
    prepared: PreparedSearch,
    observer: &mut O,
) -> Result<SearchOutcome> {
    if let Some(empty) = early_empty_search(context, &prepared)? {
        return Ok(empty);
    }
    search_attempt(
        context,
        context.backend_ref(),
        context.partition_cache_ref(),
        handle_manifest,
        &prepared,
        Some(observer),
    )
    .await
}

/// Checks caller control and short-circuits provably empty searches before
/// opening a backend snapshot.
fn early_empty_search<B: Backend>(
    context: &OperationContext<B>,
    prepared: &PreparedSearch,
) -> Result<Option<SearchOutcome>> {
    context.checkpoint()?;
    if matches!(prepared.filter, CompiledFilter::Unsatisfiable)
        || prepared.plan.as_ref().is_some_and(TreeKeyPlan::is_empty)
    {
        let outcome = SearchOutcome::default();
        metrics::search_budget(&outcome.usage, &outcome.exhausted);
        return Ok(Some(outcome));
    }
    Ok(None)
}

/// Executes one complete single-snapshot search attempt over borrowed
/// [`PreparedSearch`] state.
async fn search_attempt<B: Backend>(
    context: &OperationContext<B>,
    backend: &B,
    cache: &PartitionCache,
    handle_manifest: &IndexManifest,
    prepared: &PreparedSearch,
    #[cfg(feature = "benchmark")] mut observer: Option<&mut (dyn SearchObserver + Send)>,
) -> Result<SearchOutcome> {
    let approximate_started = Instant::now();
    let (mut txn, enumeration, prefetched_root_header) = match &prepared.plan {
        None => open_zero_tree_key_search(backend, handle_manifest, &prepared.filter).await?,
        Some(plan) => {
            let mut txn = open_validated_read(backend, handle_manifest).await?;
            context.checkpoint()?;
            // Bounded Tree Key enumeration finishes before traversal so budget
            // use and per-tree predicate specialization are deterministic.
            let enumeration = enumerate_tree_keys(
                &mut txn,
                handle_manifest,
                plan,
                &prepared.filter,
                prepared.budgets.scanned_tree_keys(),
                DIRECTORY_SCAN_LIMITS,
                &|| context.checkpoint(),
            )
            .await?;
            (txn, enumeration, None)
        }
    };
    context.checkpoint()?;

    let mut coop = CoopBudget::new();
    let traversal_request = TraversalRequest::new(
        Arc::clone(&prepared.routing),
        enumeration.trees(),
        enumeration.predicates(),
        prepared.budgets,
        prepared.leaf_beam,
    )?
    .with_rerank_capacity(prepared.rerank_capacity)?
    .with_prefetched_root_header(prefetched_root_header)
    .with_routing_mode(prepared.routing_mode)
    .with_ef_search(prepared.ef_search)?;
    let execution = context.search_execution();
    #[cfg(feature = "benchmark")]
    let traversal = match observer.as_deref_mut() {
        Some(obs) => {
            let mut on_leaf = |partition| obs.on_leaf(partition);
            traverse_with_leaf_observer(
                &mut txn,
                cache,
                prepared.kernel,
                traversal_request,
                &execution,
                &mut coop,
                &mut on_leaf,
            )
            .await?
        }
        None => {
            traverse(
                &mut txn,
                cache,
                prepared.kernel,
                traversal_request,
                &execution,
                &mut coop,
            )
            .await?
        }
    };
    #[cfg(not(feature = "benchmark"))]
    let traversal = traverse(
        &mut txn,
        cache,
        prepared.kernel,
        traversal_request,
        &execution,
        &mut coop,
    )
    .await?;
    context.checkpoint()?;

    let visited_partitions = traversal.visited_partitions();
    let visited_leaf_entries = traversal.visited_leaf_entries();
    let partition_budget_exhausted = traversal.partition_budget_exhausted();

    // Traversal already retains global rough top-M candidates; finalize
    // uniqueness and deterministic ordering before exact reranking.
    let selected = traversal.into_candidates().select()?;
    #[cfg(feature = "benchmark")]
    if let Some(obs) = observer {
        obs.on_rerank_candidates(&selected);
    }
    let approx_duration = approximate_started.elapsed();

    let reranking_started = Instant::now();
    let exact_query = prepared
        .kernel
        .exact_query_from_validated(&prepared.vector, prepared.exact_query_norm);
    let rerank = exact_rerank_validated(
        &mut txn,
        cache,
        enumeration.trees(),
        exact_query,
        selected,
        prepared.k,
        &mut coop,
        &|| context.checkpoint(),
    )
    .await?;
    let rerank_duration = reranking_started.elapsed();
    context.checkpoint()?;
    metrics::search_stage_finished(SearchStage::ApproximateSelection, approx_duration);
    metrics::search_stage_finished(SearchStage::ExactReranking, rerank_duration);

    let exact_rerank_candidates = rerank.exact_rerank_candidates();
    let outcome = SearchOutcome {
        hits: rerank.into_hits(),
        usage: SearchBudgetUsage {
            scanned_tree_keys: enumeration.scanned_tree_keys(),
            visited_partitions,
            visited_leaf_entries,
            exact_rerank_candidates,
        },
        exhausted: SearchBudgetExhaustion {
            scanned_tree_keys: enumeration.scanned_tree_key_budget_exhausted(),
            visited_partitions: partition_budget_exhausted,
        },
    };
    metrics::search_budget(&outcome.usage, &outcome.exhausted);
    Ok(outcome)
}

/// Opens one read transaction for a zero-Tree-Key index, batching the Manifest
/// and speculative root Header (`PartitionKey(1)`) in one two-key `batch_get`.
///
/// The Manifest is validated first via zero-allocation `memcmp` (falling back
/// to full decode on mismatch) so a dropped, dropping, building, or mismatched
/// index fails closed with the exact same error as [`open_validated_read`].
async fn open_zero_tree_key_search<'b, 'm, 'f, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    filter: &'f CompiledFilter,
) -> Result<(
    ReadLogicalTxn<'m, B::ReadTxn<'b>>,
    TreeKeyEnumeration<'f>,
    Option<PartitionHeader>,
)> {
    let mut raw = backend.begin_read().await?;
    let index = handle_manifest.logical_index_id();
    let tree_key = TreeKey::encode(&[], &[])?;
    let root = PartitionKey::ROOT;
    let keys = vec![
        keys::manifest_key(index).into(),
        keys::header_key(index, &tree_key, root).into(),
    ];
    let values = raw.batch_get(keys).await?;
    if values.len() != 2 {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    let manifest_raw = values.next().flatten();
    let header_raw = values.next().flatten();

    // Validate the persisted Manifest before decoding any data keys so
    // lifecycle errors (IndexNotFound / IndexDropping / IndexBuilding) and
    // identity mismatches take strict precedence over missing or corrupt data.
    validate_raw_active_manifest(manifest_raw, handle_manifest)?;

    let txn = ReadLogicalTxn::for_index(raw, handle_manifest);
    let Some(header_bytes) = header_raw else {
        return Ok((txn, TreeKeyEnumeration::empty(), None));
    };

    let codec = ValueCodec::for_index(handle_manifest);
    let prefetched_root = match codec.decode(
        &LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: root,
        },
        header_bytes,
    )? {
        PersistentValue::PartitionHeader(header) => Some(header),
        _ => return Err(Error::new(ErrorKind::Corruption)),
    };

    let enumeration = TreeKeyEnumeration::from_single_tree(tree_key, filter);
    Ok((txn, enumeration, prefetched_root))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use bytes::Bytes;
    use tokio_util::sync::CancellationToken;

    use crate::api::{
        Error, ErrorKind, IndexConfig, IndexName, LogicalIndexId, Metric, OperationOptions,
        PartitionKey, Result, RuntimeConfig, SearchBudgets, SearchRequest,
    };
    use crate::runtime::Runtime;
    use crate::runtime::routing_graph::RoutingExecution;
    use crate::search::CoopBudget;
    use crate::search::cache::PartitionCache;
    use crate::search::numeric::VectorKernel;
    use crate::search::rabitq::RaBitQ;
    use crate::search::rerank::exact_rerank_validated;
    use crate::search::traverse::{DEFAULT_LEAF_BEAM, TraversalRequest, traverse};
    use crate::storage::ReadLogicalTxn;
    use crate::storage::backend::{
        AdmissionBudget, Backend, Capabilities, HardLimits, ReadOps, ReadTxn, ScanLimits, ScanPage,
    };
    use crate::storage::keys::{self, KeyRange, LogicalKey, TreeKey};
    use crate::storage::test_support::{FailingTxn, MockReadTxn};
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, IndexNameEntry, LeafEntry, PartitionHeader, PartitionState,
        PersistentValue, ValueCodec, VectorRecord,
    };

    fn snapshot_items(
        manifest: &IndexManifest,
        kernel: &VectorKernel,
        tree_key: &TreeKey,
        epoch: u64,
        records: &[(&[u8], [f32; 2])],
        header_only: bool,
    ) -> Vec<(Vec<u8>, Vec<u8>)> {
        let index = manifest.logical_index_id();
        let codec = ValueCodec::for_index(manifest);
        let root = PartitionKey::ROOT;
        let mut items = vec![(
            keys::header_key(index, tree_key, root),
            codec
                .encode(&PersistentValue::PartitionHeader(
                    PartitionHeader::new(1, records.len() as u32, epoch, PartitionState::Ready)
                        .expect("header"),
                ))
                .expect("encode header"),
        )];
        if header_only {
            return items;
        }
        for &(id_bytes, vector) in records {
            let id = Bytes::copy_from_slice(id_bytes);
            let rotated = kernel.preprocess(&vector).expect("preprocess");
            let code = RaBitQ::quantize(&rotated).expect("rabitq");
            items.push((
                keys::leaf_entry_key(index, tree_key, root, &id).expect("leaf key"),
                codec
                    .encode(&PersistentValue::LeafEntry(LeafEntry::new(
                        id.clone(),
                        vec![],
                        code,
                    )))
                    .expect("encode leaf entry"),
            ));
            items.push((
                keys::record_key(index, &id).expect("record key"),
                codec
                    .encode(&PersistentValue::VectorRecord(VectorRecord::new(
                        id,
                        vector.to_vec(),
                        vec![],
                    )))
                    .expect("encode record"),
            ));
        }
        items
    }

    async fn run_on_snapshot(
        txn: &mut ReadLogicalTxn<'_, MockReadTxn>,
        cache: &PartitionCache,
        trees: &[TreeKey],
        kernel: &VectorKernel,
        routing: Arc<[f32]>,
        query_vec: &[f32],
        norm: f64,
    ) -> crate::search::rerank::ExactRerankOutcome {
        let execution = RoutingExecution::inline_for_tests(64 << 20);
        let mut coop = CoopBudget::new();
        let req = TraversalRequest::new(
            routing,
            trees,
            None,
            SearchBudgets::default(),
            DEFAULT_LEAF_BEAM,
        )
        .expect("request");
        let traversal = traverse(txn, cache, kernel, req, &execution, &mut coop)
            .await
            .expect("traverse");
        let selected = traversal.into_candidates().select().expect("select");
        let exact_query = kernel
            .metric_kernel()
            .exact_query_from_validated(query_vec, norm);
        exact_rerank_validated(
            txn,
            cache,
            trees,
            exact_query,
            selected,
            2,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("rerank")
    }

    #[tokio::test]
    async fn multi_snapshot_search_and_rerank_share_record_cache_without_staleness() {
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(7).expect("id"),
            IndexConfig::new(2, Metric::L2)
                .expect("config")
                .without_local_graph(),
            [9; 32],
        )
        .expect("manifest");
        let kernel = VectorKernel::new(2, Metric::L2, *manifest.rotation_seed()).expect("kernel");
        let tree_key = TreeKey::encode(&[], &[]).expect("empty tree key");
        let trees = [tree_key.clone()];
        let query_vec = [1.0_f32, 0.0];
        let (routing, norm) = kernel
            .preprocess_validated_query(&query_vec)
            .expect("query");
        let routing: Arc<[f32]> = Arc::from(routing);
        let cache = PartitionCache::new(1 << 20);

        let v1_records: &[(&[u8], [f32; 2])] = &[(b"r0", [1.0, 0.0]), (b"r1", [5.0, 0.0])];
        let v2_records: &[(&[u8], [f32; 2])] = &[(b"r0", [100.0, 0.0]), (b"r1", [5.0, 0.0])];

        // 1. Snapshot S2 (post-upsert epoch 11) runs FIRST and warms PartitionCache.
        let mut s2_cold = ReadLogicalTxn::for_index(
            MockReadTxn::new(snapshot_items(
                &manifest, &kernel, &tree_key, 11, v2_records, false,
            )),
            &manifest,
        );
        let outcome_s2_cold = run_on_snapshot(
            &mut s2_cold,
            &cache,
            &trees,
            &kernel,
            Arc::clone(&routing),
            &query_vec,
            norm,
        )
        .await;
        assert_eq!(outcome_s2_cold.hits()[0].id().as_ref(), b"r1");
        assert_eq!(outcome_s2_cold.hits()[0].distance(), 4.0);
        assert_eq!(outcome_s2_cold.hits()[1].id().as_ref(), b"r0");
        assert_eq!(outcome_s2_cold.hits()[1].distance(), 99.0);

        // 2. Historical snapshot S1 (pre-upsert epoch 10) runs against the SAME
        //    warm PartitionCache: misses epoch 11 without downgrading it, reads
        //    pre-upsert vector [1.0, 0.0] from S1, and returns distance 0.0.
        let mut s1 = ReadLogicalTxn::for_index(
            MockReadTxn::new(snapshot_items(
                &manifest, &kernel, &tree_key, 10, v1_records, false,
            )),
            &manifest,
        );
        let outcome_s1 = run_on_snapshot(
            &mut s1,
            &cache,
            &trees,
            &kernel,
            Arc::clone(&routing),
            &query_vec,
            norm,
        )
        .await;
        assert_eq!(outcome_s1.hits()[0].id().as_ref(), b"r0");
        assert_eq!(outcome_s1.hits()[0].distance(), 0.0);
        assert_eq!(outcome_s1.hits()[1].id().as_ref(), b"r1");
        assert_eq!(outcome_s1.hits()[1].distance(), 4.0);

        // 3. Another S2 query (epoch 11) against a header-only, scan-failing
        //    snapshot proves BOTH leaf body AND record cache survived S1 intact
        //    with zero leaf scans and zero record KV reads.
        let mut s2_warm = ReadLogicalTxn::for_index(
            MockReadTxn::new(snapshot_items(
                &manifest, &kernel, &tree_key, 11, v2_records, true,
            ))
            .with_failing_scans(),
            &manifest,
        );
        let outcome_s2_warm = run_on_snapshot(
            &mut s2_warm,
            &cache,
            &trees,
            &kernel,
            routing,
            &query_vec,
            norm,
        )
        .await;
        let raw = s2_warm.into_raw();
        assert_eq!(raw.scans, 0, "S2 leaf body must remain warm after S1");
        assert!(
            raw.batch_sizes.is_empty(),
            "S2 record cache must remain warm after S1"
        );
        assert_eq!(outcome_s2_warm.hits()[0].id().as_ref(), b"r1");
        assert_eq!(outcome_s2_warm.hits()[0].distance(), 4.0);
        assert_eq!(outcome_s2_warm.hits()[1].id().as_ref(), b"r0");
        assert_eq!(outcome_s2_warm.hits()[1].distance(), 99.0);
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum SearchFaultPoint {
        BeginRead,
        BatchGet,
        Scan,
    }

    #[derive(Default)]
    struct SearchFaultPlan {
        target: Option<SearchFaultPoint>,
        skip: usize,
        errors: VecDeque<ErrorKind>,
    }

    struct SearchFaultControls {
        begin_read_calls: AtomicUsize,
        active_reads: AtomicUsize,
        scan_calls: AtomicUsize,
        plan: Mutex<SearchFaultPlan>,
    }

    impl Default for SearchFaultControls {
        fn default() -> Self {
            Self {
                begin_read_calls: AtomicUsize::new(0),
                active_reads: AtomicUsize::new(0),
                scan_calls: AtomicUsize::new(0),
                plan: Mutex::new(SearchFaultPlan::default()),
            }
        }
    }

    impl SearchFaultControls {
        fn check(&self, point: SearchFaultPoint) -> Result<()> {
            let mut plan = self.plan.lock().expect("fault lock poisoned");
            if plan.target == Some(point) {
                if plan.skip > 0 {
                    plan.skip -= 1;
                    return Ok(());
                }
                if let Some(kind) = plan.errors.pop_front() {
                    return Err(Error::new(kind));
                }
            }
            Ok(())
        }
    }

    #[derive(Clone)]
    struct FaultingSearchBackend {
        data: Arc<BTreeMap<Vec<u8>, Vec<u8>>>,
        controls: Arc<SearchFaultControls>,
    }

    impl FaultingSearchBackend {
        fn seeded(manifest: &IndexManifest, records: &[(&[u8], [f32; 2])]) -> Self {
            let kernel =
                VectorKernel::new(2, Metric::L2, *manifest.rotation_seed()).expect("valid kernel");
            let tree_key = TreeKey::encode(&[], &[]).expect("empty tree key");
            let mut items = snapshot_items(manifest, &kernel, &tree_key, 1, records, false);
            let bootstrap = ValueCodec::bootstrap();
            items.push((
                keys::encode_key(&LogicalKey::IndexNameDirectory(
                    IndexName::new("docs").expect("valid name"),
                ))
                .expect("name key"),
                bootstrap
                    .encode(&PersistentValue::IndexNameEntry(IndexNameEntry::new(
                        manifest.logical_index_id(),
                    )))
                    .expect("encode name entry"),
            ));
            items.push((
                keys::manifest_key(manifest.logical_index_id()),
                bootstrap
                    .encode(&PersistentValue::IndexManifest(Box::new(manifest.clone())))
                    .expect("encode manifest"),
            ));
            Self {
                data: Arc::new(items.into_iter().collect()),
                controls: Arc::new(SearchFaultControls::default()),
            }
        }

        fn arm(&self, point: SearchFaultPoint, skip: usize, errors: Vec<ErrorKind>) {
            let mut plan = self.controls.plan.lock().expect("fault lock poisoned");
            plan.target = Some(point);
            plan.skip = skip;
            plan.errors = errors.into();
            self.controls.begin_read_calls.store(0, Ordering::Release);
            self.controls.scan_calls.store(0, Ordering::Release);
        }

        fn begin_read_calls(&self) -> usize {
            self.controls.begin_read_calls.load(Ordering::Acquire)
        }

        fn scan_calls(&self) -> usize {
            self.controls.scan_calls.load(Ordering::Acquire)
        }

        fn active_reads(&self) -> usize {
            self.controls.active_reads.load(Ordering::Acquire)
        }
    }

    struct FaultingSearchTxn<'a> {
        inner: MockReadTxn,
        controls: &'a SearchFaultControls,
    }

    impl Drop for FaultingSearchTxn<'_> {
        fn drop(&mut self) {
            self.controls.active_reads.fetch_sub(1, Ordering::AcqRel);
        }
    }

    impl ReadOps for FaultingSearchTxn<'_> {
        async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
            self.inner.get(key).await
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
            self.controls.check(SearchFaultPoint::BatchGet)?;
            self.inner.batch_get(keys).await
        }

        async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
            self.controls.check(SearchFaultPoint::Scan)?;
            self.controls.scan_calls.fetch_add(1, Ordering::AcqRel);
            self.inner.scan(range, limits).await
        }

        async fn batch_scan(
            &mut self,
            ranges: &[KeyRange],
            limits: ScanLimits,
        ) -> Result<Vec<ScanPage>> {
            self.controls.check(SearchFaultPoint::Scan)?;
            self.controls.scan_calls.fetch_add(1, Ordering::AcqRel);
            self.inner.batch_scan(ranges, limits).await
        }
    }

    impl ReadTxn for FaultingSearchTxn<'_> {}

    impl Backend for FaultingSearchBackend {
        type ReadTxn<'a>
            = FaultingSearchTxn<'a>
        where
            Self: 'a;

        type WriteTxn<'a>
            = FailingTxn
        where
            Self: 'a;

        fn hard_limits(&self) -> HardLimits {
            HardLimits {
                max_key_bytes: 1_024,
                max_value_bytes: 4_096,
            }
        }

        fn admission_budget(&self) -> AdmissionBudget {
            AdmissionBudget {
                max_mutations: 1_000,
                max_mutation_bytes: 1 << 20,
                mutation_key_overhead_bytes: 0,
            }
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                transactional_clear_range: false,
            }
        }

        async fn begin_read(&self) -> Result<Self::ReadTxn<'_>> {
            self.controls
                .begin_read_calls
                .fetch_add(1, Ordering::AcqRel);
            self.controls.check(SearchFaultPoint::BeginRead)?;
            // Enforce at most one live snapshot to prove failed attempts drop
            // their ReadTxn before the retry opens a fresh snapshot.
            let prev = self.controls.active_reads.fetch_add(1, Ordering::AcqRel);
            if prev > 0 {
                self.controls.active_reads.fetch_sub(1, Ordering::AcqRel);
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            Ok(FaultingSearchTxn {
                inner: MockReadTxn::new(
                    self.data
                        .iter()
                        .map(|(key, value)| (key.clone(), value.clone())),
                ),
                controls: self.controls.as_ref(),
            })
        }

        async fn begin_write(&self) -> Result<Self::WriteTxn<'_>> {
            Ok(FailingTxn)
        }
    }

    fn retry_test_manifest() -> IndexManifest {
        IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(11).expect("id"),
            IndexConfig::new(2, Metric::L2)
                .expect("config")
                .without_local_graph(),
            [5; 32],
        )
        .expect("manifest")
    }

    fn retry_test_runtime(
        backend: FaultingSearchBackend,
        attempts: u32,
        backoff: Duration,
    ) -> Runtime<FaultingSearchBackend> {
        Runtime::new(
            backend,
            RuntimeConfig::default()
                .with_maintenance(0, 1)
                .expect("maintenance")
                .with_attempts(attempts, attempts)
                .expect("attempts")
                .with_retry_backoff(backoff, backoff)
                .expect("backoff"),
        )
        .expect("runtime")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn search_retries_transient_abort_reusing_prepared_search_and_partition_cache() {
        let manifest = retry_test_manifest();
        let records: &[(&[u8], [f32; 2])] = &[(b"r0", [1.0, 0.0]), (b"r1", [5.0, 0.0])];
        let backend = FaultingSearchBackend::seeded(&manifest, records);
        let runtime = retry_test_runtime(backend.clone(), 3, Duration::from_nanos(1));
        let index = runtime.open_index("docs").await.expect("open index");

        // Skip startup batch_get (call 0) so attempt 1 scans and installs the
        // leaf body into PartitionCache, then aborts during exact reranking
        // (batch_get call 1). Attempt 2 hits PartitionCache with zero re-scan.
        backend.arm(
            SearchFaultPoint::BatchGet,
            1,
            vec![ErrorKind::RetryableAbort],
        );
        let outcome = index
            .search(SearchRequest::new([1.0_f32, 0.0], 2).expect("request"))
            .await
            .expect("search retries after rerank abort");
        assert_eq!(outcome.hits.len(), 2);
        assert_eq!(outcome.hits[0].id().as_ref(), b"r0");
        assert_eq!(outcome.hits[0].distance(), 0.0);
        assert_eq!(outcome.hits[1].id().as_ref(), b"r1");
        assert_eq!(outcome.hits[1].distance(), 4.0);
        assert_eq!(backend.begin_read_calls(), 2);
        assert_eq!(
            backend.scan_calls(),
            1,
            "leaf body cached before the abort must accelerate the retry"
        );
        assert_eq!(backend.active_reads(), 0);

        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn search_exhausts_persistent_abort_and_never_retries_backend() {
        let manifest = retry_test_manifest();
        let records: &[(&[u8], [f32; 2])] = &[(b"r0", [1.0, 0.0])];
        let backend = FaultingSearchBackend::seeded(&manifest, records);
        let runtime = retry_test_runtime(backend.clone(), 3, Duration::from_nanos(1));
        let index = runtime.open_index("docs").await.expect("open index");

        // Persistent RetryableAbort exhausts foreground_attempts (3).
        backend.arm(
            SearchFaultPoint::BeginRead,
            0,
            vec![ErrorKind::RetryableAbort; 10],
        );
        let err = index
            .search(SearchRequest::new([1.0_f32, 0.0], 1).expect("request"))
            .await
            .expect_err("persistent abort exhausts retries");
        assert_eq!(err.kind(), ErrorKind::ContentionExhausted);
        assert_eq!(backend.begin_read_calls(), 3);
        assert_eq!(backend.active_reads(), 0);

        // Backend error (such as FDB 1007 transaction_too_old) fails on attempt 1.
        for point in [
            SearchFaultPoint::BeginRead,
            SearchFaultPoint::BatchGet,
            SearchFaultPoint::Scan,
        ] {
            backend.arm(point, 0, vec![ErrorKind::Backend; 10]);
            let err = index
                .search(SearchRequest::new([1.0_f32, 0.0], 1).expect("request"))
                .await
                .expect_err("backend error must not retry");
            assert_eq!(err.kind(), ErrorKind::Backend, "point {point:?}");
            assert_eq!(backend.begin_read_calls(), 1, "point {point:?}");
            assert_eq!(backend.active_reads(), 0);
        }

        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn search_retry_honors_cancellation_and_deadline() {
        let manifest = retry_test_manifest();
        let records: &[(&[u8], [f32; 2])] = &[(b"r0", [1.0, 0.0])];
        let backend = FaultingSearchBackend::seeded(&manifest, records);
        let runtime = retry_test_runtime(backend.clone(), 8, Duration::from_secs(60));
        let index = runtime.open_index("docs").await.expect("open index");

        for deadline in [false, true] {
            let cancel = CancellationToken::new();
            let options = if deadline {
                OperationOptions::default()
                    .with_deadline(Instant::now() + Duration::from_millis(50))
            } else {
                OperationOptions::default().with_cancellation(cancel.clone())
            };
            backend.arm(
                SearchFaultPoint::BeginRead,
                0,
                vec![ErrorKind::RetryableAbort; 10],
            );
            let interrupt = async {
                while backend.begin_read_calls() == 0 {
                    tokio::task::yield_now().await;
                }
                if !deadline {
                    cancel.cancel();
                }
            };
            let (result, ()) = tokio::time::timeout(Duration::from_secs(2), async {
                tokio::join!(
                    index.search_with_control(
                        SearchRequest::new([1.0_f32, 0.0], 1).expect("request"),
                        options,
                    ),
                    interrupt,
                )
            })
            .await
            .expect("control interrupts search retry promptly");
            assert_eq!(
                result.expect_err("interrupted search fails").kind(),
                if deadline {
                    ErrorKind::DeadlineExceeded
                } else {
                    ErrorKind::Cancelled
                }
            );
            let attempts = backend.begin_read_calls();
            assert!((1..8).contains(&attempts), "attempts={attempts}");
            assert_eq!(backend.active_reads(), 0);
        }

        runtime.shutdown().await.expect("shutdown");
    }
}
