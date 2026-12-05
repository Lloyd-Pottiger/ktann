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
//! zero storage reads. For zero-Tree-Key indexes and single-Tree-Key exact
//! plans, Manifest validation, Tree Manifest validation (when present), and
//! root Header prefetch coalesce into one startup `batch_get` while still
//! validating the Manifest first.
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
    routing: Box<[f32]>,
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
        let (budgets, routing_mode, ef_search) =
            SearchRequest::validate_shape(vector.len(), options, config, defaults)?;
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
            routing,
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
    retry_read(&context.options, retry, || async move {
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
        Some(plan) => match plan.single_exact_key() {
            Some(tree_key) => {
                debug_assert!(prepared.budgets.scanned_tree_keys() >= 1);
                open_single_tree_key_search(backend, handle_manifest, tree_key, &prepared.filter)
                    .await?
            }
            None => {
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
        },
    };
    context.checkpoint()?;

    let mut coop = CoopBudget::new();
    let traversal_request = TraversalRequest::new(
        &prepared.routing,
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
    let tree_key = TreeKey::encode(&[], &[])?;
    let root_header_key = handle_manifest
        .zero_tree_root_header_key()
        .ok_or_else(|| Error::new(ErrorKind::Backend))?;
    let keys = vec![handle_manifest.manifest_key(), root_header_key];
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

    let prefetched_root = Some(PartitionHeader::decode_raw(header_bytes)?);

    let enumeration = TreeKeyEnumeration::from_single_tree(tree_key, filter);
    Ok((txn, enumeration, prefetched_root))
}

/// Opens one read transaction for a single-Tree-Key `ExactKeys([tree_key])`
/// plan, coalescing `[Manifest, TreeManifest(tree_key), RootHeader(tree_key)]`
/// into one three-key `batch_get`.
///
/// Validates the Manifest first so lifecycle errors take strict precedence,
/// returns an empty enumeration with `scanned_tree_keys = 0` when the
/// `TreeManifest` is absent, decodes and validates `TreeManifest` and
/// `RootHeader` fail-closed when present, and preserves exact specialization
/// and `scanned_tree_keys` accounting.
async fn open_single_tree_key_search<'b, 'm, 'f, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    tree_key: &TreeKey,
    filter: &'f CompiledFilter,
) -> Result<(
    ReadLogicalTxn<'m, B::ReadTxn<'b>>,
    TreeKeyEnumeration<'f>,
    Option<PartitionHeader>,
)> {
    let mut raw = backend.begin_read().await?;
    let index = handle_manifest.logical_index_id();
    let keys = vec![
        handle_manifest.manifest_key(),
        keys::tree_manifest_key(index, tree_key).into(),
        keys::header_key(index, tree_key, PartitionKey::ROOT).into(),
    ];
    let values = raw.batch_get(keys).await?;
    if values.len() != 3 {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    let manifest_raw = values.next().flatten();
    let tree_manifest_raw = values.next().flatten();
    let header_raw = values.next().flatten();

    // Validate the persisted Manifest before decoding any TreeManifest or
    // PartitionHeader so lifecycle errors take strict precedence.
    validate_raw_active_manifest(manifest_raw, handle_manifest)?;

    let txn = ReadLogicalTxn::for_index(raw, handle_manifest);
    let Some(tree_manifest_bytes) = tree_manifest_raw else {
        return Ok((txn, TreeKeyEnumeration::empty(), None));
    };
    let PersistentValue::TreeManifest(_) = ValueCodec::for_index(handle_manifest).decode(
        &LogicalKey::TreeManifest {
            index,
            tree_key: tree_key.clone(),
        },
        tree_manifest_bytes,
    )?
    else {
        return Err(Error::new(ErrorKind::Corruption));
    };

    let enumeration =
        TreeKeyEnumeration::from_single_exact_tree(handle_manifest, tree_key.clone(), filter)?;
    let prefetched_root = if enumeration.trees().is_empty() {
        None
    } else {
        let header_bytes = header_raw.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        Some(PartitionHeader::decode_raw(header_bytes)?)
    };
    Ok((txn, enumeration, prefetched_root))
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use crate::api::{IndexConfig, LogicalIndexId, Metric, PartitionKey, SearchBudgets};
    use crate::runtime::routing_graph::RoutingExecution;
    use crate::search::CoopBudget;
    use crate::search::cache::PartitionCache;
    use crate::search::numeric::VectorKernel;
    use crate::search::rabitq::RaBitQ;
    use crate::search::rerank::exact_rerank_validated;
    use crate::search::traverse::{DEFAULT_LEAF_BEAM, TraversalRequest, traverse};
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys::{self, TreeKey};
    use crate::storage::test_support::MockReadTxn;
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, LeafEntry, PartitionHeader, PartitionState, PersistentValue,
        ValueCodec, VectorRecord,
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
        routing: &[f32],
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
            &routing,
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
        let outcome_s1 =
            run_on_snapshot(&mut s1, &cache, &trees, &kernel, &routing, &query_vec, norm).await;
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
            &routing,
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
}
