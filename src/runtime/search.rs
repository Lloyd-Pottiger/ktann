//! The public bounded approximate-search operation.
//!
//! One search runs over one consistent backend snapshot (design `search.md`
//! section 6 and ADR 0011): the persisted Active Manifest is validated and
//! bound, Tree Keys are enumerated under the scanned-key budget, every
//! eligible tree is traversed under the partition budget with
//! snapshot-validated cache reads, the merged candidates pass global overlap
//! selection, and the survivors' Vector Records are batch-loaded and exactly
//! reranked — all from the same snapshot.
//!
//! Request validation, query preprocessing, predicate NNF compilation, and Tree
//! Key planning are pure functions of the handle's immutable Manifest and run
//! in a single pass before foreground admission in [`PreparedSearch`]. An
//! unsatisfiable filter or empty Tree Key plan returns an empty outcome with
//! zero storage reads. For zero-Tree-Key indexes, Manifest validation, empty
//! Tree Manifest lookup, and root Header prefetch coalesce into one `batch_get`
//! while still validating the Manifest first.
//!
//! The response reports the actual budget usage and every exhausted dimension.
//! Success deliberately makes no exact-global-top-k, completeness,
//! continuation, or monotonic-across-budgets guarantee.

use std::sync::Arc;
use std::time::Instant;

use crate::api::{
    Error, ErrorKind, PartitionKey, Result, SearchBudgetExhaustion, SearchBudgetUsage,
    SearchBudgets, SearchOptions, SearchOutcome, SearchRequest,
};
use crate::observe::labels::SearchStage;
use crate::observe::metrics;
use crate::search::CoopBudget;
use crate::search::cache::PartitionCache;
use crate::search::candidates::LeafCandidate;
use crate::search::numeric::{MetricKernel, VectorKernel};
use crate::search::plan::{
    EnumeratedTree, TreeKeyEnumeration, TreeKeyPlan, TreePredicates, enumerate_tree_keys,
    plan_tree_keys,
};
use crate::search::predicate::CompiledFilter;
use crate::search::rerank::exact_rerank_validated;
use crate::search::traverse::{TraversalRequest, traverse_with_leaf_observer};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{Backend, ReadOps, ScanLimits};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::values::{IndexManifest, PartitionHeader, PersistentValue, ValueCodec};

use super::OperationContext;
use super::reads::{open_validated_read, opened_manifest};

/// The page bounds for Tree Manifest directory enumeration.
///
/// The scanned Tree Key budget bounds the whole enumeration; these bounds
/// only keep one directory page small. Manifest keys and values are fixed
/// small records, so a 1 MiB page never truncates a legal item.
const DIRECTORY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 256,
    byte_limit: 1_024 * 1_024,
};

/// Zero-cost observation hooks for untimed search diagnostics.
///
/// Production search instantiates [`search_with_observer`] with
/// [`NoopObserver`], which monomorphizes away completely without locks,
/// allocations, or feature-gated struct fields.
pub(crate) trait SearchObserver {
    /// Called after one Leaf Partition body is scanned.
    fn on_leaf(&mut self, _partition: PartitionKey) {}

    /// Called with the bounded rough-distance pool before overlap selection.
    fn on_global_candidates(&mut self, _candidates: &[LeafCandidate]) {}

    /// Called with the overlap-selected candidates sent to exact reranking.
    fn on_rerank_candidates(&mut self, _candidates: &[LeafCandidate]) {}
}

/// Zero-sized production observer whose hooks compile out completely.
struct NoopObserver;

impl SearchObserver for NoopObserver {}

/// A validated search request prepared for snapshot execution.
///
/// Construction validates the request against the handle's immutable Manifest
/// in a single pass, resolves the effective Search Budgets, preprocesses the
/// routing vector and Cosine exact-rerank norm once, compiles the Filter
/// Predicate into NNF without cloning the AST, and builds the Tree Key plan.
/// Every captured input is immutable, so the prepared artifacts stay valid for
/// the snapshot that later revalidates the same Manifest identity.
pub(crate) struct PreparedSearch {
    vector: Arc<[f32]>,
    k: usize,
    options: SearchOptions,
    budgets: SearchBudgets,
    leaf_beam: u32,
    kernel: MetricKernel,
    exact_query_norm: f64,
    routing: Arc<[f32]>,
    filter: CompiledFilter,
    plan: TreeKeyPlan,
}

impl PreparedSearch {
    /// Validates and compiles one search request for `manifest` using the
    /// cached `kernel` in a single pass.
    pub(crate) fn new(
        manifest: &IndexManifest,
        kernel: &VectorKernel,
        defaults: SearchBudgets,
        request: SearchRequest,
    ) -> Result<Self> {
        let config = manifest.config();
        let (vector, k, predicate, options) = request.into_parts();
        // Vector finiteness and `1..=MAX_K` are guaranteed by
        // `SearchRequest::new`; only index-dependent invariants remain.
        if vector.len() != config.dimension() {
            return Err(Error::invalid_argument());
        }
        options.validate_routing_for_index(config.local_graph().is_some())?;
        let budgets = options.resolve(defaults, k)?;
        let filter = match predicate {
            Some(predicate) => CompiledFilter::compile(predicate, manifest)?,
            None => CompiledFilter::MatchAll,
        };
        let leaf_beam = options.resolved_leaf_beam_size();
        let (routing, exact_query_norm) = kernel.preprocess_validated_query(&vector)?;
        let plan = plan_tree_keys(manifest, &filter)?;
        Ok(Self {
            vector,
            k,
            options,
            budgets,
            leaf_beam,
            kernel: kernel.metric_kernel(),
            exact_query_norm,
            routing: Arc::from(routing),
            filter,
            plan,
        })
    }
}

/// Runs one prepared search against one consistent backend snapshot.
///
/// Every stage — Manifest validation, Tree Key enumeration, traversal with
/// synopsis pruning and candidate selection, and exact Vector Record loading
/// and reranking — reads from the same snapshot. Cancellation and deadline
/// are checked between stages; a search never commits, so a cancelled or
/// expired operation is simply an error.
///
/// The second return value is the traversal's demand-driven maintenance
/// discovery: visited partitions in a split or merge state and
/// threshold-crossing `Ready` partitions, which the caller offers to the
/// Runtime's Fixup queue after success.
pub(crate) async fn search<B: Backend>(
    context: &mut OperationContext<B>,
    cache: &PartitionCache,
    handle_manifest: &IndexManifest,
    prepared: PreparedSearch,
) -> Result<(SearchOutcome, Vec<(TreeKey, PartitionKey)>)> {
    search_with_observer(context, cache, handle_manifest, prepared, &mut NoopObserver).await
}

/// Runs one prepared search against one consistent backend snapshot while
/// notifying `observer` at leaf, global-pool, and rerank-selection boundaries.
pub(crate) async fn search_with_observer<B: Backend, O: SearchObserver>(
    context: &mut OperationContext<B>,
    cache: &PartitionCache,
    handle_manifest: &IndexManifest,
    prepared: PreparedSearch,
    observer: &mut O,
) -> Result<(SearchOutcome, Vec<(TreeKey, PartitionKey)>)> {
    context.checkpoint()?;
    if matches!(prepared.filter, CompiledFilter::Unsatisfiable) || prepared.plan.is_empty() {
        let outcome = SearchOutcome::default();
        metrics::search_budget(&outcome.usage, &outcome.exhausted);
        return Ok((outcome, Vec::new()));
    }

    let backend = context.backend();
    let approximate_started = Instant::now();
    let (mut txn, enumeration, prefetched_root_header) =
        if handle_manifest.config().tree_key_fields().is_empty() {
            open_zero_tree_key_search(backend.as_ref(), handle_manifest, prepared.filter).await?
        } else {
            let mut txn = open_validated_read(backend.as_ref(), handle_manifest).await?;
            context.checkpoint()?;
            // Bounded Tree Key enumeration finishes before traversal so budget
            // use and per-tree predicate specialization are deterministic.
            let enumeration = enumerate_tree_keys(
                &mut txn,
                handle_manifest,
                &prepared.plan,
                prepared.filter,
                prepared.budgets.scanned_tree_keys(),
                DIRECTORY_SCAN_LIMITS,
                &|| context.checkpoint(),
            )
            .await?;
            (txn, enumeration, None)
        };
    context.checkpoint()?;

    // Resolve Auto routing after per-tree specialization so pure Tree Key
    // filters (which collapse to `MatchAll`) still use local HNSW routing on
    // graph indexes while residual leaf filters use filtered Exact continuation.
    let routing_mode = prepared.options.resolve_routing_mode(
        handle_manifest.config().local_graph().is_some(),
        enumeration.predicates().has_leaf_predicate(),
    )?;
    let (shared_predicate, tree_predicates) = match enumeration.predicates() {
        TreePredicates::None => (None, None),
        TreePredicates::Shared(predicate) => (Some(predicate), None),
        TreePredicates::PerTree(predicates) => (None, Some(predicates.as_slice())),
    };

    let mut coop = CoopBudget::new();
    let traversal_request = TraversalRequest::new(
        Arc::clone(&prepared.routing),
        enumeration.trees(),
        shared_predicate,
        prepared.budgets,
        prepared.leaf_beam,
    )?
    .with_tree_predicates(tree_predicates)
    .with_prefetched_root_header(prefetched_root_header)
    .with_routing_mode(routing_mode);
    let execution = context.search_execution();
    let mut traversal = traverse_with_leaf_observer(
        &mut txn,
        cache,
        prepared.kernel,
        traversal_request,
        &execution,
        &mut coop,
        &mut |partition| observer.on_leaf(partition),
    )
    .await?;
    context.checkpoint()?;

    let maintenance = traversal.take_maintenance();
    let visited_partitions = traversal.visited_partitions();
    let visited_leaf_entries = traversal.visited_leaf_entries();
    let partition_budget_exhausted = traversal.partition_budget_exhausted();

    // Traversal already retains global rough top-budget candidates. The final
    // bounded interval pass excludes clearly noncompetitive exact reads.
    let candidates = traversal.into_candidates();
    observer.on_global_candidates(candidates.candidates());
    let (mut selected, rerank_budget_exhausted) = candidates.select(prepared.k)?;
    // Request compaction of spare traversal capacity before allocating rerank buffers.
    selected.shrink_to_fit();
    observer.on_rerank_candidates(&selected);
    metrics::search_stage_finished(
        SearchStage::ApproximateSelection,
        approximate_started.elapsed(),
    );

    let reranking_started = Instant::now();
    let exact_query = prepared
        .kernel
        .exact_query_from_validated(&prepared.vector, prepared.exact_query_norm);
    let rerank = exact_rerank_validated(
        &mut txn,
        exact_query,
        selected,
        prepared.k,
        &mut coop,
        &|| context.checkpoint(),
    )
    .await?;
    metrics::search_stage_finished(SearchStage::ExactReranking, reranking_started.elapsed());
    context.checkpoint()?;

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
            exact_rerank_candidates: rerank_budget_exhausted,
        },
    };
    metrics::search_budget(&outcome.usage, &outcome.exhausted);
    Ok((outcome, maintenance))
}

/// Opens one read transaction for a zero-Tree-Key index, batching the Manifest,
/// empty Tree Manifest, and speculative root Header (`PartitionKey(1)`) in one
/// `batch_get`.
///
/// The Manifest is always decoded and validated first so a dropped, dropping,
/// building, or mismatched index fails closed with the exact same error as
/// [`open_validated_read`].
async fn open_zero_tree_key_search<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    filter: CompiledFilter,
) -> Result<(
    ReadLogicalTxn<'m, B::ReadTxn<'b>>,
    TreeKeyEnumeration,
    Option<PartitionHeader>,
)> {
    let mut raw = backend.begin_read().await?;
    let index = handle_manifest.logical_index_id();
    let tree_key = TreeKey::encode(&[], &[])?;
    let root = PartitionKey::new(1)?;
    let keys = vec![
        keys::manifest_key(index).into(),
        keys::tree_manifest_key(index, &tree_key).into(),
        keys::header_key(index, &tree_key, root).into(),
    ];
    let values = raw.batch_get(keys).await?;
    if values.len() != 3 {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    let manifest_raw = values.next().flatten();
    let tree_raw = values.next().flatten();
    let header_raw = values.next().flatten();

    // Validate the persisted Manifest before decoding any data keys so
    // lifecycle errors (IndexNotFound / IndexDropping / IndexBuilding) and
    // identity mismatches take strict precedence over missing or corrupt data.
    let manifest_value = manifest_raw
        .map(|bytes| ValueCodec::bootstrap().decode(&LogicalKey::Manifest(index), bytes))
        .transpose()?;
    opened_manifest(manifest_value, handle_manifest)?;

    let txn = ReadLogicalTxn::for_index(raw, handle_manifest);
    let Some(tree_bytes) = tree_raw else {
        return Ok((txn, TreeKeyEnumeration::empty(), None));
    };

    let codec = ValueCodec::for_index(handle_manifest);
    let tree_manifest = match codec.decode(
        &LogicalKey::TreeManifest {
            index,
            tree_key: tree_key.clone(),
        },
        tree_bytes,
    )? {
        PersistentValue::TreeManifest(manifest) => manifest,
        _ => return Err(Error::new(ErrorKind::Corruption)),
    };
    let prefetched_root = if tree_manifest.root() == root {
        let header_bytes = header_raw.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        match codec.decode(
            &LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: root,
            },
            header_bytes,
        )? {
            PersistentValue::PartitionHeader(header) => Some(header),
            _ => return Err(Error::new(ErrorKind::Corruption)),
        }
    } else {
        None
    };

    let enumeration =
        TreeKeyEnumeration::from_single_tree(EnumeratedTree::new(tree_key, tree_manifest), filter);
    Ok((txn, enumeration, prefetched_root))
}
