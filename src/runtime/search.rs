//! The public bounded approximate-search operation.
//!
//! One search runs over one consistent backend snapshot (design `search.md`
//! section 6 and ADR 0011): the persisted Active Manifest is validated and
//! bound, Tree Keys are enumerated under the scanned-key budget, every
//! eligible tree is traversed under the partition budget with
//! snapshot-validated cache reads, the global bounded rough-distance heap
//! retains the top-M candidates, and the survivors' vectors are served from
//! leaf-validated cache entries or batch-loaded from `VectorRecord`
//! keys and exactly reranked — all from the same snapshot.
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

#[cfg(feature = "benchmark")]
use crate::api::PartitionKey;
use crate::api::{
    Error, ErrorKind, Result, SearchBudgetExhaustion, SearchBudgetUsage, SearchBudgets,
    SearchOutcome, SearchRequest,
};
use crate::observe::labels::SearchStage;
use crate::observe::metrics;
use crate::search::CoopBudget;
use crate::search::cache::PartitionCache;
#[cfg(feature = "benchmark")]
use crate::search::candidates::LeafCandidate;
use crate::search::candidates::exact_rerank_capacity;
use crate::search::numeric::{MetricKernel, VectorKernel};
use crate::search::plan::{
    TreeKeyEnumeration, TreeKeyPlan, open_coalesced_enumeration, plan_tree_keys,
};
use crate::search::predicate::CompiledFilter;
use crate::search::rerank::exact_rerank_validated;
use crate::search::traverse::{LeafObserver, TraversalRequest, traverse};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{Backend, ReadOps, ScanLimits};
use crate::storage::keys::{self, TreeKey};
use crate::storage::tree_manifest;
use crate::storage::values::{
    IndexManifest, LeafCounter, PartitionHeader, StoredHeader, TreeManifest,
};

use super::OperationContext;
use super::lifecycle::RetryPolicy;
use super::reads::{retry_read, validate_raw_active_manifest};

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
/// in a single pass, resolves the effective Search Budgets and leaf beam width,
/// preprocesses the routing vector and Cosine exact-rerank norm once, validates and compiles the Filter Predicate into NNF in one pass, and
/// builds the Tree Key plan. Every captured input is immutable, so the
/// prepared artifacts stay valid for the snapshot that later revalidates the
/// same Manifest identity.
pub(crate) struct PreparedSearch {
    vector: Vec<f32>,
    k: usize,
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
        let budgets = SearchRequest::validate_shape(vector.len(), options, config, defaults)?;
        let rerank_capacity = exact_rerank_capacity(k);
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
/// exact leaf filtering and candidate selection, and exact Vector Record
/// loading and reranking — reads from the same snapshot within each attempt.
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
    let (mut txn, enumeration, prefetched_root_header) = match prepared
        .plan
        .as_ref()
        .map(|plan| (plan, plan.single_exact_key()))
    {
        None => {
            open_coalesced_search(
                backend,
                handle_manifest,
                None,
                &prepared.filter,
                context.root_hints(),
            )
            .await?
        }
        Some((_, Some(tree_key))) => {
            debug_assert!(prepared.budgets.scanned_tree_keys() >= 1);
            open_coalesced_search(
                backend,
                handle_manifest,
                Some(tree_key),
                &prepared.filter,
                context.root_hints(),
            )
            .await?
        }
        Some((plan, None)) => {
            // Coalesce Manifest validation with the first Tree Manifest
            // batch_get / batch_get_and_scan wave; enumeration still finishes
            // before traversal so budget use and specialization stay exact.
            let (txn, enumeration) = open_coalesced_enumeration(
                backend,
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
    let traversal_request = TraversalRequest {
        routing: &prepared.routing,
        trees: enumeration.trees(),
        roots: enumeration.roots(),
        predicates: enumeration.predicates(),
        prefetched_root_header,
        budgets: prepared.budgets,
        rerank_capacity: prepared.rerank_capacity,
        leaf_beam: prepared.leaf_beam,
    };
    #[cfg(feature = "benchmark")]
    let mut on_leaf = observer
        .as_deref_mut()
        .map(|obs| move |partition| obs.on_leaf(partition));
    #[cfg(feature = "benchmark")]
    let leaf_observer: LeafObserver<'_> = on_leaf
        .as_mut()
        .map(|on_leaf| on_leaf as &mut (dyn FnMut(PartitionKey) + Send));
    #[cfg(not(feature = "benchmark"))]
    let leaf_observer = LeafObserver::default();
    let traversal = traverse(
        &mut txn,
        cache,
        prepared.kernel,
        traversal_request,
        context.routing_working_bytes(),
        &|| context.checkpoint(),
        &mut coop,
        leaf_observer,
    )
    .await?;
    context.checkpoint()?;

    let visited_partitions = traversal.visited_partitions();
    let visited_leaf_entries = traversal.visited_leaf_entries();
    let partition_budget_exhausted = traversal.partition_budget_exhausted();

    // Traversal retains every certified candidate; finalize the set,
    // uniqueness, and deterministic ordering before exact reranking.
    let (selected, rerank_truncated) = traversal.into_candidates().select()?;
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
            exact_rerank_candidates: rerank_truncated,
        },
    };
    metrics::search_budget(&outcome.usage, &outcome.exhausted);
    Ok(outcome)
}

/// Opens one read transaction and coalesces Manifest validation with either
/// speculative root `[Header, LeafCounter]` prefetch (on a warm `RootHintCache`
/// hit or zero-Tree-Key default, reading zero `TreeManifest` keys in RTT 1) or
/// `TreeManifest` lookup (on a cold keyed cache miss).
///
/// Validates the persisted Manifest first via zero-allocation `memcmp`
/// (falling back to full decode on mismatch) so lifecycle errors
/// (`IndexNotFound` / `IndexBuilding`) and identity mismatches always take
/// strict precedence over missing or corrupt data keys. On a warm hint hit,
/// `StoredHeader::is_root()` proves `(hint_tree_id, hint_root)` is still the
/// active root (`header.is_root() == (partition == TreeManifest.root)` in every
/// committed snapshot); on a missing or non-root hinted Header (empty tree or
/// rare root-split flip), falls back to reading `TreeManifest` in the same
/// snapshot, updates `root_hints`, and fails closed on missing/stale root
/// authority.
async fn open_coalesced_search<'b, 'm, 'f, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    exact_tree_key: Option<&TreeKey>,
    filter: &'f CompiledFilter,
    root_hints: &super::root_hints::RootHintCache,
) -> Result<(
    ReadLogicalTxn<'m, B::ReadTxn<'b>>,
    TreeKeyEnumeration<'f>,
    Option<PartitionHeader>,
)> {
    let mut raw = backend.begin_read().await?;
    let index = handle_manifest.logical_index_id();
    let owned_empty;
    let tree_key = match exact_tree_key {
        None => {
            owned_empty = TreeKey::encode(&[], &[])?;
            &owned_empty
        }
        Some(tree_key) => tree_key,
    };
    let hint = root_hints.get(index, tree_key);
    let keys = match hint {
        Some((hint_tree_id, hint_root)) => vec![
            handle_manifest.manifest_key(),
            keys::header_key(index, hint_tree_id, hint_root).into(),
            keys::leaf_counter_key(index, hint_tree_id, hint_root).into(),
        ],
        None => vec![
            handle_manifest.manifest_key(),
            keys::tree_manifest_key(index, tree_key).into(),
        ],
    };
    let expected_len = keys.len();
    let values = raw.batch_get(keys).await?;
    if values.len() != expected_len {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    validate_raw_active_manifest(values.next().flatten(), handle_manifest)?;
    let mut txn = ReadLogicalTxn::for_index(raw, handle_manifest);

    if let Some((hint_tree_id, hint_root)) = hint {
        let header_bytes = values.next().flatten();
        let counter_bytes = values.next().flatten();
        let saw_hint_data = header_bytes.is_some() || counter_bytes.is_some();
        if let Some(header_bytes) = header_bytes {
            let stored = StoredHeader::decode_raw_for_partition(hint_root, header_bytes)?;
            if stored.is_root() {
                let counter = counter_bytes.map(LeafCounter::decode_raw).transpose()?;
                let header = stored.with_counter(counter)?;
                let enumeration = TreeKeyEnumeration::from_present_tree(
                    handle_manifest,
                    tree_key,
                    hint_tree_id,
                    hint_root,
                    filter,
                )?;
                let prefetched = (!enumeration.trees().is_empty()).then_some(header);
                return Ok((txn, enumeration, prefetched));
            }
        }
        // Fallback in the same snapshot: empty index, absent exact tree key,
        // or rare root-split flip where `hint_root` is no longer the root.
        let Some(tree_manifest) =
            tree_manifest::read_tree_manifest_with(&mut txn, index, tree_key).await?
        else {
            if saw_hint_data {
                return Err(Error::new(ErrorKind::Corruption));
            }
            return Ok((txn, TreeKeyEnumeration::empty(), None));
        };
        let actual_tree_id = tree_manifest.tree_id();
        let actual_root = tree_manifest.root();
        let enumeration = TreeKeyEnumeration::from_present_tree(
            handle_manifest,
            tree_key,
            actual_tree_id,
            actual_root,
            filter,
        )?;
        if enumeration.trees().is_empty() {
            return Ok((txn, enumeration, None));
        }
        if (actual_tree_id, actual_root) == (hint_tree_id, hint_root) {
            // `TreeManifest` still names `(hint_tree_id, hint_root)`, yet its
            // Header was missing or not marked as a root in this same snapshot.
            return Err(Error::new(ErrorKind::Corruption));
        }
        root_hints.note(index, tree_key, actual_tree_id, actual_root);
        return Ok((txn, enumeration, None));
    }

    let Some(tree_manifest_bytes) = values.next().flatten() else {
        return Ok((txn, TreeKeyEnumeration::empty(), None));
    };
    let tree_manifest = TreeManifest::decode_raw_for_index(handle_manifest, tree_manifest_bytes)?;
    let actual_tree_id = tree_manifest.tree_id();
    let actual_root = tree_manifest.root();
    let enumeration = TreeKeyEnumeration::from_present_tree(
        handle_manifest,
        tree_key,
        actual_tree_id,
        actual_root,
        filter,
    )?;
    if !enumeration.trees().is_empty() {
        root_hints.note(index, tree_key, actual_tree_id, actual_root);
    }
    Ok((txn, enumeration, None))
}
