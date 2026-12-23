//! The public handle to one Active Logical Index.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::Bytes;

use crate::maintenance::mutation;
use crate::observe::labels::Operation;
use crate::runtime::{OperationContext, RuntimeHandle};
use crate::runtime::{lifecycle, reads, search, verify};
use crate::storage::backend::Backend;
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexLifecycle, IndexManifest};

use super::operation::validate_mutations_for_precision;
use super::{
    Error, ErrorKind, GetOptions, IndexConfig, IndexName, LogicalIndexId, Mutation,
    MutationOutcome, OperationOptions, PartitionKey, Record, Result, SearchOutcome, SearchRequest,
    StoredRecord, UpsertResult, Value, VerifyOptions, VerifyReport, VerifyShardRange,
    VerifyShardSummary, validate_id, validate_ids,
};

/// A cheap cloneable handle to one Active Logical Index.
///
/// The handle retains the owning Runtime and the exact Index Manifest opened
/// by [`Runtime::create_index`](crate::runtime::Runtime::create_index) or
/// [`Runtime::open_index`](crate::runtime::Runtime::open_index). It never
/// retargets to a newer Logical Index created under the same Index Name.
pub struct Index<B: Backend> {
    runtime: Arc<RuntimeHandle<B>>,
    name: IndexName,
    manifest: Arc<IndexManifest>,
    /// Set by the first operation, on this handle or a clone, that found the
    /// index dropped, so that only that one releases the Runtime's resources.
    dropped: Arc<AtomicBool>,
    /// Deadline and cancellation applied to every operation on this handle.
    operation: OperationOptions,
}

impl<B: Backend> Index<B> {
    pub(crate) fn new(
        runtime: Arc<RuntimeHandle<B>>,
        name: IndexName,
        manifest: IndexManifest,
    ) -> Result<Self> {
        Self::new_with_maintenance_scan(runtime, name, manifest, false)
    }

    pub(crate) fn new_with_maintenance_scan(
        runtime: Arc<RuntimeHandle<B>>,
        name: IndexName,
        manifest: IndexManifest,
        scan_now: bool,
    ) -> Result<Self> {
        match manifest.lifecycle() {
            IndexLifecycle::Active => {}
            IndexLifecycle::Building => return Err(Error::new(ErrorKind::IndexBuilding)),
        }
        let manifest = Arc::new(manifest);
        runtime.inner.index_opened(&name, &manifest, scan_now);
        Ok(Self {
            runtime,
            name,
            manifest,
            dropped: Arc::default(),
            operation: OperationOptions::default(),
        })
    }

    /// Returns a handle whose every operation runs under `operation`
    /// (deadline and cancellation); the original handle is unchanged.
    ///
    /// Clones of the returned handle keep the same control. Handles that
    /// operations return, such as an `Index` from
    /// `open_index`, start with default control.
    #[must_use]
    pub fn with_operation(&self, operation: OperationOptions) -> Self {
        Self {
            operation,
            ..self.clone()
        }
    }

    /// Returns the caller-chosen Index Name used to open this handle.
    #[must_use]
    pub fn name(&self) -> &IndexName {
        &self.name
    }

    /// Returns the never-reused Logical Index ID.
    #[must_use]
    pub fn logical_index_id(&self) -> LogicalIndexId {
        self.manifest.logical_index_id()
    }

    /// Returns the immutable Index Manifest configuration.
    #[must_use]
    pub fn config(&self) -> &IndexConfig {
        self.manifest.config()
    }

    /// Inserts one Vector Record only when its Record ID is absent.
    ///
    /// The record is validated against this index's immutable configuration
    /// before any storage work. The atomic commit installs the Vector Record,
    /// its Record Location, the routed Leaf Entry, and every affected exact
    /// count together; an existing Record ID fails with
    /// [`ErrorKind::RecordAlreadyExists`]. A retryable topology or write
    /// conflict restarts the whole operation from a fresh snapshot under the
    /// Runtime's bounded contention policy, and a commit of unknown outcome is
    /// returned as [`ErrorKind::CommitOutcomeUnknown`] without a retry.
    pub async fn insert(&self, record: Record) -> Result<()> {
        match self
            .run_single_mutation(Operation::Insert, Mutation::Insert(record))
            .await?
        {
            MutationOutcome::Inserted => Ok(()),
            _ => Err(Error::new(ErrorKind::Backend)),
        }
    }

    /// Creates or fully replaces one Vector Record, last-write-wins.
    ///
    /// The returned [`UpsertResult`] reports whether an existing Vector Record
    /// was replaced. Replacement is an atomic move: a changed Tree Key or a
    /// newly routed leaf relocates the Leaf Entry in the same commit, `None`
    /// payload deletes an old payload, and `Some(empty)` stores an empty
    /// payload, which stays distinct from absence. Validation, retry, and
    /// commit-outcome behavior match [`insert`](Self::insert).
    pub async fn upsert(&self, record: Record) -> Result<UpsertResult> {
        match self
            .run_single_mutation(Operation::Upsert, Mutation::Upsert(record))
            .await?
        {
            MutationOutcome::Upserted { replaced: true } => Ok(UpsertResult::Replaced),
            MutationOutcome::Upserted { replaced: false } => Ok(UpsertResult::Created),
            _ => Err(Error::new(ErrorKind::Backend)),
        }
    }

    /// Idempotently deletes one Vector Record by Record ID.
    ///
    /// Returns whether a Vector Record existed. Delete follows the exact
    /// stored Record Location and atomically removes the record, location,
    /// Leaf Entry, and any Opaque Payload. Validation, retry, and
    /// commit-outcome behavior match [`insert`](Self::insert).
    pub async fn delete(&self, id: Bytes) -> Result<bool> {
        match self
            .run_single_mutation(Operation::Delete, Mutation::Delete(id))
            .await?
        {
            MutationOutcome::Deleted { existed } => Ok(existed),
            _ => Err(Error::new(ErrorKind::Backend)),
        }
    }

    /// Applies one atomic mutation batch.
    ///
    /// A nonempty batch is one atomic transaction and is never split: every
    /// mutation commits or none does. Outcomes correspond to inputs in order.
    /// Validation of the whole batch completes before storage work; duplicate
    /// Record IDs are invalid. An empty batch succeeds with an empty result.
    /// Any item failure returns one operation error carrying the input
    /// position and no partial outcomes. Retry and commit-outcome behavior
    /// match [`insert`](Self::insert).
    pub async fn batch_mutate(&self, mut mutations: Vec<Mutation>) -> Result<Vec<MutationOutcome>> {
        self.validate(&mut mutations)?;
        if mutations.is_empty() {
            return Ok(Vec::new());
        }
        self.run_mutations(Operation::BatchMutate, mutations).await
    }

    /// Runs one bounded approximate search over one consistent snapshot.
    ///
    /// The request is validated against this index's immutable configuration
    /// before admission: the vector dimension must match,
    /// the Filter Predicate must be schema-correct, and the effective Search
    /// Budgets resolve from the Runtime defaults and the request overrides
    /// within hard caps. Search derives an engine-owned exact-rerank candidate
    /// pool capacity from `k` (see design `search.md` section 6). Manifest
    /// validation, Tree Key enumeration, traversal, filtering, Vector Record
    /// loading, and exact reranking then read from one consistent backend
    /// snapshot, while partition bodies and leaf validated record vectors are
    /// served by the Runtime's snapshot-validated Partition Cache.
    ///
    /// The outcome reports ordered exact-distance hits, actual budget usage,
    /// and every budget dimension that prevented eligible work. Success may return fewer than `k` hits and
    /// deliberately makes no exact-global-top-k, completeness, continuation,
    /// or monotonic-across-budgets guarantee: resubmitting the same request
    /// with larger caller-controlled traversal budgets asks for more work
    /// without promising a superset of earlier hits. Exact-rerank sizing
    /// remains engine-owned for `k`. A transient
    /// [`ErrorKind::RetryableAbort`] restarts the search on a fresh snapshot
    /// under the Runtime's bounded retry policy without repeating query
    /// preparation, whereas snapshot expiry surfaces directly as
    /// [`ErrorKind::Backend`]. Cancellation and deadline apply to the
    /// whole operation; search never commits, so they surface as errors, never
    /// partial state.
    pub async fn search(&self, request: SearchRequest) -> Result<SearchOutcome> {
        let prepared = self.prepare_search(request)?;
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        // Search is strictly read-only: pending Structure Maintenance is
        // tracked by persisted `MaintenanceHint` keys and Foreground Mutations.
        self.run_context_read_inline(Operation::Search, async |context| {
            search::search(context, &self.manifest, prepared, retry).await
        })
        .await
    }

    /// Shares validation and preprocessing across production and diagnostic
    /// search entry points.
    pub(crate) fn prepare_search(&self, request: SearchRequest) -> Result<search::PreparedSearch> {
        let config = self.runtime.inner.config();
        let kernel = self.manifest.vector_kernel()?;
        search::PreparedSearch::new(
            &self.manifest,
            kernel,
            config.default_search_budgets(),
            config.default_leaf_beam_size(),
            request,
        )
    }

    /// Returns a cloned handle to this index's immutable opened Manifest.
    #[cfg(test)]
    pub(crate) fn manifest_arc(&self) -> Arc<IndexManifest> {
        Arc::clone(&self.manifest)
    }

    /// Borrows this index's immutable opened Manifest.
    #[cfg(feature = "benchmark")]
    pub(crate) fn manifest(&self) -> &IndexManifest {
        &self.manifest
    }

    /// Executes a read-only operation under this handle's operation control
    /// with a stack-owned [`OperationContext`] observed under this index's
    /// identity.
    pub(crate) async fn run_context_read_inline<T>(
        &self,
        operation: Operation,
        work: impl AsyncFnOnce(&OperationContext<B>) -> Result<T>,
    ) -> Result<T> {
        self.runtime
            .inner
            .run_context_read_inline(
                operation,
                Some(self.manifest.logical_index_id()),
                self.operation.clone(),
                work,
            )
            .await
            .inspect_err(|error| self.release_if_dropped(error))
    }

    /// Executes a non-offloading read-only operation under this handle's
    /// operation control, borrowing `&B` and observed under this index's
    /// identity.
    pub(crate) async fn run_borrowed_read_inline<T>(
        &self,
        operation: Operation,
        work: impl AsyncFnOnce(&B, &OperationOptions) -> Result<T>,
    ) -> Result<T> {
        self.runtime
            .inner
            .run_borrowed_read_inline(
                operation,
                Some(self.manifest.logical_index_id()),
                self.operation.clone(),
                work,
            )
            .await
            .inspect_err(|error| self.release_if_dropped(error))
    }

    /// Releases what the Runtime holds for this index once an operation finds
    /// its Index Manifest absent, which proves that it was dropped.
    fn release_if_dropped(&self, error: &Error) {
        if error.kind() == ErrorKind::IndexNotFound && !self.dropped.swap(true, Ordering::Relaxed) {
            self.runtime
                .inner
                .release_dropped_index(self.manifest.logical_index_id());
        }
    }

    /// Runs one bounded, read-only verification of this index.
    ///
    /// The audit validates the persisted Active Manifest and streams the
    /// index-owned keyspace in `O(1)` record-ledger memory: canonical
    /// encodings, tree reachability and unique incoming references, exact
    /// Header counts and legal transition references, `O(1)`-RAM streaming
    /// Record–Location–Leaf membership and non-Tree-Key field projection
    /// conservation, structural RaBitQ validity, and
    /// allocator high-water marks. Full bit-exact RaBitQ verification against
    /// original vectors is performed per leaf by [`Self::verify_partition`].
    /// It never mutates or repairs persistent data.
    ///
    /// Under the default [`VerifyMode::SingleSnapshot`](super::VerifyMode::SingleSnapshot),
    /// the audit pins one consistent backend snapshot and fails closed on
    /// snapshot expiry, deadline, or cancellation. Under
    /// [`VerifyMode::Quiescent`](super::VerifyMode::Quiescent), the audit
    /// proactively renews its snapshot at scan-page boundaries (re-validating
    /// the Active Manifest each time) so large audits complete on
    /// short-snapshot backends such as FoundationDB when writes are paused.
    ///
    /// [`VerifyOptions`] bounds the reported issues, the visited logical
    /// objects, and the resident memory independently; deadline and
    /// cancellation come from [`Self::with_operation`]. Reaching any limit stops the audit and
    /// returns the collected issues with [`VerifyReport::complete`] set to
    /// `false`; only a complete report is conclusive.
    ///
    /// Issues are deliberately coarse and redacted: they carry only the
    /// Logical Index ID, a stable hash of the Tree Key, the Partition Key,
    /// and an optional Record ID — never raw Tree Keys, vectors, payloads,
    /// or filter values.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`] when `options` fails validation
    /// and [`ErrorKind::ContentionExhausted`] when transient backend aborts
    /// outlast the retry policy, or surfaces backend, lifecycle, deadline, or
    /// cancellation errors fail-closed.
    pub async fn verify(&self, options: VerifyOptions) -> Result<VerifyReport> {
        options.validate()?;
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        self.run_context_read_inline(Operation::Verify, async |context| {
            verify::verify(context, &self.manifest, options, retry).await
        })
        .await
    }

    /// Runs one bounded, read-only verification of a single tree in this index.
    ///
    /// `tree_key` supplies the ordered non-null values of the index's declared
    /// Tree Key fields (`&[]` for an index without Tree Key fields). The audit
    /// checks the tree's `TreeManifest`, partition Headers, exact counts,
    /// `LeafCenter` presence, `ChildEntry` digests, `ChildDelta` windows,
    /// allocator high-water mark, unique incoming
    /// edges, transition references, and root-down reachability without
    /// scanning unrelated Tree Keys or the `RecordGroup` family.
    ///
    /// Respects [`VerifyOptions::mode`]: [`VerifyMode::SingleSnapshot`](super::VerifyMode::SingleSnapshot)
    /// pins one consistent snapshot, while [`VerifyMode::Quiescent`](super::VerifyMode::Quiescent)
    /// renews snapshots at scan-page boundaries for very large single trees.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`] when `options` or `tree_key`
    /// fails validation and [`ErrorKind::ContentionExhausted`] when transient
    /// backend aborts outlast the retry policy, or surfaces backend, lifecycle,
    /// deadline, or cancellation errors fail-closed.
    pub async fn verify_tree(
        &self,
        tree_key: &[Value],
        options: VerifyOptions,
    ) -> Result<VerifyReport> {
        options.validate()?;
        let encoded_tree_key = self.encode_tree_key(tree_key)?;
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        self.run_context_read_inline(Operation::Verify, async |context| {
            verify::verify_tree(context, &self.manifest, &encoded_tree_key, options, retry).await
        })
        .await
    }

    /// Runs one bounded, read-only single-snapshot audit of one partition.
    ///
    /// `tree_key` supplies the ordered non-null values of the index's declared
    /// Tree Key fields (`&[]` for an index without Tree Key fields). The audit
    /// reads the partition's Header, `LeafCounter`, `LeafCenter`, and entries
    /// in one short read snapshot (always single-snapshot regardless of
    /// [`VerifyOptions::mode`]), verifying exact counts, structural framing,
    /// `ChildEntry` digests and `ChildDelta` windows.
    ///
    /// For a Leaf Partition, the audit additionally performs a batched read of
    /// every entry's `VectorRecord` and `RecordLocation` in the same snapshot
    /// to verify bidirectional `RecordLocation == (tree_key, partition)`
    /// agreement, exact Tree Key and non-Tree-Key field projection equality,
    /// and 100% bit-exact RaBitQ code bytes against the leaf's `LeafCenter`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`] when `options` or `tree_key`
    /// fails validation and [`ErrorKind::ContentionExhausted`] when transient
    /// backend aborts outlast the retry policy, or surfaces backend, lifecycle,
    /// deadline, or cancellation errors fail-closed.
    pub async fn verify_partition(
        &self,
        tree_key: &[Value],
        partition: PartitionKey,
        options: VerifyOptions,
    ) -> Result<VerifyReport> {
        options.validate()?;
        let encoded_tree_key = self.encode_tree_key(tree_key)?;
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        self.run_context_read_inline(Operation::Verify, async |context| {
            verify::verify_partition(
                context,
                &self.manifest,
                &encoded_tree_key,
                partition,
                options,
                retry,
            )
            .await
        })
        .await
    }

    /// Runs one stateless, `O(1)`-RAM read-only audit over `range` for
    /// distributed multi-worker verification.
    ///
    /// Workers execute disjoint shards from [`Self::plan_verify_shards`] (or
    /// caller-chosen ranges) in parallel — typically in
    /// [`VerifyMode::Quiescent`](super::VerifyMode::Quiescent) against a
    /// paused cluster or restored backup clone — and pass every
    /// [`VerifyShardSummary`] to [`super::merge_verify_shards`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`] when `range` or `options` fails
    /// validation and [`ErrorKind::ContentionExhausted`] when transient backend
    /// aborts outlast the retry policy, or surfaces backend, lifecycle,
    /// deadline, or cancellation errors fail-closed.
    pub async fn verify_shard(
        &self,
        range: VerifyShardRange,
        options: VerifyOptions,
    ) -> Result<VerifyShardSummary> {
        range.validate()?;
        options.validate()?;
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        self.run_context_read_inline(Operation::Verify, async |context| {
            verify::verify_shard(context, &self.manifest, range, options, retry).await
        })
        .await
    }

    /// Plans a complete, disjoint, gapless shard schedule for distributed
    /// verification with [`Self::verify_shard`] and
    /// [`super::merge_verify_shards`].
    ///
    /// `record_splits` supplies strictly ascending Record ID split boundaries
    /// (empty yields one full `Records` shard); `partition_shards` sets the
    /// maximum count (`1..=65_536`) of `Partitions` ranges, balanced by leaf
    /// entries. A range never splits a leaf, so a small index yields fewer.
    ///
    /// Balancing reads every leaf's entry count, tens of bytes per leaf, in
    /// `O(partition_shards)` memory across renewed snapshots. Concurrent writes
    /// or damaged counts can only unbalance the ranges, never leave a gap or an
    /// overlap.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`] when `partition_shards` is zero
    /// or exceeds `65_536`, when `record_splits.len()` is at least `65_536`, or
    /// when `record_splits` contains an empty, oversized, duplicate, or
    /// unsorted Record ID, and [`ErrorKind::ContentionExhausted`] when transient
    /// backend aborts outlast the retry policy; surfaces backend, lifecycle,
    /// deadline, or cancellation errors fail-closed.
    pub async fn plan_verify_shards(
        &self,
        record_splits: &[Bytes],
        partition_shards: usize,
    ) -> Result<Vec<VerifyShardRange>> {
        verify::shard::validate_plan_inputs(record_splits, partition_shards)?;
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        self.run_context_read_inline(Operation::Verify, async |context| {
            verify::plan_verify_shards(
                context,
                &self.manifest,
                record_splits,
                partition_shards,
                retry,
            )
            .await
        })
        .await
    }

    /// Validates and canonically encodes caller-supplied Tree Key field values.
    fn encode_tree_key(&self, tree_key: &[Value]) -> Result<TreeKey> {
        let (types, count) = self.manifest.tree_key_types();
        TreeKey::encode(&types[..count], tree_key)
    }

    /// Validates one mutation batch against this index's immutable
    /// configuration before any storage work.
    fn validate(&self, mutations: &mut [Mutation]) -> Result<()> {
        let config = self.manifest.config();
        validate_mutations_for_precision(
            mutations,
            config.dimension(),
            config.vector_precision(),
            config.fields(),
        )
    }

    /// Runs one validated single-mutation batch and returns its one outcome.
    async fn run_single_mutation(
        &self,
        operation: Operation,
        mutation: Mutation,
    ) -> Result<MutationOutcome> {
        let mut mutations = vec![mutation];
        self.validate(&mut mutations)?;
        let outcomes = self.run_mutations(operation, mutations).await?;
        match outcomes.into_iter().next() {
            Some(outcome) => Ok(outcome),
            None => Err(Error::new(ErrorKind::Backend)),
        }
    }

    /// Executes a mutation batch under this handle's operation control and
    /// offers only its committed maintenance. Losing maintenance discoveries
    /// does not affect correctness.
    ///
    /// Committed batches queue any marked leaves that were not offered directly
    /// (healthy targets and unread delete/move-out sources) into the Runtime's
    /// bounded local confirmation set; in-place replacements and absent deletes
    /// mark no hint and schedule no confirmation. A batch returning
    /// `CommitOutcomeUnknown` (it may have landed on unknown leaves) arms a
    /// full-ring confirmation scan instead.
    async fn run_mutations(
        &self,
        operation: Operation,
        mutations: Vec<Mutation>,
    ) -> Result<Vec<MutationOutcome>> {
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        let report = self
            .runtime
            .inner
            .run_foreground(
                operation,
                Some(self.manifest.logical_index_id()),
                self.operation.clone(),
                async |context| {
                    mutation::mutate(context, &self.manifest, &mutations, retry, operation).await
                },
            )
            .await
            .inspect_err(|error| {
                self.release_if_dropped(error);
                if error.kind() == ErrorKind::CommitOutcomeUnknown {
                    self.runtime
                        .inner
                        .request_full_hint_confirmation(&self.manifest);
                }
            })?;
        if !report.maintenance.is_empty() {
            self.runtime
                .inner
                .offer_fixups(&self.manifest, report.maintenance);
        }
        if !report.confirm_hints.is_empty() {
            self.runtime
                .inner
                .request_confirm_hints(&self.manifest, &report.confirm_hints);
        }
        Ok(report.outcomes)
    }

    /// Reads one Vector Record by Record ID.
    ///
    /// The read validates the persisted Active Manifest and the requested
    /// Record Group from one consistent backend snapshot. It returns
    /// `Ok(None)` when the Record ID is absent. A partial Record Group or a
    /// Manifest that no longer matches this handle fails with
    /// [`ErrorKind::Corruption`]; a dropped Logical Index fails with
    /// [`ErrorKind::IndexNotFound`]. A transient [`ErrorKind::RetryableAbort`]
    /// restarts the read on a fresh snapshot under the Runtime's bounded retry
    /// policy; non-retryable errors including [`ErrorKind::Backend`] propagate
    /// immediately. The Opaque Payload projection is closed
    /// by [`GetOptions`].
    pub async fn get(&self, id: Bytes, options: GetOptions) -> Result<Option<StoredRecord>> {
        validate_id(&id)?;
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        let include_payload = options.includes_payload();
        self.run_borrowed_read_inline(Operation::Get, async |backend, opts| {
            reads::get_record(backend, opts, &self.manifest, id, include_payload, retry).await
        })
        .await
    }

    /// Reads Vector Records by Record ID in one bounded batch.
    ///
    /// The result is same-order and same-length with the input: `Ok(None)`
    /// marks an absent Record ID and duplicate Record IDs repeat their value.
    /// An empty batch succeeds with an empty result. All Record Groups and the
    /// validated Manifest are read from one consistent backend snapshot, a
    /// transient [`ErrorKind::RetryableAbort`] restarts the batch on a fresh
    /// snapshot under the Runtime's bounded retry policy, and
    /// the backend's batch and key limits, cancellation, and deadline apply to
    /// the whole operation.
    pub async fn batch_get(
        &self,
        ids: Vec<Bytes>,
        options: GetOptions,
    ) -> Result<Vec<Option<StoredRecord>>> {
        validate_ids(&ids)?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        let include_payload = options.includes_payload();
        self.run_borrowed_read_inline(Operation::BatchGet, async |backend, opts| {
            reads::batch_get_records(backend, opts, &self.manifest, ids, include_payload, retry)
                .await
        })
        .await
    }
}

impl<B: Backend> Clone for Index<B> {
    fn clone(&self) -> Self {
        Self {
            runtime: Arc::clone(&self.runtime),
            name: self.name.clone(),
            manifest: Arc::clone(&self.manifest),
            dropped: Arc::clone(&self.dropped),
            operation: self.operation.clone(),
        }
    }
}

impl<B: Backend> fmt::Debug for Index<B> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Index")
            .field("name", &"[REDACTED]")
            .field("logical_index_id", &self.manifest.logical_index_id())
            .field("lifecycle", &self.manifest.lifecycle())
            .finish()
    }
}
