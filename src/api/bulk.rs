//! Identity-bound handles for durable Bulk Build reservations.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::bulk::{BuildPlan, ShardMap, StageArtifact, UnitReceipt, WriterGrant};
use crate::observe::labels::Operation;
use crate::runtime::{RuntimeHandle, lifecycle};
use crate::storage::backend::{Backend, HardLimits};
use crate::storage::values::{BuildRequest, IndexManifest};

use super::{Error, IndexConfig, IndexName, LogicalIndexId, OperationOptions, Record, Result};

const DEFAULT_MAX_TXN_MUTATIONS: usize = 5_000;
const DEFAULT_MAX_TXN_BYTES: usize = 4 * 1024 * 1024;
const MAX_WORKSPACE_PATH_BYTES: usize = 3900;
const DEFAULT_REFINEMENT_ROUNDS: u8 = 4;
const MAX_REFINEMENT_ROUNDS: u8 = 5;

/// Immutable Bulk Build preparation semantics, persisted with the source identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct BulkBuildOptions {
    pub(crate) sample_items: usize,
    pub(crate) refinement_rounds: u8,
}

impl Default for BulkBuildOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl BulkBuildOptions {
    /// Creates default Bulk Build options (`sample_items = 1,024`,
    /// `refinement_rounds = 4`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sample_items: 1_024,
            refinement_rounds: DEFAULT_REFINEMENT_ROUNDS,
        }
    }

    /// Sets the minimum deterministic training sample size (`>= 2`); shard planning scales
    /// it up to `128` rows per Coarse Shard, bounded by `memory_bytes / 2`.
    pub fn with_sample_items(mut self, sample_items: usize) -> Result<Self> {
        self.sample_items = sample_items;
        self.validate()?;
        Ok(self)
    }

    /// Sets the number of intra-shard flat balanced Lloyd refinement rounds run
    /// during leaf construction (`0..=5`, default `4`; `0` disables refinement).
    pub fn with_refinement_rounds(mut self, refinement_rounds: u8) -> Result<Self> {
        self.refinement_rounds = refinement_rounds;
        self.validate()?;
        Ok(self)
    }

    /// Validates semantic construction and refinement options before persisting a reservation.
    pub fn validate(self) -> Result<()> {
        if self.sample_items < 2 || self.refinement_rounds > MAX_REFINEMENT_ROUNDS {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    /// Returns the configured minimum training sample size.
    #[must_use]
    pub const fn sample_items(self) -> usize {
        self.sample_items
    }

    /// Returns the configured intra-shard refinement round count (`0..=5`).
    #[must_use]
    pub const fn refinement_rounds(self) -> u8 {
        self.refinement_rounds
    }
}

/// Persisted lifecycle of the Logical Index owned by a Bulk Build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BulkBuildStatus {
    /// The index is reserved (unclaimed or actively loading under an epoch) and hidden from serving.
    Building,
    /// The completed index is serving.
    Published,
    /// The original Logical Index has been removed.
    Aborted,
}

/// Receipt and derived artifacts of one Build Unit.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct UnitOutput {
    /// What the unit wrote.
    pub receipt: UnitReceipt,
    /// Artifacts later units consume (route them with [`ShardMap::consumers`]).
    pub artifacts: Vec<StageArtifact>,
}

/// Stage timings and resource metrics performed while completing one build.
/// Reused stages have zero duration; a retry returns only work done by that call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct BulkBuildReport {
    pub(crate) plan: Duration,
    pub(crate) ingest: Duration,
    pub(crate) construct: Duration,
    pub(crate) emit: Duration,
    pub(crate) publish: Duration,
    pub(crate) records: u64,
    pub(crate) trees: u64,
    pub(crate) partitions: u64,
    pub(crate) entries: u64,
    pub(crate) scratch_written_bytes: u64,
    pub(crate) peak_scratch_bytes: u64,
    pub(crate) in_memory_mode: bool,
    pub(crate) rotation_seed: [u8; 32],
}

impl BulkBuildReport {
    /// Coarse-shard and Record-ID-bucket planning duration.
    #[must_use]
    pub const fn plan(&self) -> Duration {
        self.plan
    }

    /// Record-ID bucketing (Pass 2) and Wave 0 `IngestBucket` duration: record emission,
    /// duplicate rejection, and coarse-shard routing.
    #[must_use]
    pub const fn ingest(&self) -> Duration {
        self.ingest
    }

    /// Wave 1 `EmitShard` duration: leaf construction, intra-shard flat balanced Lloyd
    /// refinement, and partition emission.
    #[must_use]
    pub const fn construct(&self) -> Duration {
        self.construct
    }

    /// Wave 2 duration: heavy-tree tops and sorted `RecordLocation` emission.
    #[must_use]
    pub const fn emit(&self) -> Duration {
        self.emit
    }

    /// Atomic publication duration.
    #[must_use]
    pub const fn publish(&self) -> Duration {
        self.publish
    }

    /// Number of Vector Records built.
    #[must_use]
    pub const fn records(&self) -> u64 {
        self.records
    }

    /// Number of Tree Keys built.
    #[must_use]
    pub const fn trees(&self) -> u64 {
        self.trees
    }

    /// Number of serving partitions built across all trees.
    #[must_use]
    pub const fn partitions(&self) -> u64 {
        self.partitions
    }

    /// Total serving key-value entries committed to the backend.
    #[must_use]
    pub const fn entries(&self) -> u64 {
        self.entries
    }

    /// Total workspace scratch bytes written across the build.
    #[must_use]
    pub const fn scratch_written_bytes(&self) -> u64 {
        self.scratch_written_bytes
    }

    /// Peak simultaneous workspace scratch bytes held on disk.
    #[must_use]
    pub const fn peak_scratch_bytes(&self) -> u64 {
        self.peak_scratch_bytes
    }

    /// Whether execution completed in the zero-disk in-memory fast path.
    #[must_use]
    pub const fn in_memory_mode(&self) -> bool {
        self.in_memory_mode
    }

    /// Persisted construction seed for reproducing the completed index.
    #[must_use]
    pub const fn rotation_seed(&self) -> &[u8; 32] {
        &self.rotation_seed
    }
}

/// Resource bounds and optional local spill workspace for one Bulk Build worker.
///
/// Builds that fit `memory_bytes` execute in resident memory with zero disk I/O. Larger
/// builds spill bounded coarse-shard scratch into a private `ktann-bulk-*` directory
/// under `workspace`, removed when the attempt ends (only a process crash leaves one
/// behind); without a workspace they fail with [`super::ErrorKind::LimitExceeded`].
#[derive(Clone, Eq, PartialEq)]
#[non_exhaustive]
pub struct BulkWorkerOptions {
    pub(crate) workspace: Option<PathBuf>,
    pub(crate) parallelism: usize,
    pub(crate) memory_bytes: usize,
    pub(crate) scratch_bytes: u64,
    pub(crate) max_txn_mutations: usize,
    pub(crate) max_txn_bytes: usize,
}

impl Default for BulkWorkerOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl BulkWorkerOptions {
    /// Creates bounded defaults for zero-disk resident execution (`workspace = None`).
    #[must_use]
    pub fn new() -> Self {
        let parallelism = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 32);
        Self {
            workspace: None,
            parallelism,
            memory_bytes: 512 * 1024 * 1024,
            scratch_bytes: 64 * 1024 * 1024 * 1024,
            max_txn_mutations: DEFAULT_MAX_TXN_MUTATIONS,
            max_txn_bytes: DEFAULT_MAX_TXN_BYTES,
        }
    }

    /// Sets an existing absolute local workspace root for spill scratch.
    pub fn with_workspace(mut self, workspace: impl Into<PathBuf>) -> Result<Self> {
        let workspace = workspace.into();
        validate_workspace_path(&workspace)?;
        self.workspace = Some(workspace);
        Ok(self)
    }

    /// Sets per-worker CPU and backend-write concurrency (`1..=256`).
    pub fn with_parallelism(mut self, parallelism: usize) -> Result<Self> {
        self.parallelism = parallelism;
        self.validate_bounds()?;
        Ok(self)
    }

    /// Sets the per-worker memory budget in bytes for sharded construction and refinement.
    pub fn with_memory_bytes(mut self, memory_bytes: usize) -> Result<Self> {
        self.memory_bytes = memory_bytes;
        self.validate_bounds()?;
        Ok(self)
    }

    /// Sets the workspace scratch-file ceiling in bytes.
    pub fn with_scratch_bytes(mut self, scratch_bytes: u64) -> Result<Self> {
        self.scratch_bytes = scratch_bytes;
        self.validate_bounds()?;
        Ok(self)
    }

    /// Sets per-transaction mutation count (`>= 2`) and byte (`> 0`) limits for bulk writes.
    pub fn with_txn_limits(mut self, max_mutations: usize, max_bytes: usize) -> Result<Self> {
        self.max_txn_mutations = max_mutations;
        self.max_txn_bytes = max_bytes;
        self.validate_bounds()?;
        Ok(self)
    }

    fn validate_bounds(&self) -> Result<()> {
        if !(1..=256).contains(&self.parallelism)
            || self.memory_bytes == 0
            || self.scratch_bytes == 0
            || self.max_txn_mutations < 2
            || self.max_txn_bytes == 0
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    /// Validates all worker bounds and workspace requirements.
    pub fn validate(&self) -> Result<()> {
        if let Some(ws) = &self.workspace {
            validate_workspace_path(ws)?;
        }
        self.validate_bounds()
    }

    /// Returns the optional workspace root directory.
    #[must_use]
    pub fn workspace(&self) -> Option<&Path> {
        self.workspace.as_deref()
    }

    /// Returns per-worker CPU and backend-write concurrency.
    #[must_use]
    pub const fn parallelism(&self) -> usize {
        self.parallelism
    }

    /// Returns the per-worker memory budget in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Returns the workspace scratch-file ceiling in bytes.
    #[must_use]
    pub const fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    /// Returns the per-transaction mutation limit.
    #[must_use]
    pub const fn max_txn_mutations(&self) -> usize {
        self.max_txn_mutations
    }

    /// Returns the per-transaction byte limit.
    #[must_use]
    pub const fn max_txn_bytes(&self) -> usize {
        self.max_txn_bytes
    }
}

fn validate_workspace_path(path: &Path) -> Result<()> {
    if !path.is_absolute()
        || path
            .to_str()
            .is_none_or(|p| p.len() > MAX_WORKSPACE_PATH_BYTES || p.contains('\0'))
    {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

impl fmt::Debug for BulkWorkerOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BulkWorkerOptions([REDACTED])")
    }
}

/// A recoverable reservation for one new Logical Index.
///
/// The handle retains the owning Runtime until explicit shutdown or the last
/// public Runtime, Index, or BulkBuildJob handle is dropped.
/// This handle never follows a reused Index Name. Reservation launches no work;
/// callers explicitly drive completion.
pub struct BulkBuildJob<B: Backend> {
    runtime: Arc<RuntimeHandle<B>>,
    name: IndexName,
    manifest: IndexManifest,
    request: BuildRequest,
    /// Deadline and cancellation applied to every operation on this handle.
    operation: OperationOptions,
}

impl<B: Backend> BulkBuildJob<B> {
    pub(crate) fn new(
        runtime: Arc<RuntimeHandle<B>>,
        name: IndexName,
        manifest: IndexManifest,
        request: BuildRequest,
    ) -> Self {
        Self {
            runtime,
            name,
            manifest,
            request,
            operation: OperationOptions::default(),
        }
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

    /// The reserved name; it is not the authority for subsequent operations.
    #[must_use]
    pub fn name(&self) -> &IndexName {
        &self.name
    }

    /// The never-reused identity bound to this handle.
    #[must_use]
    pub fn logical_index_id(&self) -> LogicalIndexId {
        self.manifest.logical_index_id()
    }

    /// The validated Index Configuration bound to this reservation.
    #[must_use]
    pub fn config(&self) -> &IndexConfig {
        self.manifest.config()
    }

    /// Caller-supplied opaque idempotency identity bound to this reservation.
    #[must_use]
    pub const fn request_id(&self) -> [u8; 32] {
        self.request.request_id()
    }

    /// Exact number of Vector Records that must be published by this build.
    #[must_use]
    pub const fn expected_items(&self) -> u64 {
        self.request.expected_items()
    }

    /// Immutable index identity, configuration, and persisted construction seed.
    /// The lifecycle here is the handle's opening snapshot; use `status` for
    /// current lifecycle. Reading it confers no backend write authority.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn index_manifest(&self) -> &IndexManifest {
        &self.manifest
    }

    fn retry_policy(&self) -> lifecycle::RetryPolicy {
        lifecycle::RetryPolicy::from_config(self.runtime.inner.config())
    }

    async fn run_op<T, F, Fut>(
        &self,
        op: Operation,
        options: OperationOptions,
        work: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(crate::runtime::OperationContext<B>) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = Result<T>> + Send + 'static,
    {
        self.runtime
            .inner
            .run_foreground(op, Some(self.logical_index_id()), options, work)
            .await
    }

    /// Reads the original Logical Index's current lifecycle.
    pub async fn status(&self) -> Result<BulkBuildStatus> {
        let options = self.operation.clone();
        let retry = self.retry_policy();
        let request = self.request;
        self.runtime
            .inner
            .run_borrowed_read_inline(
                Operation::BulkBuildStatus,
                Some(self.logical_index_id()),
                options,
                async |backend, opts| {
                    lifecycle::build_status(backend, opts, &self.manifest, request, retry).await
                },
            )
            .await
    }

    /// Runs the local driver over a finite, immutable, re-iterable record source through
    /// atomic publication.
    ///
    /// A retry after an unknown commit or a publication by another caller returns the
    /// `Active` index without re-reading `source`; otherwise it rebuilds in a new epoch.
    pub async fn complete<F, I>(
        &self,
        source: F,
        build_options: BulkBuildOptions,
        worker_options: BulkWorkerOptions,
    ) -> Result<super::Index<B>>
    where
        F: Fn() -> I + Send + Sync + 'static,
        I: Iterator<Item = Result<Record>>,
    {
        self.complete_with_report(source, build_options, worker_options)
            .await
            .map(|(index, _)| index)
    }

    /// Completes the build and reports per-stage timings and resource metrics.
    pub async fn complete_with_report<F, I>(
        &self,
        source: F,
        build_options: BulkBuildOptions,
        worker_options: BulkWorkerOptions,
    ) -> Result<(super::Index<B>, BulkBuildReport)>
    where
        F: Fn() -> I + Send + Sync + 'static,
        I: Iterator<Item = Result<Record>>,
    {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, request, retry) = (self.manifest.clone(), self.request, self.retry_policy());
        let source = Arc::new(source);
        let (active, report) = self
            .run_op(
                Operation::RunBulkBuild,
                control,
                move |mut ctx| async move {
                    crate::runtime::bulk_worker::complete(
                        &mut ctx,
                        manifest,
                        request,
                        source,
                        build_options,
                        worker_options,
                        retry,
                    )
                    .await
                },
            )
            .await?;
        Ok((
            super::Index::new(Arc::clone(&self.runtime), self.name.clone(), active)?,
            report,
        ))
    }

    /// Runs pure, write-free stage work against this job's identity on the blocking pool.
    async fn run_pure<T, F>(&self, work: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(
                &IndexManifest,
                BuildRequest,
                HardLimits,
                &(dyn Fn() -> Result<()> + Sync),
            ) -> Result<T>
            + Send
            + 'static,
    {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, request) = (self.manifest.clone(), self.request);
        self.run_op(Operation::RunBulkBuild, control, move |ctx| async move {
            let limits = ctx.backend_ref().hard_limits();
            ctx.compute(move |opts| {
                work(&manifest, request, limits, &|| {
                    crate::runtime::check_control(opts)
                })
            })
            .await
        })
        .await
    }

    /// Builds the deterministic Build Plan from a caller-provided sample of source records,
    /// pinning `build_options` and `worker_options.memory_bytes`. Pure: writes nothing.
    ///
    /// The plan's Record-ID buckets ([`BuildPlan::id_buckets`]) are the `IngestBucket` units.
    pub async fn plan_from_sample<I>(
        &self,
        sample: I,
        build_options: BulkBuildOptions,
        worker_options: &BulkWorkerOptions,
    ) -> Result<BuildPlan>
    where
        I: IntoIterator<Item = Result<Record>> + Send + 'static,
    {
        build_options.validate()?;
        worker_options.validate()?;
        let (memory, parallelism) = (
            worker_options.memory_bytes,
            worker_options.parallelism.max(1),
        );
        self.run_pure(move |manifest, request, _, check| {
            crate::runtime::bulk_worker::bulk_primitives::plan_from_sample(
                manifest,
                request.expected_items(),
                sample,
                build_options,
                memory,
                parallelism,
                check,
            )
        })
        .await
    }

    /// Claims a fresh epoch bound to `plan`, fencing every earlier writer and clearing
    /// serving data an earlier epoch may have committed. The returned grant admits the
    /// plan's Wave 0 `IngestBucket` units; [`bind_shard_map`](Self::bind_shard_map) returns the
    /// grant of every later unit.
    ///
    /// # Errors
    /// `CommitOutcomeUnknown` is returned, not retried; claiming again fences the uncertain
    /// claim.
    pub async fn claim(&self, plan: &BuildPlan) -> Result<WriterGrant> {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, request, retry, plan) = (
            self.manifest.clone(),
            self.request,
            self.retry_policy(),
            plan.clone(),
        );
        self.run_op(
            Operation::RunBulkBuild,
            control,
            move |mut ctx| async move {
                let mut bulk = crate::runtime::bulk_worker::BulkContext::new(&mut ctx, retry);
                crate::runtime::bulk_worker::claim_epoch(&mut bulk, &manifest, request, &plan)
                    .await
                    .map(WriterGrant::from)
            },
        )
        .await
    }

    /// Runs Wave 0 `IngestBucket` unit `bucket` under the plan-bound `grant` and returns its
    /// receipt plus its `ScatterRows` artifacts and one `ScatterSummary` artifact.
    ///
    /// `records` must be exactly the records with `plan.id_bucket(id) == bucket`, in strictly
    /// ascending `Record::id()` order: a repeated Record ID fails with `RecordAlreadyExists`
    /// (before any clustering runs), and a record of another bucket or out of order with
    /// `InvalidArgument`. Every attempt writes the same `VectorRecord` and `OpaquePayload`
    /// bytes, so retries and speculative duplicates are safe.
    pub async fn ingest_bucket<I>(
        &self,
        grant: &WriterGrant,
        plan: &BuildPlan,
        bucket: u32,
        records: I,
        options: &BulkWorkerOptions,
    ) -> Result<UnitOutput>
    where
        I: IntoIterator<Item = Result<Record>> + Send + 'static,
    {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, request, retry) = (self.manifest.clone(), self.request, self.retry_policy());
        let (grant, plan, options) = (*grant, plan.clone(), options.clone());
        let (receipt, artifacts) = self
            .run_op(
                Operation::RunBulkBuild,
                control,
                move |mut ctx| async move {
                    let mut bulk = crate::runtime::bulk_worker::BulkContext::new(&mut ctx, retry);
                    crate::runtime::bulk_worker::bulk_primitives::ingest_bucket(
                        &mut bulk,
                        &manifest,
                        request.expected_items(),
                        grant,
                        plan,
                        bucket,
                        records,
                        &options,
                    )
                    .await
                },
            )
            .await?;
        Ok(UnitOutput { receipt, artifacts })
    }

    /// Merges `ScatterSummary` artifacts so engines can tree-reduce them; a bucket counted
    /// twice is `InvalidArgument`.
    pub async fn merge_summaries(
        &self,
        plan: &BuildPlan,
        summaries: Vec<StageArtifact>,
    ) -> Result<StageArtifact> {
        let plan = plan.clone();
        self.run_pure(move |manifest, request, _, _| {
            plan.bind(manifest, request.expected_items())?;
            crate::runtime::bulk_worker::bulk_primitives::merge_summaries(&plan, &summaries)
        })
        .await
    }

    /// Derives the Shard Map (and three-wave Build Unit schedule) from summaries covering
    /// every Record-ID bucket exactly once. Pure: writes nothing.
    pub async fn shard_map(
        &self,
        plan: &BuildPlan,
        summaries: Vec<StageArtifact>,
    ) -> Result<ShardMap> {
        let plan = plan.clone();
        self.run_pure(move |manifest, request, _, _| {
            crate::runtime::bulk_worker::bulk_primitives::shard_map(
                manifest,
                request.expected_items(),
                &plan,
                &summaries,
            )
        })
        .await
    }

    /// Ends Wave 0 of `grant`'s epoch by binding `shard_map` (derived from the claimed plan),
    /// returning the grant of every later unit. Binding the same map
    /// again returns the same grant; `IngestBucket` units may still re-run under the plan's
    /// grant (their bytes are input-determined).
    ///
    /// # Errors
    /// `InvalidArgument` for a map of another plan or when another map is already bound;
    /// `BulkBuildSuperseded` after a newer claim.
    pub async fn bind_shard_map(
        &self,
        grant: &WriterGrant,
        shard_map: &ShardMap,
    ) -> Result<WriterGrant> {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, retry) = (self.manifest.clone(), self.retry_policy());
        let (grant, shard_map) = (*grant, shard_map.clone());
        self.run_op(
            Operation::RunBulkBuild,
            control,
            move |mut ctx| async move {
                let mut bulk = crate::runtime::bulk_worker::BulkContext::new(&mut ctx, retry);
                crate::runtime::bulk_worker::bind_shard_map(
                    &mut bulk,
                    &manifest,
                    grant.into(),
                    &shard_map,
                )
                .await
                .map(WriterGrant::from)
            },
        )
        .await
    }

    /// Runs one `EmitShard` (Wave 1), `EmitTreeTop`, or `EmitLocations` (Wave 2) Build Unit
    /// under the Shard-Map-bound `grant` and returns its receipt and derived artifacts.
    ///
    /// Every attempt of one unit under one epoch writes identical bytes and returns an
    /// identical receipt, so retries and speculative duplicates are safe. Missing, foreign,
    /// or misrouted inputs (or an `IngestBucket` unit; use
    /// [`ingest_bucket`](Self::ingest_bucket)) fail with `InvalidArgument` before any write.
    pub async fn run_unit(
        &self,
        grant: &WriterGrant,
        shard_map: &ShardMap,
        unit: u32,
        inputs: Vec<StageArtifact>,
        options: &BulkWorkerOptions,
    ) -> Result<UnitOutput> {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, retry) = (self.manifest.clone(), self.retry_policy());
        let (grant, shard_map, options) = (*grant, shard_map.clone(), options.clone());
        let (receipt, artifacts) = self
            .run_op(
                Operation::RunBulkBuild,
                control,
                move |mut ctx| async move {
                    let mut bulk = crate::runtime::bulk_worker::BulkContext::new(&mut ctx, retry);
                    crate::runtime::bulk_worker::bulk_primitives::run_unit(
                        &mut bulk, &manifest, grant, shard_map, unit, inputs, &options,
                    )
                    .await
                },
            )
            .await?;
        Ok(UnitOutput { receipt, artifacts })
    }

    /// Verifies the claimed epoch's complete receipt set and atomically publishes the index.
    ///
    /// # Errors
    /// `BulkBuildBusy` before a Shard Map is bound; `InvalidArgument` for receipts of another
    /// epoch, plan, or Shard Map, a missing unit, or two different receipts for one unit; `Corruption` for overlapping Record-ID intervals or
    /// Partition Key spans, a missing or duplicate root or Tree Manifest, or a count or
    /// digest mismatch. Neither is persisted; the build stays `Building`.
    pub async fn publish(&self, receipts: Vec<UnitReceipt>) -> Result<super::Index<B>> {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, request, retry) = (self.manifest.clone(), self.request, self.retry_policy());
        let active = self
            .run_op(
                Operation::PublishBulkBuild,
                control,
                move |mut ctx| async move {
                    let mut bulk = crate::runtime::bulk_worker::BulkContext::new(&mut ctx, retry);
                    crate::runtime::bulk_publish::publish_receipts(
                        &mut bulk, &manifest, request, receipts,
                    )
                    .await
                    .map(|(active, _)| active)
                },
            )
            .await?;
        super::Index::new(Arc::clone(&self.runtime), self.name.clone(), active)
    }

    /// Removes an unpublished reservation and its backend data idempotently.
    ///
    /// A published index cannot be aborted; use the normal Runtime drop operation to remove
    /// it explicitly.
    pub async fn abort(&self) -> Result<()> {
        let options = self.operation.clone();
        let (options, _drop_guard) = crate::runtime::compute::drop_guarded_options(&options);
        let (name, id, retry) = (
            self.name.clone(),
            self.logical_index_id(),
            self.retry_policy(),
        );
        self.run_op(
            Operation::AbortBulkBuild,
            options,
            move |mut ctx| async move {
                lifecycle::drop_index_bound(&mut ctx, name, retry, Some(id))
                    .await
                    .map(|_| ())
            },
        )
        .await
    }
}

impl<B: Backend> Clone for BulkBuildJob<B> {
    fn clone(&self) -> Self {
        Self {
            runtime: Arc::clone(&self.runtime),
            name: self.name.clone(),
            manifest: self.manifest.clone(),
            request: self.request,
            operation: self.operation.clone(),
        }
    }
}

impl<B: Backend> fmt::Debug for BulkBuildJob<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BulkBuildJob")
            .field("logical_index_id", &self.logical_index_id())
            .finish_non_exhaustive()
    }
}
