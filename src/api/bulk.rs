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
    /// Artifacts Wave 1 units consume (route them with [`ShardMap::consumers`]).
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

    /// Parallel segment ingestion and coarse-shard scatter duration.
    #[must_use]
    pub const fn ingest(&self) -> Duration {
        self.ingest
    }

    /// Leaf construction and intra-shard flat balanced Lloyd refinement duration.
    #[must_use]
    pub const fn construct(&self) -> Duration {
        self.construct
    }

    /// Global Record-ID verification, RaBitQ quantization, and serving Record, Location,
    /// Tree Manifest, and Partition emission duration.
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
    /// pinning `scatter_units`, `build_options`, and `worker_options.memory_bytes`. Pure:
    /// writes nothing.
    ///
    /// `scatter_units` must be `0` when `expected_items == 0`, and `1..=1_000_000` otherwise.
    /// On multi-tree indexes, the sample should represent the light Tree Key distribution as
    /// well as heavy trees so the contiguous light shard pool splits evenly across shards
    /// (a sample missing light Tree Keys collapses the light pool to one shard).
    pub async fn plan_from_sample<I>(
        &self,
        sample: I,
        scatter_units: u32,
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
                scatter_units,
                build_options,
                memory,
                parallelism,
                check,
            )
        })
        .await
    }

    /// Scatters one split (`scatter_unit`) of source records into `ScatterRows` artifacts and
    /// one `ScatterSummary` artifact. Pure: writes nothing.
    ///
    /// `records` must carry their payloads: each routed row fingerprints its record's
    /// payload presence and bytes, and [`emit_records`](Self::emit_records) must later
    /// receive identical records, so stripping payloads here fails, with
    /// `InvalidArgument`, every `EmitRecords` unit whose bucket holds a record with a
    /// payload.
    pub async fn scatter_records<I>(
        &self,
        plan: &BuildPlan,
        scatter_unit: u32,
        records: I,
    ) -> Result<Vec<StageArtifact>>
    where
        I: IntoIterator<Item = Result<Record>> + Send + 'static,
    {
        let plan = plan.clone();
        self.run_pure(move |manifest, request, limits, check| {
            crate::runtime::bulk_worker::bulk_primitives::scatter_records(
                manifest,
                request.expected_items(),
                &plan,
                scatter_unit,
                records,
                limits,
                check,
            )
        })
        .await
    }

    /// Merges `ScatterSummary` artifacts so engines can tree-reduce them; a scatter unit
    /// counted twice is `InvalidArgument`.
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

    /// Derives the Shard Map (and two-wave Build Unit schedule) from summaries covering
    /// every scatter unit exactly once.
    pub async fn shard_map(
        &self,
        plan: &BuildPlan,
        scatter_summaries: Vec<StageArtifact>,
    ) -> Result<ShardMap> {
        let plan = plan.clone();
        self.run_pure(move |manifest, request, _, _| {
            crate::runtime::bulk_worker::bulk_primitives::shard_map(
                manifest,
                request.expected_items(),
                &plan,
                &scatter_summaries,
            )
        })
        .await
    }

    /// Claims a fresh epoch bound to `shard_map`, fencing every earlier writer.
    ///
    /// Re-claiming the same `ShardMap` preserves `map_epoch` and already-committed units
    /// so a recovered driver only needs to run remaining units. Switching to a different
    /// `ShardMap` bumps `map_epoch` and atomically clears prior serving data and
    /// `UnitAttempt` keys inside the claim transaction.
    ///
    /// # Errors
    /// `InvalidArgument` if `shard_map` belongs to another Logical Index or its planned row
    /// count disagrees with `expected_items`; `Corruption` for malformed `shard_map` keys;
    /// `CommitOutcomeUnknown` is returned, not retried (claiming again fences the uncertain
    /// claim).
    pub async fn claim(&self, shard_map: &ShardMap) -> Result<WriterGrant> {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, request, retry, shard_map) = (
            self.manifest.clone(),
            self.request,
            self.retry_policy(),
            shard_map.clone(),
        );
        self.run_op(
            Operation::RunBulkBuild,
            control,
            move |mut ctx| async move {
                let mut bulk = crate::runtime::bulk_worker::BulkContext::new(&mut ctx, retry);
                crate::runtime::bulk_worker::claim_epoch(&mut bulk, &manifest, request, &shard_map)
                    .await
                    .map(WriterGrant::from)
            },
        )
        .await
    }

    /// Runs one `EmitShard` (Wave 0) or `EmitTreeTop` (Wave 1) Build Unit under `grant` and
    /// returns its receipt and derived artifacts.
    ///
    /// Each attempt claims a monotonic per-unit `UnitAttempt` counter before emitting; a
    /// retry (`attempt > 1`) clears any partial KVs in the unit's disjoint key slice and
    /// fences out any older concurrent attempt (`BulkBuildSuperseded`). Missing, foreign,
    /// or misrouted inputs (or passing an `EmitRecords` unit; use [`emit_records`](Self::emit_records))
    /// fail with `InvalidArgument` or `Corruption` before bumping `UnitAttempt` or writing.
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

    /// Runs one Wave 1 `EmitRecords` Build Unit under `grant`, joining its `ShardLocations`
    /// artifacts against `records` streamed in strictly ascending Record-ID order.
    ///
    /// Partition source records by [`ShardMap::id_bucket`] and sort each bucket ascending by
    /// `Record::id()` before invoking this primitive. `records` must be exactly the records
    /// this bucket streamed to [`scatter_records`](Self::scatter_records), payloads
    /// included.
    ///
    /// # Errors
    ///
    /// - `RecordAlreadyExists`: a Record ID that Scatter already saw more than once fails
    ///   before any bucket KV is committed.
    /// - `InvalidArgument`: a record that disagrees with its location (another Record ID,
    ///   order, Tree Key, vector, leaf field, or payload presence or bytes than Scatter
    ///   saw, or a missing, extra, or repeated record) fails before that record's KVs are
    ///   sent.
    ///
    /// Earlier chunks of the unit may already be committed when a stream error surfaces;
    /// re-running the unit claims the next `UnitAttempt`, clears the bucket's Record Group
    /// slice, and re-emits the unit cleanly.
    pub async fn emit_records<I>(
        &self,
        grant: &WriterGrant,
        shard_map: &ShardMap,
        unit: u32,
        locations: Vec<StageArtifact>,
        records: I,
        options: &BulkWorkerOptions,
    ) -> Result<UnitReceipt>
    where
        I: IntoIterator<Item = Result<Record>> + Send + 'static,
    {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, retry) = (self.manifest.clone(), self.retry_policy());
        let (grant, shard_map, options) = (*grant, shard_map.clone(), options.clone());
        self.run_op(
            Operation::RunBulkBuild,
            control,
            move |mut ctx| async move {
                let mut bulk = crate::runtime::bulk_worker::BulkContext::new(&mut ctx, retry);
                crate::runtime::bulk_worker::bulk_primitives::emit_records(
                    &mut bulk, &manifest, grant, shard_map, unit, locations, records, &options,
                )
                .await
            },
        )
        .await
    }

    /// Verifies the active `map_epoch`'s complete receipt set and atomically publishes the index.
    ///
    /// When multiple receipts are provided for the same unit, publication selects the
    /// highest `attempt` (rejecting conflicting receipts at the same `(unit, attempt)`),
    /// range-protects and verifies exact agreement with stored `UnitAttempt` rows, clears
    /// transient build metadata, and transitions the index to `Active`.
    ///
    /// # Errors
    /// `InvalidArgument` for receipts of another `map_epoch` or Shard Map, a missing unit,
    /// two different receipts for one `(unit, attempt)`, or a missing/lower stored
    /// `UnitAttempt`; `BulkBuildSuperseded` if a newer attempt superseded a supplied
    /// receipt or the `map_epoch` changed; `Corruption` for overlapping Record-ID intervals
    /// or Tree Key bounds, invalid identifier bounds, or a count or conservation digest
    /// mismatch. Neither is persisted; the build stays `Building`.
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
