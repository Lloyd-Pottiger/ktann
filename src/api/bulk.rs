//! Identity-bound handles for durable Bulk Build reservations.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;

use crate::bulk::{BuildSpec, ShardMap, ShardUpper, UnitReceipt, WriterGrant};
use crate::observe::labels::Operation;
use crate::runtime::{RuntimeHandle, lifecycle};
use crate::storage::backend::Backend;
use crate::storage::values::IndexManifest;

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

    /// Returns the target uniform sample size retained by shard planning for
    /// `estimated_items` records under `config` and `worker_options`.
    ///
    /// Callers supplying a bounded sample via [`BulkSource::sample`],
    /// [`SampledSource`], or [`BuildSpec::plan_from_sample`] can use this value
    /// to draw a representative sample without over- or under-sampling. Returns
    /// `0` when `estimated_items == 0`.
    ///
    /// # Errors
    /// Returns [`ErrorKind::InvalidArgument`](super::ErrorKind::InvalidArgument)
    /// for an invalid `config` or options, or
    /// [`ErrorKind::LimitExceeded`](super::ErrorKind::LimitExceeded)
    /// if `worker_options.memory_bytes()` cannot hold the minimum planning
    /// working set for `config`.
    pub fn recommended_sample_items(
        self,
        config: &IndexConfig,
        estimated_items: u64,
        worker_options: &BulkWorkerOptions,
    ) -> Result<usize> {
        self.validate()?;
        config.validate()?;
        worker_options.validate()?;
        crate::bulk::plan::recommended_sample_items(
            config,
            estimated_items,
            self.sample_items,
            worker_options.memory_bytes,
        )
    }
}

/// Re-iterable finite record source for local [`BulkBuildJob::complete`].
///
/// Any closure `F: Fn() -> I` where `I: Iterator<Item = Result<Record>>`
/// implements `BulkSource` with full-dataset Pass 1 reservoir sampling. Callers
/// with seekable, shuffled, or pre-sampled sources can implement `BulkSource`
/// directly—or wrap closures with [`SampledSource`]—to supply a bounded
/// planning sample and skip Pass 1's full scan.
pub trait BulkSource: Send + Sync + 'static {
    /// Iterator yielding one complete pass over the immutable finite dataset.
    type Records: Iterator<Item = Result<Record>>;
    /// Iterator yielding an optional bounded sample for Pass 1 shard planning.
    type Sample: Iterator<Item = Result<Record>>;

    /// Opens one full pass over the immutable finite dataset.
    fn records(&self) -> Self::Records;

    /// Returns an optional bounded planning sample and approximate total record
    /// count (`>= 1`) to skip Pass 1's full-dataset scan.
    ///
    /// Returning `None` runs the default full-scan Pass 1 reservoir over
    /// [`records`](Self::records). When `Some((sample, estimated_items))` is
    /// returned, `estimated_items` must be non-zero and `sample` must yield at
    /// least one valid record, else completion fails closed with
    /// [`ErrorKind::InvalidArgument`](super::ErrorKind::InvalidArgument). Like
    /// [`records`](Self::records), `sample` must be repeatable: local
    /// completion invokes it once per attempt if an attempt retries after a
    /// transient failure such as
    /// [`ErrorKind::BulkBuildSuperseded`](super::ErrorKind::BulkBuildSuperseded).
    fn sample(&self) -> Option<(Self::Sample, u64)> {
        None
    }
}

impl<F, I> BulkSource for F
where
    F: Fn() -> I + Send + Sync + 'static,
    I: Iterator<Item = Result<Record>>,
{
    type Records = I;
    type Sample = std::iter::Empty<Result<Record>>;

    fn records(&self) -> Self::Records {
        (self)()
    }
}

/// Local [`BulkSource`] pairing a re-iterable record source with a bounded
/// planning sample and approximate total record count.
///
/// Use [`BulkBuildOptions::recommended_sample_items`] to choose a sample size
/// matching `estimated_items` and `BulkWorkerOptions::memory_bytes()`.
#[derive(Clone)]
pub struct SampledSource<F, S> {
    records: F,
    sample: S,
    estimated_items: u64,
}

impl<F, I, S, SI> SampledSource<F, S>
where
    F: Fn() -> I + Send + Sync + 'static,
    I: Iterator<Item = Result<Record>>,
    S: Fn() -> SI + Send + Sync + 'static,
    SI: Iterator<Item = Result<Record>>,
{
    /// Pairs a re-iterable full record source with a bounded planning sample
    /// and approximate total record count (`>= 1`).
    ///
    /// # Errors
    /// Returns [`ErrorKind::InvalidArgument`](super::ErrorKind::InvalidArgument)
    /// if `estimated_items == 0`.
    pub fn new(records: F, sample: S, estimated_items: u64) -> Result<Self> {
        if estimated_items == 0 {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            records,
            sample,
            estimated_items,
        })
    }
}

impl<F, S> SampledSource<F, S> {
    /// Returns the approximate total record count supplied for shard planning.
    #[must_use]
    pub const fn estimated_items(&self) -> u64 {
        self.estimated_items
    }
}

impl<F, I, S, SI> BulkSource for SampledSource<F, S>
where
    F: Fn() -> I + Send + Sync + 'static,
    I: Iterator<Item = Result<Record>>,
    S: Fn() -> SI + Send + Sync + 'static,
    SI: Iterator<Item = Result<Record>>,
{
    type Records = I;
    type Sample = SI;

    fn records(&self) -> Self::Records {
        (self.records)()
    }

    fn sample(&self) -> Option<(Self::Sample, u64)> {
        Some(((self.sample)(), self.estimated_items))
    }
}

impl<F, S> fmt::Debug for SampledSource<F, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SampledSource")
            .field("estimated_items", &self.estimated_items)
            .finish_non_exhaustive()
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

/// Receipt and derived outputs of one Wave 0 `EmitShard` Build Unit.
#[derive(Clone)]
#[non_exhaustive]
pub struct ShardOutput {
    /// What the unit wrote.
    pub receipt: UnitReceipt,
    /// Non-empty `(bucket, raw_locations)` plain concatenable location slices for Wave 1
    /// `EmitRecords` (sorted ascending by `bucket`; route with [`ShardMap::records_unit`]).
    pub locations: Vec<(u32, Bytes)>,
    /// Upper-level centroids for Wave 1 `EmitTreeTop` (`Some` iff this shard belongs to a
    /// multi-shard heavy tree; route with [`ShardMap::tree_top_unit`]).
    pub upper: Option<ShardUpper>,
}

impl fmt::Debug for ShardOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let location_bytes: usize = self.locations.iter().map(|(_, b)| b.len()).sum();
        f.debug_struct("ShardOutput")
            .field("receipt", &self.receipt)
            .field("location_buckets", &self.locations.len())
            .field("location_bytes", &location_bytes)
            .field("upper", &self.upper)
            .finish_non_exhaustive()
    }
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
    /// Deadline and cancellation applied to every operation on this handle.
    operation: OperationOptions,
}

impl<B: Backend> BulkBuildJob<B> {
    pub(crate) fn new(
        runtime: Arc<RuntimeHandle<B>>,
        name: IndexName,
        manifest: IndexManifest,
    ) -> Self {
        Self {
            runtime,
            name,
            manifest,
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

    /// Exports the backend-free [`BuildSpec`] for running pure Bulk Build stages on
    /// stateless workers without a [`Runtime`](crate::runtime::Runtime) or storage adapter.
    #[must_use]
    pub fn build_spec(&self) -> BuildSpec {
        BuildSpec::new(self.manifest.clone(), self.runtime.inner.hard_limits())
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
        self.runtime
            .inner
            .run_borrowed_read_inline(
                Operation::BulkBuildStatus,
                Some(self.logical_index_id()),
                options,
                async |backend, opts| {
                    lifecycle::build_status(backend, opts, &self.manifest, retry).await
                },
            )
            .await
    }

    /// Runs the local driver over a finite, immutable, re-iterable [`BulkSource`] through
    /// atomic publication.
    ///
    /// Plain closures `Fn() -> impl Iterator<Item = Result<Record>>` run the default
    /// full-scan Pass 1 reservoir; sources returning [`Some`] from [`BulkSource::sample`]
    /// (such as [`SampledSource`]) skip Pass 1's full scan. A retry after an unknown commit
    /// or a publication by another caller returns the `Active` index without reading
    /// `source`; otherwise it rebuilds in a new epoch.
    pub async fn complete<S>(
        &self,
        source: S,
        build_options: BulkBuildOptions,
        worker_options: BulkWorkerOptions,
    ) -> Result<super::Index<B>>
    where
        S: BulkSource,
    {
        self.complete_with_report(source, build_options, worker_options)
            .await
            .map(|(index, _)| index)
    }

    /// Completes the build and reports per-stage timings and resource metrics.
    pub async fn complete_with_report<S>(
        &self,
        source: S,
        build_options: BulkBuildOptions,
        worker_options: BulkWorkerOptions,
    ) -> Result<(super::Index<B>, BulkBuildReport)>
    where
        S: BulkSource,
    {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, retry) = (self.manifest.clone(), self.retry_policy());
        let source = Arc::new(source);
        let (active, report) = self
            .run_op(
                Operation::RunBulkBuild,
                control,
                move |mut ctx| async move {
                    crate::runtime::bulk::complete(
                        &mut ctx,
                        manifest,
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

    /// Claims a fresh epoch bound to `shard_map`, fencing every earlier writer and locking
    /// `shard_map.total_rows()` as the authoritative `total_items` in `BuildState`.
    ///
    /// Re-claiming the same `ShardMap` preserves `map_epoch` and already-committed units
    /// so a recovered driver only needs to run remaining units. Switching to a different
    /// `ShardMap` bumps `map_epoch`, updates `total_items`, and atomically clears prior
    /// serving data and `UnitAttempt` keys inside the claim transaction.
    ///
    /// # Errors
    /// `InvalidArgument` if `shard_map` belongs to another Logical Index; `Corruption` for
    /// malformed `shard_map` keys; `CommitOutcomeUnknown` is returned, not retried
    /// (claiming again fences the uncertain claim).
    async fn run_bulk_op<T, F, Fut>(&self, op: Operation, work: F) -> Result<T>
    where
        F: FnOnce(
                crate::runtime::OperationContext<B>,
                IndexManifest,
                crate::runtime::RetryPolicy,
            ) -> Fut
            + Send
            + 'static,
        Fut: std::future::Future<Output = Result<T>> + Send + 'static,
        T: Send + 'static,
    {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&self.operation);
        let (manifest, retry) = (self.manifest.clone(), self.retry_policy());
        self.run_op(op, control, move |ctx| work(ctx, manifest, retry))
            .await
    }

    /// Claims a new writer epoch for `shard_map`, superseding any older writer epoch.
    ///
    /// Reclaiming the same `shard_map` preserves completed unit attempts; switching to a
    /// different `shard_map` clears the building index's prior unit state before returning
    /// the new [`WriterGrant`].
    pub async fn claim(&self, shard_map: &ShardMap) -> Result<WriterGrant> {
        let shard_map = shard_map.clone();
        self.run_bulk_op(
            Operation::RunBulkBuild,
            move |mut ctx, manifest, retry| async move {
                let mut bulk = crate::runtime::bulk::BulkContext::new(&mut ctx, retry);
                crate::runtime::bulk::claim_epoch(&mut bulk, &manifest, &shard_map).await
            },
        )
        .await
    }

    /// Runs one Wave 0 `EmitShard` Build Unit under `grant` over plain concatenable row
    /// chunks produced by [`BuildSpec::scatter_records`], returning its receipt, plain
    /// per-bucket location slices, and optional [`ShardUpper`].
    ///
    /// Each `Bytes` chunk yielded by `rows` must contain zero or more complete rows emitted
    /// by [`BuildSpec::scatter_records`] for source shards remapped to this unit.
    /// Each attempt claims a monotonic per-unit `UnitAttempt` counter before emitting; a
    /// retry (`attempt > 1`) clears any partial KVs in the unit's disjoint key slice and
    /// fences out any older concurrent attempt (`BulkBuildSuperseded`). Wrong unit kind,
    /// mismatched row count, or corrupt/misrouted rows fail with `InvalidArgument` or
    /// `Corruption` before bumping `UnitAttempt` or writing.
    pub async fn emit_shard<I>(
        &self,
        grant: &WriterGrant,
        shard_map: &ShardMap,
        unit: u32,
        rows: I,
        options: &BulkWorkerOptions,
    ) -> Result<ShardOutput>
    where
        I: IntoIterator<Item = Result<Bytes>> + Send + 'static,
    {
        let (grant, shard_map, options) = (*grant, shard_map.clone(), options.clone());
        self.run_bulk_op(
            Operation::RunBulkBuild,
            move |mut ctx, manifest, retry| async move {
                let mut bulk = crate::runtime::bulk::BulkContext::new(&mut ctx, retry);
                crate::runtime::bulk::primitives::emit_shard(
                    &mut bulk, &manifest, grant, shard_map, unit, rows, &options,
                )
                .await
            },
        )
        .await
    }

    /// Runs one Wave 1 `EmitTreeTop` Build Unit under `grant` over the [`ShardUpper`]
    /// outputs of that heavy tree's active shards, returning its receipt.
    ///
    /// Exact duplicate `ShardUpper` inputs collapse; conflicting inputs for one `(tree,
    /// shard)` fail with `Corruption`; foreign, misrouted, missing, or extra inputs (or a
    /// non-`EmitTreeTop` unit) fail with `InvalidArgument` before bumping `UnitAttempt`.
    pub async fn emit_tree_top(
        &self,
        grant: &WriterGrant,
        shard_map: &ShardMap,
        unit: u32,
        uppers: Vec<ShardUpper>,
        options: &BulkWorkerOptions,
    ) -> Result<UnitReceipt> {
        let (grant, shard_map, options) = (*grant, shard_map.clone(), options.clone());
        self.run_bulk_op(
            Operation::RunBulkBuild,
            move |mut ctx, manifest, retry| async move {
                let mut bulk = crate::runtime::bulk::BulkContext::new(&mut ctx, retry);
                crate::runtime::bulk::primitives::emit_tree_top(
                    &mut bulk, &manifest, grant, shard_map, unit, uppers, &options,
                )
                .await
            },
        )
        .await
    }

    /// Runs one Wave 1 `EmitRecords` Build Unit under `grant`, joining plain concatenable
    /// location chunks from [`emit_shard`](Self::emit_shard) against `records` streamed in
    /// strictly ascending Record-ID order.
    ///
    /// Each `Bytes` chunk yielded by `locations` must contain zero or more complete location
    /// rows produced by [`emit_shard`](Self::emit_shard) for this bucket. Partition source
    /// records by [`ShardMap::id_bucket`] and sort each bucket ascending by `Record::id()`
    /// before invoking this primitive. `records` must be exactly the records this bucket
    /// streamed to [`BuildSpec::scatter_records`], payloads included.
    ///
    /// # Errors
    ///
    /// - `RecordAlreadyExists`: a Record ID that Scatter already saw more than once fails
    ///   before claiming `UnitAttempt` or committing any bucket KV.
    /// - `InvalidArgument`: a wrong unit kind, mismatched location count, or record that
    ///   disagrees with its location (another Record ID, order, Tree Key, vector, leaf
    ///   field, or payload presence or bytes than Scatter saw, or a missing, extra, or
    ///   repeated record) fails before that record's KVs are sent.
    /// - `Corruption`: malformed or out-of-bucket location rows fail before claiming
    ///   `UnitAttempt`.
    ///
    /// Earlier chunks of the unit may already be committed when a stream error surfaces;
    /// re-running the unit claims the next `UnitAttempt`, clears the bucket's Record Group
    /// slice, and re-emits the unit cleanly.
    pub async fn emit_records<L, R>(
        &self,
        grant: &WriterGrant,
        shard_map: &ShardMap,
        unit: u32,
        locations: L,
        records: R,
        options: &BulkWorkerOptions,
    ) -> Result<UnitReceipt>
    where
        L: IntoIterator<Item = Result<Bytes>> + Send + 'static,
        R: IntoIterator<Item = Result<Record>> + Send + 'static,
    {
        let (grant, shard_map, options) = (*grant, shard_map.clone(), options.clone());
        self.run_bulk_op(
            Operation::RunBulkBuild,
            move |mut ctx, manifest, retry| async move {
                let mut bulk = crate::runtime::bulk::BulkContext::new(&mut ctx, retry);
                crate::runtime::bulk::primitives::emit_records(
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
        let active = self
            .run_bulk_op(
                Operation::PublishBulkBuild,
                move |mut ctx, manifest, retry| async move {
                    let mut bulk = crate::runtime::bulk::BulkContext::new(&mut ctx, retry);
                    crate::runtime::bulk::publish::publish_receipts(&mut bulk, &manifest, receipts)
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
                lifecycle::drop_index_bound(
                    &mut ctx,
                    name,
                    retry,
                    Some(id),
                    Operation::AbortBulkBuild,
                )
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{PartitionKey, TreeId};
    use crate::bulk::receipt::UnitTally;
    use crate::storage::digest::MultisetDigest;

    #[test]
    fn shard_output_debug_redacts_raw_location_bytes() {
        let secret_id = b"secret-record-id-never-log";
        let grant = WriterGrant {
            epoch: 1,
            map_epoch: 1,
            shard_map: [7; 32],
        };
        let receipt = UnitTally::HeavySlice {
            tree_id: TreeId::INITIAL,
            min_partition_key: PartitionKey::new(2).unwrap(),
            max_partition_key: PartitionKey::new(2).unwrap(),
            leaf_entries: 1,
            kvs: 1,
            entry_digest: MultisetDigest::ZERO,
            partition_digest: MultisetDigest::ZERO,
            child_digest: MultisetDigest::ZERO,
        }
        .into_receipt(grant, 0, crate::storage::values::UnitAttempt::FIRST);
        let out = ShardOutput {
            receipt,
            locations: vec![(0, Bytes::from_static(secret_id))],
            upper: None,
        };
        let rendered = format!("{out:?}");
        assert!(
            !rendered.contains("secret-record-id"),
            "ShardOutput Debug leaked raw location bytes: {rendered}"
        );
        assert!(rendered.contains("location_buckets: 1"));
        assert!(rendered.contains(&format!("location_bytes: {}", secret_id.len())));
    }

    #[test]
    fn sampled_source_and_recommended_sample_items_validate_bounds() {
        fn assert_bulk_source<S: BulkSource + Clone + fmt::Debug>() {}
        assert_bulk_source::<
            SampledSource<
                fn() -> std::iter::Empty<Result<Record>>,
                fn() -> std::iter::Empty<Result<Record>>,
            >,
        >();

        assert_eq!(
            SampledSource::new(std::iter::empty, std::iter::empty, 0)
                .unwrap_err()
                .kind(),
            super::super::ErrorKind::InvalidArgument
        );
        let src = SampledSource::new(std::iter::empty, std::iter::empty, 42).unwrap();
        assert_eq!(src.estimated_items(), 42);
        let rendered = format!("{src:?}");
        assert!(rendered.contains("SampledSource"));
        assert!(rendered.contains("estimated_items: 42"));

        let config = IndexConfig::new(768, super::super::Metric::Cosine).unwrap();
        let build_opts = BulkBuildOptions::new();
        let worker_6g = BulkWorkerOptions::new()
            .with_memory_bytes(6 * 1024 * 1024 * 1024)
            .unwrap();
        assert_eq!(
            build_opts
                .recommended_sample_items(&config, 0, &worker_6g)
                .unwrap(),
            0
        );
        // Smaller than `sample_items` clamps to `estimated_items`.
        assert_eq!(
            build_opts
                .recommended_sample_items(&config, 250, &worker_6g)
                .unwrap(),
            250
        );
        // 1M at 768D: 62 desired shards * 128 samples/shard = 7,936.
        assert_eq!(
            build_opts
                .recommended_sample_items(&config, 1_000_000, &worker_6g)
                .unwrap(),
            7_936
        );
        // 10M at 768D / 2 GiB: zero-Tree-Key uses the 3-level shard target (131,072 -> 77 shards
        // * 128 = 9,856), while keyed multi-tree uses 16,384 (611 shards * 128 = 78,208).
        let worker_2g = BulkWorkerOptions::new()
            .with_memory_bytes(2 * 1024 * 1024 * 1024)
            .unwrap();
        assert_eq!(
            build_opts
                .recommended_sample_items(&config, 10_000_000, &worker_2g)
                .unwrap(),
            9_856
        );
        let keyed_config = IndexConfig::new(768, super::super::Metric::Cosine)
            .unwrap()
            .with_fields(vec![
                super::super::FieldSchema::new("tenant", super::super::DataType::String).unwrap(),
            ])
            .unwrap()
            .with_tree_key_fields(vec![super::super::FieldId(0)])
            .unwrap();
        assert_eq!(
            build_opts
                .recommended_sample_items(&keyed_config, 10_000_000, &worker_2g)
                .unwrap(),
            78_208
        );
        // Tight memory caps the recommendation at `memory_bytes / 2 / row_bytes`.
        let tight_worker = BulkWorkerOptions::new()
            .with_memory_bytes(128 * 1024)
            .unwrap();
        assert_eq!(
            build_opts
                .recommended_sample_items(&config, 1_000_000, &tight_worker)
                .unwrap(),
            (128 * 1024 / 2) / (768 * 4 + 128)
        );
        // Invalid `IndexConfig` fails closed with InvalidArgument even when `estimated_items == 0`.
        let bad_config = IndexConfig::new(4, super::super::Metric::L2)
            .unwrap()
            .with_tree_key_fields(vec![super::super::FieldId(0)])
            .unwrap();
        assert_eq!(
            build_opts
                .recommended_sample_items(&bad_config, 0, &worker_6g)
                .unwrap_err()
                .kind(),
            super::super::ErrorKind::InvalidArgument
        );
        // Too little memory for the 16-row planning floor fails closed with LimitExceeded.
        let too_small = BulkWorkerOptions::new().with_memory_bytes(1024).unwrap();
        assert_eq!(
            build_opts
                .recommended_sample_items(&config, 1_000, &too_small)
                .unwrap_err()
                .kind(),
            super::super::ErrorKind::LimitExceeded
        );
    }
}
