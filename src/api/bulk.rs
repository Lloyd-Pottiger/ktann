//! Identity-bound handles for durable Bulk Build reservations.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::observe::labels::Operation;
use crate::runtime::{RuntimeHandle, lifecycle};
use crate::storage::backend::Backend;
use crate::storage::values::{BuildDescriptor, IndexManifest};

use super::{Error, ErrorKind, IndexName, LogicalIndexId, OperationOptions, Result};

const DEFAULT_MAX_TXN_MUTATIONS: usize = 5_000;
const DEFAULT_MAX_TXN_BYTES: usize = 4 * 1024 * 1024;
const MAX_WORKSPACE_PATH_BYTES: usize = 3900;

/// Immutable Bulk Build preparation semantics, persisted with the source identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct BulkBuildOptions {
    pub(crate) sample_items: usize,
    pub(crate) refinement_rounds: Option<u8>,
}

impl Default for BulkBuildOptions {
    fn default() -> Self {
        Self {
            sample_items: 1_024,
            refinement_rounds: None,
        }
    }
}

impl BulkBuildOptions {
    /// Creates default Bulk Build options (`sample_items = 1,024`, no refinement).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sample_items: 1_024,
            refinement_rounds: None,
        }
    }

    /// Sets the minimum deterministic training sample size (`>= 2`); scaled up with
    /// shard count up to `131,072` during shard planning.
    pub fn with_sample_items(mut self, sample_items: usize) -> Result<Self> {
        self.sample_items = sample_items;
        self.validate()?;
        Ok(self)
    }

    /// Sets the optional number of post-construction refinement rounds (`0..=5`).
    pub fn with_refinement_rounds(mut self, refinement_rounds: Option<u8>) -> Result<Self> {
        self.refinement_rounds = refinement_rounds;
        self.validate()?;
        Ok(self)
    }

    /// Validates semantic construction and refinement options before persisting a reservation.
    pub fn validate(self) -> Result<()> {
        if self.sample_items < 2
            || self
                .refinement_rounds
                .is_some_and(|rounds| usize::from(rounds) > super::MAX_REFINEMENT_ROUNDS)
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    /// Returns the configured minimum training sample size.
    #[must_use]
    pub const fn sample_items(self) -> usize {
        self.sample_items
    }

    /// Returns the configured optional refinement round count.
    #[must_use]
    pub const fn refinement_rounds(self) -> Option<u8> {
        self.refinement_rounds
    }
}

/// Persisted lifecycle of the Logical Index owned by a Bulk Build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BulkBuildStatus {
    /// The name and immutable input identity are reserved; the index is hidden.
    Preparing,
    /// Serving bytes are being emitted into the hidden index.
    Loading,
    /// All serving bytes are loaded; backend validation and publication remain.
    Loaded {
        /// Number of committed serving entries.
        entries: u64,
    },
    /// Parallel slice verification of sealed backend data is in progress.
    Validating {
        /// Serving entries already verified against expected inventory digests.
        verified_entries: u64,
        /// Total expected serving entries.
        total_entries: u64,
    },
    /// A persistent input/integrity/resource failure requires abort and rebuild.
    Failed {
        /// Redacted, bounded error category.
        kind: ErrorKind,
    },
    /// The completed index is serving.
    Published,
    /// Index-owned data is being removed in bounded transactions.
    Dropping,
    /// The original Logical Index has been removed.
    Aborted,
}

/// One bounded namespace cleanup pass; pending jobs retain durable ownership.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct BulkCleanupPage {
    pub(crate) reclaimed: usize,
    pub(crate) pending: usize,
    pub(crate) next: Option<LogicalIndexId>,
}

impl BulkCleanupPage {
    /// Workspace records reclaimed in this page.
    #[must_use]
    pub const fn reclaimed(&self) -> usize {
        self.reclaimed
    }

    /// Still-building jobs or workspaces held by active IO.
    #[must_use]
    pub const fn pending(&self) -> usize {
        self.pending
    }

    /// Continuation cursor; pass to `cleanup_bulk_builds` to continue scanning, or `None` when done.
    #[must_use]
    pub const fn next(&self) -> Option<LogicalIndexId> {
        self.next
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
    pub(crate) refine: Duration,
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

    /// Shard deduplication and bottom-up leaf construction duration.
    #[must_use]
    pub const fn construct(&self) -> Duration {
        self.construct
    }

    /// Bounded halo refinement duration.
    #[must_use]
    pub const fn refine(&self) -> Duration {
        self.refine
    }

    /// RaBitQ7 quantization and serving Record, Location, Tree Manifest, and Partition emission duration.
    #[must_use]
    pub const fn emit(&self) -> Duration {
        self.emit
    }

    /// Parallel backend validation, atomic publication, and workspace cleanup duration.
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

/// Resource bounds and optional durable scratch workspace for Bulk Build workers.
///
/// With `workspace = None`, builds execute strictly in resident memory with zero
/// disk I/O (failing with [`ErrorKind::LimitExceeded`] if the input exceeds
/// `memory_bytes`, or [`ErrorKind::InvalidArgument`] if `distributed_workers > 1`).
/// With `workspace = Some(dir)`, single-worker resident builds still perform zero
/// disk I/O while tight-memory spills and multi-worker builds (`distributed_workers > 1`)
/// exchange bounded coarse-shard files under `dir`.
#[derive(Clone, Eq, PartialEq)]
#[non_exhaustive]
pub struct BulkWorkerOptions {
    pub(crate) workspace: Option<PathBuf>,
    pub(crate) parallelism: usize,
    pub(crate) distributed_workers: usize,
    pub(crate) unit_lease: Duration,
    pub(crate) memory_bytes: usize,
    pub(crate) graph_memory_bytes: usize,
    pub(crate) scratch_bytes: u64,
    pub(crate) max_txn_mutations: usize,
    pub(crate) max_txn_bytes: usize,
    pub(crate) validate_before_activate: bool,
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
            distributed_workers: 1,
            unit_lease: Duration::from_secs(30),
            memory_bytes: 512 * 1024 * 1024,
            graph_memory_bytes: 256 * 1024 * 1024,
            scratch_bytes: 64 * 1024 * 1024 * 1024,
            max_txn_mutations: DEFAULT_MAX_TXN_MUTATIONS,
            max_txn_bytes: DEFAULT_MAX_TXN_BYTES,
            validate_before_activate: false,
        }
    }

    /// Sets an existing absolute workspace root for disk spill and multi-worker builds.
    pub fn with_workspace(mut self, workspace: impl Into<PathBuf>) -> Result<Self> {
        let workspace = workspace.into();
        validate_workspace_path(&workspace)?;
        self.workspace = Some(workspace);
        Ok(self)
    }

    /// Sets per-worker CPU and backend-write concurrency (`1..=256`).
    pub fn with_parallelism(mut self, parallelism: usize) -> Result<Self> {
        if parallelism == 0 || parallelism > 256 {
            return Err(Error::invalid_argument());
        }
        self.parallelism = parallelism;
        Ok(self)
    }

    /// Sets maximum concurrent worker processes collaborating on one build (`1..=256`).
    /// Values greater than `1` also require [`with_workspace`](Self::with_workspace).
    pub fn with_distributed_workers(mut self, distributed_workers: usize) -> Result<Self> {
        if distributed_workers == 0 || distributed_workers > 256 {
            return Err(Error::invalid_argument());
        }
        self.distributed_workers = distributed_workers;
        Ok(self)
    }

    /// Sets the renewable lease duration for individual collaborative `BuildUnit`s (`>= 10ms`).
    pub fn with_unit_lease(mut self, unit_lease: Duration) -> Result<Self> {
        if unit_lease < Duration::from_millis(10) || unit_lease > Duration::from_secs(86_400 * 365)
        {
            return Err(Error::invalid_argument());
        }
        self.unit_lease = unit_lease;
        Ok(self)
    }

    /// Sets the per-worker memory budget in bytes for sharded construction and refinement.
    pub fn with_memory_bytes(mut self, memory_bytes: usize) -> Result<Self> {
        if memory_bytes == 0 {
            return Err(Error::invalid_argument());
        }
        self.memory_bytes = memory_bytes;
        Ok(self)
    }

    /// Sets the worker-wide concurrent working memory ceiling in bytes for local HNSW builds.
    pub fn with_graph_memory_bytes(mut self, graph_memory_bytes: usize) -> Result<Self> {
        if graph_memory_bytes == 0 {
            return Err(Error::invalid_argument());
        }
        self.graph_memory_bytes = graph_memory_bytes;
        Ok(self)
    }

    /// Sets the workspace scratch-file ceiling in bytes.
    pub fn with_scratch_bytes(mut self, scratch_bytes: u64) -> Result<Self> {
        if scratch_bytes == 0 {
            return Err(Error::invalid_argument());
        }
        self.scratch_bytes = scratch_bytes;
        Ok(self)
    }

    /// Sets per-transaction mutation count (`>= 2`) and byte (`> 0`) limits for bulk writes
    /// and validation scans. Adapter admission may impose smaller limits.
    pub fn with_txn_limits(mut self, max_mutations: usize, max_bytes: usize) -> Result<Self> {
        if max_mutations < 2 || max_bytes == 0 {
            return Err(Error::invalid_argument());
        }
        self.max_txn_mutations = max_mutations;
        self.max_txn_bytes = max_bytes;
        Ok(self)
    }

    /// Enables pre-activation full-backend frozen validation (`STAGE_VALIDATE`)
    /// before transitioning `Loaded` to `Active` (defaults to `false`).
    #[must_use]
    pub const fn with_validate_before_activate(mut self, validate_before_activate: bool) -> Self {
        self.validate_before_activate = validate_before_activate;
        self
    }

    /// Validates all worker bounds and workspace requirements.
    pub fn validate(&self) -> Result<()> {
        if let Some(ws) = &self.workspace {
            validate_workspace_path(ws)?;
        } else if self.distributed_workers > 1 {
            return Err(Error::invalid_argument());
        }
        if self.parallelism == 0
            || self.parallelism > 256
            || self.distributed_workers == 0
            || self.distributed_workers > 256
            || self.unit_lease < Duration::from_millis(10)
            || self.unit_lease > Duration::from_secs(86_400 * 365)
            || self.memory_bytes == 0
            || self.graph_memory_bytes == 0
            || self.scratch_bytes == 0
            || self.max_txn_mutations < 2
            || self.max_txn_bytes == 0
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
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

    /// Returns the configured collaborating worker count.
    #[must_use]
    pub const fn distributed_workers(&self) -> usize {
        self.distributed_workers
    }

    /// Returns the collaborative `BuildUnit` lease duration.
    #[must_use]
    pub const fn unit_lease(&self) -> Duration {
        self.unit_lease
    }

    /// Returns the per-worker memory budget in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Returns the worker-wide graph construction memory ceiling in bytes.
    #[must_use]
    pub const fn graph_memory_bytes(&self) -> usize {
        self.graph_memory_bytes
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

    /// Returns whether pre-activation full-backend frozen validation is enabled.
    #[must_use]
    pub const fn validate_before_activate(&self) -> bool {
        self.validate_before_activate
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
/// Source snapshots remain caller owned, including after abort.
pub struct BulkBuildJob<B: Backend> {
    runtime: Arc<RuntimeHandle<B>>,
    name: IndexName,
    manifest: IndexManifest,
    descriptor: BuildDescriptor,
}

impl<B: Backend> BulkBuildJob<B> {
    pub(crate) fn new(
        runtime: Arc<RuntimeHandle<B>>,
        name: IndexName,
        manifest: IndexManifest,
        descriptor: BuildDescriptor,
    ) -> Self {
        Self {
            runtime,
            name,
            manifest,
            descriptor,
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

    /// Immutable index identity, configuration, and persisted construction seed.
    /// The lifecycle here is the handle's opening snapshot; use `status` for
    /// current lifecycle. Reading it confers no backend write authority.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn index_manifest(&self) -> &IndexManifest {
        &self.manifest
    }

    /// Immutable input locator, checksum, and construction parameters.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn descriptor(&self) -> &BuildDescriptor {
        &self.descriptor
    }

    /// Reads the original Logical Index's current lifecycle.
    pub async fn status(&self) -> Result<BulkBuildStatus> {
        self.status_with_control(OperationOptions::default()).await
    }

    /// Reads status with explicit cancellation and deadline control.
    pub async fn status_with_control(&self, options: OperationOptions) -> Result<BulkBuildStatus> {
        let manifest = self.manifest.clone();
        let descriptor = self.descriptor.clone();
        self.runtime
            .inner
            .run_foreground(
                Operation::BulkBuildStatus,
                Some(self.logical_index_id()),
                options,
                move |mut context| async move {
                    lifecycle::build_status(&mut context, manifest, descriptor).await
                },
            )
            .await
    }

    /// Completes sharded construction, loading, validation, and atomic publication.
    /// Retries resume the durable phase, including after an unknown commit or
    /// publication by another caller. Owned scratch files are reclaimed when no IO holds
    /// the workspace lock; namespace cleanup can finish a busy reclamation later.
    pub async fn complete(&self, options: BulkWorkerOptions) -> Result<super::Index<B>> {
        self.complete_with_control(options, OperationOptions::default())
            .await
    }

    /// Completes the build under one cancellation, deadline, and admission scope.
    pub async fn complete_with_control(
        &self,
        options: BulkWorkerOptions,
        control: OperationOptions,
    ) -> Result<super::Index<B>> {
        self.complete_with_report(options, control)
            .await
            .map(|(index, _)| index)
    }

    /// Completes sharded construction, loading, validation, publication, and workspace cleanup.
    pub async fn complete_with_report(
        &self,
        options: BulkWorkerOptions,
        control: OperationOptions,
    ) -> Result<(super::Index<B>, BulkBuildReport)> {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&control);
        let manifest = self.manifest.clone();
        let descriptor = self.descriptor.clone();
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        let (active, report) = self
            .runtime
            .inner
            .run_foreground(
                Operation::RunBulkBuild,
                Some(self.logical_index_id()),
                control,
                move |mut context| async move {
                    crate::runtime::bulk_worker::complete(
                        &mut context,
                        manifest,
                        descriptor,
                        options,
                        retry,
                    )
                    .await
                },
            )
            .await?;
        let index = super::Index::new(Arc::clone(&self.runtime), self.name.clone(), active)?;
        Ok((index, report))
    }

    /// Executes sharded construction and backend emission, leaving the index hidden in `Loaded`.
    /// Call `publish` to validate and activate it.
    #[cfg(any(test, feature = "test-support"))]
    pub async fn run_worker(&self, options: BulkWorkerOptions) -> Result<()> {
        self.run_worker_with_control(options, OperationOptions::default())
            .await
    }

    /// Runs a worker with explicit cancellation/deadline control.
    #[cfg(any(test, feature = "test-support"))]
    pub async fn run_worker_with_control(
        &self,
        options: BulkWorkerOptions,
        control: OperationOptions,
    ) -> Result<()> {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&control);
        let manifest = self.manifest.clone();
        let descriptor = self.descriptor.clone();
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        self.runtime
            .inner
            .run_foreground(
                Operation::RunBulkBuild,
                Some(self.logical_index_id()),
                control,
                move |mut context| async move {
                    crate::runtime::bulk_worker::run(
                        &mut context,
                        manifest,
                        descriptor,
                        options,
                        retry,
                    )
                    .await
                },
            )
            .await
            .map(|_| ())
    }

    /// Requires completed loading, runs parallel slice validation, and atomically publishes.
    /// Unknown publication is resolved by the original Logical Index identity.
    #[cfg(any(test, feature = "test-support"))]
    pub async fn publish(&self) -> Result<super::Index<B>> {
        self.publish_with_control(OperationOptions::default()).await
    }

    /// Publishes with cancellation and deadline control.
    #[cfg(any(test, feature = "test-support"))]
    pub async fn publish_with_control(&self, control: OperationOptions) -> Result<super::Index<B>> {
        let (control, _drop_guard) = crate::runtime::compute::drop_guarded_options(&control);
        let manifest = self.manifest.clone();
        let descriptor = self.descriptor.clone();
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        let cleanup_control = control.clone();
        let active = self
            .runtime
            .inner
            .run_foreground(
                Operation::PublishBulkBuild,
                Some(self.logical_index_id()),
                control,
                move |mut context| async move {
                    crate::runtime::bulk_publish::publish(
                        &mut context,
                        manifest,
                        descriptor,
                        None,
                        retry,
                    )
                    .await
                },
            )
            .await?;
        match self.cleanup_with_control(cleanup_control).await {
            Err(e) if e.kind() == ErrorKind::BulkBuildBusy => {}
            result => result?,
        }
        super::Index::new(Arc::clone(&self.runtime), self.name.clone(), active)
    }

    /// Reclaims owned scratch files after publication or abort. This is safe to
    /// retry after process loss, including after index data has been dropped.
    /// Busy means workspace IO still holds a shared lock; retry after it exits.
    pub async fn cleanup(&self) -> Result<()> {
        self.cleanup_with_control(OperationOptions::default()).await
    }

    /// Reclaims owned scratch files with explicit cancellation and deadline control.
    pub async fn cleanup_with_control(&self, options: OperationOptions) -> Result<()> {
        let index = self.manifest.clone();
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        self.runtime
            .inner
            .run_foreground(
                Operation::CleanupBulkBuild,
                Some(self.logical_index_id()),
                options,
                move |mut context| async move {
                    crate::runtime::bulk_worker::cleanup(
                        &mut context,
                        index.logical_index_id(),
                        retry,
                    )
                    .await
                },
            )
            .await
    }

    /// Removes an unpublished reservation and its backend data idempotently.
    ///
    /// Caller-owned input files are retained. A published index cannot be
    /// aborted; use the normal Runtime drop operation to remove it explicitly.
    pub async fn abort(&self) -> Result<()> {
        self.abort_with_control(OperationOptions::default()).await
    }

    /// Aborts with explicit cancellation and deadline control.
    pub async fn abort_with_control(&self, options: OperationOptions) -> Result<()> {
        let name = self.name.clone();
        let id = self.logical_index_id();
        let retry = lifecycle::RetryPolicy::from_config(self.runtime.inner.config());
        self.runtime
            .inner
            .run_foreground(
                Operation::AbortBulkBuild,
                Some(id),
                options,
                move |mut context| async move {
                    lifecycle::drop_index_bound(&mut context, name, retry, Some(id)).await?;
                    match crate::runtime::bulk_worker::cleanup(&mut context, id, retry).await {
                        Err(e) if e.kind() == ErrorKind::BulkBuildBusy => Ok(()),
                        result => result,
                    }
                },
            )
            .await
    }
}

impl<B: Backend> Clone for BulkBuildJob<B> {
    fn clone(&self) -> Self {
        Self::new(
            Arc::clone(&self.runtime),
            self.name.clone(),
            self.manifest.clone(),
            self.descriptor.clone(),
        )
    }
}

impl<B: Backend> fmt::Debug for BulkBuildJob<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BulkBuildJob")
            .field("logical_index_id", &self.logical_index_id())
            .finish_non_exhaustive()
    }
}
