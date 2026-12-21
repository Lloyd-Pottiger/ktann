//! Actionable Structure Maintenance discovery and execution dispatch.
//!
//! A partition is worth offering only when its committed Header can advance:
//! an oversized `Ready` partition can split, an undersized non-root `Ready`
//! partition can merge, a single-child internal root can collapse, and durable
//! `DrainingSplit` sources can resume. Healthy `Ready` partitions and
//! `ReceivingSplit` targets cannot advance and stay out of the process-local
//! queue.
//!
//! Classification is owned by `maintenance_hints::classify`. Execution reads
//! the authoritative Partition Header once, then dispatches directly to the
//! owning state machine and returns one flat `StepOutcome` observed uniformly
//! in `crate::runtime::fixup`.

use crate::api::{PartitionKey, Result, TreeId};
pub use crate::observe::labels::FixupKind;
use crate::runtime::RetryPolicy;
use crate::runtime::reads;
use crate::storage::backend::Backend;
use crate::storage::maintenance_hints;
use crate::storage::values::{IndexManifest, PartitionHeader};

use super::{merge, split};

pub(crate) use super::split::SplitDrainCache;

/// Preflight read result separating absent/non-actionable partitions from an
/// actionable partition snapshot ready for progress probing or execution.
pub(crate) enum Preflight<'m, T> {
    /// The partition is absent or no longer actionable; `hint_present` reports
    /// whether a stale persistent hint exists in the read snapshot and `view`
    /// carries the observed partition header (or `None` when absent).
    Stale {
        hint_present: bool,
        view: Option<PartitionHeader>,
    },
    /// The partition is actionable in the validated read snapshot.
    Ready {
        authority: reads::PartitionRead<'m, T>,
        action: FixupKind,
    },
}

/// Bounded progress reported by one Fixup state-machine step.
///
/// The Runtime worker acts on the variant alone; the payloads describe the
/// committed step for the test-support step drivers ([`advance_partition`],
/// `split::expose_targets`, `split::drain_batch`), which report them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(
    not(feature = "test-support"),
    allow(dead_code, reason = "payloads are read only by test-support drivers")
)]
pub enum StepStatus {
    /// No work was needed or the partition became ineligible.
    Idle,
    /// Both split targets are exposed (`Ready -> DrainingSplit`).
    Exposed {
        /// The left split target.
        left: PartitionKey,
        /// The right split target.
        right: PartitionKey,
    },
    /// One structural drain batch committed `moved` entries (zero when the
    /// source was already empty) and left `remaining` in the source; a
    /// finalization that did not follow keeps this status.
    Drained {
        /// The number of entries this batch moved.
        moved: usize,
        /// The source's exact entry count after the batch.
        remaining: u32,
    },
    /// A split, atomic merge, or single-child root collapse completed and
    /// updated tree topology.
    TopologyCompleted {
        /// For a split: its promoted `(left, right)` targets and the parent
        /// it updated (or root it installed), `None` when a competing worker
        /// completed it. `None` for a merge or root collapse.
        split: Option<(PartitionKey, PartitionKey, Option<PartitionKey>)>,
    },
    /// A `Ready` merge candidate currently has no legal same-level `Ready`
    /// target. Nothing was committed.
    Stalled,
    /// An atomic merge backed off on concurrent epoch or target contention
    /// without committing and awaits its per-partition cooldown.
    Contended,
}

/// Flat outcome returned by one directly dispatched Fixup step.
#[derive(Debug)]
pub(crate) struct StepOutcome {
    /// The bounded progress of the step.
    pub(crate) status: StepStatus,
    /// Newly actionable follow-up partitions (targets and/or parent) to admit.
    pub(crate) followups: Vec<PartitionKey>,
    /// Non-actionable leaf targets whose `MaintenanceHint` was marked without
    /// protecting their `LeafCounter`, queued for delayed local confirmation.
    pub(crate) confirm_hints: Vec<PartitionKey>,
}

impl StepOutcome {
    /// An outcome without follow-up partitions or confirmation hints.
    pub(crate) const fn status(status: StepStatus) -> Self {
        Self {
            status,
            followups: Vec::new(),
            confirm_hints: Vec::new(),
        }
    }
}

/// Result of one directly dispatched Fixup step.
pub(crate) type StepResult = Result<StepOutcome>;

/// Shared runtime resources threaded into maintenance state-machine steps.
///
/// Standalone test-support drivers supply [`StepContext::standalone`] with no
/// Runtime, so no key pool, cache, or shutdown cancellation; the Runtime Fixup
/// worker and Runtime-bound [`StepDriver`]s bind its
/// [`crate::runtime::RuntimeInner`] (`RuntimeInner::step_context`), which
/// provides all three.
pub(crate) struct StepContext<'a, B: Backend> {
    pub(crate) retry: &'a RetryPolicy,
    pub(crate) runtime: Option<&'a crate::runtime::RuntimeInner<B>>,
}

impl<B: Backend> Clone for StepContext<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for StepContext<'_, B> {}

impl<'a, B: Backend> StepContext<'a, B> {
    /// Builds a context for standalone callers without a Runtime.
    #[cfg(feature = "test-support")]
    pub(crate) fn standalone(retry: &'a RetryPolicy) -> Self {
        Self {
            retry,
            runtime: None,
        }
    }

    /// The Runtime's shared Partition Cache, `None` without a Runtime.
    pub(crate) fn cache(self) -> Option<&'a crate::search::cache::PartitionCache> {
        self.runtime
            .map(crate::runtime::RuntimeInner::partition_cache_ref)
    }

    /// The Runtime's maintenance shutdown cancellation, `None` without a
    /// Runtime.
    pub(crate) fn cancel(self) -> Option<&'a tokio_util::sync::CancellationToken> {
        self.runtime
            .map(crate::runtime::RuntimeInner::maintenance_cancel)
    }
}

/// Opens one validated read snapshot, reads the partition's authoritative
/// Header and advisory `MaintenanceHint` in one coalesced `batch_get`, and
/// classifies whether it is currently actionable.
pub(crate) async fn preflight<'b, 'm, B: Backend>(
    backend: &'b B,
    manifest: &'m IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<Preflight<'m, B::ReadTxn<'b>>> {
    let (authority, raw_hint) =
        reads::open_authority_read_with_hint(backend, manifest, tree_id, partition).await?;
    let Some(authority) = authority else {
        let hint_present = maintenance_hints::decode_raw_present(manifest, tree_id, raw_hint)?;
        return Ok(Preflight::Stale {
            hint_present,
            view: None,
        });
    };
    let Some(action) = maintenance_hints::classify(manifest.config(), authority.header) else {
        let hint_present = maintenance_hints::decode_raw_present(manifest, tree_id, raw_hint)?;
        return Ok(Preflight::Stale {
            hint_present,
            view: Some(authority.header),
        });
    };
    Ok(Preflight::Ready { authority, action })
}

/// Dispatches one preflighted actionable partition directly to its owning
/// state machine, reusing the preflight read snapshot and optional per-turn
/// split routing cache.
#[expect(
    clippy::too_many_arguments,
    reason = "direct Fixup dispatch binds backend, manifest, partition identity, action, snapshot authority, context, and optional split routing cache"
)]
pub(crate) async fn execute<'a, B: Backend>(
    backend: &'a B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    selected: FixupKind,
    authority: reads::PartitionRead<'_, B::ReadTxn<'a>>,
    ctx: StepContext<'_, B>,
    split_cache: &mut Option<SplitDrainCache>,
) -> StepResult {
    match selected {
        FixupKind::Split => {
            split::advance_observed(
                backend,
                manifest,
                tree_id,
                partition,
                ctx,
                authority,
                split_cache,
            )
            .await
        }
        FixupKind::Merge => {
            *split_cache = None;
            merge::advance_observed(backend, manifest, tree_id, partition, ctx, authority).await
        }
    }
}

/// Where a test-support step driver runs: standalone on a backend, or inside
/// a Runtime, whose own backend, pooled `KeyPool`, Partition Cache, and
/// shutdown cancellation it then uses (so keys never come from another
/// store's pool).
#[cfg(feature = "test-support")]
#[derive(Clone, Copy)]
pub enum StepDriver<'a, B: Backend> {
    /// Runs on `backend` without a Runtime.
    Standalone(&'a B),
    /// Runs on the Runtime's backend and shared resources.
    Runtime(&'a crate::runtime::Runtime<B>),
}

#[cfg(feature = "test-support")]
impl<B: Backend> StepDriver<'_, B> {
    /// Runs `step` on this driver's backend and step context, holding a
    /// Runtime admission for its duration when bound to a Runtime.
    pub(crate) async fn run<T>(
        self,
        retry: &RetryPolicy,
        step: impl AsyncFnOnce(&B, StepContext<'_, B>) -> Result<T>,
    ) -> Result<T> {
        match self {
            Self::Standalone(backend) => step(backend, StepContext::standalone(retry)).await,
            Self::Runtime(runtime) => {
                let inner = runtime.inner();
                let (_admission, backend) = inner
                    .admit(
                        crate::observe::labels::Operation::OpenIndex,
                        &crate::api::OperationOptions::default(),
                    )
                    .await?;
                step(backend.as_ref(), inner.step_context(retry)).await
            }
        }
    }
}

/// Runs one Fixup step for `partition` through the Runtime worker's preflight
/// and dispatch, without spawning background workers: the single step driver
/// for integration, crash-recovery, and data-driven tests.
///
/// `only` restricts the step to one state machine: a partition currently
/// actionable for the other one reports [`StepStatus::Idle`] without work.
#[cfg(feature = "test-support")]
pub async fn advance_partition<B: Backend>(
    driver: StepDriver<'_, B>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    only: Option<FixupKind>,
    retry: &RetryPolicy,
) -> Result<StepStatus> {
    driver
        .run(retry, async |backend, ctx| {
            let Preflight::Ready { authority, action } =
                preflight(backend, manifest, tree_id, partition).await?
            else {
                return Ok(StepStatus::Idle);
            };
            if only.is_some_and(|kind| kind != action) {
                return Ok(StepStatus::Idle);
            }
            execute(
                backend, manifest, tree_id, partition, action, authority, ctx, &mut None,
            )
            .await
            .map(|outcome| outcome.status)
        })
        .await
}
