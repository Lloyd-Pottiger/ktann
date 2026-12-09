//! Actionable Structure Maintenance discovery and execution dispatch.
//!
//! A partition is worth offering only when its committed Header can advance:
//! an oversized `Ready` partition can split, an undersized non-root `Ready`
//! partition can begin a merge, an internal `Ready` partition can require
//! graph maintenance, and durable split/merge source states can resume.
//! Healthy `Ready` partitions and `ReceivingSplit` targets cannot advance and
//! stay out of the process-local queue.
//!
//! Classification is owned by `maintenance_hints::classify`. Execution reads
//! the authoritative Partition Header once, then dispatches directly to the
//! owning state machine and returns one flat `StepOutcome` observed uniformly
//! in `crate::runtime::fixup`.

use crate::api::{Error, IndexConfig, PartitionKey, Result, RuntimeConfig};
use crate::observe::labels::FixupKind;
use crate::runtime::RetryPolicy;
use crate::runtime::reads;
use crate::storage::backend::Backend;
use crate::storage::keys::TreeKey;
use crate::storage::maintenance_hints::{self, MaintenanceAction};
use crate::storage::topology;
use crate::storage::values::{IndexManifest, PartitionHeader, PartitionState};

use super::{graph, merge, split};

/// Preflight read result separating absent/non-actionable partitions from an
/// actionable partition snapshot ready for progress probing or execution.
pub(crate) enum Preflight<'m, T> {
    /// The partition is absent or no longer actionable; `hint_present` reports
    /// whether a stale persistent hint exists in the read snapshot.
    Stale { hint_present: bool },
    /// The partition is actionable in the validated read snapshot.
    Ready {
        authority: reads::PartitionRead<'m, T>,
        action: MaintenanceAction,
    },
}

/// Bounded progress reported by one Fixup state-machine step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StepStatus {
    /// No work was needed or the partition became ineligible.
    /// `wait_for_completion` is `true` only when a `Ready` merge could not
    /// begin because no legal same-level `Ready` target existed.
    Idle { wait_for_completion: bool },
    /// A durable merge transition began (`Ready -> Merging`).
    Began,
    /// Both split targets became exposed (`Ready -> DrainingSplit`).
    Exposed,
    /// One structural drain batch committed with remaining source entries.
    Drained { moved: usize },
    /// A durable split or merge completed and updated tree topology.
    /// `drained_entries` is `Some(moved)` when a committed drain batch chained
    /// straight into finalization in the same step.
    TopologyCompleted { drained_entries: Option<usize> },
    /// Decoupled graph maintenance published or dropped a partition-local graph.
    /// `recheck` is `true` when the committed Header remains immediately actionable.
    GraphCompleted { recheck: bool },
    /// A `Merging` source currently has no legal same-level `Ready` target.
    Stalled,
}

/// Flat outcome returned by one directly dispatched Fixup step.
#[derive(Debug)]
pub(crate) struct StepOutcome {
    /// The state machine that ran (for tracing and metric labels).
    pub(crate) kind: FixupKind,
    /// The bounded progress of the step.
    pub(crate) status: StepStatus,
    /// Newly actionable follow-up partitions (targets and/or parent) to admit.
    pub(crate) followups: Vec<PartitionKey>,
}

/// Failure returned by one Fixup step, preserving any already-committed drain
/// batch `(moved, followups)` that succeeded before a chained finalization
/// failed.
#[derive(Debug)]
pub(crate) struct StepError {
    pub(crate) error: Error,
    pub(crate) committed_drain: Option<(usize, Vec<PartitionKey>)>,
}

impl From<Error> for StepError {
    fn from(error: Error) -> Self {
        Self {
            error,
            committed_drain: None,
        }
    }
}

/// Result of one directly dispatched Fixup step.
pub(crate) type StepResult = std::result::Result<StepOutcome, StepError>;

/// Returns whether a parent Header transition crossed into split eligibility
/// (`before <= max && after > max`) or crossed from non-actionable into
/// actionable, preventing multi-writer stampedes on an already-oversized
/// internal parent.
pub(super) fn parent_crossed_actionable(
    config: &IndexConfig,
    parent: PartitionKey,
    before: PartitionHeader,
    after: PartitionHeader,
) -> bool {
    if before.state() != PartitionState::Ready || after.state() != PartitionState::Ready {
        return false;
    }
    let max = config.max_partition_entries(after.level());
    let crossed_max = before.entry_count() <= max && after.entry_count() > max;
    let crossed_other = !maintenance_hints::is_actionable(config, parent, before)
        && maintenance_hints::is_actionable(config, parent, after);
    crossed_max || crossed_other
}

/// Selects post-split follow-up partitions whose committed Headers are
/// immediately actionable (and for `parent`, only on an actionable boundary
/// crossing), or conservatively offers `[left, right]` when an idempotent
/// replay observes an already-finalized split without target Headers.
pub(super) fn split_followups(
    config: &IndexConfig,
    left: PartitionKey,
    right: PartitionKey,
    finalized: Option<(
        [PartitionHeader; 2],
        (PartitionKey, PartitionHeader, PartitionHeader),
    )>,
) -> Vec<PartitionKey> {
    let Some(([left_header, right_header], (parent, parent_before, parent_after))) = finalized
    else {
        return vec![left, right];
    };
    let mut out = Vec::with_capacity(3);
    if maintenance_hints::is_actionable(config, left, left_header) {
        out.push(left);
    }
    if maintenance_hints::is_actionable(config, right, right_header) {
        out.push(right);
    }
    if parent_crossed_actionable(config, parent, parent_before, parent_after) {
        out.push(parent);
    }
    out
}

/// Shared runtime resources threaded into maintenance state-machine steps.
///
/// Standalone whitebox drivers supply [`StepContext::standalone`] with no
/// runtime key pool, cache, or shutdown cancellation; the Runtime Fixup worker
/// populates all fields from [`crate::runtime::RuntimeInner`].
pub(crate) struct StepContext<'a, B: Backend> {
    pub(crate) retry: &'a RetryPolicy,
    pub(crate) runtime: Option<&'a crate::runtime::RuntimeInner<B>>,
    pub(crate) graph: Option<&'a crate::runtime::graph_maintenance::GraphMaintenance>,
    pub(crate) cache: Option<&'a crate::search::cache::PartitionCache>,
    pub(crate) cancel: Option<&'a tokio_util::sync::CancellationToken>,
    pub(crate) working_bytes: usize,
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
            graph: None,
            cache: None,
            cancel: None,
            working_bytes: RuntimeConfig::default().routing_working_bytes(),
        }
    }

    /// Builds a bounded maintenance [`RoutingExecution`] when a cache is
    /// available, using the configured working-memory ceiling.
    pub(crate) fn routing_execution(
        &self,
    ) -> Option<crate::runtime::routing_graph::RoutingExecution<'static>> {
        self.cache?;
        Some(
            crate::runtime::routing_graph::RoutingExecution::for_maintenance(
                self.working_bytes,
                self.cancel,
            ),
        )
    }
}

/// Retry and runtime policy for one maintenance step.
pub(crate) struct StepPolicy<'a, B: Backend> {
    pub(crate) runtime: Option<&'a crate::runtime::RuntimeInner<B>>,
    pub(crate) graph: Option<&'a crate::runtime::graph_maintenance::GraphMaintenance>,
    pub(crate) retry: &'a RetryPolicy,
}

impl<'a, B: Backend> StepPolicy<'a, B> {
    pub(crate) fn partition_cache(&self) -> Option<&'a crate::search::cache::PartitionCache> {
        self.runtime
            .map(crate::runtime::RuntimeInner::partition_cache_ref)
            .or_else(|| {
                self.graph
                    .map(crate::runtime::graph_maintenance::GraphMaintenance::cache)
            })
    }

    pub(crate) fn cancellation(&self) -> Option<&'a tokio_util::sync::CancellationToken> {
        self.runtime
            .map(crate::runtime::RuntimeInner::maintenance_cancel)
            .or_else(|| {
                self.graph
                    .map(crate::runtime::graph_maintenance::GraphMaintenance::cancellation)
            })
    }

    pub(crate) fn working_bytes(&self) -> usize {
        self.graph
            .map(crate::runtime::graph_maintenance::GraphMaintenance::working_bytes)
            .or_else(|| {
                self.runtime
                    .map(|runtime| runtime.config().routing_working_bytes())
            })
            .unwrap_or_else(|| RuntimeConfig::default().routing_working_bytes())
    }

    pub(crate) fn context(&self) -> StepContext<'a, B> {
        StepContext {
            retry: self.retry,
            runtime: self.runtime,
            graph: self.graph,
            cache: self.partition_cache(),
            cancel: self.cancellation(),
            working_bytes: self.working_bytes(),
        }
    }
}

/// Opens one validated read snapshot, reads the partition's authoritative
/// Header, and classifies whether it is currently actionable.
pub(crate) async fn preflight<'b, 'm, B: Backend>(
    backend: &'b B,
    manifest: &'m IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<Preflight<'m, B::ReadTxn<'b>>> {
    let index = manifest.logical_index_id();
    let mut txn = reads::open_validated_read(backend, manifest).await?;
    let Some(header) = topology::read_header_opt(&mut txn, index, tree_key, partition).await?
    else {
        let hint_present = maintenance_hints::exists(&mut txn, index, tree_key, partition).await?;
        return Ok(Preflight::Stale { hint_present });
    };
    let Some(action) = maintenance_hints::classify(manifest.config(), partition, header) else {
        let hint_present = maintenance_hints::exists(&mut txn, index, tree_key, partition).await?;
        return Ok(Preflight::Stale { hint_present });
    };
    Ok(Preflight::Ready {
        authority: reads::PartitionRead { txn, header },
        action,
    })
}

/// Dispatches one preflighted actionable partition directly to its owning
/// state machine, reusing the preflight read snapshot.
pub(crate) async fn execute<'a, B: Backend>(
    backend: &'a B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    selected: MaintenanceAction,
    authority: reads::PartitionRead<'_, B::ReadTxn<'a>>,
    policy: StepPolicy<'_, B>,
) -> StepResult {
    let ctx = policy.context();
    match selected {
        MaintenanceAction::Split => {
            split::advance_observed(backend, manifest, tree_key, partition, ctx, authority).await
        }
        MaintenanceAction::Merge => {
            merge::advance_observed(backend, manifest, tree_key, partition, ctx, authority).await
        }
        MaintenanceAction::Graph => {
            graph::advance_observed(backend, manifest, tree_key, partition, ctx, authority)
                .await
                .map_err(StepError::from)
        }
    }
}

/// Runs one unified Fixup step (split, merge, or decoupled graph maintenance)
/// for integration and crash-recovery tests without spawning background workers.
#[cfg(feature = "test-support")]
pub async fn advance_partition<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    retry: &RetryPolicy,
    graph_maint: Option<&crate::runtime::graph_maintenance::GraphMaintenance>,
) -> Result<()> {
    let Preflight::Ready { authority, action } =
        preflight(backend, manifest, tree_key, partition).await?
    else {
        return Ok(());
    };
    execute(
        backend,
        manifest,
        tree_key,
        partition,
        action,
        authority,
        StepPolicy {
            runtime: None,
            graph: graph_maint,
            retry,
        },
    )
    .await
    .map(|_| ())
    .map_err(|step_err| step_err.error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Metric;
    use crate::storage::values::PartitionTransition;

    fn config() -> IndexConfig {
        IndexConfig::new(1, Metric::L2)
            .expect("config")
            .with_leaf_partition_entries(2, 8)
            .and_then(|config| config.with_internal_partition_entries(2, 8))
            .expect("partition entries")
    }

    fn header(
        partition: PartitionKey,
        count: u32,
        transition: PartitionTransition,
    ) -> PartitionHeader {
        let parent_hint = (partition != PartitionKey::ROOT).then_some(PartitionKey::ROOT);
        PartitionHeader::new(1, count, 0, parent_hint, transition).expect("header")
    }

    #[test]
    fn eligibility_excludes_stable_non_actionable_partitions() {
        let config = config();
        let root = PartitionKey::ROOT;
        let child = PartitionKey::new(2).expect("child");

        assert!(!maintenance_hints::is_actionable(
            &config,
            root,
            header(root, 0, PartitionTransition::Ready)
        ));
        assert!(!maintenance_hints::is_actionable(
            &config,
            root,
            header(root, 8, PartitionTransition::Ready)
        ));
        assert!(!maintenance_hints::is_actionable(
            &config,
            child,
            header(
                child,
                9,
                PartitionTransition::ReceivingSplit { source: root }
            ),
        ));
    }

    #[test]
    fn ready_thresholds_select_level_and_preserve_root_minimum_exception() {
        let config = config()
            .with_leaf_partition_entries(2, 4)
            .unwrap()
            .with_internal_partition_entries(8, 16)
            .unwrap();
        let root = PartitionKey::ROOT;
        let child = PartitionKey::new(2).unwrap();
        for (level, minimum, maximum) in [(1, 2, 4), (2, 8, 16), (4, 8, 16)] {
            for (count, expected) in [
                (minimum - 1, Some(MaintenanceAction::Merge)),
                (minimum, None),
                (maximum, None),
                (maximum + 1, Some(MaintenanceAction::Split)),
            ] {
                let child_header =
                    PartitionHeader::new(level, count, 0, Some(root), PartitionTransition::Ready)
                        .unwrap();
                let root_header =
                    PartitionHeader::new(level, count, 0, None, PartitionTransition::Ready)
                        .unwrap();
                assert_eq!(
                    maintenance_hints::classify(&config, child, child_header),
                    expected
                );
                assert_eq!(
                    maintenance_hints::classify(&config, root, root_header),
                    if expected == Some(MaintenanceAction::Merge) {
                        None
                    } else {
                        expected
                    }
                );
            }
        }
    }

    #[test]
    fn eligibility_keeps_source_states() {
        let config = config();
        let child = PartitionKey::new(2).expect("child");
        for transition in [
            PartitionTransition::DrainingSplit {
                left: PartitionKey::new(3).unwrap(),
                right: PartitionKey::new(4).unwrap(),
            },
            PartitionTransition::Merging,
        ] {
            assert!(maintenance_hints::is_actionable(
                &config,
                child,
                header(child, 4, transition)
            ));
        }
    }

    #[test]
    fn parent_followup_fires_only_on_actionable_boundary_crossing() {
        let config = config();
        let parent = PartitionKey::new(2).unwrap();
        let root = PartitionKey::ROOT;
        let internal = |count: u32| {
            PartitionHeader::new(2, count, 1, Some(root), PartitionTransition::Ready).unwrap()
        };
        // Crossing <= max -> > max offers parent once.
        assert!(parent_crossed_actionable(
            &config,
            parent,
            internal(8),
            internal(10)
        ));
        // Already oversized (> max -> > max) does NOT re-offer parent (no stampede).
        assert!(!parent_crossed_actionable(
            &config,
            parent,
            internal(9),
            internal(11)
        ));
        assert!(!parent_crossed_actionable(
            &config,
            parent,
            internal(10),
            internal(9)
        ));
        // Crossing >= min -> < min on finalize offers non-root parent to merge.
        assert!(parent_crossed_actionable(
            &config,
            parent,
            internal(2),
            internal(1)
        ));
        // Already undersized does not re-offer.
        assert!(!parent_crossed_actionable(
            &config,
            parent,
            internal(1),
            internal(0)
        ));
    }
}
