//! Actionable Structure Maintenance discovery and execution dispatch.
//!
//! A partition is worth offering only when its committed Header can advance:
//! an oversized `Ready` partition can split, an undersized non-root `Ready`
//! partition can begin a merge, and durable split/merge source states can
//! resume. Healthy `Ready` partitions and `ReceivingSplit` targets cannot
//! advance and stay out of the process-local queue.
//!
//! Execution reads the Header and State once, then dispatches directly to the
//! owning state machine. This keeps the queue a lossy rediscovery hint while
//! avoiding separate split and merge preflight transactions.

use std::time::Duration;

use crate::api::{IndexConfig, PartitionKey, Result, RuntimeConfig};
use crate::observe::labels::FixupKind;
use crate::observe::metrics;
use crate::runtime::RetryPolicy;
use crate::runtime::reads;
use crate::storage::backend::Backend;
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexManifest, PartitionHeader, PartitionState, PartitionTransition};
use crate::storage::{maintenance_hints, topology};

use super::{merge, split};

/// The state machine selected by one committed Partition Header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Action {
    Split,
    Merge,
}

/// One directly dispatched Fixup step.
pub(crate) enum Advance {
    /// The partition is absent or no longer actionable; `hint_present` reports
    /// whether a stale persistent hint exists in the read snapshot.
    Stale { hint_present: bool },
    /// An in-flight split or merge is younger than `stalled_timeout`; keep its
    /// persistent hint and re-check after `wait`.
    Deferred { wait: Duration },
    /// A graph split exposure is waiting on its parent's own topology
    /// transition; keep its persistent hint, offer `followup` if actionable,
    /// and rescan once any topology transition completes.
    WaitingOnTopology { followup: Option<PartitionKey> },
    /// The split state machine ran one bounded step, plus any actionable
    /// post-completion follow-up keys.
    Split {
        step: Result<split::Advance>,
        followups: [Option<PartitionKey>; 3],
    },
    /// The merge state machine ran one bounded step, plus any actionable
    /// follow-up targets/parent and whether no legal `Ready` target existed.
    Merge {
        step: Result<merge::Advance>,
        followups: Vec<PartitionKey>,
        no_ready_target: bool,
    },
}

impl Advance {
    pub(super) const fn split(step: Result<split::Advance>) -> Self {
        Self::Split {
            step,
            followups: [None; 3],
        }
    }

    pub(super) fn from_split(result: Result<(split::Advance, [Option<PartitionKey>; 3])>) -> Self {
        match result {
            Ok((step, followups)) => Self::Split {
                step: Ok(step),
                followups,
            },
            Err(err) => Self::split(Err(err)),
        }
    }

    pub(super) fn from_merge(result: Result<merge::MergeObserved>) -> Self {
        match result {
            Ok(observed) => Self::Merge {
                step: Ok(observed.step),
                followups: observed.followups,
                no_ready_target: observed.no_ready_target,
            },
            Err(err) => Self::Merge {
                step: Err(err),
                followups: Vec::new(),
                no_ready_target: false,
            },
        }
    }
}

/// Selects post-split follow-up partitions whose committed Headers are
/// immediately actionable, or conservatively offers `[left, right]` when an
/// idempotent replay observes an already-finalized split without target Headers.
pub(super) fn split_followups(
    config: &IndexConfig,
    left: PartitionKey,
    right: PartitionKey,
    finalized: Option<([PartitionHeader; 2], (PartitionKey, PartitionHeader))>,
) -> [Option<PartitionKey>; 3] {
    let Some(([left_header, right_header], (parent, parent_header))) = finalized else {
        return [Some(left), Some(right), None];
    };
    [
        maintenance_hints::is_actionable(config, left, left_header).then_some(left),
        maintenance_hints::is_actionable(config, right, right_header).then_some(right),
        maintenance_hints::is_actionable(config, parent, parent_header).then_some(parent),
    ]
}

/// Records persisted intermediate-state age once for a non-`Ready` maintenance
/// step.
pub(super) fn observe_state_age(state: PartitionTransition, now_unix_millis: u64) {
    let kind = match state {
        PartitionTransition::Splitting { .. } | PartitionTransition::DrainingSplit { .. } => {
            FixupKind::Split
        }
        PartitionTransition::Merging { .. } => FixupKind::Merge,
        PartitionTransition::Ready { .. } | PartitionTransition::ReceivingSplit { .. } => return,
    };
    metrics::fixup_state_age(kind, now_unix_millis, state.started_at_unix_millis());
}

/// Shared runtime resources threaded into maintenance state-machine steps.
///
/// Standalone whitebox drivers supply [`StepContext::standalone`] with no
/// runtime key pool, cache, or shutdown cancellation; the Runtime Fixup worker
/// populates all fields from [`crate::runtime::RuntimeInner`].
pub(crate) struct StepContext<'a, B: Backend> {
    pub(crate) retry: &'a RetryPolicy,
    pub(crate) runtime: Option<&'a crate::runtime::RuntimeInner<B>>,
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
    pub(crate) fn standalone(retry: &'a RetryPolicy) -> Self {
        Self {
            retry,
            runtime: None,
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

/// Timing and retry policy for one maintenance step.
pub(crate) struct StepPolicy<'a, B: Backend> {
    pub(crate) now_unix_millis: u64,
    /// Applies to rediscovery; an already progressing worker has no age gate.
    pub(crate) recovery: Option<&'a RuntimeConfig>,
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
            cache: self.partition_cache(),
            cancel: self.cancellation(),
            working_bytes: self.working_bytes(),
        }
    }
}

/// Returns `None` when recovery is due now, or `Some(wait)` when a persisted
/// intermediate state is younger than `timeout`.
///
/// Unknown time (`0`) permits immediate recovery; a known future timestamp
/// waits until the clock catches up plus `timeout`.
fn recovery_remaining(state: PartitionTransition, now: u64, timeout: Duration) -> Option<Duration> {
    if state.state() == PartitionState::Ready {
        return None;
    }
    let started = state.started_at_unix_millis();
    if now == 0 || started == 0 {
        return None;
    }
    match now.checked_sub(started) {
        Some(age_ms) => {
            let age = Duration::from_millis(age_ms);
            if age >= timeout {
                None
            } else {
                Some(timeout - age)
            }
        }
        None => Some(Duration::from_millis(started - now).saturating_add(timeout)),
    }
}

/// Reads one authority pair and runs the matching state machine directly.
pub(crate) async fn advance<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    policy: StepPolicy<'_, B>,
) -> Result<Advance> {
    let index = manifest.logical_index_id();
    let mut txn = reads::open_validated_read(backend, manifest).await?;
    let Some((header, state)) =
        topology::read_authority_pair(&mut txn, index, tree_key, partition).await?
    else {
        let hint_present = maintenance_hints::exists(&mut txn, index, tree_key, partition).await?;
        return Ok(Advance::Stale { hint_present });
    };
    let Some(selected) = action(manifest.config(), partition, header) else {
        let hint_present = maintenance_hints::exists(&mut txn, index, tree_key, partition).await?;
        return Ok(Advance::Stale { hint_present });
    };
    if let Some(wait) = policy.recovery.and_then(|runtime| {
        recovery_remaining(
            state,
            policy.now_unix_millis,
            runtime.stalled_timeout(manifest.config(), header.level()),
        )
    }) {
        return Ok(Advance::Deferred { wait });
    }
    let authority = reads::PartitionRead { txn, header, state };
    let started_at_unix_millis = policy.now_unix_millis;
    let ctx = policy.context();
    observe_state_age(state, started_at_unix_millis);

    if manifest.config().local_graph().is_some() {
        // Beginning maintenance is state-only (never modifies internal graphs),
        // and level-1 leaf drains move only leaf entries; only the four
        // body-modifying transitions (`Splitting`, internal drains, and
        // zero-count completions) require `graph_topology`.
        match state {
            PartitionTransition::Ready { .. } => {}
            PartitionTransition::DrainingSplit { .. }
                if header.level() == 1 && header.entry_count() > 0 =>
            {
                return Ok(Advance::split(
                    split::drain_observed(backend, manifest, tree_key, partition, ctx, authority)
                        .await
                        .map(|step| match step {
                            split::DrainStep::Drained { moved, remaining } => {
                                split::Advance::Drained { moved, remaining }
                            }
                            _ => split::Advance::Idle,
                        }),
                ));
            }
            PartitionTransition::Merging { .. }
                if header.level() == 1 && header.entry_count() > 0 =>
            {
                return Ok(
                    match merge::drain_observed(
                        backend, manifest, tree_key, partition, ctx, authority,
                    )
                    .await
                    {
                        Ok((merge::DrainStep::Drained { moved, remaining }, followups)) => {
                            Advance::Merge {
                                step: Ok(merge::Advance::Drained { moved, remaining }),
                                followups,
                                no_ready_target: false,
                            }
                        }
                        Ok((merge::DrainStep::NoReadyTarget, _)) => Advance::Merge {
                            step: Ok(merge::Advance::Stalled),
                            followups: Vec::new(),
                            no_ready_target: true,
                        },
                        Ok((_, followups)) => Advance::Merge {
                            step: Ok(merge::Advance::Idle),
                            followups,
                            no_ready_target: false,
                        },
                        Err(err) => Advance::Merge {
                            step: Err(err),
                            followups: Vec::new(),
                            no_ready_target: false,
                        },
                    },
                );
            }
            _ => {
                return super::graph_topology::advance_graph_step(
                    backend, manifest, tree_key, partition, policy, authority,
                )
                .await;
            }
        }
    }

    match selected {
        Action::Split => Ok(Advance::from_split(
            split::advance_observed(
                backend,
                manifest,
                tree_key,
                partition,
                started_at_unix_millis,
                ctx,
                authority,
            )
            .await,
        )),
        Action::Merge => Ok(Advance::from_merge(
            merge::advance_observed(
                backend,
                manifest,
                tree_key,
                partition,
                started_at_unix_millis,
                ctx,
                authority,
            )
            .await,
        )),
    }
}

/// Classifies one Header without reading any additional persistent state.
pub(super) fn action(
    config: &IndexConfig,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Option<Action> {
    match header.state() {
        PartitionState::Ready
            if header.entry_count() > config.max_partition_entries(header.level()) =>
        {
            Some(Action::Split)
        }
        PartitionState::Ready
            if partition != topology::root_partition()
                && header.entry_count() < config.min_partition_entries(header.level()) =>
        {
            Some(Action::Merge)
        }
        PartitionState::Splitting | PartitionState::DrainingSplit => Some(Action::Split),
        PartitionState::Merging => Some(Action::Merge),
        PartitionState::Ready | PartitionState::ReceivingSplit => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Metric;

    fn config() -> IndexConfig {
        IndexConfig::new(1, Metric::L2)
            .expect("config")
            .with_leaf_partition_entries(2, 8)
            .and_then(|config| config.with_internal_partition_entries(2, 8))
            .expect("partition entries")
    }

    fn header(count: u32, state: PartitionState) -> PartitionHeader {
        PartitionHeader::new(1, count, 0, state).expect("header")
    }

    #[test]
    fn recovery_uses_state_age_with_explicit_clock_boundaries() {
        let timeout = Duration::from_millis(100);
        for (now, started, due) in [
            (1099, 1000, false),
            (1100, 1000, true),
            (1101, 1000, true),
            (999, 1000, false),
            (0, 1000, true),
            (1000, 0, true),
        ] {
            for state in [
                PartitionTransition::Splitting {
                    left: PartitionKey::new(2).unwrap(),
                    right: PartitionKey::new(3).unwrap(),
                    started_at_unix_millis: started,
                },
                PartitionTransition::DrainingSplit {
                    left: PartitionKey::new(2).unwrap(),
                    right: PartitionKey::new(3).unwrap(),
                    started_at_unix_millis: started,
                },
                PartitionTransition::Merging {
                    started_at_unix_millis: started,
                },
            ] {
                assert_eq!(
                    recovery_remaining(state, now, timeout).is_none(),
                    due,
                    "{state:?}, now={now}"
                );
            }
        }
        assert!(
            recovery_remaining(
                PartitionTransition::Ready {
                    started_at_unix_millis: 1000
                },
                1000,
                timeout,
            )
            .is_none()
        );
        assert_eq!(
            recovery_remaining(
                PartitionTransition::Merging {
                    started_at_unix_millis: 1000
                },
                1000,
                Duration::from_nanos(1),
            ),
            Some(Duration::from_nanos(1)),
        );
        assert_eq!(
            recovery_remaining(
                PartitionTransition::Merging {
                    started_at_unix_millis: 1000
                },
                1099,
                timeout,
            ),
            Some(Duration::from_millis(1)),
        );
    }

    #[test]
    fn eligibility_excludes_stable_non_actionable_partitions() {
        let config = config();
        let root = topology::root_partition();
        let child = PartitionKey::new(2).expect("child");

        assert!(!maintenance_hints::is_actionable(
            &config,
            root,
            header(0, PartitionState::Ready)
        ));
        assert!(!maintenance_hints::is_actionable(
            &config,
            root,
            header(8, PartitionState::Ready)
        ));
        assert!(!maintenance_hints::is_actionable(
            &config,
            child,
            header(9, PartitionState::ReceivingSplit),
        ));
    }

    #[test]
    fn ready_thresholds_select_level_and_preserve_root_minimum_exception() {
        let config = config()
            .with_leaf_partition_entries(2, 4)
            .unwrap()
            .with_internal_partition_entries(8, 16)
            .unwrap();
        for (level, minimum, maximum) in [(1, 2, 4), (2, 8, 16), (4, 8, 16)] {
            for (count, expected) in [
                (minimum - 1, Some(Action::Merge)),
                (minimum, None),
                (maximum, None),
                (maximum + 1, Some(Action::Split)),
            ] {
                let header = PartitionHeader::new(level, count, 0, PartitionState::Ready).unwrap();
                assert_eq!(
                    action(&config, PartitionKey::new(2).unwrap(), header),
                    expected
                );
                assert_eq!(
                    action(&config, topology::root_partition(), header),
                    if expected == Some(Action::Merge) {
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
        for state in [
            PartitionState::Splitting,
            PartitionState::DrainingSplit,
            PartitionState::Merging,
        ] {
            assert!(maintenance_hints::is_actionable(
                &config,
                child,
                header(4, state)
            ));
        }
    }
}
