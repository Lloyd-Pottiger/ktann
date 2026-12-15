//! Stateless maintenance workers executing queued Fixups.
//!
//! Each worker pops one [`FixupOffer`] from [`super::FixupQueue`], drives
//! [`crate::maintenance::fixup`] for at most [`MAX_STEPS_PER_TURN`] steps,
//! re-offers follow-ups or yielded progress, and forwards rare recovery signals
//! to [`super::scanner::ScannerControl`]. Workers never run hint scans, own
//! sleep timers, or evaluate remote-progress probes.

use std::sync::Arc;
use std::time::Instant;

use tracing::{Instrument as _, Span};

use crate::api::{ErrorKind, PartitionKey, TreeId};
use crate::maintenance::fixup::{self as maintenance_fixup, StepStatus};
use crate::observe::labels::{FixupExecution, FixupKind, FixupStepResult};
use crate::observe::{metrics, trace};
use crate::storage::backend::Backend;
use crate::storage::maintenance_hints;
use crate::storage::values::IndexManifest;

use super::super::lifecycle::RetryPolicy;
use super::super::{RuntimeInner, writes};
use super::{AdmissionBatch, FixupOffer, WorkerGuard, backlog_delta, lock};

/// Maximum state-machine steps one worker executes for a single offered
/// partition per turn before yielding the partition back to the FIFO queue.
const MAX_STEPS_PER_TURN: usize = 8;

/// Result of one bounded Fixup execution turn.
pub(super) struct FixupOutcome {
    pub(super) execution: FixupExecution,
    /// The error that ended the turn, if any, for `HintScanner`'s recovery.
    pub(super) error: Option<ErrorKind>,
    pub(super) followups: Vec<PartitionKey>,
    /// Some step of the turn committed. Conservative: a step that found its
    /// transition already applied by a peer (`AlreadyExposed`) or a drain with
    /// nothing to move also counts, which at most resets the index's
    /// error-rescan backoff or arms one extra confirmation scan.
    pub(super) made_progress: bool,
    /// `made_progress`, or some step ended with an unknown commit outcome, so
    /// the turn may have left hints, or unblocked stalled same-tree merges,
    /// for its index's confirmation scan.
    pub(super) may_have_committed: bool,
}

impl FixupOutcome {
    const fn new() -> Self {
        Self {
            execution: FixupExecution::Retired,
            error: None,
            followups: Vec::new(),
            made_progress: false,
            may_have_committed: false,
        }
    }

    fn finish(mut self, execution: FixupExecution, error: Option<ErrorKind>) -> Self {
        self.execution = execution;
        self.error = error;
        self
    }
}

/// Runs one stateless maintenance worker until maintenance stops.
pub(super) async fn run_worker<B: Backend>(guard: WorkerGuard<B>) {
    let inner = &guard.inner;
    while let Some(offer) = next_fixup(inner).await {
        let execution = {
            let mut running = RunningFixup {
                inner,
                offer: &offer,
                outcome: None,
            };
            let span = trace::fixup_span(offer.key.index, offer.key.partition, offer.key.tree_id);
            let outcome = drive(inner, &offer).instrument(span).await;
            let execution = outcome.execution;
            running.outcome = Some(outcome);
            execution
        };
        metrics::fixup_execution(execution);
    }
}

async fn next_fixup<B: Backend>(inner: &RuntimeInner<B>) -> Option<FixupOffer> {
    let maint = inner.fixups.as_ref()?;
    loop {
        let notified = maint.work_available.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if inner.maintenance_cancel.is_cancelled() {
            return None;
        }
        if let Some(offer) = lock(&maint.queue).pop() {
            return Some(offer);
        }
        tokio::select! {
            biased;
            () = inner.maintenance_cancel.cancelled() => return None,
            () = notified => {}
        }
    }
}

/// Releases a running Fixup's queue slot and records stats even on task abort.
struct RunningFixup<'a, B: Backend> {
    inner: &'a RuntimeInner<B>,
    offer: &'a FixupOffer,
    outcome: Option<FixupOutcome>,
}

impl<B: Backend> Drop for RunningFixup<'_, B> {
    fn drop(&mut self) {
        let Some(maint) = &self.inner.fixups else {
            return;
        };
        let outcome = self.outcome.take();
        let accepting = self.inner.is_accepting() && !self.inner.maintenance_cancel.is_cancelled();

        // Phase 1: update `FixupQueue` exclusively (never hold `control` here).
        let (batch, delta, wakes, slot_woke_scanner, queue_closed) = {
            let mut queue = lock(&maint.queue);
            let before = queue.backlog();
            if let Some(out) = &outcome {
                queue.stats.record(out.execution);
            }
            let open = accepting && !queue.closed;
            // A yielded turn, or a settled or stalled one whose key was offered
            // again while it ran (its snapshot may predate that offer), goes
            // back in line; otherwise stalled turns stay parked until a
            // committed turn's confirmation scan re-admits them, and failed
            // turns keep the scanner's backoff.
            let yield_back = open
                && queue.requeue_after(&self.offer.key, outcome.as_ref().map(|out| out.execution));
            let slot_woke = if yield_back {
                queue.yield_back(self.offer);
                false
            } else {
                queue.finish(&self.offer.key)
            };
            let batch = match (open, &outcome) {
                (true, Some(out)) => queue.offer_batch(
                    &self.offer.manifest,
                    out.followups.iter().map(|&p| (self.offer.key.tree_id, p)),
                ),
                _ => AdmissionBatch::default(),
            };
            let max_other =
                u64::try_from(self.inner.config().maintenance_workers().saturating_sub(1))
                    .unwrap_or(0);
            let wakes = if open {
                (u64::from(yield_back) + batch.enqueued)
                    .saturating_sub(1)
                    .min(max_other)
            } else {
                0
            };
            (
                batch,
                backlog_delta(before, queue.backlog()),
                wakes,
                slot_woke,
                queue.closed,
            )
        };

        batch.report();
        metrics::fixup_backlog_delta(delta);
        if wakes > 0 {
            self.inner.wake_workers(wakes);
        }

        // Phase 2: apply scanner-relevant recovery/confirmation signals.
        let mut wake_scanner = slot_woke_scanner;
        if accepting
            && !queue_closed
            && let Some(out) = outcome
        {
            let eff = lock(&maint.control).apply_worker_outcome(
                self.offer,
                &out,
                batch.saturated > 0,
                self.inner.config(),
                Instant::now(),
            );
            wake_scanner |= eff.wake_scanner;
            if eff.evict_index {
                self.inner.evict_index_caches(self.offer.key.index);
            }
            if let Some(sat) = eff.saturated {
                metrics::fixup_recovery_saturated(sat.error_kind);
                trace::fixup_recovery_backoff_saturated(sat.index, sat.error_kind, sat.attempt);
            }
        }
        if wake_scanner {
            maint.scanner_notify.notify_one();
        }
    }
}

/// Drives one offered partition through at most [`MAX_STEPS_PER_TURN`] steps.
async fn drive<B: Backend>(inner: &Arc<RuntimeInner<B>>, offer: &FixupOffer) -> FixupOutcome {
    let mut out = FixupOutcome::new();
    let Some(backend) = inner.accepting_backend() else {
        return out;
    };
    let retry = RetryPolicy::for_fixup(inner.config());
    let mut split_cache = None;
    for _ in 0..MAX_STEPS_PER_TURN {
        if inner.maintenance_cancel.is_cancelled() {
            return out.finish(FixupExecution::Retired, None);
        }
        let key = &offer.key;
        let (authority, kind) = match maintenance_fixup::preflight(
            &*backend,
            &offer.manifest,
            key.tree_id,
            key.partition,
        )
        .await
        {
            Ok(maintenance_fixup::Preflight::Stale { hint_present }) => {
                if hint_present && !inner.maintenance_cancel.is_cancelled() {
                    clear_stale_hints(
                        &*backend,
                        &offer.manifest,
                        &[(key.tree_id, key.partition)],
                        &inner.maintenance_cancel,
                    )
                    .await;
                }
                return out.finish(FixupExecution::Settled, None);
            }
            Ok(maintenance_fixup::Preflight::Ready { authority, action }) => (authority, action),
            Err(error) => {
                return out.finish(FixupExecution::Retired, Some(error.kind()));
            }
        };

        let step = maintenance_fixup::execute(
            &*backend,
            &offer.manifest,
            key.tree_id,
            key.partition,
            kind,
            authority,
            inner.step_context(&retry),
            &mut split_cache,
        )
        .await;
        observe_step(kind, &step);
        trace::fixup_kind(&Span::current(), kind);
        let outcome = match step {
            Ok(outcome) => outcome,
            Err(error) => {
                out.may_have_committed |= error.kind() == ErrorKind::CommitOutcomeUnknown;
                return out.finish(FixupExecution::Retired, Some(error.kind()));
            }
        };
        out.followups.extend(outcome.followups);
        match outcome.status {
            StepStatus::Idle => return out.finish(FixupExecution::Settled, None),
            // Waits for a same-tree topology completion to provide a `Ready`
            // merge target; that completion's confirmation scan re-admits it.
            StepStatus::Stalled => return out.finish(FixupExecution::Stalled, None),
            // Hot underfull leaf or contended merge: park behind per-partition
            // exponential cooldown without triggering index-wide error backoff.
            StepStatus::Contended => return out.finish(FixupExecution::Contended, None),
            StepStatus::Exposed { .. } | StepStatus::Drained { .. } => {
                out.made_progress = true;
                out.may_have_committed = true;
            }
            StepStatus::TopologyCompleted { .. } => {
                out.made_progress = true;
                out.may_have_committed = true;
                return out.finish(FixupExecution::Settled, None);
            }
        }
    }
    out.finish(FixupExecution::Yielded, None)
}

/// Best-effort deletion of stale `MaintenanceHint`s after protecting and
/// confirming their partitions' exact views (ADR 0032).
pub(super) async fn clear_stale_hints<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    candidates: &[(TreeId, PartitionKey)],
    cancel: &tokio_util::sync::CancellationToken,
) {
    if cancel.is_cancelled() {
        return;
    }
    let Ok(mut txn) = writes::open_validated_write(backend, manifest).await else {
        return;
    };
    match maintenance_hints::delete_stale_batch(&mut txn, candidates).await {
        Ok(true) if !cancel.is_cancelled() => {
            let _ = txn.commit().await;
        }
        Ok(_) | Err(_) => txn.rollback().await,
    }
}

fn observe_step(kind: FixupKind, step: &maintenance_fixup::StepResult) {
    let result = match step {
        Ok(outcome) => match outcome.status {
            StepStatus::Idle => FixupStepResult::Idle,
            StepStatus::Exposed { .. } => FixupStepResult::Exposed,
            StepStatus::Drained { .. } => return,
            StepStatus::TopologyCompleted { .. } => FixupStepResult::Completed,
            StepStatus::Stalled => FixupStepResult::Stalled,
            StepStatus::Contended => FixupStepResult::Contended,
        },
        Err(_) => FixupStepResult::Failed,
    };
    metrics::fixup_step(kind, result);
}
