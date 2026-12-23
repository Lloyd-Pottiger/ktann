//! Stateless maintenance workers executing queued Fixups.
//!
//! Each worker pops one [`FixupOffer`] from [`super::FixupQueue`], drives
//! [`crate::maintenance::fixup`] for at most [`MAX_STEPS_PER_TURN`] steps,
//! re-offers follow-ups or yielded progress, and forwards rare recovery signals
//! to [`super::scanner::ScannerControl`]. Workers never run hint scans, own
//! sleep timers, or evaluate remote-progress probes.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use tracing::{Instrument as _, Span};

use crate::api::{ErrorKind, PartitionKey, TreeId};
use crate::maintenance::fixup::{self as maintenance_fixup, StepStatus};
use crate::observe::labels::{FixupExecution, FixupKind, FixupStepResult};
use crate::observe::{metrics, trace};
use crate::storage::backend::{Backend, TxnPriority};
use crate::storage::keys;
use crate::storage::maintenance_hints::{self, StaleHint};
use crate::storage::values::IndexManifest;

use super::super::lifecycle::RetryPolicy;
use super::super::{RuntimeInner, writes};
use super::{AdmissionBatch, FixupOffer, WorkerGuard, backlog_delta, lock};

/// Maximum state-machine steps one worker executes for a single offered
/// partition per turn before yielding the partition back to the FIFO queue.
const MAX_STEPS_PER_TURN: usize = 8;

/// Maximum `Ready`-leaf stale hints deleted in one write transaction.
///
/// Absent, internal, and `ReceivingSplit` stale hints protect no `LeafCounter`
/// and run in one page-sized batch; `Ready` leaves protect their `LeafCounter`
/// and chunk tightly so concurrent foreground writes do not amplify aborts
/// across unrelated cold leaves.
const STALE_LEAF_CLEANUP_BATCH: usize = 16;

/// Maximum write transaction attempts per stale-hint cleanup chunk across
/// epoch-diff drops and bisection after `RetryableAbort`.
const MAX_STALE_CHUNK_ATTEMPTS: usize = 6;

/// Result of one bounded Fixup execution turn.
pub(super) struct FixupOutcome {
    pub(super) execution: FixupExecution,
    /// The error that ended the turn, if any, for `HintScanner`'s recovery.
    pub(super) error: Option<ErrorKind>,
    pub(super) followups: Vec<PartitionKey>,
    /// Non-actionable leaf targets whose `MaintenanceHint` was marked without
    /// protecting their `LeafCounter` (split target promotion or atomic leaf
    /// merge targets), queued for delayed local confirmation.
    pub(super) confirm_hints: Vec<PartitionKey>,
    /// Monotonic start time of this turn (captured before its first snapshot),
    /// used to detect topology completions that committed while a stalled turn
    /// was in flight.
    pub(super) started_at: Instant,
    /// Some step of the turn committed. Conservative: a step that found its
    /// transition already applied by a peer (`AlreadyExposed`) or a drain with
    /// nothing to move also counts, which at most resets the index's
    /// error-rescan backoff.
    pub(super) made_progress: bool,
    /// Some step completed a split, merge, or root collapse, potentially
    /// unblocking a stalled same-tree merge.
    pub(super) topology_completed: bool,
    /// Some step ended with an unknown commit outcome, so the turn may have
    /// left unrecorded hints or unblocked a stalled merge.
    pub(super) unknown_outcome: bool,
}

impl FixupOutcome {
    fn new(started_at: Instant) -> Self {
        Self {
            execution: FixupExecution::Retired,
            error: None,
            followups: Vec::new(),
            confirm_hints: Vec::new(),
            started_at,
            made_progress: false,
            topology_completed: false,
            unknown_outcome: false,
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
            if outcome.error == Some(ErrorKind::Corruption) {
                let key = &offer.key;
                trace::fixup_corruption(key.index, Some((key.tree_id, key.partition)));
            }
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
            // back in line; otherwise stalled turns stay parked in
            // `ScannerControl::stalled_merges` until a same-tree
            // `topology_completed` moves them into local confirmation, and
            // failed turns keep the scanner's backoff.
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
            if out.error == Some(ErrorKind::IndexNotFound) {
                self.inner.release_dropped_index(self.offer.key.index);
            } else {
                let eff = lock(&maint.control).apply_worker_outcome(
                    self.offer,
                    &out,
                    batch.saturated > 0,
                    self.inner.config(),
                    Instant::now(),
                );
                wake_scanner |= eff.wake_scanner;
                if let Some(sat) = eff.saturated {
                    metrics::fixup_recovery_saturated(sat.error_kind);
                    trace::fixup_recovery_backoff_saturated(sat.index, sat.error_kind, sat.attempt);
                }
            }
        }
        if wake_scanner {
            maint.scanner_notify.notify_one();
        }
    }
}

/// Drives one offered partition through at most [`MAX_STEPS_PER_TURN`] steps.
async fn drive<B: Backend>(inner: &Arc<RuntimeInner<B>>, offer: &FixupOffer) -> FixupOutcome {
    let mut out = FixupOutcome::new(Instant::now());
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
            Ok(maintenance_fixup::Preflight::Stale { hint_present, view }) => {
                if hint_present && !inner.maintenance_cancel.is_cancelled() {
                    clear_stale_hints(
                        &*backend,
                        &offer.manifest,
                        &[(key.tree_id, key.partition, view)],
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
                out.unknown_outcome |= error.kind() == ErrorKind::CommitOutcomeUnknown;
                return out.finish(FixupExecution::Retired, Some(error.kind()));
            }
        };
        out.followups.extend(outcome.followups);
        out.confirm_hints.extend(outcome.confirm_hints);
        match outcome.status {
            StepStatus::Idle => return out.finish(FixupExecution::Settled, None),
            // Waits for a same-tree topology completion to provide a `Ready`
            // merge target; `ScannerControl` re-admits it via local confirmation.
            StepStatus::Stalled => return out.finish(FixupExecution::Stalled, None),
            // Hot underfull leaf or contended merge: park behind per-partition
            // exponential cooldown without triggering index-wide error backoff.
            StepStatus::Contended => return out.finish(FixupExecution::Contended, None),
            StepStatus::Exposed { .. } | StepStatus::Drained { .. } => {
                out.made_progress = true;
            }
            StepStatus::TopologyCompleted { .. } => {
                out.made_progress = true;
                out.topology_completed = true;
                return out.finish(FixupExecution::Settled, None);
            }
        }
    }
    out.finish(FixupExecution::Yielded, None)
}

/// Best-effort deletion of stale `MaintenanceHint`s after protecting only the
/// exact keys required for each deleted hint (ADR 0032).
///
/// Structure-only candidates (absent, internal, or `ReceivingSplit`, which
/// protect only `Header`) run together in one batch; `Ready`-leaf candidates
/// (which protect `[Header, LeafCounter]`) chunk to
/// [`STALE_LEAF_CLEANUP_BATCH`] so concurrent writes do not amplify aborts
/// across unrelated cold leaves. Each write transaction coalesces `Manifest`
/// with candidate views in one read round trip and drops changed hot leaves
/// (or bisects unchanged batches) on `RetryableAbort`.
pub(super) async fn clear_stale_hints<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    candidates: &[StaleHint],
    cancel: &tokio_util::sync::CancellationToken,
) {
    if candidates.is_empty() || cancel.is_cancelled() {
        return;
    }
    let mut structure_only = Vec::new();
    let mut ready_leaves = Vec::new();
    for &(tree_id, partition, view) in candidates {
        if maintenance_hints::needs_counter_fence(view) {
            ready_leaves.push((tree_id, partition));
        } else {
            structure_only.push((tree_id, partition));
        }
    }
    let max_mutations = backend.admission_budget().max_mutations.max(1);
    for chunk in structure_only.chunks(max_mutations) {
        if !clear_stale_chunk(backend, manifest, chunk.to_vec(), cancel).await {
            return;
        }
    }
    let ready_batch = STALE_LEAF_CLEANUP_BATCH.min(max_mutations);
    for chunk in ready_leaves.chunks(ready_batch) {
        if !clear_stale_chunk(backend, manifest, chunk.to_vec(), cancel).await {
            return;
        }
    }
}

/// One queued write attempt inside [`clear_stale_chunk`].
struct StaleCleanupBatch {
    candidates: Vec<(TreeId, PartitionKey)>,
    previous: Option<Vec<StaleHint>>,
}

/// Cleans one chunk of stale hints with coalesced prefetch, epoch-diff hot-leaf
/// filtering, and bounded bisection on `RetryableAbort`.
///
/// Returns `false` when the index disappeared or maintenance was cancelled so
/// the caller skips remaining chunks.
async fn clear_stale_chunk<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    initial: Vec<(TreeId, PartitionKey)>,
    cancel: &tokio_util::sync::CancellationToken,
) -> bool {
    let index = manifest.logical_index_id();
    let mut work = VecDeque::from([StaleCleanupBatch {
        candidates: initial,
        previous: None,
    }]);
    let mut attempts_left = MAX_STALE_CHUNK_ATTEMPTS;

    while let Some(StaleCleanupBatch {
        candidates: batch,
        previous,
    }) = work.pop_front()
    {
        if cancel.is_cancelled() {
            return false;
        }
        if batch.is_empty() || attempts_left == 0 {
            continue;
        }
        attempts_left -= 1;

        let mut prefetch = Vec::with_capacity(batch.len() * 2);
        for &(tree_id, partition) in &batch {
            prefetch.push(keys::header_key(index, tree_id, partition).into());
            prefetch.push(keys::leaf_counter_key(index, tree_id, partition).into());
        }
        let mut txn = match writes::open_validated_write_with_prefetch(
            backend,
            manifest,
            TxnPriority::Background,
            prefetch,
        )
        .await
        {
            Ok(txn) => txn,
            Err(error) if error.kind() == ErrorKind::IndexNotFound => return false,
            Err(_) => return true,
        };
        let staged = match maintenance_hints::delete_stale_batch(
            &mut txn,
            &batch,
            previous.as_deref(),
        )
        .await
        {
            Ok(staged) => staged,
            Err(error) => {
                txn.rollback().await;
                return error.kind() != ErrorKind::IndexNotFound;
            }
        };
        if !staged.split_off.is_empty() && attempts_left > 0 {
            work.push_back(StaleCleanupBatch {
                candidates: staged.split_off,
                previous: None,
            });
        }
        if staged.staged.is_empty() || cancel.is_cancelled() {
            txn.rollback().await;
            if cancel.is_cancelled() {
                return false;
            }
            continue;
        }
        match txn.commit().await {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::RetryableAbort => {
                // Avoid retrying one unchanged candidate repeatedly under churn.
                let single_repeat = previous.is_some() && staged.staged.len() == 1;
                if !single_repeat && attempts_left > 0 {
                    let retry_keys: Vec<(TreeId, PartitionKey)> = staged
                        .staged
                        .iter()
                        .map(|&(tree_id, partition, _)| (tree_id, partition))
                        .collect();
                    work.push_front(StaleCleanupBatch {
                        candidates: retry_keys,
                        previous: Some(staged.staged),
                    });
                }
            }
            Err(error) if error.kind() == ErrorKind::IndexNotFound => return false,
            Err(_) => {}
        }
    }
    true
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
