//! Bounded, deduplicating process-local Structure Maintenance scheduling.
//!
//! Each `(LogicalIndexId, TreeKey, PartitionKey)` occupies at most one
//! admission slot across pending and running work. Capacity, worker count,
//! retry backoff, and steps per execution are bounded. Active indexes register
//! for bounded, cursor-resuming scans of their persistent `MaintenanceHint`
//! prefix (`0x07`) on open, queue saturation, deferred recovery-age expiry,
//! topology-blocked completion, and bounded transient-error backoff, sleeping
//! with zero polling when idle. The split and merge state machines live in
//! [`crate::maintenance`].

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::{Arc, MutexGuard};
use std::time::{Duration, Instant};

use tracing::{Instrument as _, Span};

use crate::api::{ErrorKind, LogicalIndexId, PartitionKey, Result, RuntimeConfig};
use crate::maintenance::{fixup as maintenance_fixup, merge, split};
use crate::observe::labels::{FixupAdmission, FixupExecution, FixupKind, FixupStepResult};
use crate::observe::{metrics, trace};
use crate::storage::backend::{Backend, ScanLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::IndexManifest;
use crate::storage::{LogicalScanCursor, maintenance_hints};

use super::RuntimeInner;
use super::lifecycle::{RetryPolicy, now_unix_millis};
use super::{reads, writes};

/// Maximum active Logical Indexes tracked for persistent hint recovery.
const MAX_TRACKED_INDEXES: usize = 1_024;

/// Maximum persistent hint keys read per bounded recovery scan page.
const HINT_SCAN_PAGE_ITEMS: usize = 64;

/// Maximum encoded bytes read per bounded recovery scan page.
const HINT_SCAN_PAGE_BYTES: usize = 64 * 1024;

/// Maximum consecutive transient-error rescans per index without progress.
const MAX_TRANSIENT_ERROR_RESCANS: u32 = 8;

/// Pending fresh-scan trigger for one tracked index.
#[derive(Clone, Copy)]
enum ScanNeed {
    None,
    Now,
    At(Instant),
}

/// Per-index persistent `MaintenanceHint` recovery scan state.
struct TrackedIndex {
    manifest: Arc<IndexManifest>,
    /// Resumable cursor inside `LogicalRange::maintenance_hints(manifest)`.
    cursor: Option<LogicalScanCursor>,
    scan_need: ScanNeed,
    /// True while one worker is scanning a page for this index.
    scanning: bool,
    /// True if a merge or graph exposure is waiting on another partition's
    /// topology transition; triggers an immediate rescan once any split or
    /// merge completes.
    rescan_on_completion: bool,
    consecutive_error_rescans: u32,
    last_touched: u64,
}

impl TrackedIndex {
    const fn is_idle(&self) -> bool {
        !self.scanning && self.cursor.is_none() && matches!(self.scan_need, ScanNeed::None)
    }

    fn request_immediate(&mut self) {
        self.scan_need = ScanNeed::Now;
        self.consecutive_error_rescans = 0;
    }

    fn schedule_at(&mut self, at: Instant) {
        // Never delay an already-pending immediate rescan behind a later timer.
        self.scan_need = match self.scan_need {
            ScanNeed::Now => ScanNeed::Now,
            ScanNeed::At(existing) => ScanNeed::At(existing.min(at)),
            ScanNeed::None => ScanNeed::At(at),
        };
    }

    fn schedule_transient_error(&mut self, config: &RuntimeConfig, now: Instant) {
        if self.consecutive_error_rescans >= MAX_TRANSIENT_ERROR_RESCANS {
            return;
        }
        let shift = self.consecutive_error_rescans.min(31);
        let delay = config
            .retry_initial_backoff()
            .checked_mul(1_u32.checked_shl(shift).unwrap_or(u32::MAX))
            .map_or(config.retry_max_backoff(), |backoff| {
                backoff.min(config.retry_max_backoff())
            });
        self.consecutive_error_rescans = self.consecutive_error_rescans.saturating_add(1);
        self.schedule_at(now + delay);
    }
}

/// One bounded persistent-hint scan page selected for a worker.
struct ScanJob {
    index: LogicalIndexId,
    manifest: Arc<IndexManifest>,
    cursor: Option<LogicalScanCursor>,
    item_limit: usize,
}

/// Next worker action when the in-memory Fixup queue is empty.
enum ScanSchedule {
    Run(ScanJob),
    Wait(Option<Instant>),
}

/// One unit of demand-driven Structure Maintenance: one partition of one tree
/// of one Logical Index. `Debug` stays redacted through [`TreeKey`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct FixupKey {
    index: LogicalIndexId,
    tree_key: TreeKey,
    partition: PartitionKey,
}

/// One admitted Fixup carrying its offering handle's Manifest identity.
struct FixupOffer {
    key: FixupKey,
    manifest: Arc<IndexManifest>,
    /// A yielded worker keeps advancing without waiting for recovery age.
    continuing: bool,
}

/// Cumulative, privacy-safe observations of the process-local Fixup queue.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct FixupStats {
    enqueued: u64,
    duplicate: u64,
    saturated: u64,
    settled: u64,
    stalled: u64,
    yielded: u64,
    retired: u64,
}

impl FixupStats {
    fn record(&mut self, execution: FixupExecution) {
        let counter = match execution {
            FixupExecution::Settled => &mut self.settled,
            FixupExecution::Stalled => &mut self.stalled,
            FixupExecution::Yielded => &mut self.yielded,
            FixupExecution::Retired => &mut self.retired,
        };
        *counter = counter.saturating_add(1);
    }
}

/// Batched queue-offer counts emitted outside the queue lock.
#[derive(Default)]
struct AdmissionBatch {
    enqueued: u64,
    duplicate: u64,
    saturated: u64,
}

impl AdmissionBatch {
    fn record(&mut self, admission: FixupAdmission) {
        match admission {
            FixupAdmission::Enqueued => self.enqueued += 1,
            FixupAdmission::Duplicate => self.duplicate += 1,
            FixupAdmission::Saturated => self.saturated += 1,
        }
    }

    fn report(&self) {
        for (admission, count) in [
            (FixupAdmission::Enqueued, self.enqueued),
            (FixupAdmission::Duplicate, self.duplicate),
            (FixupAdmission::Saturated, self.saturated),
        ] {
            if count > 0 {
                metrics::fixup_admission(admission, count);
            }
        }
    }
}

/// Post-execution hint-recovery action derived from one bounded [`drive`] pass.
enum RecoveryAction {
    None,
    Defer(Duration),
    WaitForCompletion,
    TopologyCompleted,
    Error(ErrorKind),
}

/// Result of one bounded Fixup execution.
struct FixupOutcome {
    execution: FixupExecution,
    action: RecoveryAction,
    followups: Vec<PartitionKey>,
    made_progress: bool,
}

impl FixupOutcome {
    const fn new() -> Self {
        Self {
            execution: FixupExecution::Retired,
            action: RecoveryAction::None,
            followups: Vec::new(),
            made_progress: false,
        }
    }

    fn finish(mut self, execution: FixupExecution, action: RecoveryAction) -> Self {
        self.execution = execution;
        self.action = action;
        self
    }
}

/// The bounded, deduplicating process-local Fixup queue.
///
/// `admitted` holds every key with a slot, pending or running, so offers during
/// execution coalesce instead of queueing behind the running worker.
pub(crate) struct FixupQueue {
    pending: VecDeque<FixupOffer>,
    admitted: HashSet<FixupKey>,
    capacity: usize,
    stats: FixupStats,
    tracked_indexes: BTreeMap<LogicalIndexId, TrackedIndex>,
    touch_seq: u64,
}

impl FixupQueue {
    pub(crate) fn new(capacity: usize) -> Self {
        debug_assert!(capacity > 0, "the Runtime configuration validates it");
        Self {
            pending: VecDeque::new(),
            admitted: HashSet::new(),
            capacity,
            stats: FixupStats::default(),
            tracked_indexes: BTreeMap::new(),
            touch_seq: 0,
        }
    }

    /// Registers an Active index for startup and overflow hint recovery.
    fn register_index(&mut self, manifest: Arc<IndexManifest>) {
        let index = manifest.logical_index_id();
        self.touch_seq = self.touch_seq.saturating_add(1);
        let seq = self.touch_seq;
        if let Some(entry) = self.tracked_indexes.get_mut(&index) {
            entry.manifest = manifest;
            entry.request_immediate();
            entry.last_touched = seq;
            return;
        }
        if self.tracked_indexes.len() >= MAX_TRACKED_INDEXES {
            let victim = self
                .tracked_indexes
                .iter()
                .filter(|(_, entry)| entry.is_idle())
                .min_by_key(|(_, entry)| entry.last_touched)
                .or_else(|| {
                    self.tracked_indexes
                        .iter()
                        .filter(|(_, entry)| !entry.scanning)
                        .min_by_key(|(_, entry)| entry.last_touched)
                })
                .map(|(&id, _)| id);
            if let Some(id) = victim {
                self.tracked_indexes.remove(&id);
            }
        }
        self.tracked_indexes.insert(
            index,
            TrackedIndex {
                manifest,
                cursor: None,
                scan_need: ScanNeed::Now,
                scanning: false,
                rescan_on_completion: false,
                consecutive_error_rescans: 0,
                last_touched: seq,
            },
        );
    }

    fn unregister_index(&mut self, index: LogicalIndexId) {
        self.tracked_indexes.remove(&index);
    }

    fn has_pending_scan_or_timer(&self) -> bool {
        self.tracked_indexes.values().any(|entry| {
            !entry.scanning
                && (entry.cursor.is_some() || !matches!(entry.scan_need, ScanNeed::None))
        })
    }

    /// Picks the next bounded hint-recovery scan page when the queue is empty.
    fn next_scan_job(&mut self, now: Instant) -> ScanSchedule {
        let free_slots = self.capacity.saturating_sub(self.backlog());
        if free_slots == 0 {
            return ScanSchedule::Wait(None);
        }
        let item_limit = free_slots.min(HINT_SCAN_PAGE_ITEMS);
        let mut earliest_retry: Option<Instant> = None;
        for (&index, entry) in &mut self.tracked_indexes {
            if entry.scanning {
                continue;
            }
            if let Some(cursor) = entry.cursor.take() {
                entry.scanning = true;
                return ScanSchedule::Run(ScanJob {
                    index,
                    manifest: Arc::clone(&entry.manifest),
                    cursor: Some(cursor),
                    item_limit,
                });
            }
            match entry.scan_need {
                ScanNeed::None => {}
                ScanNeed::At(at) if at > now => {
                    earliest_retry = Some(earliest_retry.map_or(at, |existing| existing.min(at)));
                }
                ScanNeed::Now | ScanNeed::At(_) => {
                    entry.scan_need = ScanNeed::None;
                    entry.scanning = true;
                    return ScanSchedule::Run(ScanJob {
                        index,
                        manifest: Arc::clone(&entry.manifest),
                        cursor: None,
                        item_limit,
                    });
                }
            }
        }
        ScanSchedule::Wait(earliest_retry)
    }

    fn apply_outcome(
        &mut self,
        index: LogicalIndexId,
        action: RecoveryAction,
        made_progress: bool,
        config: &RuntimeConfig,
    ) {
        if matches!(
            action,
            RecoveryAction::Error(ErrorKind::IndexNotFound | ErrorKind::IndexDropping)
        ) {
            self.unregister_index(index);
            return;
        }
        let Some(entry) = self.tracked_indexes.get_mut(&index) else {
            return;
        };
        if made_progress {
            entry.consecutive_error_rescans = 0;
        }
        match action {
            RecoveryAction::None => {}
            RecoveryAction::Defer(wait) => entry.schedule_at(Instant::now() + wait),
            RecoveryAction::WaitForCompletion => entry.rescan_on_completion = true,
            RecoveryAction::TopologyCompleted => {
                if entry.rescan_on_completion {
                    entry.rescan_on_completion = false;
                    entry.scan_need = ScanNeed::Now;
                }
            }
            RecoveryAction::Error(
                ErrorKind::ContentionExhausted
                | ErrorKind::CommitOutcomeUnknown
                | ErrorKind::RetryableAbort,
            ) => entry.schedule_transient_error(config, Instant::now()),
            RecoveryAction::Error(_) => {}
        }
    }

    fn backlog(&self) -> usize {
        self.admitted.len()
    }

    /// Admits one offered Fixup under the deduplication and capacity policy.
    fn offer(&mut self, key: FixupKey, manifest: &Arc<IndexManifest>) -> FixupAdmission {
        if self.admitted.contains(&key) {
            self.stats.duplicate = self.stats.duplicate.saturating_add(1);
            return FixupAdmission::Duplicate;
        }
        if self.backlog() >= self.capacity {
            self.stats.saturated = self.stats.saturated.saturating_add(1);
            if let Some(entry) = self.tracked_indexes.get_mut(&key.index) {
                entry.request_immediate();
            }
            return FixupAdmission::Saturated;
        }
        self.admitted.insert(key.clone());
        self.pending.push_back(FixupOffer {
            key,
            manifest: Arc::clone(manifest),
            continuing: false,
        });
        self.stats.enqueued = self.stats.enqueued.saturating_add(1);
        FixupAdmission::Enqueued
    }

    fn offer_batch<I>(&mut self, manifest: &Arc<IndexManifest>, partitions: I) -> AdmissionBatch
    where
        I: IntoIterator<Item = (TreeKey, PartitionKey)>,
    {
        let index = manifest.logical_index_id();
        let mut batch = AdmissionBatch::default();
        for (tree_key, partition) in partitions {
            batch.record(self.offer(
                FixupKey {
                    index,
                    tree_key,
                    partition,
                },
                manifest,
            ));
        }
        batch
    }

    fn pop(&mut self) -> Option<FixupOffer> {
        self.pending.pop_front()
    }

    fn finish(&mut self, key: &FixupKey) {
        self.admitted.remove(key);
    }

    fn yield_back(&mut self, offer: &FixupOffer) {
        debug_assert!(self.admitted.contains(&offer.key));
        self.pending.push_back(FixupOffer {
            key: offer.key.clone(),
            manifest: Arc::clone(&offer.manifest),
            continuing: true,
        });
    }

    /// Drops every pending Fixup, keeping only running admissions.
    fn drain_pending(&mut self) -> usize {
        while let Some(offer) = self.pending.pop_front() {
            self.admitted.remove(&offer.key);
        }
        self.backlog()
    }
}

impl<B: Backend> RuntimeInner<B> {
    /// Registers an Active Logical Index for bounded persistent-hint recovery.
    pub(crate) fn register_index_for_maintenance(&self, manifest: &Arc<IndexManifest>) {
        if self.config().maintenance_workers() == 0 || !self.is_accepting() {
            return;
        }
        self.lock_fixups().register_index(Arc::clone(manifest));
        self.fixup_available.notify_one();
    }

    /// Unregisters a dropped Logical Index from persistent hint recovery.
    pub(crate) fn unregister_index_for_maintenance(&self, index: LogicalIndexId) {
        self.lock_fixups().unregister_index(index);
    }

    /// Offers one batch of discovered partitions to the bounded Fixup queue.
    pub(crate) fn offer_fixups<I>(&self, manifest: &Arc<IndexManifest>, partitions: I)
    where
        I: IntoIterator<Item = (TreeKey, PartitionKey)>,
    {
        if self.config().maintenance_workers() == 0 || !self.is_accepting() {
            return;
        }
        let batch = self.lock_fixups().offer_batch(manifest, partitions);
        // Facade calls and wakeups stay outside the queue lock.
        batch.report();
        self.report_fixup_backlog(metrics::fixup_backlog);
        self.wake_workers(batch.enqueued);
    }

    /// Returns the cumulative Fixup queue statistics.
    pub(crate) fn fixup_stats(&self) -> FixupStats {
        self.lock_fixups().stats
    }

    /// Starts the configured maintenance workers, counted in Runtime activity
    /// until they exit so the backend stays alive across every bounded step.
    pub(crate) fn start_maintenance(self: &Arc<Self>) {
        for _ in 0..self.config().maintenance_workers() {
            self.begin_worker_activity();
            let guard = WorkerGuard {
                inner: Arc::clone(self),
            };
            drop(self.executor.spawn(run_worker(guard)));
        }
    }

    /// Stops Fixup admission and cancels queued work that has not begun.
    pub(crate) fn stop_maintenance(&self) {
        self.maintenance_cancel.cancel();
        self.clear_queue_for_shutdown();
    }

    fn clear_queue_for_shutdown(&self) {
        {
            let mut queue = self.lock_fixups();
            queue.drain_pending();
            queue.tracked_indexes.clear();
        }
        self.report_fixup_backlog(metrics::fixup_backlog);
    }

    fn wake_workers(&self, count: u64) {
        for _ in 0..count {
            self.fixup_available.notify_one();
        }
    }

    /// Waits for the next Fixup, running bounded persistent-hint recovery scans
    /// when the in-memory queue is empty, or returns `None` once stopped.
    async fn next_fixup(&self) -> Option<FixupOffer> {
        loop {
            let notified = self.fixup_available.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.maintenance_cancel.is_cancelled() {
                self.clear_queue_for_shutdown();
                return None;
            }
            let schedule = {
                let mut queue = self.lock_fixups();
                if let Some(offer) = queue.pop() {
                    return Some(offer);
                }
                queue.next_scan_job(Instant::now())
            };
            match schedule {
                ScanSchedule::Run(job) => {
                    self.run_hint_scan_page(job).await;
                }
                ScanSchedule::Wait(deadline) => {
                    let sleep = async {
                        match deadline {
                            Some(at) => {
                                tokio::time::sleep_until(tokio::time::Instant::from_std(at)).await
                            }
                            None => std::future::pending().await,
                        }
                    };
                    tokio::select! {
                        biased;
                        () = self.maintenance_cancel.cancelled() => {
                            self.clear_queue_for_shutdown();
                            return None;
                        }
                        () = notified => {}
                        () = sleep => {}
                    }
                }
            }
        }
    }

    /// Scans one bounded page of persisted `MaintenanceHint`s and enqueues them.
    async fn run_hint_scan_page(&self, job: ScanJob) {
        let mut scan_guard = ScanningGuard {
            inner: self,
            index: job.index,
            active: true,
        };
        if self.maintenance_cancel.is_cancelled() {
            return;
        }
        let Some(backend) = self.accepting_backend() else {
            return;
        };
        let limits = ScanLimits {
            item_limit: job.item_limit.max(1),
            byte_limit: HINT_SCAN_PAGE_BYTES,
        };
        let scanned = async {
            let mut txn = reads::open_validated_read(backend.as_ref(), &job.manifest).await?;
            maintenance_hints::scan_page(&mut txn, &job.manifest, job.cursor.as_ref(), limits).await
        }
        .await;

        let batch = {
            let mut queue = self.lock_fixups();
            scan_guard.active = false;
            match scanned {
                Ok((hints, next_cursor)) => {
                    let batch = if !self.maintenance_cancel.is_cancelled() && self.is_accepting() {
                        queue.offer_batch(&job.manifest, hints)
                    } else {
                        AdmissionBatch::default()
                    };
                    if let Some(entry) = queue.tracked_indexes.get_mut(&job.index) {
                        entry.scanning = false;
                        entry.cursor = next_cursor;
                    }
                    batch
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        ErrorKind::IndexNotFound | ErrorKind::IndexDropping
                    ) =>
                {
                    queue.unregister_index(job.index);
                    AdmissionBatch::default()
                }
                Err(error) => {
                    if let Some(entry) = queue.tracked_indexes.get_mut(&job.index) {
                        entry.scanning = false;
                        entry.cursor = None;
                        if error.kind() != ErrorKind::Corruption
                            && !self.maintenance_cancel.is_cancelled()
                        {
                            entry.schedule_transient_error(self.config(), Instant::now());
                        }
                    }
                    AdmissionBatch::default()
                }
            }
        };
        // Facade calls and wakeups stay outside the queue lock.
        batch.report();
        if batch.enqueued > 0 {
            self.report_fixup_backlog(metrics::fixup_backlog);
            self.wake_workers(batch.enqueued.saturating_sub(1));
        }
    }

    /// Publishes the latest backlog without racing an older gauge update.
    ///
    /// Recorder callbacks never hold the queue lock.
    fn report_fixup_backlog(&self, mut publish: impl FnMut(usize)) {
        loop {
            let reporting = match self.fixup_reporting.try_lock() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::WouldBlock) => return,
                // A recorder panic cannot damage the queue or this unit guard.
                Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
            };
            let backlog = self.lock_fixups().backlog();
            publish(backlog);
            drop(reporting);
            if self.lock_fixups().backlog() == backlog {
                return;
            }
        }
    }

    fn lock_fixups(&self) -> MutexGuard<'_, FixupQueue> {
        self.fixups
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Clears `TrackedIndex::scanning` if a scan task is aborted or panics.
struct ScanningGuard<'a, B: Backend> {
    inner: &'a RuntimeInner<B>,
    index: LogicalIndexId,
    active: bool,
}

impl<B: Backend> Drop for ScanningGuard<'_, B> {
    fn drop(&mut self) {
        if self.active
            && let Some(entry) = self
                .inner
                .lock_fixups()
                .tracked_indexes
                .get_mut(&self.index)
        {
            entry.scanning = false;
        }
    }
}

/// Runs one maintenance worker until maintenance stops.
async fn run_worker<B: Backend>(guard: WorkerGuard<B>) {
    let inner = &guard.inner;
    while let Some(offer) = inner.next_fixup().await {
        let execution = {
            let mut running = RunningFixup {
                inner,
                offer: &offer,
                outcome: None,
            };
            let span = trace::fixup_span(offer.key.index, offer.key.partition, &offer.key.tree_key);
            let outcome = drive(inner, &offer).instrument(span).await;
            let execution = outcome.execution;
            running.outcome = Some(outcome);
            execution
        };
        metrics::fixup_execution(execution);
        inner.lock_fixups().stats.record(execution);
    }
}

/// Releases a running Fixup's queue slot even when the worker is aborted.
struct RunningFixup<'a, B: Backend> {
    inner: &'a RuntimeInner<B>,
    offer: &'a FixupOffer,
    outcome: Option<FixupOutcome>,
}

impl<B: Backend> Drop for RunningFixup<'_, B> {
    fn drop(&mut self) {
        let accepting = self.inner.is_accepting() && !self.inner.maintenance_cancel.is_cancelled();
        let outcome = self.outcome.take();
        let (can_yield, batch, wake_for_scan) = {
            let mut queue = self.inner.lock_fixups();
            let can_yield = accepting
                && outcome
                    .as_ref()
                    .is_some_and(|out| out.execution == FixupExecution::Yielded);
            if can_yield {
                queue.yield_back(self.offer);
            } else {
                queue.finish(&self.offer.key);
            }
            let batch = if accepting && let Some(out) = outcome {
                let batch = queue.offer_batch(
                    &self.offer.manifest,
                    out.followups
                        .into_iter()
                        .map(|partition| (self.offer.key.tree_key.clone(), partition)),
                );
                queue.apply_outcome(
                    self.offer.key.index,
                    out.action,
                    out.made_progress,
                    self.inner.config(),
                );
                batch
            } else {
                AdmissionBatch::default()
            };
            let wake_for_scan = accepting && !can_yield && queue.has_pending_scan_or_timer();
            (can_yield, batch, wake_for_scan)
        };
        batch.report();
        self.inner.report_fixup_backlog(metrics::fixup_backlog);
        let wakes = if can_yield {
            1
        } else if batch.enqueued > 0 {
            batch.enqueued
        } else {
            u64::from(wake_for_scan)
        };
        self.inner.wake_workers(wakes);
    }
}

/// Owns one worker's lifecycle activity from spawn until the task is gone.
struct WorkerGuard<B: Backend> {
    inner: Arc<RuntimeInner<B>>,
}

impl<B: Backend> Drop for WorkerGuard<B> {
    fn drop(&mut self) {
        self.inner.finish_activity();
    }
}

/// Drives one offered partition through its next bounded state-machine steps.
async fn drive<B: Backend>(inner: &Arc<RuntimeInner<B>>, offer: &FixupOffer) -> FixupOutcome {
    let mut out = FixupOutcome::new();
    let Some(backend) = inner.accepting_backend() else {
        return out;
    };
    let retry = RetryPolicy::for_fixup(inner.config());
    let attempts = inner.config().fixup_attempts();
    let mut recovery = (!offer.continuing).then(|| inner.config());
    for _ in 0..attempts {
        if inner.maintenance_cancel.is_cancelled() {
            return out.finish(FixupExecution::Retired, RecoveryAction::None);
        }
        let key = &offer.key;
        let step = maintenance_fixup::advance(
            &*backend,
            &offer.manifest,
            &key.tree_key,
            key.partition,
            maintenance_fixup::StepPolicy {
                now_unix_millis: now_unix_millis(),
                recovery: recovery.take(),
                retry: &retry,
                graph: Some(&inner.graph_maintenance),
            },
        )
        .await;
        match step {
            Ok(maintenance_fixup::Advance::Stale { hint_present }) => {
                if hint_present && !inner.maintenance_cancel.is_cancelled() {
                    clear_stale_hint(
                        &*backend,
                        &offer.manifest,
                        &key.tree_key,
                        key.partition,
                        &retry,
                        &inner.maintenance_cancel,
                    )
                    .await;
                }
                return out.finish(FixupExecution::Settled, RecoveryAction::None);
            }
            Ok(maintenance_fixup::Advance::Deferred { wait }) => {
                return out.finish(FixupExecution::Settled, RecoveryAction::Defer(wait));
            }
            Ok(maintenance_fixup::Advance::WaitingOnTopology { followup }) => {
                out.followups.extend(followup);
                return out.finish(FixupExecution::Settled, RecoveryAction::WaitForCompletion);
            }
            Ok(maintenance_fixup::Advance::Split { step, followups }) => {
                observe_split_step(&step);
                trace::fixup_kind(&Span::current(), FixupKind::Split);
                match step {
                    Ok(split::Advance::Idle) => {
                        return out.finish(FixupExecution::Settled, RecoveryAction::None);
                    }
                    Ok(split::Advance::Completed { .. }) => {
                        out.followups.extend(followups.into_iter().flatten());
                        out.made_progress = true;
                        return out
                            .finish(FixupExecution::Settled, RecoveryAction::TopologyCompleted);
                    }
                    Ok(
                        split::Advance::Began { .. }
                        | split::Advance::Exposed { .. }
                        | split::Advance::Drained { .. },
                    ) => out.made_progress = true,
                    Err(error) => {
                        return out
                            .finish(FixupExecution::Retired, RecoveryAction::Error(error.kind()));
                    }
                }
            }
            Ok(maintenance_fixup::Advance::Merge {
                step,
                followups,
                no_ready_target,
            }) => {
                observe_merge_step(&step);
                trace::fixup_kind(&Span::current(), FixupKind::Merge);
                out.followups.extend(followups);
                match step {
                    Ok(merge::Advance::Idle) => {
                        let action = if no_ready_target {
                            RecoveryAction::WaitForCompletion
                        } else {
                            RecoveryAction::None
                        };
                        return out.finish(FixupExecution::Settled, action);
                    }
                    Ok(merge::Advance::Completed) => {
                        out.made_progress = true;
                        return out
                            .finish(FixupExecution::Settled, RecoveryAction::TopologyCompleted);
                    }
                    Ok(merge::Advance::Stalled) => {
                        return out
                            .finish(FixupExecution::Stalled, RecoveryAction::WaitForCompletion);
                    }
                    Ok(merge::Advance::Began | merge::Advance::Drained { .. }) => {
                        out.made_progress = true;
                    }
                    Err(error) => {
                        return out
                            .finish(FixupExecution::Retired, RecoveryAction::Error(error.kind()));
                    }
                }
            }
            Err(error) => {
                return out.finish(FixupExecution::Retired, RecoveryAction::Error(error.kind()));
            }
        }
    }
    out.finish(FixupExecution::Yielded, RecoveryAction::None)
}

/// Best-effort, update-protected deletion of a stale `MaintenanceHint`.
async fn clear_stale_hint<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    retry: &RetryPolicy,
    cancel: &tokio_util::sync::CancellationToken,
) {
    let mut failed_attempts = 0_u32;
    loop {
        if cancel.is_cancelled() {
            return;
        }
        let attempted = async {
            let mut txn = writes::open_validated_write(backend, manifest).await?;
            match maintenance_hints::delete_if_stale(&mut txn, tree_key, partition).await {
                Ok(true) => txn.commit().await,
                Ok(false) => {
                    txn.rollback().await;
                    Ok(())
                }
                Err(error) => {
                    txn.rollback().await;
                    Err(error)
                }
            }
        }
        .await;
        match attempted {
            Ok(()) => return,
            Err(error) if error.kind() == ErrorKind::RetryableAbort => {
                if retry.would_exhaust(failed_attempts) {
                    return;
                }
                retry.wait(failed_attempts).await;
                failed_attempts += 1;
            }
            Err(_) => return,
        }
    }
}

/// Records one split advance result without exposing partition identity.
fn observe_split_step(step: &Result<split::Advance>) {
    let result = match step {
        Ok(split::Advance::Idle) => FixupStepResult::Idle,
        Ok(split::Advance::Began { .. }) => FixupStepResult::Began,
        Ok(split::Advance::Exposed { .. }) => FixupStepResult::Exposed,
        Ok(split::Advance::Drained { .. }) => return,
        Ok(split::Advance::Completed { .. }) => FixupStepResult::Completed,
        Err(_) => FixupStepResult::Failed,
    };
    metrics::fixup_step(FixupKind::Split, result);
}

/// Records one merge advance result without exposing partition identity.
fn observe_merge_step(step: &Result<merge::Advance>) {
    let result = match step {
        Ok(merge::Advance::Idle) => FixupStepResult::Idle,
        Ok(merge::Advance::Began) => FixupStepResult::Began,
        Ok(merge::Advance::Drained { .. }) => return,
        Ok(merge::Advance::Stalled) => FixupStepResult::Stalled,
        Ok(merge::Advance::Completed) => FixupStepResult::Completed,
        Err(_) => FixupStepResult::Failed,
    };
    metrics::fixup_step(FixupKind::Merge, result);
}

#[cfg(test)]
mod tests {
    use std::future::{Future, ready};
    use std::time::Duration;

    use super::*;
    use crate::api::{DataType, IndexConfig, Metric, Result, RuntimeConfig, Value};
    use crate::runtime::Runtime;
    use crate::storage::backend::{AdmissionBudget, Capabilities, HardLimits};
    use crate::storage::test_support::FailingTxn;
    use crate::storage::values::IndexLifecycle;

    fn manifest(id: u64) -> Arc<IndexManifest> {
        Arc::new(
            IndexManifest::new(
                IndexLifecycle::Active,
                LogicalIndexId::new(id).expect("nonzero"),
                IndexConfig::new(1, Metric::L2).expect("valid config"),
                [0_u8; 32],
            )
            .expect("valid manifest"),
        )
    }

    fn tree_key(bucket: i64) -> TreeKey {
        TreeKey::encode(&[DataType::I64], &[Value::I64(bucket)]).expect("canonical key")
    }

    fn key(manifest: &Arc<IndexManifest>, bucket: i64, partition: u64) -> FixupKey {
        FixupKey {
            index: manifest.logical_index_id(),
            tree_key: tree_key(bucket),
            partition: PartitionKey::new(partition).expect("nonzero"),
        }
    }

    #[test]
    fn duplicate_offers_coalesce_while_pending() {
        let manifest = manifest(1);
        let mut queue = FixupQueue::new(4);
        assert_eq!(
            queue.offer(key(&manifest, 1, 1), &manifest),
            FixupAdmission::Enqueued
        );
        assert_eq!(
            queue.offer(key(&manifest, 1, 1), &manifest),
            FixupAdmission::Duplicate
        );
        assert_eq!(queue.pending.len(), 1);
        assert_eq!(queue.stats.enqueued, 1);
        assert_eq!(queue.stats.duplicate, 1);
        // A distinct partition of the same tree and the same partition of a
        // distinct tree are both new keys.
        assert_eq!(
            queue.offer(key(&manifest, 1, 2), &manifest),
            FixupAdmission::Enqueued
        );
        assert_eq!(
            queue.offer(key(&manifest, 2, 1), &manifest),
            FixupAdmission::Enqueued
        );
        assert_eq!(queue.pending.len(), 3);
    }

    #[test]
    fn saturation_drops_offers_and_running_slots_count() {
        let manifest = manifest(1);
        let mut queue = FixupQueue::new(2);
        assert_eq!(
            queue.offer(key(&manifest, 1, 1), &manifest),
            FixupAdmission::Enqueued
        );
        assert_eq!(
            queue.offer(key(&manifest, 1, 2), &manifest),
            FixupAdmission::Enqueued
        );
        // Pending plus running reached the capacity.
        assert_eq!(
            queue.offer(key(&manifest, 1, 3), &manifest),
            FixupAdmission::Saturated
        );
        assert_eq!(queue.stats.saturated, 1);

        // A running Fixup keeps its slot against new offers.
        let first = queue.pop().expect("one pending offer");
        assert_eq!(queue.backlog(), 2);
        assert_eq!(
            queue.offer(key(&manifest, 1, 3), &manifest),
            FixupAdmission::Saturated
        );
        // A duplicate of the running key still coalesces rather than failing.
        assert_eq!(
            queue.offer(key(&manifest, 1, 1), &manifest),
            FixupAdmission::Duplicate
        );

        queue.finish(&first.key);
        assert_eq!(queue.backlog(), 1);
        // The still-pending second offer keeps its slot; the freed slot
        // admits again.
        assert_eq!(queue.admitted.len(), 1);
        assert_eq!(
            queue.offer(key(&manifest, 1, 3), &manifest),
            FixupAdmission::Enqueued
        );
        let second = queue.pop().expect("pending offer");
        assert_eq!(second.key.partition.get(), 2);
        let third = queue.pop().expect("pending offer");
        assert_eq!(third.key.partition.get(), 3);
        queue.finish(&second.key);
        queue.finish(&third.key);
        assert!(queue.admitted.is_empty());
    }

    #[test]
    fn pop_is_fifo_and_drain_keeps_running() {
        let manifest = manifest(1);
        let mut queue = FixupQueue::new(4);
        for partition in 1..=3_u64 {
            assert_eq!(
                queue.offer(key(&manifest, 1, partition), &manifest),
                FixupAdmission::Enqueued
            );
        }
        let first = queue.pop().expect("first pending");
        assert_eq!(first.key.partition.get(), 1);
        queue.drain_pending();
        // Pending work is cancelled; the running admission survives.
        assert!(queue.pending.is_empty());
        assert_eq!(queue.backlog(), 1);
        assert_eq!(queue.admitted.len(), 1);
        assert!(queue.pop().is_none());
        queue.finish(&first.key);
        assert!(queue.admitted.is_empty());
        assert_eq!(queue.backlog(), 0);
    }

    /// A backend whose every operation fails: Fixup executions retire
    /// immediately, which exercises worker pickup and slot hygiene.
    struct FailingBackend;

    impl Backend for FailingBackend {
        type ReadTxn<'backend> = FailingTxn;

        type WriteTxn<'backend> = FailingTxn;

        fn hard_limits(&self) -> HardLimits {
            HardLimits {
                max_key_bytes: usize::MAX,
                max_value_bytes: usize::MAX,
            }
        }

        fn admission_budget(&self) -> AdmissionBudget {
            AdmissionBudget {
                max_mutations: usize::MAX,
                max_mutation_bytes: usize::MAX,
                mutation_key_overhead_bytes: 0,
            }
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                transactional_clear_range: false,
            }
        }

        async fn shutdown(&self) {}

        fn begin_read(&self) -> impl Future<Output = Result<Self::ReadTxn<'_>>> + Send + '_ {
            ready(Ok(FailingTxn))
        }

        fn begin_write(&self) -> impl Future<Output = Result<Self::WriteTxn<'_>>> + Send + '_ {
            ready(Ok(FailingTxn))
        }
    }

    fn failing_runtime(workers: usize, capacity: usize) -> Runtime<FailingBackend> {
        let config = RuntimeConfig::default()
            .with_maintenance(workers, capacity)
            .expect("valid maintenance config");
        Runtime::new(FailingBackend, config).expect("multi-thread runtime")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn backlog_publication_catches_a_concurrent_drain() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;

        let runtime = failing_runtime(0, 4);
        let inner = Arc::clone(&runtime.handle.inner);
        let manifest = manifest(1);
        assert_eq!(
            inner.lock_fixups().offer(key(&manifest, 0, 1), &manifest),
            FixupAdmission::Enqueued
        );
        let observed = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let reporting_inner = Arc::clone(&inner);
        let reporting_observed = Arc::clone(&observed);
        let reporter = std::thread::spawn(move || {
            let mut paused = false;
            reporting_inner.report_fixup_backlog(|backlog| {
                if !paused {
                    paused = true;
                    entered_tx.send(()).expect("test is waiting");
                    release_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("release reporter");
                }
                reporting_observed.store(backlog, Ordering::SeqCst);
            });
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("publisher started");
        assert_eq!(inner.lock_fixups().drain_pending(), 0);
        inner.report_fixup_backlog(|backlog| observed.store(backlog, Ordering::SeqCst));
        release_tx.send(()).expect("reporter is waiting");
        reporter.join().expect("reporter finished");
        assert_eq!(
            observed.load(Ordering::SeqCst),
            0,
            "quiescent queue must not retain an older nonzero gauge"
        );
        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn backlog_publication_allows_reentrant_queue_changes() {
        let runtime = failing_runtime(0, 4);
        let inner = &runtime.handle.inner;
        let manifest = manifest(1);
        inner.lock_fixups().offer(key(&manifest, 0, 1), &manifest);
        let observed = std::cell::Cell::new(usize::MAX);
        inner.report_fixup_backlog(|backlog| {
            if backlog != 0 {
                inner.lock_fixups().drain_pending();
                inner.report_fixup_backlog(|current| observed.set(current));
            }
            observed.set(backlog);
        });
        assert_eq!(observed.get(), 0);
        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn backlog_publication_recovers_after_recorder_panic() {
        let runtime = failing_runtime(0, 4);
        let inner = &runtime.handle.inner;
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            inner.report_fixup_backlog(|_| panic!("recorder failed"));
        }));
        assert!(failed.is_err());
        let mut observed = None;
        inner.report_fixup_backlog(|backlog| observed = Some(backlog));
        assert_eq!(observed, Some(0));
        runtime.shutdown().await.expect("shutdown");
    }

    /// Polls `condition` with a generous real-time bound.
    async fn eventually(mut condition: impl FnMut() -> bool) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !condition() {
            assert!(
                std::time::Instant::now() < deadline,
                "condition not met within the time bound"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn workers_execute_and_retire_without_leaking_slots() {
        let runtime = failing_runtime(2, 4);
        let manifest = manifest(1);
        runtime.handle.inner.offer_fixups(
            &manifest,
            [(tree_key(1), PartitionKey::new(1).expect("nonzero"))],
        );
        eventually(|| runtime.handle.inner.lock_fixups().admitted.is_empty()).await;
        let stats = runtime.handle.inner.fixup_stats();
        assert_eq!(stats.enqueued, 1);
        assert_eq!(stats.retired, 1);
        assert_eq!(stats.settled, 0);
        let (pending, backlog) = {
            let queue = runtime.handle.inner.lock_fixups();
            (queue.pending.len(), queue.backlog())
        };
        assert_eq!((pending, backlog), (0, 0));
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn saturated_queue_drops_and_later_offers_admit() {
        let runtime = failing_runtime(1, 1);
        let manifest = manifest(1);
        let first = (tree_key(1), PartitionKey::new(1).expect("nonzero"));
        let second = (tree_key(1), PartitionKey::new(2).expect("nonzero"));
        // One batch holds the queue lock across both admissions, so a worker
        // cannot retire the first offer before the second encounters capacity.
        runtime
            .handle
            .inner
            .offer_fixups(&manifest, [first, second.clone()]);
        eventually(|| runtime.handle.inner.lock_fixups().admitted.is_empty()).await;
        let stats = runtime.handle.inner.fixup_stats();
        assert_eq!(stats.enqueued, 1);
        assert_eq!(stats.saturated, 1);
        assert_eq!(stats.duplicate, 0);
        // After the first retired, the second key admits and retires too.
        runtime.handle.inner.offer_fixups(&manifest, [second]);
        eventually(|| {
            let queue = runtime.handle.inner.lock_fixups();
            queue.admitted.is_empty() && queue.stats.retired == 2
        })
        .await;
        runtime.shutdown().await.expect("shutdown succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_cancels_pending_and_stops_workers() {
        let runtime = failing_runtime(1, 8);
        let manifest = manifest(1);
        for partition in 1..=8_u64 {
            runtime.handle.inner.offer_fixups(
                &manifest,
                [(tree_key(1), PartitionKey::new(partition).expect("nonzero"))],
            );
        }
        runtime.shutdown().await.expect("shutdown succeeds");
        {
            let queue = runtime.handle.inner.lock_fixups();
            assert!(queue.pending.is_empty());
            assert!(queue.admitted.is_empty());
            assert_eq!(queue.backlog(), 0);
        }
        // Offers after shutdown are dropped without being counted or run.
        let retired = runtime.handle.inner.fixup_stats().retired;
        runtime.handle.inner.offer_fixups(
            &manifest,
            [(tree_key(1), PartitionKey::new(9).expect("nonzero"))],
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
        let stats = runtime.handle.inner.fixup_stats();
        assert_eq!(stats.retired, retired);
        assert!(runtime.handle.inner.lock_fixups().pending.is_empty());
    }
}
