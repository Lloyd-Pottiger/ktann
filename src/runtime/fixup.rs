//! Bounded, deduplicating process-local Structure Maintenance scheduling.
//!
//! Each `(LogicalIndexId, TreeKey, PartitionKey)` occupies at most one
//! admission slot across pending and running work. Capacity, worker count,
//! retry backoff, and steps per execution are bounded. Active indexes register
//! for bounded, cursor-resuming scans of their persistent `MaintenanceHint`
//! prefix (`0x07`) on open, idempotent reopen, queue saturation, deferred
//! recovery-age expiry, per-tree topology-blocked completion, capped
//! transient-error backoff, and optional low-frequency jittered background
//! sweeps. Only one idle worker owns the wakeup timer at a time (eliminating
//! W-worker thundering herds), tracked indexes scan round-robin, and scanned
//! hint pages shuffle before admission to prevent multi-writer stampedes. The
//! split and merge state machines live in [`crate::maintenance`].

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ops::Bound;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tracing::{Instrument as _, Span};
use xxhash_rust::xxh3::xxh3_64;

use crate::api::{ErrorKind, LogicalIndexId, PartitionKey, Result, RuntimeConfig};
use crate::maintenance::{fixup as maintenance_fixup, graph, merge, split};
use crate::observe::labels::{FixupAdmission, FixupExecution, FixupKind, FixupStepResult};
use crate::observe::{metrics, trace};
use crate::storage::backend::{Backend, ScanLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::IndexManifest;
use crate::storage::{LogicalScanCursor, maintenance_hints};

use super::RuntimeInner;
use super::lifecycle::{
    RetryPolicy, backoff_interval, full_jitter, half_jitter, next_jitter_word, now_unix_millis,
};
use super::{reads, writes};

/// Maximum active Logical Indexes tracked for persistent hint recovery.
const MAX_TRACKED_INDEXES: usize = 1_024;

/// Maximum persistent hint keys read per bounded recovery scan page.
const HINT_SCAN_PAGE_ITEMS: usize = 64;

/// Maximum encoded bytes read per bounded recovery scan page.
const HINT_SCAN_PAGE_BYTES: usize = 64 * 1024;

/// Upper backoff cap for persistent-hint recovery rescans, kept separate from
/// the short foreground retry cap (`100 ms`) so sustained outages settle into
/// low-frequency jittered retries without abandoning hints.
const RESCAN_MAX_BACKOFF: Duration = Duration::from_secs(30);

/// Maximum topology-blocked partitions tracked per index before falling back
/// to index-wide completion rescans.
const MAX_BLOCKED_PARTITIONS_PER_INDEX: usize = 256;

/// Pending fresh-scan trigger for one tracked index.
#[derive(Clone, Copy)]
enum ScanNeed {
    None,
    Now,
    At(Instant),
}

/// One armed single-worker wakeup timer owned by an idle maintenance worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TimerClaim {
    id: u64,
    deadline: Instant,
}

/// Transient-error backoff saturation signal emitted outside the queue lock.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SaturatedRecovery {
    index: LogicalIndexId,
    error_kind: ErrorKind,
    attempt: u32,
}

/// Per-index persistent `MaintenanceHint` recovery scan state.
struct TrackedIndex {
    manifest: Arc<IndexManifest>,
    /// Resumable cursor inside `LogicalRange::maintenance_hints(manifest)`.
    cursor: Option<LogicalScanCursor>,
    scan_need: ScanNeed,
    /// True while one worker is scanning a page for this index.
    scanning: bool,
    /// True while `scan_need` already holds an active transient-error wave
    /// backoff so concurrent worker failures in the same wave do not increment
    /// `consecutive_error_rescans` multiple times.
    error_rescan_pending: bool,
    /// Per-tree partitions waiting on another partition's topology transition
    /// in the same tree so completions in healthy trees never trigger rescans.
    blocked_partitions: HashMap<TreeKey, Vec<PartitionKey>>,
    blocked_count: usize,
    blocked_overflow: bool,
    /// Monotonic counter bumped on every `TopologyCompleted` for this index so
    /// a racing `WaitForCompletion` never parks behind a completion it missed.
    topology_epoch: u64,
    consecutive_error_rescans: u32,
    last_touched: u64,
}

impl TrackedIndex {
    fn new(
        manifest: Arc<IndexManifest>,
        scan_now: bool,
        last_touched: u64,
        topology_epoch: u64,
    ) -> Self {
        Self {
            manifest,
            cursor: None,
            scan_need: if scan_now {
                ScanNeed::Now
            } else {
                ScanNeed::None
            },
            scanning: false,
            error_rescan_pending: false,
            blocked_partitions: HashMap::new(),
            blocked_count: 0,
            blocked_overflow: false,
            topology_epoch,
            consecutive_error_rescans: 0,
            last_touched,
        }
    }

    fn is_idle(&self) -> bool {
        !self.scanning
            && self.cursor.is_none()
            && matches!(self.scan_need, ScanNeed::None)
            && self.blocked_count == 0
            && !self.blocked_overflow
    }

    fn is_due(&self, now: Instant) -> bool {
        !self.scanning
            && (self.cursor.is_some()
                || matches!(self.scan_need, ScanNeed::Now)
                || matches!(self.scan_need, ScanNeed::At(at) if at <= now))
    }

    fn request_immediate(&mut self) {
        self.scan_need = ScanNeed::Now;
        self.error_rescan_pending = false;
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

    /// Schedules one full-jittered backoff rescan wave for a transient error.
    ///
    /// Increments `consecutive_error_rescans` only on the wave transition
    /// (`!error_rescan_pending` and not already `ScanNeed::Now`) so `W`
    /// concurrent worker failures count as a single wave. Never silently
    /// abandons retries: emits a [`SaturatedRecovery`] signal only once the
    /// pre-jitter backoff interval reaches the rescan cap (or shift saturates)
    /// while continuing capped retries.
    fn schedule_transient_error(
        &mut self,
        index: LogicalIndexId,
        error_kind: ErrorKind,
        config: &RuntimeConfig,
        now: Instant,
    ) -> Option<SaturatedRecovery> {
        if self.error_rescan_pending || matches!(self.scan_need, ScanNeed::Now) {
            return None;
        }
        let wave = self.consecutive_error_rescans;
        let max_backoff = config.retry_max_backoff().max(RESCAN_MAX_BACKOFF);
        let interval = backoff_interval(config.retry_initial_backoff(), max_backoff, wave);
        let delay = if interval.is_zero() {
            Duration::ZERO
        } else {
            full_jitter(interval, next_jitter_word())
        };
        self.consecutive_error_rescans = self.consecutive_error_rescans.saturating_add(1);
        self.error_rescan_pending = true;
        self.schedule_at(now + delay);
        (interval >= max_backoff || wave >= 31).then_some(SaturatedRecovery {
            index,
            error_kind,
            attempt: self.consecutive_error_rescans,
        })
    }

    fn record_blocked(&mut self, tree_key: &TreeKey, partition: PartitionKey) {
        if self.blocked_overflow {
            return;
        }
        if self
            .blocked_partitions
            .get(tree_key)
            .is_some_and(|partitions| partitions.contains(&partition))
        {
            return;
        }
        if self.blocked_count >= MAX_BLOCKED_PARTITIONS_PER_INDEX {
            self.blocked_partitions.clear();
            self.blocked_count = 0;
            self.blocked_overflow = true;
            return;
        }
        self.blocked_partitions
            .entry(tree_key.clone())
            .or_default()
            .push(partition);
        self.blocked_count += 1;
    }

    fn take_unblocked(&mut self, tree_key: &TreeKey) -> Unblocked {
        if let Some(partitions) = self.blocked_partitions.remove(tree_key) {
            self.blocked_count = self.blocked_count.saturating_sub(partitions.len());
            return Unblocked::Partitions(partitions);
        }
        if self.blocked_overflow {
            self.blocked_overflow = false;
            self.scan_need = ScanNeed::Now;
            self.error_rescan_pending = false;
            return Unblocked::RescanAll;
        }
        Unblocked::None
    }
}

enum Unblocked {
    None,
    Partitions(Vec<PartitionKey>),
    RescanAll,
}

/// Classifies whether a fixup or hint-scan error is transient and warrants
/// bounded backoff recovery rather than failing closed or unregistering.
const fn is_transient_fixup_error(kind: ErrorKind) -> bool {
    matches!(
        kind,
        ErrorKind::ContentionExhausted
            | ErrorKind::CommitOutcomeUnknown
            | ErrorKind::RetryableAbort
            | ErrorKind::Backend
            | ErrorKind::DeadlineExceeded
            | ErrorKind::LimitExceeded
            | ErrorKind::TransactionTooLarge
            | ErrorKind::Other
    )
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
    Wait(Option<TimerClaim>),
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

    fn merge(&mut self, other: Self) {
        self.enqueued += other.enqueued;
        self.duplicate += other.duplicate;
        self.saturated += other.saturated;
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

/// Side effects collected under the queue lock in [`FixupQueue::apply_outcome`]
/// and executed outside the lock.
#[derive(Default)]
struct OutcomeEffect {
    saturated: Option<SaturatedRecovery>,
    unregistered: Option<LogicalIndexId>,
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
    /// Round-robin cursor so one busy index cannot starve later tracked indexes.
    scan_after: Option<LogicalIndexId>,
    /// Currently armed single-worker wakeup timer, if any.
    active_timer: Option<TimerClaim>,
    next_timer_id: u64,
    /// Optional low-frequency jittered periodic sweep interval across idle
    /// tracked indexes.
    background_hint_sweep: Option<Duration>,
    next_sweep_at: Option<Instant>,
    /// Set once by [`RuntimeInner::stop_maintenance`] under the queue lock so
    /// racing `offer_fixups` or `register_index` calls cannot repopulate after
    /// shutdown drains the queue.
    closed: bool,
    touch_seq: u64,
    /// Global monotonic counter backing per-index `topology_epoch` (including
    /// untracked indexes so racing completions never strand `WaitForCompletion`).
    topology_epoch: u64,
}

impl FixupQueue {
    pub(crate) fn new(capacity: usize, background_hint_sweep: Option<Duration>) -> Self {
        debug_assert!(capacity > 0, "the Runtime configuration validates it");
        Self {
            pending: VecDeque::new(),
            admitted: HashSet::new(),
            capacity,
            stats: FixupStats::default(),
            tracked_indexes: BTreeMap::new(),
            scan_after: None,
            active_timer: None,
            next_timer_id: 0,
            background_hint_sweep,
            next_sweep_at: None,
            closed: false,
            touch_seq: 0,
            topology_epoch: 0,
        }
    }

    fn topology_epoch_for(&self, index: LogicalIndexId) -> u64 {
        self.tracked_indexes
            .get(&index)
            .map_or(self.topology_epoch, |entry| entry.topology_epoch)
    }

    /// Registers or touches an Active index for persistent hint recovery.
    ///
    /// Returns whether a sleeping worker should be nudged (either because an
    /// immediate scan was requested or because a new periodic sweep timer needs
    /// a timer owner).
    fn register_index(
        &mut self,
        manifest: Arc<IndexManifest>,
        scan_now: bool,
        now: Instant,
    ) -> bool {
        if self.closed {
            return false;
        }
        self.ensure_tracked(manifest, scan_now);
        let armed_sweep = self.ensure_sweep_scheduled(now);
        scan_now || (armed_sweep && self.needs_timer_owner(now))
    }

    fn ensure_tracked(&mut self, manifest: Arc<IndexManifest>, scan_now: bool) {
        let index = manifest.logical_index_id();
        self.touch_seq = self.touch_seq.saturating_add(1);
        let seq = self.touch_seq;
        if let Some(entry) = self.tracked_indexes.get_mut(&index) {
            entry.manifest = manifest;
            if scan_now {
                entry.request_immediate();
            }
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
            TrackedIndex::new(manifest, scan_now, seq, self.topology_epoch),
        );
    }

    fn ensure_sweep_scheduled(&mut self, now: Instant) -> bool {
        if let Some(interval) = self.background_hint_sweep
            && !self.tracked_indexes.is_empty()
            && self.next_sweep_at.is_none()
        {
            self.next_sweep_at = Some(now + half_jitter(interval));
            return true;
        }
        false
    }

    fn unregister_index(&mut self, index: LogicalIndexId) {
        self.tracked_indexes.remove(&index);
        if self.tracked_indexes.is_empty() {
            self.next_sweep_at = None;
        }
    }

    /// Returns the number of tracked indexes that currently have a due scan
    /// (`cursor`, `ScanNeed::Now`, `ScanNeed::At(t <= now)`, or idle when a
    /// periodic background sweep is due). Future timers (`t > now`) are excluded.
    fn due_scan_count(&self, now: Instant) -> u64 {
        let sweep_due =
            !self.tracked_indexes.is_empty() && self.next_sweep_at.is_some_and(|at| at <= now);
        self.tracked_indexes
            .values()
            .filter(|entry| {
                entry.is_due(now)
                    || (sweep_due
                        && !entry.scanning
                        && entry.cursor.is_none()
                        && matches!(entry.scan_need, ScanNeed::None))
            })
            .count() as u64
    }

    /// Promotes idle tracked indexes to `ScanNeed::Now` when the shared
    /// periodic sweep deadline has elapsed, and reschedules `next_sweep_at`.
    fn promote_due_sweep(&mut self, now: Instant) {
        let Some(interval) = self.background_hint_sweep else {
            return;
        };
        if self.tracked_indexes.is_empty() {
            self.next_sweep_at = None;
            return;
        }
        match self.next_sweep_at {
            None => self.next_sweep_at = Some(now + half_jitter(interval)),
            Some(at) if at <= now => {
                self.next_sweep_at = Some(now + half_jitter(interval));
                for entry in self.tracked_indexes.values_mut() {
                    if !entry.scanning
                        && entry.cursor.is_none()
                        && matches!(entry.scan_need, ScanNeed::None)
                    {
                        entry.scan_need = ScanNeed::Now;
                    }
                }
            }
            Some(_) => {}
        }
    }

    /// Returns the earliest future wakeup deadline across tracked indexes and
    /// the optional periodic background hint sweep.
    fn earliest_future_deadline(&self, now: Instant) -> Option<Instant> {
        let mut earliest: Option<Instant> = None;
        for entry in self.tracked_indexes.values() {
            if !entry.scanning
                && entry.cursor.is_none()
                && let ScanNeed::At(at) = entry.scan_need
                && at > now
            {
                earliest = Some(earliest.map_or(at, |existing| existing.min(at)));
            }
        }
        if !self.tracked_indexes.is_empty()
            && let Some(sweep_at) = self.next_sweep_at
            && sweep_at > now
        {
            earliest = Some(earliest.map_or(sweep_at, |existing| existing.min(sweep_at)));
        }
        earliest
    }

    /// Returns whether a future timer exists that is unarmed or strictly
    /// earlier than the currently armed single-worker timer.
    fn needs_timer_owner(&self, now: Instant) -> bool {
        let Some(deadline) = self.earliest_future_deadline(now) else {
            return false;
        };
        match self.active_timer {
            None => true,
            Some(armed) => deadline < armed.deadline,
        }
    }

    /// Picks the next bounded hint-recovery scan page when the queue is empty,
    /// advancing round-robin across `tracked_indexes` and assigning at most one
    /// idle worker to own any future timer.
    fn next_scan_job(&mut self, now: Instant) -> ScanSchedule {
        if self.closed {
            return ScanSchedule::Wait(None);
        }
        self.promote_due_sweep(now);

        let free_slots = self.capacity.saturating_sub(self.backlog());
        if free_slots == 0 {
            return ScanSchedule::Wait(None);
        }
        let item_limit = free_slots.min(HINT_SCAN_PAGE_ITEMS);

        // Round-robin: visit `(scan_after, ..)` first, then wrap `(..=scan_after)`.
        let selected = if let Some(after) = self.scan_after {
            Self::pick_from_range(
                self.tracked_indexes
                    .range_mut((Bound::Excluded(after), Bound::Unbounded)),
                now,
                item_limit,
            )
            .or_else(|| {
                Self::pick_from_range(
                    self.tracked_indexes
                        .range_mut((Bound::Unbounded, Bound::Included(after))),
                    now,
                    item_limit,
                )
            })
        } else {
            Self::pick_from_range(self.tracked_indexes.iter_mut(), now, item_limit)
        };

        if let Some(job) = selected {
            self.scan_after = Some(job.index);
            return ScanSchedule::Run(job);
        }

        match self.earliest_future_deadline(now) {
            None => ScanSchedule::Wait(None),
            Some(deadline) => {
                let should_own = match self.active_timer {
                    None => true,
                    Some(armed) => deadline < armed.deadline,
                };
                if should_own {
                    self.next_timer_id = self.next_timer_id.wrapping_add(1);
                    let claim = TimerClaim {
                        id: self.next_timer_id,
                        deadline,
                    };
                    self.active_timer = Some(claim);
                    ScanSchedule::Wait(Some(claim))
                } else {
                    ScanSchedule::Wait(None)
                }
            }
        }
    }

    fn pick_from_range<'a>(
        iter: impl Iterator<Item = (&'a LogicalIndexId, &'a mut TrackedIndex)>,
        now: Instant,
        item_limit: usize,
    ) -> Option<ScanJob> {
        for (&index, entry) in iter {
            if entry.scanning {
                continue;
            }
            if let Some(cursor) = entry.cursor.take() {
                entry.scanning = true;
                return Some(ScanJob {
                    index,
                    manifest: Arc::clone(&entry.manifest),
                    cursor: Some(cursor),
                    item_limit,
                });
            }
            match entry.scan_need {
                ScanNeed::None => {}
                ScanNeed::At(at) if at > now => {}
                ScanNeed::Now | ScanNeed::At(_) => {
                    entry.scan_need = ScanNeed::None;
                    entry.error_rescan_pending = false;
                    entry.scanning = true;
                    return Some(ScanJob {
                        index,
                        manifest: Arc::clone(&entry.manifest),
                        cursor: None,
                        item_limit,
                    });
                }
            }
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "applies fixup execution outcome to per-index and per-tree tracking in one queue-lock pass"
    )]
    fn apply_outcome(
        &mut self,
        manifest: &Arc<IndexManifest>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        started_topology_epoch: u64,
        action: RecoveryAction,
        made_progress: bool,
        config: &RuntimeConfig,
        now: Instant,
        batch: &mut AdmissionBatch,
    ) -> OutcomeEffect {
        let index = manifest.logical_index_id();
        if matches!(
            action,
            RecoveryAction::Error(ErrorKind::IndexNotFound | ErrorKind::IndexDropping)
        ) {
            self.unregister_index(index);
            return OutcomeEffect {
                saturated: None,
                unregistered: Some(index),
            };
        }

        let mut effect = OutcomeEffect::default();
        if matches!(action, RecoveryAction::TopologyCompleted) {
            self.topology_epoch = self.topology_epoch.wrapping_add(1);
        }
        let next_epoch = self.topology_epoch;
        let needs_tracking = matches!(
            action,
            RecoveryAction::Defer(_) | RecoveryAction::WaitForCompletion
        ) || matches!(action, RecoveryAction::Error(kind) if is_transient_fixup_error(kind));
        if needs_tracking && !self.closed && !self.tracked_indexes.contains_key(&index) {
            self.ensure_tracked(Arc::clone(manifest), false);
        }
        let unblocked = {
            let Some(entry) = self.tracked_indexes.get_mut(&index) else {
                return effect;
            };
            if made_progress {
                entry.consecutive_error_rescans = 0;
            }
            match action {
                RecoveryAction::None => Unblocked::None,
                RecoveryAction::Defer(wait) => {
                    entry.schedule_at(now + wait);
                    Unblocked::None
                }
                RecoveryAction::WaitForCompletion => {
                    if entry.topology_epoch != started_topology_epoch {
                        // A concurrent topology completion raced with this
                        // worker's read snapshot; re-offer immediately rather
                        // than parking behind an already-delivered wakeup.
                        Unblocked::Partitions(vec![partition])
                    } else {
                        entry.record_blocked(tree_key, partition);
                        Unblocked::None
                    }
                }
                RecoveryAction::TopologyCompleted => {
                    entry.topology_epoch = next_epoch;
                    entry.take_unblocked(tree_key)
                }
                RecoveryAction::Error(kind) if is_transient_fixup_error(kind) => {
                    effect.saturated = entry.schedule_transient_error(index, kind, config, now);
                    Unblocked::None
                }
                RecoveryAction::Error(_) => Unblocked::None,
            }
        };

        if let Unblocked::Partitions(partitions) = unblocked {
            let reoffered = self.offer_batch(
                manifest,
                partitions
                    .into_iter()
                    .map(|blocked| (tree_key.clone(), blocked)),
            );
            batch.merge(reoffered);
        }
        effect
    }

    fn backlog(&self) -> usize {
        self.admitted.len()
    }

    /// Admits one offered Fixup under the deduplication and capacity policy.
    fn offer(&mut self, key: FixupKey, manifest: &Arc<IndexManifest>) -> FixupAdmission {
        debug_assert!(!self.closed);
        if self.admitted.contains(&key) {
            self.stats.duplicate = self.stats.duplicate.saturating_add(1);
            return FixupAdmission::Duplicate;
        }
        if self.backlog() >= self.capacity {
            self.stats.saturated = self.stats.saturated.saturating_add(1);
            // Touch or re-insert even if LRU-evicted so persistent hints still
            // recover dropped offers once queue capacity frees up.
            self.ensure_tracked(Arc::clone(manifest), true);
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
        if self.closed {
            return AdmissionBatch::default();
        }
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

    fn finish(&mut self, key: &FixupKey) -> bool {
        self.admitted.remove(key)
    }

    fn yield_back(&mut self, offer: &FixupOffer) {
        debug_assert!(self.admitted.contains(&offer.key));
        self.pending.push_back(FixupOffer {
            key: offer.key.clone(),
            manifest: Arc::clone(&offer.manifest),
            continuing: true,
        });
    }

    /// Drops every pending Fixup, keeping only running admissions, and returns
    /// how many pending slots were removed.
    fn drain_pending(&mut self) -> usize {
        let mut removed = 0_usize;
        while let Some(offer) = self.pending.pop_front() {
            if self.admitted.remove(&offer.key) {
                removed += 1;
            }
        }
        removed
    }

    /// Closes queue admission once on shutdown and returns how many pending
    /// slots were drained.
    fn close_for_shutdown(&mut self) -> usize {
        self.closed = true;
        let drained = self.drain_pending();
        self.tracked_indexes.clear();
        self.next_sweep_at = None;
        self.active_timer = None;
        drained
    }
}

/// Shuffles scanned hints in-place using per-process entropy so concurrent
/// writer processes do not stampede on the lexicographically first partition.
fn shuffle_hints(hints: &mut [(TreeKey, PartitionKey)]) {
    if hints.len() <= 1 {
        return;
    }
    let mut state = next_jitter_word();
    for i in (1..hints.len()).rev() {
        state = xxh3_64(&state.to_le_bytes());
        let j = (state as usize) % (i + 1);
        hints.swap(i, j);
    }
}

fn lock_queue(fixups: &Mutex<FixupQueue>) -> MutexGuard<'_, FixupQueue> {
    fixups
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn backlog_delta(before: usize, after: usize) -> isize {
    isize::try_from(after)
        .unwrap_or(isize::MAX)
        .saturating_sub(isize::try_from(before).unwrap_or(isize::MAX))
}

impl<B: Backend> RuntimeInner<B> {
    /// Registers an Active Logical Index for bounded persistent-hint recovery.
    ///
    /// Pass `scan_now = false` for freshly created empty indexes and freshly
    /// published Bulk Build indexes (which are guaranteed to hold zero hints),
    /// and `scan_now = true` for `open_index` and idempotent create reopens.
    pub(crate) fn register_index_for_maintenance(
        &self,
        manifest: &Arc<IndexManifest>,
        scan_now: bool,
    ) {
        let Some(fixups) = &self.fixups else {
            return;
        };
        if !self.is_accepting() {
            return;
        }
        let should_wake =
            lock_queue(fixups).register_index(Arc::clone(manifest), scan_now, Instant::now());
        if should_wake {
            self.fixup_available.notify_one();
        }
    }

    /// Unregisters a dropped Logical Index from persistent hint recovery and
    /// evicts its pooled Partition Key cursors.
    pub(crate) fn unregister_index_for_maintenance(&self, index: LogicalIndexId) {
        if let Some(fixups) = &self.fixups {
            lock_queue(fixups).unregister_index(index);
        }
        self.key_pool.evict_index(index);
    }

    /// Offers one batch of discovered partitions to the bounded Fixup queue.
    pub(crate) fn offer_fixups<I>(&self, manifest: &Arc<IndexManifest>, partitions: I)
    where
        I: IntoIterator<Item = (TreeKey, PartitionKey)>,
    {
        let Some(fixups) = &self.fixups else {
            return;
        };
        if !self.is_accepting() {
            return;
        }
        let (batch, delta) = {
            let mut queue = lock_queue(fixups);
            let before = queue.backlog();
            let batch = queue.offer_batch(manifest, partitions);
            let after = queue.backlog();
            (batch, backlog_delta(before, after))
        };
        // Facade calls and wakeups stay outside the queue lock.
        batch.report();
        if batch.enqueued > 0 {
            metrics::fixup_backlog_delta(delta);
            self.wake_workers(batch.enqueued);
        }
    }

    /// Returns the cumulative Fixup queue statistics.
    pub(crate) fn fixup_stats(&self) -> FixupStats {
        self.fixups
            .as_ref()
            .map_or_else(FixupStats::default, |fixups| lock_queue(fixups).stats)
    }

    /// Starts the configured maintenance workers, counted in Runtime activity
    /// until they exit so the backend stays alive across every bounded step.
    pub(crate) fn start_maintenance(self: &Arc<Self>) {
        if self.fixups.is_none() {
            return;
        }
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
        if let Some(fixups) = &self.fixups {
            let drained = lock_queue(fixups).close_for_shutdown();
            if drained > 0 {
                metrics::fixup_backlog_delta(backlog_delta(drained, 0));
            }
        }
        self.key_pool.clear();
    }

    fn wake_workers(&self, count: u64) {
        let max_wakes = u64::try_from(self.config().maintenance_workers()).unwrap_or(u64::MAX);
        for _ in 0..count.min(max_wakes) {
            self.fixup_available.notify_one();
        }
    }

    /// Waits for the next Fixup, running bounded persistent-hint recovery scans
    /// when the in-memory queue is empty, or returns `None` once stopped.
    async fn next_fixup(&self) -> Option<(FixupOffer, u64)> {
        let fixups = self.fixups.as_ref()?;
        loop {
            let notified = self.fixup_available.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.maintenance_cancel.is_cancelled() {
                return None;
            }
            let now = Instant::now();
            let (popped, handoff, schedule) = {
                let mut queue = lock_queue(fixups);
                if queue.closed {
                    return None;
                }
                let more_work = |q: &FixupQueue| {
                    self.config().maintenance_workers() > 1
                        && (q.needs_timer_owner(now)
                            || (q.backlog() < q.capacity && q.due_scan_count(now) > 0))
                };
                if let Some(offer) = queue.pop() {
                    let epoch = queue.topology_epoch_for(offer.key.index);
                    (Some((offer, epoch)), more_work(&queue), None)
                } else {
                    let schedule = queue.next_scan_job(now);
                    let handoff = matches!(schedule, ScanSchedule::Run(_)) && more_work(&queue);
                    (None, handoff, Some(schedule))
                }
            };
            if handoff {
                self.fixup_available.notify_one();
            }
            if let Some(popped) = popped {
                return Some(popped);
            }
            match schedule? {
                ScanSchedule::Run(job) => {
                    self.run_hint_scan_page(job).await;
                }
                ScanSchedule::Wait(claim) => {
                    let _timer_guard = claim.map(|claim| TimerGuard {
                        inner: self,
                        timer_id: claim.id,
                    });
                    let sleep = async {
                        match claim {
                            Some(claim) => {
                                tokio::time::sleep_until(tokio::time::Instant::from_std(
                                    claim.deadline,
                                ))
                                .await
                            }
                            None => std::future::pending().await,
                        }
                    };
                    tokio::select! {
                        biased;
                        () = self.maintenance_cancel.cancelled() => return None,
                        () = notified => {}
                        () = sleep => {}
                    }
                }
            }
        }
    }

    /// Scans one bounded page of persisted `MaintenanceHint`s, shuffles it to
    /// spread multi-writer load, and enqueues it.
    async fn run_hint_scan_page(&self, job: ScanJob) {
        let Some(fixups) = &self.fixups else {
            return;
        };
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

        let scanned = scanned.map(|(mut hints, next_cursor)| {
            shuffle_hints(&mut hints);
            (hints, next_cursor)
        });

        let (batch, delta, saturated, unregistered) = {
            let mut queue = lock_queue(fixups);
            scan_guard.active = false;
            let before = queue.backlog();
            let mut saturated = None;
            let mut unregistered = None;
            let batch = match scanned {
                Ok((hints, next_cursor)) => {
                    let empty_full_scan =
                        job.cursor.is_none() && next_cursor.is_none() && hints.is_empty();
                    let batch = if !queue.closed
                        && !self.maintenance_cancel.is_cancelled()
                        && self.is_accepting()
                    {
                        queue.offer_batch(&job.manifest, hints)
                    } else {
                        AdmissionBatch::default()
                    };
                    if let Some(entry) = queue.tracked_indexes.get_mut(&job.index) {
                        entry.scanning = false;
                        entry.cursor = next_cursor;
                        if empty_full_scan {
                            entry.consecutive_error_rescans = 0;
                        }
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
                    unregistered = Some(job.index);
                    AdmissionBatch::default()
                }
                Err(error) => {
                    let closed = queue.closed;
                    if let Some(entry) = queue.tracked_indexes.get_mut(&job.index) {
                        entry.scanning = false;
                        entry.cursor = None;
                        if is_transient_fixup_error(error.kind())
                            && !closed
                            && !self.maintenance_cancel.is_cancelled()
                        {
                            saturated = entry.schedule_transient_error(
                                job.index,
                                error.kind(),
                                self.config(),
                                Instant::now(),
                            );
                        }
                    }
                    AdmissionBatch::default()
                }
            };
            let after = queue.backlog();
            (batch, backlog_delta(before, after), saturated, unregistered)
        };
        if let Some(index) = unregistered {
            self.key_pool.evict_index(index);
        }
        if let Some(sat) = saturated {
            metrics::fixup_recovery_saturated(sat.error_kind);
            trace::fixup_recovery_backoff_saturated(sat.index, sat.error_kind, sat.attempt);
        }
        // Facade calls and wakeups stay outside the queue lock.
        batch.report();
        if batch.enqueued > 0 {
            metrics::fixup_backlog_delta(delta);
            self.wake_workers(batch.enqueued.saturating_sub(1));
        }
    }
}

/// Releases single-worker timer ownership when an idle worker wakes or drops.
struct TimerGuard<'a, B: Backend> {
    inner: &'a RuntimeInner<B>,
    timer_id: u64,
}

impl<B: Backend> Drop for TimerGuard<'_, B> {
    fn drop(&mut self) {
        if let Some(fixups) = &self.inner.fixups {
            let mut queue = lock_queue(fixups);
            if queue
                .active_timer
                .is_some_and(|armed| armed.id == self.timer_id)
            {
                queue.active_timer = None;
            }
        }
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
            && let Some(fixups) = &self.inner.fixups
            && let Some(entry) = lock_queue(fixups).tracked_indexes.get_mut(&self.index)
        {
            entry.scanning = false;
        }
    }
}

/// Runs one maintenance worker until maintenance stops.
async fn run_worker<B: Backend>(guard: WorkerGuard<B>) {
    let inner = &guard.inner;
    while let Some((offer, started_topology_epoch)) = inner.next_fixup().await {
        let execution = {
            let mut running = RunningFixup {
                inner,
                offer: &offer,
                started_topology_epoch,
                outcome: None,
            };
            let span = trace::fixup_span(offer.key.index, offer.key.partition, &offer.key.tree_key);
            let outcome = drive(inner, &offer).instrument(span).await;
            let execution = outcome.execution;
            running.outcome = Some(outcome);
            execution
        };
        metrics::fixup_execution(execution);
    }
}

/// Releases a running Fixup's queue slot and records stats even on task abort.
struct RunningFixup<'a, B: Backend> {
    inner: &'a RuntimeInner<B>,
    offer: &'a FixupOffer,
    started_topology_epoch: u64,
    outcome: Option<FixupOutcome>,
}

impl<B: Backend> Drop for RunningFixup<'_, B> {
    fn drop(&mut self) {
        let Some(fixups) = &self.inner.fixups else {
            return;
        };
        let outcome = self.outcome.take();
        let now = Instant::now();
        let max_other_workers =
            u64::try_from(self.inner.config().maintenance_workers().saturating_sub(1)).unwrap_or(0);
        let (batch, delta, wakes, effect) = {
            let mut queue = lock_queue(fixups);
            let before = queue.backlog();
            if let Some(out) = &outcome {
                queue.stats.record(out.execution);
            }
            let accepting = !queue.closed
                && self.inner.is_accepting()
                && !self.inner.maintenance_cancel.is_cancelled();
            let can_yield = accepting
                && outcome
                    .as_ref()
                    .is_some_and(|out| out.execution == FixupExecution::Yielded);
            if can_yield {
                queue.yield_back(self.offer);
            } else {
                queue.finish(&self.offer.key);
            }
            let mut batch = AdmissionBatch::default();
            let effect = if accepting && let Some(out) = outcome {
                batch = queue.offer_batch(
                    &self.offer.manifest,
                    out.followups
                        .into_iter()
                        .map(|partition| (self.offer.key.tree_key.clone(), partition)),
                );
                queue.apply_outcome(
                    &self.offer.manifest,
                    &self.offer.key.tree_key,
                    self.offer.key.partition,
                    self.started_topology_epoch,
                    out.action,
                    out.made_progress,
                    self.inner.config(),
                    now,
                    &mut batch,
                )
            } else {
                OutcomeEffect::default()
            };
            let after = queue.backlog();
            let delta = backlog_delta(before, after);

            // This worker is immediately looping back to `next_fixup()`, so it
            // handles 1 added item, 1 due scan, or timer ownership itself. Only
            // wake other idle workers for surplus work beyond what this worker
            // will immediately consume.
            let wakes = if !accepting || max_other_workers == 0 {
                0
            } else {
                let added = u64::from(can_yield) + batch.enqueued;
                let due_scans = if queue.backlog() < queue.capacity {
                    queue.due_scan_count(now)
                } else {
                    0
                };
                let bg_work = if due_scans > 0 {
                    due_scans
                } else {
                    u64::from(queue.needs_timer_owner(now))
                };
                let raw = if queue.pending.is_empty() {
                    bg_work.saturating_sub(1)
                } else {
                    added.saturating_sub(1) + bg_work
                };
                raw.min(max_other_workers)
            };
            (batch, delta, wakes, effect)
        };

        if let Some(index) = effect.unregistered {
            self.inner.key_pool.evict_index(index);
        }
        if let Some(sat) = effect.saturated {
            metrics::fixup_recovery_saturated(sat.error_kind);
            trace::fixup_recovery_backoff_saturated(sat.index, sat.error_kind, sat.attempt);
        }
        batch.report();
        metrics::fixup_backlog_delta(delta);
        if wakes > 0 {
            self.inner.wake_workers(wakes);
        }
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
                runtime: Some(inner.as_ref()),
                retry: &retry,
                graph: inner.graph_maintenance.as_ref(),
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
                        &inner.maintenance_cancel,
                    )
                    .await;
                }
                return out.finish(FixupExecution::Settled, RecoveryAction::None);
            }
            Ok(maintenance_fixup::Advance::Deferred { wait }) => {
                return out.finish(FixupExecution::Settled, RecoveryAction::Defer(wait));
            }
            Ok(maintenance_fixup::Advance::Graph { step, recheck }) => {
                observe_graph_step(&step);
                trace::fixup_kind(&Span::current(), FixupKind::Graph);
                match step {
                    Ok(graph::Advance::Idle) => {
                        return out.finish(FixupExecution::Settled, RecoveryAction::None);
                    }
                    Ok(graph::Advance::Built { .. } | graph::Advance::Dropped) => {
                        out.made_progress = true;
                        if !recheck {
                            return out.finish(FixupExecution::Settled, RecoveryAction::None);
                        }
                    }
                    Err(error) => {
                        return out
                            .finish(FixupExecution::Retired, RecoveryAction::Error(error.kind()));
                    }
                }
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
///
/// Advisory cleanup runs a single cancellation-aware write attempt and drops on
/// conflict or error; any remaining hint is harmlessly re-checked later.
async fn clear_stale_hint<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    cancel: &tokio_util::sync::CancellationToken,
) {
    if cancel.is_cancelled() {
        return;
    }
    let Ok(mut txn) = writes::open_validated_write(backend, manifest).await else {
        return;
    };
    if cancel.is_cancelled() {
        txn.rollback().await;
        return;
    }
    match maintenance_hints::delete_if_stale(&mut txn, tree_key, partition).await {
        Ok(true) if !cancel.is_cancelled() => {
            let _ = txn.commit().await;
        }
        Ok(_) | Err(_) => {
            txn.rollback().await;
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

/// Records one decoupled graph advance result without exposing partition identity.
fn observe_graph_step(step: &Result<graph::Advance>) {
    let result = match step {
        Ok(graph::Advance::Idle) => FixupStepResult::Idle,
        Ok(graph::Advance::Built { .. } | graph::Advance::Dropped) => FixupStepResult::Completed,
        Err(_) => FixupStepResult::Failed,
    };
    metrics::fixup_step(FixupKind::Graph, result);
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::api::{IndexConfig, Metric, RuntimeConfig};
    use crate::runtime::Runtime;
    use crate::storage::test_support::{
        FailingBackend, i64_tree_key as tree_key, pk, test_manifest,
    };

    fn manifest(index_id: u64) -> Arc<IndexManifest> {
        Arc::new(test_manifest(
            index_id,
            IndexConfig::new(1, Metric::L2).expect("valid config"),
            [0_u8; 32],
        ))
    }

    fn key(manifest: &Arc<IndexManifest>, bucket: i64, partition: u64) -> FixupKey {
        FixupKey {
            index: manifest.logical_index_id(),
            tree_key: tree_key(bucket),
            partition: pk(partition),
        }
    }

    #[test]
    fn duplicate_offers_coalesce_while_pending() {
        let manifest = manifest(1);
        let mut queue = FixupQueue::new(4, None);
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
        let mut queue = FixupQueue::new(2, None);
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
        // Saturation re-inserts / marks the index for immediate hint recovery.
        assert!(queue.due_scan_count(Instant::now()) == 1);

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

        assert!(queue.finish(&first.key));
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
        assert!(queue.finish(&second.key));
        assert!(queue.finish(&third.key));
        assert!(queue.admitted.is_empty());
    }

    #[test]
    fn pop_is_fifo_and_drain_keeps_running() {
        let manifest = manifest(1);
        let mut queue = FixupQueue::new(4, None);
        for partition in 1..=3_u64 {
            assert_eq!(
                queue.offer(key(&manifest, 1, partition), &manifest),
                FixupAdmission::Enqueued
            );
        }
        let first = queue.pop().expect("first pending");
        assert_eq!(first.key.partition.get(), 1);
        assert_eq!(queue.drain_pending(), 2);
        // Pending work is cancelled; the running admission survives.
        assert!(queue.pending.is_empty());
        assert_eq!(queue.backlog(), 1);
        assert_eq!(queue.admitted.len(), 1);
        assert!(queue.pop().is_none());
        assert!(queue.finish(&first.key));
        assert!(queue.admitted.is_empty());
        assert_eq!(queue.backlog(), 0);
    }

    #[test]
    fn transient_error_wave_increments_once_handles_backend_and_never_abandons() {
        let config = RuntimeConfig::default()
            .with_retry_backoff(Duration::from_millis(10), Duration::from_millis(100))
            .expect("config");
        let m = manifest(1);
        let mut queue = FixupQueue::new(16, None);
        let now = Instant::now();
        queue.register_index(Arc::clone(&m), false, now);

        // 8 concurrent worker failures (including ErrorKind::Backend) count as 1 wave.
        let mut batch = AdmissionBatch::default();
        for worker in 0..8_u64 {
            let eff = queue.apply_outcome(
                &m,
                &tree_key(1),
                pk(worker + 1),
                0,
                RecoveryAction::Error(ErrorKind::Backend),
                false,
                &config,
                now,
                &mut batch,
            );
            assert!(eff.saturated.is_none());
        }
        let entry = queue.tracked_indexes.get(&m.logical_index_id()).unwrap();
        assert_eq!(entry.consecutive_error_rescans, 1);
        assert!(matches!(entry.scan_need, ScanNeed::At(_)));

        // With initial=10ms and max=30s, waves 1..=11 have pre-jitter intervals
        // 20ms..=20.48s (< 30s) and must not emit premature saturation signals;
        // wave 12 (40.96s -> capped at 30s) and beyond emit once per wave while
        // keeping ScanNeed::At scheduled (never abandoned).
        let mut t = now;
        let mut saw_saturated = 0_u32;
        for wave in 1..=15_u32 {
            t += Duration::from_secs(60);
            let ScanSchedule::Run(job) = queue.next_scan_job(t) else {
                panic!("expected rescan wave to remain scheduled forever");
            };
            assert_eq!(job.index, m.logical_index_id());
            queue.tracked_indexes.get_mut(&job.index).unwrap().scanning = false;
            let eff = queue.apply_outcome(
                &m,
                &tree_key(1),
                pk(1),
                0,
                RecoveryAction::Error(ErrorKind::Backend),
                false,
                &config,
                t,
                &mut batch,
            );
            if wave < 12 {
                assert!(
                    eff.saturated.is_none(),
                    "wave {wave} must not saturate before reaching 30s cap"
                );
            } else {
                let sat = eff
                    .saturated
                    .expect("saturated wave must emit recovery signal");
                assert_eq!(sat.error_kind, ErrorKind::Backend);
                assert_eq!(sat.attempt, wave + 1);
                saw_saturated += 1;
            }
            let entry = queue.tracked_indexes.get(&m.logical_index_id()).unwrap();
            assert!(
                matches!(entry.scan_need, ScanNeed::At(_)),
                "transient error recovery must never silently abandon"
            );
        }
        assert_eq!(saw_saturated, 4);

        // Progress resets consecutive_error_rescans back to zero.
        queue.apply_outcome(
            &m,
            &tree_key(1),
            pk(1),
            0,
            RecoveryAction::None,
            true,
            &config,
            t,
            &mut batch,
        );
        assert_eq!(
            queue
                .tracked_indexes
                .get(&m.logical_index_id())
                .unwrap()
                .consecutive_error_rescans,
            0
        );
    }

    #[test]
    fn single_timer_owner_round_robin_and_due_scan_filtering() {
        let mut queue = FixupQueue::new(16, None);
        let now = Instant::now();
        let m1 = manifest(1);
        let m2 = manifest(2);
        let m3 = manifest(3);
        queue.register_index(Arc::clone(&m1), true, now);
        queue.register_index(Arc::clone(&m2), true, now);
        queue.register_index(Arc::clone(&m3), true, now);

        // Round-robin cycles 1 -> 2 -> 3 -> 1 instead of starving later indexes.
        let mut picked = Vec::new();
        for _ in 0..4 {
            let ScanSchedule::Run(job) = queue.next_scan_job(now) else {
                panic!("expected due scan");
            };
            picked.push(job.index.get());
            let entry = queue.tracked_indexes.get_mut(&job.index).unwrap();
            entry.scanning = false;
            entry.request_immediate();
        }
        assert_eq!(picked, vec![1, 2, 3, 1]);

        // Clear immediate flags and install a future timer on index 1.
        for entry in queue.tracked_indexes.values_mut() {
            entry.scan_need = ScanNeed::None;
        }
        let later = now + Duration::from_secs(10);
        queue
            .tracked_indexes
            .get_mut(&m1.logical_index_id())
            .unwrap()
            .schedule_at(later);
        // Future timer is NOT a due scan.
        assert_eq!(queue.due_scan_count(now), 0);
        assert_eq!(queue.due_scan_count(later), 1);

        // Only the first idle worker claims the timer; subsequent idle workers get Wait(None).
        let ScanSchedule::Wait(Some(claim1)) = queue.next_scan_job(now) else {
            panic!("first worker must own timer");
        };
        assert_eq!(claim1.deadline, later);
        assert!(matches!(queue.next_scan_job(now), ScanSchedule::Wait(None)));
        assert!(matches!(queue.next_scan_job(now), ScanSchedule::Wait(None)));

        // An earlier deadline preempts timer ownership cleanly.
        let sooner = now + Duration::from_secs(2);
        queue
            .tracked_indexes
            .get_mut(&m2.logical_index_id())
            .unwrap()
            .schedule_at(sooner);
        let ScanSchedule::Wait(Some(claim2)) = queue.next_scan_job(now) else {
            panic!("earlier deadline must preempt armed timer");
        };
        assert_eq!(claim2.deadline, sooner);
        assert_ne!(claim1.id, claim2.id);
    }

    #[test]
    fn per_tree_blocked_tracking_isolates_healthy_trees() {
        let config = RuntimeConfig::default();
        let m = manifest(1);
        let mut queue = FixupQueue::new(16, None);
        let now = Instant::now();
        queue.register_index(Arc::clone(&m), false, now);

        let mut batch = AdmissionBatch::default();
        let initial_epoch = queue.topology_epoch_for(m.logical_index_id());
        // Partition 5 in tree 1 is waiting on topology.
        queue.apply_outcome(
            &m,
            &tree_key(1),
            pk(5),
            initial_epoch,
            RecoveryAction::WaitForCompletion,
            false,
            &config,
            now,
            &mut batch,
        );
        assert_eq!(batch.enqueued, 0);
        assert_eq!(queue.due_scan_count(now), 0);

        // Completion in healthy tree 2 triggers neither a full-index scan nor re-offers.
        queue.apply_outcome(
            &m,
            &tree_key(2),
            pk(9),
            initial_epoch,
            RecoveryAction::TopologyCompleted,
            true,
            &config,
            now,
            &mut batch,
        );
        assert_eq!(batch.enqueued, 0);
        assert_eq!(queue.due_scan_count(now), 0);

        // Completion in tree 1 directly re-offers blocked partition 5 without full-index scan.
        queue.apply_outcome(
            &m,
            &tree_key(1),
            pk(2),
            initial_epoch,
            RecoveryAction::TopologyCompleted,
            true,
            &config,
            now,
            &mut batch,
        );
        assert_eq!(batch.enqueued, 1);
        assert_eq!(queue.due_scan_count(now), 0);
        let offer = queue.pop().expect("unblocked partition re-offered");
        assert_eq!(offer.key.tree_key, tree_key(1));
        assert_eq!(offer.key.partition, pk(5));
        assert!(queue.finish(&offer.key));

        // Lost-wakeup race regression: Worker B snapshots `stale_epoch` before
        // Worker A commits `TopologyCompleted`, then Worker B returns
        // `WaitForCompletion` and must re-offer instead of parking forever.
        let stale_epoch = queue.topology_epoch_for(m.logical_index_id());
        let mut race_batch = AdmissionBatch::default();
        queue.apply_outcome(
            &m,
            &tree_key(1),
            pk(2),
            stale_epoch,
            RecoveryAction::TopologyCompleted,
            true,
            &config,
            now,
            &mut race_batch,
        );
        assert_eq!(race_batch.enqueued, 0);
        queue.apply_outcome(
            &m,
            &tree_key(1),
            pk(7),
            stale_epoch,
            RecoveryAction::WaitForCompletion,
            false,
            &config,
            now,
            &mut race_batch,
        );
        assert_eq!(race_batch.enqueued, 1);
        let reoffered = queue.pop().expect("racing WaitForCompletion re-offered");
        assert_eq!(reoffered.key.partition, pk(7));
    }

    #[test]
    fn close_for_shutdown_blocks_subsequent_offers_and_registrations() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(4, Some(Duration::from_secs(10)));
        let now = Instant::now();
        assert!(queue.register_index(Arc::clone(&m), true, now));
        assert_eq!(queue.offer_batch(&m, [(tree_key(1), pk(1))]).enqueued, 1);
        assert_eq!(queue.close_for_shutdown(), 1);
        assert!(queue.pending.is_empty());
        assert!(queue.admitted.is_empty());
        assert!(queue.tracked_indexes.is_empty());

        // Post-shutdown offers and registrations are strict no-ops.
        assert!(!queue.register_index(Arc::clone(&m), true, now));
        let batch = queue.offer_batch(&m, [(tree_key(1), pk(2))]);
        assert_eq!(
            (batch.enqueued, batch.duplicate, batch.saturated),
            (0, 0, 0)
        );
        assert!(queue.pending.is_empty());
        assert!(queue.admitted.is_empty());
    }

    #[test]
    fn periodic_background_sweep_wakes_only_idle_indexes() {
        let m1 = manifest(1);
        let m2 = manifest(2);
        let mut queue = FixupQueue::new(16, Some(Duration::from_secs(10)));
        let now = Instant::now();
        // Fresh index skips immediate scan, but schedules the periodic sweep timer.
        assert!(queue.register_index(Arc::clone(&m1), false, now));
        assert_eq!(queue.due_scan_count(now), 0);
        let ScanSchedule::Wait(Some(claim)) = queue.next_scan_job(now) else {
            panic!("sweep timer must be armed");
        };
        assert!(claim.deadline >= now + Duration::from_secs(5));
        assert!(claim.deadline <= now + Duration::from_secs(10));
        queue.active_timer = None;

        // Index 2 has an active long deferral; the sweep must not disturb it.
        queue.register_index(Arc::clone(&m2), false, now);
        let far_defer = now + Duration::from_secs(3_600);
        queue
            .tracked_indexes
            .get_mut(&m2.logical_index_id())
            .unwrap()
            .schedule_at(far_defer);

        // Once the sweep deadline elapses, both immediate-due and idle sweepable
        // indexes are counted in `due_scan_count`, and idle index 1 becomes due
        // while deferred index 2 keeps its far timer.
        let after_sweep = claim.deadline;
        assert_eq!(queue.due_scan_count(after_sweep), 1);
        let m3 = manifest(3);
        queue.register_index(Arc::clone(&m3), true, now);
        assert_eq!(queue.due_scan_count(after_sweep), 2);
        queue.unregister_index(m3.logical_index_id());
        let ScanSchedule::Run(job) = queue.next_scan_job(after_sweep) else {
            panic!("idle index 1 must be swept");
        };
        assert_eq!(job.index, m1.logical_index_id());
        let entry2 = queue.tracked_indexes.get(&m2.logical_index_id()).unwrap();
        assert!(matches!(entry2.scan_need, ScanNeed::At(at) if at == far_defer));
    }

    #[test]
    fn shuffle_hints_preserves_multiset() {
        let original: Vec<(TreeKey, PartitionKey)> =
            (1..=32_u64).map(|i| (tree_key(i as i64), pk(i))).collect();
        let mut shuffled = original.clone();
        shuffle_hints(&mut shuffled);
        assert_eq!(shuffled.len(), original.len());
        let orig_set: HashSet<_> = original.into_iter().collect();
        let shuf_set: HashSet<_> = shuffled.into_iter().collect();
        assert_eq!(orig_set, shuf_set);
    }

    #[test]
    fn backlog_delta_converges_regardless_of_publish_order() {
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        ::metrics::with_local_recorder(&recorder, || {
            // Even if a drain publishes `-1` before an enqueue publishes `+1`,
            // additive gauge deltas converge to exact 0 at quiescence.
            metrics::fixup_backlog_delta(-1);
            metrics::fixup_backlog_delta(2);
            metrics::fixup_backlog_delta(-1);
        });
        let backlog =
            snapshotter
                .snapshot()
                .into_vec()
                .into_iter()
                .find_map(|(key, _, _, value)| {
                    (key.key().name() == metrics::names::FIXUP_BACKLOG).then_some(value)
                });
        assert_eq!(backlog, Some(DebugValue::Gauge(0.0.into())));
    }

    fn failing_runtime(workers: usize, capacity: usize) -> Runtime<FailingBackend> {
        let config = RuntimeConfig::default()
            .with_maintenance(workers, capacity)
            .and_then(|c| c.with_background_hint_sweep(None))
            .expect("valid maintenance config");
        Runtime::new(FailingBackend, config).expect("multi-thread runtime")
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
        let fixups = runtime
            .handle
            .inner
            .fixups
            .as_ref()
            .expect("fixups enabled");
        eventually(|| lock_queue(fixups).admitted.is_empty()).await;
        let stats = runtime.handle.inner.fixup_stats();
        assert_eq!(stats.enqueued, 1);
        assert_eq!(stats.retired, 1);
        assert_eq!(stats.settled, 0);
        let (pending, backlog) = {
            let queue = lock_queue(fixups);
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
        let fixups = runtime
            .handle
            .inner
            .fixups
            .as_ref()
            .expect("fixups enabled");
        // One batch holds the queue lock across both admissions, so a worker
        // cannot retire the first offer before the second encounters capacity.
        runtime
            .handle
            .inner
            .offer_fixups(&manifest, [first, second.clone()]);
        eventually(|| lock_queue(fixups).admitted.is_empty()).await;
        let stats = runtime.handle.inner.fixup_stats();
        assert_eq!(stats.enqueued, 1);
        assert_eq!(stats.saturated, 1);
        assert_eq!(stats.duplicate, 0);
        // After the first retired, the second key admits and retires too.
        runtime.handle.inner.offer_fixups(&manifest, [second]);
        eventually(|| {
            let queue = lock_queue(fixups);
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
        let fixups = runtime
            .handle
            .inner
            .fixups
            .as_ref()
            .expect("fixups enabled");
        {
            let queue = lock_queue(fixups);
            assert!(queue.pending.is_empty());
            assert!(queue.admitted.is_empty());
            assert_eq!(queue.backlog(), 0);
            assert!(queue.closed);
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
        assert!(lock_queue(fixups).pending.is_empty());
    }
}
