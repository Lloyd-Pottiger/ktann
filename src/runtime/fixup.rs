//! Bounded, deduplicating process-local Structure Maintenance scheduling.
//!
//! Each `(LogicalIndexId, TreeKey, PartitionKey)` occupies at most one
//! admission slot across pending and running work. Capacity, worker count,
//! retry backoff, steps per execution, and per-partition tracking are bounded.
//! Active indexes register for bounded, randomized wraparound scans of their
//! hash-sharded persistent `MaintenanceHint` prefix; a scan is requested on
//! open, queue saturation, deferred remote-progress probe expiry, per-tree
//! topology-blocked completion, transient-error backoff, and optional
//! periodic sweeps. A partition rediscovered in `DrainingSplit` or `Merging`
//! is taken over only after a clock-free `(state, entry_count,
//! built_target_graphs)` probe shows no progress for one probe interval.
//! At most one idle worker owns the wakeup timer, tracked indexes scan
//! round-robin, and scanned hint pages are shuffled before admission. The
//! split and merge state machines live in [`crate::maintenance`].

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ops::Bound;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tracing::{Instrument as _, Span};
use xxhash_rust::xxh3::xxh3_64;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, RuntimeConfig};
use crate::maintenance::fixup::{self as maintenance_fixup, StepStatus};
use crate::observe::labels::{FixupAdmission, FixupExecution, FixupKind, FixupStepResult};
use crate::observe::{metrics, trace};
use crate::storage::backend::{Backend, ReadOps, ScanLimits};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    IndexManifest, PartitionState, PartitionTransition, expect_stored_header,
};
use crate::storage::{LogicalRange, LogicalScanCursor, ReadLogicalTxn, maintenance_hints};

use super::RuntimeInner;
use super::lifecycle::{RetryPolicy, backoff_interval, full_jitter, half_jitter, next_jitter_word};
use super::{reads, writes};

/// Maximum active Logical Indexes tracked for persistent hint recovery.
const MAX_TRACKED_INDEXES: usize = 1_024;

/// Delay before a hint scan confirms the Maintenance Hints that recent Leaf
/// Counter changes marked. Requests within the delay coalesce into one scan,
/// so confirmation runs at most about once per delay per index.
const HINT_CONFIRMATION_DELAY: Duration = Duration::from_secs(1);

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

/// Maximum state-machine steps one worker executes for a single offered
/// partition per turn before yielding the partition back to the FIFO queue.
/// Kept separate from `RuntimeConfig::fixup_attempts` (per-transaction
/// conflict retries) so fairness across queued partitions is independent of
/// contention retry limits.
const MAX_STEPS_PER_TURN: usize = 8;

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

/// Active 2-phase wraparound ring scan over the `u16` hash-sharded
/// `MaintenanceHint` buckets: phase 1 scans `[start_bucket..=u16::MAX]`, then
/// phase 2 wraps through `[0..start_bucket)` whenever `start_bucket > 0`.
struct RingScanState {
    start_bucket: u16,
    wrapped: bool,
    cursor: Option<LogicalScanCursor>,
    saw_any_hint: bool,
}

/// Per-index persistent `MaintenanceHint` recovery scan state.
struct TrackedIndex {
    manifest: Arc<IndexManifest>,
    /// Active 2-phase wraparound ring scan state, or `None` between sweeps.
    ring_scan: Option<RingScanState>,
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
            ring_scan: None,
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
            && self.ring_scan.is_none()
            && matches!(self.scan_need, ScanNeed::None)
            && self.blocked_count == 0
            && !self.blocked_overflow
    }

    fn is_due(&self, now: Instant) -> bool {
        !self.scanning
            && (self.ring_scan.is_some()
                || matches!(self.scan_need, ScanNeed::Now)
                || matches!(self.scan_need, ScanNeed::At(at) if at <= now))
    }

    /// Schedules a scan confirming recently marked hints, never delaying an
    /// earlier pending scan.
    fn request_confirmation(&mut self, now: Instant) {
        self.schedule_at(now + HINT_CONFIRMATION_DELAY);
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
    start_bucket: u16,
    wrapped: bool,
    cursor: Option<LogicalScanCursor>,
    saw_any_hint: bool,
    item_limit: usize,
}

impl ScanJob {
    fn range(&self) -> LogicalRange {
        if self.wrapped {
            LogicalRange::maintenance_hints_bucket_range(&self.manifest, 0, Some(self.start_bucket))
        } else {
            LogicalRange::maintenance_hints_bucket_range(&self.manifest, self.start_bucket, None)
        }
    }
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

/// Where an admitted Fixup originated, controlling whether the clock-free
/// remote-progress probe applies before mutating an in-flight partition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FixupOrigin {
    /// Offered locally by this process (foreground mutation, follow-up,
    /// unblock re-offer, yielded continuation, or transient-error retry of a
    /// locally owned partition) — never deferred by the remote progress probe.
    Local,
    /// Rediscovered externally from persistent `MaintenanceHint` rows.
    HintScan,
}

/// One admitted Fixup carrying its offering handle's Manifest identity.
struct FixupOffer {
    key: FixupKey,
    manifest: Arc<IndexManifest>,
    origin: FixupOrigin,
}

/// Clock-free progress observation for one externally rediscovered in-flight
/// `DrainingSplit` or `Merging` partition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ObservedProgress {
    state: PartitionState,
    entry_count: u32,
    built_target_graphs: u8,
    /// When an unchanged observation proves the remote writer stalled.
    ready_at: Instant,
    /// The probe interval this observation was taken under.
    interval: Duration,
}

impl ObservedProgress {
    /// Deadline after which an unrevisited observation (e.g., a partition that
    /// completed remotely and lost its hint) may be evicted to free capacity.
    fn stale_at(&self) -> Instant {
        self.ready_at
            .checked_add(self.interval)
            .unwrap_or(self.ready_at)
    }
}

/// Process-local tracking of one partition for the remote-progress probe.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PartitionTracking {
    /// Locally offered, actively progressed, or taken over by this process,
    /// so hint-scan rediscovery resumes it without remote deferral.
    Owned,
    /// Another writer appears to be advancing it.
    Observed(ObservedProgress),
}

/// One bounded [`FixupQueue::tracking`] entry.
#[derive(Clone, Copy, Debug)]
struct TrackedPartition {
    tracking: PartitionTracking,
    /// Queue-wide touch sequence ordering least-recently-used eviction.
    touched: u64,
}

/// Eviction preference of a [`TrackedPartition`] when the map is full,
/// lowest first; ties evict the least recently touched entry.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum EvictionRank {
    /// An observation past [`ObservedProgress::stale_at`].
    StaleObserved,
    /// An observation that has not yet reached takeover.
    FreshObserved,
    Owned,
}

impl TrackedPartition {
    fn eviction_rank(&self, now: Instant) -> EvictionRank {
        match self.tracking {
            PartitionTracking::Observed(observed) if now >= observed.stale_at() => {
                EvictionRank::StaleObserved
            }
            PartitionTracking::Observed(_) => EvictionRank::FreshObserved,
            PartitionTracking::Owned => EvictionRank::Owned,
        }
    }
}

/// Result of consulting the bounded remote-progress probe before taking over
/// an externally rediscovered `DrainingSplit` or `Merging` partition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProbeDecision {
    Defer(Duration),
    TakeOver,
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
    Yielded,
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
    attempted_write: bool,
}

impl FixupOutcome {
    const fn new() -> Self {
        Self {
            execution: FixupExecution::Retired,
            action: RecoveryAction::None,
            followups: Vec::new(),
            made_progress: false,
            attempted_write: false,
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
    /// Bounded map (`<= capacity`) of locally owned partitions and clock-free
    /// progress observations of externally rediscovered in-flight
    /// `DrainingSplit` / `Merging` partitions; see [`FixupQueue::track`].
    tracking: HashMap<FixupKey, TrackedPartition>,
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
            tracking: HashMap::new(),
        }
    }

    /// Records or refreshes `key`'s tracking. A new key at capacity replaces
    /// the lowest-ranked entry ([`EvictionRank`]).
    ///
    /// A new owned entry is always recorded, so local ownership is never lost
    /// to remote observations. A new observation never evicts a fresh one, so
    /// more than `capacity` simultaneously stalled remote partitions cannot
    /// thrash observations before they reach takeover; it is dropped instead,
    /// which only costs one extra probe interval later.
    fn track(&mut self, key: FixupKey, tracking: PartitionTracking, now: Instant) {
        self.touch_seq = self.touch_seq.saturating_add(1);
        let entry = TrackedPartition {
            tracking,
            touched: self.touch_seq,
        };
        if let Some(existing) = self.tracking.get_mut(&key) {
            *existing = entry;
            return;
        }
        if self.tracking.len() >= self.capacity {
            let Some(victim) = self
                .tracking
                .iter()
                .map(|(key, entry)| (key, entry.eviction_rank(now), entry.touched))
                .filter(|&(_, rank, _)| {
                    tracking == PartitionTracking::Owned || rank != EvictionRank::FreshObserved
                })
                .min_by_key(|&(_, rank, touched)| (rank, touched))
                .map(|(key, _, _)| key.clone())
            else {
                return;
            };
            self.tracking.remove(&victim);
        }
        self.tracking.insert(key, entry);
    }

    fn mark_locally_owned(&mut self, key: FixupKey, now: Instant) {
        self.track(key, PartitionTracking::Owned, now);
    }

    fn is_locally_owned(&self, key: &FixupKey) -> bool {
        self.tracking
            .get(key)
            .is_some_and(|entry| entry.tracking == PartitionTracking::Owned)
    }

    /// Evaluates the clock-free `(state, entry_count, built_target_graphs)`
    /// progress probe for an externally rediscovered `DrainingSplit` or
    /// `Merging` partition.
    fn probe_remote_progress(
        &mut self,
        key: &FixupKey,
        state: PartitionState,
        entry_count: u32,
        built_target_graphs: u8,
        probe_interval: Duration,
        now: Instant,
    ) -> ProbeDecision {
        debug_assert!(matches!(
            state,
            PartitionState::DrainingSplit | PartitionState::Merging
        ));
        if probe_interval.is_zero() || self.is_locally_owned(key) {
            self.mark_locally_owned(key.clone(), now);
            return ProbeDecision::TakeOver;
        }
        if let Some(PartitionTracking::Observed(prev)) =
            self.tracking.get(key).map(|entry| entry.tracking)
        {
            let progressed = entry_count < prev.entry_count
                || state != prev.state
                || built_target_graphs > prev.built_target_graphs;
            if !progressed {
                if now < prev.ready_at {
                    return ProbeDecision::Defer(prev.ready_at.saturating_duration_since(now));
                }
                // No progress over at least one full probe interval: remote
                // writer stalled or crashed; claim local ownership and take
                // over immediately.
                self.mark_locally_owned(key.clone(), now);
                return ProbeDecision::TakeOver;
            }
        }

        // First sight or observed progress: record the observation (a full
        // map evicts only stale entries so fresh ones deterministically reach
        // TakeOver without LRU thrashing) and defer without write locks.
        let extra = probe_interval / 4;
        let wait = if extra.is_zero() {
            probe_interval
        } else {
            probe_interval.saturating_add(full_jitter(extra, next_jitter_word()))
        };
        self.track(
            key.clone(),
            PartitionTracking::Observed(ObservedProgress {
                state,
                entry_count,
                built_target_graphs,
                ready_at: now + wait,
                interval: probe_interval,
            }),
            now,
        );
        ProbeDecision::Defer(wait)
    }

    fn clear_partition_tracking(&mut self, key: &FixupKey) {
        self.tracking.remove(key);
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
        self.tracking.retain(|key, _| key.index != index);
        if self.tracked_indexes.is_empty() {
            self.next_sweep_at = None;
        }
    }

    /// Returns the number of tracked indexes that currently have a due scan
    /// (`ring_scan`, `ScanNeed::Now`, `ScanNeed::At(t <= now)`, or idle when a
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
                        && entry.ring_scan.is_none()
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
                        && entry.ring_scan.is_none()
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
                && entry.ring_scan.is_none()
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
            if let Some(ring) = entry.ring_scan.take() {
                entry.scanning = true;
                return Some(ScanJob {
                    index,
                    manifest: Arc::clone(&entry.manifest),
                    start_bucket: ring.start_bucket,
                    wrapped: ring.wrapped,
                    cursor: ring.cursor,
                    saw_any_hint: ring.saw_any_hint,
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
                    let start_bucket = next_jitter_word() as u16;
                    return Some(ScanJob {
                        index,
                        manifest: Arc::clone(&entry.manifest),
                        start_bucket,
                        wrapped: false,
                        cursor: None,
                        saw_any_hint: false,
                        item_limit,
                    });
                }
            }
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "applies fixup execution outcome to per-index, per-tree, and ownership tracking in one queue-lock pass"
    )]
    fn apply_outcome(
        &mut self,
        manifest: &Arc<IndexManifest>,
        key: &FixupKey,
        origin: FixupOrigin,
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

        match action {
            RecoveryAction::None | RecoveryAction::TopologyCompleted => {
                self.clear_partition_tracking(key);
            }
            RecoveryAction::Yielded => {
                self.mark_locally_owned(key.clone(), now);
            }
            RecoveryAction::Error(_) => {
                if origin == FixupOrigin::Local || made_progress {
                    self.mark_locally_owned(key.clone(), now);
                }
            }
            RecoveryAction::Defer(_) | RecoveryAction::WaitForCompletion => {}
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
                RecoveryAction::None | RecoveryAction::Yielded => Unblocked::None,
                RecoveryAction::Defer(wait) => {
                    entry.schedule_at(now + wait);
                    Unblocked::None
                }
                RecoveryAction::WaitForCompletion => {
                    if entry.topology_epoch != started_topology_epoch {
                        // A concurrent topology completion raced with this
                        // worker's read snapshot; re-offer immediately rather
                        // than parking behind an already-delivered wakeup.
                        Unblocked::Partitions(vec![key.partition])
                    } else {
                        entry.record_blocked(&key.tree_key, key.partition);
                        Unblocked::None
                    }
                }
                RecoveryAction::TopologyCompleted => {
                    entry.topology_epoch = next_epoch;
                    entry.take_unblocked(&key.tree_key)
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
                    .map(|blocked| (key.tree_key.clone(), blocked)),
            );
            batch.merge(reoffered);
        }
        effect
    }

    fn backlog(&self) -> usize {
        self.admitted.len()
    }

    /// Admits one offered Fixup under the deduplication and capacity policy.
    fn offer(
        &mut self,
        key: FixupKey,
        manifest: &Arc<IndexManifest>,
        origin: FixupOrigin,
    ) -> FixupAdmission {
        debug_assert!(!self.closed);
        let effective_origin = match origin {
            FixupOrigin::Local => {
                self.mark_locally_owned(key.clone(), Instant::now());
                FixupOrigin::Local
            }
            FixupOrigin::HintScan => {
                if self.is_locally_owned(&key) {
                    FixupOrigin::Local
                } else {
                    FixupOrigin::HintScan
                }
            }
        };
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
            origin: effective_origin,
        });
        self.stats.enqueued = self.stats.enqueued.saturating_add(1);
        FixupAdmission::Enqueued
    }

    fn offer_batch<I>(&mut self, manifest: &Arc<IndexManifest>, partitions: I) -> AdmissionBatch
    where
        I: IntoIterator<Item = (TreeKey, PartitionKey)>,
    {
        self.offer_batch_with_origin(manifest, partitions, FixupOrigin::Local)
    }

    fn offer_scanned_batch<I>(
        &mut self,
        manifest: &Arc<IndexManifest>,
        partitions: I,
    ) -> AdmissionBatch
    where
        I: IntoIterator<Item = (TreeKey, PartitionKey)>,
    {
        self.offer_batch_with_origin(manifest, partitions, FixupOrigin::HintScan)
    }

    fn offer_batch_with_origin<I>(
        &mut self,
        manifest: &Arc<IndexManifest>,
        partitions: I,
        origin: FixupOrigin,
    ) -> AdmissionBatch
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
                origin,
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
        self.mark_locally_owned(offer.key.clone(), Instant::now());
        self.pending.push_back(FixupOffer {
            key: offer.key.clone(),
            manifest: Arc::clone(&offer.manifest),
            origin: FixupOrigin::Local,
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
        self.tracking.clear();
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

    /// Schedules a hint scan confirming the Maintenance Hints that a committed
    /// foreground write marked.
    pub(crate) fn request_hint_confirmation(&self, index: LogicalIndexId) {
        let Some(fixups) = &self.fixups else {
            return;
        };
        if !self.is_accepting() {
            return;
        }
        let should_wake = {
            let mut queue = lock_queue(fixups);
            let now = Instant::now();
            match queue.tracked_indexes.get_mut(&index) {
                Some(entry) => {
                    entry.request_confirmation(now);
                    queue.needs_timer_owner(now)
                }
                None => false,
            }
        };
        if should_wake {
            self.fixup_available.notify_one();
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

    /// Scans one bounded page of the active `u16` hash-sharded wraparound ring
    /// phase, shuffles it to spread multi-writer load, advances the 2-phase
    /// ring cursor, and enqueues discovered hints.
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
        let range = job.range();
        // Most hints only mark leaves whose counts changed without an exact
        // read; confirm the page against one snapshot so only actionable
        // partitions take queue slots, and clear the rest in one batch.
        let scanned = async {
            let mut txn = reads::open_validated_read(backend.as_ref(), &job.manifest).await?;
            let (hints, next_cursor) = maintenance_hints::scan_range_page(
                &mut txn,
                &job.manifest,
                &range,
                job.cursor.as_ref(),
                limits,
            )
            .await?;
            let hinted =
                maintenance_hints::partition_hinted(&mut txn, &job.manifest, hints).await?;
            Ok::<_, Error>((hinted, next_cursor))
        }
        .await;

        let mut stale = Vec::new();
        let scanned = scanned.map(|(hinted, next_cursor)| {
            let mut hints = hinted.actionable;
            stale = hinted.stale;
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
                    let saw_any_hint = job.saw_any_hint || !hints.is_empty();
                    let batch = if !queue.closed
                        && !self.maintenance_cancel.is_cancelled()
                        && self.is_accepting()
                    {
                        queue.offer_scanned_batch(&job.manifest, hints)
                    } else {
                        AdmissionBatch::default()
                    };
                    if let Some(entry) = queue.tracked_indexes.get_mut(&job.index) {
                        entry.scanning = false;
                        if let Some(cursor) = next_cursor {
                            entry.ring_scan = Some(RingScanState {
                                start_bucket: job.start_bucket,
                                wrapped: job.wrapped,
                                cursor: Some(cursor),
                                saw_any_hint,
                            });
                        } else if !job.wrapped && job.start_bucket > 0 {
                            // Phase 1 `[start_bucket..]` finished; wrap to
                            // phase 2 `[0..start_bucket)` to complete the ring.
                            entry.ring_scan = Some(RingScanState {
                                start_bucket: job.start_bucket,
                                wrapped: true,
                                cursor: None,
                                saw_any_hint,
                            });
                        } else {
                            entry.ring_scan = None;
                            if !saw_any_hint {
                                entry.consecutive_error_rescans = 0;
                            }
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
                        entry.ring_scan = None;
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
        if !stale.is_empty() {
            clear_stale_hints(
                backend.as_ref(),
                &job.manifest,
                &stale,
                &self.maintenance_cancel,
            )
            .await;
        }
    }

    fn probe_remote_progress(
        &self,
        key: &FixupKey,
        state: PartitionState,
        entry_count: u32,
        built_target_graphs: u8,
        probe_interval: Duration,
        now: Instant,
    ) -> ProbeDecision {
        let Some(fixups) = &self.fixups else {
            return ProbeDecision::TakeOver;
        };
        lock_queue(fixups).probe_remote_progress(
            key,
            state,
            entry_count,
            built_target_graphs,
            probe_interval,
            now,
        )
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
                if out.attempted_write
                    && let Some(entry) = queue.tracked_indexes.get_mut(&self.offer.key.index)
                {
                    entry.request_confirmation(now);
                }
                batch = queue.offer_batch(
                    &self.offer.manifest,
                    out.followups
                        .into_iter()
                        .map(|partition| (self.offer.key.tree_key.clone(), partition)),
                );
                let effective_origin = if out.attempted_write {
                    FixupOrigin::Local
                } else {
                    self.offer.origin
                };
                queue.apply_outcome(
                    &self.offer.manifest,
                    &self.offer.key,
                    effective_origin,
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

/// Counts how many of `[left, right]` already have a built partition-local HNSW
/// graph (`graph_epoch > 0`) in the active read snapshot, for internal
/// `DrainingSplit(entry_count == 0)` progress probing on Local Graph Indexes.
async fn count_built_target_graphs<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    left: PartitionKey,
    right: PartitionKey,
) -> Result<u8> {
    let values = txn
        .batch_get(vec![
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: left,
            },
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: right,
            },
        ])
        .await?;
    if values.len() != 2 {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut built = 0_u8;
    for value in values {
        // Internal split targets keep their complete view in the `Header`.
        let header = expect_stored_header(value)?
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?
            .with_counter(None)?;
        if header.graph_epoch() > 0 {
            built += 1;
        }
    }
    Ok(built)
}

/// Drives one offered partition through its next bounded state-machine steps
/// (at most [`MAX_STEPS_PER_TURN`] steps per worker turn before yielding).
async fn drive<B: Backend>(inner: &Arc<RuntimeInner<B>>, offer: &FixupOffer) -> FixupOutcome {
    let mut out = FixupOutcome::new();
    let Some(backend) = inner.accepting_backend() else {
        return out;
    };
    let retry = RetryPolicy::for_fixup(inner.config());
    let mut probe_external = offer.origin == FixupOrigin::HintScan;
    for _ in 0..MAX_STEPS_PER_TURN {
        if inner.maintenance_cancel.is_cancelled() {
            return out.finish(FixupExecution::Retired, RecoveryAction::None);
        }
        let key = &offer.key;
        let preflight =
            maintenance_fixup::preflight(&*backend, &offer.manifest, &key.tree_key, key.partition)
                .await;
        let (mut authority, kind) = match preflight {
            Ok(maintenance_fixup::Preflight::Stale { hint_present }) => {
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
            Ok(maintenance_fixup::Preflight::Ready { authority, action }) => (authority, action),
            Err(error) => {
                return out.finish(FixupExecution::Retired, RecoveryAction::Error(error.kind()));
            }
        };

        if std::mem::replace(&mut probe_external, false)
            && matches!(
                authority.header.transition(),
                PartitionTransition::DrainingSplit { .. } | PartitionTransition::Merging
            )
        {
            let probe_interval = inner
                .config()
                .recovery_probe_interval(authority.header.level());
            if !probe_interval.is_zero() {
                let built_target_graphs = match authority.header.transition() {
                    PartitionTransition::DrainingSplit { left, right }
                        if authority.header.level() > 1
                            && authority.header.entry_count() == 0
                            && offer.manifest.config().local_graph().is_some() =>
                    {
                        match count_built_target_graphs(
                            &mut authority.txn,
                            key.index,
                            &key.tree_key,
                            left,
                            right,
                        )
                        .await
                        {
                            Ok(count) => count,
                            Err(error) => {
                                return out.finish(
                                    FixupExecution::Retired,
                                    RecoveryAction::Error(error.kind()),
                                );
                            }
                        }
                    }
                    _ => 0,
                };
                if let ProbeDecision::Defer(wait) = inner.probe_remote_progress(
                    key,
                    authority.header.state(),
                    authority.header.entry_count(),
                    built_target_graphs,
                    probe_interval,
                    Instant::now(),
                ) {
                    return out.finish(FixupExecution::Settled, RecoveryAction::Defer(wait));
                }
            }
        }

        out.attempted_write = true;
        let step = maintenance_fixup::execute(
            &*backend,
            &offer.manifest,
            &key.tree_key,
            key.partition,
            kind,
            authority,
            maintenance_fixup::StepPolicy {
                runtime: Some(inner.as_ref()),
                retry: &retry,
                graph: inner.graph_maintenance.as_ref(),
            },
        )
        .await;
        observe_step(kind, &step);
        trace::fixup_kind(&Span::current(), kind);
        let outcome = match step {
            Ok(outcome) => outcome,
            Err(error) => {
                return out.finish(FixupExecution::Retired, RecoveryAction::Error(error.kind()));
            }
        };
        out.followups.extend(outcome.followups);
        match outcome.status {
            StepStatus::Idle {
                wait_for_completion,
            } => {
                let recovery = if wait_for_completion {
                    RecoveryAction::WaitForCompletion
                } else {
                    RecoveryAction::None
                };
                return out.finish(FixupExecution::Settled, recovery);
            }
            StepStatus::Began | StepStatus::Exposed | StepStatus::Drained => {
                out.made_progress = true;
            }
            StepStatus::TopologyCompleted => {
                out.made_progress = true;
                return out.finish(FixupExecution::Settled, RecoveryAction::TopologyCompleted);
            }
            StepStatus::GraphCompleted { recheck } => {
                out.made_progress = true;
                if !recheck {
                    return out.finish(FixupExecution::Settled, RecoveryAction::None);
                }
            }
            StepStatus::Stalled => {
                return out.finish(FixupExecution::Stalled, RecoveryAction::WaitForCompletion);
            }
        }
    }
    out.finish(FixupExecution::Yielded, RecoveryAction::Yielded)
}

/// Best-effort, update-protected deletion of a stale `MaintenanceHint`.
///
/// Advisory cleanup runs a single cancellation-aware write attempt and drops on
/// conflict or error; any remaining hint is harmlessly re-checked later.
/// Best-effort batched cleanup of scanned stale hints; any conflict or error
/// leaves them for a later scan.
async fn clear_stale_hints<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    candidates: &[(TreeKey, PartitionKey)],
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

/// Records one Fixup state-machine step uniformly in a single place without
/// exposing partition identity.
fn observe_step(kind: FixupKind, step: &maintenance_fixup::StepResult) {
    match step {
        Ok(outcome) => match outcome.status {
            StepStatus::Idle { .. } => metrics::fixup_step(kind, FixupStepResult::Idle),
            StepStatus::Began => metrics::fixup_step(kind, FixupStepResult::Began),
            StepStatus::Exposed => metrics::fixup_step(kind, FixupStepResult::Exposed),
            // Committed drain batches are recorded where they commit.
            StepStatus::Drained => {}
            StepStatus::TopologyCompleted => metrics::fixup_step(kind, FixupStepResult::Completed),
            StepStatus::GraphCompleted { .. } => {
                metrics::fixup_step(kind, FixupStepResult::Completed);
            }
            StepStatus::Stalled => metrics::fixup_step(kind, FixupStepResult::Stalled),
        },
        Err(_) => metrics::fixup_step(kind, FixupStepResult::Failed),
    }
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

    fn observed(queue: &FixupQueue, key: &FixupKey) -> Option<ObservedProgress> {
        match queue.tracking.get(key)?.tracking {
            PartitionTracking::Observed(observed) => Some(observed),
            PartitionTracking::Owned => None,
        }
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
            queue.offer(key(&manifest, 1, 1), &manifest, FixupOrigin::Local),
            FixupAdmission::Enqueued
        );
        assert_eq!(
            queue.offer(key(&manifest, 1, 1), &manifest, FixupOrigin::Local),
            FixupAdmission::Duplicate
        );
        assert_eq!(queue.pending.len(), 1);
        assert_eq!(queue.stats.enqueued, 1);
        assert_eq!(queue.stats.duplicate, 1);
        // A distinct partition of the same tree and the same partition of a
        // distinct tree are both new keys.
        assert_eq!(
            queue.offer(key(&manifest, 1, 2), &manifest, FixupOrigin::Local),
            FixupAdmission::Enqueued
        );
        assert_eq!(
            queue.offer(key(&manifest, 2, 1), &manifest, FixupOrigin::Local),
            FixupAdmission::Enqueued
        );
        assert_eq!(queue.pending.len(), 3);
    }

    #[test]
    fn saturation_drops_offers_and_running_slots_count() {
        let manifest = manifest(1);
        let mut queue = FixupQueue::new(2, None);
        assert_eq!(
            queue.offer(key(&manifest, 1, 1), &manifest, FixupOrigin::Local),
            FixupAdmission::Enqueued
        );
        assert_eq!(
            queue.offer(key(&manifest, 1, 2), &manifest, FixupOrigin::Local),
            FixupAdmission::Enqueued
        );
        // Pending plus running reached the capacity.
        assert_eq!(
            queue.offer(key(&manifest, 1, 3), &manifest, FixupOrigin::Local),
            FixupAdmission::Saturated
        );
        assert_eq!(queue.stats.saturated, 1);
        // Saturation re-inserts / marks the index for immediate hint recovery.
        assert!(queue.due_scan_count(Instant::now()) == 1);

        // A running Fixup keeps its slot against new offers.
        let first = queue.pop().expect("one pending offer");
        assert_eq!(queue.backlog(), 2);
        assert_eq!(
            queue.offer(key(&manifest, 1, 3), &manifest, FixupOrigin::Local),
            FixupAdmission::Saturated
        );
        // A duplicate of the running key still coalesces rather than failing.
        assert_eq!(
            queue.offer(key(&manifest, 1, 1), &manifest, FixupOrigin::Local),
            FixupAdmission::Duplicate
        );

        assert!(queue.finish(&first.key));
        assert_eq!(queue.backlog(), 1);
        // The still-pending second offer keeps its slot; the freed slot
        // admits again.
        assert_eq!(queue.admitted.len(), 1);
        assert_eq!(
            queue.offer(key(&manifest, 1, 3), &manifest, FixupOrigin::Local),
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
                queue.offer(key(&manifest, 1, partition), &manifest, FixupOrigin::Local),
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
            let k = key(&m, 1, worker + 1);
            let eff = queue.apply_outcome(
                &m,
                &k,
                FixupOrigin::HintScan,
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
        let k1 = key(&m, 1, 1);
        for wave in 1..=15_u32 {
            t += Duration::from_secs(60);
            let ScanSchedule::Run(job) = queue.next_scan_job(t) else {
                panic!("expected rescan wave to remain scheduled forever");
            };
            assert_eq!(job.index, m.logical_index_id());
            queue.tracked_indexes.get_mut(&job.index).unwrap().scanning = false;
            let eff = queue.apply_outcome(
                &m,
                &k1,
                FixupOrigin::HintScan,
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
            &k1,
            FixupOrigin::HintScan,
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
            &key(&m, 1, 5),
            FixupOrigin::Local,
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
            &key(&m, 2, 9),
            FixupOrigin::Local,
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
            &key(&m, 1, 2),
            FixupOrigin::Local,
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
            &key(&m, 1, 2),
            FixupOrigin::Local,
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
            &key(&m, 1, 7),
            FixupOrigin::Local,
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
    fn progress_probe_defers_active_remote_and_takes_over_stalled_after_one_interval() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(4, None);
        let k = key(&m, 1, 7);
        let interval = Duration::from_millis(500);
        let t0 = Instant::now();

        // First sight on external hint scan defers by [interval, 1.25*interval].
        let ProbeDecision::Defer(wait1) =
            queue.probe_remote_progress(&k, PartitionState::DrainingSplit, 100, 0, interval, t0)
        else {
            panic!("first external sight must defer");
        };
        assert!(wait1 >= interval && wait1 <= interval + interval / 4);

        // Early recheck before ready_at still defers (no premature takeover).
        let ProbeDecision::Defer(rem) = queue.probe_remote_progress(
            &k,
            PartitionState::DrainingSplit,
            100,
            0,
            interval,
            t0 + Duration::from_millis(100),
        ) else {
            panic!("early recheck must defer remaining window");
        };
        assert!(rem > Duration::ZERO);

        // Active remote drain progress (entry_count decreased) refreshes & re-defers.
        let t1 = t0 + wait1 + Duration::from_millis(1);
        let ProbeDecision::Defer(wait2) =
            queue.probe_remote_progress(&k, PartitionState::DrainingSplit, 60, 0, interval, t1)
        else {
            panic!("decreasing entry_count must defer");
        };
        assert!(wait2 >= interval);

        // Internal count==0 pre-Ready target graph build progress (0 -> 1 -> 2)
        // also counts as active remote progress and re-defers.
        let t2 = t1 + wait2 + Duration::from_millis(1);
        let ProbeDecision::Defer(wait3) =
            queue.probe_remote_progress(&k, PartitionState::DrainingSplit, 0, 0, interval, t2)
        else {
            panic!("reaching count 0 must defer");
        };
        let t3 = t2 + wait3 + Duration::from_millis(1);
        let ProbeDecision::Defer(wait4) =
            queue.probe_remote_progress(&k, PartitionState::DrainingSplit, 0, 1, interval, t3)
        else {
            panic!("building first target graph must defer");
        };
        let t4 = t3 + wait4 + Duration::from_millis(1);
        let ProbeDecision::Defer(wait5) =
            queue.probe_remote_progress(&k, PartitionState::DrainingSplit, 0, 2, interval, t4)
        else {
            panic!("building second target graph must defer");
        };

        // Unchanged after full probe interval -> stalled/crashed -> immediate takeover
        // and marked locally owned so subsequent retries never defer again.
        let t5 = t4 + wait5;
        assert_eq!(
            queue.probe_remote_progress(&k, PartitionState::DrainingSplit, 0, 2, interval, t5),
            ProbeDecision::TakeOver
        );
        assert!(observed(&queue, &k).is_none());
        assert!(queue.is_locally_owned(&k));
    }

    #[test]
    fn progress_probe_never_defers_local_retries_or_zero_interval_and_stays_bounded() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(2, None);
        let now = Instant::now();
        let interval = Duration::from_secs(60);

        // Zero probe interval disables deferral immediately.
        let k_zero = key(&m, 1, 99);
        assert_eq!(
            queue.probe_remote_progress(
                &k_zero,
                PartitionState::Merging,
                10,
                0,
                Duration::ZERO,
                now
            ),
            ProbeDecision::TakeOver
        );
        queue.clear_partition_tracking(&k_zero);

        // Locally offered partition that hits a transient error retains local
        // ownership when rediscovered by a hint scan, so retries never defer.
        let k_local = key(&m, 1, 1);
        assert_eq!(
            queue.offer(k_local.clone(), &m, FixupOrigin::Local),
            FixupAdmission::Enqueued
        );
        let offer = queue.pop().expect("local offer");
        assert_eq!(offer.origin, FixupOrigin::Local);
        assert!(queue.finish(&offer.key));
        let mut batch = AdmissionBatch::default();
        queue.apply_outcome(
            &m,
            &k_local,
            FixupOrigin::Local,
            0,
            RecoveryAction::Error(ErrorKind::RetryableAbort),
            false,
            &RuntimeConfig::default(),
            now,
            &mut batch,
        );
        let rescanned = queue.offer_scanned_batch(&m, [(tree_key(1), pk(1))]);
        assert_eq!(rescanned.enqueued, 1);
        let retry_offer = queue.pop().expect("retry offer");
        assert_eq!(
            retry_offer.origin,
            FixupOrigin::Local,
            "same-process transient-error retry must stay locally owned and never defer"
        );
        assert!(queue.finish(&retry_offer.key));

        // Yielded continuation preserves local ownership (does not clear it)
        // and resets consecutive transient-error rescans when progress was made.
        assert_eq!(
            queue
                .tracked_indexes
                .get(&m.logical_index_id())
                .unwrap()
                .consecutive_error_rescans,
            1
        );
        let yield_offer = FixupOffer {
            key: k_local.clone(),
            manifest: Arc::clone(&m),
            origin: FixupOrigin::Local,
        };
        queue.admitted.insert(k_local.clone());
        queue.yield_back(&yield_offer);
        queue.apply_outcome(
            &m,
            &k_local,
            FixupOrigin::Local,
            0,
            RecoveryAction::Yielded,
            true,
            &RuntimeConfig::default(),
            now,
            &mut batch,
        );
        assert!(
            queue.is_locally_owned(&k_local),
            "yielded continuation must keep local ownership"
        );
        assert_eq!(
            queue
                .tracked_indexes
                .get(&m.logical_index_id())
                .unwrap()
                .consecutive_error_rescans,
            0,
            "yielded continuation with progress must reset consecutive error rescans"
        );
        let yielded_popped = queue.pop().expect("yielded offer");
        assert!(queue.finish(&yielded_popped.key));

        // Settling clears ownership and observed progress.
        queue.apply_outcome(
            &m,
            &k_local,
            FixupOrigin::Local,
            0,
            RecoveryAction::None,
            true,
            &RuntimeConfig::default(),
            now,
            &mut batch,
        );
        assert!(!queue.is_locally_owned(&k_local));

        // The bounded tracking map caps at fixup_queue_capacity (2) and
        // protects fresh entries against LRU thrashing when N > capacity remote
        // partitions stall simultaneously.
        let k10 = key(&m, 1, 10);
        let k11 = key(&m, 1, 11);
        let ProbeDecision::Defer(w10) =
            queue.probe_remote_progress(&k10, PartitionState::DrainingSplit, 5, 0, interval, now)
        else {
            panic!("first sight defers");
        };
        let ProbeDecision::Defer(w11) =
            queue.probe_remote_progress(&k11, PartitionState::DrainingSplit, 5, 0, interval, now)
        else {
            panic!("second sight defers");
        };
        assert_eq!(queue.tracking.len(), 2);
        // Additional stalled partitions arriving while k10 & k11 are fresh must
        // defer without evicting k10 or k11.
        for p in 12..=15_u64 {
            let k = key(&m, 1, p);
            assert!(matches!(
                queue.probe_remote_progress(&k, PartitionState::DrainingSplit, 5, 0, interval, now),
                ProbeDecision::Defer(_)
            ));
            assert_eq!(queue.tracking.len(), 2);
            assert!(observed(&queue, &k10).is_some());
            assert!(observed(&queue, &k11).is_some());
        }
        // Tracked fresh entries deterministically reach TakeOver once ready_at elapses.
        let ready_t = now + w10.max(w11);
        assert_eq!(
            queue.probe_remote_progress(
                &k10,
                PartitionState::DrainingSplit,
                5,
                0,
                interval,
                ready_t
            ),
            ProbeDecision::TakeOver
        );
        assert!(observed(&queue, &k10).is_none());
        assert!(observed(&queue, &k11).is_some());

        // Re-fill slot 2 with k12 at `ready_t` (so k12's stale_at is strictly
        // later than k11's regardless of jitter). Before k11's stale_at, k13
        // defers without evicting k11; once now >= k11.stale_at (ready_at +
        // interval), k13 evicts stale k11 cleanly.
        let k12 = key(&m, 1, 12);
        let k13 = key(&m, 1, 13);
        let _ = queue.probe_remote_progress(
            &k12,
            PartitionState::DrainingSplit,
            5,
            0,
            interval,
            ready_t,
        );
        assert_eq!(queue.tracking.len(), 2);
        let stale_t = observed(&queue, &k11).unwrap().stale_at();
        let before_stale_t = stale_t - Duration::from_millis(1);
        assert!(matches!(
            queue.probe_remote_progress(
                &k13,
                PartitionState::DrainingSplit,
                5,
                0,
                interval,
                before_stale_t
            ),
            ProbeDecision::Defer(_)
        ));
        assert!(
            observed(&queue, &k11).is_some(),
            "fresh observation must not be evicted before stale_at"
        );
        assert!(matches!(
            queue.probe_remote_progress(
                &k13,
                PartitionState::DrainingSplit,
                5,
                0,
                interval,
                stale_t
            ),
            ProbeDecision::Defer(_)
        ));
        assert_eq!(queue.tracking.len(), 2);
        assert!(
            observed(&queue, &k11).is_none(),
            "stale observation must be evicted once now >= stale_at"
        );
        assert!(observed(&queue, &k12).is_some());
        assert!(observed(&queue, &k13).is_some());
    }

    #[test]
    fn new_owned_tracking_evicts_observations_before_owned_entries() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(2, None);
        let interval = Duration::from_millis(500);
        let now = Instant::now();
        let (k1, k2, k3, k4) = (key(&m, 1, 1), key(&m, 1, 2), key(&m, 1, 3), key(&m, 1, 4));
        for k in [&k1, &k2] {
            let _ = queue.probe_remote_progress(k, PartitionState::Merging, 5, 0, interval, now);
        }

        // A map full of fresh observations still records new local ownership,
        // evicting the oldest observation.
        queue.mark_locally_owned(k3.clone(), now);
        assert!(queue.is_locally_owned(&k3));
        assert!(observed(&queue, &k1).is_none());
        assert!(observed(&queue, &k2).is_some());

        // Owned entries are evicted only once no observation remains.
        queue.mark_locally_owned(k4.clone(), now);
        assert!(observed(&queue, &k2).is_none());
        queue.mark_locally_owned(k1.clone(), now);
        assert!(!queue.is_locally_owned(&k3));
        assert!(queue.is_locally_owned(&k4) && queue.is_locally_owned(&k1));
        assert_eq!(queue.tracking.len(), 2);
    }

    #[test]
    fn wraparound_ring_scan_partitions_all_65536_buckets_without_gaps_or_overlap() {
        let m = manifest(7);
        for start_bucket in [0_u16, 1, 12_345, u16::MAX] {
            let phase1 = ScanJob {
                index: m.logical_index_id(),
                manifest: Arc::clone(&m),
                start_bucket,
                wrapped: false,
                cursor: None,
                saw_any_hint: false,
                item_limit: 64,
            };
            let full = LogicalRange::maintenance_hints(&m);
            let r1 = phase1.range();
            if start_bucket == 0 {
                assert_eq!(r1.raw().start(), full.raw().start());
                assert_eq!(r1.raw().end(), full.raw().end());
            } else {
                let phase2 = ScanJob {
                    wrapped: true,
                    ..phase1
                };
                let r2 = phase2.range();
                assert_eq!(r2.raw().start(), full.raw().start());
                assert_eq!(r2.raw().end(), r1.raw().start());
                assert_eq!(r1.raw().end(), full.raw().end());
                assert!(r2.raw().start() < r2.raw().end());
                assert!(r1.raw().start() < r1.raw().end());
            }
        }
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
