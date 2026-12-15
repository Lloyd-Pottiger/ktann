//! Dedicated single-owner `HintScanner` task and bounded scan-control state.
//!
//! When `maintenance_workers > 0`, one `HintScanner` task runs a single
//! `tokio::select!` loop over the tracked-index registry, 2-phase wraparound
//! ring-scan cursors (`65,536` `u16` `MaintenanceHint` buckets), confirmation,
//! backoff, and periodic sweep timers, and a private clock-free remote-progress
//! observation table (`last_seen`). Because only one task scans hints and owns
//! the sleep timer, no timer-claim handoff or multi-worker timer arbitration
//! exists.
//!
//! Callers and workers mutate the small bounded [`ScannerControl`] state under
//! its own mutex (strictly disjoint from `FixupQueue` and never held across
//! `.await`), waking `HintScanner` only when an immediate scan or an earlier
//! deadline is scheduled.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Bound;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use xxhash_rust::xxh3::xxh3_64;

use crate::api::{Error, ErrorKind, IndexConfig, LogicalIndexId, RuntimeConfig};
use crate::observe::labels::{FixupExecution, FixupKind};
use crate::observe::{metrics, trace};
use crate::storage::backend::{Backend, ScanLimits};
use crate::storage::maintenance_hints::HintedPartitions;
use crate::storage::values::{IndexManifest, PartitionHeader, PartitionState};
use crate::storage::{LogicalRange, LogicalScanCursor, maintenance_hints};

use super::super::lifecycle::{backoff_interval, full_jitter, half_jitter, next_jitter_word};
use super::super::{RuntimeInner, reads};
use super::worker::{FixupOutcome, clear_stale_hints};
use super::{
    AdmissionBatch, FixupKey, FixupMaintenance, FixupOffer, HintAdmission, WorkerGuard,
    backlog_delta, lock,
};

const MAX_TRACKED_INDEXES: usize = 1_024;
/// Delay between a write's commit and the hint confirmation scan it arms.
/// `ktann-bench`'s settlement stall window (`HINT_CONFIRMATION_WINDOW` in
/// `benchmarks/src/runner/construction.rs`) must exceed it.
const HINT_CONFIRMATION_DELAY: Duration = Duration::from_secs(1);
/// Initial per-partition exponential cooldown after a contended atomic merge
/// (`500 ms -> 1 s -> ... -> 30 s`, half-jittered) so hot underfull leaves do
/// not spin maintenance workers during continuous churn.
const MERGE_COOLDOWN_BASE: Duration = Duration::from_millis(500);
const HINT_SCAN_PAGE_ITEMS: usize = 64;
const HINT_SCAN_PAGE_BYTES: usize = 64 * 1024;
const RESCAN_MAX_BACKOFF: Duration = Duration::from_secs(30);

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct SaturatedRecovery {
    pub(super) index: LogicalIndexId,
    pub(super) error_kind: ErrorKind,
    pub(super) attempt: u32,
}

#[derive(Default)]
pub(super) struct WorkerControlEffect {
    pub(super) wake_scanner: bool,
    pub(super) evict_index: bool,
    pub(super) saturated: Option<SaturatedRecovery>,
}

#[derive(Clone, Copy)]
enum ScanNeed {
    None,
    Now,
    At(Instant),
}

impl ScanNeed {
    /// Whether a scan is requested now or its scheduled time has passed.
    fn is_due(self, now: Instant) -> bool {
        match self {
            Self::None => false,
            Self::Now => true,
            Self::At(at) => at <= now,
        }
    }
}

/// Active 2-phase wraparound ring scan over the `u16` hash-sharded
/// `MaintenanceHint` buckets: `[start_bucket..=u16::MAX]` then `[0..start_bucket)`.
struct RingScanState {
    start_bucket: u16,
    wrapped: bool,
    cursor: Option<LogicalScanCursor>,
    saw_any_hint: bool,
}

impl RingScanState {
    fn range(&self, manifest: &IndexManifest) -> LogicalRange {
        if self.wrapped {
            LogicalRange::maintenance_hints_bucket_range(manifest, 0, Some(self.start_bucket))
        } else {
            LogicalRange::maintenance_hints_bucket_range(manifest, self.start_bucket, None)
        }
    }

    /// Advances the ring cursor after a scanned page; returns `false` once the
    /// full 65,536-bucket ring is complete.
    fn advance(&mut self, next_cursor: Option<LogicalScanCursor>, saw_hint: bool) -> bool {
        self.saw_any_hint |= saw_hint;
        if let Some(cursor) = next_cursor {
            self.cursor = Some(cursor);
            true
        } else if !self.wrapped && self.start_bucket > 0 {
            self.wrapped = true;
            self.cursor = None;
            true
        } else {
            false
        }
    }
}

/// Per-index persistent `MaintenanceHint` recovery scan state.
struct TrackedIndex {
    manifest: Arc<IndexManifest>,
    ring_scan: Option<RingScanState>,
    scan_need: ScanNeed,
    error_rescan_pending: bool,
    consecutive_error_rescans: u32,
    last_touched: u64,
}

impl TrackedIndex {
    fn new(manifest: Arc<IndexManifest>, scan_now: bool, last_touched: u64) -> Self {
        Self {
            manifest,
            ring_scan: None,
            scan_need: if scan_now {
                ScanNeed::Now
            } else {
                ScanNeed::None
            },
            error_rescan_pending: false,
            consecutive_error_rescans: 0,
            last_touched,
        }
    }

    fn is_idle(&self) -> bool {
        self.ring_scan.is_none() && matches!(self.scan_need, ScanNeed::None)
    }

    fn is_due(&self, now: Instant) -> bool {
        self.ring_scan.is_some() || self.scan_need.is_due(now)
    }

    fn request_immediate(&mut self) {
        self.scan_need = ScanNeed::Now;
        self.error_rescan_pending = false;
        self.consecutive_error_rescans = 0;
    }

    fn schedule_at(&mut self, at: Instant) -> bool {
        match self.scan_need {
            ScanNeed::Now => false,
            ScanNeed::At(existing) if existing <= at => false,
            ScanNeed::At(_) | ScanNeed::None => {
                self.scan_need = ScanNeed::At(at);
                true
            }
        }
    }

    fn schedule_transient_error(
        &mut self,
        index: LogicalIndexId,
        error_kind: ErrorKind,
        config: &RuntimeConfig,
        now: Instant,
    ) -> (Option<Instant>, Option<SaturatedRecovery>) {
        if self.error_rescan_pending || matches!(self.scan_need, ScanNeed::Now) {
            return (None, None);
        }
        let wave = self.consecutive_error_rescans;
        let max_backoff = config.retry_max_backoff().max(RESCAN_MAX_BACKOFF);
        let interval = backoff_interval(config.retry_initial_backoff(), max_backoff, wave);
        let delay = if interval.is_zero() {
            Duration::ZERO
        } else {
            full_jitter(interval, next_jitter_word())
        };
        let target = now + delay;
        self.consecutive_error_rescans = self.consecutive_error_rescans.saturating_add(1);
        self.error_rescan_pending = true;
        self.schedule_at(target);
        let sat = (interval >= max_backoff || wave >= 31).then_some(SaturatedRecovery {
            index,
            error_kind,
            attempt: self.consecutive_error_rescans,
        });
        (Some(target), sat)
    }
}

/// Per-partition exponential cooldown after a contended atomic merge.
#[derive(Clone, Copy, Debug)]
struct MergeCooldown {
    until: Instant,
    attempts: u32,
}

/// Bounded scan-control state shared under its own mutex (strictly disjoint
/// from `FixupQueue` and never held across `.await`).
pub(super) struct ScannerControl {
    tracked_indexes: BTreeMap<LogicalIndexId, TrackedIndex>,
    scan_after: Option<LogicalIndexId>,
    background_hint_sweep: Option<Duration>,
    next_sweep_at: Option<Instant>,
    /// Sleep deadline currently armed by `HintScanner`; suppresses redundant
    /// wakeups for later timers.
    armed_deadline: Option<Instant>,
    /// Bounded (`<= capacity`) keys whose last local worker turn hit a
    /// transient error and must bypass remote-progress deferral on rescan.
    /// Any later turn of the key, or a scan page naming it, removes it.
    retry_owned: HashSet<FixupKey>,
    /// Bounded (`<= capacity`) per-partition exponential cooldown for hot
    /// underfull partitions whose atomic merge deferred on contention.
    merge_cooldown: HashMap<FixupKey, MergeCooldown>,
    pruned_indexes: Vec<LogicalIndexId>,
    capacity: usize,
    touch_seq: u64,
    closed: bool,
}

impl ScannerControl {
    pub(super) fn new(capacity: usize, background_hint_sweep: Option<Duration>) -> Self {
        Self {
            tracked_indexes: BTreeMap::new(),
            scan_after: None,
            background_hint_sweep,
            next_sweep_at: None,
            armed_deadline: None,
            retry_owned: HashSet::new(),
            merge_cooldown: HashMap::new(),
            pruned_indexes: Vec::new(),
            capacity,
            touch_seq: 0,
            closed: false,
        }
    }

    fn needs_wake_for(&self, deadline: Instant) -> bool {
        self.armed_deadline.is_none_or(|armed| deadline < armed)
    }

    pub(super) fn register_index(
        &mut self,
        manifest: Arc<IndexManifest>,
        scan_now: bool,
        now: Instant,
    ) -> bool {
        if self.closed {
            return false;
        }
        self.ensure_tracked(manifest, scan_now);
        let armed_sweep = if let Some(interval) = self.background_hint_sweep
            && !self.tracked_indexes.is_empty()
            && self.next_sweep_at.is_none()
        {
            self.next_sweep_at = Some(now + half_jitter(interval));
            true
        } else {
            false
        };
        scan_now || (armed_sweep && self.next_sweep_at.is_some_and(|at| self.needs_wake_for(at)))
    }

    pub(super) fn unregister_index(&mut self, index: LogicalIndexId) {
        self.tracked_indexes.remove(&index);
        self.retry_owned.retain(|key| key.index != index);
        self.merge_cooldown.retain(|key, _| key.index != index);
        if self.pruned_indexes.len() < MAX_TRACKED_INDEXES {
            self.pruned_indexes.push(index);
        }
        if self.tracked_indexes.is_empty() {
            self.next_sweep_at = None;
        }
    }

    pub(super) fn record_saturated(&mut self, manifest: &Arc<IndexManifest>) -> bool {
        if self.closed {
            return false;
        }
        self.ensure_tracked(Arc::clone(manifest), true);
        true
    }

    /// Re-tracks `manifest`'s index if it was evicted, then schedules its
    /// confirmation scan. Foreground mutations and committed maintenance turns
    /// call this because the hints they mark on partitions they do not offer
    /// (delete and move-out sources, and stalled merges that a topology
    /// completion may now unblock) reach maintenance only through that scan.
    pub(super) fn request_confirmation_for(
        &mut self,
        manifest: &Arc<IndexManifest>,
        now: Instant,
    ) -> bool {
        if self.closed {
            return false;
        }
        self.ensure_tracked(Arc::clone(manifest), false);
        self.request_confirmation(manifest.logical_index_id(), now)
    }

    pub(super) fn request_confirmation(&mut self, index: LogicalIndexId, now: Instant) -> bool {
        if self.closed {
            return false;
        }
        let target = now + HINT_CONFIRMATION_DELAY;
        self.tracked_indexes
            .get_mut(&index)
            .is_some_and(|entry| entry.schedule_at(target))
            && self.needs_wake_for(target)
    }

    /// Applies one worker turn's recovery and confirmation signals in a single
    /// lock acquisition.
    pub(super) fn apply_worker_outcome(
        &mut self,
        offer: &FixupOffer,
        out: &FixupOutcome,
        saturated: bool,
        config: &RuntimeConfig,
        now: Instant,
    ) -> WorkerControlEffect {
        let mut eff = WorkerControlEffect::default();
        if self.closed {
            return eff;
        }
        let index = offer.key.index;
        if out.error == Some(ErrorKind::IndexNotFound) {
            self.unregister_index(index);
            eff.evict_index = true;
            return eff;
        }
        // Only a transient failure (re-inserted below) keeps the key exempt
        // from remote-progress deferral.
        self.retry_owned.remove(&offer.key);
        if out.execution == FixupExecution::Contended {
            let until = self.record_merge_cooldown(offer.key, now);
            if !self.tracked_indexes.contains_key(&index) {
                self.ensure_tracked(Arc::clone(&offer.manifest), false);
            }
            if let Some(entry) = self.tracked_indexes.get_mut(&index)
                && entry.schedule_at(until)
                && self.needs_wake_for(until)
            {
                eff.wake_scanner = true;
            }
        } else {
            self.merge_cooldown.remove(&offer.key);
        }
        // Only a turn that may have committed can have left hints elsewhere
        // or unblocked a stalled merge (a topology completion gives same-tree
        // sources a `Ready` target); the scan re-admits stalled sources, whose
        // hints stay marked. Re-scanning after a turn that committed nothing
        // would re-admit a stalled partition forever.
        if out.may_have_committed && self.request_confirmation_for(&offer.manifest, now) {
            eff.wake_scanner = true;
        }
        if out.made_progress
            && let Some(entry) = self.tracked_indexes.get_mut(&index)
        {
            entry.consecutive_error_rescans = 0;
        }
        if saturated && self.record_saturated(&offer.manifest) {
            eff.wake_scanner = true;
        }
        if let Some(kind) = out.error
            && is_transient_fixup_error(kind)
        {
            if self.retry_owned.len() < self.capacity {
                self.retry_owned.insert(offer.key);
            }
            if !self.tracked_indexes.contains_key(&index) {
                self.ensure_tracked(Arc::clone(&offer.manifest), false);
            }
            if let Some(entry) = self.tracked_indexes.get_mut(&index) {
                let (target, sat) = entry.schedule_transient_error(index, kind, config, now);
                eff.wake_scanner |= target.is_some_and(|at| self.needs_wake_for(at));
                eff.saturated = sat;
            }
        }
        eff
    }

    /// Advances the bounded per-partition exponential merge cooldown for `key`
    /// (`500 ms -> 1 s -> ... -> 30 s`, half-jittered) and returns its wakeup
    /// deadline. Evicts the oldest expired entry (or earliest deadline) when at
    /// capacity so cooldown state stays `O(capacity)`.
    fn record_merge_cooldown(&mut self, key: FixupKey, now: Instant) -> Instant {
        let prev_attempts = self.merge_cooldown.get(&key).map_or(0, |c| c.attempts);
        let interval = backoff_interval(MERGE_COOLDOWN_BASE, RESCAN_MAX_BACKOFF, prev_attempts);
        let until = now + half_jitter(interval);
        let next = MergeCooldown {
            until,
            attempts: prev_attempts.saturating_add(1),
        };
        if let Some(existing) = self.merge_cooldown.get_mut(&key) {
            *existing = next;
        } else if self.capacity > 0 {
            if self.merge_cooldown.len() >= self.capacity {
                let victim = self
                    .merge_cooldown
                    .iter()
                    .filter(|(_, c)| c.until <= now)
                    .min_by_key(|(_, c)| c.until)
                    .or_else(|| self.merge_cooldown.iter().min_by_key(|(_, c)| c.until))
                    .map(|(k, _)| *k);
                if let Some(victim) = victim {
                    self.merge_cooldown.remove(&victim);
                }
            }
            self.merge_cooldown.insert(key, next);
        }
        until
    }

    /// Consumes retry ownership and evaluates active per-partition merge
    /// cooldowns for one scanned hint page under one `ScannerControl` lock.
    ///
    /// Returns `(retry_owned, cooled_down)` where `retry_owned` names in-flight
    /// `DrainingSplit` partitions exempt from remote-progress deferral and
    /// `cooled_down` maps merge-actionable keys whose cooldown has not yet
    /// elapsed to their wakeup deadlines. Keys that grew into splits or became
    /// stale clear their cooldown immediately.
    pub(super) fn take_scan_control(
        &mut self,
        index: LogicalIndexId,
        config: &IndexConfig,
        page: &HintedPartitions,
        now: Instant,
    ) -> (HashSet<FixupKey>, HashMap<FixupKey, Instant>) {
        let mut owned = HashSet::new();
        let mut cooled_down = HashMap::new();
        if self.retry_owned.is_empty() && self.merge_cooldown.is_empty() {
            return (owned, cooled_down);
        }
        let make_key = |tree_id, partition| FixupKey {
            index,
            tree_id,
            partition,
        };
        for &(tree_id, partition, header) in &page.actionable {
            let key = make_key(tree_id, partition);
            if self.retry_owned.remove(&key) && header.state() == PartitionState::DrainingSplit {
                owned.insert(key);
            }
            if let Some(cooldown) = self.merge_cooldown.get(&key).copied() {
                if maintenance_hints::classify(config, header) == Some(FixupKind::Merge) {
                    if now < cooldown.until {
                        cooled_down.insert(key, cooldown.until);
                    }
                } else {
                    // The partition grew past `max` (Split) — never delay a split.
                    self.merge_cooldown.remove(&key);
                }
            }
        }
        for &(tree_id, partition) in &page.stale {
            let key = make_key(tree_id, partition);
            self.retry_owned.remove(&key);
            self.merge_cooldown.remove(&key);
        }
        (owned, cooled_down)
    }

    pub(super) fn close_for_shutdown(&mut self) {
        self.closed = true;
        self.tracked_indexes.clear();
        self.retry_owned.clear();
        self.merge_cooldown.clear();
        self.pruned_indexes.clear();
        self.next_sweep_at = None;
        self.armed_deadline = None;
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
                .filter(|(_, e)| e.is_idle())
                .min_by_key(|(_, e)| e.last_touched)
                .or_else(|| {
                    self.tracked_indexes
                        .iter()
                        .min_by_key(|(_, e)| e.last_touched)
                })
                .map(|(&id, _)| id);
            if let Some(id) = victim {
                self.tracked_indexes.remove(&id);
            }
        }
        self.tracked_indexes
            .insert(index, TrackedIndex::new(manifest, scan_now, seq));
    }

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
                    if entry.ring_scan.is_none() && matches!(entry.scan_need, ScanNeed::None) {
                        entry.scan_need = ScanNeed::Now;
                    }
                }
            }
            Some(_) => {}
        }
    }

    fn earliest_future_deadline(&self, now: Instant) -> Option<Instant> {
        if self.closed {
            return None;
        }
        let mut earliest = self
            .tracked_indexes
            .values()
            .filter_map(|e| match (e.ring_scan.is_none(), e.scan_need) {
                (true, ScanNeed::At(at)) if at > now => Some(at),
                _ => None,
            })
            .min();
        if !self.tracked_indexes.is_empty()
            && let Some(sweep_at) = self.next_sweep_at
            && sweep_at > now
        {
            earliest = Some(earliest.map_or(sweep_at, |e| e.min(sweep_at)));
        }
        earliest
    }

    fn pick_next_scan(
        &mut self,
        now: Instant,
    ) -> Option<(LogicalIndexId, Arc<IndexManifest>, RingScanState)> {
        if self.closed {
            return None;
        }
        let picked = if let Some(after) = self.scan_after {
            Self::pick_from(
                self.tracked_indexes
                    .range_mut((Bound::Excluded(after), Bound::Unbounded)),
                now,
            )
            .or_else(|| {
                Self::pick_from(
                    self.tracked_indexes
                        .range_mut((Bound::Unbounded, Bound::Included(after))),
                    now,
                )
            })
        } else {
            Self::pick_from(self.tracked_indexes.iter_mut(), now)
        };
        if let Some((index, _, _)) = &picked {
            self.scan_after = Some(*index);
        }
        picked
    }

    fn pick_from<'a>(
        iter: impl Iterator<Item = (&'a LogicalIndexId, &'a mut TrackedIndex)>,
        now: Instant,
    ) -> Option<(LogicalIndexId, Arc<IndexManifest>, RingScanState)> {
        for (&index, entry) in iter {
            if let Some(ring) = entry.ring_scan.take() {
                return Some((index, Arc::clone(&entry.manifest), ring));
            }
            if entry.scan_need.is_due(now) {
                entry.scan_need = ScanNeed::None;
                entry.error_rescan_pending = false;
                let ring = RingScanState {
                    start_bucket: next_jitter_word() as u16,
                    wrapped: false,
                    cursor: None,
                    saw_any_hint: false,
                };
                return Some((index, Arc::clone(&entry.manifest), ring));
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ObservedProgress {
    state: PartitionState,
    entry_count: u32,
    ready_at: Instant,
    stale_at: Instant,
    touched: u64,
}

/// Private clock-free remote-progress observation table owned exclusively by
/// `HintScanner` (zero lock sharing).
struct RemoteProbeTable {
    last_seen: HashMap<FixupKey, ObservedProgress>,
    capacity: usize,
    touch_seq: u64,
}

impl RemoteProbeTable {
    fn new(capacity: usize) -> Self {
        Self {
            last_seen: HashMap::new(),
            capacity,
            touch_seq: 0,
        }
    }

    /// Returns `None` to admit immediately or `Some(wait)` to defer without
    /// write locks. When full, evicts only stale observations (`now >= stale_at`)
    /// so fresh entries deterministically reach takeover.
    ///
    /// Takeover keeps the observation, made evictable at once: a later sighting
    /// of the same state and count admits again without another deferral.
    fn probe(
        &mut self,
        key: &FixupKey,
        header: PartitionHeader,
        retry_owned: bool,
        config: &RuntimeConfig,
        now: Instant,
    ) -> Option<Duration> {
        if header.state() != PartitionState::DrainingSplit {
            self.last_seen.remove(key);
            return None;
        }
        let interval = config.recovery_probe_interval(header.level());
        if interval.is_zero() || retry_owned {
            self.last_seen.remove(key);
            return None;
        }
        if let Some(prev) = self.last_seen.get_mut(key)
            && header.entry_count() >= prev.entry_count
            && header.state() == prev.state
        {
            if now < prev.ready_at {
                return Some(prev.ready_at.saturating_duration_since(now));
            }
            prev.stale_at = prev.stale_at.min(now);
            return None;
        }

        let extra = interval / 4;
        let wait = if extra.is_zero() {
            interval
        } else {
            interval.saturating_add(full_jitter(extra, next_jitter_word()))
        };
        let ready_at = now + wait;
        self.touch_seq = self.touch_seq.saturating_add(1);
        let obs = ObservedProgress {
            state: header.state(),
            entry_count: header.entry_count(),
            ready_at,
            stale_at: ready_at.checked_add(interval).unwrap_or(ready_at),
            touched: self.touch_seq,
        };
        if let Some(existing) = self.last_seen.get_mut(key) {
            *existing = obs;
        } else if self.last_seen.len() < self.capacity {
            self.last_seen.insert(*key, obs);
        } else if let Some(victim) = self
            .last_seen
            .iter()
            .filter(|(_, e)| now >= e.stale_at)
            .min_by_key(|(_, e)| e.touched)
            .map(|(k, _)| *k)
        {
            self.last_seen.remove(&victim);
            self.last_seen.insert(*key, obs);
        }
        Some(wait)
    }
}

/// Runs the single dedicated `HintScanner` task until maintenance stops.
pub(super) async fn run_hint_scanner<B: Backend>(guard: WorkerGuard<B>) {
    let inner = &guard.inner;
    let Some(maint) = inner.fixups.as_ref() else {
        return;
    };
    let mut probes = RemoteProbeTable::new(inner.config().fixup_queue_capacity());

    loop {
        let notified = maint.scanner_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if inner.maintenance_cancel.is_cancelled() {
            return;
        }

        let now = Instant::now();
        let (has_due, removed) = {
            let mut control = lock(&maint.control);
            control.armed_deadline = None;
            control.promote_due_sweep(now);
            let removed = std::mem::take(&mut control.pruned_indexes);
            let due = !control.closed && control.tracked_indexes.values().any(|e| e.is_due(now));
            (due, removed)
        };
        if !removed.is_empty() {
            probes.last_seen.retain(|k, _| !removed.contains(&k.index));
        }

        if has_due {
            let budget = lock(&maint.queue).take_scan_budget(HINT_SCAN_PAGE_ITEMS);
            if budget > 0 {
                let next = lock(&maint.control).pick_next_scan(now);
                if let Some((index, manifest, ring)) = next {
                    run_scan_page(inner, maint, &mut probes, index, manifest, ring, budget).await;
                    continue;
                }
            }
        }

        let deadline = {
            let mut control = lock(&maint.control);
            let deadline = control.earliest_future_deadline(now);
            control.armed_deadline = deadline;
            deadline
        };
        let sleep = async {
            match deadline {
                Some(at) => tokio::time::sleep_until(tokio::time::Instant::from_std(at)).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            biased;
            () = inner.maintenance_cancel.cancelled() => return,
            () = notified => {}
            () = sleep => {}
        }
    }
}

async fn run_scan_page<B: Backend>(
    inner: &RuntimeInner<B>,
    maint: &FixupMaintenance,
    probes: &mut RemoteProbeTable,
    index: LogicalIndexId,
    manifest: Arc<IndexManifest>,
    mut ring: RingScanState,
    item_limit: usize,
) {
    if inner.maintenance_cancel.is_cancelled() {
        return;
    }
    let Some(backend) = inner.accepting_backend() else {
        return;
    };
    let limits = ScanLimits {
        item_limit: item_limit.max(1),
        byte_limit: HINT_SCAN_PAGE_BYTES,
    };
    let range = ring.range(&manifest);
    let scanned = async {
        let mut txn = reads::open_validated_read(backend.as_ref(), &manifest).await?;
        let (hints, next_cursor) = maintenance_hints::scan_range_page(
            &mut txn,
            &manifest,
            &range,
            ring.cursor.as_ref(),
            limits,
        )
        .await?;
        let hinted = maintenance_hints::partition_hinted(&mut txn, &manifest, hints).await?;
        Ok::<_, Error>((hinted, next_cursor))
    }
    .await;

    let now = Instant::now();
    match scanned {
        Ok((mut hinted, next_cursor)) => {
            shuffle_hints(&mut hinted.actionable);
            let has_more = ring.advance(next_cursor, !hinted.actionable.is_empty());

            // Extract local retry ownership and active per-partition merge
            // cooldowns before locking `FixupQueue` so `control` and `queue`
            // locks stay strictly disjoint.
            let (retry_owned, cooled_down) =
                lock(&maint.control).take_scan_control(index, manifest.config(), &hinted, now);

            let mut batch = AdmissionBatch::default();
            let mut delta = 0_isize;
            let mut deferred = 0_u64;
            let mut earliest_defer: Option<Instant> = None;
            if inner.is_accepting() && !inner.maintenance_cancel.is_cancelled() {
                let mut queue = lock(&maint.queue);
                let before = queue.backlog();
                if !queue.closed {
                    for (tree_id, partition, header) in hinted.actionable {
                        let key = FixupKey {
                            index,
                            tree_id,
                            partition,
                        };
                        if let Some(&until) = cooled_down.get(&key) {
                            deferred += 1;
                            earliest_defer = Some(earliest_defer.map_or(until, |e| e.min(until)));
                            continue;
                        }
                        let admission = queue.admit_hinted(key, &manifest, || {
                            probes.probe(
                                &key,
                                header,
                                retry_owned.contains(&key),
                                inner.config(),
                                now,
                            )
                        });
                        match admission {
                            HintAdmission::Admission(admission) => batch.record(admission),
                            HintAdmission::Deferred(wait) => {
                                deferred += 1;
                                let wake = now + wait;
                                earliest_defer = Some(earliest_defer.map_or(wake, |e| e.min(wake)));
                            }
                        }
                    }
                }
                delta = backlog_delta(before, queue.backlog());
            }

            if let Some(entry) = lock(&maint.control).tracked_indexes.get_mut(&index) {
                if has_more {
                    entry.ring_scan = Some(ring);
                } else {
                    entry.ring_scan = None;
                    if !ring.saw_any_hint {
                        entry.consecutive_error_rescans = 0;
                    }
                }
                if let Some(wake) = earliest_defer {
                    entry.schedule_at(wake);
                }
                if batch.saturated > 0 {
                    entry.request_immediate();
                }
            }

            if deferred > 0 {
                maint
                    .scanner_deferred
                    .fetch_add(deferred, Ordering::Relaxed);
            }
            batch.report();
            if batch.enqueued > 0 {
                metrics::fixup_backlog_delta(delta);
                inner.wake_workers(batch.enqueued);
            }
            if !hinted.stale.is_empty() {
                clear_stale_hints(
                    backend.as_ref(),
                    &manifest,
                    &hinted.stale,
                    &inner.maintenance_cancel,
                )
                .await;
            }
        }
        Err(error) if error.kind() == ErrorKind::IndexNotFound => {
            lock(&maint.control).unregister_index(index);
            probes.last_seen.retain(|k, _| k.index != index);
            inner.evict_index_caches(index);
        }
        Err(error) => {
            let saturated = {
                let mut control = lock(&maint.control);
                let closed = control.closed;
                control.tracked_indexes.get_mut(&index).and_then(|entry| {
                    entry.ring_scan = None;
                    (is_transient_fixup_error(error.kind())
                        && !closed
                        && !inner.maintenance_cancel.is_cancelled())
                    .then(|| {
                        entry
                            .schedule_transient_error(index, error.kind(), inner.config(), now)
                            .1
                    })
                    .flatten()
                })
            };
            if let Some(sat) = saturated {
                metrics::fixup_recovery_saturated(sat.error_kind);
                trace::fixup_recovery_backoff_saturated(sat.index, sat.error_kind, sat.attempt);
            }
        }
    }
}

/// Shuffles scanned hints in-place using per-process entropy so concurrent
/// writer processes do not stampede on the lexicographically first partition.
fn shuffle_hints<T>(hints: &mut [T]) {
    let mut state = next_jitter_word();
    for i in (1..hints.len()).rev() {
        state = xxh3_64(&state.to_le_bytes());
        hints.swap(i, (state as usize) % (i + 1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{IndexConfig, Metric, PartitionKey, TreeId};
    use crate::observe::labels::FixupExecution;
    use crate::storage::test_support::{pk, test_manifest, tid};
    use crate::storage::values::PartitionTransition;

    fn manifest(index_id: u64) -> Arc<IndexManifest> {
        Arc::new(test_manifest(
            index_id,
            IndexConfig::new(1, Metric::L2).expect("valid config"),
            [0_u8; 32],
        ))
    }

    fn offer(manifest: &Arc<IndexManifest>, tree: u64, partition: u64) -> FixupOffer {
        FixupOffer {
            key: FixupKey {
                index: manifest.logical_index_id(),
                tree_id: tid(tree),
                partition: pk(partition),
            },
            manifest: Arc::clone(manifest),
        }
    }

    fn header(level: u32, count: u32, transition: PartitionTransition) -> PartitionHeader {
        let parent = (transition != PartitionTransition::Ready).then(|| pk(1));
        PartitionHeader::new(level, count, 0, parent, transition).expect("header")
    }

    fn draining(count: u32) -> PartitionHeader {
        header(
            1,
            count,
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
            },
        )
    }

    fn outcome(error: Option<ErrorKind>, made_progress: bool) -> FixupOutcome {
        FixupOutcome {
            execution: FixupExecution::Settled,
            error,
            followups: Vec::new(),
            made_progress,
            may_have_committed: false,
        }
    }

    #[test]
    fn transient_error_wave_increments_once_handles_backend_and_never_abandons() {
        let config = RuntimeConfig::default()
            .with_retry_backoff(Duration::from_millis(10), Duration::from_millis(100))
            .expect("config");
        let m = manifest(1);
        let mut control = ScannerControl::new(16, None);
        let now = Instant::now();
        control.register_index(Arc::clone(&m), false, now);

        for w in 0..8_u64 {
            let eff = control.apply_worker_outcome(
                &offer(&m, 1, w + 1),
                &outcome(Some(ErrorKind::Backend), false),
                false,
                &config,
                now,
            );
            assert!(eff.saturated.is_none());
        }
        let entry = control.tracked_indexes.get(&m.logical_index_id()).unwrap();
        assert_eq!(entry.consecutive_error_rescans, 1);
        assert!(matches!(entry.scan_need, ScanNeed::At(_)));

        let mut t = now;
        let mut saw_saturated = 0_u32;
        for wave in 1..=15_u32 {
            t += Duration::from_secs(60);
            let (idx, _, _) = control.pick_next_scan(t).expect("scheduled forever");
            assert_eq!(idx, m.logical_index_id());
            let eff = control.apply_worker_outcome(
                &offer(&m, 1, 1),
                &outcome(Some(ErrorKind::Backend), false),
                false,
                &config,
                t,
            );
            if wave < 12 {
                assert!(eff.saturated.is_none());
            } else {
                let sat = eff.saturated.expect("saturated wave signal");
                assert_eq!(
                    (sat.error_kind, sat.attempt),
                    (ErrorKind::Backend, wave + 1)
                );
                saw_saturated += 1;
            }
        }
        assert_eq!(saw_saturated, 4);

        control.apply_worker_outcome(&offer(&m, 1, 1), &outcome(None, true), false, &config, t);
        assert_eq!(
            control
                .tracked_indexes
                .get(&m.logical_index_id())
                .unwrap()
                .consecutive_error_rescans,
            0
        );
    }

    #[test]
    fn round_robin_future_deadlines_and_confirmation_coalescing() {
        let mut control = ScannerControl::new(16, None);
        let now = Instant::now();
        let (m1, m2, m3) = (manifest(1), manifest(2), manifest(3));
        for m in [&m1, &m2, &m3] {
            control.register_index(Arc::clone(m), true, now);
        }

        let mut picked = Vec::new();
        for _ in 0..4 {
            let (idx, _, _) = control.pick_next_scan(now).expect("due scan");
            picked.push(idx.get());
            control
                .tracked_indexes
                .get_mut(&idx)
                .unwrap()
                .request_immediate();
        }
        assert_eq!(picked, vec![1, 2, 3, 1]);

        for entry in control.tracked_indexes.values_mut() {
            entry.scan_need = ScanNeed::None;
        }
        let later = now + Duration::from_secs(10);
        control
            .tracked_indexes
            .get_mut(&m1.logical_index_id())
            .unwrap()
            .schedule_at(later);
        assert_eq!(control.earliest_future_deadline(now), Some(later));
        assert!(control.tracked_indexes.values().any(|e| e.is_due(later)));

        // Confirmation wakes once, then coalesces later writes while armed.
        control.armed_deadline = Some(later);
        assert!(control.request_confirmation(m2.logical_index_id(), now));
        control.armed_deadline = control.earliest_future_deadline(now);
        assert!(
            !control.request_confirmation(m2.logical_index_id(), now + Duration::from_millis(50))
        );
    }

    #[test]
    fn periodic_background_sweep_wakes_only_idle_indexes() {
        let (m1, m2) = (manifest(1), manifest(2));
        let mut control = ScannerControl::new(16, Some(Duration::from_secs(10)));
        let now = Instant::now();
        assert!(control.register_index(Arc::clone(&m1), false, now));
        let sweep_at = control.earliest_future_deadline(now).expect("sweep timer");
        assert!(
            sweep_at >= now + Duration::from_secs(5) && sweep_at <= now + Duration::from_secs(10)
        );

        control.register_index(Arc::clone(&m2), false, now);
        let far = now + Duration::from_secs(3_600);
        control
            .tracked_indexes
            .get_mut(&m2.logical_index_id())
            .unwrap()
            .schedule_at(far);

        control.promote_due_sweep(sweep_at);
        let (idx, _, _) = control.pick_next_scan(sweep_at).expect("idle index 1");
        assert_eq!(idx, m1.logical_index_id());
        let e2 = control.tracked_indexes.get(&m2.logical_index_id()).unwrap();
        assert!(matches!(e2.scan_need, ScanNeed::At(at) if at == far));
    }

    #[test]
    fn progress_probe_defers_active_remote_and_takes_over_stalled_after_one_interval() {
        let m = manifest(1);
        let mut probes = RemoteProbeTable::new(4);
        let k = offer(&m, 1, 7).key;
        let interval = Duration::from_millis(500);
        let config = RuntimeConfig::default().with_recovery_probe_interval(interval);
        let t0 = Instant::now();

        let w1 = probes
            .probe(&k, draining(100), false, &config, t0)
            .expect("first sight defers");
        assert!(w1 >= interval && w1 <= interval + interval / 4);
        assert!(
            probes
                .probe(
                    &k,
                    draining(100),
                    false,
                    &config,
                    t0 + Duration::from_millis(100)
                )
                .is_some()
        );
        let t1 = t0 + w1 + Duration::from_millis(1);
        let w2 = probes
            .probe(&k, draining(60), false, &config, t1)
            .expect("progress re-defers");
        assert!(w2 >= interval);
        assert!(
            probes
                .probe(&k, draining(60), false, &config, t1 + w2)
                .is_none()
        );
        // Takeover keeps the observation: an unchanged re-sighting admits at
        // once, while later progress defers again.
        let t2 = t1 + w2 + Duration::from_secs(10);
        assert!(probes.probe(&k, draining(60), false, &config, t2).is_none());
        assert!(probes.probe(&k, draining(50), false, &config, t2).is_some());
    }

    #[test]
    fn progress_probe_never_defers_retry_owned_or_zero_interval_and_stays_bounded() {
        let m = manifest(1);
        let mut probes = RemoteProbeTable::new(2);
        let now = Instant::now();
        let config = RuntimeConfig::default().with_recovery_probe_interval(Duration::from_secs(60));
        let zero = RuntimeConfig::default().with_recovery_probe_interval(Duration::ZERO);

        assert!(
            probes
                .probe(&offer(&m, 1, 99).key, draining(10), false, &zero, now)
                .is_none()
        );
        assert!(
            probes
                .probe(&offer(&m, 1, 1).key, draining(5), true, &config, now)
                .is_none()
        );

        let (k10, k11) = (offer(&m, 1, 10).key, offer(&m, 1, 11).key);
        let w10 = probes
            .probe(&k10, draining(5), false, &config, now)
            .unwrap();
        let w11 = probes
            .probe(&k11, draining(5), false, &config, now)
            .unwrap();
        for p in 12..=15_u64 {
            assert!(
                probes
                    .probe(&offer(&m, 1, p).key, draining(5), false, &config, now)
                    .is_some()
            );
            assert_eq!(probes.last_seen.len(), 2);
            assert!(probes.last_seen.contains_key(&k10) && probes.last_seen.contains_key(&k11));
        }

        let ready_t = now + w10.max(w11);
        assert!(
            probes
                .probe(&k10, draining(5), false, &config, ready_t)
                .is_none()
        );
        let (k12, k13) = (offer(&m, 1, 12).key, offer(&m, 1, 13).key);
        let _ = probes.probe(&k12, draining(5), false, &config, ready_t);
        let stale_t = probes.last_seen.get(&k11).unwrap().stale_at;
        let _ = probes.probe(
            &k13,
            draining(5),
            false,
            &config,
            stale_t - Duration::from_millis(1),
        );
        assert!(probes.last_seen.contains_key(&k11));
        let _ = probes.probe(&k13, draining(5), false, &config, stale_t);
        assert!(!probes.last_seen.contains_key(&k11));
        assert!(probes.last_seen.contains_key(&k12) && probes.last_seen.contains_key(&k13));
    }

    /// Retry ownership lasts only until the key's next turn or the next scan
    /// page naming it, so keys whose partitions moved on (a contended `Ready`
    /// leaf that later split, a stale hint) never fill the bounded set.
    #[test]
    fn retry_ownership_is_released_by_later_turns_and_scan_pages() {
        let m = manifest(1);
        let index = m.logical_index_id();
        let config = RuntimeConfig::default();
        let now = Instant::now();
        let mut control = ScannerControl::new(4, None);
        control.register_index(Arc::clone(&m), false, now);
        let fail = |control: &mut ScannerControl, p: u64| {
            control.apply_worker_outcome(
                &offer(&m, 1, p),
                &outcome(Some(ErrorKind::ContentionExhausted), false),
                false,
                &config,
                now,
            );
        };
        for p in 1..=4_u64 {
            fail(&mut control, p);
        }
        assert_eq!(control.retry_owned.len(), 4);

        // A later turn of key 1 that does not fail transiently releases it.
        control.apply_worker_outcome(&offer(&m, 1, 1), &outcome(None, true), false, &config, now);
        assert!(!control.retry_owned.contains(&offer(&m, 1, 1).key));

        // A page naming key 2 in flight hands its ownership to that page; one
        // naming key 3 `Ready` or key 4 stale releases them without it.
        let page = HintedPartitions {
            actionable: vec![
                (tid(1), pk(2), draining(5)),
                (tid(1), pk(3), header(1, 10, PartitionTransition::Ready)),
            ],
            stale: vec![(tid(1), pk(4))],
        };
        let (owned, cooled) = control.take_scan_control(index, m.config(), &page, now);
        assert_eq!(owned, HashSet::from([offer(&m, 1, 2).key]));
        assert!(cooled.is_empty());
        assert!(control.retry_owned.is_empty());

        // The freed capacity admits new transient failures again.
        fail(&mut control, 5);
        assert!(control.retry_owned.contains(&offer(&m, 1, 5).key));
    }

    #[test]
    fn merge_cooldown_grows_exponentially_bypasses_splits_and_clears_on_settle() {
        let m = manifest(1);
        let index = m.logical_index_id();
        let config = RuntimeConfig::default();
        let t0 = Instant::now();
        let mut control = ScannerControl::new(2, None);
        control.register_index(Arc::clone(&m), false, t0);

        let contended = FixupOutcome {
            execution: FixupExecution::Contended,
            error: None,
            followups: Vec::new(),
            made_progress: false,
            may_have_committed: false,
        };
        let off = offer(&m, 1, 7);
        let eff = control.apply_worker_outcome(&off, &contended, false, &config, t0);
        assert!(eff.wake_scanner);
        assert_eq!(control.tracked_indexes[&index].consecutive_error_rescans, 0);
        let first_until = control.merge_cooldown[&off.key].until;
        assert!(first_until >= t0 + MERGE_COOLDOWN_BASE / 2);

        // Merge-actionable scan before cooldown expires defers it.
        let underfull = PartitionHeader::new(1, 5, 1, Some(pk(1)), PartitionTransition::Ready)
            .expect("underfull leaf");
        let page = HintedPartitions {
            actionable: vec![(tid(1), pk(7), underfull)],
            stale: Vec::new(),
        };
        let (_, cooled) = control.take_scan_control(index, m.config(), &page, t0);
        assert_eq!(cooled.get(&off.key), Some(&first_until));

        // Once the leaf grows oversized (Split), cooldown clears immediately.
        let oversized = PartitionHeader::new(
            1,
            m.config().max_leaf_partition_entries() + 1,
            2,
            Some(pk(1)),
            PartitionTransition::Ready,
        )
        .expect("oversized leaf");
        let split_page = HintedPartitions {
            actionable: vec![(tid(1), pk(7), oversized)],
            stale: Vec::new(),
        };
        let (_, cooled) = control.take_scan_control(index, m.config(), &split_page, t0);
        assert!(cooled.is_empty());
        assert!(!control.merge_cooldown.contains_key(&off.key));

        // Repeated Contended turns stay bounded by capacity and grow backoff.
        control.apply_worker_outcome(&off, &contended, false, &config, t0);
        control.apply_worker_outcome(&off, &contended, false, &config, t0);
        assert_eq!(control.merge_cooldown[&off.key].attempts, 2);
        control.apply_worker_outcome(&offer(&m, 1, 8), &contended, false, &config, t0);
        control.apply_worker_outcome(&offer(&m, 1, 9), &contended, false, &config, t0);
        assert_eq!(control.merge_cooldown.len(), 2);

        // Settling clears the key's cooldown.
        control.apply_worker_outcome(&offer(&m, 1, 9), &outcome(None, true), false, &config, t0);
        assert!(!control.merge_cooldown.contains_key(&offer(&m, 1, 9).key));
    }

    #[test]
    fn shuffle_hints_preserves_multiset() {
        let original: Vec<(TreeId, PartitionKey)> = (1..=32_u64).map(|i| (tid(i), pk(i))).collect();
        let mut shuffled = original.clone();
        shuffle_hints(&mut shuffled);
        let orig: HashSet<_> = original.into_iter().collect();
        let shuf: HashSet<_> = shuffled.into_iter().collect();
        assert_eq!(orig, shuf);
    }

    #[test]
    fn wraparound_ring_scan_partitions_all_65536_buckets_without_gaps_or_overlap() {
        let m = manifest(7);
        let full = LogicalRange::maintenance_hints(&m);
        for start_bucket in [0_u16, 1, 12_345, u16::MAX] {
            let mut ring = RingScanState {
                start_bucket,
                wrapped: false,
                cursor: None,
                saw_any_hint: false,
            };
            let r1 = ring.range(&m);
            if start_bucket == 0 {
                assert_eq!(
                    (r1.raw().start(), r1.raw().end()),
                    (full.raw().start(), full.raw().end())
                );
                assert!(!ring.advance(None, false));
            } else {
                assert!(ring.advance(None, false));
                let r2 = ring.range(&m);
                assert_eq!(r2.raw().start(), full.raw().start());
                assert_eq!(r2.raw().end(), r1.raw().start());
                assert_eq!(r1.raw().end(), full.raw().end());
                assert!(!ring.advance(None, false));
            }
        }
    }
}
