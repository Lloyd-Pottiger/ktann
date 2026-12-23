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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Bound;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_64;

use crate::api::{
    Error, ErrorKind, IndexConfig, LogicalIndexId, PartitionKey, RuntimeConfig, TreeId,
};
use crate::observe::labels::{FixupExecution, FixupKind};
use crate::observe::{metrics, trace};
use crate::storage::backend::{Backend, ScanLimits};
use crate::storage::keys::{self, KeyRange};
use crate::storage::maintenance_hints::{self, HintedPartitions};
use crate::storage::values::{IndexManifest, PartitionHeader, PartitionState};

use super::super::lifecycle::{backoff_interval, full_jitter, half_jitter, next_jitter_word};
use super::super::{RuntimeInner, reads};
use super::worker::{FixupOutcome, clear_stale_hints};
use super::{
    AdmissionBatch, FixupKey, FixupMaintenance, FixupOffer, HintAdmission, WorkerGuard,
    backlog_delta, lock,
};

const MAX_TRACKED_INDEXES: usize = 1_024;
/// Global cap across all tracked indexes on locally queued `(TreeId,
/// PartitionKey)` hint confirmations before falling back to a full ring scan.
const MAX_CONFIRM_PENDING: usize = 4_096;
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
    cursor: Option<Bytes>,
    saw_any_hint: bool,
}

impl RingScanState {
    fn range(&self, manifest: &IndexManifest) -> KeyRange {
        if self.wrapped {
            keys::maintenance_hint_bucket_range(
                manifest.logical_index_id(),
                0,
                Some(self.start_bucket),
            )
        } else {
            keys::maintenance_hint_bucket_range(
                manifest.logical_index_id(),
                self.start_bucket,
                None,
            )
        }
    }

    /// Advances the ring cursor after a scanned page; returns `false` once the
    /// full 65,536-bucket ring is complete.
    fn advance(&mut self, next_cursor: Option<Bytes>, saw_hint: bool) -> bool {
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

/// One unit of work popped from [`ScannerControl`] for `HintScanner`.
enum ScannerWork {
    /// One page of a 2-phase wraparound ring scan over `0x08` buckets.
    RingPage(RingScanState),
    /// One bounded batch of locally marked or deferred partitions to confirm
    /// via a single coalesced `batch_get` without scanning `0x08`.
    ConfirmBatch(Vec<(TreeId, PartitionKey)>),
}

/// Per-index persistent `MaintenanceHint` recovery and local confirmation state.
struct TrackedIndex {
    manifest: Arc<IndexManifest>,
    ring_scan: Option<RingScanState>,
    scan_need: ScanNeed,
    error_rescan_pending: bool,
    consecutive_error_rescans: u32,
    /// Per-partition local confirmation deadlines (`confirm_due` and
    /// `confirm_order` stay in exact 1-to-1 bijection so only partitions with
    /// `due <= now` pop and heterogeneous cooldown / probe wakeups never spin
    /// or trigger early re-probes).
    confirm_due: HashMap<(TreeId, PartitionKey), Instant>,
    confirm_order: BTreeSet<(Instant, TreeId, PartitionKey)>,
    /// Bounded (`<= capacity`) underfull `Ready` merges that stalled with no
    /// legal same-level `Ready` target; woken on same-tree `TopologyCompleted`.
    stalled_merges: HashSet<(TreeId, PartitionKey)>,
    /// Set if `stalled_merges` overflowed capacity; a full ring scan clears it.
    stalled_overflow: bool,
    /// Most recent local `TopologyCompleted` timestamp on this index, catching
    /// a merge whose turn started before a completion and returned `Stalled`
    /// after it.
    last_topology_completed: Option<Instant>,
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
            confirm_due: HashMap::new(),
            confirm_order: BTreeSet::new(),
            stalled_merges: HashSet::new(),
            stalled_overflow: false,
            last_topology_completed: None,
            last_touched,
        }
    }

    fn earliest_confirm_due(&self) -> Option<Instant> {
        self.confirm_order.first().map(|&(at, _, _)| at)
    }

    fn is_idle(&self) -> bool {
        self.ring_scan.is_none()
            && matches!(self.scan_need, ScanNeed::None)
            && self.confirm_due.is_empty()
    }

    fn is_due(&self, now: Instant) -> bool {
        self.ring_scan.is_some()
            || self.scan_need.is_due(now)
            || self.earliest_confirm_due().is_some_and(|at| at <= now)
    }

    fn clear_confirm(&mut self) -> usize {
        let cleared = self.confirm_due.len();
        self.confirm_due.clear();
        self.confirm_order.clear();
        cleared
    }

    /// Drops pending local confirmations at or after `cutoff` once a full-ring
    /// scan is scheduled to run at or before `cutoff`, returning the count
    /// freed.
    fn prune_confirm_at_or_after(&mut self, cutoff: Instant) -> usize {
        let mut removed = 0_usize;
        while let Some(&(at, tree_id, partition)) = self.confirm_order.last() {
            if at < cutoff {
                break;
            }
            self.confirm_order.pop_last();
            self.confirm_due.remove(&(tree_id, partition));
            removed += 1;
        }
        removed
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
    /// Total queued entries across every tracked index's `confirm_due`
    /// (`<= MAX_CONFIRM_PENDING`).
    confirm_pending_total: usize,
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
            confirm_pending_total: 0,
            pruned_indexes: Vec::new(),
            capacity,
            touch_seq: 0,
            closed: false,
        }
    }

    fn remove_tracked(&mut self, index: LogicalIndexId) {
        if let Some(removed) = self.tracked_indexes.remove(&index) {
            self.confirm_pending_total = self
                .confirm_pending_total
                .saturating_sub(removed.confirm_due.len());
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
        self.remove_tracked(index);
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

    /// Queues locally marked `(TreeId, PartitionKey)` leaves for coalesced
    /// point-read confirmation after [`HINT_CONFIRMATION_DELAY`], falling back
    /// to a full ring scan only if the bounded pending set overflows.
    pub(super) fn request_confirm_hints(
        &mut self,
        manifest: &Arc<IndexManifest>,
        hints: &[(TreeId, PartitionKey)],
        now: Instant,
    ) -> bool {
        self.request_confirm_at(manifest, hints, now + HINT_CONFIRMATION_DELAY)
    }

    /// Queues `(TreeId, PartitionKey)` partitions for local point-read
    /// confirmation at `target`, falling back to a full ring scan on overflow.
    fn request_confirm_at(
        &mut self,
        manifest: &Arc<IndexManifest>,
        hints: &[(TreeId, PartitionKey)],
        target: Instant,
    ) -> bool {
        if self.closed || hints.is_empty() {
            return false;
        }
        self.ensure_tracked(Arc::clone(manifest), false);
        self.queue_confirm_entries(
            manifest.logical_index_id(),
            hints
                .iter()
                .map(|&(tree_id, partition)| (tree_id, partition, target)),
        )
    }

    /// Inserts `(tree_id, partition, target)` entries into an already-tracked
    /// index's per-key confirmation schedule without resurrecting an
    /// unregistered index, returning whether `HintScanner` must wake for an
    /// earlier deadline. Falls back to scheduling a full ring scan on global
    /// `MAX_CONFIRM_PENDING` overflow and prunes entries subsumed by that scan
    /// so global headroom is reclaimed immediately.
    fn queue_confirm_entries(
        &mut self,
        index: LogicalIndexId,
        entries: impl IntoIterator<Item = (TreeId, PartitionKey, Instant)>,
    ) -> bool {
        if self.closed {
            return false;
        }
        let Some(entry) = self.tracked_indexes.get_mut(&index) else {
            return false;
        };
        // A full-ring scan not yet started and due at or before `target` will
        // visit every hint committed before it starts.
        let ring_cover_at = if entry.ring_scan.is_none() {
            match entry.scan_need {
                ScanNeed::Now => return false,
                ScanNeed::At(at) => Some(at),
                ScanNeed::None => None,
            }
        } else {
            None
        };
        let prev_earliest = entry.earliest_confirm_due();
        let mut earliest_armed: Option<Instant> = None;
        let mut overflow_at: Option<Instant> = None;
        for (tree_id, partition, target) in entries {
            if ring_cover_at.is_some_and(|at| at <= target) {
                continue;
            }
            let part = (tree_id, partition);
            if let Some(&existing) = entry.confirm_due.get(&part) {
                if target < existing {
                    entry.confirm_order.remove(&(existing, tree_id, partition));
                    entry.confirm_due.insert(part, target);
                    entry.confirm_order.insert((target, tree_id, partition));
                    earliest_armed = Some(earliest_armed.map_or(target, |e| e.min(target)));
                }
                continue;
            }
            if self.confirm_pending_total >= MAX_CONFIRM_PENDING {
                overflow_at = Some(overflow_at.map_or(target, |e| e.min(target)));
                continue;
            }
            entry.confirm_due.insert(part, target);
            entry.confirm_order.insert((target, tree_id, partition));
            self.confirm_pending_total += 1;
        }
        if let Some(after_earliest) = entry.earliest_confirm_due()
            && prev_earliest.is_none_or(|prev| after_earliest < prev)
        {
            earliest_armed = Some(earliest_armed.map_or(after_earliest, |e| e.min(after_earliest)));
        }
        if let Some(target) = overflow_at {
            if entry.schedule_at(target) {
                earliest_armed = Some(earliest_armed.map_or(target, |e| e.min(target)));
            }
            if entry.ring_scan.is_none() {
                let pruned = entry.prune_confirm_at_or_after(target);
                self.confirm_pending_total = self.confirm_pending_total.saturating_sub(pruned);
            }
        }
        earliest_armed.is_some_and(|at| self.needs_wake_for(at))
    }

    /// Schedules a coalesced full-ring confirmation scan when the exact marked
    /// leaves are unknown (for example after `CommitOutcomeUnknown` or stalled
    /// merge overflow).
    pub(super) fn request_ring_confirmation(
        &mut self,
        manifest: &Arc<IndexManifest>,
        now: Instant,
    ) -> bool {
        if self.closed {
            return false;
        }
        let target = now + HINT_CONFIRMATION_DELAY;
        self.ensure_tracked_mut(Arc::clone(manifest), false)
            .schedule_at(target)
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
        let part = (offer.key.tree_id, offer.key.partition);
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
            eff.wake_scanner |= self.request_confirm_at(&offer.manifest, &[part], until);
        } else {
            self.merge_cooldown.remove(&offer.key);
        }
        if out.execution == FixupExecution::Stalled {
            let cap = self.capacity;
            let entry = self.ensure_tracked_mut(Arc::clone(&offer.manifest), false);
            if entry
                .last_topology_completed
                .is_some_and(|at| at >= out.started_at)
            {
                // A topology completion landed after this turn opened its
                // snapshot; re-check the stalled source once via local
                // confirmation without scanning the full ring.
                eff.wake_scanner |= self.request_confirm_hints(&offer.manifest, &[part], now);
            } else if entry.stalled_merges.len() < cap {
                entry.stalled_merges.insert(part);
            } else if !entry.stalled_merges.contains(&part) {
                entry.stalled_overflow = true;
            }
        } else if let Some(entry) = self.tracked_indexes.get_mut(&index) {
            entry.stalled_merges.remove(&part);
        }
        if !out.confirm_hints.is_empty() {
            let hints: Vec<(TreeId, PartitionKey)> = out
                .confirm_hints
                .iter()
                .map(|&partition| (offer.key.tree_id, partition))
                .collect();
            eff.wake_scanner |= self.request_confirm_hints(&offer.manifest, &hints, now);
        }
        if out.topology_completed {
            let entry = self.ensure_tracked_mut(Arc::clone(&offer.manifest), false);
            entry.last_topology_completed = Some(now);
            let mut woken_stalled = Vec::new();
            entry.stalled_merges.retain(|&(tree_id, partition)| {
                if tree_id == offer.key.tree_id {
                    woken_stalled.push((tree_id, partition));
                    false
                } else {
                    true
                }
            });
            let overflow = entry.stalled_overflow;
            if !woken_stalled.is_empty() {
                eff.wake_scanner |=
                    self.request_confirm_hints(&offer.manifest, &woken_stalled, now);
            }
            if overflow {
                eff.wake_scanner |= self.request_ring_confirmation(&offer.manifest, now);
            }
        }
        if out.unknown_outcome {
            eff.wake_scanner |= self.request_ring_confirmation(&offer.manifest, now);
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
            let entry = if self.tracked_indexes.contains_key(&index) {
                self.tracked_indexes.get_mut(&index).expect("tracked")
            } else {
                self.ensure_tracked_mut(Arc::clone(&offer.manifest), false)
            };
            let (target, sat) = entry.schedule_transient_error(index, kind, config, now);
            eff.wake_scanner |= target.is_some_and(|at| self.needs_wake_for(at));
            eff.saturated = sat;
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
    /// elapsed to their wakeup deadlines. Keys that grew into splits clear
    /// their cooldown immediately; stale and corrupt keys, which are not
    /// admitted, clear all their state.
    pub(super) fn take_scan_control(
        &mut self,
        index: LogicalIndexId,
        config: &IndexConfig,
        page: &HintedPartitions,
        now: Instant,
    ) -> (HashSet<FixupKey>, HashMap<FixupKey, Instant>) {
        let mut owned = HashSet::new();
        let mut cooled_down = HashMap::new();
        let has_stalled = self
            .tracked_indexes
            .get(&index)
            .is_some_and(|entry| !entry.stalled_merges.is_empty());
        if self.retry_owned.is_empty() && self.merge_cooldown.is_empty() && !has_stalled {
            return (owned, cooled_down);
        }
        let make_key = |tree_id, partition| FixupKey {
            index,
            tree_id,
            partition,
        };
        let mut stalled = self
            .tracked_indexes
            .get_mut(&index)
            .map(|entry| &mut entry.stalled_merges);
        for &(tree_id, partition, header) in &page.actionable {
            let key = make_key(tree_id, partition);
            if self.retry_owned.remove(&key) && header.state() == PartitionState::DrainingSplit {
                owned.insert(key);
            }
            let is_merge = maintenance_hints::classify(config, header) == Some(FixupKind::Merge);
            if !is_merge && let Some(stalled_set) = stalled.as_deref_mut() {
                stalled_set.remove(&(tree_id, partition));
            }
            if let Some(cooldown) = self.merge_cooldown.get(&key).copied() {
                if is_merge {
                    if now < cooldown.until {
                        cooled_down.insert(key, cooldown.until);
                    }
                } else {
                    // The partition grew past `max` (Split) — never delay a split.
                    self.merge_cooldown.remove(&key);
                }
            }
        }
        let stale = page.stale.iter().map(|&(tree_id, pk, _)| (tree_id, pk));
        for (tree_id, partition) in stale.chain(page.corrupt.iter().copied()) {
            let key = make_key(tree_id, partition);
            self.retry_owned.remove(&key);
            self.merge_cooldown.remove(&key);
            if let Some(stalled_set) = stalled.as_deref_mut() {
                stalled_set.remove(&(tree_id, partition));
            }
        }
        (owned, cooled_down)
    }

    pub(super) fn close_for_shutdown(&mut self) {
        self.closed = true;
        self.tracked_indexes.clear();
        self.retry_owned.clear();
        self.merge_cooldown.clear();
        self.confirm_pending_total = 0;
        self.pruned_indexes.clear();
        self.next_sweep_at = None;
        self.armed_deadline = None;
    }

    fn ensure_tracked(&mut self, manifest: Arc<IndexManifest>, scan_now: bool) {
        let _ = self.ensure_tracked_mut(manifest, scan_now);
    }

    fn ensure_tracked_mut(
        &mut self,
        manifest: Arc<IndexManifest>,
        scan_now: bool,
    ) -> &mut TrackedIndex {
        let index = manifest.logical_index_id();
        self.touch_seq = self.touch_seq.saturating_add(1);
        let seq = self.touch_seq;
        if self.tracked_indexes.contains_key(&index) {
            let entry = self.tracked_indexes.get_mut(&index).expect("checked");
            entry.manifest = manifest;
            if scan_now {
                entry.request_immediate();
            }
            entry.last_touched = seq;
            return entry;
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
                self.remove_tracked(id);
            }
        }
        self.tracked_indexes
            .entry(index)
            .or_insert_with(|| TrackedIndex::new(manifest, scan_now, seq))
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
        let mut earliest: Option<Instant> = None;
        let mut consider = |at: Instant| {
            if at > now {
                earliest = Some(earliest.map_or(at, |e| e.min(at)));
            }
        };
        for entry in self.tracked_indexes.values() {
            if entry.ring_scan.is_none()
                && let ScanNeed::At(at) = entry.scan_need
            {
                consider(at);
            }
            if let Some(at) = entry.earliest_confirm_due() {
                consider(at);
            }
        }
        if !self.tracked_indexes.is_empty()
            && let Some(sweep_at) = self.next_sweep_at
        {
            consider(sweep_at);
        }
        earliest
    }

    fn pick_next_work(
        &mut self,
        now: Instant,
        max_items: usize,
    ) -> Option<(LogicalIndexId, Arc<IndexManifest>, ScannerWork)> {
        if self.closed {
            return None;
        }
        let max_items = max_items.max(1);
        let picked = if let Some(after) = self.scan_after {
            Self::pick_from(
                self.tracked_indexes
                    .range_mut((Bound::Excluded(after), Bound::Unbounded)),
                &mut self.confirm_pending_total,
                now,
                max_items,
            )
            .or_else(|| {
                Self::pick_from(
                    self.tracked_indexes
                        .range_mut((Bound::Unbounded, Bound::Included(after))),
                    &mut self.confirm_pending_total,
                    now,
                    max_items,
                )
            })
        } else {
            Self::pick_from(
                self.tracked_indexes.iter_mut(),
                &mut self.confirm_pending_total,
                now,
                max_items,
            )
        };
        if let Some((index, _, _)) = &picked {
            self.scan_after = Some(*index);
        }
        picked
    }

    fn pick_from<'a>(
        iter: impl Iterator<Item = (&'a LogicalIndexId, &'a mut TrackedIndex)>,
        confirm_pending_total: &mut usize,
        now: Instant,
        max_items: usize,
    ) -> Option<(LogicalIndexId, Arc<IndexManifest>, ScannerWork)> {
        for (&index, entry) in iter {
            if let Some(ring) = entry.ring_scan.take() {
                return Some((
                    index,
                    Arc::clone(&entry.manifest),
                    ScannerWork::RingPage(ring),
                ));
            }
            if entry.scan_need.is_due(now) {
                entry.scan_need = ScanNeed::None;
                entry.error_rescan_pending = false;
                entry.stalled_overflow = false;
                let cleared = entry.clear_confirm();
                *confirm_pending_total = confirm_pending_total.saturating_sub(cleared);
                let ring = RingScanState {
                    start_bucket: next_jitter_word() as u16,
                    wrapped: false,
                    cursor: None,
                    saw_any_hint: false,
                };
                return Some((
                    index,
                    Arc::clone(&entry.manifest),
                    ScannerWork::RingPage(ring),
                ));
            }
            if entry.earliest_confirm_due().is_some_and(|at| at <= now) {
                let mut batch = Vec::with_capacity(entry.confirm_order.len().min(max_items));
                while batch.len() < max_items {
                    let Some(&(at, _, _)) = entry.confirm_order.first() else {
                        break;
                    };
                    if at > now {
                        break;
                    }
                    if let Some((_, tree_id, partition)) = entry.confirm_order.pop_first() {
                        entry.confirm_due.remove(&(tree_id, partition));
                        batch.push((tree_id, partition));
                    }
                }
                *confirm_pending_total = confirm_pending_total.saturating_sub(batch.len());
                return Some((
                    index,
                    Arc::clone(&entry.manifest),
                    ScannerWork::ConfirmBatch(batch),
                ));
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
                let next = lock(&maint.control).pick_next_work(now, budget);
                if let Some((index, manifest, work)) = next {
                    run_scanner_work(inner, maint, &mut probes, index, manifest, work, budget)
                        .await;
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

async fn run_scanner_work<B: Backend>(
    inner: &RuntimeInner<B>,
    maint: &FixupMaintenance,
    probes: &mut RemoteProbeTable,
    index: LogicalIndexId,
    manifest: Arc<IndexManifest>,
    work: ScannerWork,
    item_limit: usize,
) {
    if inner.maintenance_cancel.is_cancelled() {
        return;
    }
    let Some(backend) = inner.accepting_backend() else {
        return;
    };

    let (result, mut ring_state) = match work {
        ScannerWork::RingPage(ring) => {
            let limits = ScanLimits {
                item_limit: item_limit.max(1),
                byte_limit: HINT_SCAN_PAGE_BYTES,
            };
            let range = ring.range(&manifest);
            let scanned = async {
                let (mut txn, hints, next_cursor) = reads::open_validated_hint_scan_page(
                    backend.as_ref(),
                    &manifest,
                    &range,
                    ring.cursor.as_ref(),
                    limits,
                )
                .await?;
                let hinted =
                    maintenance_hints::partition_hinted(&mut txn, &manifest, hints).await?;
                Ok::<_, Error>((hinted, next_cursor))
            }
            .await;
            (scanned, Some(ring))
        }
        ScannerWork::ConfirmBatch(candidates) => {
            let confirmed = reads::confirm_hint_batch(backend.as_ref(), &manifest, &candidates)
                .await
                .map(|hinted| (hinted, None));
            (confirmed, None)
        }
    };

    let now = Instant::now();
    match result {
        Ok((mut hinted, next_cursor)) => {
            for &partition in &hinted.corrupt {
                trace::fixup_corruption(index, Some(partition));
            }
            shuffle_hints(&mut hinted.actionable);
            let ring_update = ring_state.take().map(|mut ring| {
                let has_more = ring.advance(next_cursor, !hinted.actionable.is_empty());
                (ring, has_more)
            });

            // Extract local retry ownership and active per-partition merge
            // cooldowns before locking `FixupQueue` so `control` and `queue`
            // locks stay strictly disjoint.
            let (retry_owned, cooled_down) =
                lock(&maint.control).take_scan_control(index, manifest.config(), &hinted, now);

            let mut batch = AdmissionBatch::default();
            let mut delta = 0_isize;
            let mut deferred_entries: Vec<(TreeId, PartitionKey, Instant)> = Vec::new();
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
                            deferred_entries.push((tree_id, partition, until));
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
                                deferred_entries.push((tree_id, partition, now + wait));
                            }
                        }
                    }
                }
                delta = backlog_delta(before, queue.backlog());
            }

            {
                let mut control = lock(&maint.control);
                if let Some((ring, has_more)) = ring_update
                    && let Some(entry) = control.tracked_indexes.get_mut(&index)
                {
                    if has_more {
                        entry.ring_scan = Some(ring);
                    } else {
                        entry.ring_scan = None;
                        if !ring.saw_any_hint {
                            entry.consecutive_error_rescans = 0;
                        }
                    }
                }
                if !deferred_entries.is_empty() {
                    let _ = control.queue_confirm_entries(index, deferred_entries.iter().copied());
                }
                if batch.saturated > 0
                    && let Some(entry) = control.tracked_indexes.get_mut(&index)
                {
                    entry.request_immediate();
                }
            }

            if !deferred_entries.is_empty() {
                maint
                    .scanner_deferred
                    .fetch_add(deferred_entries.len() as u64, Ordering::Relaxed);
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
            if error.kind() == ErrorKind::Corruption {
                trace::fixup_corruption(index, None);
            }
            let saturated = {
                let mut control = lock(&maint.control);
                let closed = control.closed;
                control.tracked_indexes.get_mut(&index).and_then(|entry| {
                    if ring_state.is_some() {
                        entry.ring_scan = None;
                    }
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
            confirm_hints: Vec::new(),
            started_at: Instant::now(),
            made_progress,
            topology_completed: false,
            unknown_outcome: false,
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
            let (idx, _, _) = control.pick_next_work(t, 64).expect("scheduled forever");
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
            let (idx, _, _) = control.pick_next_work(now, 64).expect("due scan");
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

        // Local confirmation wakes once, then coalesces later writes while armed.
        control.armed_deadline = Some(later);
        assert!(control.request_confirm_hints(&m2, &[(tid(1), pk(1))], now));
        control.armed_deadline = control.earliest_future_deadline(now);
        assert!(!control.request_confirm_hints(
            &m2,
            &[(tid(1), pk(2))],
            now + Duration::from_millis(50)
        ));
        let due = now + HINT_CONFIRMATION_DELAY + Duration::from_millis(50);
        let (idx, _, work) = control.pick_next_work(due, 64).expect("confirm batch");
        assert_eq!(idx, m2.logical_index_id());
        assert!(matches!(
            work,
            ScannerWork::ConfirmBatch(batch) if batch == vec![(tid(1), pk(1)), (tid(1), pk(2))]
        ));
        assert_eq!(control.confirm_pending_total, 0);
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
        let (idx, _, _) = control.pick_next_work(sweep_at, 64).expect("idle index 1");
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
        let mut control = ScannerControl::new(5, None);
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
        for p in 1..=5_u64 {
            fail(&mut control, p);
        }
        assert_eq!(control.retry_owned.len(), 5);

        // A later turn of key 1 that does not fail transiently releases it.
        control.apply_worker_outcome(&offer(&m, 1, 1), &outcome(None, true), false, &config, now);
        assert!(!control.retry_owned.contains(&offer(&m, 1, 1).key));

        // A page naming key 2 in flight hands its ownership to that page; one
        // naming key 3 `Ready`, key 4 stale, or key 5 corrupt releases them
        // without it.
        let page = HintedPartitions {
            actionable: vec![
                (tid(1), pk(2), draining(5)),
                (tid(1), pk(3), header(1, 10, PartitionTransition::Ready)),
            ],
            stale: vec![(tid(1), pk(4), None)],
            corrupt: vec![(tid(1), pk(5))],
        };
        let (owned, cooled) = control.take_scan_control(index, m.config(), &page, now);
        assert_eq!(owned, HashSet::from([offer(&m, 1, 2).key]));
        assert!(cooled.is_empty());
        assert!(control.retry_owned.is_empty());

        // The freed capacity admits new transient failures again.
        fail(&mut control, 6);
        assert!(control.retry_owned.contains(&offer(&m, 1, 6).key));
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
            confirm_hints: Vec::new(),
            started_at: t0,
            made_progress: false,
            topology_completed: false,
            unknown_outcome: false,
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
            ..HintedPartitions::default()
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
            ..HintedPartitions::default()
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
        let full = keys::maintenance_hint_range(m.logical_index_id());
        for start_bucket in [0_u16, 1, 12_345, u16::MAX] {
            let mut ring = RingScanState {
                start_bucket,
                wrapped: false,
                cursor: None,
                saw_any_hint: false,
            };
            let r1 = ring.range(&m);
            if start_bucket == 0 {
                assert_eq!((r1.start(), r1.end()), (full.start(), full.end()));
                assert!(!ring.advance(None, false));
            } else {
                assert!(ring.advance(None, false));
                let r2 = ring.range(&m);
                assert_eq!(r2.start(), full.start());
                assert_eq!(r2.end(), r1.start());
                assert_eq!(r1.end(), full.end());
                assert!(!ring.advance(None, false));
            }
        }
    }

    #[test]
    fn confirm_pending_deduplicates_falls_back_on_overflow_and_clears_on_ring_start() {
        let m1 = manifest(1);
        let m2 = manifest(2);
        let now = Instant::now();
        let mut control = ScannerControl::new(16, None);
        control.register_index(Arc::clone(&m1), false, now);
        control.register_index(Arc::clone(&m2), false, now);

        // Fill the global pending cap with index 1; duplicate offers do not overflow.
        let batch: Vec<_> = (1..=MAX_CONFIRM_PENDING as u64)
            .map(|p| (tid(1), pk(p)))
            .collect();
        assert!(control.request_confirm_hints(&m1, &batch, now));
        assert_eq!(control.confirm_pending_total, MAX_CONFIRM_PENDING);
        assert!(matches!(
            control.tracked_indexes[&m1.logical_index_id()].scan_need,
            ScanNeed::None
        ));
        assert!(!control.request_confirm_hints(&m1, &[(tid(1), pk(1))], now));
        assert!(matches!(
            control.tracked_indexes[&m1.logical_index_id()].scan_need,
            ScanNeed::None
        ));

        // One more distinct hint overflows onto a full-ring scan on index 2.
        assert!(control.request_confirm_hints(&m2, &[(tid(1), pk(1))], now));
        assert!(matches!(
            control.tracked_indexes[&m2.logical_index_id()].scan_need,
            ScanNeed::At(_)
        ));
        assert_eq!(control.confirm_pending_total, MAX_CONFIRM_PENDING);

        // Starting a fresh full-ring scan on index 1 subsumes and clears its pending queue.
        control
            .tracked_indexes
            .get_mut(&m1.logical_index_id())
            .unwrap()
            .request_immediate();
        let (idx, _, work) = control.pick_next_work(now, 64).expect("ring scan");
        assert_eq!(idx, m1.logical_index_id());
        assert!(matches!(work, ScannerWork::RingPage(_)));
        assert_eq!(control.confirm_pending_total, 0);
    }

    #[test]
    fn stalled_merges_wake_on_same_tree_completion_and_inflight_race_without_ring_scan() {
        let m = manifest(1);
        let config = RuntimeConfig::default();
        let t0 = Instant::now();
        let mut control = ScannerControl::new(16, None);
        control.register_index(Arc::clone(&m), false, t0);

        let stalled_at = |started_at: Instant| FixupOutcome {
            execution: FixupExecution::Stalled,
            error: None,
            followups: Vec::new(),
            confirm_hints: Vec::new(),
            started_at,
            made_progress: false,
            topology_completed: false,
            unknown_outcome: false,
        };
        let completed = |started_at: Instant| FixupOutcome {
            execution: FixupExecution::Settled,
            error: None,
            followups: Vec::new(),
            confirm_hints: Vec::new(),
            started_at,
            made_progress: true,
            topology_completed: true,
            unknown_outcome: false,
        };

        // Order 1: tree-1 merge stalls before completion -> parked silently.
        let eff =
            control.apply_worker_outcome(&offer(&m, 1, 10), &stalled_at(t0), false, &config, t0);
        assert!(!eff.wake_scanner);
        assert!(control.earliest_future_deadline(t0).is_none());

        // Completion in tree 2 does NOT wake tree 1's stalled merge.
        let t1 = t0 + Duration::from_millis(10);
        let eff =
            control.apply_worker_outcome(&offer(&m, 2, 20), &completed(t0), false, &config, t1);
        assert!(!eff.wake_scanner);
        assert!(control.earliest_future_deadline(t1).is_none());

        // Completion in tree 1 wakes tree 1's stalled merge via local confirmation (no ring scan).
        let t2 = t1 + Duration::from_millis(10);
        let eff =
            control.apply_worker_outcome(&offer(&m, 1, 11), &completed(t1), false, &config, t2);
        assert!(eff.wake_scanner);
        assert!(matches!(
            control.tracked_indexes[&m.logical_index_id()].scan_need,
            ScanNeed::None
        ));
        let (_, _, work) = control
            .pick_next_work(t2 + HINT_CONFIRMATION_DELAY, 64)
            .expect("woken stalled merge");
        assert!(matches!(work, ScannerWork::ConfirmBatch(b) if b == vec![(tid(1), pk(10))]));

        // Order 2: merge started before t2's completion returns Stalled after t2 -> re-checked once.
        let t3 = t2 + Duration::from_millis(5);
        let eff =
            control.apply_worker_outcome(&offer(&m, 1, 12), &stalled_at(t1), false, &config, t3);
        assert!(eff.wake_scanner);
        let (_, _, work) = control
            .pick_next_work(t3 + HINT_CONFIRMATION_DELAY, 64)
            .expect("raced stalled merge");
        assert!(matches!(work, ScannerWork::ConfirmBatch(b) if b == vec![(tid(1), pk(12))]));
    }

    #[test]
    fn per_key_confirm_deadlines_never_spin_under_small_budget_and_isolate_heterogeneous_wakeups() {
        let m = manifest(1);
        let index = m.logical_index_id();
        let t0 = Instant::now();
        let mut control = ScannerControl::new(16, None);
        control.register_index(Arc::clone(&m), false, t0);

        // Two keys due now, budget = 1: popping and re-deferring each to `t0 + 200ms`
        // must stop once both move into the future instead of spinning on `confirm_due <= now`.
        let wake = t0 + Duration::from_millis(200);
        control.queue_confirm_entries(index, [(tid(1), pk(1), t0), (tid(1), pk(2), t0)]);
        for expected in [pk(1), pk(2)] {
            let (_, _, work) = control.pick_next_work(t0, 1).expect("due key");
            assert!(matches!(work, ScannerWork::ConfirmBatch(b) if b == vec![(tid(1), expected)]));
            control.queue_confirm_entries(index, [(tid(1), expected, wake)]);
        }
        assert!(
            !control.tracked_indexes[&index].is_due(t0),
            "re-deferred keys must not stay due at t0"
        );
        assert!(control.pick_next_work(t0, 1).is_none());
        assert_eq!(control.earliest_future_deadline(t0), Some(wake));

        // Heterogeneous deadlines: a 30s cooldown key stays asleep when a 1s
        // foreground write confirms at t0 + 1s.
        let far = t0 + Duration::from_secs(30);
        control.queue_confirm_entries(index, [(tid(1), pk(3), far)]);
        control.request_confirm_hints(&m, &[(tid(1), pk(4))], t0);
        let t1 = t0 + HINT_CONFIRMATION_DELAY;
        let (_, _, work) = control.pick_next_work(t1, 64).expect("due keys at t1");
        assert!(matches!(
            work,
            ScannerWork::ConfirmBatch(b) if b == vec![(tid(1), pk(1)), (tid(1), pk(2)), (tid(1), pk(4))]
        ));
        assert!(!control.tracked_indexes[&index].is_due(t1));
        assert_eq!(control.earliest_future_deadline(t1), Some(far));
    }
}
