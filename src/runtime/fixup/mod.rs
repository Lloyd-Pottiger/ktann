//! Bounded, deduplicating process-local Structure Maintenance scheduling.
//!
//! Maintenance scheduling is split into three single-responsibility components
//! (allocated only when `maintenance_workers > 0`):
//!
//! - [`FixupQueue`] (this module): a bounded, deduplicating FIFO queue holding
//!   at most one admission slot per `(LogicalIndexId, TreeId, PartitionKey)`
//!   across pending and running work, with zero timers, hint scans, or
//!   remote-progress tracking.
//! - [`worker`]: `W` stateless worker tasks that pop from `FixupQueue`, drive
//!   [`crate::maintenance::fixup`] for a bounded number of steps per turn, and
//!   forward rare recovery signals to [`scanner::ScannerControl`].
//! - [`scanner`]: one dedicated single-owner `HintScanner` task that owns
//!   wraparound `MaintenanceHint` ring scans, confirmation/backoff/periodic
//!   timers, and private clock-free remote-progress observations.
//!
//! Lock ordering: `queue` and `control` mutexes are strictly disjoint and never
//! held simultaneously. The split and merge state machines live in
//! [`crate::maintenance`].

mod scanner;
mod worker;

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tokio::sync::Notify;

use crate::api::{LogicalIndexId, PartitionKey, TreeId};
use crate::observe::labels::{FixupAdmission, FixupExecution};
use crate::observe::metrics;
use crate::storage::backend::Backend;
use crate::storage::values::IndexManifest;

use self::scanner::ScannerControl;
use super::RuntimeInner;

/// One unit of demand-driven Structure Maintenance: one partition of one tree
/// of one Logical Index.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct FixupKey {
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
}

/// One admitted Fixup carrying its offering handle's Manifest identity.
struct FixupOffer {
    key: FixupKey,
    manifest: Arc<IndexManifest>,
}

/// Cumulative, privacy-safe observations of process-local Fixup scheduling.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct FixupStats {
    enqueued: u64,
    duplicate: u64,
    saturated: u64,
    settled: u64,
    stalled: u64,
    contended: u64,
    yielded: u64,
    retired: u64,
    deferred: u64,
}

impl FixupStats {
    fn record(&mut self, execution: FixupExecution) {
        let counter = match execution {
            FixupExecution::Settled => &mut self.settled,
            FixupExecution::Stalled => &mut self.stalled,
            FixupExecution::Contended => &mut self.contended,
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

/// Computes the signed additive delta for `ktann.fixup.backlog`.
fn backlog_delta(before: usize, after: usize) -> isize {
    isize::try_from(after)
        .unwrap_or(isize::MAX)
        .saturating_sub(isize::try_from(before).unwrap_or(isize::MAX))
}

/// The outcome of [`FixupQueue::admit_hinted`].
enum HintAdmission {
    /// The partition was offered, coalesced, or dropped.
    Admission(FixupAdmission),
    /// A remote-progress probe deferred the partition for this long.
    Deferred(Duration),
}

/// Bounded, deduplicating FIFO queue for process-local Fixups.
///
/// `admitted` holds every key with a slot (pending or running) so offers during
/// execution coalesce instead of queueing behind the running worker. An offer
/// that coalesces into a *running* key is not dropped: the running turn may
/// have read its snapshot before the offering commit and settle on stale
/// state, so the key is marked in `rerun` and requeued when that turn ends
/// settled (see [`FixupQueue::requeue_after`]).
struct FixupQueue {
    pending: VecDeque<FixupOffer>,
    admitted: HashSet<FixupKey>,
    /// Admitted keys a worker is executing; disjoint from `pending`.
    running: HashSet<FixupKey>,
    /// Running keys offered again during their turn (a subset of `running`).
    rerun: HashSet<FixupKey>,
    capacity: usize,
    stats: FixupStats,
    closed: bool,
    /// Set by `HintScanner` when due scans pause on a full queue; cleared and
    /// reported by [`Self::finish`] once capacity reopens.
    scanner_waiting_for_slot: bool,
}

impl FixupQueue {
    fn new(capacity: usize) -> Self {
        debug_assert!(capacity > 0, "the Runtime configuration validates it");
        Self {
            pending: VecDeque::new(),
            admitted: HashSet::new(),
            running: HashSet::new(),
            rerun: HashSet::new(),
            capacity,
            stats: FixupStats::default(),
            closed: false,
            scanner_waiting_for_slot: false,
        }
    }

    fn backlog(&self) -> usize {
        self.admitted.len()
    }

    fn offer(&mut self, key: FixupKey, manifest: &Arc<IndexManifest>) -> FixupAdmission {
        debug_assert!(!self.closed);
        if let Some(refused) = self.refuse(&key) {
            return refused;
        }
        self.admitted.insert(key);
        self.pending.push_back(FixupOffer {
            key,
            manifest: Arc::clone(manifest),
        });
        self.stats.enqueued = self.stats.enqueued.saturating_add(1);
        FixupAdmission::Enqueued
    }

    /// Returns why `key` cannot take a new slot, counting the refusal: an
    /// already admitted key coalesces as a duplicate (marking a running key
    /// for [rerun](Self::requeue_after)), and a full queue drops the offer.
    /// Every admission path — direct offers and `HintScanner` pages — goes
    /// through here, so a running key is never silently dropped.
    fn refuse(&mut self, key: &FixupKey) -> Option<FixupAdmission> {
        if self.admitted.contains(key) {
            if self.running.contains(key) {
                self.rerun.insert(*key);
            }
            self.stats.duplicate = self.stats.duplicate.saturating_add(1);
            return Some(FixupAdmission::Duplicate);
        }
        if self.backlog() >= self.capacity {
            self.stats.saturated = self.stats.saturated.saturating_add(1);
            return Some(FixupAdmission::Saturated);
        }
        None
    }

    /// Admits one actionable partition found by a `HintScanner` page: refused
    /// like a direct [offer](Self::offer), otherwise deferred when `probe`
    /// returns a remote-progress wait, otherwise offered.
    fn admit_hinted(
        &mut self,
        key: FixupKey,
        manifest: &Arc<IndexManifest>,
        probe: impl FnOnce() -> Option<Duration>,
    ) -> HintAdmission {
        if let Some(refused) = self.refuse(&key) {
            return HintAdmission::Admission(refused);
        }
        match probe() {
            Some(wait) => HintAdmission::Deferred(wait),
            None => HintAdmission::Admission(self.offer(key, manifest)),
        }
    }

    fn offer_batch<I>(&mut self, manifest: &Arc<IndexManifest>, partitions: I) -> AdmissionBatch
    where
        I: IntoIterator<Item = (TreeId, PartitionKey)>,
    {
        if self.closed {
            return AdmissionBatch::default();
        }
        let index = manifest.logical_index_id();
        let mut batch = AdmissionBatch::default();
        for (tree_id, partition) in partitions {
            let key = FixupKey {
                index,
                tree_id,
                partition,
            };
            batch.record(self.offer(key, manifest));
        }
        batch
    }

    fn pop(&mut self) -> Option<FixupOffer> {
        let offer = (!self.closed).then(|| self.pending.pop_front()).flatten()?;
        self.running.insert(offer.key);
        Some(offer)
    }

    /// Returns whether the running `key`'s turn, ending with `execution`
    /// (`None` when the turn was aborted), goes back in line through
    /// [`Self::yield_back`]: a yielded turn always does, and a settled or
    /// stalled turn does when the key was offered again while it ran (its
    /// snapshot may predate that offer). Any offer of the running key sets that
    /// mark, including admissions from scans run for commits, deferral wakeups,
    /// error backoff, or saturation; a stalled key reruns once per such offer
    /// and otherwise stays parked, out of the queue with its hint still marked,
    /// until a scan re-admits it. A retired turn
    /// never does, so jittered error backoff governs its retry;
    /// [`Self::finish`] then clears its rerun mark.
    fn requeue_after(&mut self, key: &FixupKey, execution: Option<FixupExecution>) -> bool {
        match execution {
            Some(FixupExecution::Yielded) => true,
            Some(FixupExecution::Settled | FixupExecution::Stalled) => self.rerun.remove(key),
            Some(FixupExecution::Contended | FixupExecution::Retired) | None => false,
        }
    }

    fn finish(&mut self, key: &FixupKey) -> bool {
        self.admitted.remove(key);
        self.running.remove(key);
        self.rerun.remove(key);
        if self.scanner_waiting_for_slot && !self.closed && self.backlog() < self.capacity {
            self.scanner_waiting_for_slot = false;
            return true;
        }
        false
    }

    fn yield_back(&mut self, offer: &FixupOffer) {
        debug_assert!(self.admitted.contains(&offer.key));
        self.running.remove(&offer.key);
        self.rerun.remove(&offer.key);
        self.pending.push_back(FixupOffer {
            key: offer.key,
            manifest: Arc::clone(&offer.manifest),
        });
    }

    /// Returns a bounded scan-page item limit (`<= max_items`), or `0` when
    /// closed or full (arming a slot-freed wakeup for `HintScanner`).
    fn take_scan_budget(&mut self, max_items: usize) -> usize {
        if self.closed {
            return 0;
        }
        let free = self.capacity.saturating_sub(self.backlog());
        self.scanner_waiting_for_slot = free == 0;
        free.min(max_items)
    }

    fn drain_pending(&mut self) -> usize {
        let mut removed = 0_usize;
        while let Some(offer) = self.pending.pop_front() {
            removed += usize::from(self.admitted.remove(&offer.key));
        }
        removed
    }

    fn close_for_shutdown(&mut self) -> usize {
        self.closed = true;
        self.scanner_waiting_for_slot = false;
        self.drain_pending()
    }
}

/// Process-local Structure Maintenance handles owned by [`RuntimeInner`] when
/// `maintenance_workers > 0`.
pub(crate) struct FixupMaintenance {
    queue: Mutex<FixupQueue>,
    work_available: Notify,
    control: Mutex<ScannerControl>,
    scanner_notify: Notify,
    /// Count of externally rediscovered `DrainingSplit` partitions deferred by
    /// `HintScanner`'s clock-free progress probe or merge cooldowns.
    scanner_deferred: AtomicU64,
}

impl FixupMaintenance {
    pub(crate) fn new(capacity: usize, background_hint_sweep: Option<Duration>) -> Self {
        Self {
            queue: Mutex::new(FixupQueue::new(capacity)),
            work_available: Notify::new(),
            control: Mutex::new(ScannerControl::new(capacity, background_hint_sweep)),
            scanner_notify: Notify::new(),
            scanner_deferred: AtomicU64::new(0),
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Owns one maintenance task's lifecycle activity from spawn until exit.
struct WorkerGuard<B: Backend> {
    inner: Arc<RuntimeInner<B>>,
}

impl<B: Backend> Drop for WorkerGuard<B> {
    fn drop(&mut self) {
        self.inner.finish_activity();
    }
}

impl<B: Backend> RuntimeInner<B> {
    /// Registers an Active Logical Index for bounded persistent-hint recovery.
    ///
    /// Pass `scan_now = false` for freshly created empty indexes and freshly
    /// published Bulk Build indexes (which hold zero hints), and `scan_now =
    /// true` for `open_index` and idempotent create reopens.
    pub(crate) fn register_index_for_maintenance(
        &self,
        manifest: &Arc<IndexManifest>,
        scan_now: bool,
    ) {
        let Some(maint) = &self.fixups else {
            return;
        };
        if self.is_accepting()
            && lock(&maint.control).register_index(Arc::clone(manifest), scan_now, Instant::now())
        {
            maint.scanner_notify.notify_one();
        }
    }

    /// Unregisters a dropped Logical Index from persistent hint recovery and
    /// evicts its pooled Partition Key, root-hint, and leaf-center caches.
    pub(crate) fn unregister_index_for_maintenance(&self, index: LogicalIndexId) {
        if let Some(maint) = &self.fixups {
            lock(&maint.control).unregister_index(index);
        }
        self.evict_index_caches(index);
    }

    fn evict_index_caches(&self, index: LogicalIndexId) {
        self.key_pool.evict_index(index);
        self.partition_cache.evict_index(index);
    }

    /// Offers one batch of discovered partitions to the bounded Fixup queue.
    pub(crate) fn offer_fixups<I>(&self, manifest: &Arc<IndexManifest>, partitions: I)
    where
        I: IntoIterator<Item = (TreeId, PartitionKey)>,
    {
        let Some(maint) = &self.fixups else {
            return;
        };
        if !self.is_accepting() {
            return;
        }
        let (batch, delta) = {
            let mut queue = lock(&maint.queue);
            let before = queue.backlog();
            let batch = queue.offer_batch(manifest, partitions);
            (batch, backlog_delta(before, queue.backlog()))
        };
        batch.report();
        if batch.enqueued > 0 {
            metrics::fixup_backlog_delta(delta);
            self.wake_workers(batch.enqueued);
        }
        if batch.saturated > 0 && lock(&maint.control).record_saturated(manifest) {
            maint.scanner_notify.notify_one();
        }
    }

    /// Queues locally marked `(TreeId, PartitionKey)` leaves for coalesced
    /// point-read confirmation without triggering a full hint-ring scan
    /// (falling back to a ring scan only if the bounded pending set overflows).
    pub(crate) fn request_confirm_hints(
        &self,
        manifest: &Arc<IndexManifest>,
        hints: &[(TreeId, PartitionKey)],
    ) {
        let Some(maint) = &self.fixups else {
            return;
        };
        if !hints.is_empty()
            && self.is_accepting()
            && lock(&maint.control).request_confirm_hints(manifest, hints, Instant::now())
        {
            maint.scanner_notify.notify_one();
        }
    }

    /// Schedules a coalesced full-ring confirmation scan when the exact marked
    /// leaves are unknown (for example after `CommitOutcomeUnknown`).
    pub(crate) fn request_full_hint_confirmation(&self, manifest: &Arc<IndexManifest>) {
        let Some(maint) = &self.fixups else {
            return;
        };
        if self.is_accepting()
            && lock(&maint.control).request_ring_confirmation(manifest, Instant::now())
        {
            maint.scanner_notify.notify_one();
        }
    }

    /// Returns cumulative Fixup queue and scanner statistics.
    pub(crate) fn fixup_stats(&self) -> FixupStats {
        self.fixups
            .as_ref()
            .map_or_else(FixupStats::default, |maint| {
                let mut stats = lock(&maint.queue).stats;
                stats.deferred = maint.scanner_deferred.load(Ordering::Relaxed);
                stats
            })
    }

    /// Starts the dedicated `HintScanner` task and configured maintenance
    /// workers, counted in Runtime activity until exit.
    pub(crate) fn start_maintenance(self: &Arc<Self>) {
        if self.fixups.is_none() {
            return;
        }
        self.begin_worker_activity();
        let scanner_guard = WorkerGuard {
            inner: Arc::clone(self),
        };
        drop(
            self.executor
                .spawn(scanner::run_hint_scanner(scanner_guard)),
        );

        for _ in 0..self.config().maintenance_workers() {
            self.begin_worker_activity();
            let guard = WorkerGuard {
                inner: Arc::clone(self),
            };
            drop(self.executor.spawn(worker::run_worker(guard)));
        }
    }

    /// Stops Fixup admission and cancels queued work that has not begun.
    pub(crate) fn stop_maintenance(&self) {
        self.maintenance_cancel.cancel();
        if let Some(maint) = &self.fixups {
            let drained = lock(&maint.queue).close_for_shutdown();
            lock(&maint.control).close_for_shutdown();
            if drained > 0 {
                metrics::fixup_backlog_delta(backlog_delta(drained, 0));
            }
        }
        self.key_pool.clear();
    }

    fn wake_workers(&self, count: u64) {
        let Some(maint) = &self.fixups else {
            return;
        };
        let max_wakes = u64::try_from(self.config().maintenance_workers()).unwrap_or(u64::MAX);
        for _ in 0..count.min(max_wakes) {
            maint.work_available.notify_one();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{IndexConfig, Metric, RuntimeConfig};
    use crate::runtime::Runtime;
    use crate::storage::test_support::{
        FailingBackend, FailingTxn, MockReadTxn, pk, test_manifest, tid,
    };

    fn manifest(index_id: u64) -> Arc<IndexManifest> {
        Arc::new(test_manifest(
            index_id,
            IndexConfig::new(1, Metric::L2).expect("valid config"),
            [0_u8; 32],
        ))
    }

    fn key(manifest: &Arc<IndexManifest>, tree: u64, partition: u64) -> FixupKey {
        FixupKey {
            index: manifest.logical_index_id(),
            tree_id: tid(tree),
            partition: pk(partition),
        }
    }

    #[test]
    fn duplicate_offers_coalesce_while_pending() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(4);
        assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Enqueued);
        assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Duplicate);
        assert_eq!(queue.offer(key(&m, 1, 2), &m), FixupAdmission::Enqueued);
        assert_eq!(queue.offer(key(&m, 2, 1), &m), FixupAdmission::Enqueued);
        assert_eq!(
            (
                queue.pending.len(),
                queue.stats.enqueued,
                queue.stats.duplicate
            ),
            (3, 3, 1)
        );
    }

    #[test]
    fn an_offer_during_a_running_turn_requeues_the_key() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(4);
        assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Enqueued);
        // A duplicate of a pending key only coalesces.
        assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Duplicate);
        assert!(queue.rerun.is_empty());

        // A duplicate of a running key coalesces without a second slot but
        // requeues the key when the turn ends: the turn's snapshot may predate
        // the offering commit.
        let running = queue.pop().expect("pending");
        assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Duplicate);
        assert_eq!((queue.backlog(), queue.pending.len()), (1, 0));
        assert!(queue.requeue_after(&running.key, Some(FixupExecution::Settled)));
        queue.yield_back(&running);
        let again = queue.pop().expect("requeued");
        assert_eq!(again.key, running.key);

        // A turn with no new offer releases the slot.
        assert!(!queue.requeue_after(&again.key, Some(FixupExecution::Settled)));
        assert!(!queue.finish(&again.key));
        assert!(queue.admitted.is_empty() && queue.running.is_empty() && queue.rerun.is_empty());
    }

    #[test]
    fn a_rerun_mark_requeues_settled_stalled_or_yielded_turns() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(4);
        // A stalled turn whose key was offered again while it ran goes back in
        // line like a settled one; unmarked, it stays parked.
        for marked in [true, false] {
            assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Enqueued);
            let running = queue.pop().expect("pending");
            if marked {
                assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Duplicate);
            }
            assert_eq!(
                queue.requeue_after(&running.key, Some(FixupExecution::Stalled)),
                marked
            );
            queue.finish(&running.key);
        }

        // Retired turns (including transient errors) and aborted turns leave
        // their retry to `HintScanner` backoff: the mark is consumed by
        // `finish`, which releases the slot.
        for execution in [Some(FixupExecution::Retired), None] {
            assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Enqueued);
            let running = queue.pop().expect("pending");
            assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Duplicate);
            assert!(!queue.requeue_after(&running.key, execution));
            queue.finish(&running.key);
            assert!(
                queue.admitted.is_empty() && queue.running.is_empty() && queue.rerun.is_empty()
            );
        }

        // A yielded turn goes back in line whether or not it was marked.
        assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Enqueued);
        let running = queue.pop().expect("pending");
        assert!(queue.requeue_after(&running.key, Some(FixupExecution::Yielded)));
        queue.yield_back(&running);
        assert_eq!((queue.pending.len(), queue.running.len()), (1, 0));
    }

    #[test]
    fn hint_scanner_admissions_mark_running_keys_for_rerun() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(4);
        let admitted = |admission| matches!(admission, HintAdmission::Admission(a) if a == FixupAdmission::Enqueued);
        let no_probe = || -> Option<Duration> { panic!("refused keys are never probed") };

        // A deferring probe takes no slot; a clear probe admits.
        assert!(matches!(
            queue.admit_hinted(key(&m, 1, 1), &m, || Some(Duration::from_secs(1))),
            HintAdmission::Deferred(_)
        ));
        assert_eq!(queue.backlog(), 0);
        assert!(admitted(queue.admit_hinted(key(&m, 1, 1), &m, || None)));

        // A pending key coalesces without a rerun mark.
        assert!(matches!(
            queue.admit_hinted(key(&m, 1, 1), &m, no_probe),
            HintAdmission::Admission(FixupAdmission::Duplicate)
        ));
        assert!(queue.rerun.is_empty());

        // A running key found by a scan page is requeued after its turn,
        // exactly as a direct offer would be.
        let running = queue.pop().expect("pending");
        assert!(matches!(
            queue.admit_hinted(key(&m, 1, 1), &m, no_probe),
            HintAdmission::Admission(FixupAdmission::Duplicate)
        ));
        assert!(queue.requeue_after(&running.key, Some(FixupExecution::Settled)));
        assert_eq!(queue.stats.duplicate, 2);
    }

    #[test]
    fn saturation_drops_offers_and_wakes_paused_scanner_on_finish() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(2);
        assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Enqueued);
        assert_eq!(queue.offer(key(&m, 1, 2), &m), FixupAdmission::Enqueued);
        assert_eq!(queue.offer(key(&m, 1, 3), &m), FixupAdmission::Saturated);
        assert_eq!(queue.take_scan_budget(64), 0);

        let first = queue.pop().expect("first pending");
        assert_eq!(queue.backlog(), 2);
        assert_eq!(queue.offer(key(&m, 1, 3), &m), FixupAdmission::Saturated);
        assert_eq!(queue.offer(key(&m, 1, 1), &m), FixupAdmission::Duplicate);

        assert!(queue.finish(&first.key));
        assert_eq!(queue.take_scan_budget(64), 1);
        assert_eq!(queue.offer(key(&m, 1, 3), &m), FixupAdmission::Enqueued);
        let second = queue.pop().expect("second");
        let third = queue.pop().expect("third");
        assert_eq!(
            (second.key.partition.get(), third.key.partition.get()),
            (2, 3)
        );
        assert!(!queue.finish(&second.key) && !queue.finish(&third.key));
        assert!(queue.admitted.is_empty());
    }

    #[test]
    fn pop_is_fifo_and_drain_keeps_running() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(4);
        for p in 1..=3_u64 {
            assert_eq!(queue.offer(key(&m, 1, p), &m), FixupAdmission::Enqueued);
        }
        let first = queue.pop().expect("first");
        assert_eq!(first.key.partition.get(), 1);
        assert_eq!(queue.drain_pending(), 2);
        assert_eq!((queue.pending.len(), queue.backlog()), (0, 1));
        assert!(queue.pop().is_none());
        assert!(!queue.finish(&first.key));
        assert_eq!(queue.backlog(), 0);
    }

    #[test]
    fn close_for_shutdown_blocks_subsequent_offers() {
        let m = manifest(1);
        let mut queue = FixupQueue::new(4);
        assert_eq!(queue.offer_batch(&m, [(tid(1), pk(1))]).enqueued, 1);
        assert_eq!(queue.close_for_shutdown(), 1);
        assert_eq!(queue.take_scan_budget(64), 0);
        let batch = queue.offer_batch(&m, [(tid(1), pk(2))]);
        assert_eq!(
            (batch.enqueued, batch.duplicate, batch.saturated),
            (0, 0, 0)
        );
    }

    #[test]
    fn backlog_delta_converges_regardless_of_publish_order() {
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        ::metrics::with_local_recorder(&recorder, || {
            metrics::fixup_backlog_delta(-1);
            metrics::fixup_backlog_delta(2);
            metrics::fixup_backlog_delta(-1);
        });
        let backlog = snapshotter
            .snapshot()
            .into_vec()
            .into_iter()
            .find_map(|(k, _, _, v)| {
                (k.key().name() == metrics::names::FIXUP_BACKLOG).then_some(v)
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

    async fn eventually(mut condition: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !condition() {
            assert!(Instant::now() < deadline, "condition not met within bound");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn workers_execute_and_retire_without_leaking_slots() {
        let runtime = failing_runtime(2, 4);
        let m = manifest(1);
        runtime.handle.inner.offer_fixups(&m, [(tid(1), pk(1))]);
        let maint = runtime.handle.inner.fixups.as_ref().expect("enabled");
        eventually(|| lock(&maint.queue).backlog() == 0).await;
        let stats = runtime.handle.inner.fixup_stats();
        assert_eq!((stats.enqueued, stats.retired, stats.settled), (1, 1, 0));
        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn saturated_queue_drops_and_later_offers_admit() {
        let runtime = failing_runtime(1, 1);
        let m = manifest(1);
        let second = (tid(1), pk(2));
        let maint = runtime.handle.inner.fixups.as_ref().expect("enabled");
        runtime
            .handle
            .inner
            .offer_fixups(&m, [(tid(1), pk(1)), second]);
        eventually(|| lock(&maint.queue).backlog() == 0).await;
        let stats = runtime.handle.inner.fixup_stats();
        assert_eq!(
            (stats.enqueued, stats.saturated, stats.duplicate),
            (1, 1, 0)
        );
        runtime.handle.inner.offer_fixups(&m, [second]);
        eventually(|| {
            let q = lock(&maint.queue);
            q.backlog() == 0 && q.stats.retired == 2
        })
        .await;
        runtime.shutdown().await.expect("shutdown");
    }

    /// A backend whose snapshots hold only `manifest(1)`'s Active Manifest (so
    /// every Fixup turn settles on a missing partition) and whose writes fail,
    /// with transactions opened only once its gate opens so a test can hold a
    /// Fixup turn in flight.
    #[derive(Clone)]
    struct GatedBackend {
        gate: Arc<tokio::sync::Semaphore>,
        manifest: Arc<IndexManifest>,
    }

    impl GatedBackend {
        fn closed() -> Self {
            Self {
                gate: Arc::new(tokio::sync::Semaphore::new(0)),
                manifest: manifest(1),
            }
        }

        fn open(&self) {
            self.gate
                .add_permits(tokio::sync::Semaphore::MAX_PERMITS / 2);
        }

        async fn pass(&self) {
            drop(self.gate.acquire().await);
        }
    }

    impl Backend for GatedBackend {
        type ReadTxn<'backend> = MockReadTxn;
        type WriteTxn<'backend> = FailingTxn;
        type BulkRun = crate::storage::backend::NoBulkRun;
        type BulkRunWriter<'backend> = crate::storage::backend::NoBulkRun;

        fn hard_limits(&self) -> crate::storage::backend::HardLimits {
            FailingBackend.hard_limits()
        }

        fn admission_budget(&self) -> crate::storage::backend::AdmissionBudget {
            FailingBackend.admission_budget()
        }

        async fn sync_commits(&self) -> crate::api::Result<()> {
            Ok(())
        }

        fn begin_bulk_run(&self) -> crate::api::Result<Option<Self::BulkRunWriter<'_>>> {
            Ok(None)
        }

        async fn begin_read(&self) -> crate::api::Result<MockReadTxn> {
            self.pass().await;
            Ok(MockReadTxn::new([(
                self.manifest.manifest_key().to_vec(),
                self.manifest.expected_active_manifest_bytes().to_vec(),
            )]))
        }

        async fn begin_write(&self) -> crate::api::Result<FailingTxn> {
            self.pass().await;
            Ok(FailingTxn)
        }
    }

    fn gated_runtime() -> (Runtime<GatedBackend>, GatedBackend) {
        let backend = GatedBackend::closed();
        let config = RuntimeConfig::default()
            .with_maintenance(1, 4)
            .and_then(|c| c.with_background_hint_sweep(None))
            .expect("valid maintenance config");
        (
            Runtime::new(backend.clone(), config).expect("runtime"),
            backend,
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_key_offered_during_its_turn_runs_again() {
        let (runtime, backend) = gated_runtime();
        let m = manifest(1);
        let target = key(&m, 1, 1);
        let maint = runtime.handle.inner.fixups.as_ref().expect("enabled");
        runtime.handle.inner.offer_fixups(&m, [(tid(1), pk(1))]);
        eventually(|| lock(&maint.queue).running.contains(&target)).await;

        // The turn is blocked before reading anything; a new offer coalesces
        // into it but must not be lost.
        runtime.handle.inner.offer_fixups(&m, [(tid(1), pk(1))]);
        assert!(lock(&maint.queue).rerun.contains(&target));
        backend.open();
        eventually(|| {
            let q = lock(&maint.queue);
            q.backlog() == 0 && q.stats.settled == 2
        })
        .await;
        let stats = runtime.handle.inner.fixup_stats();
        assert_eq!(
            (
                stats.enqueued,
                stats.duplicate,
                stats.settled,
                stats.retired
            ),
            (1, 1, 2, 0)
        );
        {
            let q = lock(&maint.queue);
            assert!(q.running.is_empty() && q.rerun.is_empty());
        }
        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_releases_a_running_key_marked_for_rerun() {
        let (runtime, backend) = gated_runtime();
        let m = manifest(1);
        let target = key(&m, 1, 1);
        let maint = runtime.handle.inner.fixups.as_ref().expect("enabled");
        runtime.handle.inner.offer_fixups(&m, [(tid(1), pk(1))]);
        eventually(|| lock(&maint.queue).running.contains(&target)).await;
        runtime.handle.inner.offer_fixups(&m, [(tid(1), pk(1))]);
        assert!(lock(&maint.queue).rerun.contains(&target));

        let (shutdown, ()) = tokio::join!(runtime.shutdown(), async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            backend.open();
        });
        shutdown.expect("shutdown");
        let q = lock(&maint.queue);
        assert!(q.closed);
        assert_eq!(q.backlog(), 0);
        assert!(q.pending.is_empty() && q.running.is_empty() && q.rerun.is_empty());
        assert!(
            q.stats.retired + q.stats.settled <= 1,
            "a closed queue never reruns the key"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_cancels_pending_and_stops_workers() {
        let runtime = failing_runtime(1, 8);
        let m = manifest(1);
        for p in 1..=8_u64 {
            runtime.handle.inner.offer_fixups(&m, [(tid(1), pk(p))]);
        }
        runtime.shutdown().await.expect("shutdown");
        let maint = runtime.handle.inner.fixups.as_ref().expect("enabled");
        {
            let q = lock(&maint.queue);
            assert_eq!(q.backlog(), 0);
            assert!(q.closed);
        }
        let retired = runtime.handle.inner.fixup_stats().retired;
        runtime.handle.inner.offer_fixups(&m, [(tid(1), pk(9))]);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(runtime.handle.inner.fixup_stats().retired, retired);
        assert_eq!(lock(&maint.queue).backlog(), 0);
    }
}
