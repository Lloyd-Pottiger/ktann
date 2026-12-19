//! Adapter-owned read-set conflict validation and async leader-follower group commit.
//!
//! The backend contract establishes conflicts only through protected keys and
//! protected ranges: a write transaction aborts exactly when another commit
//! wrote, ran a sorted put/SST run, or cleared a key overlapping one of its
//! protected keys or protected ranges after its snapshot, and writes never
//! conflict with each other.
//!
//! One [`ConflictTracker`] coordinates snapshot registration and commit
//! publication for one adapter instance without holding its mutex across disk
//! I/O or `.await` points. It numbers published groups with a private revision:
//!
//! - [`ConflictTracker::begin`] records the current published revision and
//!   registers the writer under the short in-memory lock, then opens the
//!   native RocksDB snapshot outside the lock. Because a group bumps the
//!   revision only after its `write_opt` returns, every commit at or below the
//!   recorded revision is already visible in the snapshot; later commits may
//!   only trigger conservative conflicts, never missed ones.
//! - [`ConflictTracker::commit`] fast-aborts already-conflicting commits and
//!   completes empty-write commits immediately without waiting on an in-flight
//!   sync. Non-empty commits join an async leader-follower commit queue: while
//!   one leader acquires a single blocking permit and executes one
//!   `write_opt` outside the lock (synced unless every commit in the group
//!   writes only sorted put runs), arriving commits await a `oneshot` without
//!   consuming blocking permits or worker threads. The next leader validates
//!   queued commits in order against both committed history and earlier
//!   accepted commits in the same group (covering both point writes and range
//!   clears), claims each admitted commit's [`StartGate`], and publishes one
//!   merged native batch in exact validation order so RocksDB apply order
//!   always equals conflict-validation order.
//!
//! Range evidence covers both cleared ranges and sorted put runs, whose
//! individual keys are not retained: a protected key inside any such range
//! conflicts. Bulk Build emission thus costs two history entries per commit
//! instead of one per key.
//!
//! Conflict history is retained only while a live writer could still conflict
//! with it and is bounded; a writer older than the retained history aborts
//! rather than commit without complete evidence.

use std::collections::{BTreeSet, HashSet, VecDeque};
use std::future::Future;
use std::sync::{Mutex, MutexGuard};

use bytes::Bytes;
use ktann::api::{Error, ErrorKind, Result};
use ktann::storage::backend::{
    CommitStart, ConflictHistory, ranges_cover_any, ranges_overlap_any, sorted_ranges_contain,
};
use ktann::storage::keys::KeyRange;
use tokio::sync::oneshot;

use crate::backend::CommitOwnership;

/// Soft byte ceiling for one merged group-commit batch.
///
/// The leader always admits at least one commit even when a single transaction
/// approaches the adapter's 9 MiB admission budget.
const MAX_GROUP_COMMIT_BYTES: usize = 16 << 20;

/// Pre-publication cancellation gate invoked under the tracker lock right
/// before a validated commit enters a native write batch.
pub(crate) enum StartGate {
    /// Production commit gate linearizing dropped commit futures and Runtime
    /// cancellation against native publication.
    Commit {
        start: CommitStart,
        ownership: CommitOwnership,
    },
    /// Unit-test gate for deterministic cancellation tests.
    #[cfg(test)]
    Custom(Box<dyn FnOnce() -> Result<()> + Send>),
}

impl StartGate {
    fn is_cancelled(&self) -> bool {
        match self {
            Self::Commit { ownership, .. } => ownership.is_cancelled(),
            #[cfg(test)]
            Self::Custom(_) => false,
        }
    }

    fn begin(self) -> Result<()> {
        match self {
            Self::Commit { start, ownership } => {
                if !ownership.try_start() {
                    return Err(Error::new(ErrorKind::Cancelled));
                }
                start.begin()
            }
            #[cfg(test)]
            Self::Custom(gate) => gate(),
        }
    }
}

/// Controls whether a commit payload may be merged into a multi-commit group.
///
/// Ordinary `WriteBatch` commits share a group commit; out-of-band SST
/// ingestion commits execute solo so they never mix with a `WriteBatch`.
pub(crate) trait CommitGroupPolicy {
    fn is_solo(&self) -> bool {
        false
    }
}

#[cfg(test)]
impl CommitGroupPolicy for () {}

/// One validated group of commit payloads in exact conflict-validation order.
pub(crate) struct CommitBatch<P> {
    pub(crate) payloads: Vec<P>,
    pub(crate) total_bytes: usize,
}

/// Signal delivered to a queued commit waiter.
enum WaiterWake {
    /// A leader already validated and published (or rejected) this commit.
    Done(Result<()>),
    /// The previous leader finished; this waiter now leads the next group.
    BecomeLeader,
}

/// Coordinates write snapshot registration, conflict validation, and async group commit.
pub(crate) struct ConflictTracker<P> {
    state: Mutex<TrackerState<P>>,
}

impl<P> Default for ConflictTracker<P> {
    fn default() -> Self {
        Self {
            state: Mutex::new(TrackerState::default()),
        }
    }
}

/// One non-empty commit waiting to be validated and published by a group leader.
struct PendingCommit<P> {
    id: u64,
    revision: u64,
    protected: BTreeSet<Bytes>,
    protected_ranges: Vec<KeyRange>,
    written: Vec<Bytes>,
    /// Cleared ranges and sorted put runs, both conflicting with protected keys inside.
    ranges: Vec<KeyRange>,
    charged_bytes: usize,
    payload: P,
    gate: StartGate,
    wake: Option<oneshot::Sender<WaiterWake>>,
}

/// Conflict evidence and leader-follower commit queue for one adapter instance.
struct TrackerState<P> {
    /// Evidence of published (or possibly published) groups, numbered by revision.
    history: ConflictHistory,
    /// True while one leader owns native publication (acquiring permit, validating, or syncing).
    publishing: bool,
    /// Monotonic waiter identifier for queued commits.
    next_waiter_id: u64,
    /// Non-empty commits awaiting the next group-commit batch.
    pending: VecDeque<PendingCommit<P>>,
    /// Waiter identifier handed leadership via `WaiterWake::BecomeLeader` that has
    /// not yet entered native publication.
    designated_leader: Option<u64>,
}

impl<P> Default for TrackerState<P> {
    fn default() -> Self {
        Self {
            history: ConflictHistory::default(),
            publishing: false,
            next_waiter_id: 0,
            pending: VecDeque::new(),
            designated_leader: None,
        }
    }
}

/// One registered writer's snapshot revision.
///
/// The registration keeps conflict history after `revision` retained and is
/// released either by [`ConflictTracker::commit`] or when this guard drops
/// without committing. Dropping takes the short in-memory tracker lock.
pub(crate) struct WriterSnapshot<'tracker, P> {
    tracker: &'tracker ConflictTracker<P>,
    revision: u64,
    released: bool,
}

impl<P> WriterSnapshot<'_, P> {
    fn disarm(&mut self) {
        self.released = true;
    }
}

impl<P> Drop for WriterSnapshot<'_, P> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        if let Ok(mut state) = self.tracker.state.lock() {
            state.release(self.revision);
        }
    }
}

/// Ensures cancelling a commit future before native publication never strands
/// leadership when that waiter was elected or actively acquiring a permit.
struct WaiterDropGuard<'tracker, P> {
    tracker: &'tracker ConflictTracker<P>,
    my_id: u64,
    ownership: Option<CommitOwnership>,
    is_leader: bool,
    disarmed: bool,
}

impl<P> Drop for WaiterDropGuard<'_, P> {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        if let Some(ownership) = &self.ownership {
            ownership.cancel();
        }
        let mut state = self
            .tracker
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.is_leader || state.designated_leader == Some(self.my_id) {
            if state.designated_leader == Some(self.my_id) {
                state.designated_leader = None;
            }
            state.handoff_leadership();
        }
    }
}

/// Ensures an unwinding panic inside `publish` still records conservative
/// conflict evidence, wakes queued followers with `CommitOutcomeUnknown`, and
/// hands off leadership instead of leaving the tracker wedged.
struct PublishGuard<'tracker, P> {
    tracker: &'tracker ConflictTracker<P>,
    accepted: Vec<(u64, Option<oneshot::Sender<WaiterWake>>)>,
    written: Vec<Bytes>,
    ranges: Vec<KeyRange>,
    finished: bool,
}

impl<P> PublishGuard<'_, P> {
    fn finish(mut self, outcome: Result<()>) -> Result<()> {
        self.finished = true;
        let state = self.tracker.lock()?;
        // A commit of unknown outcome may have applied, so its writes and range
        // clears stay conflict evidence; a definite failure applied nothing.
        let maybe_applied = !outcome
            .as_ref()
            .is_err_and(|error| error.kind() != ErrorKind::CommitOutcomeUnknown);
        self.settle(state, maybe_applied, || {
            clone_outcome_for_follower(&outcome)
        });
        outcome
    }

    /// Records the group's evidence if it may have applied, releases every
    /// accepted revision, hands off leadership, and then wakes the followers
    /// with `follower_outcome` outside the lock.
    fn settle(
        &mut self,
        mut state: MutexGuard<'_, TrackerState<P>>,
        maybe_applied: bool,
        follower_outcome: impl Fn() -> Result<()>,
    ) {
        if maybe_applied {
            state.record(
                std::mem::take(&mut self.written),
                std::mem::take(&mut self.ranges),
            );
        }
        let mut wakes = Vec::with_capacity(self.accepted.len());
        for (revision, wake) in std::mem::take(&mut self.accepted) {
            state.release(revision);
            wakes.extend(wake);
        }
        state.handoff_leadership();
        drop(state);
        for wake in wakes {
            let _ = wake.send(WaiterWake::Done(follower_outcome()));
        }
    }
}

impl<P> Drop for PublishGuard<'_, P> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let state = self
            .tracker
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.settle(state, true, || {
            Err(Error::new(ErrorKind::CommitOutcomeUnknown))
        });
    }
}

/// Preserves the outcome kind for group-commit followers without requiring
/// `Error` to be `Clone`.
fn clone_outcome_for_follower(outcome: &Result<()>) -> Result<()> {
    match outcome {
        Ok(()) => Ok(()),
        Err(error) => Err(Error::new(error.kind())),
    }
}

impl<P> ConflictTracker<P> {
    fn lock(&self) -> Result<MutexGuard<'_, TrackerState<P>>> {
        self.state
            .lock()
            .map_err(|_| Error::new(ErrorKind::Backend))
    }
}

impl<P: CommitGroupPolicy> ConflictTracker<P> {
    /// Registers a writer at the current published revision under the short
    /// tracker lock, then creates its native snapshot with `open` outside the
    /// lock.
    ///
    /// Reading the published revision before opening the snapshot guarantees
    /// the snapshot observes every commit at or below `writer.revision` while
    /// never blocking `begin` on an in-flight commit sync.
    pub(crate) fn begin<T>(&self, open: impl FnOnce() -> T) -> Result<(T, WriterSnapshot<'_, P>)> {
        let revision = { self.lock()?.history.register() };
        let writer = WriterSnapshot {
            tracker: self,
            revision,
            released: false,
        };
        let opened = open();
        Ok((opened, writer))
    }

    /// Validates `protected` against commits after `writer`'s snapshot and
    /// publishes non-empty writes through an async leader-follower commit group.
    ///
    /// `written` and `ranges` are the commit's conflict evidence: point keys,
    /// and ranges (cleared or covering sorted put runs) whose every key counts
    /// as written.
    ///
    /// Only the active group leader invokes `acquire_permit` (to obtain one
    /// blocking permit before entering synchronous publication); followers await
    /// a `oneshot` without occupying blocking permits or worker threads.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal seam carrying transaction commit metadata and publication callbacks"
    )]
    pub(crate) async fn commit<Permit, Fut>(
        &self,
        mut writer: WriterSnapshot<'_, P>,
        protected: BTreeSet<Bytes>,
        protected_ranges: Vec<KeyRange>,
        written: Vec<Bytes>,
        ranges: Vec<KeyRange>,
        charged_bytes: usize,
        payload: P,
        gate: StartGate,
        acquire_permit: impl FnOnce() -> Fut,
        publish: impl FnOnce(Permit, CommitBatch<P>) -> Result<()>,
    ) -> Result<()>
    where
        Fut: Future<Output = Result<Permit>>,
    {
        let ownership = match &gate {
            StartGate::Commit { ownership, .. } => Some(ownership.clone()),
            #[cfg(test)]
            StartGate::Custom(_) => None,
        };
        let (my_id, mut rx, became_leader) = {
            let mut state = self.lock()?;
            if gate.is_cancelled() {
                state.release(writer.revision);
                writer.disarm();
                return Err(Error::new(ErrorKind::Cancelled));
            }
            if state.has_conflict(writer.revision, &protected, &protected_ranges) {
                state.release(writer.revision);
                writer.disarm();
                return Err(Error::new(ErrorKind::RetryableAbort));
            }
            if written.is_empty() && ranges.is_empty() {
                let started = gate.begin();
                state.release(writer.revision);
                writer.disarm();
                return started;
            }

            let my_id = state.next_waiter_id;
            state.next_waiter_id = state
                .next_waiter_id
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::Backend))?;
            let became_leader = !state.publishing;
            let (wake, rx) = if became_leader {
                state.publishing = true;
                (None, None)
            } else {
                let (tx, rx) = oneshot::channel();
                (Some(tx), Some(rx))
            };
            // Transfer revision-release ownership to the queued entry.
            let revision = writer.revision;
            writer.disarm();
            state.pending.push_back(PendingCommit {
                id: my_id,
                revision,
                protected,
                protected_ranges,
                written,
                ranges,
                charged_bytes,
                payload,
                gate,
                wake,
            });
            (my_id, rx, became_leader)
        };

        let mut drop_guard = WaiterDropGuard {
            tracker: self,
            my_id,
            ownership,
            is_leader: became_leader,
            disarmed: false,
        };

        if let Some(receiver) = rx.take() {
            match receiver.await {
                Ok(WaiterWake::Done(result)) => {
                    drop_guard.disarmed = true;
                    return result;
                }
                Ok(WaiterWake::BecomeLeader) => {
                    drop_guard.is_leader = true;
                }
                Err(_) => {
                    drop_guard.disarmed = true;
                    return Err(Error::new(ErrorKind::Backend));
                }
            }
        }

        // Only the single group leader acquires a blocking permit before
        // validating and publishing the merged group synchronously.
        let permit = acquire_permit().await?;
        self.lead_group(my_id, &mut drop_guard, permit, publish)
    }

    /// Leads one group-commit batch starting with `leader_id` at the head of
    /// `state.pending`, publishing synchronously outside the tracker lock.
    fn lead_group<Permit>(
        &self,
        leader_id: u64,
        drop_guard: &mut WaiterDropGuard<'_, P>,
        permit: Permit,
        publish: impl FnOnce(Permit, CommitBatch<P>) -> Result<()>,
    ) -> Result<()> {
        let mut state = self.lock()?;
        if state.designated_leader == Some(leader_id) {
            state.designated_leader = None;
        }
        let Some(first) = state.pending.pop_front() else {
            state.handoff_leadership();
            drop_guard.disarmed = true;
            return Err(Error::new(ErrorKind::Backend));
        };
        debug_assert_eq!(first.id, leader_id);

        // If the leader itself now conflicts or was cancelled while waiting,
        // hand leadership to the next waiter immediately instead of making the
        // aborted caller wait for other transactions' sync.
        if state.has_conflict(first.revision, &first.protected, &first.protected_ranges) {
            state.release(first.revision);
            state.handoff_leadership();
            drop_guard.disarmed = true;
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        if let Err(error) = first.gate.begin() {
            state.release(first.revision);
            state.handoff_leadership();
            drop_guard.disarmed = true;
            return Err(error);
        }

        let first_solo = first.payload.is_solo();
        let mut accepted = vec![(first.revision, None)];
        let mut payloads = vec![first.payload];
        let mut total_bytes = first.charged_bytes;
        let mut rejected: Vec<(oneshot::Sender<WaiterWake>, Result<()>)> = Vec::new();
        let mut group_ranges = first.ranges;

        let written: Vec<Bytes> = if first_solo || state.pending.is_empty() {
            first.written
        } else {
            let mut group_written: HashSet<Bytes> = first.written.into_iter().collect();
            while let Some(front) = state.pending.front() {
                if front.payload.is_solo()
                    || total_bytes.saturating_add(front.charged_bytes) > MAX_GROUP_COMMIT_BYTES
                {
                    break;
                }
                let Some(candidate) = state.pending.pop_front() else {
                    break;
                };
                if candidate.gate.is_cancelled()
                    || candidate
                        .wake
                        .as_ref()
                        .is_some_and(oneshot::Sender::is_closed)
                {
                    state.release(candidate.revision);
                    if let Some(wake) = candidate.wake {
                        rejected.push((wake, Err(Error::new(ErrorKind::Cancelled))));
                    }
                    continue;
                }
                if state.has_conflict_with_group(
                    candidate.revision,
                    &candidate.protected,
                    &candidate.protected_ranges,
                    &group_written,
                    &group_ranges,
                ) {
                    state.release(candidate.revision);
                    if let Some(wake) = candidate.wake {
                        rejected.push((wake, Err(Error::new(ErrorKind::RetryableAbort))));
                    }
                    continue;
                }
                if let Err(error) = candidate.gate.begin() {
                    state.release(candidate.revision);
                    if let Some(wake) = candidate.wake {
                        rejected.push((wake, Err(error)));
                    }
                    continue;
                }
                total_bytes = total_bytes.saturating_add(candidate.charged_bytes);
                group_written.extend(candidate.written);
                group_ranges.extend(candidate.ranges);
                accepted.push((candidate.revision, candidate.wake));
                payloads.push(candidate.payload);
            }
            group_written.into_iter().collect()
        };

        // Transfer leadership-handoff responsibility to `PublishGuard`.
        drop_guard.disarmed = true;
        let guard = PublishGuard {
            tracker: self,
            accepted,
            written,
            ranges: group_ranges,
            finished: false,
        };
        drop(state);

        // Wake followers that already aborted or cancelled before native sync.
        for (wake, error) in rejected {
            let _ = wake.send(WaiterWake::Done(error));
        }

        let outcome = publish(
            permit,
            CommitBatch {
                payloads,
                total_bytes,
            },
        );
        guard.finish(outcome)
    }
}

impl<P> TrackerState<P> {
    fn has_conflict(
        &self,
        revision: u64,
        protected: &BTreeSet<Bytes>,
        protected_ranges: &[KeyRange],
    ) -> bool {
        self.history
            .has_conflict(revision, protected, protected_ranges)
    }

    /// Also checks the writes and ranges of commits already accepted into the
    /// group being built, which are not yet recorded.
    fn has_conflict_with_group(
        &self,
        revision: u64,
        protected: &BTreeSet<Bytes>,
        protected_ranges: &[KeyRange],
        group_written: &HashSet<Bytes>,
        group_ranges: &[KeyRange],
    ) -> bool {
        self.has_conflict(revision, protected, protected_ranges)
            || protected.iter().any(|key| group_written.contains(key))
            || (!protected.is_empty() && ranges_cover_any(group_ranges, protected))
            || (!protected_ranges.is_empty()
                && (ranges_overlap_any(group_ranges, protected_ranges)
                    || group_written
                        .iter()
                        .any(|key| sorted_ranges_contain(protected_ranges, key))))
    }

    fn handoff_leadership(&mut self) {
        while let Some(front) = self.pending.front_mut() {
            let cancelled = front.gate.is_cancelled()
                || front.wake.as_ref().is_some_and(oneshot::Sender::is_closed);
            if cancelled {
                let dropped = self.pending.pop_front().expect("front exists");
                self.release(dropped.revision);
                continue;
            }
            if let Some(wake) = front.wake.take() {
                let next_id = front.id;
                if wake.send(WaiterWake::BecomeLeader).is_ok() {
                    self.designated_leader = Some(next_id);
                    return;
                }
                let dropped = self.pending.pop_front().expect("front exists");
                self.release(dropped.revision);
                continue;
            }
            // Front had `wake == None`: it was the original leader whose future
            // dropped before acquiring its permit; discard and release it.
            let dropped = self.pending.pop_front().expect("front exists");
            self.release(dropped.revision);
        }
        self.publishing = false;
    }

    fn release(&mut self, revision: u64) {
        self.history.release(revision);
    }

    fn record(&mut self, keys: Vec<Bytes>, ranges: Vec<KeyRange>) {
        self.history.record(keys, ranges);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    use super::*;

    fn keys(keys: &[&'static [u8]]) -> BTreeSet<Bytes> {
        keys.iter().map(|key| Bytes::from_static(key)).collect()
    }

    fn key_vec(keys: &[&'static [u8]]) -> Vec<Bytes> {
        keys.iter().map(|key| Bytes::from_static(key)).collect()
    }

    fn range(start: &[u8], end: &[u8]) -> KeyRange {
        KeyRange::new(start.to_vec(), end.to_vec())
    }

    impl CommitGroupPolicy for u32 {}

    fn begin<P: CommitGroupPolicy>(tracker: &ConflictTracker<P>) -> WriterSnapshot<'_, P> {
        tracker.begin(|| ()).unwrap().1
    }

    fn ok_gate() -> StartGate {
        StartGate::Custom(Box::new(|| Ok(())))
    }

    fn cancel_gate() -> StartGate {
        StartGate::Custom(Box::new(|| Err(Error::new(ErrorKind::Cancelled))))
    }

    async fn commit(
        writer: WriterSnapshot<'_, ()>,
        protected: &BTreeSet<Bytes>,
        written: Vec<Bytes>,
        cleared: Vec<KeyRange>,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        writer
            .tracker
            .commit(
                writer,
                protected.clone(),
                Vec::new(),
                written,
                cleared,
                64,
                (),
                ok_gate(),
                || async { Ok(()) },
                |_, _| publish(),
            )
            .await
    }

    #[tokio::test]
    async fn only_protected_keys_written_or_cleared_after_snapshot_conflict() {
        let tracker = ConflictTracker::<()>::default();
        let first = begin(&tracker);
        let second = begin(&tracker);
        let third = begin(&tracker);
        let fourth_range = begin(&tracker);
        let outside_range = begin(&tracker);

        commit(
            first,
            &BTreeSet::new(),
            key_vec(&[b"a", b"b"]),
            vec![],
            || Ok(()),
        )
        .await
        .unwrap();
        // Blind writes to the same key never conflict.
        commit(
            second,
            &BTreeSet::new(),
            key_vec(&[b"a"]),
            vec![],
            || Ok(()),
        )
        .await
        .unwrap();
        let error = commit(third, &keys(&[b"b"]), key_vec(&[b"c"]), vec![], || Ok(()))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::RetryableAbort);

        // Clear-only commit must still publish and conflict with protected keys in the range.
        let mut clear_published = false;
        let clearer = begin(&tracker);
        commit(
            clearer,
            &BTreeSet::new(),
            Vec::new(),
            vec![range(b"p/", b"p0")],
            || {
                clear_published = true;
                Ok(())
            },
        )
        .await
        .unwrap();
        assert!(clear_published);

        let err = commit(fourth_range, &keys(&[b"p/mid"]), Vec::new(), vec![], || {
            Ok(())
        })
        .await
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::RetryableAbort);

        // Protected key outside the cleared range (and at exclusive end) commits cleanly.
        commit(
            outside_range,
            &keys(&[b"p0", b"q"]),
            key_vec(&[b"d"]),
            vec![],
            || Ok(()),
        )
        .await
        .unwrap();

        assert!(tracker.lock().unwrap().history.is_idle());
    }

    #[tokio::test]
    async fn unknown_outcomes_stay_conflict_evidence_and_definite_failures_do_not() {
        let tracker = ConflictTracker::<()>::default();
        let failed = begin(&tracker);
        let unknown = begin(&tracker);
        let also_unknown = begin(&tracker);
        let reader = begin(&tracker);

        let error = commit(failed, &BTreeSet::new(), key_vec(&[b"a"]), vec![], || {
            Err(Error::new(ErrorKind::Backend))
        })
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Backend);

        for (writer, key) in [(unknown, b"b" as &'static [u8]), (also_unknown, b"c")] {
            let error = commit(writer, &BTreeSet::new(), key_vec(&[key]), vec![], || {
                Err(Error::new(ErrorKind::CommitOutcomeUnknown))
            })
            .await
            .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
        }
        drop(begin(&tracker));

        let error = commit(reader, &keys(&[b"c"]), Vec::new(), vec![], || Ok(()))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::RetryableAbort);

        let later = begin(&tracker);
        commit(
            later,
            &keys(&[b"a", b"b", b"c"]),
            Vec::new(),
            vec![],
            || Ok(()),
        )
        .await
        .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_commits_coalesce_in_order_including_range_clear_conflicts() {
        let tracker = Arc::new(ConflictTracker::<u32>::default());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let published_groups = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
        let permits_acquired = Arc::new(AtomicUsize::new(0));

        let leader = {
            let tracker = Arc::clone(&tracker);
            let published_groups = Arc::clone(&published_groups);
            let permits_acquired = Arc::clone(&permits_acquired);
            tokio::spawn(async move {
                let writer = begin(&tracker);
                tracker
                    .commit(
                        writer,
                        BTreeSet::new(),
                        Vec::new(),
                        key_vec(&[b"k0"]),
                        vec![],
                        64,
                        0,
                        ok_gate(),
                        || {
                            permits_acquired.fetch_add(1, Ordering::SeqCst);
                            async { Ok(()) }
                        },
                        move |_, batch| {
                            tokio::task::block_in_place(|| {
                                published_groups.lock().unwrap().push(batch.payloads);
                                entered_tx.send(()).unwrap();
                                release_rx.recv().unwrap();
                                Ok(())
                            })
                        },
                    )
                    .await
                    .unwrap();
            })
        };

        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("leader enters publish");

        // `begin` and `drop` must complete while the leader is blocked in `publish`.
        let concurrent_writer = begin(&tracker);
        assert_eq!(concurrent_writer.revision, 0);
        drop(concurrent_writer);

        // Queue seven commits behind the in-flight leader:
        // - #1 writes `k1` and clears `[r/, r0)` (admitted)
        // - #2 protects `k1` (conflicts with #1's point write in the same group)
        // - #3 protects `r/x` (conflicts with #1's range clear in the same group)
        // - #4 blind-writes `k1` and `k3` (admitted after #1, in order)
        // - #5 is cancelled at its start gate (excluded from publish)
        // - #6 range-protects `[k0, k2)` (conflicts with #1's point write `k1`)
        // - #7 range-protects `[r/a, r/z)` (conflicts with #1's range clear `[r/, r0)`)
        struct QueuedSpec {
            id: u32,
            protected: &'static [&'static [u8]],
            protected_range: Option<(&'static [u8], &'static [u8])>,
            written: &'static [&'static [u8]],
            cleared: Option<(&'static [u8], &'static [u8])>,
            cancel: bool,
        }

        let specs = [
            QueuedSpec {
                id: 1,
                protected: &[],
                protected_range: None,
                written: &[b"k1"],
                cleared: Some((b"r/", b"r0")),
                cancel: false,
            },
            QueuedSpec {
                id: 2,
                protected: &[b"k1"],
                protected_range: None,
                written: &[b"k2"],
                cleared: None,
                cancel: false,
            },
            QueuedSpec {
                id: 3,
                protected: &[b"r/x"],
                protected_range: None,
                written: &[b"k9"],
                cleared: None,
                cancel: false,
            },
            QueuedSpec {
                id: 4,
                protected: &[],
                protected_range: None,
                written: &[b"k1", b"k3"],
                cleared: None,
                cancel: false,
            },
            QueuedSpec {
                id: 5,
                protected: &[],
                protected_range: None,
                written: &[b"k4"],
                cleared: None,
                cancel: true,
            },
            QueuedSpec {
                id: 6,
                protected: &[],
                protected_range: Some((b"k0", b"k2")),
                written: &[b"k5"],
                cleared: None,
                cancel: false,
            },
            QueuedSpec {
                id: 7,
                protected: &[],
                protected_range: Some((b"r/a", b"r/z")),
                written: &[b"k6"],
                cleared: None,
                cancel: false,
            },
        ];

        let mut handles = Vec::new();
        for (idx, spec) in specs.into_iter().enumerate() {
            let worker_tracker = Arc::clone(&tracker);
            let published_groups = Arc::clone(&published_groups);
            let permits_acquired = Arc::clone(&permits_acquired);
            handles.push(tokio::spawn(async move {
                let writer = begin(&worker_tracker);
                let gate = if spec.cancel {
                    cancel_gate()
                } else {
                    ok_gate()
                };
                let protected_ranges = spec
                    .protected_range
                    .into_iter()
                    .map(|(s, e)| range(s, e))
                    .collect();
                let cleared = spec.cleared.into_iter().map(|(s, e)| range(s, e)).collect();
                worker_tracker
                    .commit(
                        writer,
                        keys(spec.protected),
                        protected_ranges,
                        key_vec(spec.written),
                        cleared,
                        64,
                        spec.id,
                        gate,
                        || {
                            permits_acquired.fetch_add(1, Ordering::SeqCst);
                            async { Ok(()) }
                        },
                        move |_, batch| {
                            published_groups.lock().unwrap().push(batch.payloads);
                            Ok(())
                        },
                    )
                    .await
            }));
            let expected_len = idx + 1;
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while tracker.lock().unwrap().pending.len() < expected_len {
                assert!(
                    std::time::Instant::now() < deadline,
                    "waiter {} failed to enqueue",
                    spec.id,
                );
                tokio::task::yield_now().await;
            }
        }

        // Followers must not acquire blocking permits while waiting.
        assert_eq!(permits_acquired.load(Ordering::SeqCst), 1);

        release_tx.send(()).unwrap();
        leader.await.unwrap();
        let mut results = Vec::with_capacity(handles.len());
        for handle in handles {
            results.push(handle.await.unwrap());
        }

        assert!(results[0].is_ok());
        assert_eq!(
            results[1].as_ref().unwrap_err().kind(),
            ErrorKind::RetryableAbort
        );
        assert_eq!(
            results[2].as_ref().unwrap_err().kind(),
            ErrorKind::RetryableAbort
        );
        assert!(results[3].is_ok());
        assert_eq!(
            results[4].as_ref().unwrap_err().kind(),
            ErrorKind::Cancelled
        );
        assert_eq!(
            results[5].as_ref().unwrap_err().kind(),
            ErrorKind::RetryableAbort
        );
        assert_eq!(
            results[6].as_ref().unwrap_err().kind(),
            ErrorKind::RetryableAbort
        );

        // Only 2 permits acquired across 6 concurrent commits (one per batch leader).
        assert_eq!(permits_acquired.load(Ordering::SeqCst), 2);
        let groups = published_groups.lock().unwrap();
        assert_eq!(*groups, vec![vec![0], vec![1, 4]]);
        let state = tracker.lock().unwrap();
        assert!(!state.publishing);
        assert!(state.pending.is_empty());
        assert!(state.history.is_idle());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_leader_while_acquiring_permit_hands_off_to_next_waiter() {
        let tracker = Arc::new(ConflictTracker::<u32>::default());
        let (entered_tx, entered_rx) = oneshot::channel();
        let (_hold_tx, hold_rx) = oneshot::channel::<()>();

        let dropped_leader = {
            let tracker = Arc::clone(&tracker);
            tokio::spawn(async move {
                let writer = begin(&tracker);
                let _ = tracker
                    .commit(
                        writer,
                        BTreeSet::new(),
                        Vec::new(),
                        key_vec(&[b"dropped"]),
                        vec![],
                        64,
                        1,
                        ok_gate(),
                        || async move {
                            let _ = entered_tx.send(());
                            let _ = hold_rx.await;
                            Ok(())
                        },
                        |_, _| Ok(()),
                    )
                    .await;
            })
        };

        entered_rx.await.expect("leader waiting for permit");

        // Enqueue a follower behind the stalled leader.
        let follower = {
            let tracker = Arc::clone(&tracker);
            tokio::spawn(async move {
                let writer = begin(&tracker);
                tracker
                    .commit(
                        writer,
                        BTreeSet::new(),
                        Vec::new(),
                        key_vec(&[b"survived"]),
                        vec![],
                        64,
                        2,
                        ok_gate(),
                        || async { Ok(()) },
                        |_, batch| {
                            assert_eq!(batch.payloads, vec![2]);
                            Ok(())
                        },
                    )
                    .await
            })
        };
        while tracker.lock().unwrap().pending.len() < 2 {
            tokio::task::yield_now().await;
        }

        // Abort the leader while it awaits its permit; follower must take over.
        dropped_leader.abort();
        let _ = dropped_leader.await;
        tokio::time::timeout(Duration::from_secs(2), follower)
            .await
            .expect("follower takes over leadership")
            .unwrap()
            .expect("follower commits");

        let state = tracker.lock().unwrap();
        assert!(!state.publishing);
        assert!(state.pending.is_empty());
        assert!(state.history.is_idle());
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TestPayload {
        Group(u32),
        Solo(u32),
    }

    impl CommitGroupPolicy for TestPayload {
        fn is_solo(&self) -> bool {
            matches!(self, Self::Solo(_))
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn solo_payloads_do_not_coalesce_with_group_or_other_solo_commits() {
        let tracker = Arc::new(ConflictTracker::<TestPayload>::default());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let published_groups = Arc::new(Mutex::new(Vec::<Vec<TestPayload>>::new()));

        let publish_fn = |groups: &Arc<Mutex<Vec<Vec<TestPayload>>>>,
                          batch: CommitBatch<TestPayload>| {
            groups.lock().unwrap().push(batch.payloads);
            Ok(())
        };

        // Hold the leader in its publish callback while queuing:
        // [Group(1), Group(2), Solo(3), Solo(4), Group(5)].
        // Expected groups: [Group(0)], [Group(1), Group(2)], [Solo(3)], [Solo(4)], [Group(5)].
        let leader = {
            let tracker = Arc::clone(&tracker);
            let groups = Arc::clone(&published_groups);
            tokio::spawn(async move {
                let writer = begin(&tracker);
                tracker
                    .commit(
                        writer,
                        BTreeSet::new(),
                        Vec::new(),
                        key_vec(&[b"k0"]),
                        vec![],
                        64,
                        TestPayload::Group(0),
                        ok_gate(),
                        || async { Ok(()) },
                        move |_, batch| {
                            entered_tx.send(()).unwrap();
                            tokio::task::block_in_place(|| release_rx.recv().unwrap());
                            publish_fn(&groups, batch)
                        },
                    )
                    .await
            })
        };
        entered_rx.recv().unwrap();

        let queued = [
            (b"k1".as_slice(), TestPayload::Group(1)),
            (b"k2".as_slice(), TestPayload::Group(2)),
            (b"k3".as_slice(), TestPayload::Solo(3)),
            (b"k4".as_slice(), TestPayload::Solo(4)),
            (b"k5".as_slice(), TestPayload::Group(5)),
        ];
        let mut handles = Vec::new();
        for (idx, (key, payload)) in queued.into_iter().enumerate() {
            let worker_tracker = Arc::clone(&tracker);
            let groups = Arc::clone(&published_groups);
            handles.push(tokio::spawn(async move {
                let writer = begin(&worker_tracker);
                worker_tracker
                    .commit(
                        writer,
                        BTreeSet::new(),
                        Vec::new(),
                        vec![Bytes::copy_from_slice(key)],
                        vec![],
                        64,
                        payload,
                        ok_gate(),
                        || async { Ok(()) },
                        move |_, batch| publish_fn(&groups, batch),
                    )
                    .await
            }));
            while tracker.lock().unwrap().pending.len() < idx + 1 {
                tokio::task::yield_now().await;
            }
        }

        release_tx.send(()).unwrap();
        leader.await.unwrap().unwrap();
        for handle in handles {
            handle.await.unwrap().unwrap();
        }

        let groups = published_groups.lock().unwrap().clone();
        assert_eq!(
            groups,
            vec![
                vec![TestPayload::Group(0)],
                vec![TestPayload::Group(1), TestPayload::Group(2)],
                vec![TestPayload::Solo(3)],
                vec![TestPayload::Solo(4)],
                vec![TestPayload::Group(5)],
            ]
        );
    }
}
