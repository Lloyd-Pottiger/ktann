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
//!   sync. Non-empty commits push onto `state.pending` and await their
//!   `oneshot` outcome. While no group is being published, any queued commit
//!   that is polled leads: it takes `state.pending` from the front, validating
//!   queued commits in order against committed history and earlier accepted
//!   commits in the same group, claiming each admitted commit's [`StartGate`],
//!   and publishing one merged native batch outside the lock in exact validation
//!   order so RocksDB apply order always equals conflict-validation order.
//!   Followers of a group being published occupy no worker threads.
//!
//! Leadership lasts only for the synchronous publication inside one poll. The
//! end of a group wakes every commit still queued and the first one polled
//! leads next; leadership is never assigned to a particular waiter, because a
//! caller may keep a commit future alive without polling it. Before leading, a
//! commit gives the previous group's followers up to [`REJOIN_WINDOW`] to
//! return with their next commits, so that steady writers share one sync.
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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{Error, ErrorKind, Result};
use ktann::storage::backend::{
    CommitStart, ConflictHistory, ranges_cover_any, ranges_overlap_any, sorted_ranges_contain,
};
use ktann::storage::keys::KeyRange;
use tokio::sync::{Notify, oneshot};

/// Soft byte ceiling for one merged group-commit batch.
///
/// The leader always admits at least one commit even when a single transaction
/// approaches the adapter's 9 MiB admission budget.
const MAX_GROUP_COMMIT_BYTES: usize = 16 << 20;

/// Longest time the next group waits for the previous group's followers to
/// observe their outcomes.
///
/// Callers that commit in a loop queue their next commit right after observing
/// the previous one. Waiting for them keeps one WAL sync per round of commits;
/// otherwise the first caller to return syncs alone and the rest wait for a
/// second sync. The wait normally ends within microseconds, when the last
/// follower is polled, and expires only if a follower is alive but not polled.
const REJOIN_WINDOW: Duration = Duration::from_millis(1);

/// Pre-publication cancellation gate invoked under the tracker lock right
/// before a validated commit enters a native write batch.
pub(crate) enum StartGate {
    /// Production commit gate linearizing Runtime cancellation against native
    /// publication.
    Commit(CommitStart),
    /// Unit-test gate for deterministic cancellation tests.
    #[cfg(test)]
    Custom(Box<dyn FnOnce() -> Result<()> + Send>),
}

impl StartGate {
    fn begin(self) -> Result<()> {
        match self {
            Self::Commit(start) => start.begin(),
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

/// Coordinates write snapshot registration, conflict validation, and async group commit.
pub(crate) struct ConflictTracker<P> {
    state: Mutex<TrackerState<P>>,
    /// Wakes every queued commit when a published group leaves commits behind.
    group_finished: Notify,
}

impl<P> Default for ConflictTracker<P> {
    fn default() -> Self {
        Self {
            state: Mutex::new(TrackerState::default()),
            group_finished: Notify::new(),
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
    wake: oneshot::Sender<Settled>,
}

/// Followers of one settled group that have yet to observe their outcomes.
struct Followers {
    unobserved: AtomicUsize,
    /// Wakes one waiting commit to lead. The others need no wakeup to stay
    /// live, because each also waits on its own [`REJOIN_WINDOW`] timer.
    all_observed: Notify,
}

/// Counts one follower as having observed its outcome, or as dropped.
struct ObservedOnDrop(Arc<Followers>);

impl Drop for ObservedOnDrop {
    fn drop(&mut self) {
        if self.0.unobserved.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.all_observed.notify_one();
        }
    }
}

/// Outcome another commit's leader delivers to a queued commit.
struct Settled {
    outcome: Result<()>,
    /// Marks the outcome observed when dropped; `None` for a commit rejected
    /// before publication.
    _observed: Option<ObservedOnDrop>,
}

impl Settled {
    fn rejected(error: Error) -> Self {
        Self {
            outcome: Err(error),
            _observed: None,
        }
    }
}

/// Conflict evidence and commit queue for one adapter instance.
struct TrackerState<P> {
    /// Evidence of published (or possibly published) groups, numbered by revision.
    history: ConflictHistory,
    /// Monotonic waiter identifier for queued commits.
    next_waiter_id: u64,
    /// Non-empty commits awaiting the next group-commit batch, in `id` order.
    pending: VecDeque<PendingCommit<P>>,
    /// Whether a leader is publishing a group outside the lock. Owned by
    /// [`PublishGuard`].
    publishing: bool,
    /// Followers of the previous group, if it had any; see [`REJOIN_WINDOW`].
    last_followers: Option<Arc<Followers>>,
}

impl<P> Default for TrackerState<P> {
    fn default() -> Self {
        Self {
            history: ConflictHistory::default(),
            next_waiter_id: 0,
            pending: VecDeque::new(),
            publishing: false,
            last_followers: None,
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

/// Removes an unpopped commit from `state.pending` and releases its snapshot
/// revision when the commit future is cancelled or dropped before a leader pops it.
struct QueueDropGuard<'tracker, P> {
    tracker: &'tracker ConflictTracker<P>,
    my_id: u64,
    disarmed: bool,
}

impl<P> Drop for QueueDropGuard<'_, P> {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let mut state = self
            .tracker
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pos) = state
            .pending
            .iter()
            .position(|entry| entry.id == self.my_id)
        {
            let removed = state.pending.remove(pos).expect("position exists");
            state.release(removed.revision);
        }
    }
}

/// Leadership of one group while it is published outside the tracker lock.
///
/// Ending it, by [`finish`](Self::finish) or by an unwinding panic inside
/// `publish`, settles the group and lets the next one start. A panic records
/// conservative conflict evidence and wakes followers with
/// `CommitOutcomeUnknown`.
struct PublishGuard<'tracker, P> {
    tracker: &'tracker ConflictTracker<P>,
    accepted: Vec<(u64, Option<oneshot::Sender<Settled>>)>,
    written: Vec<Bytes>,
    ranges: Vec<KeyRange>,
    finished: bool,
}

impl<P> PublishGuard<'_, P> {
    fn finish(mut self, outcome: Result<()>) -> Result<()> {
        self.finished = true;
        let state = self
            .tracker
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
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

    /// Releases every accepted revision first (so `ConflictHistory::record`
    /// short-circuits with zero HashMap churn when no older live writer
    /// remains), records evidence if the group may have applied, and ends
    /// leadership in the same critical section, then wakes the group's
    /// followers and any commits still queued outside the lock.
    fn settle(
        &mut self,
        mut state: MutexGuard<'_, TrackerState<P>>,
        maybe_applied: bool,
        follower_outcome: impl Fn() -> Result<()>,
    ) {
        let mut wakes = Vec::with_capacity(self.accepted.len());
        for (revision, wake) in std::mem::take(&mut self.accepted) {
            state.release(revision);
            wakes.extend(wake);
        }
        let followers = Arc::new(Followers {
            unobserved: AtomicUsize::new(wakes.len()),
            all_observed: Notify::new(),
        });
        state.last_followers = (!wakes.is_empty()).then(|| Arc::clone(&followers));
        if maybe_applied {
            state.record(
                std::mem::take(&mut self.written),
                std::mem::take(&mut self.ranges),
            );
        }
        state.publishing = false;
        let commits_queued = !state.pending.is_empty();
        drop(state);
        for wake in wakes {
            let _ = wake.send(Settled {
                outcome: follower_outcome(),
                _observed: Some(ObservedOnDrop(Arc::clone(&followers))),
            });
        }
        if commits_queued {
            self.tracker.group_finished.notify_waiters();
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

/// Outcome of one attempt to lead a batch from `state.pending.front()`.
enum LeadOutcome {
    /// The caller led a batch that resolved its own commit (`my_id`).
    Done(Result<()>),
    /// The caller's commit is still queued behind the batch it led, or another
    /// leader took it first; the caller keeps waiting.
    Unresolved,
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
    /// `written` and `ranges` are the commit's conflict evidence: logical point
    /// keys, and logical ranges (cleared or covering sorted put/SST runs) whose
    /// every key counts as written.
    ///
    /// Only the commit leading a group invokes `publish`, synchronously; its
    /// followers await a `oneshot` without occupying worker threads.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal seam carrying transaction commit metadata and publication callbacks"
    )]
    pub(crate) async fn commit(
        &self,
        mut writer: WriterSnapshot<'_, P>,
        protected: BTreeSet<Bytes>,
        protected_ranges: Vec<KeyRange>,
        written: Vec<Bytes>,
        ranges: Vec<KeyRange>,
        charged_bytes: usize,
        payload: P,
        gate: StartGate,
        mut publish: impl FnMut(CommitBatch<P>) -> Result<()>,
    ) -> Result<()> {
        let (my_id, mut rx) = {
            let mut state = self.lock()?;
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
            let (tx, rx) = oneshot::channel();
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
                wake: tx,
            });
            (my_id, rx)
        };

        let mut drop_guard = QueueDropGuard {
            tracker: self,
            my_id,
            disarmed: false,
        };

        loop {
            tokio::select! {
                biased;
                result = &mut rx => {
                    drop_guard.disarmed = true;
                    return match result {
                        Ok(settled) => settled.outcome,
                        Err(_) => Err(Error::new(ErrorKind::Backend)),
                    };
                }
                turn = self.wait_to_lead(my_id) => turn?,
            }
            // No `.await` separates claiming leadership from releasing it.
            match self.lead_group(my_id, &mut publish)? {
                LeadOutcome::Done(result) => {
                    drop_guard.disarmed = true;
                    return result;
                }
                LeadOutcome::Unresolved => {}
            }
        }
    }

    /// Waits until `my_id` is queued, no group is being published, and the
    /// followers of the previous group had a chance to queue their next commit.
    ///
    /// Any number of commits may be granted a turn at once;
    /// [`lead_group`](Self::lead_group) admits the first to get there.
    async fn wait_to_lead(&self, my_id: u64) -> Result<()> {
        loop {
            // Created before the check, so it observes any later broadcast.
            let group_finished = self.group_finished.notified();
            let last_followers = {
                let state = self.lock()?;
                state.may_lead(my_id).then(|| state.last_followers.clone())
            };
            let Some(last_followers) = last_followers else {
                group_finished.await;
                continue;
            };
            let Some(last_followers) = last_followers else {
                return Ok(());
            };
            if last_followers.unobserved.load(Ordering::Acquire) > 0 {
                tokio::select! {
                    () = group_finished => continue,
                    () = last_followers.all_observed.notified() => {}
                    () = tokio::time::sleep(REJOIN_WINDOW) => {}
                }
            }
            // Followers that just observed their outcomes may still be preparing
            // their next commits; one scheduling pass lets them join.
            tokio::task::yield_now().await;
            return Ok(());
        }
    }

    /// Leads one group-commit batch starting at `state.pending.front()`,
    /// publishing synchronously outside the tracker lock.
    ///
    /// Does nothing if another leader got here first. Never assumes
    /// `state.pending.front().id == my_id`: if `my_id` lies beyond a solo commit
    /// or `MAX_GROUP_COMMIT_BYTES`, publishes the head batch and returns
    /// [`LeadOutcome::Unresolved`] so the caller waits to lead again.
    fn lead_group(
        &self,
        my_id: u64,
        publish: &mut impl FnMut(CommitBatch<P>) -> Result<()>,
    ) -> Result<LeadOutcome> {
        let mut state = self.lock()?;
        if !state.may_lead(my_id) {
            return Ok(LeadOutcome::Unresolved);
        }
        let mut rejected: Vec<(oneshot::Sender<Settled>, Error)> = Vec::new();
        let mut my_rejected: Option<Result<()>> = None;

        // Pop the first live, non-conflicting, uncancelled commit from the front.
        let (
            first_id,
            first_revision,
            first_written,
            first_ranges,
            first_charged_bytes,
            first_payload,
            first_wake,
        ) = loop {
            let Some(candidate) = state.pending.pop_front() else {
                drop(state);
                for (wake, error) in rejected {
                    let _ = wake.send(Settled::rejected(error));
                }
                return Ok(my_rejected.map_or(LeadOutcome::Unresolved, LeadOutcome::Done));
            };
            if candidate.wake.is_closed() {
                state.release(candidate.revision);
                continue;
            }
            if state.has_conflict(
                candidate.revision,
                &candidate.protected,
                &candidate.protected_ranges,
            ) {
                state.release(candidate.revision);
                if candidate.id == my_id {
                    my_rejected = Some(Err(Error::new(ErrorKind::RetryableAbort)));
                } else {
                    rejected.push((candidate.wake, Error::new(ErrorKind::RetryableAbort)));
                }
                continue;
            }
            let PendingCommit {
                id,
                revision,
                written,
                ranges,
                charged_bytes,
                payload,
                gate,
                wake,
                ..
            } = candidate;
            if let Err(error) = gate.begin() {
                state.release(revision);
                if id == my_id {
                    my_rejected = Some(Err(error));
                } else {
                    rejected.push((wake, error));
                }
                continue;
            }
            break (id, revision, written, ranges, charged_bytes, payload, wake);
        };

        let first_solo = first_payload.is_solo();
        let mut my_in_batch = first_id == my_id;
        let mut accepted = vec![(first_revision, (!my_in_batch).then_some(first_wake))];
        let mut payloads = vec![first_payload];
        let mut total_bytes = first_charged_bytes;
        let mut group_ranges = first_ranges;

        let written: Vec<Bytes> = if first_solo || state.pending.is_empty() {
            first_written
        } else {
            let mut group_written: HashSet<Bytes> = first_written.into_iter().collect();
            while let Some(front) = state.pending.front() {
                if front.payload.is_solo()
                    || total_bytes.saturating_add(front.charged_bytes) > MAX_GROUP_COMMIT_BYTES
                {
                    break;
                }
                let Some(candidate) = state.pending.pop_front() else {
                    break;
                };
                if candidate.wake.is_closed() {
                    state.release(candidate.revision);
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
                    if candidate.id == my_id {
                        my_rejected = Some(Err(Error::new(ErrorKind::RetryableAbort)));
                    } else {
                        rejected.push((candidate.wake, Error::new(ErrorKind::RetryableAbort)));
                    }
                    continue;
                }
                if let Err(error) = candidate.gate.begin() {
                    state.release(candidate.revision);
                    if candidate.id == my_id {
                        my_rejected = Some(Err(error));
                    } else {
                        rejected.push((candidate.wake, error));
                    }
                    continue;
                }
                total_bytes = total_bytes.saturating_add(candidate.charged_bytes);
                group_written.extend(candidate.written);
                group_ranges.extend(candidate.ranges);
                let is_mine = candidate.id == my_id;
                my_in_batch |= is_mine;
                accepted.push((candidate.revision, (!is_mine).then_some(candidate.wake)));
                payloads.push(candidate.payload);
            }
            group_written.into_iter().collect()
        };

        state.publishing = true;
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
            let _ = wake.send(Settled::rejected(error));
        }

        let outcome = publish(CommitBatch {
            payloads,
            total_bytes,
        });
        let outcome = guard.finish(outcome);
        if my_in_batch {
            Ok(LeadOutcome::Done(outcome))
        } else if let Some(error) = my_rejected {
            Ok(LeadOutcome::Done(error))
        } else {
            Ok(LeadOutcome::Unresolved)
        }
    }
}

impl<P> TrackerState<P> {
    /// Whether `my_id` is still queued and no group is being published.
    ///
    /// Leaders take commits from the front in `id` order, so a live commit is
    /// queued exactly while the front is not past it.
    fn may_lead(&self, my_id: u64) -> bool {
        !self.publishing && self.pending.front().is_some_and(|front| front.id <= my_id)
    }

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

    fn release(&mut self, revision: u64) {
        self.history.release(revision);
    }

    fn record(&mut self, keys: Vec<Bytes>, ranges: Vec<KeyRange>) {
        self.history.record(keys, ranges);
    }
}

#[cfg(test)]
mod tests {
    use std::pin::Pin;
    use std::sync::mpsc;
    use std::task::{Context, Waker};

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
        mut publish: impl FnMut() -> Result<()>,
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
                |_| publish(),
            )
            .await
    }

    /// Commits one blind write of `payload` as a new writer.
    async fn commit_payload(
        tracker: &ConflictTracker<u32>,
        payload: u32,
        mut publish: impl FnMut(Vec<u32>),
    ) -> Result<()> {
        tracker
            .commit(
                begin(tracker),
                BTreeSet::new(),
                Vec::new(),
                vec![Bytes::from(payload.to_string())],
                vec![],
                64,
                payload,
                ok_gate(),
                |batch| {
                    publish(batch.payloads);
                    Ok(())
                },
            )
            .await
    }

    /// Polls `future` once and leaves it alive but unpolled.
    fn park<F: Future>(future: F) -> Pin<Box<F>> {
        let mut future = Box::pin(future);
        assert!(
            future
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        future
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

        let leader = {
            let tracker = Arc::clone(&tracker);
            let published_groups = Arc::clone(&published_groups);
            let mut release_rx = Some(release_rx);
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
                        move |batch| {
                            tokio::task::block_in_place(|| {
                                published_groups.lock().unwrap().push(batch.payloads);
                                entered_tx.send(()).unwrap();
                                release_rx.take().unwrap().recv().unwrap();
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
                        move |batch| {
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

        let groups = published_groups.lock().unwrap();
        assert_eq!(*groups, vec![vec![0], vec![1, 4]]);
        let state = tracker.lock().unwrap();
        assert!(state.pending.is_empty());
        assert!(state.history.is_idle());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unpolled_queued_commits_do_not_block_other_commits() {
        let tracker = Arc::new(ConflictTracker::<u32>::default());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();

        let leader = {
            let tracker = Arc::clone(&tracker);
            tokio::spawn(async move {
                commit_payload(&tracker, 0, move |_| {
                    entered_tx.send(()).unwrap();
                    tokio::task::block_in_place(|| release_rx.recv().unwrap());
                })
                .await
            })
        };
        entered_rx.recv().unwrap();

        let queue = |payload| {
            commit_payload(&tracker, payload, |_| {
                panic!("an unpolled commit cannot lead")
            })
        };
        let parked = park(queue(1));
        let dropped = park(queue(2));
        let polled = {
            let tracker = Arc::clone(&tracker);
            tokio::spawn(async move {
                let mut groups = Vec::new();
                commit_payload(&tracker, 3, |group| groups.push(group))
                    .await
                    .map(|()| groups)
            })
        };
        while tracker.lock().unwrap().pending.len() < 3 {
            tokio::task::yield_now().await;
        }
        drop(dropped);

        // The polled commit was queued last but must lead the next group.
        release_tx.send(()).unwrap();
        leader.await.unwrap().unwrap();
        let groups = tokio::time::timeout(Duration::from_secs(2), polled)
            .await
            .expect("an unpolled commit blocked a polled one")
            .unwrap()
            .unwrap();
        assert_eq!(groups, vec![vec![1, 3]]);

        // Its outcome is settled but unobserved, which must not block either.
        tokio::time::timeout(Duration::from_secs(2), commit_payload(&tracker, 4, |_| {}))
            .await
            .expect("an unobserved outcome blocked another commit")
            .unwrap();
        parked.await.unwrap();

        let state = tracker.lock().unwrap();
        assert!(state.pending.is_empty());
        assert!(state.history.is_idle());
    }

    #[tokio::test]
    async fn panicking_leader_settles_followers_and_releases_leadership() {
        let tracker = Arc::new(ConflictTracker::<u32>::default());
        let reader = begin(&tracker);
        tracker.lock().unwrap().publishing = true;
        let follower = park(commit_payload(&tracker, 1, |_| {}));
        tracker.lock().unwrap().publishing = false;

        let leader = {
            let tracker = Arc::clone(&tracker);
            tokio::spawn(
                async move { commit_payload(&tracker, 2, |_| panic!("probe panic")).await },
            )
        };
        assert!(leader.await.unwrap_err().is_panic());

        assert_eq!(
            follower.await.unwrap_err().kind(),
            ErrorKind::CommitOutcomeUnknown
        );
        commit_payload(&tracker, 3, |_| {}).await.unwrap();
        // The panicked group may have applied, so it stays conflict evidence.
        assert!(
            tracker
                .lock()
                .unwrap()
                .has_conflict(reader.revision, &keys(&[b"1"]), &[])
        );
    }

    #[tokio::test]
    async fn next_group_waits_for_followers_to_observe_their_outcomes() {
        let tracker = ConflictTracker::<u32>::default();
        let groups = Mutex::new(Vec::new());
        let commit = |payload| {
            commit_payload(&tracker, payload, |group| {
                groups.lock().unwrap().push(group);
            })
        };
        tracker.lock().unwrap().publishing = true;
        let follower = park(commit(1));
        tracker.lock().unwrap().publishing = false;
        commit(2).await.unwrap();

        // The first caller back does not sync alone while the follower, which
        // is about to return with its next commit, has yet to run.
        let first_back = park(commit(3));
        drop(park(commit(5)));
        follower.await.unwrap();
        let (follower_next, first_back) = tokio::join!(biased; commit(4), first_back);
        first_back.unwrap();
        follower_next.unwrap();
        assert_eq!(*groups.lock().unwrap(), vec![vec![1, 2], vec![3, 4]]);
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
            let mut release_rx = Some(release_rx);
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
                        move |batch| {
                            entered_tx.send(()).unwrap();
                            tokio::task::block_in_place(|| {
                                release_rx.take().unwrap().recv().unwrap();
                            });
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
                        move |batch| publish_fn(&groups, batch),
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn leader_not_at_queue_front_leads_front_then_loops_for_own_commit() {
        let tracker = Arc::new(ConflictTracker::<TestPayload>::default());
        // Pre-populate `pending` with a Solo commit at the front (as if another
        // task enqueued first but has not been polled since), then let a second
        // task run `commit`.
        let first_writer = begin(&tracker);
        let first_rev = first_writer.revision;
        let (first_tx, first_rx) = oneshot::channel();
        {
            let mut state = tracker.lock().unwrap();
            let id = state.next_waiter_id;
            state.next_waiter_id += 1;
            state.pending.push_back(PendingCommit {
                id,
                revision: first_rev,
                protected: BTreeSet::new(),
                protected_ranges: Vec::new(),
                written: key_vec(&[b"solo"]),
                ranges: Vec::new(),
                charged_bytes: 64,
                payload: TestPayload::Solo(1),
                gate: ok_gate(),
                wake: first_tx,
            });
        }
        let mut first_writer = first_writer;
        first_writer.disarm();

        let published = Arc::new(Mutex::new(Vec::<Vec<TestPayload>>::new()));
        let second_writer = begin(&tracker);
        let published_ref = Arc::clone(&published);
        tracker
            .commit(
                second_writer,
                BTreeSet::new(),
                Vec::new(),
                key_vec(&[b"second"]),
                vec![],
                64,
                TestPayload::Group(2),
                ok_gate(),
                move |batch| {
                    published_ref.lock().unwrap().push(batch.payloads);
                    Ok(())
                },
            )
            .await
            .expect("second commit succeeds after leading solo front");

        first_rx
            .await
            .expect("first receives wake")
            .outcome
            .expect("first committed");
        assert_eq!(
            *published.lock().unwrap(),
            vec![vec![TestPayload::Solo(1)], vec![TestPayload::Group(2)]]
        );
        let state = tracker.lock().unwrap();
        assert!(state.pending.is_empty());
        assert!(state.history.is_idle());
    }

    #[tokio::test]
    async fn publish_guard_finish_settles_followers_even_when_mutex_is_poisoned() {
        let tracker = Arc::new(ConflictTracker::<()>::default());
        let mut follower = begin(&tracker);
        let revision = follower.revision;
        follower.disarm();
        let (tx, mut rx) = oneshot::channel();

        let poison_tracker = Arc::clone(&tracker);
        let _ = std::thread::spawn(move || {
            let _guard = poison_tracker.state.lock().unwrap();
            panic!("poison tracker mutex");
        })
        .join();
        assert!(tracker.state.is_poisoned());

        let guard = PublishGuard {
            tracker: &tracker,
            accepted: vec![(revision, Some(tx))],
            written: key_vec(&[b"k"]),
            ranges: Vec::new(),
            finished: false,
        };
        guard.finish(Ok(())).expect("finish preserves outcome");
        assert!(
            rx.try_recv()
                .expect("follower received settlement instead of RecvError")
                .outcome
                .is_ok()
        );
    }
}
