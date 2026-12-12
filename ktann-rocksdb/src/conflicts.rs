//! Adapter-owned read-set conflict validation and leader-follower group commit.
//!
//! The backend contract establishes conflicts only through protected keys:
//! a write transaction aborts exactly when another commit wrote one of its
//! protected keys after its snapshot, and writes never conflict with each
//! other. RocksDB's `OptimisticTransaction` instead validates every written
//! key too, so this adapter uses the native transaction only as a
//! snapshot-isolated read-your-writes buffer and validates commits here.
//!
//! One [`ConflictTracker`] coordinates snapshot registration and commit
//! publication for one adapter instance without holding its mutex across disk
//! I/O. It numbers the namespace's published groups with a private revision:
//!
//! - [`ConflictTracker::begin`] records the current published revision and
//!   registers the writer under the short in-memory lock, then opens the
//!   native RocksDB snapshot outside the lock. Because a group bumps the
//!   revision only after its `write_opt` returns, every commit at or below the
//!   recorded revision is already visible in the snapshot; later commits may
//!   only trigger conservative conflicts, never missed ones.
//! - [`ConflictTracker::commit`] fast-aborts already-conflicting commits and
//!   completes empty-write commits immediately without waiting on an in-flight
//!   sync. Non-empty commits join a leader-follower commit group: while one
//!   leader executes a single synced `write_opt` outside the lock, arriving
//!   commits queue behind it. The next leader validates queued commits in
//!   order against both committed history and earlier accepted commits in the
//!   same group, claims each admitted commit's [`StartGate`], and publishes
//!   one merged native batch in exact validation order so RocksDB apply order
//!   always equals conflict-validation order.
//!
//! Conflict history is retained only while a live writer could still conflict
//! with it and is bounded; a writer older than the retained history aborts
//! rather than commit without complete evidence.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::{Condvar, Mutex, MutexGuard};

use bytes::Bytes;
use ktann::api::{Error, ErrorKind, Result};
use ktann::storage::backend::CommitStart;

use crate::backend::CommitOwnership;

/// Maximum written-key references retained as conflict evidence.
const MAX_HISTORY_KEYS: usize = 100_000;
/// Maximum written-key bytes retained as conflict evidence.
const MAX_HISTORY_BYTES: usize = 8 << 20;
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

/// One validated group of commit payloads in exact conflict-validation order.
pub(crate) struct CommitBatch<P> {
    pub(crate) payloads: Vec<P>,
    pub(crate) total_bytes: usize,
}

/// Coordinates write snapshot registration, conflict validation, and group commit.
pub(crate) struct ConflictTracker<P> {
    state: Mutex<TrackerState<P>>,
    wake: Condvar,
}

impl<P> Default for ConflictTracker<P> {
    fn default() -> Self {
        Self {
            state: Mutex::new(TrackerState::default()),
            wake: Condvar::new(),
        }
    }
}

/// One non-empty commit waiting to be validated and published by a group leader.
struct PendingCommit<P> {
    id: u64,
    revision: u64,
    protected: BTreeSet<Bytes>,
    written: BTreeSet<Bytes>,
    charged_bytes: usize,
    payload: P,
    gate: StartGate,
}

/// Conflict evidence and leader-follower commit queue for one adapter instance.
struct TrackerState<P> {
    /// The revision of the latest published (or possibly published) group.
    revision: u64,
    /// Live writers by snapshot revision.
    writers: BTreeMap<u64, usize>,
    /// The revision of the last retained commit group that wrote each key.
    modified: HashMap<Bytes, u64>,
    /// Retained commit groups in revision order with their written keys.
    history: VecDeque<(u64, Vec<Bytes>)>,
    history_keys: usize,
    history_bytes: usize,
    /// Snapshots older than this revision lack complete conflict evidence.
    conflict_floor: u64,
    /// True while one leader owns native publication (in flight or waking up).
    publishing: bool,
    /// Monotonic waiter identifier for queued commits.
    next_waiter_id: u64,
    /// Non-empty commits awaiting the next group-commit batch.
    pending: VecDeque<PendingCommit<P>>,
    /// Completed follower results awaiting collection.
    completed: HashMap<u64, Result<()>>,
    /// Waiter identifier designated to lead the next group commit.
    next_leader: Option<u64>,
}

impl<P> Default for TrackerState<P> {
    fn default() -> Self {
        Self {
            revision: 0,
            writers: BTreeMap::new(),
            modified: HashMap::new(),
            history: VecDeque::new(),
            history_keys: 0,
            history_bytes: 0,
            conflict_floor: 0,
            publishing: false,
            next_waiter_id: 0,
            pending: VecDeque::new(),
            completed: HashMap::new(),
            next_leader: None,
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

/// Ensures an unwinding panic inside `publish` still records conservative
/// conflict evidence, wakes queued followers with `CommitOutcomeUnknown`, and
/// hands off leadership instead of leaving the tracker wedged.
struct PublishGuard<'tracker, P> {
    tracker: &'tracker ConflictTracker<P>,
    leader_id: u64,
    accepted: Vec<(u64, u64)>,
    written: Vec<Bytes>,
    finished: bool,
}

impl<P> PublishGuard<'_, P> {
    fn finish(mut self, outcome: Result<()>) -> Result<()> {
        self.finished = true;
        let accepted = std::mem::take(&mut self.accepted);
        let written = std::mem::take(&mut self.written);
        let mut state = self.tracker.lock()?;
        // A commit of unknown outcome may have applied, so its writes stay
        // conflict evidence; a definite failure applied nothing.
        let maybe_applied = !outcome
            .as_ref()
            .is_err_and(|error| error.kind() != ErrorKind::CommitOutcomeUnknown);
        if maybe_applied {
            state.record(written);
        }
        for (id, revision) in accepted {
            state.release(revision);
            if id != self.leader_id {
                state
                    .completed
                    .insert(id, clone_outcome_for_follower(&outcome));
            }
        }
        state.handoff_leadership();
        drop(state);
        self.tracker.wake.notify_all();
        outcome
    }
}

impl<P> Drop for PublishGuard<'_, P> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let mut state = self
            .tracker
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.record(std::mem::take(&mut self.written));
        for (id, revision) in std::mem::take(&mut self.accepted) {
            // The leader's own `WriterSnapshot` is unwinding on this stack and
            // will release its revision on drop; release every follower here.
            if id != self.leader_id {
                state.release(revision);
                state
                    .completed
                    .insert(id, Err(Error::new(ErrorKind::CommitOutcomeUnknown)));
            }
        }
        state.handoff_leadership();
        drop(state);
        self.tracker.wake.notify_all();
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

    /// Registers a writer at the current published revision under the short
    /// tracker lock, then creates its native snapshot with `open` outside the
    /// lock.
    ///
    /// Reading the published revision before opening the snapshot guarantees
    /// the snapshot observes every commit at or below `writer.revision` while
    /// never blocking `begin` on an in-flight commit sync.
    pub(crate) fn begin<T>(&self, open: impl FnOnce() -> T) -> Result<(T, WriterSnapshot<'_, P>)> {
        let revision = {
            let mut state = self.lock()?;
            let revision = state.revision;
            *state.writers.entry(revision).or_default() += 1;
            revision
        };
        let writer = WriterSnapshot {
            tracker: self,
            revision,
            released: false,
        };
        let opened = open();
        Ok((opened, writer))
    }

    /// Validates `protected` against commits after `writer`'s snapshot and
    /// publishes non-empty writes through a leader-follower commit group.
    ///
    /// Consumes `writer` and releases its conflict-history registration before
    /// returning. Conflicting commits return `RetryableAbort` without calling
    /// `publish`. Empty-write commits validate and invoke `gate` immediately
    /// without waiting for an in-flight publish. A publication of unknown
    /// outcome records its writes conservatively so later protected writers
    /// still conflict; a definite failure records nothing.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal seam carrying transaction commit metadata and publication callback"
    )]
    pub(crate) fn commit(
        &self,
        mut writer: WriterSnapshot<'_, P>,
        protected: BTreeSet<Bytes>,
        written: BTreeSet<Bytes>,
        charged_bytes: usize,
        payload: P,
        gate: StartGate,
        publish: impl FnOnce(CommitBatch<P>) -> Result<()>,
    ) -> Result<()> {
        let mut state = self.lock()?;
        if gate.is_cancelled() {
            state.release(writer.revision);
            writer.disarm();
            return Err(Error::new(ErrorKind::Cancelled));
        }
        if state.has_conflict(writer.revision, &protected) {
            state.release(writer.revision);
            writer.disarm();
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        if written.is_empty() {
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
        state.pending.push_back(PendingCommit {
            id: my_id,
            revision: writer.revision,
            protected,
            written,
            charged_bytes,
            payload,
            gate,
        });

        if !state.publishing {
            state.publishing = true;
            return self.lead_group(state, &mut writer, my_id, publish);
        }

        loop {
            if let Some(result) = state.completed.remove(&my_id) {
                writer.disarm();
                return result;
            }
            if state.next_leader == Some(my_id) {
                state.next_leader = None;
                return self.lead_group(state, &mut writer, my_id, publish);
            }
            state = self
                .wake
                .wait(state)
                .map_err(|_| Error::new(ErrorKind::Backend))?;
        }
    }

    /// Leads one group-commit batch starting with `leader_id` at the head of
    /// `state.pending`, publishing outside the tracker lock.
    fn lead_group(
        &self,
        mut state: MutexGuard<'_, TrackerState<P>>,
        writer: &mut WriterSnapshot<'_, P>,
        leader_id: u64,
        publish: impl FnOnce(CommitBatch<P>) -> Result<()>,
    ) -> Result<()> {
        let Some(first) = state.pending.pop_front() else {
            state.release(writer.revision);
            writer.disarm();
            state.handoff_leadership();
            drop(state);
            self.wake.notify_all();
            return Err(Error::new(ErrorKind::Backend));
        };
        debug_assert_eq!(first.id, leader_id);

        // If the leader itself now conflicts or was cancelled while waiting,
        // hand leadership to the next waiter immediately instead of making the
        // aborted caller wait for other transactions' sync.
        if state.has_conflict(first.revision, &first.protected) {
            state.release(first.revision);
            writer.disarm();
            state.handoff_leadership();
            drop(state);
            self.wake.notify_all();
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        if let Err(error) = first.gate.begin() {
            state.release(first.revision);
            writer.disarm();
            state.handoff_leadership();
            drop(state);
            self.wake.notify_all();
            return Err(error);
        }

        let mut accepted = vec![(first.id, first.revision)];
        let mut payloads = vec![first.payload];
        let mut total_bytes = first.charged_bytes;
        let mut rejected_any = false;

        let written: Vec<Bytes> = if state.pending.is_empty() {
            first.written.into_iter().collect()
        } else {
            let mut group_written: HashSet<Bytes> = first.written.into_iter().collect();
            while let Some(front) = state.pending.front() {
                if total_bytes.saturating_add(front.charged_bytes) > MAX_GROUP_COMMIT_BYTES {
                    break;
                }
                let Some(candidate) = state.pending.pop_front() else {
                    break;
                };
                if state.has_conflict_with_group(
                    candidate.revision,
                    &candidate.protected,
                    &group_written,
                ) {
                    state.release(candidate.revision);
                    state
                        .completed
                        .insert(candidate.id, Err(Error::new(ErrorKind::RetryableAbort)));
                    rejected_any = true;
                    continue;
                }
                if let Err(error) = candidate.gate.begin() {
                    state.release(candidate.revision);
                    state.completed.insert(candidate.id, Err(error));
                    rejected_any = true;
                    continue;
                }
                total_bytes = total_bytes.saturating_add(candidate.charged_bytes);
                group_written.extend(candidate.written);
                accepted.push((candidate.id, candidate.revision));
                payloads.push(candidate.payload);
            }
            group_written.into_iter().collect()
        };

        let guard = PublishGuard {
            tracker: self,
            leader_id,
            accepted,
            written,
            finished: false,
        };
        drop(state);
        if rejected_any {
            // Wake followers that already aborted or cancelled so they do not
            // wait behind this group's native sync.
            self.wake.notify_all();
        }

        let outcome = publish(CommitBatch {
            payloads,
            total_bytes,
        });
        let result = guard.finish(outcome);
        writer.disarm();
        result
    }
}

impl<P> TrackerState<P> {
    fn has_conflict(&self, revision: u64, protected: &BTreeSet<Bytes>) -> bool {
        !protected.is_empty()
            && (revision < self.conflict_floor
                || protected.iter().any(|key| {
                    self.modified
                        .get(key)
                        .is_some_and(|&written_rev| written_rev > revision)
                }))
    }

    fn has_conflict_with_group(
        &self,
        revision: u64,
        protected: &BTreeSet<Bytes>,
        group_written: &HashSet<Bytes>,
    ) -> bool {
        !protected.is_empty()
            && (revision < self.conflict_floor
                || protected.iter().any(|key| {
                    group_written.contains(key)
                        || self
                            .modified
                            .get(key)
                            .is_some_and(|&written_rev| written_rev > revision)
                }))
    }

    fn handoff_leadership(&mut self) {
        if let Some(next) = self.pending.front() {
            self.next_leader = Some(next.id);
        } else {
            self.publishing = false;
        }
    }

    fn release(&mut self, revision: u64) {
        if let Some(count) = self.writers.get_mut(&revision) {
            *count -= 1;
            if *count == 0 {
                self.writers.remove(&revision);
            }
        }
        self.prune();
    }

    /// Records one (possibly) published group's `written` keys at a fresh
    /// revision, so every earlier live writer's snapshot precedes it.
    fn record(&mut self, keys: Vec<Bytes>) {
        if keys.is_empty() {
            return;
        }
        self.revision += 1;
        let revision = self.revision;
        for key in &keys {
            self.modified.insert(key.clone(), revision);
        }
        self.history_keys += keys.len();
        self.history_bytes += keys.iter().map(Bytes::len).sum::<usize>();
        self.history.push_back((revision, keys));
        self.prune();
    }

    /// Drops evidence no live writer can conflict with, then evicts the
    /// oldest commits beyond the retention bound, raising the conflict floor.
    fn prune(&mut self) {
        let oldest_writer = self.writers.keys().next().copied();
        while let Some(&(revision, _)) = self.history.front() {
            let obsolete = oldest_writer.is_none_or(|oldest| revision <= oldest);
            let over_budget =
                self.history_keys > MAX_HISTORY_KEYS || self.history_bytes > MAX_HISTORY_BYTES;
            if !obsolete && !over_budget {
                break;
            }
            let Some((revision, keys)) = self.history.pop_front() else {
                break;
            };
            if !obsolete {
                self.conflict_floor = self.conflict_floor.max(revision);
            }
            self.history_keys -= keys.len();
            self.history_bytes -= keys.iter().map(Bytes::len).sum::<usize>();
            for key in keys {
                if self.modified.get(&key) == Some(&revision) {
                    self.modified.remove(&key);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, mpsc};
    use std::thread;
    use std::time::Duration;

    use super::*;

    fn keys(keys: &[&'static [u8]]) -> BTreeSet<Bytes> {
        keys.iter().map(|key| Bytes::from_static(key)).collect()
    }

    fn begin<P>(tracker: &ConflictTracker<P>) -> WriterSnapshot<'_, P> {
        tracker.begin(|| ()).unwrap().1
    }

    fn ok_gate() -> StartGate {
        StartGate::Custom(Box::new(|| Ok(())))
    }

    fn cancel_gate() -> StartGate {
        StartGate::Custom(Box::new(|| Err(Error::new(ErrorKind::Cancelled))))
    }

    /// Commits `writer` with unit payload, releasing it before returning.
    fn commit(
        writer: WriterSnapshot<'_, ()>,
        protected: &BTreeSet<Bytes>,
        written: BTreeSet<Bytes>,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        writer.tracker.commit(
            writer,
            protected.clone(),
            written,
            64,
            (),
            ok_gate(),
            |_| publish(),
        )
    }

    #[test]
    fn only_protected_keys_written_after_the_snapshot_conflict() {
        let tracker = ConflictTracker::<()>::default();
        let first = begin(&tracker);
        let second = begin(&tracker);
        let third = begin(&tracker);
        commit(first, &BTreeSet::new(), keys(&[b"a", b"b"]), || Ok(())).unwrap();
        // Blind writes to the same key never conflict.
        commit(second, &BTreeSet::new(), keys(&[b"a"]), || Ok(())).unwrap();
        let error = commit(third, &keys(&[b"b"]), keys(&[b"c"]), || Ok(())).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::RetryableAbort);
        // A later snapshot observes those commits and does not conflict.
        let fourth = begin(&tracker);
        commit(fourth, &keys(&[b"a", b"b"]), keys(&[b"d"]), || Ok(())).unwrap();
        let state = tracker.lock().unwrap();
        assert!(state.writers.is_empty());
        assert!(state.history.is_empty() && state.modified.is_empty());
    }

    #[test]
    fn unknown_outcomes_stay_conflict_evidence_and_definite_failures_do_not() {
        let tracker = ConflictTracker::<()>::default();
        let failed = begin(&tracker);
        let unknown = begin(&tracker);
        let also_unknown = begin(&tracker);
        let reader = begin(&tracker);
        let error = commit(failed, &BTreeSet::new(), keys(&[b"a"]), || {
            Err(Error::new(ErrorKind::Backend))
        })
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Backend);
        // Two consecutive unknown outcomes may each have applied; neither may
        // be pruned while a writer that began before them is live.
        for (writer, key) in [(unknown, b"b" as &'static [u8]), (also_unknown, b"c")] {
            let error = commit(writer, &BTreeSet::new(), keys(&[key]), || {
                Err(Error::new(ErrorKind::CommitOutcomeUnknown))
            })
            .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::CommitOutcomeUnknown);
        }
        // Releasing an unrelated writer prunes history, but `reader` is live.
        drop(begin(&tracker));
        let state = tracker.lock().unwrap();
        assert!(state.modified.contains_key(&b"b"[..]) && state.modified.contains_key(&b"c"[..]));
        drop(state);
        let error = commit(reader, &keys(&[b"c"]), BTreeSet::new(), || Ok(())).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::RetryableAbort);
        // The definitely failed write applied nothing, so it conflicts with no
        // one, and later snapshots observe the unknown outcomes.
        let later = begin(&tracker);
        commit(
            later,
            &keys(&[b"a", b"b", b"c"]),
            BTreeSet::new(),
            || Ok(()),
        )
        .unwrap();
    }

    #[test]
    fn evicted_history_aborts_protected_writers_older_than_the_floor() {
        let tracker = ConflictTracker::<()>::default();
        let old = begin(&tracker);
        for chunk in 0..(MAX_HISTORY_KEYS / 1_000 + 1) {
            let writer = begin(&tracker);
            let written = (0..1_000)
                .map(|index| Bytes::from(format!("{chunk}-{index}")))
                .collect();
            commit(writer, &BTreeSet::new(), written, || Ok(())).unwrap();
        }
        let error = commit(old, &keys(&[b"unrelated"]), BTreeSet::new(), || Ok(())).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::RetryableAbort);
    }

    #[test]
    fn concurrent_commits_coalesce_in_order_and_begin_does_not_block_on_publish() {
        let tracker = Arc::new(ConflictTracker::<u32>::default());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let published_groups = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));

        let leader = {
            let tracker = Arc::clone(&tracker);
            let published_groups = Arc::clone(&published_groups);
            thread::spawn(move || {
                let writer = begin(&tracker);
                tracker
                    .commit(
                        writer,
                        BTreeSet::new(),
                        keys(&[b"k0"]),
                        64,
                        0,
                        ok_gate(),
                        |batch| {
                            published_groups.lock().unwrap().push(batch.payloads);
                            entered_tx.send(()).unwrap();
                            release_rx.recv().unwrap();
                            Ok(())
                        },
                    )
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

        // Queue four commits behind the in-flight leader:
        // - #1 writes `k1` (admitted)
        // - #2 protects `k1` and writes `k2` (conflicts with #1 in the same group!)
        // - #3 blind-writes `k1` and `k3` (admitted after #1, in order)
        // - #4 is cancelled at its start gate (excluded from publish)
        struct QueuedSpec {
            id: u32,
            protected: &'static [&'static [u8]],
            written: &'static [&'static [u8]],
            cancel: bool,
        }

        let mut handles = Vec::new();
        let specs = [
            QueuedSpec {
                id: 1,
                protected: &[],
                written: &[b"k1"],
                cancel: false,
            },
            QueuedSpec {
                id: 2,
                protected: &[b"k1"],
                written: &[b"k2"],
                cancel: false,
            },
            QueuedSpec {
                id: 3,
                protected: &[],
                written: &[b"k1", b"k3"],
                cancel: false,
            },
            QueuedSpec {
                id: 4,
                protected: &[],
                written: &[b"k4"],
                cancel: true,
            },
        ];
        for (idx, spec) in specs.into_iter().enumerate() {
            let worker_tracker = Arc::clone(&tracker);
            let published_groups = Arc::clone(&published_groups);
            handles.push(thread::spawn(move || {
                let writer = begin(&worker_tracker);
                let gate = if spec.cancel {
                    cancel_gate()
                } else {
                    ok_gate()
                };
                worker_tracker.commit(
                    writer,
                    keys(spec.protected),
                    keys(spec.written),
                    64,
                    spec.id,
                    gate,
                    move |batch| {
                        published_groups.lock().unwrap().push(batch.payloads);
                        Ok(())
                    },
                )
            }));
            // Wait until this waiter is enqueued in deterministic order.
            let expected_len = idx + 1;
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while tracker.lock().unwrap().pending.len() < expected_len {
                assert!(
                    std::time::Instant::now() < deadline,
                    "waiter {} failed to enqueue",
                    spec.id,
                );
                thread::yield_now();
            }
        }

        // Release the first leader so the queued group runs together.
        release_tx.send(()).unwrap();
        leader.join().unwrap();

        let results: Vec<Result<()>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(results[0].is_ok(), "commit #1 succeeds");
        assert_eq!(
            results[1].as_ref().unwrap_err().kind(),
            ErrorKind::RetryableAbort,
            "commit #2 conflicts with commit #1 in the same group"
        );
        assert!(results[2].is_ok(), "commit #3 blind-writes after #1");
        assert_eq!(
            results[3].as_ref().unwrap_err().kind(),
            ErrorKind::Cancelled,
            "commit #4 cancelled at start gate"
        );

        let groups = published_groups.lock().unwrap();
        assert_eq!(
            *groups,
            vec![vec![0], vec![1, 3]],
            "queued commits #1 and #3 coalesce into one ordered publish call"
        );
        let state = tracker.lock().unwrap();
        assert!(state.writers.is_empty());
        assert!(state.completed.is_empty());
        assert!(!state.publishing);
    }

    #[test]
    fn group_commit_respects_byte_budget_and_splits_batches() {
        let tracker = Arc::new(ConflictTracker::<u32>::default());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let publish_calls = Arc::new(AtomicUsize::new(0));
        let batches = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));

        let leader = {
            let tracker = Arc::clone(&tracker);
            let publish_calls = Arc::clone(&publish_calls);
            let batches = Arc::clone(&batches);
            thread::spawn(move || {
                let writer = begin(&tracker);
                tracker
                    .commit(
                        writer,
                        BTreeSet::new(),
                        keys(&[b"seed"]),
                        1024,
                        0,
                        ok_gate(),
                        |batch| {
                            publish_calls.fetch_add(1, Ordering::SeqCst);
                            batches.lock().unwrap().push(batch.payloads);
                            entered_tx.send(()).unwrap();
                            release_rx.recv().unwrap();
                            Ok(())
                        },
                    )
                    .unwrap();
            })
        };
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // Two 10 MiB commits exceed MAX_GROUP_COMMIT_BYTES (16 MiB) together,
        // so they must publish in two separate batches while each still runs.
        let mut handles = Vec::new();
        for (idx, id) in [1_u32, 2].into_iter().enumerate() {
            let worker_tracker = Arc::clone(&tracker);
            let publish_calls = Arc::clone(&publish_calls);
            let batches = Arc::clone(&batches);
            handles.push(thread::spawn(move || {
                let writer = begin(&worker_tracker);
                let key = Bytes::from(format!("big-{id}"));
                let mut written = BTreeSet::new();
                written.insert(key);
                worker_tracker
                    .commit(
                        writer,
                        BTreeSet::new(),
                        written,
                        10 << 20,
                        id,
                        ok_gate(),
                        |batch| {
                            publish_calls.fetch_add(1, Ordering::SeqCst);
                            batches.lock().unwrap().push(batch.payloads);
                            Ok(())
                        },
                    )
                    .unwrap();
            }));
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while tracker.lock().unwrap().pending.len() < idx + 1 {
                assert!(std::time::Instant::now() < deadline);
                thread::yield_now();
            }
        }

        release_tx.send(()).unwrap();
        leader.join().unwrap();
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(publish_calls.load(Ordering::SeqCst), 3);
        assert_eq!(*batches.lock().unwrap(), vec![vec![0], vec![1], vec![2]]);
    }

    #[test]
    fn leader_panic_in_publish_wakes_followers_and_preserves_tracker_liveness() {
        let tracker = Arc::new(ConflictTracker::<u32>::default());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let pre_panic_reader = begin(&tracker);

        // First commit blocks in publish so two commits coalesce in batch #2.
        let blocker = {
            let tracker = Arc::clone(&tracker);
            thread::spawn(move || {
                let writer = begin(&tracker);
                tracker
                    .commit(
                        writer,
                        BTreeSet::new(),
                        keys(&[b"b0"]),
                        64,
                        0,
                        ok_gate(),
                        |_| {
                            entered_tx.send(()).unwrap();
                            release_rx.recv().unwrap();
                            Ok(())
                        },
                    )
                    .unwrap();
            })
        };
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let barrier = Arc::new(Barrier::new(2));
        let panicking_leader = {
            let tracker = Arc::clone(&tracker);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                let writer = begin(&tracker);
                barrier.wait();
                tracker.commit(
                    writer,
                    BTreeSet::new(),
                    keys(&[b"p1"]),
                    64,
                    1,
                    ok_gate(),
                    |batch| {
                        assert_eq!(batch.payloads, vec![1, 2]);
                        panic!("simulated publish panic");
                    },
                )
            })
        };

        // Wait for `panicking_leader` to enter `pending` first, then queue follower #2.
        barrier.wait();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while tracker.lock().unwrap().pending.is_empty() {
            assert!(std::time::Instant::now() < deadline);
            thread::yield_now();
        }

        let follower = {
            let tracker = Arc::clone(&tracker);
            thread::spawn(move || {
                let writer = begin(&tracker);
                tracker.commit(
                    writer,
                    BTreeSet::new(),
                    keys(&[b"p2"]),
                    64,
                    2,
                    ok_gate(),
                    |_| unreachable!("follower should be batched into leader #1"),
                )
            })
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while tracker.lock().unwrap().pending.len() < 2 {
            assert!(std::time::Instant::now() < deadline);
            thread::yield_now();
        }

        release_tx.send(()).unwrap();
        blocker.join().unwrap();
        assert!(panicking_leader.join().is_err(), "leader panicked");
        let follower_err = follower
            .join()
            .unwrap()
            .expect_err("follower receives CommitOutcomeUnknown on leader panic");
        assert_eq!(follower_err.kind(), ErrorKind::CommitOutcomeUnknown);

        // Both p1 and p2 remain conservative conflict evidence for earlier readers.
        let reader_err = tracker
            .commit(
                pre_panic_reader,
                keys(&[b"p2"]),
                BTreeSet::new(),
                0,
                99,
                ok_gate(),
                |_| Ok(()),
            )
            .unwrap_err();
        assert_eq!(reader_err.kind(), ErrorKind::RetryableAbort);

        // Subsequent commits keep making progress normally.
        let after = begin(&tracker);
        tracker
            .commit(
                after,
                keys(&[b"p1", b"p2"]),
                keys(&[b"ok"]),
                64,
                3,
                ok_gate(),
                |_| Ok(()),
            )
            .unwrap();
        let state = tracker.lock().unwrap();
        assert!(state.writers.is_empty());
        assert!(!state.publishing);
    }
}
