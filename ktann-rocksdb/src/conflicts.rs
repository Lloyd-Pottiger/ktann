//! Adapter-owned read-set conflict validation.
//!
//! The backend contract establishes conflicts only through protected keys:
//! a write transaction aborts exactly when another commit wrote one of its
//! protected keys after its snapshot, and writes never conflict with each
//! other. RocksDB's `OptimisticTransaction` instead validates every written
//! key too, so this adapter uses the native transaction only as a
//! snapshot-isolated read-your-writes buffer and validates commits here.
//!
//! One [`ConflictTracker`] serializes snapshot registration and commit
//! publication for one adapter instance. It numbers the namespace's commits
//! with a private revision: under its lock a writer opens its native snapshot
//! and records the current revision, and a commit checks each protected key's
//! last write revision, publishes its write batch, advances the revision, and
//! records it for every written key. Because every write to the adapter's
//! namespace goes through this lock, a snapshot observes exactly the commits
//! at or below its revision, independent of the database's global sequence
//! number (which other namespaces advance and a failed write may leave
//! unchanged). Conflict history is retained only while a live writer could
//! still conflict with it and is bounded; a writer older than the retained
//! history aborts rather than commit without complete evidence.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Mutex, MutexGuard};

use bytes::Bytes;
use ktann::api::{Error, ErrorKind, Result};

/// Maximum written-key references retained as conflict evidence.
const MAX_HISTORY_KEYS: usize = 100_000;
/// Maximum written-key bytes retained as conflict evidence.
const MAX_HISTORY_BYTES: usize = 8 << 20;

/// Serializes write snapshot registration and commit validation.
#[derive(Default)]
pub(crate) struct ConflictTracker {
    state: Mutex<TrackerState>,
}

/// Conflict evidence retained for live writers.
#[derive(Default)]
struct TrackerState {
    /// The revision of the latest published (or possibly published) commit.
    revision: u64,
    /// Live writers by snapshot revision.
    writers: BTreeMap<u64, usize>,
    /// The revision of the last retained commit that wrote each key.
    modified: HashMap<Bytes, u64>,
    /// Retained commits in revision order with their written keys.
    history: VecDeque<(u64, Vec<Bytes>)>,
    history_keys: usize,
    history_bytes: usize,
    /// Snapshots older than this revision lack complete conflict evidence.
    conflict_floor: u64,
}

/// One registered writer's snapshot revision.
///
/// The registration keeps conflict history after `revision` retained and is
/// released when this guard drops, whether or not the writer committed.
/// Dropping takes the tracker lock, so drop it only on a native worker thread.
pub(crate) struct WriterSnapshot<'tracker> {
    tracker: &'tracker ConflictTracker,
    revision: u64,
}

impl Drop for WriterSnapshot<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.tracker.state.lock() {
            state.release(self.revision);
        }
    }
}

impl ConflictTracker {
    fn lock(&self) -> Result<MutexGuard<'_, TrackerState>> {
        self.state
            .lock()
            .map_err(|_| Error::new(ErrorKind::Backend))
    }

    /// Registers a writer whose native snapshot is created by `open` under the
    /// tracker lock, returning that snapshot and the revision it observes.
    pub(crate) fn begin<T>(&self, open: impl FnOnce() -> T) -> Result<(T, WriterSnapshot<'_>)> {
        let mut state = self.lock()?;
        let opened = open();
        let revision = state.revision;
        *state.writers.entry(revision).or_default() += 1;
        Ok((
            opened,
            WriterSnapshot {
                tracker: self,
                revision,
            },
        ))
    }

    /// Validates `protected` against commits after `writer`'s snapshot and,
    /// when no conflict exists, runs `publish` and records `written` at the
    /// next revision, all under the tracker lock.
    ///
    /// Returns `RetryableAbort` without calling `publish` on a conflict. A
    /// publication of unknown outcome is still recorded, so later protected
    /// writers stay conservative. The caller releases `writer` by dropping it.
    pub(crate) fn commit(
        &self,
        writer: &WriterSnapshot<'_>,
        protected: &BTreeSet<Bytes>,
        written: BTreeSet<Bytes>,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let mut state = self.lock()?;
        let conflict = !protected.is_empty()
            && (writer.revision < state.conflict_floor
                || protected.iter().any(|key| {
                    state
                        .modified
                        .get(key)
                        .is_some_and(|&revision| revision > writer.revision)
                }));
        if conflict {
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        let published = publish();
        // A commit of unknown outcome may have applied, so its writes stay
        // conflict evidence; a definite failure applied nothing.
        if !published
            .as_ref()
            .is_err_and(|error| error.kind() != ErrorKind::CommitOutcomeUnknown)
        {
            state.record(written);
        }
        published
    }
}

impl TrackerState {
    fn release(&mut self, revision: u64) {
        if let Some(count) = self.writers.get_mut(&revision) {
            *count -= 1;
            if *count == 0 {
                self.writers.remove(&revision);
            }
        }
        self.prune();
    }

    /// Records one (possibly) published commit's `written` keys at a fresh
    /// revision, so every live writer's snapshot precedes it.
    fn record(&mut self, written: BTreeSet<Bytes>) {
        if written.is_empty() {
            return;
        }
        self.revision += 1;
        let revision = self.revision;
        let keys: Vec<Bytes> = written.into_iter().collect();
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
    use super::*;

    fn keys(keys: &[&'static [u8]]) -> BTreeSet<Bytes> {
        keys.iter().map(|key| Bytes::from_static(key)).collect()
    }

    fn begin(tracker: &ConflictTracker) -> WriterSnapshot<'_> {
        tracker.begin(|| ()).unwrap().1
    }

    /// Commits `writer` and then releases it, as the write actor does.
    fn commit(
        writer: WriterSnapshot<'_>,
        protected: &BTreeSet<Bytes>,
        written: BTreeSet<Bytes>,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        writer.tracker.commit(&writer, protected, written, publish)
    }

    #[test]
    fn only_protected_keys_written_after_the_snapshot_conflict() {
        let tracker = ConflictTracker::default();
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
        let tracker = ConflictTracker::default();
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
        let tracker = ConflictTracker::default();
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
}
