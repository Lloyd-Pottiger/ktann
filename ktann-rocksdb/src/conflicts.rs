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
//! publication for one adapter instance. Under its lock a writer records the
//! database sequence number its snapshot observes; a commit then checks each
//! protected key's last committed write sequence, publishes its write batch,
//! and records the new sequence for every written key. Because every write to
//! the adapter's namespace goes through this lock, a snapshot sequence and the
//! recorded write sequences are totally ordered. Conflict history is retained
//! only while a live writer could still conflict with it and is bounded; a
//! writer older than the retained history aborts rather than commit without
//! complete evidence.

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
    /// Live writers by snapshot sequence.
    writers: BTreeMap<u64, usize>,
    /// The sequence of the last retained commit that wrote each key.
    modified: HashMap<Bytes, u64>,
    /// Retained commits in sequence order with their written keys.
    history: VecDeque<(u64, Vec<Bytes>)>,
    history_keys: usize,
    history_bytes: usize,
    /// Snapshots older than this sequence lack complete conflict evidence.
    conflict_floor: u64,
}

/// One registered writer's snapshot; release it with [`ConflictTracker::release`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct WriterSnapshot {
    sequence: u64,
}

impl ConflictTracker {
    fn lock(&self) -> Result<MutexGuard<'_, TrackerState>> {
        self.state
            .lock()
            .map_err(|_| Error::new(ErrorKind::Backend))
    }

    /// Registers a writer whose native snapshot is created by `open` under the
    /// tracker lock, returning that snapshot and the sequence it observes.
    pub(crate) fn begin<T>(
        &self,
        latest_sequence: impl Fn() -> u64,
        open: impl FnOnce() -> T,
    ) -> Result<(T, WriterSnapshot)> {
        let mut state = self.lock()?;
        let opened = open();
        let sequence = latest_sequence();
        *state.writers.entry(sequence).or_default() += 1;
        Ok((opened, WriterSnapshot { sequence }))
    }

    /// Releases a writer that will not commit (or already committed).
    pub(crate) fn release(&self, writer: WriterSnapshot) {
        if let Ok(mut state) = self.state.lock() {
            state.release(writer.sequence);
        }
    }

    /// Validates `protected` against commits after `writer`'s snapshot and,
    /// when no conflict exists, runs `publish` and records `written` at the
    /// resulting sequence, all under the tracker lock.
    ///
    /// Returns `RetryableAbort` without calling `publish` on a conflict. A
    /// publication of unknown outcome is still recorded, so later protected
    /// writers stay conservative. The writer is released in every case.
    pub(crate) fn commit(
        &self,
        writer: WriterSnapshot,
        protected: &BTreeSet<Bytes>,
        written: BTreeSet<Bytes>,
        latest_sequence: impl Fn() -> u64,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let mut state = self.lock()?;
        let conflict = !protected.is_empty()
            && (writer.sequence < state.conflict_floor
                || protected.iter().any(|key| {
                    state
                        .modified
                        .get(key)
                        .is_some_and(|&sequence| sequence > writer.sequence)
                }));
        let result = if conflict {
            Err(Error::new(ErrorKind::RetryableAbort))
        } else {
            let published = publish();
            // A commit of unknown outcome may have applied, so its writes stay
            // conflict evidence; a definite failure applied nothing.
            if !published
                .as_ref()
                .is_err_and(|error| error.kind() != ErrorKind::CommitOutcomeUnknown)
            {
                state.record(latest_sequence(), written);
            }
            published
        };
        state.release(writer.sequence);
        result
    }
}

impl TrackerState {
    fn release(&mut self, sequence: u64) {
        if let Some(count) = self.writers.get_mut(&sequence) {
            *count -= 1;
            if *count == 0 {
                self.writers.remove(&sequence);
            }
        }
        self.prune();
    }

    fn record(&mut self, sequence: u64, written: BTreeSet<Bytes>) {
        if written.is_empty() {
            return;
        }
        let keys: Vec<Bytes> = written.into_iter().collect();
        for key in &keys {
            self.modified.insert(key.clone(), sequence);
        }
        self.history_keys += keys.len();
        self.history_bytes += keys.iter().map(Bytes::len).sum::<usize>();
        self.history.push_back((sequence, keys));
        self.prune();
    }

    /// Drops evidence no live writer can conflict with, then evicts the
    /// oldest commits beyond the retention bound, raising the conflict floor.
    fn prune(&mut self) {
        let oldest_writer = self.writers.keys().next().copied();
        while let Some(&(sequence, _)) = self.history.front() {
            let obsolete = oldest_writer.is_none_or(|oldest| sequence <= oldest);
            let over_budget =
                self.history_keys > MAX_HISTORY_KEYS || self.history_bytes > MAX_HISTORY_BYTES;
            if !obsolete && !over_budget {
                break;
            }
            let Some((sequence, keys)) = self.history.pop_front() else {
                break;
            };
            if !obsolete {
                self.conflict_floor = self.conflict_floor.max(sequence);
            }
            self.history_keys -= keys.len();
            self.history_bytes -= keys.iter().map(Bytes::len).sum::<usize>();
            for key in keys {
                if self.modified.get(&key) == Some(&sequence) {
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

    #[test]
    fn only_protected_keys_written_after_the_snapshot_conflict() {
        let tracker = ConflictTracker::default();
        let ((), first) = tracker.begin(|| 10, || ()).unwrap();
        let ((), second) = tracker.begin(|| 10, || ()).unwrap();
        let ((), third) = tracker.begin(|| 10, || ()).unwrap();
        tracker
            .commit(
                first,
                &BTreeSet::new(),
                keys(&[b"a", b"b"]),
                || 11,
                || Ok(()),
            )
            .unwrap();
        // Blind writes to the same key never conflict.
        tracker
            .commit(second, &BTreeSet::new(), keys(&[b"a"]), || 12, || Ok(()))
            .unwrap();
        let error = tracker
            .commit(third, &keys(&[b"b"]), keys(&[b"c"]), || 13, || Ok(()))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::RetryableAbort);
        // A later snapshot observes those commits and does not conflict.
        let ((), fourth) = tracker.begin(|| 12, || ()).unwrap();
        tracker
            .commit(
                fourth,
                &keys(&[b"a", b"b"]),
                keys(&[b"d"]),
                || 13,
                || Ok(()),
            )
            .unwrap();
        let state = tracker.lock().unwrap();
        assert!(state.writers.is_empty());
        assert!(state.history.is_empty() && state.modified.is_empty());
    }

    #[test]
    fn evicted_history_aborts_protected_writers_older_than_the_floor() {
        let tracker = ConflictTracker::default();
        let ((), old) = tracker.begin(|| 1, || ()).unwrap();
        let mut sequence = 1;
        for chunk in 0..(MAX_HISTORY_KEYS / 1_000 + 1) {
            let ((), writer) = tracker.begin(|| sequence, || ()).unwrap();
            let written = (0..1_000)
                .map(|index| Bytes::from(format!("{chunk}-{index}")))
                .collect();
            sequence += 1;
            tracker
                .commit(writer, &BTreeSet::new(), written, || sequence, || Ok(()))
                .unwrap();
        }
        let error = tracker
            .commit(
                old,
                &keys(&[b"unrelated"]),
                BTreeSet::new(),
                || sequence,
                || Ok(()),
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::RetryableAbort);
    }
}
