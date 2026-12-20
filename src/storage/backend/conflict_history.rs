//! In-process optimistic conflict evidence shared by the embedded adapters.
//!
//! RocksDB and Memory validate protected keys themselves rather than through a
//! native resolver. [`ConflictHistory`] owns that validation's state: the
//! published revision, live writer snapshots, and the written keys and ranges
//! of every commit a live writer could still conflict with. Each adapter keeps
//! its own locking and publication; only the evidence and its bounds live here.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use bytes::Bytes;

use crate::storage::keys::KeyRange;

/// Maximum written-key and range-endpoint references retained as evidence.
const MAX_HISTORY_KEYS: usize = 100_000;
/// Maximum written-key and range-endpoint bytes retained as evidence.
const MAX_HISTORY_BYTES: usize = 8 << 20;

/// Bounded conflict evidence for one adapter instance's write transactions.
///
/// A writer [registers](Self::register) at the current revision before it
/// opens its snapshot and must later [`release`](Self::release) that revision
/// exactly once. Each published commit is [recorded](Self::record) at a fresh
/// revision with its written keys and ranges (cleared ranges or sorted put
/// runs, every key of which counts as written). A writer conflicts when a
/// commit after its revision wrote or covered one of its protected keys, or
/// wrote a key or range overlapping one of its protected ranges.
///
/// Evidence is retained only while a live writer could still conflict with
/// it, and at most 100,000 key and range-endpoint references or 8 MiB of their
/// bytes. Evicting evidence a live writer still needs raises a conflict floor:
/// such a writer then conflicts rather than commit without complete evidence.
pub struct ConflictHistory {
    /// The revision of the latest recorded commit.
    revision: u64,
    /// The latest recorded revision whose commit carried at least one range
    /// (cleared range or sorted put run).
    latest_range_revision: u64,
    /// Live writers by snapshot revision.
    writers: BTreeMap<u64, usize>,
    /// The latest retained revision that wrote each key.
    modified: HashMap<Bytes, u64>,
    /// Retained commits in revision order.
    commits: VecDeque<RecordedCommit>,
    references: usize,
    bytes: usize,
    max_commits: usize,
    /// Writers older than this revision lack complete evidence.
    floor: u64,
}

/// Retained evidence for one recorded commit.
struct RecordedCommit {
    revision: u64,
    keys: Vec<Bytes>,
    ranges: Vec<KeyRange>,
}

impl RecordedCommit {
    fn references(&self) -> usize {
        self.keys.len() + 2 * self.ranges.len()
    }

    fn bytes(&self) -> usize {
        self.keys.iter().map(Bytes::len).sum::<usize>()
            + self
                .ranges
                .iter()
                .map(|range| range.start().len() + range.end().len())
                .sum::<usize>()
    }
}

impl Default for ConflictHistory {
    fn default() -> Self {
        Self::with_max_commits(MAX_HISTORY_KEYS)
    }
}

impl ConflictHistory {
    /// Creates empty evidence that additionally retains at most `max_commits`
    /// commits, so tests can force eviction with few writes.
    #[must_use]
    pub fn with_max_commits(max_commits: usize) -> Self {
        Self {
            revision: 0,
            latest_range_revision: 0,
            writers: BTreeMap::new(),
            modified: HashMap::new(),
            commits: VecDeque::new(),
            references: 0,
            bytes: 0,
            max_commits: max_commits.min(MAX_HISTORY_KEYS),
            floor: 0,
        }
    }

    /// The revision of the latest recorded commit.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns true when no writer is registered and no evidence is retained.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.writers.is_empty() && self.commits.is_empty() && self.modified.is_empty()
    }

    /// Registers a writer at the current revision and returns that revision.
    ///
    /// Every commit at or below the returned revision must already be visible
    /// to the snapshot the writer opens afterwards.
    pub fn register(&mut self) -> u64 {
        *self.writers.entry(self.revision).or_default() += 1;
        self.revision
    }

    /// Releases one writer registered at `revision`, dropping evidence that
    /// no remaining writer needs.
    pub fn release(&mut self, revision: u64) {
        if let Some(count) = self.writers.get_mut(&revision) {
            *count -= 1;
            if *count == 0 {
                self.writers.remove(&revision);
            }
        }
        self.prune();
    }

    /// Returns true when a commit after `revision` wrote or covered a key in
    /// `protected`, or wrote a key or range overlapping any sorted, disjoint
    /// non-empty range in `protected_ranges`, or that evidence may have been
    /// evicted.
    #[must_use]
    pub fn has_conflict(
        &self,
        revision: u64,
        protected: &BTreeSet<Bytes>,
        protected_ranges: &[KeyRange],
    ) -> bool {
        if protected.is_empty() && protected_ranges.is_empty() {
            return false;
        }
        if revision < self.floor {
            return true;
        }
        if protected.iter().any(|key| {
            self.modified
                .get(key)
                .is_some_and(|&written| written > revision)
        }) {
            return true;
        }
        if protected_ranges.is_empty() && self.latest_range_revision <= revision {
            return false;
        }
        // Commits are in revision order; only those after the snapshot matter.
        let after = self
            .commits
            .partition_point(|commit| commit.revision <= revision);
        self.commits.range(after..).any(|commit| {
            (!protected.is_empty() && ranges_cover_any(&commit.ranges, protected))
                || (!protected_ranges.is_empty()
                    && (ranges_overlap_any(&commit.ranges, protected_ranges)
                        || commit
                            .keys
                            .iter()
                            .any(|key| sorted_ranges_contain(protected_ranges, key))))
        })
    }

    /// Records one (possibly) published commit at a fresh revision after
    /// every registered writer's snapshot. A commit without writes records nothing.
    ///
    /// Callers should release accepted writer(s) before calling `record`: when
    /// no older live writer remains, `record` advances the revision and returns
    /// immediately without touching `modified` or `commits`.
    pub fn record(&mut self, keys: Vec<Bytes>, ranges: Vec<KeyRange>) {
        if keys.is_empty() && ranges.is_empty() {
            return;
        }
        self.revision += 1;
        if !ranges.is_empty() {
            self.latest_range_revision = self.revision;
        }
        if self
            .writers
            .keys()
            .next()
            .is_none_or(|&oldest| self.revision <= oldest)
        {
            return;
        }
        for key in &keys {
            self.modified.insert(key.clone(), self.revision);
        }
        let commit = RecordedCommit {
            revision: self.revision,
            keys,
            ranges,
        };
        self.references += commit.references();
        self.bytes += commit.bytes();
        self.commits.push_back(commit);
        self.prune();
    }

    /// Drops evidence no live writer needs, then evicts the oldest commits
    /// beyond the retention bounds, raising the floor past them.
    fn prune(&mut self) {
        let oldest_writer = self.writers.keys().next().copied();
        while let Some(front) = self.commits.front() {
            let obsolete = oldest_writer.is_none_or(|oldest| front.revision <= oldest);
            let over_budget = self.references > MAX_HISTORY_KEYS
                || self.bytes > MAX_HISTORY_BYTES
                || self.commits.len() > self.max_commits;
            if !obsolete && !over_budget {
                break;
            }
            let Some(commit) = self.commits.pop_front() else {
                break;
            };
            if !obsolete {
                self.floor = self.floor.max(commit.revision);
            }
            self.references -= commit.references();
            self.bytes -= commit.bytes();
            for key in commit.keys {
                if self.modified.get(&key) == Some(&commit.revision) {
                    self.modified.remove(&key);
                }
            }
        }
    }
}

/// Returns true when any of `ranges` contains any key of `keys`, with one
/// ordered seek into `keys` per range. A range with `start >= end` is empty.
#[must_use]
pub fn ranges_cover_any(ranges: &[KeyRange], keys: &BTreeSet<Bytes>) -> bool {
    ranges.iter().any(|range| {
        // `BTreeSet::range` panics on an inverted range, so test emptiness first.
        range.start() < range.end()
            && keys
                .range::<[u8], _>((
                    std::ops::Bound::Included(range.start()),
                    std::ops::Bound::Excluded(range.end()),
                ))
                .next()
                .is_some()
    })
}

/// Returns true when any non-empty range in `ranges` overlaps any of the
/// sorted, disjoint, non-empty `sorted_targets`.
#[must_use]
pub fn ranges_overlap_any(ranges: &[KeyRange], sorted_targets: &[KeyRange]) -> bool {
    if sorted_targets.is_empty() {
        return false;
    }
    ranges.iter().any(|range| {
        if range.is_empty() {
            return false;
        }
        let index = sorted_targets.partition_point(|target| target.end() <= range.start());
        index < sorted_targets.len() && sorted_targets[index].start() < range.end()
    })
}

/// Adds `added` to sorted, disjoint, non-empty `ranges`, coalescing
/// overlapping or touching ranges, and returns the new inventory.
///
/// Empty or inverted ranges (`added.is_empty()`, i.e. `start >= end`) are
/// ignored and return `ranges.to_vec()` unchanged.
#[must_use]
pub fn coalesce_range(ranges: &[KeyRange], added: &KeyRange) -> Vec<KeyRange> {
    if added.is_empty() {
        return ranges.to_vec();
    }
    let mut merged = Vec::with_capacity(ranges.len().saturating_add(1));
    let mut start = added.start().to_vec();
    let mut end = added.end().to_vec();
    let mut inserted = false;
    for range in ranges {
        if range.end() < start.as_slice() {
            merged.push(range.clone());
        } else if end.as_slice() < range.start() {
            if !inserted {
                merged.push(KeyRange::new(start.clone(), end.clone()));
                inserted = true;
            }
            merged.push(range.clone());
        } else {
            if range.start() < start.as_slice() {
                start = range.start().to_vec();
            }
            if range.end() > end.as_slice() {
                end = range.end().to_vec();
            }
        }
    }
    if !inserted {
        merged.push(KeyRange::new(start, end));
    }
    merged
}

/// Returns true when `key` lies inside any of the sorted, disjoint `ranges`.
#[must_use]
pub fn sorted_ranges_contain(ranges: &[KeyRange], key: &[u8]) -> bool {
    let index = ranges.partition_point(|range| range.end() <= key);
    index < ranges.len() && ranges[index].start() <= key
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(keys: &[&'static [u8]]) -> BTreeSet<Bytes> {
        keys.iter().map(|key| Bytes::from_static(key)).collect()
    }

    fn range(start: &[u8], end: &[u8]) -> KeyRange {
        KeyRange::new(start.to_vec(), end.to_vec())
    }

    #[test]
    fn later_point_and_range_writes_conflict_only_with_protected_keys() {
        let mut history = ConflictHistory::default();
        let writer = history.register();
        history.record(vec![Bytes::from_static(b"a")], vec![range(b"p/", b"p0")]);
        assert!(history.has_conflict(writer, &keys(&[b"a"]), &[]));
        assert!(history.has_conflict(writer, &keys(&[b"p/mid"]), &[]));
        assert!(!history.has_conflict(writer, &keys(&[b"b", b"p0"]), &[]));
        assert!(!history.has_conflict(writer, &BTreeSet::new(), &[]));
        let later = history.register();
        assert!(!history.has_conflict(later, &keys(&[b"a", b"p/mid"]), &[]));
        history.release(writer);
        assert!(!history.is_idle());
        history.release(later);
        assert!(history.is_idle());
    }

    #[test]
    fn protected_ranges_conflict_with_overlapping_point_and_range_writes() {
        let mut history = ConflictHistory::default();
        let writer = history.register();
        history.record(vec![Bytes::from_static(b"k5")], vec![range(b"r2", b"r6")]);

        // Point write inside protected range conflicts; exclusive end does not.
        assert!(history.has_conflict(writer, &BTreeSet::new(), &[range(b"k0", b"k9")]));
        assert!(history.has_conflict(writer, &BTreeSet::new(), &[range(b"k5", b"k6")]));
        assert!(!history.has_conflict(writer, &BTreeSet::new(), &[range(b"k0", b"k5")]));
        assert!(!history.has_conflict(writer, &BTreeSet::new(), &[range(b"k6", b"k9")]));

        // Overlapping range write conflicts; touching endpoints do not.
        assert!(history.has_conflict(writer, &BTreeSet::new(), &[range(b"r0", b"r3")]));
        assert!(history.has_conflict(writer, &BTreeSet::new(), &[range(b"r5", b"r9")]));
        assert!(history.has_conflict(writer, &BTreeSet::new(), &[range(b"r3", b"r4")]));
        assert!(!history.has_conflict(writer, &BTreeSet::new(), &[range(b"r0", b"r2")]));
        assert!(!history.has_conflict(writer, &BTreeSet::new(), &[range(b"r6", b"r9")]));

        let later = history.register();
        assert!(!history.has_conflict(later, &BTreeSet::new(), &[range(b"k0", b"z")]));
        history.release(writer);
        history.release(later);
        assert!(history.is_idle());
    }

    #[test]
    fn evicting_needed_evidence_raises_the_floor() {
        let mut history = ConflictHistory::with_max_commits(2);
        let old = history.register();
        for key in [b"a", b"b", b"c"] {
            history.record(vec![Bytes::copy_from_slice(key)], Vec::new());
        }
        assert!(history.has_conflict(old, &keys(&[b"unrelated"]), &[]));
        assert!(history.has_conflict(old, &BTreeSet::new(), &[range(b"x", b"z")]));
        let fresh = history.register();
        assert!(!history.has_conflict(fresh, &keys(&[b"a"]), &[]));
        assert!(!history.has_conflict(fresh, &BTreeSet::new(), &[range(b"a", b"z")]));
    }

    #[test]
    fn written_key_bound_raises_the_floor_for_an_old_writer() {
        let mut history = ConflictHistory::default();
        let old = history.register();
        // 101 commits x 1,000 keys exceed the 100,000-reference bound while
        // staying far below the byte bound and the commit-count bound.
        for commit in 0..101 {
            let written = (0..1_000)
                .map(|key| Bytes::from(format!("{commit}-{key}")))
                .collect();
            history.record(written, Vec::new());
        }
        assert!(history.has_conflict(old, &keys(&[b"unrelated"]), &[]));
        let fresh = history.register();
        assert!(!history.has_conflict(fresh, &keys(&[b"unrelated"]), &[]));
    }

    #[test]
    fn inverted_ranges_cover_nothing() {
        let protected = keys(&[b"a", b"m", b"z"]);
        assert!(!ranges_cover_any(&[range(b"n", b"b")], &protected));
        assert!(ranges_cover_any(
            &[range(b"n", b"b"), range(b"l", b"n")],
            &protected
        ));
        assert!(!ranges_overlap_any(
            &[range(b"n", b"b")],
            &[range(b"a", b"z")]
        ));
        assert!(ranges_overlap_any(
            &[range(b"n", b"b"), range(b"l", b"n")],
            &[range(b"a", b"m")]
        ));
    }

    #[test]
    fn range_inventory_coalesces_and_answers_membership() {
        let mut ranges = Vec::new();
        for (start, end) in [
            (&b"m"[..], &b"p"[..]),
            (b"a", b"c"),
            (b"c", b"e"),
            (b"x", b"z"),
        ] {
            ranges = coalesce_range(&ranges, &range(start, end));
        }
        assert_eq!(
            ranges,
            vec![range(b"a", b"e"), range(b"m", b"p"), range(b"x", b"z")]
        );
        assert!(sorted_ranges_contain(&ranges, b"d"));
        assert!(!sorted_ranges_contain(&ranges, b"e"));
        assert!(!sorted_ranges_contain(&ranges, b"zz"));
    }

    #[test]
    fn coalesce_range_ignores_empty_and_inverted_ranges() {
        let base = vec![range(b"b", b"d"), range(b"m", b"p")];
        // Empty (`start == end`) and inverted (`start > end`) inputs must not
        // corrupt the sorted, disjoint, non-empty inventory.
        assert_eq!(coalesce_range(&[], &range(b"c", b"c")), Vec::new());
        assert_eq!(coalesce_range(&[], &range(b"z", b"a")), Vec::new());
        assert_eq!(coalesce_range(&base, &range(b"c", b"c")), base);
        assert_eq!(coalesce_range(&base, &range(b"e", b"e")), base);
        assert_eq!(coalesce_range(&base, &range(b"z", b"a")), base);
        assert_eq!(coalesce_range(&base, &range(b"n", b"a")), base);
        assert!(ranges_overlap_any(&[range(b"c", b"e")], &base));
        assert!(sorted_ranges_contain(&base, b"c"));
        assert!(!sorted_ranges_contain(&base, b"e"));
    }

    #[test]
    fn record_short_circuits_when_no_older_live_writer_exists() {
        let mut history = ConflictHistory::default();
        let solo = history.register();
        history.release(solo);
        history.record(vec![Bytes::from_static(b"a")], vec![range(b"r0", b"r9")]);
        assert_eq!(history.revision(), 1);
        assert!(history.is_idle());
        assert_eq!(history.modified.capacity(), 0);
        assert_eq!(history.commits.capacity(), 0);
    }
}
