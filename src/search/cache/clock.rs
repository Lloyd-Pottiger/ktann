//! Generic dense 2-bit Clock hash table and `N`-way sharded byte-bounded tier
//! backing [`super::PartitionCache`].
//!
//! Each [`ClockShard`] stores entries in a 100% dense `Vec<ClockSlot<K, V>>`
//! indexed by an intrusive XXH3-64 bucket table (`Vec<u32>`). Evictions use
//! `Vec::swap_remove` and relink the single moved slot in O(1), avoiding free
//! lists, doubly linked queue pointers, and sparse-arena compaction.
//!
//! [`ShardedClock`] instantiates `N` cache-line-aligned shards (`N = 1` for
//! `Internal`, `N = 16` for `Leaf`, `Record`, `LeafCenter`, `RootHint`, and
//! `TreeKey`), tracking exact tier bytes in one `AtomicU64` and never holding
//! more than one shard lock at a time.

use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::observe::labels::CacheLookupResult;

/// Stack-allocated link buffer limit for multi-item shard grouping, avoiding
/// heap allocation for common search/rerank batch waves.
const INLINE_SHARD_BATCH: usize = 64;

/// Sentinel for an absent hash-bucket link inside a shard.
const NONE_IDX: u32 = u32::MAX;

/// Sentinel for an absent item link during multi-item shard grouping.
const GROUP_NONE: usize = usize::MAX;

/// Maximum value of a slot's 2-bit Clock frequency counter.
const MAX_FREQUENCY: u8 = 3;

/// Borrowed/owned key interface for zero-allocation [`ClockShard`] lookups.
pub(super) trait SlotKey: Sized {
    type Ref<'a>: Copy;

    fn hash_ref(key: Self::Ref<'_>) -> u64;
    fn as_ref(&self) -> Self::Ref<'_>;
    fn matches(&self, key: Self::Ref<'_>) -> bool;
}

/// Selects one of `N` shards (power of two) from the upper bits of an XXH3-64
/// hash, keeping the lower bits independent for per-shard bucket indexing.
#[inline]
pub(super) const fn shard_index<const N: usize>(hash: u64) -> usize {
    if N == 1 {
        0
    } else {
        ((hash >> 32) as usize) & (N - 1)
    }
}

/// One validated entry ready for insertion into a [`ClockShard`].
pub(super) struct SlotItem<K, V> {
    pub(super) key: K,
    pub(super) epoch: u64,
    pub(super) bytes: u64,
    pub(super) value: V,
}

/// One dense slot inside a [`ClockShard`].
pub(super) struct ClockSlot<K, V> {
    pub(super) hash: u64,
    key: K,
    pub(super) epoch: u64,
    bytes: u64,
    value: V,
    bucket_next: u32,
    frequency: AtomicU8,
}

/// Outcome of one [`ClockShard::insert`] operation.
enum InsertOutcome {
    Installed {
        added: u64,
        removed: u64,
        protected: (u64, u64),
    },
    SkippedStale,
}

/// Dense, zero-fragmentation 2-bit Clock table with XXH3-64 intrusive buckets.
pub(super) struct ClockShard<K, V> {
    slots: Vec<ClockSlot<K, V>>,
    buckets: Vec<u32>,
    hand: usize,
    bytes: u64,
}

impl<K: SlotKey, V: Clone> ClockShard<K, V> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            buckets: Vec::new(),
            hand: 0,
            bytes: 0,
        }
    }

    #[inline]
    fn find_slot(&self, hash: u64, key: K::Ref<'_>) -> Option<usize> {
        if self.buckets.is_empty() {
            return None;
        }
        let mut idx = self.buckets[(hash as usize) & (self.buckets.len() - 1)];
        while idx != NONE_IDX {
            let slot = &self.slots[idx as usize];
            if slot.hash == hash && slot.key.matches(key) {
                return Some(idx as usize);
            }
            idx = slot.bucket_next;
        }
        None
    }

    pub(super) fn lookup(
        &self,
        hash: u64,
        key: K::Ref<'_>,
        epoch: u64,
        return_stale: bool,
    ) -> (Option<V>, CacheLookupResult) {
        let Some(idx) = self.find_slot(hash, key) else {
            return (None, CacheLookupResult::Miss);
        };
        let slot = &self.slots[idx];
        if slot.epoch == epoch {
            bump_frequency(&slot.frequency);
            return (Some(slot.value.clone()), CacheLookupResult::Hit);
        }
        if slot.epoch < epoch {
            return (
                return_stale.then(|| slot.value.clone()),
                CacheLookupResult::StaleMiss,
            );
        }
        (None, CacheLookupResult::Miss)
    }

    /// Returns a cloned value for `key` regardless of epoch and touches its
    /// 2-bit Clock frequency counter.
    #[inline]
    pub(super) fn lookup_any_epoch(&self, hash: u64, key: K::Ref<'_>) -> Option<V> {
        let idx = self.find_slot(hash, key)?;
        let slot = &self.slots[idx];
        bump_frequency(&slot.frequency);
        Some(slot.value.clone())
    }

    fn insert(
        &mut self,
        hash: u64,
        item: SlotItem<K, V>,
        reject_same_epoch: fn(&V, &V) -> bool,
        evicted: &mut Vec<V>,
    ) -> InsertOutcome {
        let SlotItem {
            key,
            epoch,
            bytes,
            value,
        } = item;
        if let Some(idx) = self.find_slot(hash, key.as_ref()) {
            let slot = &mut self.slots[idx];
            if slot.epoch > epoch || (slot.epoch == epoch && reject_same_epoch(&slot.value, &value))
            {
                evicted.push(value);
                return InsertOutcome::SkippedStale;
            }
            let old_bytes = slot.bytes;
            evicted.push(std::mem::replace(&mut slot.value, value));
            if slot.epoch < epoch {
                slot.epoch = epoch;
                *slot.frequency.get_mut() = 0;
            }
            slot.bytes = bytes;
            self.bytes = self.bytes.saturating_sub(old_bytes).saturating_add(bytes);
            return InsertOutcome::Installed {
                added: bytes,
                removed: old_bytes,
                protected: (hash, epoch),
            };
        }
        if self.slots.len() >= NONE_IDX as usize {
            evicted.push(value);
            return InsertOutcome::SkippedStale;
        }
        if self.buckets.is_empty()
            || self.buckets.len() * 3 < self.slots.len().saturating_add(1) * 4
        {
            self.rebuild_buckets((self.buckets.len() * 2).max(16));
        }
        let idx = self.slots.len() as u32;
        self.slots.push(ClockSlot {
            hash,
            key,
            epoch,
            bytes,
            value,
            bucket_next: NONE_IDX,
            frequency: AtomicU8::new(0),
        });
        self.link_bucket(idx, hash);
        self.bytes = self.bytes.saturating_add(bytes);
        InsertOutcome::Installed {
            added: bytes,
            removed: 0,
            protected: (hash, epoch),
        }
    }

    /// Sweeps the 2-bit Clock hand until `target_freed` bytes are evicted,
    /// `max_demotions` hot slots are decremented, or every slot is protected.
    /// Returns `(freed_bytes, progressed)`.
    fn evict_bytes(
        &mut self,
        target_freed: u64,
        is_protected: &impl Fn(&ClockSlot<K, V>) -> bool,
        max_demotions: Option<usize>,
        evicted: &mut Vec<V>,
    ) -> (u64, bool) {
        let mut freed = 0_u64;
        let mut demotions = 0_usize;
        let mut skipped = 0_usize;
        let mut progressed = false;

        while freed < target_freed && !self.slots.is_empty() {
            let len = self.slots.len();
            if self.hand >= len {
                self.hand = 0;
            }
            let idx = self.hand;
            let freq = self.slots[idx].frequency.get_mut();
            if *freq > 0 {
                *freq -= 1;
                self.hand = (idx + 1) % len;
                demotions += 1;
                skipped = 0;
                progressed = true;
                if max_demotions.is_some_and(|limit| demotions >= limit) {
                    break;
                }
                continue;
            }
            if is_protected(&self.slots[idx]) {
                self.hand = (idx + 1) % len;
                skipped += 1;
                if skipped >= len {
                    break;
                }
                continue;
            }
            skipped = 0;
            let (removed_bytes, val) = self.remove_at(idx);
            evicted.push(val);
            freed = freed.saturating_add(removed_bytes);
            progressed = true;
        }
        if freed > 0 {
            self.maybe_shrink();
        }
        (freed, progressed)
    }

    fn remove_matching(&mut self, pred: &impl Fn(&K) -> bool, evicted: &mut Vec<V>) -> u64 {
        let mut freed = 0_u64;
        let mut idx = 0_usize;
        while idx < self.slots.len() {
            if pred(&self.slots[idx].key) {
                let (removed_bytes, val) = self.remove_at(idx);
                evicted.push(val);
                freed = freed.saturating_add(removed_bytes);
            } else {
                idx += 1;
            }
        }
        if freed > 0 {
            self.maybe_shrink();
        }
        freed
    }

    fn remove_at(&mut self, idx: usize) -> (u64, V) {
        let last_idx = self.slots.len() - 1;
        let (hash, next) = (self.slots[idx].hash, self.slots[idx].bucket_next);
        self.replace_bucket_link(hash, idx as u32, next);
        if idx != last_idx {
            let last_hash = self.slots[last_idx].hash;
            self.replace_bucket_link(last_hash, last_idx as u32, idx as u32);
        }
        let removed = self.slots.swap_remove(idx);
        self.bytes = self.bytes.saturating_sub(removed.bytes);
        if self.hand >= self.slots.len() {
            self.hand = 0;
        }
        (removed.bytes, removed.value)
    }

    fn rebuild_buckets(&mut self, new_cap: usize) {
        self.buckets.clear();
        self.buckets.resize(new_cap, NONE_IDX);
        for idx in 0..self.slots.len() {
            self.link_bucket(idx as u32, self.slots[idx].hash);
        }
    }

    fn maybe_shrink(&mut self) {
        if self.slots.is_empty() {
            if self.slots.capacity() > 64 {
                self.slots = Vec::new();
                self.buckets = Vec::new();
            }
            return;
        }
        if self.slots.capacity() > 256 && self.slots.len().saturating_mul(4) < self.slots.capacity()
        {
            let target = self.slots.len().saturating_mul(2);
            self.slots.shrink_to(target);
            let bucket_cap = target.next_power_of_two().max(16);
            if self.buckets.len() > bucket_cap.saturating_mul(2) {
                self.rebuild_buckets(bucket_cap);
            }
        }
    }

    #[inline]
    fn link_bucket(&mut self, idx: u32, hash: u64) {
        let bucket = (hash as usize) & (self.buckets.len() - 1);
        self.slots[idx as usize].bucket_next = self.buckets[bucket];
        self.buckets[bucket] = idx;
    }

    /// Replaces the bucket chain link pointing to `target` with `replacement`.
    fn replace_bucket_link(&mut self, hash: u64, target: u32, replacement: u32) {
        let bucket = (hash as usize) & (self.buckets.len() - 1);
        let mut cur = self.buckets[bucket];
        let mut prev = NONE_IDX;
        while cur != NONE_IDX {
            if cur == target {
                if prev == NONE_IDX {
                    self.buckets[bucket] = replacement;
                } else {
                    self.slots[prev as usize].bucket_next = replacement;
                }
                return;
            }
            prev = cur;
            cur = self.slots[cur as usize].bucket_next;
        }
    }

    #[cfg(test)]
    fn assert_invariants(&self) {
        assert!(self.slots.is_empty() && self.hand == 0 || self.hand < self.slots.len());
        let mut sum_bytes = 0_u64;
        for slot in &self.slots {
            assert_eq!(slot.hash, K::hash_ref(slot.key.as_ref()));
            sum_bytes = sum_bytes.saturating_add(slot.bytes);
        }
        assert_eq!(sum_bytes, self.bytes);
        let mut seen = vec![false; self.slots.len()];
        let mut bucket_count = 0_usize;
        for (bucket_idx, &head) in self.buckets.iter().enumerate() {
            let mut cur = head;
            while cur != NONE_IDX {
                let idx = cur as usize;
                assert!(
                    !seen[idx],
                    "duplicate or cycle in bucket chain at slot {idx}"
                );
                seen[idx] = true;
                let slot = &self.slots[idx];
                assert_eq!((slot.hash as usize) & (self.buckets.len() - 1), bucket_idx);
                bucket_count += 1;
                cur = slot.bucket_next;
            }
        }
        assert_eq!(bucket_count, self.slots.len());
    }
}

/// Cache-line-aligned shard lock preventing false sharing across threads.
#[repr(align(64))]
struct ShardLock<K, V>(RwLock<ClockShard<K, V>>);

/// Maximum shard count supported by [`ProtectedEntries`] inline per-shard ranges.
const MAX_PROTECTED_SHARDS: usize = 16;

/// Per-shard entry count above which [`ProtectedShard`] uses binary search
/// instead of a linear scan.
const PROTECTED_BINARY_SEARCH_THRESHOLD: usize = 16;

/// Borrowed view of freshly installed `(hash, epoch)` entries within one shard.
#[derive(Clone, Copy)]
enum ProtectedShard<'a> {
    Empty,
    Single(u64, u64),
    Linear(&'a [(u64, u64)]),
    Sorted(&'a [(u64, u64)]),
}

impl ProtectedShard<'_> {
    #[inline]
    fn contains(self, hash: u64, epoch: u64) -> bool {
        match self {
            Self::Empty => false,
            Self::Single(h, e) => h == hash && e == epoch,
            Self::Linear(entries) => entries.contains(&(hash, epoch)),
            Self::Sorted(entries) => entries.binary_search(&(hash, epoch)).is_ok(),
        }
    }
}

/// Freshly installed `(hash, epoch)` identities grouped by shard and protected
/// from eviction during the current install call; zero heap allocations for
/// single installs, per-shard O(1) slice lookup and O(log k) binary search
/// when a shard receives more than [`PROTECTED_BINARY_SEARCH_THRESHOLD`] items.
pub(super) enum ProtectedEntries {
    None,
    Single {
        shard: u8,
        hash: u64,
        epoch: u64,
    },
    Batch {
        entries: Vec<(u64, u64)>,
        ranges: [(u32, u32); MAX_PROTECTED_SHARDS],
    },
}

impl ProtectedEntries {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Single { .. } => 1,
            Self::Batch { entries, .. } => entries.len(),
        }
    }

    fn record(&mut self, shard: usize, hash: u64, epoch: u64, batch_len: usize) {
        match self {
            Self::None => {
                *self = Self::Single {
                    shard: shard as u8,
                    hash,
                    epoch,
                };
            }
            Self::Single {
                shard: s0,
                hash: h0,
                epoch: e0,
            } => {
                let mut entries = Vec::with_capacity(batch_len);
                entries.push((*h0, *e0));
                entries.push((hash, epoch));
                let mut ranges = [(0_u32, 0_u32); MAX_PROTECTED_SHARDS];
                ranges[usize::from(*s0)] = (0, 1);
                *self = Self::Batch { entries, ranges };
            }
            Self::Batch { entries, .. } => entries.push((hash, epoch)),
        }
    }

    /// Closes the contiguous entry range just recorded for `shard`, sorting it
    /// in place when it exceeds [`PROTECTED_BINARY_SEARCH_THRESHOLD`].
    fn finish_shard(&mut self, shard: usize, start: usize) {
        if let Self::Batch { entries, ranges } = self {
            let end = entries.len();
            if end > start {
                debug_assert!(end <= u32::MAX as usize);
                ranges[shard] = (start as u32, end as u32);
                if end - start > PROTECTED_BINARY_SEARCH_THRESHOLD {
                    entries[start..end].sort_unstable();
                }
            }
        }
    }

    #[inline]
    fn for_shard(&self, shard_idx: usize) -> ProtectedShard<'_> {
        match self {
            Self::None => ProtectedShard::Empty,
            Self::Single { shard, hash, epoch } => {
                if usize::from(*shard) == shard_idx {
                    ProtectedShard::Single(*hash, *epoch)
                } else {
                    ProtectedShard::Empty
                }
            }
            Self::Batch { entries, ranges } => {
                let (start, end) = ranges[shard_idx];
                let slice = &entries[start as usize..end as usize];
                if slice.is_empty() {
                    ProtectedShard::Empty
                } else if slice.len() > PROTECTED_BINARY_SEARCH_THRESHOLD {
                    ProtectedShard::Sorted(slice)
                } else {
                    ProtectedShard::Linear(slice)
                }
            }
        }
    }
}

/// Summary of one shard-batched install pass on [`ShardedClock`].
pub(super) struct InstallSummary {
    pub(super) installed: u64,
    pub(super) skipped_stale: u64,
    pub(super) installed_bytes: u64,
    pub(super) touched_shards: usize,
    pub(super) last_shard: usize,
    pub(super) protected: ProtectedEntries,
}

/// Byte-accounted `N`-way sharded 2-bit Clock tier (`N = 1` for `Internal`,
/// `N = 16` for `Leaf`, `Record`, `LeafCenter`, `RootHint`, and `TreeKey`).
pub(super) struct ShardedClock<K, V, const N: usize> {
    used_bytes: AtomicU64,
    evict_cursor: AtomicUsize,
    shards: [ShardLock<K, V>; N],
    #[cfg(test)]
    write_locks: AtomicUsize,
}

impl<K: SlotKey, V: Clone, const N: usize> ShardedClock<K, V, N> {
    pub(super) fn new() -> Self {
        const { assert!(N.is_power_of_two() && N <= MAX_PROTECTED_SHARDS) };
        Self {
            used_bytes: AtomicU64::new(0),
            evict_cursor: AtomicUsize::new(0),
            shards: std::array::from_fn(|_| ShardLock(RwLock::new(ClockShard::new()))),
            #[cfg(test)]
            write_locks: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(super) fn used_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn read_shard(&self, idx: usize) -> RwLockReadGuard<'_, ClockShard<K, V>> {
        self.shards[idx].0.read().unwrap_or_else(|p| p.into_inner())
    }

    #[inline]
    fn write_shard(&self, idx: usize) -> RwLockWriteGuard<'_, ClockShard<K, V>> {
        #[cfg(test)]
        self.write_locks.fetch_add(1, Ordering::Relaxed);
        self.shards[idx]
            .0
            .write()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Looks up each key at any epoch without emitting metrics, eagerly bumping
    /// the 2-bit Clock frequency of any resident slot and locking each touched
    /// shard at most once.
    pub(super) fn peek_batch<'a>(
        &self,
        len: usize,
        key_at: impl Fn(usize) -> K::Ref<'a>,
    ) -> Vec<Option<V>> {
        let mut out = vec![None; len];
        if len == 0 || self.used_bytes() == 0 {
            return out;
        }
        for_each_shard_group::<N, _>(
            len,
            &mut (),
            |_, i| Some(K::hash_ref(key_at(i))),
            |_, s, group| {
                let shard = self.read_shard(s);
                for (idx, hash) in group {
                    out[idx] = shard.lookup_any_epoch(hash, key_at(idx));
                }
            },
        );
        out
    }

    /// Installs validated entries grouped by shard, performing bounded local
    /// eviction inside the same shard lock when `can_evict_locally()` is true.
    pub(super) fn install_slots(
        &self,
        items: &mut [Option<SlotItem<K, V>>],
        capacity_bytes: u64,
        total_bytes: &impl Fn() -> u64,
        can_evict_locally: &impl Fn() -> bool,
        reject_same_epoch: fn(&V, &V) -> bool,
        evicted: &mut Vec<V>,
    ) -> InstallSummary {
        let batch_len = items.len();
        let mut summary = InstallSummary {
            installed: 0,
            skipped_stale: 0,
            installed_bytes: 0,
            touched_shards: 0,
            last_shard: 0,
            protected: ProtectedEntries::None,
        };
        if batch_len == 0 {
            return summary;
        }
        for_each_shard_group::<N, _>(
            batch_len,
            &mut (items, &mut summary),
            |(items, _), i| items[i].as_ref().map(|item| K::hash_ref(item.key.as_ref())),
            |(items, summary), s, group| {
                summary.touched_shards += 1;
                summary.last_shard = s;
                let shard_start = summary.protected.len();
                let mut shard = self.write_shard(s);
                let (mut added_total, mut removed_total) = (0_u64, 0_u64);
                for (idx, hash) in group {
                    let Some(item) = items[idx].take() else {
                        continue;
                    };
                    let item_bytes = item.bytes;
                    match shard.insert(hash, item, reject_same_epoch, evicted) {
                        InsertOutcome::Installed {
                            added,
                            removed,
                            protected: (h, e),
                        } => {
                            added_total = added_total.saturating_add(added);
                            removed_total = removed_total.saturating_add(removed);
                            summary.installed_bytes =
                                summary.installed_bytes.saturating_add(item_bytes);
                            summary.protected.record(s, h, e, batch_len);
                            summary.installed += 1;
                        }
                        InsertOutcome::SkippedStale => summary.skipped_stale += 1,
                    }
                }
                summary.protected.finish_shard(s, shard_start);
                if added_total == 0 && removed_total == 0 {
                    return;
                }
                let tier_after = apply_atomic_delta(&self.used_bytes, added_total, removed_total)
                    .unwrap_or_else(|| self.used_bytes());
                let total_after = total_bytes();
                if total_after > capacity_bytes && can_evict_locally() {
                    let excess = total_after - capacity_bytes;
                    let single_shard = N == 1 || shard.bytes >= tier_after;
                    let target = if single_shard {
                        excess
                    } else {
                        excess.min(added_total.saturating_sub(removed_total))
                    };
                    if target > 0 {
                        let max_demotions = (!single_shard).then_some(64);
                        let shard_protected = summary.protected.for_shard(s);
                        let (freed, _) = shard.evict_bytes(
                            target,
                            &|slot| shard_protected.contains(slot.hash, slot.epoch),
                            max_demotions,
                            evicted,
                        );
                        if freed > 0 {
                            self.used_bytes.fetch_sub(freed, Ordering::AcqRel);
                        }
                    }
                }
            },
        );
        summary
    }

    /// Trims entries round-robin across shards without holding more than one
    /// shard lock until `total_bytes() <= capacity_bytes` or no eligible victim
    /// remains in this tier.
    pub(super) fn trim_excess(
        &self,
        capacity_bytes: u64,
        total_bytes: &impl Fn() -> u64,
        defer_shard: Option<usize>,
        protected: Option<&ProtectedEntries>,
        evicted: &mut Vec<V>,
    ) {
        if total_bytes() <= capacity_bytes || self.used_bytes() == 0 {
            return;
        }
        let mut shard_idx = if N == 1 {
            0
        } else {
            let mut idx = self.evict_cursor.fetch_add(1, Ordering::Relaxed) & (N - 1);
            if defer_shard == Some(idx) {
                idx = (idx + 1) & (N - 1);
            }
            idx
        };
        let (mut visited, mut empty_streak) = (0_usize, 0_usize);

        while total_bytes() > capacity_bytes && self.used_bytes() > 0 {
            let current_shard = shard_idx;
            if N > 1 {
                shard_idx = (shard_idx + 1) & (N - 1);
            }
            visited = visited.saturating_add(1);

            let mut shard = self.write_shard(current_shard);
            let total = total_bytes();
            if total <= capacity_bytes {
                break;
            }
            if shard.slots.is_empty() {
                drop(shard);
                empty_streak += 1;
                if empty_streak >= N {
                    break;
                }
                continue;
            }
            let target = ((total - capacity_bytes) / (N as u64)).max(1);
            let single_shard = N == 1 || shard.bytes >= self.used_bytes();
            let max_demotions = (!single_shard).then(|| 256_usize.min(shard.slots.len()));
            let shard_protected =
                protected.map_or(ProtectedShard::Empty, |p| p.for_shard(current_shard));
            let (freed, progressed) = shard.evict_bytes(
                target,
                &|slot| shard_protected.contains(slot.hash, slot.epoch),
                max_demotions,
                evicted,
            );
            if freed > 0 {
                self.used_bytes.fetch_sub(freed, Ordering::AcqRel);
            }
            drop(shard);
            if progressed {
                empty_streak = 0;
            } else {
                empty_streak += 1;
                if empty_streak >= N {
                    break;
                }
            }
        }
        if N > 1 && visited > 1 {
            self.evict_cursor.fetch_add(visited - 1, Ordering::Relaxed);
        }
    }

    /// Removes every entry whose key satisfies `pred`, returning the total
    /// accounted bytes freed while dropping evicted payloads outside every
    /// shard lock.
    pub(super) fn remove_matching(&self, pred: impl Fn(&K) -> bool) -> u64 {
        if self.used_bytes() == 0 {
            return 0;
        }
        let mut evicted = Vec::new();
        let mut total_freed = 0_u64;
        for s in 0..N {
            let mut shard = self.write_shard(s);
            let freed = shard.remove_matching(&pred, &mut evicted);
            if freed > 0 {
                self.used_bytes.fetch_sub(freed, Ordering::AcqRel);
                total_freed = total_freed.saturating_add(freed);
            }
            drop(shard);
        }
        drop(evicted);
        total_freed
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        (0..N).map(|s| self.read_shard(s).slots.len()).sum()
    }

    #[cfg(test)]
    pub(super) fn write_lock_count(&self) -> usize {
        self.write_locks.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn reset_write_lock_count(&self) {
        self.write_locks.store(0, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn assert_invariants(&self) {
        let mut sum = 0_u64;
        for shard_lock in &self.shards {
            let guard = shard_lock.0.write().unwrap_or_else(|p| p.into_inner());
            guard.assert_invariants();
            sum = sum.saturating_add(guard.bytes);
        }
        assert_eq!(sum, self.used_bytes());
    }
}

/// Iterator over `(item_index, precomputed_hash)` entries grouped into one shard.
pub(super) struct ShardGroupIter<'a> {
    idx: usize,
    links: &'a [(u64, usize)],
}

impl Iterator for ShardGroupIter<'_> {
    type Item = (usize, u64);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.idx == GROUP_NONE {
            return None;
        }
        let idx = self.idx;
        let (hash, next) = self.links[idx];
        self.idx = next;
        Some((idx, hash))
    }
}

/// Groups `0..len` by `shard_index::<N>(hash)` so each touched shard is locked
/// at most once per batch, bypassing the inline stack link table for `len <= 1`.
pub(super) fn for_each_shard_group<const N: usize, S>(
    len: usize,
    state: &mut S,
    mut hash_at: impl FnMut(&mut S, usize) -> Option<u64>,
    mut visit_shard: impl FnMut(&mut S, usize, ShardGroupIter<'_>),
) {
    match len {
        0 => {}
        1 => {
            if let Some(hash) = hash_at(state, 0) {
                let single = [(hash, GROUP_NONE)];
                visit_shard(
                    state,
                    shard_index::<N>(hash),
                    ShardGroupIter {
                        idx: 0,
                        links: &single,
                    },
                );
            }
        }
        _ => for_each_shard_group_multi::<N, S>(len, state, hash_at, visit_shard),
    }
}

#[inline(never)]
fn for_each_shard_group_multi<const N: usize, S>(
    len: usize,
    state: &mut S,
    mut hash_at: impl FnMut(&mut S, usize) -> Option<u64>,
    mut visit_shard: impl FnMut(&mut S, usize, ShardGroupIter<'_>),
) {
    let mut heads = [GROUP_NONE; N];
    let mut inline = [(0_u64, GROUP_NONE); INLINE_SHARD_BATCH];
    let mut heap = Vec::new();
    let slice = if len <= INLINE_SHARD_BATCH {
        &mut inline[..len]
    } else {
        heap.resize(len, (0, GROUP_NONE));
        heap.as_mut_slice()
    };
    for (i, slot) in slice.iter_mut().enumerate() {
        if let Some(hash) = hash_at(state, i) {
            let s = shard_index::<N>(hash);
            *slot = (hash, heads[s]);
            heads[s] = i;
        }
    }
    let links: &[(u64, usize)] = slice;
    for (s, &head) in heads.iter().enumerate() {
        if head != GROUP_NONE {
            visit_shard(state, s, ShardGroupIter { idx: head, links });
        }
    }
}

/// Applies a net atomic update while holding the owning shard's write lock so
/// `removed <= counter` cannot underflow and same-size replacements skip RMWs.
#[inline]
fn apply_atomic_delta(counter: &AtomicU64, added: u64, removed: u64) -> Option<u64> {
    if added > removed {
        let delta = added - removed;
        Some(counter.fetch_add(delta, Ordering::AcqRel) + delta)
    } else if removed > added {
        let delta = removed - added;
        Some(counter.fetch_sub(delta, Ordering::AcqRel) - delta)
    } else {
        None
    }
}

/// Increments a slot's 2-bit Clock frequency counter under a shared read lock.
#[inline]
fn bump_frequency(frequency: &AtomicU8) {
    let _ = frequency.try_update(Ordering::Relaxed, Ordering::Relaxed, |freq| {
        (freq < MAX_FREQUENCY).then_some(freq + 1)
    });
}

#[cfg(test)]
mod tests {
    use super::{
        PROTECTED_BINARY_SEARCH_THRESHOLD, ProtectedEntries, ProtectedShard, ShardedClock,
        SlotItem, SlotKey,
    };

    #[derive(Clone, Copy, Eq, PartialEq)]
    struct TestKey(u64);

    impl SlotKey for TestKey {
        type Ref<'a> = u64;

        fn as_ref(&self) -> Self::Ref<'_> {
            self.0
        }

        fn matches(&self, other: Self::Ref<'_>) -> bool {
            self.0 == other
        }

        fn hash_ref(key: Self::Ref<'_>) -> u64 {
            key.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        }
    }

    fn item(k: u64, epoch: u64, bytes: u64) -> Option<SlotItem<TestKey, u64>> {
        Some(SlotItem {
            key: TestKey(k),
            epoch,
            bytes,
            value: k,
        })
    }

    #[test]
    fn peek_batch_bumps_clock_frequency_so_hot_entry_survives_eviction() {
        let clock: ShardedClock<TestKey, u64, 1> = ShardedClock::new();
        let mut evicted = Vec::new();
        let total = || clock.used_bytes();

        clock.install_slots(
            &mut [item(1, 1, 100), item(2, 1, 100)],
            200,
            &total,
            &|| true,
            |_, _| false,
            &mut evicted,
        );
        assert_eq!(clock.peek_batch(1, |_| 1), vec![Some(1)]);

        // Installing a third 100-byte entry must evict untouched key `2`, keeping peek-warmed `1`.
        clock.install_slots(
            &mut [item(3, 1, 100)],
            200,
            &total,
            &|| true,
            |_, _| false,
            &mut evicted,
        );
        assert_eq!(evicted, vec![2]);
        assert_eq!(
            clock.peek_batch(3, |i| (i + 1) as u64),
            vec![Some(1), None, Some(3)]
        );
        clock.assert_invariants();
    }

    #[test]
    fn slot_tables_shrink_and_stay_bounded_after_mass_eviction() {
        let clock: ShardedClock<TestKey, u64, 1> = ShardedClock::new();
        let mut evicted = Vec::new();
        let total = || clock.used_bytes();

        let mut batch: Vec<_> = (0..1_024_u64).map(|k| item(k, 1, 10)).collect();
        clock.install_slots(
            &mut batch,
            10_240,
            &total,
            &|| true,
            |_, _| false,
            &mut evicted,
        );
        assert_eq!(clock.len(), 1_024);

        // Trim down to 16 entries and verify slot table capacity shrinks tightly.
        clock.trim_excess(160, &total, None, None, &mut evicted);
        let shard = clock.read_shard(0);
        assert_eq!(shard.slots.len(), 16);
        assert!(
            shard.slots.capacity() <= shard.slots.len() * 4 + 256,
            "slot capacity {} did not shrink relative to {} live slots",
            shard.slots.capacity(),
            shard.slots.len()
        );
        drop(shard);
        clock.assert_invariants();
    }

    #[test]
    fn protected_entries_isolates_shards_and_switches_to_binary_search_above_threshold() {
        let mut p = ProtectedEntries::None;
        let count_s3 = PROTECTED_BINARY_SEARCH_THRESHOLD + 8;

        // Shard 1 gets 2 entries (linear), shard 3 gets >16 entries (sorted binary search).
        let s1_start = p.len();
        p.record(1, 100, 1, count_s3 + 2);
        p.record(1, 200, 2, count_s3 + 2);
        p.finish_shard(1, s1_start);

        let s3_start = p.len();
        for i in (0..count_s3 as u64).rev() {
            p.record(3, i * 17, i, count_s3 + 2);
        }
        p.finish_shard(3, s3_start);

        assert!(matches!(p.for_shard(0), ProtectedShard::Empty));
        assert!(matches!(p.for_shard(1), ProtectedShard::Linear(_)));
        assert!(matches!(p.for_shard(3), ProtectedShard::Sorted(_)));

        let s1 = p.for_shard(1);
        assert!(s1.contains(100, 1));
        assert!(s1.contains(200, 2));
        assert!(!s1.contains(100, 2));

        let s3 = p.for_shard(3);
        for i in 0..count_s3 as u64 {
            assert!(s3.contains(i * 17, i));
            assert!(!s3.contains(i * 17, i + 1));
        }
        assert!(!s3.contains(100, 1));
    }
}
