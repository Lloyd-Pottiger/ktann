//! Generic dense 2-bit Clock hash table and `N`-way sharded byte-bounded tier
//! backing [`super::PartitionCache`].
//!
//! Each [`ClockShard`] stores entries in a 100% dense `Vec<ClockSlot<K, V>>`
//! indexed by an intrusive XXH3-64 bucket table (`Vec<u32>`). Evictions use
//! `Vec::swap_remove` and relink the single moved slot in O(1), avoiding free
//! lists, doubly linked queue pointers, and sparse-arena compaction.
//!
//! [`ShardedClock`] instantiates `N` cache-line-aligned shards (`N = 16` for
//! all production tiers), tracking exact tier bytes in one `AtomicU64` and
//! never holding more than one shard lock at a time.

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

/// Initial 2-bit Clock frequency assigned to freshly installed or upgraded
/// slots so concurrent post-trim passes evict older cold entries first.
const INITIAL_FREQUENCY: u8 = 1;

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
    Installed { added: u64, removed: u64 },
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
    ) -> (Option<V>, CacheLookupResult) {
        let (entry, result) = self.lookup_with_epoch(hash, key, epoch, false);
        (entry.map(|(_, val)| val), result)
    }

    pub(super) fn lookup_with_epoch(
        &self,
        hash: u64,
        key: K::Ref<'_>,
        epoch: u64,
        return_stale: bool,
    ) -> (Option<(u64, V)>, CacheLookupResult) {
        let Some(idx) = self.find_slot(hash, key) else {
            return (None, CacheLookupResult::Miss);
        };
        let slot = &self.slots[idx];
        if slot.epoch == epoch {
            bump_frequency(&slot.frequency);
            return (
                Some((slot.epoch, slot.value.clone())),
                CacheLookupResult::Hit,
            );
        }
        if slot.epoch < epoch {
            return (
                return_stale.then(|| (slot.epoch, slot.value.clone())),
                CacheLookupResult::StaleMiss,
            );
        }
        (None, CacheLookupResult::Miss)
    }

    /// Returns a cloned value for `key` regardless of epoch and touches its
    /// 2-bit Clock frequency counter.
    #[inline]
    pub(super) fn lookup_any_epoch(&self, hash: u64, key: K::Ref<'_>) -> Option<V> {
        self.lookup_any_epoch_with_epoch(hash, key)
            .map(|(_, val)| val)
    }

    /// Returns `(epoch, value)` for `key` regardless of epoch and touches its
    /// 2-bit Clock frequency counter.
    #[inline]
    pub(super) fn lookup_any_epoch_with_epoch(
        &self,
        hash: u64,
        key: K::Ref<'_>,
    ) -> Option<(u64, V)> {
        let idx = self.find_slot(hash, key)?;
        let slot = &self.slots[idx];
        bump_frequency(&slot.frequency);
        Some((slot.epoch, slot.value.clone()))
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
            let freq = slot.frequency.get_mut();
            if slot.epoch < epoch {
                slot.epoch = epoch;
                *freq = INITIAL_FREQUENCY;
            } else {
                *freq = (*freq).max(INITIAL_FREQUENCY);
            }
            slot.bytes = bytes;
            self.bytes = self.bytes.saturating_sub(old_bytes).saturating_add(bytes);
            return InsertOutcome::Installed {
                added: bytes,
                removed: old_bytes,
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
            frequency: AtomicU8::new(INITIAL_FREQUENCY),
        });
        self.link_bucket(idx, hash);
        self.bytes = self.bytes.saturating_add(bytes);
        InsertOutcome::Installed {
            added: bytes,
            removed: 0,
        }
    }

    /// Sweeps the 2-bit Clock hand until `target_freed` bytes are evicted,
    /// `max_demotions` hot slots are decremented, or the shard is empty.
    /// Returns the bytes freed.
    fn evict_bytes(
        &mut self,
        target_freed: u64,
        max_demotions: Option<usize>,
        evicted: &mut Vec<V>,
    ) -> u64 {
        let mut freed = 0_u64;
        let mut demotions = 0_usize;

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
                if max_demotions.is_some_and(|limit| demotions >= limit) {
                    break;
                }
                continue;
            }
            let (removed_bytes, val) = self.remove_at(idx);
            evicted.push(val);
            freed = freed.saturating_add(removed_bytes);
        }
        if freed > 0 {
            self.maybe_shrink();
        }
        freed
    }

    /// Removes every slot satisfying `pred`, visiting each slot exactly once,
    /// and returns the bytes freed.
    fn remove_matching(
        &mut self,
        pred: &impl Fn(&mut ClockSlot<K, V>) -> bool,
        evicted: &mut Vec<V>,
    ) -> u64 {
        let mut freed = 0_u64;
        let mut idx = 0_usize;
        while idx < self.slots.len() {
            if pred(&mut self.slots[idx]) {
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

/// Summary of one shard-batched install pass on [`ShardedClock`].
pub(super) struct InstallSummary {
    pub(super) installed: u64,
    pub(super) skipped_stale: u64,
}

/// Byte-accounted `N`-way sharded 2-bit Clock tier (`N = 16` across all
/// production tiers).
pub(super) struct ShardedClock<K, V, const N: usize> {
    used_bytes: AtomicU64,
    evict_cursor: AtomicUsize,
    shards: [ShardLock<K, V>; N],
}

impl<K: SlotKey, V: Clone, const N: usize> ShardedClock<K, V, N> {
    pub(super) fn new() -> Self {
        const { assert!(N.is_power_of_two()) };
        Self {
            used_bytes: AtomicU64::new(0),
            evict_cursor: AtomicUsize::new(0),
            shards: std::array::from_fn(|_| ShardLock(RwLock::new(ClockShard::new()))),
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
        self.shards[idx]
            .0
            .write()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Looks up each key at any epoch without emitting metrics, eagerly bumping
    /// the 2-bit Clock frequency of any resident slot and locking each touched
    /// shard at most once.
    pub(super) fn peek_batch_with_epoch<'a>(
        &self,
        len: usize,
        key_at: impl Fn(usize) -> K::Ref<'a>,
    ) -> Vec<Option<(u64, V)>> {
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
                    out[idx] = shard.lookup_any_epoch_with_epoch(hash, key_at(idx));
                }
            },
        );
        out
    }

    /// Installs validated entries grouped by shard, initializing freshly
    /// installed or upgraded slots at `frequency = 1`.
    pub(super) fn install_slots(
        &self,
        items: &mut [Option<SlotItem<K, V>>],
        reject_same_epoch: fn(&V, &V) -> bool,
        evicted: &mut Vec<V>,
    ) -> InstallSummary {
        let batch_len = items.len();
        let mut summary = InstallSummary {
            installed: 0,
            skipped_stale: 0,
        };
        if batch_len == 0 {
            return summary;
        }
        for_each_shard_group::<N, _>(
            batch_len,
            &mut (items, &mut summary),
            |(items, _), i| items[i].as_ref().map(|item| K::hash_ref(item.key.as_ref())),
            |(items, summary), s, group| {
                let mut shard = self.write_shard(s);
                let (mut added_total, mut removed_total) = (0_u64, 0_u64);
                for (idx, hash) in group {
                    let Some(item) = items[idx].take() else {
                        continue;
                    };
                    match shard.insert(hash, item, reject_same_epoch, evicted) {
                        InsertOutcome::Installed { added, removed } => {
                            added_total = added_total.saturating_add(added);
                            removed_total = removed_total.saturating_add(removed);
                            summary.installed += 1;
                        }
                        InsertOutcome::SkippedStale => summary.skipped_stale += 1,
                    }
                }
                if added_total != 0 || removed_total != 0 {
                    apply_atomic_delta(&self.used_bytes, added_total, removed_total);
                }
            },
        );
        summary
    }

    /// Trims entries round-robin across shards without holding more than one
    /// shard lock until `total_bytes() <= target_bytes` or this tier is empty,
    /// returning the accounted bytes freed.
    pub(super) fn trim_excess(
        &self,
        target_bytes: u64,
        total_bytes: &impl Fn() -> u64,
        evicted: &mut Vec<V>,
    ) -> u64 {
        if total_bytes() <= target_bytes || self.used_bytes() == 0 {
            return 0;
        }
        let mut total_freed = 0_u64;
        let mut shard_idx = if N == 1 {
            0
        } else {
            self.evict_cursor.fetch_add(1, Ordering::Relaxed) & (N - 1)
        };
        let (mut visited, mut empty_streak) = (0_usize, 0_usize);

        while total_bytes() > target_bytes && self.used_bytes() > 0 {
            let current_shard = shard_idx;
            if N > 1 {
                shard_idx = (shard_idx + 1) & (N - 1);
            }
            visited = visited.saturating_add(1);

            let mut shard = self.write_shard(current_shard);
            let total = total_bytes();
            if total <= target_bytes {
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
            empty_streak = 0;
            let target = ((total - target_bytes) / (N as u64)).max(1);
            let single_shard = N == 1 || shard.bytes >= self.used_bytes();
            let max_demotions = (!single_shard).then(|| 256_usize.min(shard.slots.len()));
            let freed = shard.evict_bytes(target, max_demotions, evicted);
            if freed > 0 {
                self.used_bytes.fetch_sub(freed, Ordering::AcqRel);
                total_freed = total_freed.saturating_add(freed);
            }
        }
        if N > 1 && visited > 1 {
            self.evict_cursor.fetch_add(visited - 1, Ordering::Relaxed);
        }
        total_freed
    }

    /// Runs one aging pass: evicts every entry whose Clock frequency is already
    /// zero and decrements the rest, returning the accounted bytes freed.
    ///
    /// Unlike [`Self::trim_excess`], the pass visits each entry exactly once
    /// regardless of byte pressure, so only entries that are not read between
    /// passes are ever evicted.
    pub(super) fn evict_idle(&self) -> u64 {
        self.remove_where(|slot| {
            let frequency = slot.frequency.get_mut();
            let idle = *frequency == 0;
            *frequency = frequency.saturating_sub(1);
            idle
        })
    }

    /// Removes every entry whose key satisfies `pred`, returning the total
    /// accounted bytes freed while dropping evicted payloads outside every
    /// shard lock.
    pub(super) fn remove_matching(&self, pred: impl Fn(&K) -> bool) -> u64 {
        self.remove_where(|slot| pred(&slot.key))
    }

    /// Removes every slot satisfying `pred`, holding one shard lock at a time.
    fn remove_where(&self, pred: impl Fn(&mut ClockSlot<K, V>) -> bool) -> u64 {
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
fn apply_atomic_delta(counter: &AtomicU64, added: u64, removed: u64) {
    if added > removed {
        counter.fetch_add(added - removed, Ordering::AcqRel);
    } else if removed > added {
        counter.fetch_sub(removed - added, Ordering::AcqRel);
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
    use super::{ShardedClock, SlotItem, SlotKey};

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
            |_, _| false,
            &mut evicted,
        );
        assert_eq!(clock.peek_batch_with_epoch(1, |_| 1), vec![Some((1, 1))]);

        // Pre-evicting to make room for a 100-byte entry must evict untouched key `2`, keeping peek-warmed `1`.
        clock.trim_excess(100, &total, &mut evicted);
        clock.install_slots(&mut [item(3, 1, 100)], |_, _| false, &mut evicted);
        assert_eq!(evicted, vec![2]);
        assert_eq!(
            clock.peek_batch_with_epoch(3, |i| (i + 1) as u64),
            vec![Some((1, 1)), None, Some((1, 3))]
        );
        clock.assert_invariants();
    }

    #[test]
    fn slot_tables_shrink_and_stay_bounded_after_mass_eviction() {
        let clock: ShardedClock<TestKey, u64, 1> = ShardedClock::new();
        let mut evicted = Vec::new();
        let total = || clock.used_bytes();

        let mut batch: Vec<_> = (0..1_024_u64).map(|k| item(k, 1, 10)).collect();
        clock.install_slots(&mut batch, |_, _| false, &mut evicted);
        assert_eq!(clock.len(), 1_024);

        // Trim down to 16 entries and verify slot table capacity shrinks tightly.
        clock.trim_excess(160, &total, &mut evicted);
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
}
