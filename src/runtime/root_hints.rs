//! Byte-bounded, sharded process-local hint cache mapping
//! `(LogicalIndexId, TreeKey)` to its most recently observed
//! `(TreeId, root PartitionKey)`.
//!
//! Hints are never authoritative: steady-state single-tree reads and foreground
//! writes validate `Header(hint_tree_id, hint_root).is_root()` in RTT 1
//! (falling back to `TreeManifest` on the rare root-split flip or stale hint).
//! Unsplit zero-Tree-Key trees default to `(TreeId::INITIAL, PartitionKey::INITIAL_ROOT)`
//! and consume zero cache entries.
//!
//! Eviction uses 16 independent shards, each with two byte-bounded generations
//! (`active` + `previous`, half of the shard byte budget each) under a `RwLock`:
//! hot hits take a shared read lock with zero heap allocation, and rotating
//! `active` into `previous` drops only cold entries instead of wiping the entire
//! table at once.

use std::collections::HashMap;
use std::sync::{PoisonError, RwLock};

use xxhash_rust::xxh3::xxh3_64_with_seed;

use crate::api::{LogicalIndexId, PartitionKey, TreeId};
use crate::storage::keys::TreeKey;

/// Number of independent shards (power of two).
const NUM_SHARDS: usize = 16;

/// Total memory budget across all shards and both generations (64 MiB default).
const MAX_ROOT_HINT_BYTES: usize = 64 * 1024 * 1024;

/// Per-entry fixed accounting overhead (hash table slot, `Box<[u8]>` fat pointer,
/// value tuple, and map load-factor cushion).
const ENTRY_FIXED_BYTES: usize = size_of::<Box<[u8]>>() + size_of::<(TreeId, PartitionKey)>() + 64;

type HintTarget = (TreeId, PartitionKey);

/// Per-index entries inside one generation of one shard, tracking exact
/// accounted bytes so index eviction runs in O(1) inside the lock.
#[derive(Default)]
struct IndexBucket {
    entries: HashMap<Box<[u8]>, HintTarget>,
    bytes: usize,
}

type IndexMap = HashMap<LogicalIndexId, IndexBucket>;

struct HintShard {
    closed: bool,
    active: IndexMap,
    active_bytes: usize,
    previous: IndexMap,
    half_capacity_bytes: usize,
}

impl HintShard {
    fn new(shard_capacity_bytes: usize) -> Self {
        Self {
            closed: false,
            active: HashMap::new(),
            active_bytes: 0,
            previous: HashMap::new(),
            half_capacity_bytes: (shard_capacity_bytes / 2).max(1),
        }
    }

    fn get_in(
        map: &IndexMap,
        index: LogicalIndexId,
        tree_key: &[u8],
    ) -> Option<(TreeId, PartitionKey)> {
        map.get(&index)?.entries.get(tree_key).copied()
    }

    fn remove_entry_in(
        map: &mut IndexMap,
        total_bytes: Option<&mut usize>,
        index: LogicalIndexId,
        tree_key: &[u8],
    ) -> Option<(Box<[u8]>, HintTarget)> {
        let bucket = map.get_mut(&index)?;
        let removed = bucket.entries.remove_entry(tree_key)?;
        let size = entry_bytes(removed.0.len());
        bucket.bytes = bucket.bytes.saturating_sub(size);
        if let Some(total) = total_bytes {
            *total = total.saturating_sub(size);
        }
        if bucket.entries.is_empty() {
            map.remove(&index);
        }
        Some(removed)
    }

    /// Inserts an already-owned `(key, value)` into `active`, rotating `active`
    /// into `previous` when `active` would exceed its half-budget. Returns any
    /// displaced generation map so callers drop it outside the lock.
    fn insert_owned_active(
        &mut self,
        index: LogicalIndexId,
        key: Box<[u8]>,
        value: (TreeId, PartitionKey),
    ) -> Option<IndexMap> {
        let size = entry_bytes(key.len());
        if size > self.half_capacity_bytes {
            return None;
        }
        let displaced = if self.active_bytes.saturating_add(size) > self.half_capacity_bytes {
            let old_previous = std::mem::take(&mut self.previous);
            self.previous = std::mem::take(&mut self.active);
            self.active_bytes = 0;
            Some(old_previous)
        } else {
            None
        };
        let bucket = self.active.entry(index).or_default();
        bucket.entries.insert(key, value);
        bucket.bytes = bucket.bytes.saturating_add(size);
        self.active_bytes = self.active_bytes.saturating_add(size);
        displaced
    }

    /// Promotes an entry still present in `previous` into `active` without
    /// reallocating its key buffer or resurrecting an evicted/updated entry.
    fn promote_from_previous(
        &mut self,
        index: LogicalIndexId,
        tree_key: &[u8],
    ) -> Option<IndexMap> {
        if self.closed || Self::get_in(&self.active, index, tree_key).is_some() {
            return None;
        }
        let (owned_key, value) = Self::remove_entry_in(&mut self.previous, None, index, tree_key)?;
        self.insert_owned_active(index, owned_key, value)
    }

    /// Records `(index, tree_key) -> value` in `active`, enforcing monotonic
    /// `root` progression for the same `TreeId` so stale snapshots cannot
    /// downgrade a newer root split.
    fn note_active(
        &mut self,
        index: LogicalIndexId,
        tree_key: &[u8],
        value: (TreeId, PartitionKey),
    ) -> Option<IndexMap> {
        if self.closed {
            return None;
        }
        let size = entry_bytes(tree_key.len());
        if size > self.half_capacity_bytes {
            return None;
        }
        if let Some(existing) = self
            .active
            .get_mut(&index)
            .and_then(|bucket| bucket.entries.get_mut(tree_key))
        {
            if !is_stale_root(*existing, value) {
                *existing = value;
            }
            return None;
        }
        if let Some(existing) = Self::get_in(&self.previous, index, tree_key)
            && is_stale_root(existing, value)
        {
            return None;
        }
        let owned_key = Self::remove_entry_in(&mut self.previous, None, index, tree_key)
            .map_or_else(|| Box::from(tree_key), |(key, _)| key);
        self.insert_owned_active(index, owned_key, value)
    }

    /// Detaches all entries for `index` in O(1) so callers drop the buckets
    /// outside the shard lock.
    fn detach_index(
        &mut self,
        index: LogicalIndexId,
    ) -> (Option<IndexBucket>, Option<IndexBucket>) {
        let active = self.active.remove(&index);
        if let Some(bucket) = &active {
            self.active_bytes = self.active_bytes.saturating_sub(bucket.bytes);
        }
        let previous = self.previous.remove(&index);
        (active, previous)
    }

    /// Closes this shard for shutdown and returns its maps to drop outside the lock.
    fn close_and_drain(&mut self) -> (IndexMap, IndexMap) {
        self.closed = true;
        self.active_bytes = 0;
        (
            std::mem::take(&mut self.active),
            std::mem::take(&mut self.previous),
        )
    }
}

/// Returns `true` when `candidate` is an older or equal root for the same
/// `TreeId` (root Partition Keys advance strictly monotonically on root split).
const fn is_stale_root(
    existing: (TreeId, PartitionKey),
    candidate: (TreeId, PartitionKey),
) -> bool {
    existing.0.get() == candidate.0.get() && existing.1.get() >= candidate.1.get()
}

const fn entry_bytes(tree_key_len: usize) -> usize {
    ENTRY_FIXED_BYTES.saturating_add(tree_key_len)
}

fn shard_index(index: LogicalIndexId, tree_key: &[u8]) -> usize {
    (xxh3_64_with_seed(tree_key, index.get()) as usize) & (NUM_SHARDS - 1)
}

/// Byte-bounded, 16-way sharded advisory cache of
/// `(LogicalIndexId, TreeKey) -> (TreeId, root)` mappings owned by one
/// [`super::Runtime`].
pub(crate) struct RootHintCache {
    shards: [RwLock<HintShard>; NUM_SHARDS],
}

impl RootHintCache {
    /// Creates an empty root-hint cache with the default 64 MiB byte budget.
    pub(crate) fn new() -> Self {
        Self::with_shard_capacity_bytes(MAX_ROOT_HINT_BYTES / NUM_SHARDS)
    }

    fn with_shard_capacity_bytes(shard_capacity_bytes: usize) -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(HintShard::new(shard_capacity_bytes))),
        }
    }

    fn shard(&self, index: LogicalIndexId, tree_key: &[u8]) -> &RwLock<HintShard> {
        &self.shards[shard_index(index, tree_key)]
    }

    /// Returns the hinted `(TreeId, root)` for `(index, tree_key)`.
    ///
    /// Zero-Tree-Key indexes (empty `TreeKey`) always default to
    /// `(TreeId::INITIAL, PartitionKey::INITIAL_ROOT)` when uncached; multi-tree
    /// indexes return `None` on a miss so callers fetch `TreeManifest` first.
    pub(crate) fn get(
        &self,
        index: LogicalIndexId,
        tree_key: &TreeKey,
    ) -> Option<(TreeId, PartitionKey)> {
        let key_bytes = tree_key.as_bytes();
        let shard = self.shard(index, key_bytes);
        let promoted = {
            let state = shard.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(hit) = HintShard::get_in(&state.active, index, key_bytes) {
                return Some(hit);
            }
            HintShard::get_in(&state.previous, index, key_bytes)
        };
        if let Some(hit) = promoted {
            // Best-effort promotion to `active` without blocking under contention;
            // re-checks `previous` under the write lock so evicted or updated
            // entries are never resurrected or downgraded.
            let displaced = if let Ok(mut state) = shard.try_write() {
                state.promote_from_previous(index, key_bytes)
            } else {
                None
            };
            drop(displaced);
            return Some(hit);
        }
        key_bytes
            .is_empty()
            .then_some((TreeId::INITIAL, PartitionKey::INITIAL_ROOT))
    }

    /// Records a newly observed authoritative `(TreeId, root)` for `(index, tree_key)`.
    pub(crate) fn note(
        &self,
        index: LogicalIndexId,
        tree_key: &TreeKey,
        tree_id: TreeId,
        root: PartitionKey,
    ) {
        let key_bytes = tree_key.as_bytes();
        // Unsplit zero-Tree-Key trees default to `(INITIAL, INITIAL_ROOT)` with
        // zero cache entries; a stale snapshot observing `INITIAL_ROOT` after a
        // root split must never downgrade or erase the cached split root.
        if key_bytes.is_empty() && tree_id == TreeId::INITIAL && root == PartitionKey::INITIAL_ROOT
        {
            return;
        }
        let shard = self.shard(index, key_bytes);
        let candidate = (tree_id, root);
        {
            let state = shard.read().unwrap_or_else(PoisonError::into_inner);
            if state.closed {
                return;
            }
            if let Some(existing) = HintShard::get_in(&state.active, index, key_bytes)
                && is_stale_root(existing, candidate)
            {
                return;
            }
        }
        let displaced = {
            let mut state = shard.write().unwrap_or_else(PoisonError::into_inner);
            state.note_active(index, key_bytes, candidate)
        };
        drop(displaced);
    }

    /// Evicts all hints belonging to a dropped Logical Index.
    pub(crate) fn evict_index(&self, index: LogicalIndexId) {
        for shard in &self.shards {
            let detached = {
                let mut state = shard.write().unwrap_or_else(PoisonError::into_inner);
                state.detach_index(index)
            };
            drop(detached);
        }
    }

    /// Drops all cached hints and closes the cache on Runtime shutdown so
    /// draining tasks cannot repopulate entries after shutdown begins.
    pub(crate) fn clear(&self) {
        for shard in &self.shards {
            let drained = {
                let mut state = shard.write().unwrap_or_else(PoisonError::into_inner);
                state.close_and_drain()
            };
            drop(drained);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, Value};
    use crate::storage::test_support::{empty_tree_key, i64_tree_key, id, pk, tid};

    fn total_bytes(cache: &RootHintCache) -> (usize, usize) {
        let mut active = 0usize;
        let mut previous = 0usize;
        for shard in &cache.shards {
            let state = shard.read().unwrap();
            active += state.active_bytes;
            previous += state.previous.values().map(|b| b.bytes).sum::<usize>();
        }
        (active, previous)
    }

    #[test]
    fn zero_tree_key_defaults_without_allocating_and_tracks_root_splits_monotonically() {
        let cache = RootHintCache::new();
        let empty = empty_tree_key();
        assert_eq!(
            cache.get(id(1), &empty),
            Some((TreeId::INITIAL, PartitionKey::INITIAL_ROOT))
        );
        cache.note(id(1), &empty, TreeId::INITIAL, PartitionKey::INITIAL_ROOT);
        assert_eq!(total_bytes(&cache), (0, 0));

        cache.note(id(1), &empty, TreeId::INITIAL, pk(9));
        assert_eq!(cache.get(id(1), &empty), Some((TreeId::INITIAL, pk(9))));

        // Stale snapshot observing INITIAL_ROOT or an older root must not downgrade pk(9).
        cache.note(id(1), &empty, TreeId::INITIAL, PartitionKey::INITIAL_ROOT);
        cache.note(id(1), &empty, TreeId::INITIAL, pk(5));
        assert_eq!(cache.get(id(1), &empty), Some((TreeId::INITIAL, pk(9))));

        // Newer split advances the root.
        cache.note(id(1), &empty, TreeId::INITIAL, pk(15));
        assert_eq!(cache.get(id(1), &empty), Some((TreeId::INITIAL, pk(15))));

        cache.evict_index(id(1));
        assert_eq!(
            cache.get(id(1), &empty),
            Some((TreeId::INITIAL, PartitionKey::INITIAL_ROOT))
        );
    }

    #[test]
    fn two_generation_eviction_keeps_hot_tenants_and_stays_byte_bounded() {
        let shard_cap = 2_048;
        let cache = RootHintCache::with_shard_capacity_bytes(shard_cap);
        let hot = i64_tree_key(1);
        let target_shard = shard_index(id(1), hot.as_bytes());
        assert_eq!(cache.get(id(1), &hot), None);
        cache.note(id(1), &hot, tid(10), pk(1));
        assert_eq!(cache.get(id(1), &hot), Some((tid(10), pk(1))));

        // Generate keys landing on `target_shard` to force rotations on that shard.
        let mut inserted = 0usize;
        let mut candidate = 2_i64;
        while inserted < 24 {
            let tk = i64_tree_key(candidate);
            candidate += 1;
            if shard_index(id(1), tk.as_bytes()) != target_shard {
                continue;
            }
            cache.note(id(1), &tk, tid(candidate as u64 + 10), pk(1));
            inserted += 1;
            if inserted.is_multiple_of(4) {
                assert_eq!(cache.get(id(1), &hot), Some((tid(10), pk(1))));
            }
        }
        assert_eq!(cache.get(id(1), &hot), Some((tid(10), pk(1))));

        // Large TreeKey (~512 B) stays within shard byte cap.
        let wide = TreeKey::encode(&[DataType::String], &[Value::String("a".repeat(512))]).unwrap();
        cache.note(id(1), &wide, tid(99), pk(5));
        for shard in &cache.shards {
            let state = shard.read().unwrap();
            let prev_bytes: usize = state.previous.values().map(|b| b.bytes).sum();
            assert!(state.active_bytes <= state.half_capacity_bytes);
            assert!(prev_bytes <= state.half_capacity_bytes);
            assert!(state.active_bytes + prev_bytes <= shard_cap);
        }
    }

    #[test]
    fn promote_from_previous_does_not_resurrect_evicted_or_overwrite_newer_entry() {
        let shard_cap = 512;
        let cache = RootHintCache::with_shard_capacity_bytes(shard_cap);
        let tk = i64_tree_key(42);
        let idx = id(1);
        let target_shard = shard_index(idx, tk.as_bytes());
        cache.note(idx, &tk, tid(2), pk(1));

        // Rotate `tk` into `previous`.
        let mut n = 100_i64;
        loop {
            let other = i64_tree_key(n);
            n += 1;
            if shard_index(idx, other.as_bytes()) != target_shard {
                continue;
            }
            cache.note(idx, &other, tid(n as u64), pk(1));
            let state = cache.shards[target_shard].read().unwrap();
            if HintShard::get_in(&state.previous, idx, tk.as_bytes()).is_some() {
                break;
            }
        }

        // A concurrent `note` updates `active` to pk(9); promotion must not downgrade it.
        cache.note(idx, &tk, tid(2), pk(9));
        {
            let mut state = cache.shards[target_shard].write().unwrap();
            let _ = state.promote_from_previous(idx, tk.as_bytes());
        }
        assert_eq!(cache.get(idx, &tk), Some((tid(2), pk(9))));

        // After `evict_index`, promotion cannot resurrect the removed key.
        cache.evict_index(idx);
        {
            let mut state = cache.shards[target_shard].write().unwrap();
            let _ = state.promote_from_previous(idx, tk.as_bytes());
        }
        assert_eq!(cache.get(idx, &tk), None);
    }

    #[test]
    fn clear_closes_cache_against_post_shutdown_notes() {
        let cache = RootHintCache::new();
        let tk = i64_tree_key(7);
        cache.note(id(1), &tk, tid(3), pk(5));
        assert_eq!(cache.get(id(1), &tk), Some((tid(3), pk(5))));

        cache.clear();
        assert_eq!(cache.get(id(1), &tk), None);
        cache.note(id(1), &tk, tid(3), pk(9));
        assert_eq!(cache.get(id(1), &tk), None);
        assert_eq!(total_bytes(&cache), (0, 0));
    }
}
