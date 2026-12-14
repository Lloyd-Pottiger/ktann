//! Byte-bounded, sharded process-local hint cache mapping
//! `(LogicalIndexId, TreeKey)` to its most recently observed
//! `(TreeId, root PartitionKey)`.
//!
//! Hints are never authoritative: single-tree reads and foreground writes
//! validate `Header(hint_tree_id, hint_root).is_root()` in the operation's own
//! snapshot and fall back to `TreeManifest` when the hint is missing or stale,
//! then record what they observed. The latest observation always wins: root
//! Partition Keys come from per-Runtime `KeyPool` chunks and are not ordered
//! across Runtimes, so a newer root may be numerically smaller. A concurrent
//! older-snapshot observation can therefore regress a hint, which costs at
//! most one fallback before the next observation repairs it.
//!
//! An unsplit zero-Tree-Key tree is `(TreeId::INITIAL, PartitionKey::INITIAL_ROOT)`
//! by construction and consumes no entry.
//!
//! Eviction uses 16 shards, each with two generations (`active` and
//! `previous`) under a `RwLock`. Inserting into a full `active` generation
//! rotates it into `previous` and drops the old `previous`, so only entries not
//! touched for a full generation are lost; `get` promotes `previous` hits back
//! into `active`. Hot hits take a shared lock and allocate nothing.

use std::collections::HashMap;
use std::sync::{PoisonError, RwLock};

use xxhash_rust::xxh3::xxh3_64_with_seed;

use crate::api::{LogicalIndexId, PartitionKey, TreeId};
use crate::storage::keys::TreeKey;

/// Number of independent shards (power of two).
const NUM_SHARDS: usize = 16;

/// Total memory budget across all shards and both generations.
const MAX_ROOT_HINT_BYTES: usize = 64 * 1024 * 1024;

/// Per-entry accounting overhead beyond the Tree Key bytes (hash table slot,
/// boxed key pointer, hint value, and load-factor cushion).
const ENTRY_FIXED_BYTES: usize = size_of::<Box<[u8]>>() + size_of::<Hint>() + 64;

type Hint = (TreeId, PartitionKey);

/// One generation: per-index maps so a dropped index detaches in O(1) and
/// lookups by `&[u8]` allocate nothing.
type Generation = HashMap<LogicalIndexId, HashMap<Box<[u8]>, Hint>>;

#[derive(Default)]
struct HintShard {
    active: Generation,
    /// Accounted bytes of `active`; `previous` is bounded by the same budget
    /// because it is always a former `active`.
    active_bytes: usize,
    previous: Generation,
}

impl HintShard {
    fn get_in(generation: &Generation, index: LogicalIndexId, tree_key: &[u8]) -> Option<Hint> {
        generation.get(&index)?.get(tree_key).copied()
    }

    fn remove_in(
        generation: &mut Generation,
        index: LogicalIndexId,
        tree_key: &[u8],
    ) -> Option<(Box<[u8]>, Hint)> {
        let entries = generation.get_mut(&index)?;
        let removed = entries.remove_entry(tree_key)?;
        if entries.is_empty() {
            generation.remove(&index);
        }
        Some(removed)
    }

    /// Inserts a key absent from `active`, rotating generations first when
    /// `active` would exceed `half_capacity`. Returns the dropped generation so
    /// the caller frees it outside the lock.
    fn insert_active(
        &mut self,
        half_capacity: usize,
        index: LogicalIndexId,
        key: Box<[u8]>,
        hint: Hint,
    ) -> Option<Generation> {
        let size = entry_bytes(key.len());
        let dropped = (self.active_bytes.saturating_add(size) > half_capacity).then(|| {
            self.active_bytes = 0;
            let active = std::mem::take(&mut self.active);
            std::mem::replace(&mut self.previous, active)
        });
        self.active.entry(index).or_default().insert(key, hint);
        self.active_bytes = self.active_bytes.saturating_add(size);
        dropped
    }

    /// Sets the hint for `(index, tree_key)`, reusing the key buffer of a
    /// `previous` entry when present.
    fn set(
        &mut self,
        half_capacity: usize,
        index: LogicalIndexId,
        tree_key: &[u8],
        hint: Hint,
    ) -> Option<Generation> {
        if let Some(existing) = self
            .active
            .get_mut(&index)
            .and_then(|entries| entries.get_mut(tree_key))
        {
            *existing = hint;
            return None;
        }
        let key = Self::remove_in(&mut self.previous, index, tree_key)
            .map_or_else(|| Box::from(tree_key), |(key, _)| key);
        self.insert_active(half_capacity, index, key, hint)
    }

    fn remove(&mut self, index: LogicalIndexId, tree_key: &[u8]) {
        if let Some((key, _)) = Self::remove_in(&mut self.active, index, tree_key) {
            self.active_bytes = self.active_bytes.saturating_sub(entry_bytes(key.len()));
        }
        Self::remove_in(&mut self.previous, index, tree_key);
    }
}

const fn entry_bytes(tree_key_len: usize) -> usize {
    ENTRY_FIXED_BYTES.saturating_add(tree_key_len)
}

fn shard_index(index: LogicalIndexId, tree_key: &[u8]) -> usize {
    (xxh3_64_with_seed(tree_key, index.get()) as usize) & (NUM_SHARDS - 1)
}

/// Byte-bounded advisory cache of `(LogicalIndexId, TreeKey) -> (TreeId, root)`
/// mappings owned by one [`super::Runtime`].
pub(crate) struct RootHintCache {
    shards: [RwLock<HintShard>; NUM_SHARDS],
    /// Byte budget of one generation of one shard.
    half_capacity: usize,
}

impl RootHintCache {
    /// Creates an empty root-hint cache with the default byte budget.
    pub(crate) fn new() -> Self {
        Self::with_shard_capacity_bytes(MAX_ROOT_HINT_BYTES / NUM_SHARDS)
    }

    fn with_shard_capacity_bytes(shard_capacity_bytes: usize) -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::default()),
            half_capacity: shard_capacity_bytes / 2,
        }
    }

    fn shard(&self, index: LogicalIndexId, tree_key: &[u8]) -> &RwLock<HintShard> {
        &self.shards[shard_index(index, tree_key)]
    }

    /// Returns the hinted `(TreeId, root)` for `(index, tree_key)`.
    ///
    /// An uncached zero-Tree-Key tree returns its unsplit identity; an
    /// uncached keyed tree returns `None`, so callers read `TreeManifest`.
    pub(crate) fn get(&self, index: LogicalIndexId, tree_key: &TreeKey) -> Option<Hint> {
        let key = tree_key.as_bytes();
        let shard = self.shard(index, key);
        let previous_hit = {
            let state = shard.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(hit) = HintShard::get_in(&state.active, index, key) {
                return Some(hit);
            }
            HintShard::get_in(&state.previous, index, key)
        };
        if let Some(hit) = previous_hit {
            // Best-effort promotion that never blocks; re-checking under the
            // write lock means a concurrently evicted or updated entry is
            // neither resurrected nor overwritten.
            let dropped = shard.try_write().ok().and_then(|mut state| {
                if HintShard::get_in(&state.active, index, key).is_some() {
                    return None;
                }
                let (owned, hint) = HintShard::remove_in(&mut state.previous, index, key)?;
                state.insert_active(self.half_capacity, index, owned, hint)
            });
            drop(dropped);
            return Some(hit);
        }
        key.is_empty()
            .then_some((TreeId::INITIAL, PartitionKey::INITIAL_ROOT))
    }

    /// Records the `(TreeId, root)` most recently observed for `(index, tree_key)`.
    pub(crate) fn note(
        &self,
        index: LogicalIndexId,
        tree_key: &TreeKey,
        tree_id: TreeId,
        root: PartitionKey,
    ) {
        let key = tree_key.as_bytes();
        let mut state = self
            .shard(index, key)
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if key.is_empty() && (tree_id, root) == (TreeId::INITIAL, PartitionKey::INITIAL_ROOT) {
            state.remove(index, key);
            return;
        }
        let dropped = state.set(self.half_capacity, index, key, (tree_id, root));
        drop(state);
        drop(dropped);
    }

    /// Evicts all hints belonging to a dropped Logical Index.
    pub(crate) fn evict_index(&self, index: LogicalIndexId) {
        for shard in &self.shards {
            let detached = {
                let mut state = shard.write().unwrap_or_else(PoisonError::into_inner);
                let active = state.active.remove(&index);
                let freed: usize = active
                    .iter()
                    .flat_map(HashMap::keys)
                    .map(|key| entry_bytes(key.len()))
                    .sum();
                state.active_bytes = state.active_bytes.saturating_sub(freed);
                (active, state.previous.remove(&index))
            };
            drop(detached);
        }
    }

    /// Drops all cached hints on Runtime shutdown.
    pub(crate) fn clear(&self) {
        for shard in &self.shards {
            let drained =
                std::mem::take(&mut *shard.write().unwrap_or_else(PoisonError::into_inner));
            drop(drained);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, Value};
    use crate::storage::test_support::{empty_tree_key, i64_tree_key, id, pk, tid};

    #[test]
    fn latest_observation_wins_even_when_root_decreases() {
        let cache = RootHintCache::new();
        let empty = empty_tree_key();
        let unsplit = Some((TreeId::INITIAL, PartitionKey::INITIAL_ROOT));
        assert_eq!(cache.get(id(1), &empty), unsplit);

        // Roots allocated from different Runtimes' KeyPool chunks are not
        // ordered: a later root split may produce a smaller Partition Key.
        cache.note(id(1), &empty, TreeId::INITIAL, pk(65_538));
        cache.note(id(1), &empty, TreeId::INITIAL, pk(10));
        assert_eq!(cache.get(id(1), &empty), Some((TreeId::INITIAL, pk(10))));

        let keyed = i64_tree_key(7);
        assert_eq!(cache.get(id(1), &keyed), None);
        cache.note(id(1), &keyed, tid(3), pk(65_538));
        cache.note(id(1), &keyed, tid(3), pk(10));
        assert_eq!(cache.get(id(1), &keyed), Some((tid(3), pk(10))));

        // Observing the unsplit zero-Tree-Key identity releases its entry.
        cache.note(id(1), &empty, TreeId::INITIAL, PartitionKey::INITIAL_ROOT);
        assert_eq!(cache.get(id(1), &empty), unsplit);
        let shard = cache.shard(id(1), empty.as_bytes()).read().unwrap();
        assert_eq!(HintShard::get_in(&shard.active, id(1), &[]), None);
        drop(shard);

        cache.evict_index(id(1));
        assert_eq!(cache.get(id(1), &keyed), None);
        cache.note(id(1), &keyed, tid(3), pk(11));
        cache.clear();
        assert_eq!(cache.get(id(1), &keyed), None);
    }

    #[test]
    fn two_generation_eviction_keeps_hot_entries_and_stays_byte_bounded() {
        let shard_cap = 2_048;
        let cache = RootHintCache::with_shard_capacity_bytes(shard_cap);
        let hot = i64_tree_key(1);
        let target_shard = shard_index(id(1), hot.as_bytes());
        cache.note(id(1), &hot, tid(10), pk(1));

        // Force rotations on the hot entry's shard; reading it every few
        // inserts keeps promoting it out of `previous`.
        let mut inserted = 0usize;
        let mut candidate = 2_i64;
        while inserted < 24 {
            let tree_key = i64_tree_key(candidate);
            candidate += 1;
            if shard_index(id(1), tree_key.as_bytes()) != target_shard {
                continue;
            }
            cache.note(id(1), &tree_key, tid(candidate as u64 + 10), pk(1));
            inserted += 1;
            if inserted.is_multiple_of(4) {
                assert_eq!(cache.get(id(1), &hot), Some((tid(10), pk(1))));
            }
        }

        let wide = TreeKey::encode(&[DataType::String], &[Value::String("a".repeat(512))]).unwrap();
        cache.note(id(1), &wide, tid(99), pk(5));
        for shard in &cache.shards {
            let state = shard.read().unwrap();
            assert!(state.active_bytes <= cache.half_capacity);
        }
    }
}
