//! Byte-bounded process-local hint cache mapping `(LogicalIndexId, TreeKey)` to
//! its most recently observed `(TreeId, root PartitionKey)`.
//!
//! Hints are never authoritative: steady-state single-tree reads validate both
//! `TreeManifest.tree_id == hint_tree_id` and `TreeManifest.root == hint_root`
//! in RTT 1, and foreground writes validate `Header(hint_tree_id, hint_root).is_root()`
//! in RTT 1 (falling back to `TreeManifest` on the rare root-split flip).
//! Unsplit zero-Tree-Key trees default to `(TreeId::INITIAL, PartitionKey::INITIAL_ROOT)`
//! and consume zero cache entries.
//!
//! Eviction uses two byte-bounded generations (`active` + `previous`, half of
//! the byte budget each) under a `RwLock`: hot hits take a shared read lock
//! with zero heap allocation, and rotating `active` into `previous` drops only
//! cold entries instead of wiping the entire table at once.

use std::collections::HashMap;
use std::sync::{PoisonError, RwLock};

use crate::api::{LogicalIndexId, PartitionKey, TreeId};
use crate::storage::keys::TreeKey;

/// Total memory budget across both generations (16 MiB: 8 MiB active + 8 MiB previous).
const MAX_ROOT_HINT_BYTES: usize = 16 * 1024 * 1024;

/// Per-entry fixed accounting overhead (hash table slot, `Box<[u8]>` fat pointer,
/// value tuple, and map load-factor cushion).
const ENTRY_FIXED_BYTES: usize = size_of::<Box<[u8]>>() + size_of::<(TreeId, PartitionKey)>() + 64;

type IndexMap = HashMap<LogicalIndexId, HashMap<Box<[u8]>, (TreeId, PartitionKey)>>;

struct HintGenerations {
    active: IndexMap,
    active_bytes: usize,
    previous: IndexMap,
    previous_bytes: usize,
    half_capacity_bytes: usize,
}

impl HintGenerations {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            active: HashMap::new(),
            active_bytes: 0,
            previous: HashMap::new(),
            previous_bytes: 0,
            half_capacity_bytes: (capacity_bytes / 2).max(1),
        }
    }

    fn get_in(
        map: &IndexMap,
        index: LogicalIndexId,
        tree_key: &[u8],
    ) -> Option<(TreeId, PartitionKey)> {
        map.get(&index)?.get(tree_key).copied()
    }

    fn remove_in(
        map: &mut IndexMap,
        bytes: &mut usize,
        index: LogicalIndexId,
        tree_key: &[u8],
    ) -> bool {
        let Some(entries) = map.get_mut(&index) else {
            return false;
        };
        let removed = entries.remove(tree_key).is_some();
        if removed {
            *bytes = bytes.saturating_sub(entry_bytes(tree_key.len()));
            if entries.is_empty() {
                map.remove(&index);
            }
        }
        removed
    }

    fn remove_index_in(map: &mut IndexMap, bytes: &mut usize, index: LogicalIndexId) {
        if let Some(entries) = map.remove(&index) {
            let freed: usize = entries.keys().map(|key| entry_bytes(key.len())).sum();
            *bytes = bytes.saturating_sub(freed);
        }
    }

    /// Inserts or updates `(index, tree_key) -> value` in `active`, rotating
    /// `active` into `previous` when `active` would exceed its half-budget.
    /// Returns any displaced generation map so callers drop it outside locks.
    fn insert_active(
        &mut self,
        index: LogicalIndexId,
        tree_key: &[u8],
        value: (TreeId, PartitionKey),
    ) -> Option<IndexMap> {
        let size = entry_bytes(tree_key.len());
        if size > self.half_capacity_bytes {
            return None;
        }
        Self::remove_in(
            &mut self.previous,
            &mut self.previous_bytes,
            index,
            tree_key,
        );
        if let Some(existing) = self
            .active
            .get_mut(&index)
            .and_then(|entries| entries.get_mut(tree_key))
        {
            *existing = value;
            return None;
        }
        let displaced = if self.active_bytes.saturating_add(size) > self.half_capacity_bytes {
            let old_previous = std::mem::take(&mut self.previous);
            self.previous = std::mem::take(&mut self.active);
            self.previous_bytes = std::mem::replace(&mut self.active_bytes, 0);
            Some(old_previous)
        } else {
            None
        };
        self.active
            .entry(index)
            .or_default()
            .insert(Box::from(tree_key), value);
        self.active_bytes = self.active_bytes.saturating_add(size);
        displaced
    }
}

const fn entry_bytes(tree_key_len: usize) -> usize {
    ENTRY_FIXED_BYTES.saturating_add(tree_key_len)
}

/// Byte-bounded advisory cache of `(LogicalIndexId, TreeKey) -> (TreeId, root)`
/// mappings owned by one [`super::Runtime`].
pub(crate) struct RootHintCache {
    state: RwLock<HintGenerations>,
}

impl RootHintCache {
    /// Creates an empty root-hint cache with the default byte budget.
    pub(crate) fn new() -> Self {
        Self::with_capacity_bytes(MAX_ROOT_HINT_BYTES)
    }

    fn with_capacity_bytes(capacity_bytes: usize) -> Self {
        Self {
            state: RwLock::new(HintGenerations::new(capacity_bytes)),
        }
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
        let promoted = {
            let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(hit) = HintGenerations::get_in(&state.active, index, key_bytes) {
                return Some(hit);
            }
            HintGenerations::get_in(&state.previous, index, key_bytes)
        };
        if let Some(hit) = promoted {
            // Best-effort promotion to `active` without blocking under contention.
            let displaced = if let Ok(mut state) = self.state.try_write() {
                state.insert_active(index, key_bytes, hit)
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
        let is_zero_default = key_bytes.is_empty()
            && tree_id == TreeId::INITIAL
            && root == PartitionKey::INITIAL_ROOT;
        {
            let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
            if is_zero_default {
                if HintGenerations::get_in(&state.active, index, key_bytes).is_none()
                    && HintGenerations::get_in(&state.previous, index, key_bytes).is_none()
                {
                    return;
                }
            } else if HintGenerations::get_in(&state.active, index, key_bytes)
                == Some((tree_id, root))
            {
                return;
            }
        }
        let displaced = {
            let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
            let state = &mut *guard;
            if is_zero_default {
                HintGenerations::remove_in(
                    &mut state.active,
                    &mut state.active_bytes,
                    index,
                    key_bytes,
                );
                HintGenerations::remove_in(
                    &mut state.previous,
                    &mut state.previous_bytes,
                    index,
                    key_bytes,
                );
                None
            } else {
                state.insert_active(index, key_bytes, (tree_id, root))
            }
        };
        drop(displaced);
    }

    /// Evicts all hints belonging to a dropped Logical Index.
    pub(crate) fn evict_index(&self, index: LogicalIndexId) {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let state = &mut *guard;
        HintGenerations::remove_index_in(&mut state.active, &mut state.active_bytes, index);
        HintGenerations::remove_index_in(&mut state.previous, &mut state.previous_bytes, index);
    }

    /// Drops all cached hints on Runtime shutdown.
    pub(crate) fn clear(&self) {
        let (old_active, old_previous) = {
            let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
            let a = std::mem::take(&mut state.active);
            let p = std::mem::take(&mut state.previous);
            state.active_bytes = 0;
            state.previous_bytes = 0;
            (a, p)
        };
        drop(old_active);
        drop(old_previous);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, Value};
    use crate::storage::test_support::{empty_tree_key, i64_tree_key, id, pk, tid};

    #[test]
    fn zero_tree_key_defaults_without_allocating_and_tracks_root_splits() {
        let cache = RootHintCache::new();
        let empty = empty_tree_key();
        assert_eq!(
            cache.get(id(1), &empty),
            Some((TreeId::INITIAL, PartitionKey::INITIAL_ROOT))
        );
        cache.note(id(1), &empty, TreeId::INITIAL, PartitionKey::INITIAL_ROOT);
        {
            let state = cache.state.read().unwrap();
            assert_eq!(state.active_bytes, 0);
            assert_eq!(state.previous_bytes, 0);
        }
        cache.note(id(1), &empty, TreeId::INITIAL, pk(9));
        assert_eq!(cache.get(id(1), &empty), Some((TreeId::INITIAL, pk(9))));
        cache.evict_index(id(1));
        assert_eq!(
            cache.get(id(1), &empty),
            Some((TreeId::INITIAL, PartitionKey::INITIAL_ROOT))
        );
    }

    #[test]
    fn two_generation_eviction_keeps_hot_tenants_and_stays_byte_bounded() {
        let cap = 2_048;
        let cache = RootHintCache::with_capacity_bytes(cap);
        let hot = i64_tree_key(1);
        assert_eq!(cache.get(id(1), &hot), None);
        cache.note(id(1), &hot, tid(10), pk(1));
        assert_eq!(cache.get(id(1), &hot), Some((tid(10), pk(1))));

        // Fill well past half_capacity so `active` rotates into `previous` at least once.
        for i in 2..=25_i64 {
            let tk = i64_tree_key(i);
            cache.note(id(1), &tk, tid(i as u64 + 10), pk(1));
            // Keep `hot` touched across rotations so it promotes back to `active`.
            if i % 4 == 0 {
                assert_eq!(cache.get(id(1), &hot), Some((tid(10), pk(1))));
            }
        }
        assert_eq!(cache.get(id(1), &hot), Some((tid(10), pk(1))));
        // Large TreeKey (~1 KiB) stays within byte cap without wiping the hot entry if it fits.
        let wide = TreeKey::encode(&[DataType::String], &[Value::String("a".repeat(512))]).unwrap();
        cache.note(id(1), &wide, tid(99), pk(5));
        {
            let state = cache.state.read().unwrap();
            assert!(state.active_bytes <= state.half_capacity_bytes);
            assert!(state.previous_bytes <= state.half_capacity_bytes);
            assert!(state.active_bytes + state.previous_bytes <= cap);
        }
    }
}
