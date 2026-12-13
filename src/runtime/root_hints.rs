//! Lightweight process-local hint cache mapping `(LogicalIndexId, TreeKey)` to
//! its most recently observed root `PartitionKey`.
//!
//! Hints are never authoritative: steady-state single-tree reads validate
//! `TreeManifest.root == hint` in RTT 1, and foreground writes validate
//! `Header(hint).is_root()` in RTT 1 (falling back to `TreeManifest` on the
//! rare root-split flip). Unsplit trees stay at `PartitionKey::INITIAL_ROOT`
//! (`1`) and consume zero cache entries.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use crate::api::{LogicalIndexId, PartitionKey};
use crate::storage::keys::TreeKey;

/// Maximum distinct non-initial `(LogicalIndexId, TreeKey)` root hints retained.
const MAX_ROOT_HINTS: usize = 16_384;

/// Bounded advisory cache of post-root-split `(LogicalIndexId, TreeKey) -> root`
/// mappings owned by one [`super::Runtime`].
pub(crate) struct RootHintCache {
    entries: Mutex<HashMap<(LogicalIndexId, TreeKey), PartitionKey>>,
}

impl RootHintCache {
    /// Creates an empty root-hint cache.
    pub(crate) fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Returns the hinted root for `(index, tree_key)`, defaulting to
    /// [`PartitionKey::INITIAL_ROOT`] when no post-split root is cached.
    pub(crate) fn get(&self, index: LogicalIndexId, tree_key: &TreeKey) -> PartitionKey {
        let entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries
            .get(&(index, tree_key.clone()))
            .copied()
            .unwrap_or(PartitionKey::INITIAL_ROOT)
    }

    /// Records a newly observed authoritative root for `(index, tree_key)`.
    pub(crate) fn note(&self, index: LogicalIndexId, tree_key: &TreeKey, root: PartitionKey) {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        if root == PartitionKey::INITIAL_ROOT {
            entries.remove(&(index, tree_key.clone()));
            return;
        }
        let key = (index, tree_key.clone());
        if let Some(existing) = entries.get_mut(&key) {
            *existing = root;
            return;
        }
        if entries.len() >= MAX_ROOT_HINTS {
            // Hints are purely advisory and re-populate in 1 RTT; clearing on
            // overflow keeps the map bounded with O(1) amortized cost.
            entries.clear();
        }
        entries.insert(key, root);
    }

    /// Evicts all hints belonging to a dropped Logical Index.
    pub(crate) fn evict_index(&self, index: LogicalIndexId) {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|(id, _), _| *id != index);
    }

    /// Drops all cached root hints on Runtime shutdown.
    pub(crate) fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}
