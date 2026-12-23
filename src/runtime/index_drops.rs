//! How a Runtime learns that a Logical Index is gone, and what it then releases.
//!
//! Logical Index IDs are never reused, so everything a Runtime holds for a
//! dropped index is dead: Partition Cache entries, pooled keys, and the
//! maintenance registration with its pending Fixups.
//! [`RuntimeInner::release_dropped_index`] is the one place that releases them.
//! It must run only on proof of the drop:
//!
//! - `drop_index` completed in this Runtime. Whatever its Index Name resolved
//!   to before is gone, whichever Runtime dropped it;
//! - an operation on an open handle, or maintenance, found the Index Manifest
//!   absent. The manifest existed when the handle was created and only a drop
//!   removes it;
//! - opening an Index Name resolved to a newer Logical Index, or to none, where
//!   it had resolved to this one ([`OpenedNames`]). A name maps to one index at
//!   a time, and only a drop unmaps it.
//!
//! None of this costs an extra backend read, and it is all that a Runtime
//! without maintenance workers can observe. An index that is neither used nor
//! named again after a remote drop goes unnoticed there.
//!
//! Every release is an optimization over hints and process-local reservations.
//! An operation still reading a snapshot from before the drop stays correct and
//! may cache some of the dead bodies again.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::api::{IndexName, LogicalIndexId};
use crate::storage::backend::Backend;
use crate::storage::values::IndexManifest;

use super::{RuntimeInner, lock_mutex};

/// Names remembered at once. Beyond it the least recently opened one is
/// forgotten, and with it only the chance to notice its replacement on open.
const MAX_OPENED_NAMES: usize = 1_024;

/// The newest Logical Index that each recently opened Index Name resolved to.
#[derive(Default)]
pub(super) struct OpenedNames {
    table: Mutex<NameTable>,
}

#[derive(Default)]
struct NameTable {
    names: HashMap<IndexName, OpenedName>,
    opens: u64,
}

struct OpenedName {
    index: LogicalIndexId,
    last_opened: u64,
}

impl OpenedNames {
    /// Records that `name` resolved to `index` and returns the index that it
    /// replaced, if any.
    ///
    /// Concurrent opens may report out of order. IDs only grow, so the larger
    /// one is the current mapping and a late report of an older index changes
    /// nothing.
    fn record(&self, name: &IndexName, index: LogicalIndexId) -> Option<LogicalIndexId> {
        let mut table = lock_mutex(&self.table);
        table.opens += 1;
        let last_opened = table.opens;
        if let Some(entry) = table.names.get_mut(name) {
            entry.last_opened = last_opened;
            let previous = entry.index;
            entry.index = previous.max(index);
            return (previous < index).then_some(previous);
        }
        if table.names.len() >= MAX_OPENED_NAMES {
            let oldest = table.names.iter().min_by_key(|(_, e)| e.last_opened);
            if let Some(oldest) = oldest.map(|(name, _)| name.clone()) {
                table.names.remove(&oldest);
            }
        }
        table
            .names
            .insert(name.clone(), OpenedName { index, last_opened });
        None
    }

    /// Returns the index that `name` last resolved to.
    pub(super) fn get(&self, name: &IndexName) -> Option<LogicalIndexId> {
        let table = lock_mutex(&self.table);
        table.names.get(name).map(|entry| entry.index)
    }

    /// Forgets `name` unless it has resolved to an index newer than `index`.
    fn forget(&self, name: &IndexName, index: LogicalIndexId) {
        let mut table = lock_mutex(&self.table);
        if table.names.get(name).is_some_and(|e| e.index == index) {
            table.names.remove(name);
        }
    }
}

impl<B: Backend> RuntimeInner<B> {
    /// Takes note of a new handle to the Active index that `name` resolved to:
    /// releases the index it replaced and registers this one for maintenance.
    ///
    /// Pass `scan_now = false` only for an index known to hold no
    /// `MaintenanceHint`, such as a freshly created or published one.
    pub(crate) fn index_opened(
        &self,
        name: &IndexName,
        manifest: &Arc<IndexManifest>,
        scan_now: bool,
    ) {
        if let Some(replaced) = self.opened_names.record(name, manifest.logical_index_id()) {
            self.release_dropped_index(replaced);
        }
        self.register_index_for_maintenance(manifest, scan_now);
    }

    /// Releases `gone`, the index that `name` had, given that an open found no
    /// mapping or a drop of the name completed.
    ///
    /// `gone` is the index that the drop removed, or what [`OpenedNames::get`]
    /// returned before the operation began. A later value could be an index
    /// created and opened in the meantime.
    pub(super) fn name_unmapped(&self, name: &IndexName, gone: Option<LogicalIndexId>) {
        if let Some(index) = gone {
            self.opened_names.forget(name, index);
            self.release_dropped_index(index);
        }
    }

    /// Releases everything this Runtime holds for a Logical Index that is
    /// proven gone, except its cached Records
    /// ([`PartitionCache::evict_index`](crate::search::cache::PartitionCache::evict_index)).
    ///
    /// It scans the cache, so callers must not repeat it for every failure on
    /// the same dead index.
    pub(crate) fn release_dropped_index(&self, index: LogicalIndexId) {
        self.unregister_index_for_maintenance(index);
        self.key_pool.evict_index(index);
        self.partition_cache.evict_index(index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(value: u64) -> LogicalIndexId {
        LogicalIndexId::new(value).expect("nonzero id")
    }

    fn name(value: usize) -> IndexName {
        IndexName::new(format!("index-{value}")).expect("valid name")
    }

    #[test]
    fn only_a_newer_index_replaces_the_one_a_name_had() {
        let names = OpenedNames::default();
        assert_eq!(names.record(&name(1), id(5)), None);
        assert_eq!(names.record(&name(1), id(5)), None);
        assert_eq!(names.record(&name(2), id(7)), None);
        assert_eq!(names.record(&name(1), id(8)), Some(id(5)));
        // An open that read the old mapping reports after the newer one.
        assert_eq!(names.record(&name(1), id(5)), None);
        assert_eq!(names.get(&name(1)), Some(id(8)));

        // An open that found no mapping reports after the name was reused.
        names.forget(&name(1), id(5));
        assert_eq!(names.get(&name(1)), Some(id(8)));
        names.forget(&name(1), id(8));
        assert_eq!(names.get(&name(1)), None);
        assert_eq!(names.get(&name(2)), Some(id(7)));
    }

    #[test]
    fn a_full_table_forgets_the_least_recently_opened_name() {
        let names = OpenedNames::default();
        for value in 0..MAX_OPENED_NAMES {
            names.record(&name(value), id(1));
        }
        names.record(&name(0), id(1));
        names.record(&name(MAX_OPENED_NAMES), id(1));
        assert_eq!(lock_mutex(&names.table).names.len(), MAX_OPENED_NAMES);
        assert_eq!(names.get(&name(0)), Some(id(1)));
        assert_eq!(names.get(&name(1)), None);
    }
}
