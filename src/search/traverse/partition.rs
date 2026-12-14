//! Snapshot metadata validation.
//!
//! Search is strictly read-only and never inspects split/merge transitions:
//! every root is `Ready` and every non-root partition is reached purely via its
//! unique incoming `ChildEntry` (Invariant 3).

use crate::api::{Error, ErrorKind, Result};
use crate::search::predicate::CompiledPredicate;
use crate::storage::values::{PartitionHeader, PartitionState};

use super::VisitContext;
use super::frontier::{Frontier, FrontierEntry};

/// A funded, metadata-validated visit with a non-empty body to load.
pub(super) struct PreparedVisit<'a> {
    pub(super) entry: FrontierEntry,
    pub(super) header: PartitionHeader,
    pub(super) predicate: Option<&'a CompiledPredicate>,
}

/// Validates one charged visit's metadata and skips authoritatively empty
/// partition bodies.
pub(super) fn prepare<'a>(
    context: &VisitContext<'a>,
    frontier: &mut Frontier,
    entry: FrontierEntry,
    header: PartitionHeader,
) -> Result<Option<PreparedVisit<'a>>> {
    let predicate = context.predicate_for_tree(entry.tree);

    // Every Child Entry descends exactly one level, so a referenced
    // partition's Header must agree with the level its edge established;
    // the same check rejects cycles before they can repeat a partition.
    if let Some(expected) = entry.expected_level
        && header.level() != expected.get()
    {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let level = header.level();

    if entry.is_root() && (!header.is_root() || header.state() != PartitionState::Ready) {
        return Err(Error::new(ErrorKind::Corruption));
    }

    // The exact count authoritatively proves an empty internal body has no Child Entries.
    if level > 1 && header.entry_count() == 0 {
        return Ok(None);
    }

    if level > 1 {
        return Ok(Some(PreparedVisit {
            entry,
            header,
            predicate: None,
        }));
    }

    // Mandatory roots never advance the forest-wide beam progress.
    if !entry.is_root() {
        frontier.record_leaf_visit();
    }
    // The exact Leaf Counter count authoritatively proves emptiness.
    if header.entry_count() == 0 {
        return Ok(None);
    }
    Ok(Some(PreparedVisit {
        entry,
        header,
        predicate,
    }))
}
