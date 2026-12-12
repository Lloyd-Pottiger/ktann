//! Snapshot metadata validation and root transitions.
//!
//! Root transitions are applied before empty-body skipping so every committed
//! topology remains searchable, even when the source body is empty. Search is
//! strictly read-only and never collects or enqueues maintenance work.

use crate::api::{Error, ErrorKind, Result};
use crate::search::predicate::CompiledPredicate;
use crate::storage::values::{PartitionHeader, PartitionTransition};

use super::VisitContext;
use super::frontier::{Frontier, FrontierEntry};

/// A funded, metadata-validated visit with a non-empty body to load.
pub(super) struct PreparedVisit<'a> {
    pub(super) entry: FrontierEntry,
    pub(super) header: PartitionHeader,
    pub(super) predicate: Option<&'a CompiledPredicate>,
}

/// Validates one charged visit's metadata, applies root transitions, and skips
/// authoritatively empty partition bodies.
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

    if entry.is_root() {
        apply_root_state(frontier, entry, &header)?;
    }

    // Root split targets have already been injected above. The exact count
    // authoritatively proves an empty internal body has no Child Entries.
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

    frontier.record_leaf_visit(entry.tree);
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

/// Applies the root-only intermediate topology rules directly from the
/// root `PartitionHeader`'s inline transition.
///
/// A `DrainingSplit` root's targets have no incoming Child Entry yet, so
/// both persisted targets join the root's own level's frontier explicitly
/// without an extra KV round trip. A root can never be a split target or
/// merge source.
fn apply_root_state(
    frontier: &mut Frontier,
    entry: FrontierEntry,
    header: &PartitionHeader,
) -> Result<()> {
    match header.transition() {
        PartitionTransition::Ready => Ok(()),
        PartitionTransition::DrainingSplit { left, right } => {
            frontier.inject(entry.tree, left, header.level())?;
            frontier.inject(entry.tree, right, header.level())?;
            Ok(())
        }
        PartitionTransition::ReceivingSplit { .. } | PartitionTransition::Merging => {
            Err(Error::new(ErrorKind::Corruption))
        }
    }
}
