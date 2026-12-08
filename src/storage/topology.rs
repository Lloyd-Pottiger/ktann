//! Atomic topology steps for expose-then-drain splits (ADR 0014) and
//! target-reselecting merges (ADR 0008).
//!
//! Maintenance drives these bounded transactions across snapshots. Each step
//! uses update-protected authority reads and recognizes previously committed
//! progress, allowing recovery from unknown commit outcomes.
//!
//! - Split exposure atomically creates both `ReceivingSplit` targets with
//!   centroids and advances the source from `Splitting` to `DrainingSplit`.
//! - Every non-root target has one Child Entry installed with its creation;
//!   root targets occupy exclusive slots in Partition Key 1's split State.
//!   Stale source or parent authority aborts before writes.
//! - Drain batches atomically insert target entries, delete source entries,
//!   update Record Locations for leaves, and update exact counts, cache epochs,
//!   and target Synopses once per partition. Entries already removed by a
//!   completed concurrent mutation are skipped; other mismatches are Corruption.
//! - The exact source Header count alone determines completion. At zero, only
//!   four metadata keys remain; cleanup uses a transactional range clear or
//!   bounded point deletes according to backend capabilities.
//!
//! Authority, level, state, reference, and count mismatches fail with
//! [`ErrorKind::Corruption`]. Callers must roll back on any error.

// The private modules own authority reads, discovery, entry moves, and state
// transitions. Callers use this module's typed operations; transaction ownership
// and commit/retry policy stay with the caller.

mod authority;
mod discovery;
mod relocation;
mod transitions;

pub(crate) use authority::{authority_for_update, read_authority_pair};
pub(crate) use discovery::find_first_ready_peer;
pub use relocation::{
    Movement, RawLeafDrainEntry, read_child_drain_candidates, read_raw_leaf_drain_candidates,
    relocate_child_entries, relocate_raw_leaf_entries_with_followups,
    relocate_split_raw_leaf_entries,
};
pub(crate) use relocation::{leaf_relocation_batch_limit, relocate_child_entries_with_followups};
pub(crate) use transitions::{
    FinalizeMergeOutcome, FinalizeOutcome, finalize_merge_outcome, finalize_split_outcome,
};
pub use transitions::{
    MergeCompletion, MergeStart, SourceRemoval, SplitCompletion, SplitExposure, SplitStart,
    begin_merge, begin_split, begin_split_with_reserved_keys, expose_split_targets, finalize_merge,
    finalize_split,
};

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::storage::backend::WriteTxn;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{CHILD_DELTA_WINDOW, ChildDelta, PersistentValue};
use crate::storage::{MutationBuilder, WriteLogicalTxn};

/// Stages one internal partition's key-only `ChildDelta` at `epoch` (`>= 1`)
/// together with its rolling-window expiry point delete when
/// `epoch > CHILD_DELTA_WINDOW`.
pub(super) fn stage_child_delta(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    epoch: u64,
    added: Vec<PartitionKey>,
    removed: Vec<PartitionKey>,
) -> Result<()> {
    let delta = ChildDelta::new(added, removed).map_err(|_| corrupt())?;
    mutations.put(
        LogicalKey::ChildDelta {
            index,
            tree_key: tree_key.clone(),
            partition,
            epoch,
        },
        PersistentValue::ChildDelta(delta),
    )?;
    if let Some(expired) = epoch.checked_sub(CHILD_DELTA_WINDOW)
        && expired > 0
    {
        mutations.delete(LogicalKey::ChildDelta {
            index,
            tree_key: tree_key.clone(),
            partition,
            epoch: expired,
        })?;
    }
    Ok(())
}

/// The stable root Partition Key (`PartitionKey(1)`) of every tree.
pub(crate) const fn root_partition() -> PartitionKey {
    PartitionKey::ROOT
}

/// Verifies that every key in `keys` is absent, establishing point conflicts
/// on all of them in a single batched update-protected read.
///
/// Any existing key contradicts the unique-creation invariant and fails closed
/// with [`ErrorKind::Corruption`].
pub(super) async fn expect_all_absent<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    keys: Vec<LogicalKey>,
) -> Result<()> {
    if keys.is_empty() {
        return Ok(());
    }
    for value in txn.batch_get_for_update(keys).await? {
        if value.is_some() {
            return Err(corrupt());
        }
    }
    Ok(())
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
