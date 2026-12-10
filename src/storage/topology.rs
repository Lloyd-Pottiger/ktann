//! Atomic topology steps for expose-then-drain splits (ADR 0014) and
//! target-reselecting merges (ADR 0008).
//!
//! Maintenance drives these bounded transactions across snapshots. Each step
//! uses update-protected authority reads and recognizes previously committed
//! progress, allowing recovery from unknown commit outcomes.
//!
//! - A leaf split whose source is unchanged since its planning snapshot
//!   commits completely in one transaction when it fits the admission budget.
//! - Otherwise split exposure atomically creates both `ReceivingSplit` targets
//!   with transient centroids and advances the source from `Ready` to
//!   `DrainingSplit`. Targets use never-reused Partition Keys (ADR 0013), so
//!   creation reads no target key.
//! - Every non-root target has one Child Entry installed with its creation;
//!   root targets occupy exclusive slots in Partition Key 1's inline `Header`
//!   transition. Stale source or parent authority aborts before writes.
//! - Drain batches atomically insert target entries, delete source entries,
//!   update Record Locations for leaves, and update exact counts, cache epochs,
//!   and target Synopses once per partition. Entries already removed by a
//!   completed concurrent mutation are skipped; other mismatches are Corruption.
//! - The exact source Header count alone determines completion. At zero, only
//!   fixed metadata keys remain; cleanup uses a transactional range clear or
//!   bounded point deletes according to backend capabilities.
//!
//! Authority, level, state, reference, and count mismatches fail with
//! [`ErrorKind::Corruption`]. Callers must roll back on any error.

// The private modules own discovery, entry moves, and state transitions.
// Callers use this module's typed operations; transaction ownership and
// commit/retry policy stay with the caller.

mod discovery;
mod relocation;
mod transitions;

pub(crate) use discovery::{TargetUse, find_first_ready_peer};
pub use relocation::{
    LockedChildTargets, LockedLeafTargets, RawLeafDrainEntry, lock_ready_targets,
    read_child_drain_candidates, read_raw_leaf_drain_candidates, relocate_child_entries,
    relocate_raw_leaf_entries,
};
#[cfg(any(test, feature = "test-support"))]
pub use relocation::{leaf_entry_for, read_routing_vector};
#[cfg(any(test, feature = "test-support"))]
pub use transitions::begin_merge;
pub use transitions::{
    AtomicLeafMergePlan, AtomicLeafSplitPlan, ExposeOutcome, FinalizeMergeOutcome, FinalizeOutcome,
    MergeOrBegin, MergeStart, SourceRemoval, SplitStart, finalize_merge, finalize_split,
    merge_or_begin, split_or_expose,
};

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::storage::backend::WriteTxn;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    CHILD_DELTA_WINDOW, ChildDelta, LeafCounterDelta, PartitionHeader, PersistentValue,
    expect_leaf_counter, expect_stored_header,
};
use crate::storage::{LogicalReader, MutationBuilder, WriteLogicalTxn};

/// How a write transaction's Header read fences concurrent writers.
///
/// The two differ only for leaves, whose membership count and cache epoch live
/// in a separate `LeafCounter` that membership changes update commutatively.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fence {
    /// Protects the `Header` only: aborts on a concurrent topology transition
    /// of the partition, but not on a concurrent membership change.
    Structure,
    /// Also protects a leaf's `LeafCounter`: aborts on any concurrent
    /// membership change, so the returned count and epoch stay exact.
    Exact,
}

/// The `Header` and `LeafCounter` keys of one partition, in key order.
pub fn header_keys(
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> [LogicalKey; 2] {
    [
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
        LogicalKey::LeafCounter {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
    ]
}

/// The `LeafCounter` key of one leaf.
pub(crate) fn leaf_counter_key(
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> LogicalKey {
    LogicalKey::LeafCounter {
        index,
        tree_key: tree_key.clone(),
        partition,
    }
}

/// Fixture rows persisting `header` as one partition's complete authority
/// view: its `Header` and, for a leaf, its `LeafCounter`.
#[cfg(test)]
pub(crate) fn header_entries(
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Vec<(LogicalKey, PersistentValue)> {
    let [header_key, counter_key] = header_keys(index, tree_key, partition);
    let (stored, counter) = header.into_stored();
    let mut entries = vec![(header_key, PersistentValue::PartitionHeader(stored))];
    if let Some(counter) = counter {
        entries.push((counter_key, PersistentValue::LeafCounter(counter)));
    }
    entries
}

/// Combines one partition's typed `Header` and `LeafCounter` reads into its
/// complete authority view, `None` when the partition does not exist.
///
/// A leaf without its counter, a counter without a leaf `Header`, or an
/// internal partition with a counter is Corruption.
pub fn compose_header(
    header: Option<PersistentValue>,
    counter: Option<PersistentValue>,
) -> Result<Option<PartitionHeader>> {
    let counter = expect_leaf_counter(counter)?;
    match expect_stored_header(header)? {
        Some(header) => header.with_counter(counter).map(Some),
        None if counter.is_none() => Ok(None),
        None => Err(corrupt()),
    }
}

/// Reads one partition's complete [`PartitionHeader`] view from `reader`,
/// returning `None` when the partition does not exist.
pub(crate) async fn read_header_opt<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<Option<PartitionHeader>> {
    let mut values = reader
        .batch_get(header_keys(index, tree_key, partition).into())
        .await?
        .into_iter();
    let (Some(header), Some(counter)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    compose_header(header, counter)
}

/// Reads the complete [`PartitionHeader`] views of `partitions` from `reader`
/// in one batch (each `Header` with its adjacent `LeafCounter`), `None` for
/// absent partitions.
pub(crate) async fn read_headers<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partitions: &[PartitionKey],
) -> Result<Vec<Option<PartitionHeader>>> {
    let keys: Vec<LogicalKey> = partitions
        .iter()
        .flat_map(|&partition| header_keys(index, tree_key, partition))
        .collect();
    let values = reader.batch_get(keys).await?;
    if values.len() != partitions.len() * 2 {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    let mut headers = Vec::with_capacity(partitions.len());
    while let (Some(header), Some(counter)) = (values.next(), values.next()) {
        headers.push(compose_header(header, counter)?);
    }
    Ok(headers)
}

/// Reads the complete [`PartitionHeader`] views of `partitions` across any
/// trees from `reader` in one batch, `None` for absent partitions.
pub(crate) async fn read_views<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    partitions: &[(TreeKey, PartitionKey)],
) -> Result<Vec<Option<PartitionHeader>>> {
    let keys: Vec<LogicalKey> = partitions
        .iter()
        .flat_map(|(tree_key, partition)| header_keys(index, tree_key, *partition))
        .collect();
    let values = reader.batch_get(keys).await?;
    if values.len() != partitions.len() * 2 {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    let mut views = Vec::with_capacity(partitions.len());
    while let (Some(header), Some(counter)) = (values.next(), values.next()) {
        views.push(compose_header(header, counter)?);
    }
    Ok(views)
}

/// Reads one partition's complete [`PartitionHeader`] view from `reader`,
/// failing closed with [`ErrorKind::Corruption`] when absent.
pub(crate) async fn read_header<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<PartitionHeader> {
    read_header_opt(reader, index, tree_key, partition)
        .await?
        .ok_or_else(corrupt)
}

/// Reads one partition's complete [`PartitionHeader`] view and protects it
/// per `fence`, returning `None` when the partition does not exist (its
/// `Header` stays protected, so a concurrent creation aborts the commit).
pub async fn header_for_update<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    fence: Fence,
) -> Result<Option<PartitionHeader>> {
    let [header_key, counter_key] = header_keys(index, tree_key, partition);
    let mut values = txn
        .batch_get(vec![header_key.clone(), counter_key.clone()])
        .await?
        .into_iter();
    let (Some(header), Some(counter)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let header = compose_header(header, counter)?;
    let exact_leaf = fence == Fence::Exact && header.is_some_and(|header| header.level() == 1);
    if exact_leaf {
        txn.protect(&[header_key, counter_key])?;
    } else {
        txn.protect(&[header_key])?;
    }
    Ok(header)
}

/// Stages a newly created partition's complete authority: its `Header` and,
/// for a leaf, its initial `LeafCounter`.
pub(crate) fn stage_created_header(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Result<()> {
    let (stored, counter) = header.into_stored();
    let [header_key, counter_key] = header_keys(index, tree_key, partition);
    mutations.put(header_key, PersistentValue::PartitionHeader(stored))?;
    if let Some(counter) = counter {
        mutations.put(counter_key, PersistentValue::LeafCounter(counter))?;
    }
    Ok(())
}

/// Stages an existing partition's updated `Header`.
///
/// For a leaf only the structure is written, never its `LeafCounter`, so
/// concurrent commutative membership changes are preserved; an internal
/// partition's `Header` carries its complete authority.
pub(crate) fn stage_header(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Result<()> {
    let (stored, _) = header.into_stored();
    mutations.put(
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
        PersistentValue::PartitionHeader(stored),
    )
}

/// Stages one commutative membership change of a leaf's `LeafCounter`
/// without marking its `MaintenanceHint`.
///
/// Only for leaves whose actionability no concurrent writer can hide: a
/// split or merge source (hinted for its whole transition) and a split target
/// (whose promotion fences the source count every drain batch changes).
/// Every other counter change uses [`stage_marked_leaf_delta`].
pub(crate) fn stage_leaf_delta(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    delta: LeafCounterDelta,
) -> Result<()> {
    mutations.add_leaf_counter(leaf_counter_key(index, tree_key, partition), delta)
}

/// Stages one commutative membership change of a leaf's `LeafCounter`
/// together with, when it changes the count, the leaf's `MaintenanceHint`.
///
/// The writer does not protect the counter, so concurrent changes may make
/// the leaf actionable without any writer observing it. Marking every count
/// change keeps the hint set a superset of the actionable leaves at every
/// commit; hint scans confirm marked leaves against their exact counts and
/// clear stale hints in batches. A delta that leaves the count unchanged
/// (in-place replacements, or balanced adds and removes) cannot move the leaf
/// across a threshold, so it needs no mark.
pub(crate) fn stage_marked_leaf_delta(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    delta: LeafCounterDelta,
) -> Result<()> {
    if delta.is_empty() {
        return Ok(());
    }
    stage_leaf_delta(mutations, index, tree_key, partition, delta)?;
    if delta.changes_count() {
        crate::storage::maintenance_hints::stage_put(mutations, index, tree_key, partition)?;
    }
    Ok(())
}

/// Stages point deletes of a partition's `Header` and `LeafCounter`.
pub(crate) fn stage_header_delete(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<()> {
    for key in header_keys(index, tree_key, partition) {
        mutations.delete(key)?;
    }
    Ok(())
}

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

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
