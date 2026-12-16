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
//!   and advances the source from `Ready` to `DrainingSplit`. Targets use
//!   never-reused Partition Keys (ADR 0013), so creation reads no target key.
//! - Every non-root partition has one incoming Child Entry installed with its
//!   creation (Invariant 3); a root split allocates a fresh `Ready` root one
//!   level up, updates `TreeManifest.root`, and makes the old root an ordinary
//!   child (`DrainingSplit` on expose, or retired immediately on atomic leaf
//!   split). Stale source or parent authority aborts before writes.
//! - Drain batches atomically insert target entries, delete source entries,
//!   update Record Locations for leaves, and update exact counts and cache
//!   epochs once per partition. Entries already removed by a
//!   completed concurrent mutation are skipped; other mismatches are Corruption.
//! - The exact source Header count alone determines completion. At zero, only
//!   fixed metadata keys remain; cleanup transactionally clears the retired
//!   source partition prefix.
//!
//! Authority, level, state, reference, and count mismatches fail with
//! [`ErrorKind::Corruption`]. Callers must roll back on any error.

// The private modules own discovery, entry moves, and state transitions.
// Callers use this module's typed operations; transaction ownership and
// commit/retry policy stay with the caller.

mod discovery;
mod relocation;
mod transitions;

pub(crate) use discovery::{
    TargetUse, find_first_ready_peer, parent_hint_is_live, read_split_target_centroids,
};
#[cfg(any(test, feature = "test-support"))]
pub use relocation::{LockedTargets, leaf_entry_for, read_routing_vector};
pub use relocation::{
    RawLeafDrainEntry, lock_split_targets, read_child_drain_candidates,
    read_raw_leaf_drain_candidates, relocate_child_entries, relocate_raw_leaf_entries,
};
pub use transitions::{
    AtomicLeafSplitPlan, AtomicMergeOutcome, AtomicMergePlan, CollapseRootOutcome, ExposeOutcome,
    FinalizeOutcome, ReservedSplitKeys, SplitStart, atomic_merge, collapse_root, finalize_split,
    split_or_expose,
};

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::storage::backend::WriteTxn;
use crate::storage::keys::LogicalKey;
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
    tree_id: TreeId,
    partition: PartitionKey,
) -> [LogicalKey; 2] {
    [
        LogicalKey::Header {
            index,
            tree_id,
            partition,
        },
        LogicalKey::LeafCounter {
            index,
            tree_id,
            partition,
        },
    ]
}

/// The `LeafCounter` key of one leaf.
pub(crate) fn leaf_counter_key(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> LogicalKey {
    LogicalKey::LeafCounter {
        index,
        tree_id,
        partition,
    }
}

/// Fixture rows persisting `header` as one partition's complete authority
/// view: its `Header` and, for a leaf, its `LeafCounter`.
#[cfg(any(test, feature = "test-support"))]
pub fn header_entries(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Vec<(LogicalKey, PersistentValue)> {
    let [header_key, counter_key] = header_keys(index, tree_id, partition);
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
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<Option<PartitionHeader>> {
    let mut values = reader
        .batch_get(header_keys(index, tree_id, partition).into())
        .await?
        .into_iter();
    let (Some(header), Some(counter)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    compose_header(header, counter)
}

/// Reads the complete [`PartitionHeader`] views of `partitions` in one tree
/// from `reader` in one batch, `None` for absent partitions.
pub(crate) async fn read_headers<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_id: TreeId,
    partitions: &[PartitionKey],
) -> Result<Vec<Option<PartitionHeader>>> {
    read_views(
        reader,
        index,
        partitions.iter().map(|&partition| (tree_id, partition)),
    )
    .await
}

/// Reads the complete [`PartitionHeader`] views of `(tree, partition)` pairs
/// across any trees from `reader` in one batch (each `Header` with its
/// `LeafCounter`), `None` for absent partitions.
pub(crate) async fn read_views<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    partitions: impl IntoIterator<Item = (TreeId, PartitionKey)>,
) -> Result<Vec<Option<PartitionHeader>>> {
    let keys: Vec<LogicalKey> = partitions
        .into_iter()
        .flat_map(|(tree_id, partition)| header_keys(index, tree_id, partition))
        .collect();
    let expected = keys.len() / 2;
    let values = reader.batch_get(keys).await?;
    if values.len() != expected * 2 {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    let mut views = Vec::with_capacity(expected);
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
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<PartitionHeader> {
    read_header_opt(reader, index, tree_id, partition)
        .await?
        .ok_or_else(corrupt)
}

/// Reads one partition's complete [`PartitionHeader`] view and protects it
/// per `fence`, returning `None` when the partition does not exist (its
/// `Header` stays protected, so a concurrent creation aborts the commit).
pub async fn header_for_update<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    fence: Fence,
) -> Result<Option<PartitionHeader>> {
    let [header_key, counter_key] = header_keys(index, tree_id, partition);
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
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Result<()> {
    let (stored, counter) = header.into_stored();
    let [header_key, counter_key] = header_keys(index, tree_id, partition);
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
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Result<()> {
    let (stored, _) = header.into_stored();
    mutations.put(
        LogicalKey::Header {
            index,
            tree_id,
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
    tree_id: TreeId,
    partition: PartitionKey,
    delta: LeafCounterDelta,
) -> Result<()> {
    mutations.add_leaf_counter(leaf_counter_key(index, tree_id, partition), delta)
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
    tree_id: TreeId,
    partition: PartitionKey,
    delta: LeafCounterDelta,
) -> Result<()> {
    if delta.is_empty() {
        return Ok(());
    }
    stage_leaf_delta(mutations, index, tree_id, partition, delta)?;
    if delta.changes_count() {
        crate::storage::maintenance_hints::stage_put(mutations, index, tree_id, partition)?;
    }
    Ok(())
}

/// Stages one internal partition's `ChildDelta` at `epoch` (`>= 1`) together
/// with its rolling-window expiry point delete when `epoch > CHILD_DELTA_WINDOW`.
///
/// If an inline-payload delta exceeds the transaction's remaining mutation byte
/// budget (`LimitExceeded`), falls back automatically to the canonical key-only
/// encoding without disturbing any previously staged mutations.
pub(super) fn stage_child_delta(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    epoch: u64,
    delta: ChildDelta,
) -> Result<()> {
    if let Some(expired) = epoch.checked_sub(CHILD_DELTA_WINDOW)
        && expired > 0
    {
        mutations.delete(LogicalKey::ChildDelta {
            index,
            tree_id,
            partition,
            epoch: expired,
        })?;
    }
    let key = LogicalKey::ChildDelta {
        index,
        tree_id,
        partition,
        epoch,
    };
    if !delta.is_inline() {
        return mutations.put(key, PersistentValue::ChildDelta(delta));
    }
    let fallback_added = delta.added().to_vec();
    let fallback_removed = delta.removed().to_vec();
    match mutations.put(key.clone(), PersistentValue::ChildDelta(delta)) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == ErrorKind::LimitExceeded => {
            let key_only =
                ChildDelta::new(fallback_added, fallback_removed).map_err(|_| corrupt())?;
            mutations.put(key, PersistentValue::ChildDelta(key_only))
        }
        Err(err) => Err(err),
    }
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

#[cfg(test)]
mod tests {
    use crate::api::{IndexConfig, Metric};
    use crate::storage::MutationBuilder;
    use crate::storage::backend::{AdmissionBudget, HardLimits};
    use crate::storage::keys;
    use crate::storage::test_support::{id, pk, test_manifest};
    use crate::storage::values::{CHILD_DELTA_WINDOW, ChildDelta, PartitionCentroid};

    use super::*;

    #[test]
    fn stage_child_delta_prunes_rolling_window_boundary() {
        let manifest = test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [0; 32]);
        let limits = HardLimits {
            max_key_bytes: 10_000,
            max_value_bytes: 100_000,
        };
        let budget = AdmissionBudget {
            max_mutations: 100,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        };
        let c = PartitionCentroid::new(&[1.0_f32, 0.0]).unwrap();
        let delta = ChildDelta::new_inline(vec![(pk(2), c)], Vec::new()).unwrap();

        // At epoch == CHILD_DELTA_WINDOW (1_024), no expired epoch exists yet (only 1 put).
        let mut at_window = MutationBuilder::for_index(&manifest, limits, budget);
        stage_child_delta(
            &mut at_window,
            id(1),
            TreeId::INITIAL,
            pk(1),
            CHILD_DELTA_WINDOW,
            delta.clone(),
        )
        .unwrap();
        assert_eq!(at_window.size().mutations, 1);

        // At epoch == CHILD_DELTA_WINDOW + 1 (1_025), stages the put plus exact delete of epoch 1.
        let mut past_window = MutationBuilder::for_index(&manifest, limits, budget);
        stage_child_delta(
            &mut past_window,
            id(1),
            TreeId::INITIAL,
            pk(1),
            CHILD_DELTA_WINDOW + 1,
            delta,
        )
        .unwrap();
        assert_eq!(past_window.size().mutations, 2);
        let expired_key = keys::child_delta_key(id(1), TreeId::INITIAL, pk(1), 1);
        let ops = past_window.into_backend_mutations();
        assert!(ops.iter().any(|m| {
            matches!(
                m,
                crate::storage::backend::Mutation::Delete { key }
                    if key.as_ref() == expired_key.as_slice()
            )
        }));
    }
}
