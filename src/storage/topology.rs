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
pub(crate) use relocation::relocate_raw_leaf_entries_with_centers;
#[cfg(any(test, feature = "test-support"))]
pub use relocation::{
    LockedSplitTargets, leaf_entry_for, read_routing_vector, relocate_raw_leaf_entries,
};
pub use relocation::{
    RawLeafDrainEntry, lock_split_targets, read_child_drain_candidates,
    read_raw_leaf_drain_candidates, relocate_child_entries,
};
pub use transitions::{
    AtomicLeafSplitPlan, AtomicMergeOutcome, AtomicMergePlan, CollapseRootOutcome, ExposeOutcome,
    FinalizeOutcome, ReservedSplitKeys, SplitStart, atomic_merge, collapse_root, finalize_split,
    split_or_expose,
};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::search::rabitq;
use crate::storage::backend::WriteTxn;
use crate::storage::keys;
use crate::storage::values::{
    CHILD_DELTA_CHILD_ENCODED_LEN, CHILD_DELTA_WINDOW, ChildDelta, ChildEntry,
    EMPTY_CHILD_DELTA_ENCODED_LEN, LEAF_COUNTER_ENCODED_LEN, LeafCounter, LeafCounterDelta,
    MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN, PartitionHeader, RECORD_LOCATION_ENCODED_LEN,
    StoredHeader,
};
use crate::storage::{
    LogicalReader, MAX_TXN_AFFECTED_BYTES, MutationBuilder, WriteLogicalTxn,
    mutation_affected_bytes,
};

/// Worst-case physical mutation byte ceiling for a 1-transaction atomic merge
/// (`4 MiB`), matching `INTERNAL_DRAIN_TARGET_BYTES` and Bulk Build's
/// `DEFAULT_MAX_TXN_BYTES` while staying well inside every backend's `9 MB`
/// mutation budget and FoundationDB's `10 MB` hard transaction limit.
const MERGE_TXN_MAX_PHYSICAL_BYTES: usize = 4 * 1024 * 1024;
/// Mutation count ceiling matching backend `AdmissionBudget::max_mutations`.
const MERGE_TXN_MAX_MUTATIONS: usize = 10_000;
/// Conservative upper bound on adapter physical namespace key prefix overhead
/// (`<= 14` header bytes + `255` max `BackendNamespace` bytes).
const MERGE_MAX_KEY_OVERHEAD_BYTES: usize = 272;
/// Fixed mutation count and byte allowance for parent edit, source retirement,
/// and protected reads in one atomic merge transaction.
const MERGE_FIXED_MUTATIONS: usize = 12;
const MERGE_FIXED_PHYSICAL_BYTES: usize = 4 * 1024;
const MERGE_FIXED_AFFECTED_BYTES: usize = 12 * 1024;

/// Validates that a worst-case 1-transaction atomic leaf merge of
/// `min_leaf - 1` entries fits inside the `4 MiB` physical, `8 MiB` affected,
/// and `10,000`-mutation ceilings regardless of target dispersion.
pub(crate) fn validate_leaf_merge_budget(
    dimension: usize,
    worst_case_leaf_field_bytes: usize,
    min_leaf: u32,
) -> Result<()> {
    let rabitq_bytes = rabitq::encoded_len(dimension)?;
    let leaf_val_len = 1_usize
        .checked_add(worst_case_leaf_field_bytes)
        .and_then(|n| n.checked_add(rabitq_bytes))
        .ok_or_else(Error::invalid_argument)?;
    // Worst case: every entry lands in a distinct target leaf (LeafEntry +
    // RecordLocation + LeafCounter add + MaintenanceHint; target Header read).
    check_merge_budget(
        min_leaf,
        &[
            (keys::MAX_LEAF_ENTRY_KEY_LEN, leaf_val_len),
            (keys::MAX_RECORD_GROUP_KEY_LEN, RECORD_LOCATION_ENCODED_LEN),
            (keys::LEAF_COUNTER_KEY_LEN, LEAF_COUNTER_ENCODED_LEN),
            (keys::MAINTENANCE_HINT_KEY_LEN, 0),
        ],
        keys::PARTITION_METADATA_KEY_LEN,
    )
}

/// Validates that a worst-case 1-transaction atomic internal merge of
/// `min_internal - 1` children fits inside the `4 MiB` physical, `8 MiB`
/// affected, and `10,000`-mutation ceilings regardless of target dispersion.
pub(crate) fn validate_internal_merge_budget(dimension: usize, min_internal: u32) -> Result<()> {
    let child_val_len = ChildEntry::worst_case_encoded_len(dimension)?;
    let key_only_delta_len = EMPTY_CHILD_DELTA_ENCODED_LEN + CHILD_DELTA_CHILD_ENCODED_LEN;
    // Worst case: every child lands in a distinct target internal (ChildEntry +
    // target Header + key-only 1-child ChildDelta put/expire + MaintenanceHint; Header read).
    check_merge_budget(
        min_internal,
        &[
            (keys::PARTITION_CHILD_KEY_LEN, child_val_len),
            (
                keys::PARTITION_METADATA_KEY_LEN,
                MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN,
            ),
            (keys::PARTITION_CHILD_KEY_LEN, key_only_delta_len),
            (keys::PARTITION_CHILD_KEY_LEN, 0),
            (keys::MAINTENANCE_HINT_KEY_LEN, 0),
        ],
        keys::PARTITION_METADATA_KEY_LEN,
    )
}

fn check_merge_budget(
    min_entries: u32,
    per_entry_writes: &[(usize, usize)],
    protected_read_key_len: usize,
) -> Result<()> {
    let entries =
        usize::try_from(min_entries.saturating_sub(1)).map_err(|_| Error::invalid_argument())?;
    if entries == 0 {
        return Ok(());
    }
    let mut per_phys = 0_usize;
    let mut per_affected = protected_read_key_len
        .checked_add(MERGE_MAX_KEY_OVERHEAD_BYTES)
        .and_then(|k| k.checked_mul(2))
        .and_then(|n| n.checked_add(64))
        .ok_or_else(Error::invalid_argument)?;
    for &(key_len, val_len) in per_entry_writes {
        let phys_key = key_len
            .checked_add(MERGE_MAX_KEY_OVERHEAD_BYTES)
            .ok_or_else(Error::invalid_argument)?;
        per_phys = per_phys
            .checked_add(phys_key)
            .and_then(|n| n.checked_add(val_len))
            .ok_or_else(Error::invalid_argument)?;
        let write_affected =
            mutation_affected_bytes(key_len, val_len, MERGE_MAX_KEY_OVERHEAD_BYTES)
                .map_err(|_| Error::invalid_argument())?;
        per_affected = per_affected
            .checked_add(write_affected)
            .ok_or_else(Error::invalid_argument)?;
    }
    let total_mutations = entries
        .checked_mul(per_entry_writes.len())
        .and_then(|n| n.checked_add(MERGE_FIXED_MUTATIONS))
        .ok_or_else(Error::invalid_argument)?;
    let total_phys = entries
        .checked_mul(per_phys)
        .and_then(|n| n.checked_add(MERGE_FIXED_PHYSICAL_BYTES))
        .ok_or_else(Error::invalid_argument)?;
    let total_affected = entries
        .checked_mul(per_affected)
        .and_then(|n| n.checked_add(MERGE_FIXED_AFFECTED_BYTES))
        .ok_or_else(Error::invalid_argument)?;
    if total_mutations > MERGE_TXN_MAX_MUTATIONS
        || total_phys > MERGE_TXN_MAX_PHYSICAL_BYTES
        || total_affected > MAX_TXN_AFFECTED_BYTES
    {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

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

/// The encoded `Header` and `LeafCounter` keys of one partition, in key order.
pub fn header_keys(index: LogicalIndexId, tree_id: TreeId, partition: PartitionKey) -> [Bytes; 2] {
    [
        Bytes::from(keys::header_key(index, tree_id, partition)),
        Bytes::from(keys::leaf_counter_key(index, tree_id, partition)),
    ]
}

/// Fixture rows persisting `header` as one partition's complete authority
/// view: its `Header` and, for a leaf, its `LeafCounter`.
#[cfg(any(test, feature = "test-support"))]
pub fn header_entries(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Vec<(Bytes, Bytes)> {
    let [header_key, counter_key] = header_keys(index, tree_id, partition);
    let (stored, counter) = header.into_stored();
    let mut entries = vec![(
        header_key,
        Bytes::from(stored.encode().expect("canonical header")),
    )];
    if let Some(counter) = counter {
        entries.push((counter_key, Bytes::from(counter.encode())));
    }
    entries
}

/// Combines one partition's raw `Header` and `LeafCounter` reads into its
/// complete authority view, `None` when the partition does not exist.
///
/// A leaf without its counter, a counter without a leaf `Header`, or an
/// internal partition with a counter is Corruption.
pub fn compose_header(
    partition: PartitionKey,
    header: Option<Bytes>,
    counter: Option<Bytes>,
) -> Result<Option<PartitionHeader>> {
    let counter = counter.map(|b| LeafCounter::decode(&b)).transpose()?;
    match header
        .map(|b| StoredHeader::decode_for_partition(partition, &b))
        .transpose()?
    {
        Some(header) => header.with_counter(counter).map(Some),
        None if counter.is_none() => Ok(None),
        None => Err(Error::corruption()),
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
        .batch_get_raw(header_keys(index, tree_id, partition).into())
        .await?
        .into_iter();
    let (Some(header), Some(counter)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    compose_header(partition, header, counter)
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
/// `LeafCounter`), `None` for absent partitions, failing if any view is
/// corrupt.
pub(crate) async fn read_views<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    partitions: impl IntoIterator<Item = (TreeId, PartitionKey)>,
) -> Result<Vec<Option<PartitionHeader>>> {
    read_each_view(reader, index, partitions)
        .await?
        .into_iter()
        .collect()
}

/// Reads the same batch as [`read_views`] for callers that treat the
/// partitions independently: a view that does not decode is an error in its
/// own slot, while a failed read fails the whole batch.
pub(crate) async fn read_each_view<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    partitions: impl IntoIterator<Item = (TreeId, PartitionKey)>,
) -> Result<Vec<Result<Option<PartitionHeader>>>> {
    let refs: Vec<(TreeId, PartitionKey)> = partitions.into_iter().collect();
    let keys: Vec<Bytes> = refs
        .iter()
        .flat_map(|&(tree_id, partition)| header_keys(index, tree_id, partition))
        .collect();
    let values = reader.batch_get_raw(keys).await?;
    if values.len() != refs.len() * 2 {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    let mut views = Vec::with_capacity(refs.len());
    for (_, partition) in refs {
        let (Some(header), Some(counter)) = (values.next(), values.next()) else {
            return Err(Error::new(ErrorKind::Backend));
        };
        views.push(compose_header(partition, header, counter));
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
        .ok_or_else(Error::corruption)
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
        .batch_get_raw(vec![header_key.clone(), counter_key.clone()])
        .await?
        .into_iter();
    let (Some(header), Some(counter)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let header = compose_header(partition, header, counter)?;
    let exact_leaf = fence == Fence::Exact && header.is_some_and(|header| header.level() == 1);
    if exact_leaf {
        txn.protect(vec![header_key, counter_key])?;
    } else {
        txn.protect(vec![header_key])?;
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
    header
        .validate_for_partition(partition)
        .map_err(|_| Error::invalid_argument())?;
    let (stored, counter) = header.into_stored();
    let [header_key, counter_key] = header_keys(index, tree_id, partition);
    mutations.put_bytes(header_key, stored.encode()?)?;
    if let Some(counter) = counter {
        mutations.put_bytes(counter_key, counter.encode())?;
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
    header
        .validate_for_partition(partition)
        .map_err(|_| Error::invalid_argument())?;
    let (stored, _) = header.into_stored();
    mutations.put_bytes(
        keys::header_key(index, tree_id, partition),
        stored.encode()?,
    )
}

/// Stages one commutative membership change of a leaf's `LeafCounter`
/// without marking its `MaintenanceHint`.
pub(crate) fn stage_leaf_delta(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    delta: LeafCounterDelta,
) -> Result<()> {
    mutations.add_leaf_counter(index, tree_id, partition, delta)
}

/// Stages one commutative membership change of a leaf's `LeafCounter`
/// together with, when it changes the count, the leaf's `MaintenanceHint`.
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
pub(super) fn stage_child_delta(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    epoch: u64,
    delta: ChildDelta,
) -> Result<()> {
    if epoch == 0 {
        return Err(Error::invalid_argument());
    }
    let manifest = mutations.require_manifest()?;
    let encoded = delta.encode(manifest)?;
    if let Some(expired) = epoch.checked_sub(CHILD_DELTA_WINDOW)
        && expired > 0
    {
        mutations.delete_bytes(keys::child_delta_key(index, tree_id, partition, expired))?;
    }
    mutations.put_bytes(
        keys::child_delta_key(index, tree_id, partition, epoch),
        encoded,
    )
}

#[cfg(test)]
mod tests {
    use crate::api::{IndexConfig, Metric};
    use crate::storage::MutationBuilder;
    use crate::storage::keys;
    use crate::storage::test_support::{budget, id, limits, pk, test_manifest};
    use crate::storage::values::{CHILD_DELTA_WINDOW, ChildDelta, PartitionCentroid};

    use super::*;

    #[test]
    fn stage_child_delta_prunes_rolling_window_boundary() {
        let manifest = test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [0; 32]);
        let c = PartitionCentroid::new(&[1.0_f32, 0.0]).unwrap();
        let delta = ChildDelta::new_inline(vec![(pk(2), c)], Vec::new()).unwrap();

        // At epoch == CHILD_DELTA_WINDOW (1_024), no expired epoch exists yet (only 1 put).
        let mut at_window = MutationBuilder::for_index(&manifest, limits(), budget());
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
        let mut past_window = MutationBuilder::for_index(&manifest, limits(), budget());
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

    #[test]
    fn merge_budget_enforces_4_mib_physical_and_18_byte_child_delta() {
        // Max dimension (16,384) and max min_internal (128) fit comfortably
        // inside 4 MiB physical (~2.18 MiB) and 8 MiB affected (~2.68 MiB).
        validate_internal_merge_budget(16_384, 128).expect("16384D with min_internal=128 fits");

        // Exact boundary check against the 4 MiB physical ceiling including the
        // 18-byte 1-child key-only ChildDelta:
        // per_phys(dim) = (35+272+17+dim) + (27+272+58) + (35+272+18) + (35+272) + (28+272)
        //               = 1,613 + dim.
        // For min_internal = 256 (255 entries):
        //   dim = 14,819 -> 255 * 16,432 + 4,096 = 4,194,256 <= 4 MiB (4,194,304)
        //   dim = 14,820 -> 255 * 16,433 + 4,096 = 4,194,511 >  4 MiB
        validate_internal_merge_budget(14_819, 256).expect("fits right under 4 MiB");
        let err = validate_internal_merge_budget(14_820, 256)
            .expect_err("18-byte ChildDelta pushes worst-case internal merge past 4 MiB");
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);

        // Wide leaf schema (16 max-width 1 KiB strings = 16,448 B/row) at 768D:
        // defaults (64) fit, while min_leaf = 250 (~4.5 MiB physical) is rejected.
        let wide_leaf_fields = 16 * (4 + crate::api::MAX_STRING_BYTES);
        validate_leaf_merge_budget(768, wide_leaf_fields, 64).expect("default min_leaf=64 fits");
        let err = validate_leaf_merge_budget(768, wide_leaf_fields, 250)
            .expect_err("wide leaf min_leaf=250 exceeds 4 MiB physical ceiling");
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    }
}
