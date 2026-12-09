//! Atomic split and merge state transitions.
//! Each operation leaves committed topology searchable and rolls back on error.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::storage::backend::{Capabilities, ScanLimits, WriteTxn};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::tree_manifest::reserve_partition_keys;
use crate::storage::values::{
    CHILD_DELTA_WINDOW, ChildEntry, DrainHeader, IndexManifest, PartitionCentroid, PartitionHeader,
    PartitionState, PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation,
    child_entry_digest_u128, expect_centroid, expect_drain_header, expect_graph_descriptor,
    expect_header, expect_synopsis,
};
use crate::storage::{LogicalRange, MutationBuilder, WriteLogicalTxn};

use super::discovery::{lock_incoming_edge_and_has_ready_peer, resolve_and_lock_parent};
use super::{corrupt, header_for_update, root_partition, stage_child_delta};

/// The number of split targets one split reserves and exposes; binary fanout
/// is a fixed persistent format protocol choice.
const SPLIT_TARGETS: u32 = 2;

/// The outcome of [`expose_split`] / [`expose_split_with_reserved_keys`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SplitExposure {
    /// This transaction created both targets and advanced the source
    /// atomically from `Ready` to `DrainingSplit`.
    Exposed {
        /// The published left target.
        left: PartitionKey,
        /// The published right target.
        right: PartitionKey,
    },
    /// The source was already `DrainingSplit`; returns the persisted targets
    /// without writing. This is the recovery path after an unknown commit
    /// outcome.
    AlreadyExposed {
        /// The persisted left target.
        left: PartitionKey,
        /// The persisted right target.
        right: PartitionKey,
    },
    /// The source is `Ready` at or below the split threshold.
    NotEligible,
    /// The source is absent or in `ReceivingSplit`/`Merging`; nothing was written.
    SourceAdvanced,
    /// The source's current parent cannot accept the new Child Entries (it is
    /// draining or merging); the step wrote nothing and must be abandoned so a
    /// later attempt can rediscover the source's parent.
    ParentNotAccepting,
}

/// Internal [`split_or_expose`] result: either a complete 1-transaction leaf
/// split or the outcome of the exposure path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SplitStart {
    /// This transaction committed a complete 1-transaction leaf split: both
    /// targets are `Ready`, the parent (or in-place promoted root) switched
    /// with one `ChildDelta`, and a non-root source was retired. Produced
    /// only when the caller supplied an [`AtomicLeafSplitPlan`].
    CompletedAtomic {
        left: PartitionKey,
        right: PartitionKey,
        /// `Some(parent)` for a non-root split, `None` for a root split.
        parent: Option<PartitionKey>,
        /// Committed `Ready` target Headers `[left, right]`.
        targets: [PartitionHeader; 2],
        /// `(updated_parent, before, after)`; for a root split this is
        /// `(ROOT, old_leaf_root_header, promoted_root_header)`.
        updated_parent: (PartitionKey, PartitionHeader, PartitionHeader),
    },
    /// The atomic split did not apply; the exposure path's outcome.
    Exposure(ExposeOutcome),
}

/// Internal exposure-path result retaining the committed parent Headers
/// needed for boundary-crossing follow-up admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ExposeOutcome {
    /// This transaction created `[left, right]` as `ReceivingSplit` targets and
    /// advanced `source` to `DrainingSplit`.
    Exposed {
        left: PartitionKey,
        right: PartitionKey,
        /// For non-root splits: `(parent, parent_before, parent_after)`.
        updated_parent: Option<(PartitionKey, PartitionHeader, PartitionHeader)>,
    },
    /// The source was already `DrainingSplit` with `(left, right)`.
    AlreadyExposed {
        left: PartitionKey,
        right: PartitionKey,
    },
    /// The source is `Ready` at or below the split threshold.
    NotEligible,
    /// The source is absent or in `ReceivingSplit`/`Merging`.
    SourceAdvanced,
    /// The source's current parent cannot accept new children right now.
    ParentNotAccepting,
}

impl ExposeOutcome {
    /// Projects into the public [`SplitExposure`] contract.
    const fn into_public(self) -> SplitExposure {
        match self {
            Self::Exposed { left, right, .. } => SplitExposure::Exposed { left, right },
            Self::AlreadyExposed { left, right } => SplitExposure::AlreadyExposed { left, right },
            Self::NotEligible => SplitExposure::NotEligible,
            Self::SourceAdvanced => SplitExposure::SourceAdvanced,
            Self::ParentNotAccepting => SplitExposure::ParentNotAccepting,
        }
    }
}

/// The outcome of [`finalize_split`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SplitCompletion {
    /// The split completed: both targets are `Ready` and the source topology
    /// is switched.
    Completed {
        /// The updated parent when this call completed a non-root split.
        /// `None` denotes a root split or an idempotent re-drive.
        parent: Option<PartitionKey>,
    },
    /// The source is `DrainingSplit` but its exact entry count is not zero.
    NotDrained,
    /// The source is not `DrainingSplit` (anymore). A split that was draining
    /// reached this state only through a completed finalize, so re-driving a
    /// finalize after an unknown commit outcome observes this outcome.
    NotDraining,
}

/// Internal [`finalize_split_outcome`] result retaining the committed Headers
/// of the promoted targets and updated parent (before/after) for follow-up admission.
#[expect(
    clippy::large_enum_variant,
    reason = "returned once per split completion off hot paths; keeping Copy avoids heap allocation"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FinalizeOutcome {
    /// This transaction promoted `[left, right]` and updated `updated_parent`
    /// (`(parent, before, after)` for a non-root split or `root_partition()` for a root split).
    Finalized {
        parent: Option<PartitionKey>,
        targets: [PartitionHeader; 2],
        updated_parent: (PartitionKey, PartitionHeader, PartitionHeader),
    },
    /// A prior committed finalize already removed the source's Header.
    AlreadyCompleted,
    /// The source is `DrainingSplit` but its exact entry count is not zero.
    NotDrained,
    /// The source is no longer `DrainingSplit`.
    NotDraining,
}

impl FinalizeOutcome {
    /// Projects into the public [`SplitCompletion`] contract.
    pub(crate) const fn into_public(self) -> SplitCompletion {
        match self {
            Self::Finalized { parent, .. } => SplitCompletion::Completed { parent },
            Self::AlreadyCompleted => SplitCompletion::Completed { parent: None },
            Self::NotDrained => SplitCompletion::NotDrained,
            Self::NotDraining => SplitCompletion::NotDraining,
        }
    }
}

/// Returns whether a non-root parent partition's committed Header permits
/// installing two new child split targets.
const fn parent_accepts_split_exposure(parent_header: PartitionHeader) -> bool {
    matches!(
        parent_header.state(),
        PartitionState::Ready | PartitionState::ReceivingSplit
    )
}

/// Reserves two target Partition Keys inline from `TreeManifest`, creates
/// both `ReceivingSplit` targets with transient centroids, installs their
/// incoming Child Entries (for non-root splits), and atomically transitions
/// `source` from `Ready` to `DrainingSplit` (ADR 0014).
pub async fn expose_split<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    centroids: [&PartitionCentroid; 2],
) -> Result<SplitExposure> {
    let split = match lock_split_source(txn, tree_key, source, None, centroids).await? {
        Ok(split) => split,
        Err(outcome) => return Ok(outcome.into_public()),
    };
    apply_expose_split_locked(txn, tree_key, &split)
        .await
        .map(ExposeOutcome::into_public)
}

/// Atomically exposes both `ReceivingSplit` targets and transitions `source`
/// from `Ready` to `DrainingSplit` using two caller-reserved never-reused
/// Partition Keys (ADR 0013, ADR 0014), skipping `TreeManifest` entirely.
pub async fn expose_split_with_reserved_keys<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    targets: [(PartitionKey, &PartitionCentroid); 2],
) -> Result<SplitExposure> {
    let [(left, left_centroid), (right, right_centroid)] = targets;
    let split = match lock_split_source(
        txn,
        tree_key,
        source,
        Some((left, right)),
        [left_centroid, right_centroid],
    )
    .await?
    {
        Ok(split) => split,
        Err(outcome) => return Ok(outcome.into_public()),
    };
    apply_expose_split_locked(txn, tree_key, &split)
        .await
        .map(ExposeOutcome::into_public)
}

/// Pre-planned read-snapshot inputs for attempting a 1-transaction atomic leaf
/// split (`Ready` leaf -> two `Ready` leaves in one write transaction).
///
/// The caller gathers this plan from one read snapshot at `snapshot_epoch`
/// (`Header(source).cache_epoch()`). Inside the write transaction, matching
/// `cache_epoch` proves no foreground mutation or merge modified the leaf since
/// the snapshot, allowing all entries, locations, exact synopses, and parent/root
/// topology updates to commit atomically in one transaction.
#[derive(Clone, Copy)]
pub(crate) struct AtomicLeafSplitPlan<'a> {
    /// `Header(source).cache_epoch()` observed in the planning read snapshot.
    pub snapshot_epoch: u64,
    /// Snapshot `(record_id, validated_raw_leaf_entry)` pairs.
    pub entries: &'a [(Bytes, Bytes)],
    /// Per-entry routing bit aligned with `entries`: `true` routes to `left`,
    /// `false` routes to `right`.
    pub assign_left: &'a [bool],
    /// Exact precomputed `[left, right]` Synopses when `manifest.has_synopsis()`.
    pub target_synopses: Option<&'a [PartitionSynopsis; 2]>,
    /// How a non-root source prefix is retired; a root leaf always uses point
    /// deletes because the root survives in place.
    pub source_removal: SourceRemoval,
}

/// Starts one split of `source` in a single write transaction: a complete
/// 1-transaction leaf split when `atomic_plan` still applies, otherwise the
/// `Ready -> DrainingSplit` exposure of two `ReceivingSplit` targets (ADR 0014).
///
/// The transaction update-protects `Header(source)` and, for a non-root
/// source, `Header(parent)` and `ChildEntry(parent, source)` via the advisory
/// `parent_hint`; with `open_validated_write`'s `Manifest` read conflict that
/// is a 4-key conflict set (2 keys for root) when targets come from
/// `reserved`. The atomic path runs only for a level-1 source whose
/// `cache_epoch` still equals `atomic_plan.snapshot_epoch`: every mutation to
/// a `Ready` leaf bumps that epoch, so equality proves every snapshot
/// `LeafEntry` and `RecordLocation` is current. When the staged atomic split
/// exceeds the transaction's admission budget, the same transaction exposes
/// instead, reusing the trained centroids and target keys.
pub(crate) async fn split_or_expose<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    reserved: Option<(PartitionKey, PartitionKey)>,
    centroids: [&PartitionCentroid; 2],
    atomic_plan: Option<&AtomicLeafSplitPlan<'_>>,
) -> Result<SplitStart> {
    let split = match lock_split_source(txn, tree_key, source, reserved, centroids).await? {
        Ok(split) => split,
        Err(outcome) => return Ok(SplitStart::Exposure(outcome)),
    };
    if let Some(plan) = atomic_plan
        && split.source_header.level() == 1
        && split.source_header.cache_epoch() == plan.snapshot_epoch
    {
        let manifest = txn.require_manifest()?;
        match stage_atomic_leaf_split(txn, manifest, tree_key, &split, plan) {
            Ok((mutations, clear, outcome))
                if txn.can_apply_with_clear(&mutations, clear.as_ref()) =>
            {
                txn.apply_final(mutations).await?;
                if let Some(range) = clear {
                    txn.clear_range(&range).await?;
                }
                return Ok(outcome);
            }
            // The complete split exceeds this transaction's admission budget:
            // expose in the same transaction instead. Only `MutationBuilder`
            // admission returns `LimitExceeded` while staging.
            Ok(_) => {}
            Err(error) if error.kind() == ErrorKind::LimitExceeded => {}
            Err(error) => return Err(error),
        }
    }
    apply_expose_split_locked(txn, tree_key, &split)
        .await
        .map(SplitStart::Exposure)
}

/// Revalidates and update-protects one split's `source` (and, for a non-root
/// source, its parent) and resolves both target keys, writing nothing.
///
/// Returns `Err(outcome)` when the source cannot start a split now.
async fn lock_split_source<'c, T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    reserved: Option<(PartitionKey, PartitionKey)>,
    centroids: [&'c PartitionCentroid; 2],
) -> Result<std::result::Result<SplitTargets<'c>, ExposeOutcome>> {
    validate_reserved_targets(source, reserved)?;
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();

    // Update-protect `Header(source)` so concurrent splits or foreground writes
    // serialize cleanly; its absence means a completed split/merge retired it.
    let Some(source_header) = header_for_update(txn, index, tree_key, source).await? else {
        return Ok(Err(ExposeOutcome::SourceAdvanced));
    };
    match source_header.transition() {
        PartitionTransition::Ready => {}
        PartitionTransition::DrainingSplit { left, right } => {
            return Ok(Err(ExposeOutcome::AlreadyExposed { left, right }));
        }
        PartitionTransition::ReceivingSplit { .. } | PartitionTransition::Merging => {
            return Ok(Err(ExposeOutcome::SourceAdvanced));
        }
    }
    if source_header.entry_count()
        <= manifest
            .config()
            .max_partition_entries(source_header.level())
    {
        return Ok(Err(ExposeOutcome::NotEligible));
    }

    // For a non-root source, resolve and update-protect the parent via the O(1)
    // advisory `parent_hint` (falling back to root-down walk on hint miss)
    // before reserving inline keys or writing anything.
    let parent = if source == root_partition() {
        None
    } else {
        let (parent, parent_header, edge) =
            resolve_and_lock_parent(txn, tree_key, source, source_header).await?;
        if !parent_accepts_split_exposure(parent_header) {
            return Ok(Err(ExposeOutcome::ParentNotAccepting));
        }
        Some((parent, parent_header, edge))
    };
    Ok(Ok(SplitTargets {
        source,
        source_header,
        parent,
        targets: resolve_split_targets(txn, tree_key, reserved).await?,
        centroids,
    }))
}

/// One split's revalidated source, its locked parent, and its two never-reused
/// target keys (ADR 0013) with their trained centroids, shared by both split
/// commits.
struct SplitTargets<'a> {
    source: PartitionKey,
    source_header: PartitionHeader,
    /// `(parent, parent_header, ChildEntry(parent, source))` for a non-root
    /// source; `None` for the root.
    parent: Option<(PartitionKey, PartitionHeader, ChildEntry)>,
    targets: (PartitionKey, PartitionKey),
    centroids: [&'a PartitionCentroid; 2],
}

impl SplitTargets<'_> {
    /// `[(left, left_centroid), (right, right_centroid)]`.
    fn pairs(&self) -> [(PartitionKey, &PartitionCentroid); 2] {
        let (left, right) = self.targets;
        let [left_centroid, right_centroid] = self.centroids;
        [(left, left_centroid), (right, right_centroid)]
    }
}

fn validate_reserved_targets(
    source: PartitionKey,
    reserved: Option<(PartitionKey, PartitionKey)>,
) -> Result<()> {
    if let Some((left, right)) = reserved
        && (left == right
            || left == root_partition()
            || right == root_partition()
            || left == source
            || right == source)
    {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

async fn resolve_split_targets<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    reserved: Option<(PartitionKey, PartitionKey)>,
) -> Result<(PartitionKey, PartitionKey)> {
    match reserved {
        Some(targets) => Ok(targets),
        None => {
            let reservation = reserve_partition_keys(txn, tree_key, SPLIT_TARGETS).await?;
            if reservation.count() != u64::from(SPLIT_TARGETS) {
                return Err(Error::new(ErrorKind::IdExhausted));
            }
            Ok((reservation.next(), reservation.last()))
        }
    }
}

/// The homomorphic `child_digest` contribution of `children`' Child Entries.
fn children_digest(children: &[(PartitionKey, &PartitionCentroid)]) -> u128 {
    children.iter().fold(0, |digest, (child, centroid)| {
        digest.wrapping_add(child_entry_digest_u128(
            *child,
            centroid.components(),
            centroid.dispersion(),
        ))
    })
}

/// Stages one atomic internal membership edit of `parent` whose Header moves
/// from `before` to `after`: installs the `added` Child Entries, deletes the
/// `removed` one, records the matching key-only `ChildDelta` at `after`'s
/// epoch, writes `after`, and keeps `parent`'s `MaintenanceHint` exact.
#[expect(
    clippy::too_many_arguments,
    reason = "one parent membership edit: identity, Header transition, and edge changes"
)]
fn stage_membership_edit(
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    parent: PartitionKey,
    before: PartitionHeader,
    after: PartitionHeader,
    added: &[(PartitionKey, &PartitionCentroid)],
    removed: Option<PartitionKey>,
) -> Result<()> {
    let index = manifest.logical_index_id();
    for (child, centroid) in added {
        mutations.put(
            LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: parent,
                child: *child,
            },
            PersistentValue::ChildEntry(ChildEntry::from_centroid((*centroid).clone())),
        )?;
    }
    if let Some(child) = removed {
        mutations.delete(LogicalKey::ChildEntry {
            index,
            tree_key: tree_key.clone(),
            partition: parent,
            child,
        })?;
    }
    let mut added_keys: Vec<PartitionKey> = added.iter().map(|(child, _)| *child).collect();
    added_keys.sort_unstable();
    stage_child_delta(
        mutations,
        index,
        tree_key,
        parent,
        after.cache_epoch(),
        added_keys,
        removed.into_iter().collect(),
    )?;
    mutations.put(
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: parent,
        },
        PersistentValue::PartitionHeader(after),
    )?;
    maintenance_hints::stage_transition(
        mutations,
        manifest.config(),
        index,
        tree_key,
        parent,
        before,
        after,
    )?;
    Ok(())
}

/// Stages the complete 1-transaction leaf split without applying it.
///
/// Returns the staged mutations, the source prefix to clear afterwards (only
/// for a non-root source under [`SourceRemoval::TransactionalClear`]), and the
/// outcome to report once both are applied. `LimitExceeded` means the split
/// does not fit this transaction's admission budget.
fn stage_atomic_leaf_split<'manifest, T: WriteTxn>(
    txn: &WriteLogicalTxn<'manifest, T>,
    manifest: &'manifest IndexManifest,
    tree_key: &TreeKey,
    split: &SplitTargets<'_>,
    plan: &AtomicLeafSplitPlan<'_>,
) -> Result<(MutationBuilder<'manifest>, Option<LogicalRange>, SplitStart)> {
    let index = manifest.logical_index_id();
    let SplitTargets {
        source,
        source_header,
        targets: (left, right),
        ..
    } = *split;
    let parent = split
        .parent
        .as_ref()
        .map(|(pk, header, edge)| (*pk, *header, edge));
    let entry_count = source_header.entry_count();
    if plan.entries.len() != plan.assign_left.len()
        || plan.entries.len() as u64 != u64::from(entry_count)
        || plan.target_synopses.is_some() != manifest.has_synopsis()
    {
        return Err(corrupt());
    }
    let left_count = u32::try_from(plan.assign_left.iter().filter(|&&go_left| go_left).count())
        .map_err(|_| corrupt())?;
    let right_count = entry_count.checked_sub(left_count).ok_or_else(corrupt)?;
    if left_count == 0 || right_count == 0 {
        return Err(corrupt());
    }
    // A non-root source prefix may be range-cleared after the point writes;
    // otherwise every source LeafEntry is point-deleted.
    let clears_prefix =
        parent.is_some() && plan.source_removal == SourceRemoval::TransactionalClear;
    let mut mutations = txn.mutations();

    // Create two Ready leaf targets with exact counts, cache_epoch = 1, exact
    // Synopses (if enabled), and no transient centroid or drain sidecars.
    let target_parent_hint = Some(parent.map_or(root_partition(), |(pk, _, _)| pk));
    let mut target_headers = [source_header; 2];
    for (slot, (target, count)) in [(left, left_count), (right, right_count)]
        .into_iter()
        .enumerate()
    {
        let target_header =
            PartitionHeader::new(1, count, 1, target_parent_hint, PartitionTransition::Ready)
                .map_err(|_| corrupt())?;
        mutations.put(
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            },
            PersistentValue::PartitionHeader(target_header),
        )?;
        if let Some(synopses) = plan.target_synopses {
            mutations.put(
                LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                },
                PersistentValue::PartitionSynopsis(synopses[slot].clone()),
            )?;
        }
        maintenance_hints::stage_new_partition(
            &mut mutations,
            manifest.config(),
            index,
            tree_key,
            target,
            target_header,
        )?;
        target_headers[slot] = target_header;
    }

    // Relocate every snapshot LeafEntry verbatim and repoint its RecordLocation
    // (establishing write conflicts against any racing remote mutation).
    for ((record_id, raw_leaf_entry), &go_left) in plan.entries.iter().zip(plan.assign_left) {
        let target = if go_left { left } else { right };
        mutations.put_raw_validated(
            LogicalKey::LeafEntry {
                index,
                tree_key: tree_key.clone(),
                partition: target,
                id: record_id.clone(),
            },
            raw_leaf_entry.clone(),
        )?;
        mutations.put(
            LogicalKey::Location {
                index,
                id: record_id.clone(),
            },
            PersistentValue::RecordLocation(RecordLocation::new(tree_key.clone(), target)),
        )?;
        if !clears_prefix {
            mutations.delete(LogicalKey::LeafEntry {
                index,
                tree_key: tree_key.clone(),
                partition: source,
                id: record_id.clone(),
            })?;
        }
    }

    // Switch topology with one ChildDelta: a non-root parent swaps
    // ChildEntry(P, source) for both targets and retires the source; the root
    // leaf is promoted in place to a level-2 internal root (never range-cleared).
    let added = split.pairs();
    let digest_added = children_digest(&added);
    let mut clear_range = None;
    let updated_parent = match parent {
        Some((parent, before, edge)) => {
            let digest_removed =
                child_entry_digest_u128(source, edge.centroid(), edge.model().dispersion());
            let after =
                before.apply_internal_membership_commit(2, 1, digest_added, digest_removed)?;
            stage_membership_edit(
                &mut mutations,
                manifest,
                tree_key,
                parent,
                before,
                after,
                &added,
                Some(source),
            )?;
            clear_range = stage_source_retirement(
                &mut mutations,
                manifest,
                tree_key,
                source,
                source_header,
                plan.source_removal,
            )?;
            (parent, before, after)
        }
        None => {
            if manifest.has_synopsis() {
                mutations.delete(LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: source,
                })?;
            }
            let promoted = source_header.promote_root(digest_added.to_be_bytes())?;
            stage_membership_edit(
                &mut mutations,
                manifest,
                tree_key,
                source,
                source_header,
                promoted,
                &added,
                None,
            )?;
            (source, source_header, promoted)
        }
    };

    let outcome = SplitStart::CompletedAtomic {
        left,
        right,
        parent: parent.map(|(pk, _, _)| pk),
        targets: target_headers,
        updated_parent,
    };
    Ok((mutations, clear_range, outcome))
}

/// Creates both `ReceivingSplit` targets (with transient centroids and, for
/// leaves, empty drain sidecars), installs their Child Entries in a non-root
/// `parent`, and advances the locked source to `DrainingSplit`.
///
/// Target keys come from the never-reused Partition Key allocator (ADR 0013),
/// so no target key can already exist and none is read.
async fn apply_expose_split_locked<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    split: &SplitTargets<'_>,
) -> Result<ExposeOutcome> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let parent = split.parent.as_ref().map(|(pk, header, _)| (*pk, *header));
    let SplitTargets {
        source,
        source_header,
        targets: (left, right),
        ..
    } = *split;
    let level = source_header.level();
    let has_synopsis = manifest.has_synopsis();

    // Every non-root partition receives an exact advisory `parent_hint`:
    // non-root split targets point to `parent`; root split targets point to `ROOT`.
    let target_parent_hint = Some(parent.map_or(root_partition(), |(p, _)| p));
    let mut mutations = txn.mutations();
    for (target, centroid) in split.pairs() {
        mutations.put(
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(
                    level,
                    0,
                    0,
                    target_parent_hint,
                    PartitionTransition::ReceivingSplit { source },
                )
                .map_err(|_| corrupt())?,
            ),
        )?;
        // Transient `ReceivingSplit`-only centroid (deleted in `finalize_split`).
        mutations.put(
            LogicalKey::Centroid {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            },
            PersistentValue::PartitionCentroid(centroid.clone()),
        )?;
        if level == 1 {
            mutations.put(
                LogicalKey::DrainHeader {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                },
                PersistentValue::DrainHeader(DrainHeader::empty(source)),
            )?;
            if has_synopsis {
                mutations.put(
                    LogicalKey::Synopsis {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    },
                    PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
                )?;
                mutations.put(
                    LogicalKey::DrainSynopsis {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    },
                    PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
                )?;
            }
        }
    }
    let updated_parent = match parent {
        Some((parent, before)) => {
            let added = split.pairs();
            let after =
                before.apply_internal_membership_commit(2, 0, children_digest(&added), 0)?;
            stage_membership_edit(
                &mut mutations,
                manifest,
                tree_key,
                parent,
                before,
                after,
                &added,
                None,
            )?;
            Some((parent, before, after))
        }
        None => None,
    };

    let updated_source_header = source_header
        .with_transition(PartitionTransition::DrainingSplit { left, right })
        .map_err(|_| corrupt())?;
    mutations.put(
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: source,
        },
        PersistentValue::PartitionHeader(updated_source_header),
    )?;
    maintenance_hints::stage_transition(
        &mut mutations,
        manifest.config(),
        index,
        tree_key,
        source,
        source_header,
        updated_source_header,
    )?;
    txn.apply_final(mutations).await?;
    Ok(ExposeOutcome::Exposed {
        left,
        right,
        updated_parent,
    })
}

/// How [`finalize_split`] or [`finalize_merge`] removes a drained non-root
/// source's prefix.
///
/// After exact count zero the prefix holds only bounded metadata keys
/// (`Header`, optional leaf `Synopsis`, or internal `ChildDelta` window and
/// optional graph keys), so both forms are bounded; only the exact-count-zero
/// invariant makes the point form complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceRemoval {
    /// One transactional range clear of the whole partition prefix, on
    /// backends advertising `transactional_clear_range`.
    TransactionalClear,
    /// Bounded point deletes of the remaining metadata and auxiliary keys.
    PointDeletes,
}

impl SourceRemoval {
    /// Selects the removal form one backend's declared capabilities support.
    pub fn for_capabilities(capabilities: Capabilities) -> Self {
        if capabilities.transactional_clear_range {
            Self::TransactionalClear
        } else {
            Self::PointDeletes
        }
    }
}

/// Completes one fully drained split in a single final transaction.
///
/// The exact update-protected source Header count is the sole proof of
/// emptiness; no entry scan is repeated (ADR 0014). The transaction
/// revalidates the `DrainingSplit { left, right }` state, promotes both
/// targets from `ReceivingSplit` to `Ready` (folding level-1 target
/// `DrainHeader` and `DrainSynopsis` sidecars into their primary keys and
/// deleting both sidecars), and switches the topology:
///
/// - **Non-root**: the source's unique incoming Child Entry — resolved via the
///   advisory `parent_hint` with bounded root-down fallback and
///   update-protected — is removed with the parent's exact count, and the
///   source prefix is removed per `source_removal`.
/// - **Root**: Partition Key 1 is converted in place to a `Ready` internal
///   root one level above the drained source containing the two target Child
///   Entries with their transient centroids (which are deleted upon promotion);
///   the obsolete leaf Synopsis (or old internal auxiliary keys) is deleted and
///   no range is cleared because the root survives.
pub async fn finalize_split<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_removal: SourceRemoval,
) -> Result<SplitCompletion> {
    finalize_split_outcome(txn, tree_key, source, source_removal)
        .await
        .map(FinalizeOutcome::into_public)
}

/// Internal finalize split returning promoted target Headers and the updated
/// parent's before/after Headers for follow-up maintenance admission.
pub(crate) async fn finalize_split_outcome<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_removal: SourceRemoval,
) -> Result<FinalizeOutcome> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let Some(header) = header_for_update(txn, index, tree_key, source).await? else {
        // Header is gone: a previous committed finalize completed this split.
        return Ok(FinalizeOutcome::AlreadyCompleted);
    };
    let PartitionTransition::DrainingSplit { left, right } = header.transition() else {
        return Ok(FinalizeOutcome::NotDraining);
    };
    if header.entry_count() != 0 {
        return Ok(FinalizeOutcome::NotDrained);
    }
    let level = header.level();
    let has_synopsis = manifest.has_synopsis();

    // Promote both targets; a target in any other state contradicts the
    // committed DrainingSplit source and is Corruption. One update-protected
    // batch reads both targets' Headers and, for level-1 leaves, their
    // DrainHeader (plus Synopsis and DrainSynopsis when synopsis-tracked).
    let mut target_read_keys = Vec::with_capacity(if level == 1 { 8 } else { 2 });
    for target in [left, right] {
        target_read_keys.push(LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: target,
        });
        if level == 1 {
            target_read_keys.push(LogicalKey::DrainHeader {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            });
            if has_synopsis {
                target_read_keys.push(LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
                target_read_keys.push(LogicalKey::DrainSynopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
            }
        }
    }
    let mut target_values = txn
        .batch_get_for_update(target_read_keys)
        .await?
        .into_iter();
    let mut mutations = txn.mutations();
    let mut promoted_targets = [header; 2];
    for (slot, target) in [left, right].into_iter().enumerate() {
        let target_header_key = LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: target,
        };
        let Some(header_value) = target_values.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let target_header = expect_header(header_value)?.ok_or_else(corrupt)?;
        match target_header.transition() {
            PartitionTransition::ReceivingSplit { source: s } if s == source => {}
            _ => return Err(corrupt()),
        }
        if target_header.level() != level {
            return Err(corrupt());
        }
        let promoted_target_header = if level == 1 {
            let Some(drain_header_value) = target_values.next() else {
                return Err(Error::new(ErrorKind::Backend));
            };
            let drain_header = expect_drain_header(drain_header_value)?.ok_or_else(corrupt)?;
            if has_synopsis {
                let (Some(synopsis_value), Some(drain_synopsis_value)) =
                    (target_values.next(), target_values.next())
                else {
                    return Err(Error::new(ErrorKind::Backend));
                };
                let mut synopsis = expect_synopsis(synopsis_value)?.ok_or_else(corrupt)?;
                let drain_synopsis = expect_synopsis(drain_synopsis_value)?.ok_or_else(corrupt)?;
                if synopsis
                    .merge(manifest, &drain_synopsis)
                    .map_err(|_| corrupt())?
                {
                    mutations.put(
                        LogicalKey::Synopsis {
                            index,
                            tree_key: tree_key.clone(),
                            partition: target,
                        },
                        PersistentValue::PartitionSynopsis(synopsis),
                    )?;
                }
                mutations.delete(LogicalKey::DrainSynopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                })?;
            }
            mutations.delete(LogicalKey::DrainHeader {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            })?;
            target_header.fold_drain_to_ready(drain_header)?
        } else {
            target_header
                .with_transition(PartitionTransition::Ready)
                .map_err(|_| corrupt())?
        };
        // Delete transient `ReceivingSplit`-only Centroid upon promotion to `Ready`.
        mutations.delete(LogicalKey::Centroid {
            index,
            tree_key: tree_key.clone(),
            partition: target,
        })?;
        mutations.put(
            target_header_key,
            PersistentValue::PartitionHeader(promoted_target_header),
        )?;
        maintenance_hints::stage_transition(
            &mut mutations,
            manifest.config(),
            index,
            tree_key,
            target,
            target_header,
            promoted_target_header,
        )?;
        promoted_targets[slot] = promoted_target_header;
    }

    if source == root_partition() {
        // The root converts in place: read the two transient target centroids
        // (before `mutations` deletes them on apply) and install them as root's
        // two `ChildEntry` rows.
        let mut centroids = txn
            .batch_get(
                [left, right]
                    .map(|target| LogicalKey::Centroid {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    })
                    .into(),
            )
            .await?
            .into_iter();
        if level > 1 {
            stage_delete_internal_aux_keys(
                txn,
                &mut mutations,
                manifest,
                tree_key,
                root_partition(),
                header,
            )
            .await?;
        }
        let (Some(left_centroid), Some(right_centroid)) = (centroids.next(), centroids.next())
        else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let left_centroid = expect_centroid(left_centroid)?.ok_or_else(corrupt)?;
        let right_centroid = expect_centroid(right_centroid)?.ok_or_else(corrupt)?;
        if level == 1 && has_synopsis {
            mutations.delete(LogicalKey::Synopsis {
                index,
                tree_key: tree_key.clone(),
                partition: root_partition(),
            })?;
        }
        let added = [(left, &left_centroid), (right, &right_centroid)];
        let promoted = header.promote_root(children_digest(&added).to_be_bytes())?;
        stage_membership_edit(
            &mut mutations,
            manifest,
            tree_key,
            root_partition(),
            header,
            promoted,
            &added,
            None,
        )?;
        txn.apply_final(mutations).await?;
        return Ok(FinalizeOutcome::Finalized {
            parent: None,
            targets: promoted_targets,
            updated_parent: (root_partition(), header, promoted),
        });
    }

    // Remove the source's unique incoming reference via advisory `parent_hint`
    // fast path (falling back to root-down scan on stale hint).
    let (parent, parent_before, parent_after) =
        stage_remove_incoming_edge(txn, &mut mutations, tree_key, source, header).await?;
    apply_remove_source_prefix(
        txn,
        mutations,
        manifest,
        tree_key,
        source,
        header,
        source_removal,
    )
    .await?;
    Ok(FinalizeOutcome::Finalized {
        parent: Some(parent),
        targets: promoted_targets,
        updated_parent: (parent, parent_before, parent_after),
    })
}

/// The outcome of [`begin_merge`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MergeStart {
    /// This transaction transitioned the source to `Merging`.
    Started,
    /// The source was already `Merging`; nothing was written. This is the
    /// recovery path after an unknown commit outcome.
    AlreadyMerging,
    /// The source is not an eligible non-root `Ready` partition below the
    /// merge threshold, or its Header is already gone.
    NotEligible,
    /// The source is eligible but no legal same-level `Ready` target exists,
    /// so no state starts (ADR 0008).
    NoReadyTarget,
}

/// Starts the merge of one eligible `Ready` partition by marking it
/// `Merging`.
///
/// The update-protected source Header read revalidates eligibility:
/// the source must be `Ready`, non-root, and below the configured minimum
/// entry count; an intermediate-state partition cannot start another
/// structural change, and roots never merge or collapse. The same transaction
/// locks the source's unique incoming Child Entry — resolved via the advisory
/// `parent_hint` with bounded root-down fallback and update-protected
/// (ADR 0007) — so a concurrent edge move aborts the commit instead of starting
/// a merge against a stale parent observation. Before the transition it
/// validates that at least one legal same-level `Ready` target exists; when
/// none exists no state starts. The target validation reads the current
/// snapshot without update protection on purpose: merging persists no target,
/// and a target that disappears later stalls the drain, never corrupts it.
///
/// Observing `Merging` reports [`MergeStart::AlreadyMerging`], so re-driving
/// after an unknown commit outcome never restarts anything. A source with no
/// Header — a completed merge removed it, or it never existed — reports
/// [`MergeStart::NotEligible`].
pub async fn begin_merge<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
) -> Result<MergeStart> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let header_key = LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition: source,
    };
    let Some(header) = header_for_update(txn, index, tree_key, source).await? else {
        return Ok(MergeStart::NotEligible);
    };

    match header.transition() {
        PartitionTransition::Merging => return Ok(MergeStart::AlreadyMerging),
        PartitionTransition::Ready => {}
        _ => return Ok(MergeStart::NotEligible),
    }
    if source == root_partition() {
        return Ok(MergeStart::NotEligible);
    }
    if header.entry_count() >= manifest.config().min_partition_entries(header.level()) {
        return Ok(MergeStart::NotEligible);
    }

    if !lock_incoming_edge_and_has_ready_peer(txn, tree_key, source, header).await? {
        return Ok(MergeStart::NoReadyTarget);
    }

    let updated_header = header
        .with_transition(PartitionTransition::Merging)
        .map_err(|_| corrupt())?;
    let mut mutations = txn.mutations();
    mutations.put(header_key, PersistentValue::PartitionHeader(updated_header))?;
    maintenance_hints::stage_transition(
        &mut mutations,
        manifest.config(),
        index,
        tree_key,
        source,
        header,
        updated_header,
    )?;
    txn.apply_final(mutations).await?;
    Ok(MergeStart::Started)
}

/// The outcome of [`finalize_merge`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MergeCompletion {
    /// The merge completed: the source's incoming reference is removed and
    /// its prefix is gone.
    Completed,
    /// The source is `Merging` but its exact entry count is not zero.
    NotDrained,
    /// The source is not `Merging` (anymore). A merging source left the state
    /// only through a completed finalize, so re-driving a finalize after an
    /// unknown commit outcome observes this outcome.
    NotMerging,
}

/// Internal [`finalize_merge_outcome`] result retaining the updated parent
/// Header for follow-up admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FinalizeMergeOutcome {
    /// This transaction removed the source and updated `updated_parent`.
    Finalized {
        updated_parent: (PartitionKey, PartitionHeader),
    },
    /// A prior committed finalize already removed the source's Header.
    AlreadyCompleted,
    /// The source is `Merging` but its exact entry count is not zero.
    NotDrained,
    /// The source is no longer `Merging`.
    NotMerging,
}

impl FinalizeMergeOutcome {
    /// Projects into the public [`MergeCompletion`] contract.
    pub(crate) const fn into_public(self) -> MergeCompletion {
        match self {
            Self::Finalized { .. } | Self::AlreadyCompleted => MergeCompletion::Completed,
            Self::NotDrained => MergeCompletion::NotDrained,
            Self::NotMerging => MergeCompletion::NotMerging,
        }
    }
}

/// Completes one fully drained merge in a single final transaction.
///
/// The exact update-protected source Header count is the sole proof of
/// emptiness; no entry rescan is performed. The transaction revalidates the
/// `Merging` state, removes the source's unique incoming Child Entry with the
/// parent's exact count, and removes the source prefix per `source_removal` —
/// one transactional range clear, or bounded point deletes of the remaining
/// metadata and auxiliary keys. Merging persists no targets, so no target state
/// changes and no tombstone remains (ADR 0008). Roots never merge, so a
/// `Merging` root is Corruption.
pub async fn finalize_merge<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_removal: SourceRemoval,
) -> Result<MergeCompletion> {
    finalize_merge_outcome(txn, tree_key, source, source_removal)
        .await
        .map(FinalizeMergeOutcome::into_public)
}

/// Internal finalize merge returning the updated parent Header for follow-up
/// maintenance admission.
pub(crate) async fn finalize_merge_outcome<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_removal: SourceRemoval,
) -> Result<FinalizeMergeOutcome> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let Some(header) = header_for_update(txn, index, tree_key, source).await? else {
        return Ok(FinalizeMergeOutcome::AlreadyCompleted);
    };
    if !matches!(header.transition(), PartitionTransition::Merging) {
        return Ok(FinalizeMergeOutcome::NotMerging);
    }
    if source == root_partition() {
        return Err(corrupt());
    }
    if header.entry_count() != 0 {
        return Ok(FinalizeMergeOutcome::NotDrained);
    }
    let mut mutations = txn.mutations();
    let (parent, _, parent_after) =
        stage_remove_incoming_edge(txn, &mut mutations, tree_key, source, header).await?;
    apply_remove_source_prefix(
        txn,
        mutations,
        manifest,
        tree_key,
        source,
        header,
        source_removal,
    )
    .await?;
    Ok(FinalizeMergeOutcome::Finalized {
        updated_parent: (parent, parent_after),
    })
}

/// Stages removal of one drained non-root source's unique incoming Child Entry
/// and decrements the parent's exact count into `mutations`, returning
/// `(parent, parent_before, parent_after)`.
async fn stage_remove_incoming_edge<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_header: PartitionHeader,
) -> Result<(PartitionKey, PartitionHeader, PartitionHeader)> {
    let manifest = txn.require_manifest()?;
    let (parent, before, edge) =
        resolve_and_lock_parent(txn, tree_key, source, source_header).await?;
    let digest_removed =
        child_entry_digest_u128(source, edge.centroid(), edge.model().dispersion());
    let after = before.apply_internal_membership_commit(0, 1, 0, digest_removed)?;
    stage_membership_edit(
        mutations,
        manifest,
        tree_key,
        parent,
        before,
        after,
        &[],
        Some(source),
    )?;
    Ok((parent, before, after))
}

/// Stages point deletes for any persisted `GraphDescriptor`, `GraphChunk`s,
/// and `ChildDelta` keys owned by an internal partition (`level > 1`).
async fn stage_delete_internal_aux_keys<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Result<()> {
    let index = manifest.logical_index_id();
    if header.graph_epoch() > 0 {
        let desc_key = LogicalKey::GraphDescriptor {
            index,
            tree_key: tree_key.clone(),
            partition,
        };
        let descriptor = expect_graph_descriptor(txn.get_for_update(desc_key.clone()).await?)?
            .ok_or_else(corrupt)?;
        mutations.delete(desc_key)?;
        for chunk in 0..descriptor.chunks() {
            mutations.delete(LogicalKey::GraphChunk {
                index,
                tree_key: tree_key.clone(),
                partition,
                chunk,
            })?;
        }
    }
    let range = LogicalRange::child_deltas(manifest, tree_key, partition)?;
    let prefix = keys::child_delta_prefix(index, tree_key, partition);
    let mut cursor = None;
    let limits = ScanLimits {
        item_limit: CHILD_DELTA_WINDOW as usize + 1,
        byte_limit: 1_048_576,
    };
    loop {
        let mut pages = txn
            .batch_scan_raw_validated(&[(&range, cursor.as_ref())], limits)
            .await?;
        let Some((items, next_cursor)) = pages.pop() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        for (raw_key, _) in items {
            let epoch = keys::parse_raw_child_delta_key(&prefix, &raw_key)?;
            mutations.delete(LogicalKey::ChildDelta {
                index,
                tree_key: tree_key.clone(),
                partition,
                epoch,
            })?;
        }
        if next_cursor.is_none() {
            break;
        }
        cursor = next_cursor;
    }
    Ok(())
}

/// Applies `mutations` together with removal of one fully drained non-root
/// source's partition prefix per the backend's capability branch.
///
/// After exact count zero the prefix holds only fixed metadata keys (plus any
/// internal `ChildDelta` window and persisted graph keys on `level > 1`), so
/// both forms are bounded; only the exact-count-zero invariant makes the point
/// form complete without a rescan.
async fn apply_remove_source_prefix<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mut mutations: MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    header: PartitionHeader,
    source_removal: SourceRemoval,
) -> Result<()> {
    if source_removal == SourceRemoval::PointDeletes && header.level() > 1 {
        stage_delete_internal_aux_keys(txn, &mut mutations, manifest, tree_key, source, header)
            .await?;
    }
    let clear_range = stage_source_retirement(
        &mut mutations,
        manifest,
        tree_key,
        source,
        header,
        source_removal,
    )?;
    txn.apply_final(mutations).await?;
    if let Some(range) = clear_range {
        txn.clear_range(&range).await?;
    }
    Ok(())
}

/// Stages retirement of one non-root source whose entries are gone or staged
/// for relocation: deletes its `MaintenanceHint` (outside the partition
/// prefix) and, under [`SourceRemoval::PointDeletes`], its leaf `Synopsis`
/// and `Header`. Internal auxiliary keys are the caller's responsibility.
///
/// Returns the partition range the caller must clear after applying
/// `mutations` under [`SourceRemoval::TransactionalClear`].
fn stage_source_retirement(
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    header: PartitionHeader,
    source_removal: SourceRemoval,
) -> Result<Option<LogicalRange>> {
    let index = manifest.logical_index_id();
    maintenance_hints::stage_delete(mutations, index, tree_key, source)?;
    match source_removal {
        SourceRemoval::TransactionalClear => {
            Ok(Some(LogicalRange::partition(manifest, tree_key, source)?))
        }
        SourceRemoval::PointDeletes => {
            // Internal partitions (`level > 1`) carry no `Synopsis` key.
            if header.level() == 1 && manifest.has_synopsis() {
                mutations.delete(LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: source,
                })?;
            }
            mutations.delete(LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: source,
            })?;
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use bytes::Bytes;

    use crate::api::{DataType, ErrorKind, FieldSchema, IndexConfig, Metric, Value};
    use crate::search::rabitq::ValidatedRaBitQ;
    use crate::storage::WriteLogicalTxn;
    use crate::storage::backend::{
        AdmissionBudget, CommitStart, HardLimits, InsertOutcome, Mutation, ReadOps, ScanLimits,
        ScanPage, WriteTxn,
    };
    use crate::storage::keys::{self, KeyRange, LogicalKey};
    use crate::storage::test_support::{empty_tree_key, id, pk};
    use crate::storage::values::{
        ChildEntry, IndexLifecycle, IndexManifest, LeafEntry, PartitionCentroid, PartitionHeader,
        PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation, ValueCodec,
        child_entry_digest_u128,
    };

    use super::{
        AtomicLeafSplitPlan, SourceRemoval, SplitExposure, SplitStart,
        expose_split_with_reserved_keys, split_or_expose,
    };

    #[derive(Default)]
    struct MapWriteTxn {
        data: BTreeMap<Bytes, Bytes>,
        protected_keys: Vec<Bytes>,
        written_keys: Vec<Bytes>,
        cleared_ranges: Vec<KeyRange>,
    }

    impl ReadOps for MapWriteTxn {
        async fn get(&mut self, key: Bytes) -> crate::api::Result<Option<Bytes>> {
            Ok(self.data.get(&key).cloned())
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> crate::api::Result<Vec<Option<Bytes>>> {
            Ok(keys.iter().map(|k| self.data.get(k).cloned()).collect())
        }

        async fn scan(&mut self, _: &KeyRange, _: ScanLimits) -> crate::api::Result<ScanPage> {
            unreachable!()
        }

        async fn batch_scan(
            &mut self,
            _: &[KeyRange],
            _: ScanLimits,
        ) -> crate::api::Result<Vec<ScanPage>> {
            unreachable!()
        }
    }

    impl WriteTxn for MapWriteTxn {
        async fn get_for_update(&mut self, key: Bytes) -> crate::api::Result<Option<Bytes>> {
            self.protected_keys.push(key.clone());
            Ok(self.data.get(&key).cloned())
        }

        async fn batch_get_for_update(
            &mut self,
            keys: Vec<Bytes>,
        ) -> crate::api::Result<Vec<Option<Bytes>>> {
            self.protected_keys.extend(keys.iter().cloned());
            Ok(keys.iter().map(|k| self.data.get(k).cloned()).collect())
        }

        async fn put(&mut self, key: Bytes, value: Bytes) -> crate::api::Result<()> {
            self.written_keys.push(key.clone());
            self.data.insert(key, value);
            Ok(())
        }

        async fn insert(&mut self, _: Bytes, _: Bytes) -> crate::api::Result<InsertOutcome> {
            unreachable!()
        }

        async fn delete(&mut self, key: Bytes) -> crate::api::Result<()> {
            self.written_keys.push(key.clone());
            self.data.remove(&key);
            Ok(())
        }

        async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> crate::api::Result<()> {
            for m in mutations {
                match m {
                    Mutation::Put { key, value } => {
                        self.written_keys.push(key.clone());
                        self.data.insert(key, value);
                    }
                    Mutation::Delete { key } => {
                        self.written_keys.push(key.clone());
                        self.data.remove(&key);
                    }
                }
            }
            Ok(())
        }

        async fn clear_range(&mut self, range: &KeyRange) -> crate::api::Result<()> {
            self.cleared_ranges.push(range.clone());
            self.data
                .retain(|key, _| key.as_ref() < range.start() || key.as_ref() >= range.end());
            Ok(())
        }

        async fn commit_with(self, start: CommitStart) -> crate::api::Result<()> {
            start.begin()
        }

        async fn rollback(self) {}
    }

    #[tokio::test]
    async fn expose_split_with_reserved_keys_skips_tree_manifest_and_is_idempotent() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(1, 4)
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [9; 32]).unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let tree_key = empty_tree_key();
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 32,
            max_mutation_bytes: 16_384,
            mutation_key_overhead_bytes: 0,
        };

        // Seed only root Header (count 5 > max 4) — deliberately omit
        // `TreeManifest` to prove `expose_split_with_reserved_keys` never reads
        // or writes it.
        let mut raw = MapWriteTxn::default();
        let header_key = LogicalKey::Header {
            index: id(1),
            tree_key: tree_key.clone(),
            partition: pk(1),
        };
        raw.data.insert(
            Bytes::from(keys::encode_key(&header_key).unwrap()),
            Bytes::from(
                codec
                    .encode(&PersistentValue::PartitionHeader(
                        PartitionHeader::new(1, 5, 1, None, PartitionTransition::Ready).unwrap(),
                    ))
                    .unwrap(),
            ),
        );

        let left_c = PartitionCentroid::new([0.0_f32, 0.0]);
        let right_c = PartitionCentroid::new([1.0_f32, 1.0]);
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);

        // Invalid reserved target pairs fail closed with InvalidArgument.
        for bad_targets in [(pk(2), pk(2)), (pk(1), pk(2)), (pk(2), pk(1))] {
            assert_eq!(
                expose_split_with_reserved_keys(
                    &mut txn,
                    &tree_key,
                    pk(1),
                    [(bad_targets.0, &left_c), (bad_targets.1, &right_c)],
                )
                .await
                .unwrap_err()
                .kind(),
                ErrorKind::InvalidArgument
            );
        }

        // First call transitions Ready -> DrainingSplit atomically without touching TreeManifest
        // and without staging a redundant MaintenanceHint put.
        assert_eq!(
            expose_split_with_reserved_keys(
                &mut txn,
                &tree_key,
                pk(1),
                [(pk(10), &left_c), (pk(11), &right_c)],
            )
            .await
            .unwrap(),
            SplitExposure::Exposed {
                left: pk(10),
                right: pk(11),
            }
        );
        let tree_manifest_raw = Bytes::from(keys::tree_manifest_key(id(1), &tree_key));
        let hint_raw = Bytes::from(keys::maintenance_hint_key(id(1), &tree_key, pk(1)));
        let raw_after = txn.into_raw();
        assert!(!raw_after.protected_keys.contains(&tree_manifest_raw));
        assert!(!raw_after.written_keys.contains(&tree_manifest_raw));
        assert!(!raw_after.written_keys.contains(&hint_raw));
        // 2 targets * (Header + Centroid + DrainHeader) + 1 source Header = 7 writes.
        assert_eq!(raw_after.written_keys.len(), 7);

        // Re-driving with different reserved keys observes AlreadyExposed
        // with the originally persisted targets.
        let mut redrive = WriteLogicalTxn::for_index(raw_after, &manifest, limits, budget);
        assert_eq!(
            expose_split_with_reserved_keys(
                &mut redrive,
                &tree_key,
                pk(1),
                [(pk(20), &left_c), (pk(21), &right_c)],
            )
            .await
            .unwrap(),
            SplitExposure::AlreadyExposed {
                left: pk(10),
                right: pk(11),
            }
        );
        assert_eq!(redrive.size().mutations(), 0);
        // Absent source reports SourceAdvanced.
        assert_eq!(
            expose_split_with_reserved_keys(
                &mut redrive,
                &tree_key,
                pk(99),
                [(pk(20), &left_c), (pk(21), &right_c)],
            )
            .await
            .unwrap(),
            SplitExposure::SourceAdvanced
        );
    }

    #[tokio::test]
    async fn atomic_leaf_split_non_root_uses_minimal_conflict_set_and_supports_clear_and_point_deletes()
     {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tag", DataType::I64).unwrap()])
            .unwrap()
            .with_leaf_partition_entries(2, 4)
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [5; 32]).unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let tree_key = empty_tree_key();
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 64,
            max_mutation_bytes: 32_768,
            mutation_key_overhead_bytes: 0,
        };
        let left_c = PartitionCentroid::new([0.0_f32, 0.0]);
        let right_c = PartitionCentroid::new([10.0_f32, 10.0]);
        let source_edge = ChildEntry::from_centroid(PartitionCentroid::new([5.0_f32, 5.0]));
        let peer_edge = ChildEntry::from_centroid(PartitionCentroid::new([-10.0_f32, -10.0]));

        let mut entries = Vec::new();
        let mut left_syn = PartitionSynopsis::empty(&manifest);
        let mut right_syn = PartitionSynopsis::empty(&manifest);
        for i in 0_i64..5 {
            let rec_id = Bytes::from(format!("r{i}"));
            let field = vec![Value::I64(i * 10)];
            let code = ValidatedRaBitQ::quantize(&[i as f32, 0.5_f32])
                .unwrap()
                .into_bytes();
            let entry = LeafEntry::new(field.clone(), code);
            let raw_entry = Bytes::from(codec.encode(&PersistentValue::LeafEntry(entry)).unwrap());
            if i < 3 {
                left_syn.expand(&manifest, &field).unwrap();
            } else {
                right_syn.expand(&manifest, &field).unwrap();
            }
            entries.push((rec_id, raw_entry));
        }
        let assign_left = [true, true, true, false, false];
        let synopses = [left_syn.clone(), right_syn.clone()];

        for removal in [
            SourceRemoval::TransactionalClear,
            SourceRemoval::PointDeletes,
        ] {
            let mut raw = MapWriteTxn::default();
            let put_kv = |raw: &mut MapWriteTxn, key: &LogicalKey, value: &PersistentValue| {
                raw.data.insert(
                    Bytes::from(keys::encode_key(key).unwrap()),
                    Bytes::from(codec.encode(value).unwrap()),
                );
            };
            let parent_digest = child_entry_digest_u128(pk(2), source_edge.centroid(), 0.0)
                .wrapping_add(child_entry_digest_u128(pk(3), peer_edge.centroid(), 0.0))
                .to_be_bytes();
            let parent_before = PartitionHeader::new_internal(
                2,
                2,
                4,
                None,
                PartitionTransition::Ready,
                2,
                0,
                0,
                parent_digest,
            )
            .unwrap();
            put_kv(
                &mut raw,
                &LogicalKey::Header {
                    index: id(1),
                    tree_key: tree_key.clone(),
                    partition: pk(1),
                },
                &PersistentValue::PartitionHeader(parent_before),
            );
            put_kv(
                &mut raw,
                &LogicalKey::ChildEntry {
                    index: id(1),
                    tree_key: tree_key.clone(),
                    partition: pk(1),
                    child: pk(2),
                },
                &PersistentValue::ChildEntry(source_edge.clone()),
            );
            put_kv(
                &mut raw,
                &LogicalKey::ChildEntry {
                    index: id(1),
                    tree_key: tree_key.clone(),
                    partition: pk(1),
                    child: pk(3),
                },
                &PersistentValue::ChildEntry(peer_edge.clone()),
            );
            put_kv(
                &mut raw,
                &LogicalKey::Header {
                    index: id(1),
                    tree_key: tree_key.clone(),
                    partition: pk(2),
                },
                &PersistentValue::PartitionHeader(
                    PartitionHeader::new(1, 5, 7, Some(pk(1)), PartitionTransition::Ready).unwrap(),
                ),
            );
            put_kv(
                &mut raw,
                &LogicalKey::Synopsis {
                    index: id(1),
                    tree_key: tree_key.clone(),
                    partition: pk(2),
                },
                &PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
            );
            put_kv(
                &mut raw,
                &LogicalKey::MaintenanceHint {
                    index: id(1),
                    tree_key: tree_key.clone(),
                    partition: pk(2),
                },
                &PersistentValue::MaintenanceHint,
            );
            for (rec_id, raw_entry) in &entries {
                raw.data.insert(
                    Bytes::from(keys::leaf_entry_key(id(1), &tree_key, pk(2), rec_id).unwrap()),
                    raw_entry.clone(),
                );
                put_kv(
                    &mut raw,
                    &LogicalKey::Location {
                        index: id(1),
                        id: rec_id.clone(),
                    },
                    &PersistentValue::RecordLocation(RecordLocation::new(tree_key.clone(), pk(2))),
                );
            }

            let plan = AtomicLeafSplitPlan {
                snapshot_epoch: 7,
                entries: &entries,
                assign_left: &assign_left,
                target_synopses: Some(&synopses),
                source_removal: removal,
            };
            let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
            let outcome = split_or_expose(
                &mut txn,
                &tree_key,
                pk(2),
                Some((pk(10), pk(11))),
                [&left_c, &right_c],
                Some(&plan),
            )
            .await
            .unwrap();
            let SplitStart::CompletedAtomic {
                left,
                right,
                parent,
                targets,
                updated_parent,
            } = outcome
            else {
                panic!("expected atomic completion, got {outcome:?}");
            };
            assert_eq!((left, right, parent), (pk(10), pk(11), Some(pk(1))));
            assert_eq!(targets[0].entry_count(), 3);
            assert_eq!(targets[0].cache_epoch(), 1);
            assert_eq!(targets[0].parent_hint(), Some(pk(1)));
            assert_eq!(targets[1].entry_count(), 2);
            assert_eq!(targets[1].cache_epoch(), 1);
            assert_eq!(targets[1].parent_hint(), Some(pk(1)));
            assert_eq!(updated_parent.2.entry_count(), 3);
            assert_eq!(updated_parent.2.cache_epoch(), 5);
            assert_eq!(updated_parent.2.child_edits(), 5);

            let after = txn.into_raw();
            // Strictly 3 topology read-conflict keys (Manifest is the 4th in open_validated_write).
            assert_eq!(
                after.protected_keys,
                vec![
                    Bytes::from(keys::header_key(id(1), &tree_key, pk(2))),
                    Bytes::from(keys::header_key(id(1), &tree_key, pk(1))),
                    Bytes::from(keys::child_entry_key(id(1), &tree_key, pk(1), pk(2))),
                ]
            );
            assert_eq!(
                after.cleared_ranges.len(),
                usize::from(removal == SourceRemoval::TransactionalClear)
            );
            // Source prefix and MaintenanceHint(source) are completely gone.
            let source_prefix = keys::partition_range(id(1), &tree_key, pk(2));
            assert!(
                after.data.keys().all(
                    |k| k.as_ref() < source_prefix.start() || k.as_ref() >= source_prefix.end()
                )
            );
            assert!(
                !after
                    .data
                    .contains_key(&Bytes::from(keys::maintenance_hint_key(
                        id(1),
                        &tree_key,
                        pk(2)
                    )))
            );
            // Zero transient sidecars or centroids on targets.
            for target in [pk(10), pk(11)] {
                assert!(
                    !after.data.contains_key(&Bytes::from(keys::drain_header_key(
                        id(1),
                        &tree_key,
                        target
                    )))
                );
                assert!(
                    !after
                        .data
                        .contains_key(&Bytes::from(keys::drain_synopsis_key(
                            id(1),
                            &tree_key,
                            target
                        )))
                );
                assert!(!after.data.contains_key(&Bytes::from(keys::centroid_key(
                    id(1),
                    &tree_key,
                    target
                ))));
            }
            // Single +2/-1 ChildDelta persisted at parent epoch 5.
            let delta_key = LogicalKey::ChildDelta {
                index: id(1),
                tree_key: tree_key.clone(),
                partition: pk(1),
                epoch: 5,
            };
            let delta_raw = after
                .data
                .get(&Bytes::from(keys::encode_key(&delta_key).unwrap()))
                .expect("child delta")
                .clone();
            let PersistentValue::ChildDelta(delta) = codec.decode(&delta_key, delta_raw).unwrap()
            else {
                panic!("expected ChildDelta");
            };
            assert_eq!(delta.added(), &[pk(10), pk(11)]);
            assert_eq!(delta.removed(), &[pk(2)]);
        }
    }
}
