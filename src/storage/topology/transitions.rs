//! Atomic split and merge state transitions.
//! Each operation leaves committed topology searchable and rolls back on error.

use std::collections::BTreeSet;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId};
use crate::search::rabitq::{CentroidFormat, LeafCenter};
use crate::storage::backend::{ScanLimits, WriteTxn};
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{self, KeyRange, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::values::{
    CHILD_DELTA_INLINE_MAX_BYTES, ChildDelta, ChildEntry, IndexManifest, LeafCenterValue,
    PartitionCentroid, PartitionHeader, PartitionState, PartitionTransition, TreeManifest,
    child_entries_digest, child_entry_digest,
};
use crate::storage::{MutationBuilder, WriteLogicalTxn, tree_manifest};

use super::discovery::{
    incoming_edge_keys, lock_incoming_edge_and_ready_witness, parse_raw_child_key,
    resolve_and_lock_parent,
};
use super::relocation::{
    RawLeafDrainEntry, read_ready_targets, stage_merge_child_moves, stage_merge_leaf_moves,
    stage_raw_leaf_move,
};
use super::{
    Fence, header_for_update, header_keys, stage_child_delta, stage_created_header, stage_header,
};

/// Never-reused Partition Keys reserved for one split (ADR 0013).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReservedSplitKeys {
    /// Fresh Partition Key for the new level-`L + 1` root (`Some` iff splitting a root).
    pub new_root: Option<PartitionKey>,
    /// Left split target Partition Key.
    pub left: PartitionKey,
    /// Right split target Partition Key.
    pub right: PartitionKey,
}

impl ReservedSplitKeys {
    /// Reserves keys for a non-root split `(left, right)`.
    #[must_use]
    pub const fn non_root(left: PartitionKey, right: PartitionKey) -> Self {
        Self {
            new_root: None,
            left,
            right,
        }
    }

    /// Reserves keys for a root split `(new_root, left, right)`.
    #[must_use]
    pub const fn root(new_root: PartitionKey, left: PartitionKey, right: PartitionKey) -> Self {
        Self {
            new_root: Some(new_root),
            left,
            right,
        }
    }

    /// Assigns consecutive reserved keys starting at `first`: `(new_root,
    /// left, right)` for a root split, otherwise `(left, right)`.
    pub(crate) fn consecutive(first: PartitionKey, is_root: bool) -> Result<Self> {
        let at = |offset: u64| {
            first
                .get()
                .checked_add(offset)
                .and_then(|raw| PartitionKey::new(raw).ok())
                .ok_or_else(|| Error::new(ErrorKind::IdExhausted))
        };
        Ok(if is_root {
            Self::root(first, at(1)?, at(2)?)
        } else {
            Self::non_root(first, at(1)?)
        })
    }
}

/// Outcome of [`split_or_expose`]: either a complete 1-transaction leaf split
/// or the outcome of the `Ready -> DrainingSplit` exposure path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SplitStart {
    /// This transaction committed a complete 1-transaction leaf split: both
    /// targets are `Ready`, the parent (or freshly installed root) received
    /// both targets, and `source` was retired. Produced only when the caller
    /// supplied an [`AtomicLeafSplitPlan`].
    CompletedAtomic {
        left: PartitionKey,
        right: PartitionKey,
        /// Newly installed root `(new_root, tree_key)` when splitting a root
        /// (`None` for non-root).
        new_root: Option<(PartitionKey, TreeKey)>,
        /// Committed `Ready` target Headers `[left, right]`.
        targets: [PartitionHeader; 2],
        /// For a non-root split: `(parent, before, after)`; `None` for a root split
        /// (the new level-2 root holds 2 children and cannot cross `max_internal`).
        updated_parent: Option<(PartitionKey, PartitionHeader, PartitionHeader)>,
    },
    /// The atomic split did not apply; the exposure path's outcome.
    Exposure(ExposeOutcome),
}

/// Outcome of the exposure path, retaining the committed parent Headers
/// needed for boundary-crossing follow-up admission.
#[expect(
    clippy::large_enum_variant,
    reason = "returned once per split exposure off hot paths"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExposeOutcome {
    /// This transaction created `[left, right]` as `ReceivingSplit` targets and
    /// advanced `source` to `DrainingSplit`.
    Exposed {
        left: PartitionKey,
        right: PartitionKey,
        /// Newly installed root `(new_root, header, tree_key)` when splitting a root.
        new_root: Option<(PartitionKey, PartitionHeader, TreeKey)>,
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
    /// The source is absent or in `ReceivingSplit`.
    SourceAdvanced,
    /// The source's current parent cannot accept new children right now.
    ParentNotAccepting,
    /// The source was concurrently promoted to tree root (e.g. by
    /// [`collapse_root`]) after the caller reserved non-root keys, so the
    /// caller must reserve a fresh `new_root` key and supply `source_centroid`.
    NeedsRootReservation,
}

/// Outcome of [`finalize_split`], retaining the committed Headers of the
/// promoted targets and updated parent (before/after) for follow-up admission.
#[expect(
    clippy::large_enum_variant,
    reason = "returned once per split completion off hot paths; keeping Copy avoids heap allocation"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FinalizeOutcome {
    /// This transaction promoted `[left, right]`, removed `source`'s incoming
    /// `ChildEntry` from its parent, and retired `source`.
    Finalized {
        /// Committed `Ready` target Headers `[left, right]`.
        targets: [PartitionHeader; 2],
        /// The updated parent as `(parent, before, after)`.
        updated_parent: (PartitionKey, PartitionHeader, PartitionHeader),
    },
    /// A prior committed finalize already removed the source's Header.
    AlreadyCompleted,
    /// The source is `DrainingSplit` but its exact entry count is not zero.
    NotDrained,
    /// The source is no longer `DrainingSplit`.
    NotDraining,
}

/// Returns whether a non-root parent partition's committed Header permits
/// installing two new child split targets.
const fn parent_accepts_split_exposure(parent_header: PartitionHeader) -> bool {
    matches!(
        parent_header.state(),
        PartitionState::Ready | PartitionState::ReceivingSplit
    )
}

/// Pre-planned read-snapshot inputs for attempting a 1-transaction atomic leaf
/// split (`Ready` leaf -> two `Ready` leaves in one write transaction).
///
/// The caller gathers this plan from one read snapshot at `snapshot_epoch`
/// (`Header(source).cache_epoch()`). Inside the write transaction, matching
/// `cache_epoch` proves no foreground mutation or merge modified the leaf since
/// the snapshot, allowing all entries, locations, and parent/root topology
/// updates to commit atomically in one transaction.
#[derive(Clone, Copy)]
pub struct AtomicLeafSplitPlan<'a> {
    /// `Header(source).cache_epoch()` observed in the planning read snapshot.
    pub snapshot_epoch: u64,
    /// Snapshot `(record_id, validated_raw_leaf_entry)` pairs.
    pub entries: &'a [(Bytes, Bytes)],
    /// Per-entry routing bit aligned with `entries`: `true` routes to `left`,
    /// `false` routes to `right`.
    pub assign_left: &'a [bool],
    /// Row-major preprocessed routing vectors aligned with `entries`; each
    /// entry is re-encoded against its target's `LeafCenter`.
    pub routings: &'a [f32],
}

/// Starts one split of `source` in a single write transaction: a complete
/// 1-transaction leaf split when `atomic_plan` still applies, otherwise the
/// `Ready -> DrainingSplit` exposure of two `ReceivingSplit` targets (ADR 0014).
///
/// The target keys (and `new_root` when splitting a root) come from the caller's
/// never-reused `reserved` keys (ADR 0013). The transaction update-protects
/// `Header(source)` and either `TreeManifest(tree_key)` (root split) or
/// `Header(parent)` and `ChildEntry(parent, source)` via the advisory
/// `parent_hint` (non-root split). An invalid `reserved` set is
/// `InvalidArgument`. When exposing a root split, `source_centroid` must be
/// provided for `ChildEntry(new_root, source)`. The atomic path runs only for a
/// level-1 source whose `cache_epoch` still equals `atomic_plan.snapshot_epoch`:
/// every mutation to a `Ready` leaf bumps that epoch, so equality proves every
/// snapshot `LeafEntry` and `RecordLocation` is current. When the staged atomic
/// split exceeds the transaction's admission budget, the same transaction
/// exposes instead, reusing the trained centroids and reserved keys.
///
/// `parent_candidates` are advisory parents probed together with the source's
/// `parent_hint` (ADR 0007); a caller that observed a stale hint passes the
/// nearest parents from its cached descent, otherwise an empty slice.
#[expect(
    clippy::too_many_arguments,
    reason = "one split start: source identity, reserved keys, trained models, optional leaf centers and atomic plan, and advisory parent candidates"
)]
pub async fn split_or_expose<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    source: PartitionKey,
    reserved: ReservedSplitKeys,
    centroids: [&PartitionCentroid; 2],
    source_centroid: Option<&PartitionCentroid>,
    leaf_centers: Option<[&LeafCenterValue; 2]>,
    atomic_plan: Option<&AtomicLeafSplitPlan<'_>>,
    parent_candidates: &[PartitionKey],
) -> Result<SplitStart> {
    let split = match lock_split_source(
        txn,
        tree_id,
        source,
        reserved,
        centroids,
        source_centroid,
        leaf_centers,
        parent_candidates,
    )
    .await?
    {
        Ok(split) => split,
        Err(outcome) => return Ok(SplitStart::Exposure(outcome)),
    };
    if let Some(plan) = atomic_plan
        && split.source_header.level() == 1
        && split.source_header.cache_epoch() == plan.snapshot_epoch
    {
        let manifest = txn.require_manifest()?;
        let counter_key: Bytes =
            keys::leaf_counter_key(manifest.logical_index_id(), tree_id, source).into();
        match stage_atomic_leaf_split(txn, manifest, tree_id, &split, plan) {
            Ok((mut mutations, clear_range, outcome))
                if txn.can_protect_and_apply_with_clear(
                    &[counter_key.as_ref()],
                    &mutations,
                    Some(&clear_range),
                ) =>
            {
                // The atomic split moves exactly the snapshot entries, so it fences the
                // source's counter: any concurrent membership change aborts it.
                txn.protect(vec![counter_key])?;
                mutations.clear_range(clear_range)?;
                txn.apply_final(mutations).await?;
                return Ok(outcome);
            }
            Ok(_) => {}
            Err(error) if error.kind() == ErrorKind::LimitExceeded => {}
            Err(error) => return Err(error),
        }
    }
    apply_expose_split_locked(txn, tree_id, &split)
        .await
        .map(SplitStart::Exposure)
}

/// Parent authority locked for one split: either an existing parent (non-root
/// split) or a freshly allocated root replacing `TreeManifest.root` (root split).
enum SplitParent {
    Existing {
        parent: PartitionKey,
        header: PartitionHeader,
        edge: ChildEntry,
    },
    NewRoot {
        new_root: PartitionKey,
        tree_key: TreeKey,
    },
}

impl SplitParent {
    const fn parent_key(&self) -> PartitionKey {
        match *self {
            Self::Existing { parent, .. } => parent,
            Self::NewRoot { new_root, .. } => new_root,
        }
    }
}

/// Revalidates and update-protects one split's `source` and its parent (or
/// `TreeManifest` for a root source) against its `reserved` keys, writing nothing.
///
/// Returns `Err(outcome)` when the source cannot start a split now.
#[expect(
    clippy::too_many_arguments,
    reason = "revalidates and locks split source, parent, centroids, and leaf centers"
)]
async fn lock_split_source<'c, T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    source: PartitionKey,
    reserved: ReservedSplitKeys,
    centroids: [&'c PartitionCentroid; 2],
    source_centroid: Option<&'c PartitionCentroid>,
    leaf_centers: Option<[&'c LeafCenterValue; 2]>,
    parent_candidates: &[PartitionKey],
) -> Result<std::result::Result<SplitTargets<'c>, ExposeOutcome>> {
    let ReservedSplitKeys {
        new_root,
        left,
        right,
    } = reserved;
    if left == right || left == source || right == source {
        return Err(Error::invalid_argument());
    }
    if let Some(new_root) = new_root
        && (new_root == source || new_root == left || new_root == right)
    {
        return Err(Error::invalid_argument());
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();

    // Coalesce the root-split TreeManifest (zero-Tree-Key) or TreeReverse
    // (keyed) lookup into RTT 1 alongside `[Header(source), LeafCounter(source)]`;
    // keyed indexes then read `TreeManifest` once the Tree Key is known.
    if new_root.is_some() {
        let [header_key, counter_key] = header_keys(index, tree_id, source);
        let third_key = root_warm_key(manifest, tree_id)?;
        let _ = txn
            .batch_get_raw(vec![header_key, counter_key, third_key])
            .await?;
    }

    // Protect the source's structure so concurrent transitions serialize; its
    // absence means a completed split/merge retired it. Concurrent membership
    // changes do not conflict: exposure redirects later writes, and the drain
    // moves every entry the counter accounts for.
    let Some(source_header) =
        header_for_update(txn, index, tree_id, source, Fence::Structure).await?
    else {
        return Ok(Err(ExposeOutcome::SourceAdvanced));
    };
    match source_header.transition() {
        PartitionTransition::Ready => {}
        PartitionTransition::DrainingSplit { left, right } => {
            return Ok(Err(ExposeOutcome::AlreadyExposed { left, right }));
        }
        PartitionTransition::ReceivingSplit { .. } => {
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

    let dim = manifest.config().dimension();
    let parent_level = source_header
        .level()
        .checked_add(1)
        .ok_or_else(Error::corruption)?;
    let expected_format = CentroidFormat::for_child_level(dim, parent_level);
    if centroids
        .iter()
        .chain(source_centroid.iter())
        .any(|c| c.dimension() != dim || c.format() != expected_format)
    {
        return Err(Error::invalid_argument());
    }
    if source_header.level() == 1 {
        let Some([left_lc, right_lc]) = leaf_centers else {
            return Err(Error::invalid_argument());
        };
        if left_lc.center().dimension() != dim || right_lc.center().dimension() != dim {
            return Err(Error::invalid_argument());
        }
    } else if leaf_centers.is_some() {
        return Err(Error::invalid_argument());
    }

    let parent = if source_header.is_root() {
        let Some(new_root) = new_root else {
            return Ok(Err(ExposeOutcome::NeedsRootReservation));
        };
        let tree_key = lock_root_tree_manifest(txn, manifest, tree_id, source).await?;
        SplitParent::NewRoot { new_root, tree_key }
    } else {
        let (parent, parent_header, edge) =
            resolve_and_lock_parent(txn, tree_id, source, source_header, parent_candidates).await?;
        if !parent_accepts_split_exposure(parent_header) {
            return Ok(Err(ExposeOutcome::ParentNotAccepting));
        }
        SplitParent::Existing {
            parent,
            header: parent_header,
            edge,
        }
    };
    Ok(Ok(SplitTargets {
        source,
        source_header,
        parent,
        targets: (left, right),
        centroids,
        source_centroid,
        leaf_centers,
    }))
}

/// One split's revalidated source, its locked parent (or new root), and its
/// never-reused target keys (ADR 0013) with their trained centroids.
struct SplitTargets<'a> {
    source: PartitionKey,
    source_header: PartitionHeader,
    parent: SplitParent,
    targets: (PartitionKey, PartitionKey),
    centroids: [&'a PartitionCentroid; 2],
    source_centroid: Option<&'a PartitionCentroid>,
    leaf_centers: Option<[&'a LeafCenterValue; 2]>,
}

impl SplitTargets<'_> {
    /// The immutable `i8` `LeafCenter`s of level-1 leaf split targets.
    fn leaf_centers(&self) -> Result<[LeafCenter; 2]> {
        let [left, right] = self.leaf_centers.ok_or_else(Error::corruption)?;
        Ok([left.center().clone(), right.center().clone()])
    }

    /// `[(left, left_centroid), (right, right_centroid)]`.
    fn pairs(&self) -> [(PartitionKey, &PartitionCentroid); 2] {
        let (left, right) = self.targets;
        let [left_centroid, right_centroid] = self.centroids;
        [(left, left_centroid), (right, right_centroid)]
    }
}

/// Stages one atomic internal membership edit of `parent` whose Header moves
/// from `before` to `after`: installs the `added` Child Entries, deletes the
/// `removed` one, writes `after`, keeps `parent`'s `MaintenanceHint` exact,
/// and records the matching `ChildDelta` at `after`'s epoch — inlining added
/// projections up to `CHILD_DELTA_INLINE_MAX_BYTES`, `max_value_bytes`, and
/// `txn.can_apply_with_clear(mutations, clear_range)`, falling back to key-only
/// in one place when the inline payload would exceed the transaction budget.
#[expect(
    clippy::too_many_arguments,
    reason = "one parent membership edit: txn budget authority, identity, Header transition, and edge changes"
)]
fn stage_membership_edit<T: WriteTxn>(
    txn: &WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    parent: PartitionKey,
    before: PartitionHeader,
    after: PartitionHeader,
    added: &[(PartitionKey, &PartitionCentroid)],
    removed: Option<PartitionKey>,
    clear_range: Option<&KeyRange>,
) -> Result<()> {
    let index = manifest.logical_index_id();
    let dim = manifest.config().dimension();
    let expected_format = CentroidFormat::for_child_level(dim, after.level());
    for (child, centroid) in added {
        if centroid.dimension() != dim || centroid.format() != expected_format {
            return Err(Error::invalid_argument());
        }
        mutations.put_bytes(
            keys::child_entry_key(index, tree_id, parent, *child),
            ChildEntry::from_centroid((*centroid).clone()).encode(manifest)?,
        )?;
    }
    if let Some(child) = removed {
        mutations.delete_bytes(keys::child_entry_key(index, tree_id, parent, child))?;
    }
    stage_header(mutations, index, tree_id, parent, after)?;
    maintenance_hints::stage_transition(
        mutations,
        manifest.config(),
        index,
        tree_id,
        parent,
        before,
        after,
    )?;
    let max_inline = CHILD_DELTA_INLINE_MAX_BYTES.min(mutations.hard_limits().max_value_bytes);
    let delta = ChildDelta::from_entries_with_cap(
        added,
        removed.into_iter().collect(),
        manifest.config().dimension(),
        max_inline,
    )
    .map_err(|_| Error::corruption())?;
    let is_inline = delta.is_inline();
    let fallback = is_inline.then(|| (delta.added().to_vec(), delta.removed().to_vec()));
    let admitted = match stage_child_delta(
        mutations,
        index,
        tree_id,
        parent,
        after.cache_epoch(),
        delta,
    ) {
        Ok(()) => !is_inline || txn.can_apply_with_clear(mutations, clear_range),
        Err(err) if is_inline && err.kind() == ErrorKind::LimitExceeded => false,
        Err(err) => return Err(err),
    };
    if !admitted {
        let (added_keys, removed_keys) = fallback.ok_or_else(Error::corruption)?;
        let key_only =
            ChildDelta::new(added_keys, removed_keys).map_err(|_| Error::corruption())?;
        stage_child_delta(
            mutations,
            index,
            tree_id,
            parent,
            after.cache_epoch(),
            key_only,
        )?;
    }
    Ok(())
}

/// Stages creation of a brand-new `Ready` internal root one level above a
/// splitting root, installing its `ChildEntry` rows, updating
/// `TreeManifest.root`, and staging its `MaintenanceHint` if actionable.
fn stage_new_root(
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    tree_key: &TreeKey,
    new_root: PartitionKey,
    new_level: u32,
    children: &[(PartitionKey, &PartitionCentroid)],
) -> Result<PartitionHeader> {
    let index = manifest.logical_index_id();
    let dim = manifest.config().dimension();
    let expected_format = CentroidFormat::for_child_level(dim, new_level);
    if children
        .iter()
        .any(|&(_, c)| c.dimension() != dim || c.format() != expected_format)
    {
        return Err(Error::invalid_argument());
    }
    let count = u32::try_from(children.len()).map_err(|_| Error::corruption())?;
    let digest = child_entries_digest(children.iter().copied()).to_be_bytes();
    let header = PartitionHeader::new_internal(
        new_level,
        count,
        1,
        None,
        PartitionTransition::Ready,
        digest,
    )
    .map_err(|_| Error::corruption())?;
    for &(child, centroid) in children {
        mutations.put_bytes(
            keys::child_entry_key(index, tree_id, new_root, child),
            ChildEntry::from_centroid(centroid.clone()).encode(manifest)?,
        )?;
    }
    stage_created_header(mutations, index, tree_id, new_root, header)?;
    mutations.put_bytes(
        keys::tree_manifest_key(index, tree_key),
        TreeManifest::new(tree_id, new_root).encode(),
    )?;
    maintenance_hints::stage_new_partition(
        mutations,
        manifest.config(),
        index,
        tree_id,
        new_root,
        header,
    )?;
    Ok(header)
}

/// Stages the complete 1-transaction leaf split without applying it.
///
/// Returns the staged mutations, the source prefix to range-clear afterwards,
/// and the outcome to report once both are applied. `LimitExceeded` means the
/// split does not fit this transaction's admission budget.
fn stage_atomic_leaf_split<'manifest, T: WriteTxn>(
    txn: &WriteLogicalTxn<'manifest, T>,
    manifest: &'manifest IndexManifest,
    tree_id: TreeId,
    split: &SplitTargets<'_>,
    plan: &AtomicLeafSplitPlan<'_>,
) -> Result<(MutationBuilder<'manifest>, KeyRange, SplitStart)> {
    let index = manifest.logical_index_id();
    let SplitTargets {
        source,
        source_header,
        targets: (left, right),
        ..
    } = *split;
    let entry_count = source_header.entry_count();
    let dimension = manifest.config().dimension();
    if plan.entries.len() != plan.assign_left.len()
        || plan.routings.len() != plan.entries.len() * dimension
        || plan.entries.len() as u64 != u64::from(entry_count)
    {
        return Err(Error::corruption());
    }
    let left_count = u32::try_from(plan.assign_left.iter().filter(|&&go_left| go_left).count())
        .map_err(|_| Error::corruption())?;
    let right_count = entry_count
        .checked_sub(left_count)
        .ok_or_else(Error::corruption)?;
    if left_count == 0 || right_count == 0 {
        return Err(Error::corruption());
    }
    let mut mutations = txn.mutations();
    let centers = split.leaf_centers()?;

    // Create two Ready leaf targets with exact counters (cache_epoch = 1) and
    // their trained-centroid LeafCenters.
    let target_parent_hint = Some(split.parent.parent_key());
    let mut target_headers = [source_header; 2];
    for (slot, (target, count)) in [(left, left_count), (right, right_count)]
        .into_iter()
        .enumerate()
    {
        let target_header =
            PartitionHeader::new(1, count, 1, target_parent_hint, PartitionTransition::Ready)
                .map_err(|_| Error::corruption())?;
        stage_created_header(&mut mutations, index, tree_id, target, target_header)?;
        mutations.put_bytes(
            keys::leaf_center_key(index, tree_id, target),
            LeafCenterValue::new(centers[slot].clone()).encode(manifest)?,
        )?;
        maintenance_hints::stage_new_partition(
            &mut mutations,
            manifest.config(),
            index,
            tree_id,
            target,
            target_header,
        )?;
        target_headers[slot] = target_header;
    }

    // Relocate every snapshot LeafEntry, re-encoded against its target's
    // center, and repoint its RecordLocation (establishing write conflicts
    // against any racing remote mutation).
    let mut seen_ids = BTreeSet::new();
    for (((record_id, raw_leaf_entry), &go_left), routing) in plan
        .entries
        .iter()
        .zip(plan.assign_left)
        .zip(plan.routings.chunks_exact(dimension))
    {
        if !seen_ids.insert(record_id.as_ref()) {
            return Err(Error::corruption());
        }
        let entry = RawLeafDrainEntry {
            record_id: record_id.clone(),
            raw_leaf_entry: raw_leaf_entry.clone(),
            target: if go_left { left } else { right },
            routing,
        };
        let center = &centers[usize::from(!go_left)];
        stage_raw_leaf_move(
            &mut mutations,
            manifest,
            tree_id,
            source,
            &entry,
            center,
            false,
        )?;
    }

    // Stage source retirement before the parent membership edit so `ChildDelta`
    // is the last point write staged into `mutations`.
    let clear_range =
        stage_source_retirement(&mut mutations, manifest, tree_id, source, source_header)?;

    // Switch topology and retire the source (both root and non-root).
    let added = split.pairs();
    let (new_root, updated_parent) = match &split.parent {
        SplitParent::Existing {
            parent,
            header: before,
            edge,
        } => {
            let digest_added = child_entries_digest(added);
            let digest_removed = child_entry_digest(source, edge.model());
            let after =
                before.apply_internal_membership_commit(2, 1, digest_added, digest_removed)?;
            stage_membership_edit(
                txn,
                &mut mutations,
                manifest,
                tree_id,
                *parent,
                *before,
                after,
                &added,
                Some(source),
                Some(&clear_range),
            )?;
            (None, Some((*parent, *before, after)))
        }
        SplitParent::NewRoot { new_root, tree_key } => {
            let _ = stage_new_root(
                &mut mutations,
                manifest,
                tree_id,
                tree_key,
                *new_root,
                2,
                &added,
            )?;
            (Some((*new_root, tree_key.clone())), None)
        }
    };

    let outcome = SplitStart::CompletedAtomic {
        left,
        right,
        new_root,
        targets: target_headers,
        updated_parent,
    };
    Ok((mutations, clear_range, outcome))
}

/// Creates both `ReceivingSplit` targets (for leaves, with zero counters and
/// `LeafCenter`s), installs their Child Entries in the existing parent or a
/// freshly allocated `Ready` root one level up (updating `TreeManifest.root`),
/// and advances the locked source to `DrainingSplit`.
///
/// Target keys (and `new_root` for a root split) come from the never-reused
/// Partition Key allocator (ADR 0013), so no newly allocated key can already
/// exist and none is read.
async fn apply_expose_split_locked<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    split: &SplitTargets<'_>,
) -> Result<ExposeOutcome> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let SplitTargets {
        source,
        source_header,
        targets: (left, right),
        ..
    } = *split;
    let level = source_header.level();

    let parent_key = split.parent.parent_key();
    let target_parent_hint = Some(parent_key);
    let centers = if level == 1 {
        Some(split.leaf_centers()?)
    } else {
        None
    };
    let mut mutations = txn.mutations();
    for (slot, (target, _)) in split.pairs().into_iter().enumerate() {
        stage_created_header(
            &mut mutations,
            index,
            tree_id,
            target,
            PartitionHeader::new(
                level,
                0,
                0,
                target_parent_hint,
                PartitionTransition::ReceivingSplit { source },
            )
            .map_err(|_| Error::corruption())?,
        )?;
        if level == 1 {
            mutations.put_bytes(
                keys::leaf_center_key(index, tree_id, target),
                LeafCenterValue::new(centers.as_ref().ok_or_else(Error::corruption)?[slot].clone())
                    .encode(manifest)?,
            )?;
        }
    }
    let (new_root, updated_parent, updated_source_header) = match &split.parent {
        SplitParent::Existing {
            parent,
            header: before,
            ..
        } => {
            let added = split.pairs();
            let after = before.apply_internal_membership_commit(
                2,
                0,
                child_entries_digest(added),
                MultisetDigest::ZERO,
            )?;
            stage_membership_edit(
                txn,
                &mut mutations,
                manifest,
                tree_id,
                *parent,
                *before,
                after,
                &added,
                None,
                None,
            )?;
            // Refresh the advisory hint while rewriting the source anyway, so
            // the drain and completion resolve the parent in O(1).
            let updated_source = source_header
                .with_parent_hint_and_transition(
                    Some(*parent),
                    PartitionTransition::DrainingSplit { left, right },
                )
                .map_err(|_| Error::corruption())?;
            (None, Some((*parent, *before, after)), updated_source)
        }
        SplitParent::NewRoot { new_root, tree_key } => {
            let source_centroid = split.source_centroid.ok_or_else(Error::invalid_argument)?;
            let [left_pair, right_pair] = split.pairs();
            let children = [(source, source_centroid), left_pair, right_pair];
            let new_level = level.checked_add(1).ok_or_else(Error::corruption)?;
            let root_header = stage_new_root(
                &mut mutations,
                manifest,
                tree_id,
                tree_key,
                *new_root,
                new_level,
                &children,
            )?;
            let updated_source = source_header
                .with_parent_hint_and_transition(
                    Some(*new_root),
                    PartitionTransition::DrainingSplit { left, right },
                )
                .map_err(|_| Error::corruption())?;
            (
                Some((*new_root, root_header, tree_key.clone())),
                None,
                updated_source,
            )
        }
    };

    stage_header(
        &mut mutations,
        index,
        tree_id,
        source,
        updated_source_header,
    )?;
    maintenance_hints::stage_transition(
        &mut mutations,
        manifest.config(),
        index,
        tree_id,
        source,
        source_header,
        updated_source_header,
    )?;
    txn.apply_final(mutations).await?;
    Ok(ExposeOutcome::Exposed {
        left,
        right,
        new_root,
        updated_parent,
    })
}

/// Completes one fully drained split in a single final transaction, returning
/// promoted target Headers and the updated parent's before/after Headers for
/// follow-up maintenance admission.
///
/// The exact source count, read with the source's counter protected, is the
/// sole proof of emptiness; no entry scan is repeated (ADR 0014). The
/// transaction revalidates the `DrainingSplit { left, right }` state, promotes
/// both targets from `ReceivingSplit` to `Ready` by rewriting only their
/// structure, removes the source's unique incoming Child Entry (resolved via
/// the advisory `parent_hint` with bounded root-down fallback and
/// update-protected) together with the parent's exact count, and
/// transactionally range-clears the retired source prefix. Every
/// `DrainingSplit` partition is non-root (Invariant 3).
pub async fn finalize_split<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    source: PartitionKey,
    parent_candidates: &[PartitionKey],
) -> Result<FinalizeOutcome> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let Some(header) = header_for_update(txn, index, tree_id, source, Fence::Exact).await? else {
        // Header is gone: a previous committed finalize completed this split.
        return Ok(FinalizeOutcome::AlreadyCompleted);
    };
    let PartitionTransition::DrainingSplit { left, right } = header.transition() else {
        return Ok(FinalizeOutcome::NotDraining);
    };
    if header.is_root() {
        return Err(Error::corruption());
    }
    if header.entry_count() != 0 {
        return Ok(FinalizeOutcome::NotDrained);
    }
    let level = header.level();
    let is_leaf = level == 1;

    // Coalesce both targets' views, the advisory parent edge + any descent
    // candidates, and the zero-count fail-closed entry probe into one pipelined
    // snapshot round trip. Already-cached keys (such as a leaf's live
    // `parent_hint` warmed by `stale_leaf_parent_candidates`) are served from
    // `txn.read_cache` without re-reading the backend.
    let mut warm_keys =
        Vec::with_capacity(2 * (1 + usize::from(is_leaf)) + 2 * (1 + parent_candidates.len()));
    for target in [left, right] {
        if is_leaf {
            warm_keys.extend(header_keys(index, tree_id, target));
        } else {
            warm_keys.push(keys::header_key(index, tree_id, target).into());
        }
    }
    for parent in header
        .parent_hint()
        .into_iter()
        .chain(parent_candidates.iter().copied())
    {
        warm_keys.extend(incoming_edge_keys(index, tree_id, parent, source));
    }
    if warm_and_probe_entries(txn, manifest, tree_id, source, is_leaf, &warm_keys).await? {
        return Err(Error::corruption());
    }

    // Promote both targets; a target in any other state contradicts the
    // committed DrainingSplit source and is Corruption. Only their structure
    // changes, so it alone is protected and their counters keep accumulating
    // concurrent membership changes.
    let mut mutations = txn.mutations();
    let mut promoted_targets = [header; 2];
    for (slot, target) in [left, right].into_iter().enumerate() {
        let target_header = header_for_update(txn, index, tree_id, target, Fence::Structure)
            .await?
            .ok_or_else(Error::corruption)?;
        match target_header.transition() {
            PartitionTransition::ReceivingSplit { source: s } if s == source => {}
            _ => return Err(Error::corruption()),
        }
        if target_header.level() != level {
            return Err(Error::corruption());
        }
        let promoted_target_header = target_header
            .with_transition(PartitionTransition::Ready)
            .map_err(|_| Error::corruption())?;
        stage_header(
            &mut mutations,
            index,
            tree_id,
            target,
            promoted_target_header,
        )?;
        maintenance_hints::stage_transition(
            &mut mutations,
            manifest.config(),
            index,
            tree_id,
            target,
            target_header,
            promoted_target_header,
        )?;
        promoted_targets[slot] = promoted_target_header;
    }

    // Remove the source's unique incoming reference via advisory `parent_hint`
    // and caller-supplied descent candidates (falling back to root-down scan
    // only when all miss). Every `DrainingSplit` partition is non-root
    // (Invariant 3).
    let incoming = resolve_and_lock_parent(txn, tree_id, source, header, parent_candidates).await?;
    let (parent, parent_before, parent_after) =
        stage_remove_incoming_edge(txn, &mut mutations, manifest, tree_id, source, incoming)?;
    apply_remove_source_prefix(txn, mutations, manifest, tree_id, source, header, false).await?;
    Ok(FinalizeOutcome::Finalized {
        targets: promoted_targets,
        updated_parent: (parent, parent_before, parent_after),
    })
}

/// Pre-planned read-snapshot inputs for a 1-transaction atomic merge of one
/// undersized non-root `Ready` partition (`Ready -> retired`).
///
/// The caller gathers every source entry with its snapshot-selected `Ready`
/// target (empty for an empty source) from one read snapshot at
/// `snapshot_epoch`. Inside the write transaction, protecting the exact source
/// authority and verifying `cache_epoch == snapshot_epoch` proves no
/// concurrent edit modified the partition since planning.
#[derive(Clone, Copy)]
pub enum AtomicMergePlan<'a> {
    /// Level-1 leaf merge plan (`moves` aligned with all snapshot Leaf Entries).
    Leaf {
        /// `LeafCounter(source).cache_epoch()` observed in the planning snapshot.
        snapshot_epoch: u64,
        /// Every snapshot source entry with its destination `Ready` leaf.
        moves: &'a [RawLeafDrainEntry<'a>],
    },
    /// Level-`> 1` internal merge plan (`moves` aligned with all snapshot Child Entries).
    Internal {
        /// `Header(source).cache_epoch()` observed in the planning snapshot.
        snapshot_epoch: u64,
        /// Every snapshot `(child, ChildEntry, target)` move to a `Ready` peer.
        moves: &'a [(PartitionKey, ChildEntry, PartitionKey)],
    },
}

impl AtomicMergePlan<'_> {
    const fn snapshot_epoch(self) -> u64 {
        match self {
            Self::Leaf { snapshot_epoch, .. } | Self::Internal { snapshot_epoch, .. } => {
                snapshot_epoch
            }
        }
    }

    const fn is_leaf(self) -> bool {
        matches!(self, Self::Leaf { .. })
    }

    const fn len(self) -> usize {
        match self {
            Self::Leaf { moves, .. } => moves.len(),
            Self::Internal { moves, .. } => moves.len(),
        }
    }

    fn distinct_targets(self) -> Vec<PartitionKey> {
        let mut targets: Vec<PartitionKey> = match self {
            Self::Leaf { moves, .. } => moves.iter().map(|entry| entry.target).collect(),
            Self::Internal { moves, .. } => moves.iter().map(|&(_, _, target)| target).collect(),
        };
        targets.sort_unstable();
        targets.dedup();
        targets
    }
}

/// Outcome of [`atomic_merge`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AtomicMergeOutcome {
    /// This transaction committed a complete 1-transaction merge: every entry
    /// (if any) relocated atomically to `Ready` targets, the parent removed
    /// `source` with one `ChildDelta`, and `source` was retired.
    Completed {
        /// Updated `(parent, after)` for post-merge follow-up admission.
        updated_parent: (PartitionKey, PartitionHeader),
        /// Actionable `Ready` targets whose post-move view requires
        /// maintenance (for example, after crossing `max_*_partition_entries`).
        target_followups: Vec<PartitionKey>,
        /// Non-actionable leaf targets whose `MaintenanceHint` was marked with
        /// their commutative counter add, queued for delayed local confirmation.
        target_confirm_hints: Vec<PartitionKey>,
    },
    /// The source is absent, a root, non-`Ready`, or at/above its level minimum.
    NotEligible,
    /// The source's `cache_epoch` changed since the planning snapshot.
    EpochChanged,
    /// At least one planned target left `Ready` or retired; reselect targets.
    TargetChanged,
    /// An empty source had no legal same-level `Ready` witness peer.
    NoReadyTarget,
}

/// Atomically merges and retires an undersized non-root `Ready` partition
/// (leaf or internal) in a single write transaction (ADR 0008).
///
/// Protects the source's exact view (`Header` + `LeafCounter` for leaves;
/// `Header` for internals) and verifies `cache_epoch == plan.snapshot_epoch()`.
/// Non-empty sources protect every target's structural `Header` (requiring all
/// to remain `Ready` at the source's level), move every entry atomically,
/// remove the incoming `ChildEntry` from the locked parent with one
/// `ChildDelta`, and range-clear the retired source prefix. Empty sources
/// probe their entry range fail-closed and protect one same-level `Ready`
/// witness peer so concurrent empty-partition retirements never leave a level
/// without a `Ready` partition.
///
/// `parent_candidates` are advisory parents probed together with `source`'s
/// `parent_hint`, as for [`split_or_expose`].
pub async fn atomic_merge<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    source: PartitionKey,
    plan: AtomicMergePlan<'_>,
    parent_candidates: &[PartitionKey],
) -> Result<AtomicMergeOutcome> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let Some(header) = header_for_update(txn, index, tree_id, source, Fence::Exact).await? else {
        return Ok(AtomicMergeOutcome::NotEligible);
    };
    if header.transition() != PartitionTransition::Ready
        || header.is_root()
        || header.entry_count() >= manifest.config().min_partition_entries(header.level())
    {
        return Ok(AtomicMergeOutcome::NotEligible);
    }
    let is_leaf = header.level() == 1;
    if is_leaf != plan.is_leaf() {
        return Err(Error::corruption());
    }
    if header.cache_epoch() != plan.snapshot_epoch() {
        return Ok(AtomicMergeOutcome::EpochChanged);
    }
    if plan.len() as u64 != u64::from(header.entry_count()) {
        return Err(Error::corruption());
    }

    let (incoming, mut mutations, target_followups, target_confirm_hints) = if plan.len() == 0 {
        let mut warm_keys = Vec::with_capacity(2);
        if let Some(hint) = header.parent_hint() {
            warm_keys.extend(incoming_edge_keys(index, tree_id, hint, source));
        }
        // An empty source retires on its zero count alone: probe for a live
        // entry in the same round trip and fail closed if count drifted.
        if warm_and_probe_entries(txn, manifest, tree_id, source, is_leaf, &warm_keys).await? {
            return Err(Error::corruption());
        }
        let (incoming, Some(_witness)) =
            lock_incoming_edge_and_ready_witness(txn, tree_id, source, header, parent_candidates)
                .await?
        else {
            return Ok(AtomicMergeOutcome::NoReadyTarget);
        };
        (incoming, txn.mutations(), Vec::new(), Vec::new())
    } else {
        let targets = plan.distinct_targets();
        let mut warm_keys = Vec::with_capacity(2 + (2 + usize::from(is_leaf)) * targets.len());
        if let Some(hint) = header.parent_hint() {
            warm_keys.extend(incoming_edge_keys(index, tree_id, hint, source));
        }
        for &partition in &targets {
            if is_leaf {
                warm_keys.extend(header_keys(index, tree_id, partition));
                warm_keys.push(keys::leaf_center_key(index, tree_id, partition).into());
            } else {
                warm_keys.push(keys::header_key(index, tree_id, partition).into());
            }
        }
        txn.batch_get_raw(warm_keys).await?;
        let Some(ready_targets) =
            read_ready_targets(txn, manifest, tree_id, source, header, &targets).await?
        else {
            return Ok(AtomicMergeOutcome::TargetChanged);
        };
        let target_fence: Vec<Bytes> = ready_targets.header_keys(index, tree_id).collect();
        txn.protect(target_fence)?;
        let incoming =
            resolve_and_lock_parent(txn, tree_id, source, header, parent_candidates).await?;

        let mut mutations = txn.mutations();
        let (followups, confirm_hints) = match plan {
            AtomicMergePlan::Leaf { moves, .. } => {
                stage_merge_leaf_moves(txn, &mut mutations, tree_id, &ready_targets, moves).await?
            }
            AtomicMergePlan::Internal { moves, .. } => {
                let followups = stage_merge_child_moves(
                    &mut mutations,
                    manifest,
                    tree_id,
                    &ready_targets,
                    moves,
                )?;
                (followups, Vec::new())
            }
        };
        (incoming, mutations, followups, confirm_hints)
    };
    let (parent, _, parent_after) =
        stage_remove_incoming_edge(txn, &mut mutations, manifest, tree_id, source, incoming)?;
    apply_remove_source_prefix(txn, mutations, manifest, tree_id, source, header, true).await?;
    Ok(AtomicMergeOutcome::Completed {
        updated_parent: (parent, parent_after),
        target_followups,
        target_confirm_hints,
    })
}

/// Outcome of [`collapse_root`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CollapseRootOutcome {
    /// The single-child internal root was retired and its sole `Ready` child
    /// promoted to `TreeManifest.root`.
    Collapsed {
        /// The promoted child Partition Key, now the tree's authoritative root.
        new_root: PartitionKey,
        /// The promoted root's committed Header (`parent_hint == None`).
        new_root_header: PartitionHeader,
        /// The tree's canonical Tree Key, for updating `RootHintCache`.
        tree_key: TreeKey,
    },
    /// The partition is absent, not a root, at level 1, non-`Ready`, or does
    /// not hold strictly one child.
    NotEligible,
}

/// Atomically collapses an internal (`level > 1`) `Ready` root holding a
/// single child `C`: promotes `C` to `TreeManifest.root` with
/// `parent_hint = None` (preserving `C`'s immutable level and contents),
/// updates `MaintenanceHint(C)` against `C`'s exact root eligibility, and
/// retires the old root prefix via transactional `clear_range`.
pub async fn collapse_root<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    root: PartitionKey,
) -> Result<CollapseRootOutcome> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();

    // Coalesce root Header with TreeManifest (zero-Tree-Key) or TreeReverse
    // (keyed) into RTT 1.
    let third_key = root_warm_key(manifest, tree_id)?;
    let _ = txn
        .batch_get_raw(vec![
            keys::header_key(index, tree_id, root).into(),
            third_key,
        ])
        .await?;

    let Some(header) = header_for_update(txn, index, tree_id, root, Fence::Exact).await? else {
        return Ok(CollapseRootOutcome::NotEligible);
    };
    if !header.is_root()
        || header.level() <= 1
        || header.transition() != PartitionTransition::Ready
        || header.entry_count() != 1
    {
        return Ok(CollapseRootOutcome::NotEligible);
    }

    let tree_key = lock_root_tree_manifest(txn, manifest, tree_id, root).await?;

    let child_range = keys::child_entry_range(index, tree_id, root);
    let mut pages = txn
        .batch_scan_raw(
            &[(&child_range, None)],
            ScanLimits {
                item_limit: 2,
                byte_limit: 256 * 1024,
            },
        )
        .await?;
    let Some((items, next_cursor)) = pages.pop() else {
        return Err(Error::new(ErrorKind::Backend));
    };
    if items.len() != 1 || next_cursor.is_some() {
        return Err(Error::corruption());
    }
    let (raw_child_key, raw_child_val) = &items[0];
    let child = parse_raw_child_key(
        child_range.start(),
        manifest.config().dimension(),
        header.level(),
        raw_child_key,
        raw_child_val,
    )?;

    // Protecting the child's exact view serializes with concurrent writes to
    // `child` (which already fence `Header(child)`) and proves exact root
    // actionability so `MaintenanceHint(child)` updates accurately in place.
    let child_header = header_for_update(txn, index, tree_id, child, Fence::Exact)
        .await?
        .ok_or_else(Error::corruption)?;
    if child_header.is_root()
        || child_header.level().checked_add(1) != Some(header.level())
        || child_header.transition() != PartitionTransition::Ready
        || (child_header.level() > 1 && child_header.entry_count() == 0)
    {
        return Err(Error::corruption());
    }

    let new_root_header = child_header
        .with_parent_hint_and_transition(None, PartitionTransition::Ready)
        .map_err(|_| Error::corruption())?;

    let mut mutations = txn.mutations();
    stage_header(&mut mutations, index, tree_id, child, new_root_header)?;
    mutations.put_bytes(
        keys::tree_manifest_key(index, &tree_key),
        TreeManifest::new(tree_id, child).encode(),
    )?;
    if maintenance_hints::is_actionable(manifest.config(), new_root_header) {
        maintenance_hints::stage_put(&mut mutations, index, tree_id, child)?;
    } else {
        maintenance_hints::stage_delete(&mut mutations, index, tree_id, child)?;
    }
    apply_remove_source_prefix(txn, mutations, manifest, tree_id, root, header, false).await?;
    Ok(CollapseRootOutcome::Collapsed {
        new_root: child,
        new_root_header,
        tree_key,
    })
}

/// Returns the RTT-1 prefetch key for a root transition (`TreeManifest` on a
/// zero-Tree-Key index, otherwise `TreeReverse`).
fn root_warm_key(manifest: &IndexManifest, tree_id: TreeId) -> Result<Bytes> {
    let index = manifest.logical_index_id();
    if manifest.is_zero_tree_key() {
        Ok(keys::tree_manifest_key(index, &TreeKey::encode(&[], &[])?).into())
    } else {
        Ok(keys::tree_reverse_key(index, tree_id).into())
    }
}

/// Resolves `tree_id`'s canonical `TreeKey`, update-protects its `TreeManifest`,
/// and verifies that it binds `(tree_id, expected_root)`.
async fn lock_root_tree_manifest<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    expected_root: PartitionKey,
) -> Result<TreeKey> {
    let index = manifest.logical_index_id();
    let tree_key = if manifest.is_zero_tree_key() {
        if tree_id != TreeId::INITIAL {
            return Err(Error::corruption());
        }
        TreeKey::encode(&[], &[])?
    } else {
        tree_manifest::read_tree_key_by_id(txn, manifest, tree_id).await?
    };
    let tree_manifest = txn
        .get_raw_for_update(keys::tree_manifest_key(index, &tree_key))
        .await?
        .map(|bytes| TreeManifest::decode(manifest, &bytes))
        .transpose()?
        .ok_or_else(Error::corruption)?;
    if tree_manifest.tree_id() != tree_id || tree_manifest.root() != expected_root {
        return Err(Error::corruption());
    }
    Ok(tree_key)
}

/// Reads a completing source's view with its exact count protected
/// ([`Fence::Exact`]), probing its Leaf Entry range in the same round trip
/// (and probing its Child Entry range when an internal source reads count zero).
/// Warms `keys` (unprotected) and scans one item of `source`'s entry range
/// (`leaf_entries` when `is_leaf`, otherwise `child_entries`) in one round
/// trip, returning whether an entry is present.
///
/// Retiring a source range-clears its prefix on an exact zero count alone, so
/// every retirement at count zero — split completion and empty-source atomic
/// merge — first probes for a live entry and fails closed with
/// [`ErrorKind::Corruption`] instead of clearing it.
async fn warm_and_probe_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    is_leaf: bool,
    keys: &[Bytes],
) -> Result<bool> {
    let index = manifest.logical_index_id();
    let entries = if is_leaf {
        keys::leaf_entry_range(index, tree_id, source)
    } else {
        keys::child_entry_range(index, tree_id, source)
    };
    let (_, pages) = txn
        .batch_get_and_scan_raw(
            keys.to_vec(),
            &[(&entries, None)],
            ScanLimits {
                item_limit: 1,
                byte_limit: ENTRY_PROBE_BYTES,
            },
        )
        .await?;
    Ok(pages.first().is_some_and(|(items, _)| !items.is_empty()))
}

/// Byte bound for [`warm_and_probe_entries`]'s one-item probe; a page always
/// carries at least its first item.
const ENTRY_PROBE_BYTES: usize = 4 * 1024;

/// Stages removal of one drained non-root source's resolved unique incoming
/// Child Entry `(parent, parent_header, edge)` and decrements the parent's
/// exact count into `mutations`, returning `(parent, parent_before,
/// parent_after)`. Protecting the edge is the caller's responsibility.
fn stage_remove_incoming_edge<T: WriteTxn>(
    txn: &WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    (parent, before, edge): (PartitionKey, PartitionHeader, ChildEntry),
) -> Result<(PartitionKey, PartitionHeader, PartitionHeader)> {
    let digest_removed = child_entry_digest(source, edge.model());
    let after =
        before.apply_internal_membership_commit(0, 1, MultisetDigest::ZERO, digest_removed)?;
    stage_membership_edit(
        txn,
        mutations,
        manifest,
        tree_id,
        parent,
        before,
        after,
        &[],
        Some(source),
        None,
    )?;
    Ok((parent, before, after))
}

/// Applies `mutations` together with transactional range-clear removal of one
/// fully drained non-root source's partition prefix.
async fn apply_remove_source_prefix<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mut mutations: MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    header: PartitionHeader,
    check_budget: bool,
) -> Result<()> {
    let clear_range = stage_source_retirement(&mut mutations, manifest, tree_id, source, header)?;
    if check_budget && !txn.can_apply_with_clear(&mutations, Some(&clear_range)) {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    mutations.clear_range(clear_range)?;
    txn.apply_final(mutations).await?;
    Ok(())
}

/// Stages retirement of one non-root source whose entries are gone or staged
/// for relocation: deletes its `MaintenanceHint` and a leaf's `LeafCounter`
/// (both outside the partition prefix) and returns the partition range the
/// caller must clear after applying `mutations`.
fn stage_source_retirement(
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    header: PartitionHeader,
) -> Result<KeyRange> {
    let index = manifest.logical_index_id();
    maintenance_hints::stage_delete(mutations, index, tree_id, source)?;
    // The leaf's `LeafCounter` lives outside the partition prefix.
    if header.level() == 1 {
        mutations.delete_bytes(keys::leaf_counter_key(index, tree_id, source))?;
    }
    Ok(keys::partition_range(index, tree_id, source))
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use crate::api::{DataType, ErrorKind, FieldSchema, IndexConfig, Metric, TreeId, Value};
    use crate::search::rabitq::{CentroidFormat, LeafCenter, ValidatedRaBitQ};
    use crate::storage::WriteLogicalTxn;
    use crate::storage::backend::{AdmissionBudget, HardLimits};
    use crate::storage::digest::MultisetDigest;
    use crate::storage::keys::{self, TreeKey};
    use crate::storage::test_support::{RecordingWriteTxn, empty_tree_key, id, pk, test_manifest};
    use crate::storage::values::{
        ChildDelta, ChildEntry, IndexLifecycle, IndexManifest, LeafCenterValue, LeafCounter,
        LeafEntry, MAINTENANCE_HINT_VALUE, PartitionCentroid, PartitionHeader, PartitionTransition,
        RecordLocation, StoredHeader, TreeManifest, TreeReverse, child_entry_digest,
    };

    use super::{
        AtomicLeafSplitPlan, AtomicMergeOutcome, AtomicMergePlan, CollapseRootOutcome,
        ExposeOutcome, RawLeafDrainEntry, ReservedSplitKeys, SplitStart, atomic_merge,
        collapse_root, split_or_expose,
    };

    fn merge_moves(
        entries: &[(Bytes, Bytes)],
        targets: &[crate::api::PartitionKey],
    ) -> Vec<RawLeafDrainEntry<'static>> {
        entries
            .iter()
            .zip(targets)
            .map(|((record_id, raw_leaf_entry), &target)| RawLeafDrainEntry {
                record_id: record_id.clone(),
                raw_leaf_entry: raw_leaf_entry.clone(),
                target,
                routing: &[0.5, 0.5],
            })
            .collect()
    }

    /// Seeds an origin `LeafCenter` for each leaf partition of a fixture.
    fn seed_origin_centers(
        raw: &mut RecordingWriteTxn,
        manifest: &IndexManifest,
        tree_id: TreeId,
        partitions: &[crate::api::PartitionKey],
    ) {
        let center =
            crate::search::rabitq::LeafCenter::origin(manifest.config().dimension()).unwrap();
        let encoded = Bytes::from(LeafCenterValue::new(center).encode(manifest).unwrap());
        for &partition in partitions {
            raw.insert(
                Bytes::from(keys::leaf_center_key(
                    manifest.logical_index_id(),
                    tree_id,
                    partition,
                )),
                encoded.clone(),
            );
        }
    }

    #[tokio::test]
    async fn expose_split_with_reserved_keys_skips_tree_manifest_and_is_idempotent() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(1, 4)
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [9; 32]).unwrap();
        let tree_key = empty_tree_key();
        let tree_id = TreeId::INITIAL;
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 32,
            max_mutation_bytes: 16_384,
            mutation_key_overhead_bytes: 0,
        };

        // Seed root Header (count 5 > max 4) and its `TreeManifest` + `TreeReverse` pointing to pk(1).
        let mut raw = RecordingWriteTxn::default();
        raw.insert(
            Bytes::from(keys::tree_manifest_key(id(1), &tree_key)),
            Bytes::from(TreeManifest::new(tree_id, pk(1)).encode()),
        );
        raw.insert(
            Bytes::from(keys::tree_reverse_key(id(1), tree_id)),
            Bytes::from(
                TreeReverse::new(tree_key.clone())
                    .encode(&manifest)
                    .unwrap(),
            ),
        );
        for (key, value) in crate::storage::topology::header_entries(
            id(1),
            tree_id,
            pk(1),
            PartitionHeader::new(1, 5, 1, None, PartitionTransition::Ready).unwrap(),
        ) {
            raw.insert(key, value);
        }

        seed_origin_centers(&mut raw, &manifest, tree_id, &[pk(1)]);
        let left_c = PartitionCentroid::new(&[0.0_f32, 0.0]).unwrap();
        let right_c = PartitionCentroid::new(&[1.0_f32, 1.0]).unwrap();
        let source_c = PartitionCentroid::new(&[0.5_f32, 0.5]).unwrap();
        let left_lc = LeafCenterValue::quantize(&[0.0_f32, 0.0]).unwrap();
        let right_lc = LeafCenterValue::quantize(&[1.0_f32, 1.0]).unwrap();
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);

        // Invalid reserved target sets fail closed with InvalidArgument.
        for bad_targets in [
            ReservedSplitKeys::root(pk(9), pk(2), pk(2)),
            ReservedSplitKeys::root(pk(9), pk(1), pk(2)),
            ReservedSplitKeys::root(pk(9), pk(2), pk(1)),
            ReservedSplitKeys::root(pk(1), pk(2), pk(3)),
            ReservedSplitKeys::root(pk(2), pk(2), pk(3)),
        ] {
            assert_eq!(
                split_or_expose(
                    &mut txn,
                    tree_id,
                    pk(1),
                    bad_targets,
                    [&left_c, &right_c],
                    Some(&source_c),
                    Some([&left_lc, &right_lc]),
                    None,
                    &[],
                )
                .await
                .unwrap_err()
                .kind(),
                ErrorKind::InvalidArgument
            );
        }

        // A non-root reservation observing a concurrently promoted root reports
        // `NeedsRootReservation` so the split driver can reserve a `new_root`
        // key instead of failing with a non-retryable `InvalidArgument`.
        assert_eq!(
            split_or_expose(
                &mut txn,
                tree_id,
                pk(1),
                ReservedSplitKeys::non_root(pk(2), pk(3)),
                [&left_c, &right_c],
                None,
                Some([&left_lc, &right_lc]),
                None,
                &[],
            )
            .await
            .unwrap(),
            SplitStart::Exposure(ExposeOutcome::NeedsRootReservation)
        );

        // First call installs `new_root` (pk 9, level 2, Ready, 3 children),
        // updates `TreeManifest.root = pk(9)`, transitions `pk(1)` to non-root
        // `DrainingSplit { left: 10, right: 11 }`, and writes no separate centroid key.
        let exposed = split_or_expose(
            &mut txn,
            tree_id,
            pk(1),
            ReservedSplitKeys::root(pk(9), pk(10), pk(11)),
            [&left_c, &right_c],
            Some(&source_c),
            Some([&left_lc, &right_lc]),
            None,
            &[],
        )
        .await
        .unwrap();
        let SplitStart::Exposure(ExposeOutcome::Exposed {
            left,
            right,
            new_root: Some((new_root_pk, new_root_header, new_root_tree_key)),
            updated_parent: None,
        }) = exposed
        else {
            panic!("expected exposed root split, got {exposed:?}");
        };
        assert_eq!((new_root_pk, left, right), (pk(9), pk(10), pk(11)));
        assert_eq!(new_root_tree_key, tree_key);
        assert_eq!(new_root_header.level(), 2);
        assert_eq!(new_root_header.entry_count(), 3);
        assert!(new_root_header.is_root());

        let tree_manifest_raw = Bytes::from(keys::tree_manifest_key(id(1), &tree_key));
        let hint_raw = Bytes::from(keys::maintenance_hint_key(id(1), tree_id, pk(1)));
        let raw_after = txn.into_raw();
        assert!(raw_after.protected.contains(&tree_manifest_raw));
        assert!(raw_after.written.contains(&tree_manifest_raw));
        assert!(raw_after.written.contains(&hint_raw));
        // 2 targets * (Header + LeafCounter + LeafCenter) + new_root Header +
        // 3 ChildEntries + TreeManifest + old_root Header + old_root hint = 13 writes.
        assert_eq!(raw_after.written.len(), 13);

        // Re-driving with different reserved keys observes AlreadyExposed
        // with the originally persisted targets.
        let mut redrive = WriteLogicalTxn::for_index(raw_after, &manifest, limits, budget);
        assert_eq!(
            split_or_expose(
                &mut redrive,
                tree_id,
                pk(1),
                ReservedSplitKeys::root(pk(19), pk(20), pk(21)),
                [&left_c, &right_c],
                Some(&source_c),
                Some([&left_lc, &right_lc]),
                None,
                &[],
            )
            .await
            .unwrap(),
            SplitStart::Exposure(ExposeOutcome::AlreadyExposed {
                left: pk(10),
                right: pk(11),
            })
        );
        assert_eq!(redrive.size().mutations(), 0);
        // Absent source reports SourceAdvanced.
        assert_eq!(
            split_or_expose(
                &mut redrive,
                tree_id,
                pk(99),
                ReservedSplitKeys::non_root(pk(20), pk(21)),
                [&left_c, &right_c],
                None,
                Some([&left_lc, &right_lc]),
                None,
                &[],
            )
            .await
            .unwrap(),
            SplitStart::Exposure(ExposeOutcome::SourceAdvanced)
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
        let tree_id = TreeId::INITIAL;
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 64,
            max_mutation_bytes: 32_768,
            mutation_key_overhead_bytes: 0,
        };
        let left_c = PartitionCentroid::new(&[0.0_f32, 0.0]).unwrap();
        let right_c = PartitionCentroid::new(&[10.0_f32, 10.0]).unwrap();
        let left_lc = LeafCenterValue::quantize(&[0.0_f32, 0.0]).unwrap();
        let right_lc = LeafCenterValue::quantize(&[10.0_f32, 10.0]).unwrap();
        let source_edge =
            ChildEntry::from_centroid(PartitionCentroid::new(&[5.0_f32, 5.0]).unwrap());
        let peer_edge =
            ChildEntry::from_centroid(PartitionCentroid::new(&[-10.0_f32, -10.0]).unwrap());

        let mut entries = Vec::new();
        for i in 0_i64..5 {
            let rec_id = Bytes::from(format!("r{i}"));
            let field = vec![Value::I64(i * 10)];
            let code = ValidatedRaBitQ::encode_origin(&[i as f32, 0.5_f32])
                .unwrap()
                .into_bytes();
            let entry = LeafEntry::new(field, code);
            let raw_entry = Bytes::from(entry.encode(&manifest).unwrap());
            entries.push((rec_id, raw_entry));
        }
        let assign_left = [true, true, true, false, false];

        {
            let build_raw = || {
                let mut raw = RecordingWriteTxn::default();
                let parent_digest = (child_entry_digest(pk(2), source_edge.model())
                    + child_entry_digest(pk(3), peer_edge.model()))
                .to_be_bytes();
                let parent_before = PartitionHeader::new_internal(
                    2,
                    2,
                    4,
                    None,
                    PartitionTransition::Ready,
                    parent_digest,
                )
                .unwrap();
                for (key, value) in
                    crate::storage::topology::header_entries(id(1), tree_id, pk(1), parent_before)
                {
                    raw.insert(key, value);
                }
                raw.insert(
                    Bytes::from(keys::child_entry_key(id(1), tree_id, pk(1), pk(2))),
                    Bytes::from(source_edge.encode(&manifest).unwrap()),
                );
                raw.insert(
                    Bytes::from(keys::child_entry_key(id(1), tree_id, pk(1), pk(3))),
                    Bytes::from(peer_edge.encode(&manifest).unwrap()),
                );
                for (key, value) in crate::storage::topology::header_entries(
                    id(1),
                    tree_id,
                    pk(2),
                    PartitionHeader::new(1, 5, 7, Some(pk(1)), PartitionTransition::Ready).unwrap(),
                ) {
                    raw.insert(key, value);
                }
                seed_origin_centers(&mut raw, &manifest, tree_id, &[pk(2)]);
                raw.insert(
                    Bytes::from(keys::maintenance_hint_key(id(1), tree_id, pk(2))),
                    Bytes::from_static(MAINTENANCE_HINT_VALUE),
                );
                for (rec_id, raw_entry) in &entries {
                    raw.insert(
                        Bytes::from(keys::leaf_entry_key(id(1), tree_id, pk(2), rec_id).unwrap()),
                        raw_entry.clone(),
                    );
                    raw.insert(
                        Bytes::from(keys::location_key(id(1), rec_id).unwrap()),
                        Bytes::from(RecordLocation::new(tree_id, pk(2)).encode()),
                    );
                }
                raw
            };

            let routings = vec![0.5_f32; entries.len() * 2];
            let plan = AtomicLeafSplitPlan {
                snapshot_epoch: 7,
                entries: &entries,
                assign_left: &assign_left,
                routings: &routings,
            };
            let mut txn = WriteLogicalTxn::for_index(build_raw(), &manifest, limits, budget);
            let outcome = split_or_expose(
                &mut txn,
                tree_id,
                pk(2),
                ReservedSplitKeys::non_root(pk(10), pk(11)),
                [&left_c, &right_c],
                None,
                Some([&left_lc, &right_lc]),
                Some(&plan),
                &[],
            )
            .await
            .unwrap();
            let SplitStart::CompletedAtomic {
                left,
                right,
                new_root,
                targets,
                updated_parent: Some(updated_parent),
            } = outcome
            else {
                panic!("expected atomic completion, got {outcome:?}");
            };
            assert_eq!(
                (left, right, new_root, updated_parent.0),
                (pk(10), pk(11), None, pk(1))
            );
            assert_eq!(targets[0].entry_count(), 3);
            assert_eq!(targets[0].cache_epoch(), 1);
            assert_eq!(targets[0].parent_hint(), Some(pk(1)));
            assert_eq!(targets[1].entry_count(), 2);
            assert_eq!(targets[1].cache_epoch(), 1);
            assert_eq!(targets[1].parent_hint(), Some(pk(1)));
            assert_eq!(updated_parent.2.entry_count(), 3);
            assert_eq!(updated_parent.2.cache_epoch(), 5);

            let exact_with_inline = txn.size().bytes;
            let after = txn.into_raw();
            // Strictly 4 topology conflict keys (Manifest is the 5th in
            // open_validated_write): the source's structure, the parent edge,
            // and the source counter fencing its exact membership.
            assert_eq!(
                after.protected,
                vec![
                    Bytes::from(keys::header_key(id(1), tree_id, pk(2))),
                    Bytes::from(keys::header_key(id(1), tree_id, pk(1))),
                    Bytes::from(keys::child_entry_key(id(1), tree_id, pk(1), pk(2))),
                    Bytes::from(keys::leaf_counter_key(id(1), tree_id, pk(2))),
                ]
            );
            assert_eq!(after.cleared.len(), 1);
            // Source prefix and MaintenanceHint(source) are completely gone.
            let source_prefix = keys::partition_range(id(1), tree_id, pk(2));
            assert!(after.read.data.keys().all(
                |k| k.as_slice() < source_prefix.start() || k.as_slice() >= source_prefix.end()
            ));
            assert!(!after.contains(&(keys::maintenance_hint_key(id(1), tree_id, pk(2)))));
            // Single +2/-1 ChildDelta persisted at parent epoch 5.
            let delta_key = keys::child_delta_key(id(1), tree_id, pk(1), 5);
            let delta_raw = after.value(&delta_key).expect("child delta");
            let delta = ChildDelta::decode(&manifest, &delta_raw).unwrap();
            assert!(
                delta.is_inline(),
                "leaf split +2/-1 ChildDelta must inline added ChildEntry projections"
            );
            assert_eq!(delta.added(), &[pk(10), pk(11)]);
            assert_eq!(delta.removed(), &[pk(2)]);
            assert_eq!(
                delta.added_centroids().expect("inline centroids"),
                &[left_c.clone(), right_c.clone()]
            );

            // Under a tight transaction byte budget that still fits a key-only
            // ChildDelta (34 B) but not the inline delta, the atomic leaf split
            // must fall back to key-only rather than failing with LimitExceeded.
            {
                let inline_len =
                    ChildDelta::inline_encoded_len(2, 1, 2, CentroidFormat::I8).unwrap();
                let key_only_len = crate::storage::values::EMPTY_CHILD_DELTA_ENCODED_LEN
                    + 3 * crate::storage::values::CHILD_DELTA_CHILD_ENCODED_LEN;
                let tight_budget = AdmissionBudget {
                    max_mutations: budget.max_mutations,
                    max_mutation_bytes: exact_with_inline - (inline_len - key_only_len),
                    mutation_key_overhead_bytes: 0,
                };
                let mut tight_txn =
                    WriteLogicalTxn::for_index(build_raw(), &manifest, limits, tight_budget);
                let tight_outcome = split_or_expose(
                    &mut tight_txn,
                    tree_id,
                    pk(2),
                    ReservedSplitKeys::non_root(pk(10), pk(11)),
                    [&left_c, &right_c],
                    None,
                    Some([&left_lc, &right_lc]),
                    Some(&plan),
                    &[],
                )
                .await
                .unwrap();
                assert!(matches!(tight_outcome, SplitStart::CompletedAtomic { .. }));
                let tight_after = tight_txn.into_raw();
                let tight_delta_raw = tight_after.value(&delta_key).expect("tight child delta");
                let tight_delta = ChildDelta::decode(&manifest, &tight_delta_raw).unwrap();
                assert!(
                    !tight_delta.is_inline(),
                    "tight transaction byte budget must fall back to key-only ChildDelta"
                );
                assert_eq!(tight_delta.added(), &[pk(10), pk(11)]);
                assert_eq!(tight_delta.removed(), &[pk(2)]);
            }
        }
    }

    fn seed_two_leaf_merge_fixture(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        tree_id: TreeId,
        source_entries: &[(Bytes, Bytes)],
        source_epoch: u64,
        peer_count: u32,
        peer_transition: PartitionTransition,
    ) -> (RecordingWriteTxn, PartitionHeader, MultisetDigest) {
        let source_edge =
            ChildEntry::from_centroid(PartitionCentroid::new(&[0.0_f32, 0.0]).unwrap());
        let peer_edge =
            ChildEntry::from_centroid(PartitionCentroid::new(&[10.0_f32, 10.0]).unwrap());
        let source_digest = child_entry_digest(pk(2), source_edge.model());
        let peer_digest = child_entry_digest(pk(3), peer_edge.model());
        let parent_before = PartitionHeader::new_internal(
            2,
            2,
            4,
            None,
            PartitionTransition::Ready,
            (source_digest + peer_digest).to_be_bytes(),
        )
        .unwrap();

        let mut raw = RecordingWriteTxn::default();
        raw.insert(
            Bytes::from(keys::tree_manifest_key(id(1), tree_key)),
            Bytes::from(TreeManifest::new(tree_id, pk(1)).encode()),
        );
        raw.insert(
            Bytes::from(keys::tree_reverse_key(id(1), tree_id)),
            Bytes::from(TreeReverse::new(tree_key.clone()).encode(manifest).unwrap()),
        );
        for (key, value) in
            crate::storage::topology::header_entries(id(1), tree_id, pk(1), parent_before)
        {
            raw.insert(key, value);
        }
        raw.insert(
            Bytes::from(keys::child_entry_key(id(1), tree_id, pk(1), pk(2))),
            Bytes::from(source_edge.encode(manifest).unwrap()),
        );
        raw.insert(
            Bytes::from(keys::child_entry_key(id(1), tree_id, pk(1), pk(3))),
            Bytes::from(peer_edge.encode(manifest).unwrap()),
        );
        for (key, value) in crate::storage::topology::header_entries(
            id(1),
            tree_id,
            pk(2),
            PartitionHeader::new(
                1,
                u32::try_from(source_entries.len()).unwrap(),
                source_epoch,
                Some(pk(1)),
                PartitionTransition::Ready,
            )
            .unwrap(),
        ) {
            raw.insert(key, value);
        }
        for (key, value) in crate::storage::topology::header_entries(
            id(1),
            tree_id,
            pk(3),
            PartitionHeader::new(1, peer_count, 2, Some(pk(1)), peer_transition).unwrap(),
        ) {
            raw.insert(key, value);
        }
        seed_origin_centers(&mut raw, manifest, tree_id, &[pk(2), pk(3)]);
        raw.insert(
            Bytes::from(keys::maintenance_hint_key(id(1), tree_id, pk(2))),
            Bytes::from_static(MAINTENANCE_HINT_VALUE),
        );
        for (rec_id, raw_entry) in source_entries {
            raw.insert(
                Bytes::from(keys::leaf_entry_key(id(1), tree_id, pk(2), rec_id).unwrap()),
                raw_entry.clone(),
            );
            raw.insert(
                Bytes::from(keys::location_key(id(1), rec_id).unwrap()),
                Bytes::from(RecordLocation::new(tree_id, pk(2)).encode()),
            );
        }
        (raw, parent_before, peer_digest)
    }

    #[tokio::test]
    async fn atomic_leaf_merge_empty_and_non_empty_support_clear_and_point_deletes() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tag", DataType::I64).unwrap()])
            .unwrap()
            .with_leaf_partition_entries(3, 6)
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [5; 32]).unwrap();
        let tree_key = empty_tree_key();
        let tree_id = TreeId::INITIAL;
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 64,
            max_mutation_bytes: 32_768,
            mutation_key_overhead_bytes: 0,
        };

        let mut entries = Vec::new();
        for i in 0_i64..2 {
            let rec_id = Bytes::from(format!("r{i}"));
            let field = vec![Value::I64(i * 10)];
            let code = ValidatedRaBitQ::encode_origin(&[i as f32, 0.5_f32])
                .unwrap()
                .into_bytes();
            let entry = LeafEntry::new(field, code);
            let raw_entry = Bytes::from(entry.encode(&manifest).unwrap());
            entries.push((rec_id, raw_entry));
        }

        {
            // Case A: Non-empty leaf (2 entries) merges into peer pk(3) (count 5 -> 7 > max 6),
            // emitting target_followups=[pk(3)], single ChildDelta(-pk(2)), and retiring pk(2).
            let (raw, _parent_before, peer_digest) = seed_two_leaf_merge_fixture(
                &manifest,
                &tree_key,
                tree_id,
                &entries,
                7,
                5,
                PartitionTransition::Ready,
            );
            let targets = [pk(3), pk(3)];
            let moves = merge_moves(&entries, &targets);
            let plan = AtomicMergePlan::Leaf {
                snapshot_epoch: 7,
                moves: &moves,
            };
            let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
            let outcome = atomic_merge(&mut txn, tree_id, pk(2), plan, &[])
                .await
                .unwrap();
            let AtomicMergeOutcome::Completed {
                updated_parent: (parent, after_parent),
                target_followups,
                target_confirm_hints,
            } = outcome
            else {
                panic!("expected Completed, got {outcome:?}");
            };
            assert_eq!(parent, pk(1));
            assert_eq!(after_parent.entry_count(), 1);
            assert_eq!(after_parent.cache_epoch(), 5);
            assert_eq!(after_parent.child_digest(), peer_digest.to_be_bytes());
            assert_eq!(target_followups, vec![pk(3)]);
            assert!(target_confirm_hints.is_empty());

            let after = txn.into_raw();
            assert_eq!(after.cleared.len(), 1);
            let source_prefix = keys::partition_range(id(1), tree_id, pk(2));
            assert!(after.read.data.keys().all(
                |k| k.as_slice() < source_prefix.start() || k.as_slice() >= source_prefix.end()
            ));
            assert!(!after.contains(&(keys::maintenance_hint_key(id(1), tree_id, pk(2)))));
            // Peer pk(3) crossed max_leaf=4 so it now has a MaintenanceHint and count=5.
            assert!(after.contains(&(keys::maintenance_hint_key(id(1), tree_id, pk(3)))));
            let peer_counter = LeafCounter::decode(
                after
                    .value(&(keys::leaf_counter_key(id(1), tree_id, pk(3))))
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(peer_counter.entry_count(), 7);
            assert_eq!(peer_counter.cache_epoch(), 4);
            // Both records moved to pk(3), re-encoded against its center, with
            // updated RecordLocations.
            let reencoded = crate::search::rabitq::ValidatedRaBitQ::encode(
                &[0.5, 0.5],
                &crate::search::rabitq::LeafCenter::origin(2).unwrap(),
            )
            .unwrap();
            for (rec_id, raw_entry) in &entries {
                let moved = after
                    .value(&(keys::leaf_entry_key(id(1), tree_id, pk(3), rec_id).unwrap()))
                    .unwrap();
                let code_len = reencoded.as_bytes().len();
                assert_eq!(
                    moved[..moved.len() - code_len],
                    raw_entry[..raw_entry.len() - code_len]
                );
                assert_eq!(
                    &moved[moved.len() - code_len..],
                    reencoded.as_bytes().as_ref()
                );
                let loc = RecordLocation::decode(
                    &manifest,
                    after
                        .value(&(keys::location_key(id(1), rec_id).unwrap()))
                        .unwrap(),
                )
                .unwrap();
                assert_eq!(loc.tree_id(), tree_id);
                assert_eq!(loc.leaf(), pk(3));
            }
            // Single -pk(2) ChildDelta persisted at parent epoch 5.
            let delta = ChildDelta::decode(
                &manifest,
                after
                    .value(&keys::child_delta_key(id(1), tree_id, pk(1), 5))
                    .unwrap(),
            )
            .unwrap();
            assert!(!delta.is_inline());
            assert!(delta.added().is_empty());
            assert_eq!(delta.removed(), &[pk(2)]);

            // Case B: Empty leaf (0 entries) retires atomically while locking witness pk(3).
            let (raw_empty, _, _) = seed_two_leaf_merge_fixture(
                &manifest,
                &tree_key,
                tree_id,
                &[],
                9,
                3,
                PartitionTransition::Ready,
            );
            let empty_plan = AtomicMergePlan::Leaf {
                snapshot_epoch: 9,
                moves: &[],
            };
            let mut txn_empty = WriteLogicalTxn::for_index(raw_empty, &manifest, limits, budget);
            let outcome_empty = atomic_merge(&mut txn_empty, tree_id, pk(2), empty_plan, &[])
                .await
                .unwrap();
            let AtomicMergeOutcome::Completed {
                updated_parent: (parent, after_parent),
                target_followups,
                target_confirm_hints,
            } = outcome_empty
            else {
                panic!("expected empty Completed, got {outcome_empty:?}");
            };
            assert_eq!(parent, pk(1));
            assert_eq!(after_parent.entry_count(), 1);
            assert!(target_followups.is_empty());
            assert!(target_confirm_hints.is_empty());
            let after_empty = txn_empty.into_raw();
            assert!(
                after_empty
                    .protected
                    .contains(&Bytes::from(keys::header_key(id(1), tree_id, pk(3))))
            );
            assert!(after_empty.read.data.keys().all(
                |k| k.as_slice() < source_prefix.start() || k.as_slice() >= source_prefix.end()
            ));
        }
    }

    #[tokio::test]
    async fn atomic_merge_reports_epoch_target_no_ready_and_budget_outcomes() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(3, 6)
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [5; 32]).unwrap();
        let tree_key = empty_tree_key();
        let tree_id = TreeId::INITIAL;
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 64,
            max_mutation_bytes: 32_768,
            mutation_key_overhead_bytes: 0,
        };
        let code = ValidatedRaBitQ::encode_origin(&[0.0_f32, 0.5])
            .unwrap()
            .into_bytes();
        let raw_entry = Bytes::from(LeafEntry::new(vec![], code).encode(&manifest).unwrap());
        let entries = [(Bytes::from_static(b"r0"), raw_entry)];
        let targets = [pk(3)];
        let moves = merge_moves(&entries, &targets);
        let plan = AtomicMergePlan::Leaf {
            snapshot_epoch: 7,
            moves: &moves,
        };

        // 1. Stale cache_epoch -> EpochChanged.
        let (raw, _, _) = seed_two_leaf_merge_fixture(
            &manifest,
            &tree_key,
            tree_id,
            &entries,
            8,
            3,
            PartitionTransition::Ready,
        );
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
        assert_eq!(
            atomic_merge(&mut txn, tree_id, pk(2), plan, &[])
                .await
                .unwrap(),
            AtomicMergeOutcome::EpochChanged
        );

        // 2. Planned target left Ready (DrainingSplit) -> TargetChanged.
        let (raw, _, _) = seed_two_leaf_merge_fixture(
            &manifest,
            &tree_key,
            tree_id,
            &entries,
            7,
            3,
            PartitionTransition::DrainingSplit {
                left: pk(4),
                right: pk(5),
            },
        );
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
        assert_eq!(
            atomic_merge(&mut txn, tree_id, pk(2), plan, &[])
                .await
                .unwrap(),
            AtomicMergeOutcome::TargetChanged
        );

        // 3. Empty leaf with no Ready peer -> NoReadyTarget.
        let (raw, _, _) = seed_two_leaf_merge_fixture(
            &manifest,
            &tree_key,
            tree_id,
            &[],
            7,
            3,
            PartitionTransition::DrainingSplit {
                left: pk(4),
                right: pk(5),
            },
        );
        let empty_plan = AtomicMergePlan::Leaf {
            snapshot_epoch: 7,
            moves: &[],
        };
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
        assert_eq!(
            atomic_merge(&mut txn, tree_id, pk(2), empty_plan, &[])
                .await
                .unwrap(),
            AtomicMergeOutcome::NoReadyTarget
        );

        // 4. Tight AdmissionBudget -> fails closed with LimitExceeded.
        let tight_budget = AdmissionBudget {
            max_mutations: 2,
            max_mutation_bytes: 32_768,
            mutation_key_overhead_bytes: 0,
        };
        let (raw, _, _) = seed_two_leaf_merge_fixture(
            &manifest,
            &tree_key,
            tree_id,
            &entries,
            7,
            3,
            PartitionTransition::Ready,
        );
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, tight_budget);
        assert_eq!(
            atomic_merge(&mut txn, tree_id, pk(2), plan, &[])
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
    }

    #[tokio::test]
    async fn atomic_internal_merge_and_collapse_root_commit_atomically() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(2, 4)
            .unwrap()
            .with_internal_partition_entries(2, 4)
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [9; 32]).unwrap();
        let (tree_key, tree_id) = (empty_tree_key(), TreeId::INITIAL);
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 64,
            max_mutation_bytes: 32_768,
            mutation_key_overhead_bytes: 0,
        };
        let header = |lvl, cnt, ep, parent, digest: MultisetDigest| {
            Bytes::from(
                StoredHeader::from(
                    PartitionHeader::new_internal(
                        lvl,
                        cnt,
                        ep,
                        parent,
                        PartitionTransition::Ready,
                        digest.to_be_bytes(),
                    )
                    .unwrap(),
                )
                .encode()
                .unwrap(),
            )
        };

        let c0 = PartitionCentroid::new(&[0.0, 0.0]).unwrap();
        let c1 = PartitionCentroid::new(&[1.0, 0.0]).unwrap();
        let (d2, d3) = (
            child_entry_digest(pk(4), &c0),
            child_entry_digest(pk(5), &c1),
        );
        let d_root = child_entry_digest(pk(2), &c0) + child_entry_digest(pk(3), &c1);
        let mut raw = RecordingWriteTxn::default();
        raw.insert(
            Bytes::from(keys::tree_manifest_key(id(1), &tree_key)),
            Bytes::from(TreeManifest::new(tree_id, pk(1)).encode()),
        );
        for (p, lvl, cnt, ep, parent, d) in [
            (pk(1), 3, 2, 1, None, d_root),
            (pk(2), 2, 1, 3, Some(pk(1)), d2),
            (pk(3), 2, 1, 2, Some(pk(1)), d3),
        ] {
            raw.insert(
                Bytes::from(keys::header_key(id(1), tree_id, p)),
                header(lvl, cnt, ep, parent, d),
            );
        }
        for (p, child, c) in [
            (pk(1), pk(2), c0.clone()),
            (pk(1), pk(3), c1.clone()),
            (pk(2), pk(4), c0.clone()),
            (pk(3), pk(5), c1),
        ] {
            raw.insert(
                Bytes::from(keys::child_entry_key(id(1), tree_id, p, child)),
                Bytes::from(ChildEntry::from_centroid(c).encode(&manifest).unwrap()),
            );
        }
        for p in [pk(2), pk(3)] {
            raw.insert(
                Bytes::from(keys::maintenance_hint_key(id(1), tree_id, p)),
                Bytes::from_static(MAINTENANCE_HINT_VALUE),
            );
        }

        // Atomic internal merge: pk(2) -> pk(3), root pk(1) drops to 1 child + hint.
        let moves = [(pk(4), ChildEntry::from_centroid(c0), pk(3))];
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
        let AtomicMergeOutcome::Completed {
            updated_parent: (parent, after_root),
            target_followups,
            target_confirm_hints,
        } = atomic_merge(
            &mut txn,
            tree_id,
            pk(2),
            AtomicMergePlan::Internal {
                snapshot_epoch: 3,
                moves: &moves,
            },
            &[],
        )
        .await
        .unwrap()
        else {
            panic!("expected Completed");
        };
        assert_eq!((parent, after_root.entry_count()), (pk(1), 1));
        assert!(target_followups.is_empty());
        assert!(target_confirm_hints.is_empty());
        let after_merge = txn.into_raw();
        assert!(after_merge.contains(&keys::child_entry_key(id(1), tree_id, pk(3), pk(4))));
        assert!(after_merge.contains(&keys::maintenance_hint_key(id(1), tree_id, pk(1))));
        assert!(!after_merge.contains(&keys::maintenance_hint_key(id(1), tree_id, pk(2))));
        assert!(!after_merge.contains(&keys::maintenance_hint_key(id(1), tree_id, pk(3))));

        // Single-child root collapse: pk(1) retires and pk(3) becomes TreeManifest.root.
        let mut txn = WriteLogicalTxn::for_index(after_merge, &manifest, limits, budget);
        let CollapseRootOutcome::Collapsed {
            new_root,
            new_root_header,
            tree_key: collapsed_tk,
        } = collapse_root(&mut txn, tree_id, pk(1)).await.unwrap()
        else {
            panic!("expected Collapsed");
        };
        assert_eq!((new_root, collapsed_tk), (pk(3), tree_key.clone()));
        assert!(new_root_header.is_root() && new_root_header.entry_count() == 2);
        assert_eq!(new_root_header.child_digest(), (d2 + d3).to_be_bytes());
        let after_collapse = txn.into_raw();
        assert!(!after_collapse.contains(&keys::header_key(id(1), tree_id, pk(1))));
        assert!(!after_collapse.contains(&keys::maintenance_hint_key(id(1), tree_id, pk(1))));
        assert!(!after_collapse.contains(&keys::maintenance_hint_key(id(1), tree_id, pk(3))));
    }

    #[tokio::test]
    async fn atomic_leaf_split_rejects_duplicate_record_ids() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(1, 2)
            .unwrap();
        let manifest = test_manifest(1, config, [7; 32]);
        let tree_id = TreeId::INITIAL;
        let tree_key = empty_tree_key();
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 65_536,
        };
        let budget = AdmissionBudget {
            max_mutations: 64,
            max_mutation_bytes: 256 * 1024,
            mutation_key_overhead_bytes: 0,
        };
        let mut raw = RecordingWriteTxn::default();
        raw.insert(
            Bytes::from(keys::tree_manifest_key(id(1), &tree_key)),
            Bytes::from(TreeManifest::new(tree_id, pk(1)).encode()),
        );
        let (stored, counter) = PartitionHeader::new(1, 3, 1, None, PartitionTransition::Ready)
            .unwrap()
            .into_stored();
        raw.insert(
            Bytes::from(keys::header_key(id(1), tree_id, pk(1))),
            Bytes::from(stored.encode().unwrap()),
        );
        raw.insert(
            Bytes::from(keys::leaf_counter_key(id(1), tree_id, pk(1))),
            Bytes::from(counter.unwrap().encode()),
        );
        let source_center = LeafCenter::quantize(&[0.5, 0.5]).unwrap();
        let raw_entry = Bytes::from(
            LeafEntry::new(
                Vec::new(),
                ValidatedRaBitQ::encode(&[0.0, 0.0], &source_center)
                    .unwrap()
                    .as_bytes()
                    .clone(),
            )
            .encode(&manifest)
            .unwrap(),
        );
        let dup_id = Bytes::from_static(b"dup");
        let entries = vec![
            (dup_id.clone(), raw_entry.clone()),
            (dup_id, raw_entry.clone()),
            (Bytes::from_static(b"other"), raw_entry),
        ];
        let plan = AtomicLeafSplitPlan {
            snapshot_epoch: 1,
            entries: &entries,
            assign_left: &[true, true, false],
            routings: &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        };
        let left_c = PartitionCentroid::new(&[0.0_f32, 0.0]).unwrap();
        let right_c = PartitionCentroid::new(&[1.0_f32, 1.0]).unwrap();
        let source_c = PartitionCentroid::new(&[0.5_f32, 0.5]).unwrap();
        let left_lc = LeafCenterValue::quantize(&[0.0_f32, 0.0]).unwrap();
        let right_lc = LeafCenterValue::quantize(&[1.0_f32, 1.0]).unwrap();
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
        assert_eq!(
            split_or_expose(
                &mut txn,
                tree_id,
                pk(1),
                ReservedSplitKeys::root(pk(9), pk(10), pk(11)),
                [&left_c, &right_c],
                Some(&source_c),
                Some([&left_lc, &right_lc]),
                Some(&plan),
                &[],
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
    }

    #[tokio::test]
    async fn collapse_root_rejects_extra_oversized_child_page() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(1, 2)
            .unwrap()
            .with_internal_partition_entries(2, 4)
            .unwrap();
        let manifest = test_manifest(1, config, [7; 32]);
        let tree_id = TreeId::INITIAL;
        let tree_key = empty_tree_key();
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 512 * 1024,
        };
        let budget = AdmissionBudget {
            max_mutations: 64,
            max_mutation_bytes: 512 * 1024,
            mutation_key_overhead_bytes: 0,
        };
        let c0 = PartitionCentroid::new(&[0.0, 0.0]).unwrap();
        let d0 = child_entry_digest(pk(2), &c0);
        let mut raw = RecordingWriteTxn::default();
        raw.insert(
            Bytes::from(keys::tree_manifest_key(id(1), &tree_key)),
            Bytes::from(TreeManifest::new(tree_id, pk(1)).encode()),
        );
        raw.insert(
            Bytes::from(keys::header_key(id(1), tree_id, pk(1))),
            Bytes::from(
                StoredHeader::from(
                    PartitionHeader::new_internal(
                        2,
                        1,
                        1,
                        None,
                        PartitionTransition::Ready,
                        d0.to_be_bytes(),
                    )
                    .unwrap(),
                )
                .encode()
                .unwrap(),
            ),
        );
        raw.insert(
            Bytes::from(keys::child_entry_key(id(1), tree_id, pk(1), pk(2))),
            Bytes::from(ChildEntry::from_centroid(c0).encode(&manifest).unwrap()),
        );
        // A second corrupt key > 256 KiB forces `ScanPageBuilder` to return
        // `items.len() == 1` with `next_cursor = Some(...)`.
        raw.insert(
            Bytes::from(keys::child_entry_key(id(1), tree_id, pk(1), pk(3))),
            Bytes::from(vec![0xff_u8; 300 * 1024]),
        );
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
        assert_eq!(
            collapse_root(&mut txn, tree_id, pk(1))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
