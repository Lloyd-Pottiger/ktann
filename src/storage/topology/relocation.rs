//! Atomic Leaf Entry and Child Entry moves over already-locked headers.
//! Membership, Record Locations, counts, and epochs move together without
//! re-reading or re-decoding partition headers inside relocation.
//! Leaf counts and epochs move through commutative `LeafCounter` adds, so a
//! drain batch never conflicts with concurrent foreground writes to the same
//! leaves; it fences only their structure and the exact entries it moves.

use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::search::rabitq::{self, CentroidFormat, LeafCenter, ValidatedRaBitQ};
use crate::storage::backend::WriteTxn;
use crate::storage::digest::MultisetDigest;
use crate::storage::keys;
use crate::storage::maintenance_hints;
#[cfg(any(test, feature = "test-support"))]
use crate::storage::values::VectorRecord;
use crate::storage::values::{
    ChildDelta, ChildEntry, IndexManifest, LeafCenterValue, LeafCounterDelta, LeafEntry,
    PartitionHeader, PartitionState, PartitionTransition, RecordLocation, child_entry_digest,
};
use crate::storage::{LogicalReader, MutationBuilder, WriteLogicalTxn};

use super::{
    Fence, header_for_update, read_headers, stage_child_delta, stage_header, stage_leaf_delta,
    stage_marked_leaf_delta,
};

/// The structure-protected source and validated `[left, right]` targets of one
/// split drain batch, passed to relocation so it re-reads and re-validates no
/// `Header`.
///
/// Constructed only by [`lock_split_targets`], which protects both targets'
/// structural `Header`s and validates them against the locked `DrainingSplit`
/// source; relocation trusts the pairing.
#[derive(Clone, Copy, Debug)]
pub struct LockedSplitTargets {
    source: PartitionKey,
    source_header: PartitionHeader,
    targets: [(PartitionKey, PartitionHeader); 2],
}

impl LockedSplitTargets {
    /// Returns one locked target's snapshot view.
    #[must_use]
    pub fn header(&self, target: PartitionKey) -> Option<PartitionHeader> {
        self.targets
            .iter()
            .find_map(|&(key, header)| (key == target).then_some(header))
    }
}

/// Validated `Ready` target views for one single-transaction atomic merge,
/// private to `storage::topology`.
#[derive(Clone, Debug)]
pub(super) struct ReadyMergeTargets {
    source: PartitionKey,
    source_header: PartitionHeader,
    targets: BTreeMap<PartitionKey, PartitionHeader>,
}

impl ReadyMergeTargets {
    /// Returns one target's snapshot view.
    #[must_use]
    fn header(&self, target: PartitionKey) -> Option<PartitionHeader> {
        self.targets.get(&target).copied()
    }

    /// The encoded structural `Header` keys that fence relocation into these targets.
    pub(super) fn header_keys(
        &self,
        index: LogicalIndexId,
        tree_id: TreeId,
    ) -> impl Iterator<Item = Bytes> + '_ {
        self.targets
            .keys()
            .map(move |&partition| Bytes::from(keys::header_key(index, tree_id, partition)))
    }
}

/// Internal view unifying fixed split-drain targets and dynamic atomic-merge
/// targets for the shared move-staging helpers.
#[derive(Clone, Copy)]
enum MoveTargets<'a> {
    Split(&'a LockedSplitTargets),
    Merge(&'a ReadyMergeTargets),
}

impl MoveTargets<'_> {
    const fn source(self) -> PartitionKey {
        match self {
            Self::Split(targets) => targets.source,
            Self::Merge(targets) => targets.source,
        }
    }

    const fn source_header(self) -> PartitionHeader {
        match self {
            Self::Split(targets) => targets.source_header,
            Self::Merge(targets) => targets.source_header,
        }
    }

    fn header(self, target: PartitionKey) -> Option<PartitionHeader> {
        match self {
            Self::Split(targets) => targets.header(target),
            Self::Merge(targets) => targets.header(target),
        }
    }

    const fn is_merge(self) -> bool {
        matches!(self, Self::Merge(_))
    }
}

/// One verified raw leaf drain entry ready for relocation without reading
/// `VectorRecord`s.
#[derive(Clone, PartialEq)]
pub struct RawLeafDrainEntry<'a> {
    /// The Record ID moved from `source` to `target`.
    pub record_id: Bytes,
    /// Validated canonical `LeafEntry` wire bytes.
    pub raw_leaf_entry: Bytes,
    /// The destination Leaf Partition chosen during snapshot routing.
    pub target: PartitionKey,
    /// The record's preprocessed routing vector from the planning snapshot,
    /// used to re-encode its code against the target's `LeafCenter`. A
    /// draining source only loses entries, so a still-present entry's
    /// snapshot vector is current. Borrowed from the drain plan, so retried
    /// attempts never copy it.
    pub routing: &'a [f32],
}

impl std::fmt::Debug for RawLeafDrainEntry<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RawLeafDrainEntry")
            .field("record_id", &"[REDACTED]")
            .field("target", &self.target)
            .finish()
    }
}

/// Reads one record's stored vector and returns its preprocessed routing
/// vector, for fixtures that stage drain moves by hand.
#[cfg(any(test, feature = "test-support"))]
pub async fn read_routing_vector<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    id: &Bytes,
) -> Result<Box<[f32]>> {
    let manifest = txn.require_manifest()?;
    let value = txn
        .get_raw(keys::record_key(manifest.logical_index_id(), id)?)
        .await?;
    let Some(bytes) = value else {
        return Err(Error::corruption());
    };
    let record = VectorRecord::decode(manifest, &bytes)?;
    manifest.vector_kernel()?.preprocess(record.vector())
}

/// Builds the Leaf Entry a foreground write would store for `vector` in
/// `leaf`, encoded against that leaf's `LeafCenter`, for fixtures that stage
/// membership by hand.
#[cfg(any(test, feature = "test-support"))]
pub async fn leaf_entry_for<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    leaf: PartitionKey,
    fields: Vec<crate::api::Value>,
    vector: &[f32],
) -> Result<crate::storage::values::LeafEntry> {
    let manifest = txn.require_manifest()?;
    let center = read_leaf_centers(txn, manifest, tree_id, std::iter::once(leaf))
        .await?
        .remove(&leaf)
        .ok_or_else(Error::corruption)?;
    let routing = manifest
        .vector_kernel()?
        .preprocess_for_precision(manifest.config().vector_precision(), vector)?;
    Ok(crate::storage::values::LeafEntry::new_validated(
        fields,
        ValidatedRaBitQ::encode(&routing, &center)?,
    ))
}

/// Rewrites a validated raw `LeafEntry` for a new leaf: keeps its field bytes
/// and replaces its code with `routing` encoded against `center`.
fn reencode_leaf_entry(
    manifest: &IndexManifest,
    raw_leaf_entry: &[u8],
    routing: &[f32],
    center: &LeafCenter,
) -> Result<Bytes> {
    let code = ValidatedRaBitQ::encode(routing, center).map_err(|_| Error::corruption())?;
    let prefix = raw_leaf_entry
        .len()
        .checked_sub(rabitq::encoded_len(manifest.config().dimension())?)
        .ok_or_else(Error::corruption)?;
    let mut encoded = Vec::with_capacity(raw_leaf_entry.len());
    encoded.extend_from_slice(&raw_leaf_entry[..prefix]);
    encoded.extend_from_slice(code.as_bytes());
    Ok(Bytes::from(encoded))
}

/// Reads the decoded `LeafCenter` of every `target`, served from the
/// transaction cache when the caller warmed them.
async fn read_leaf_centers<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    targets: impl Iterator<Item = PartitionKey>,
) -> Result<BTreeMap<PartitionKey, LeafCenter>> {
    let index = manifest.logical_index_id();
    let targets: Vec<PartitionKey> = targets.collect();
    let keys = targets
        .iter()
        .map(|&partition| Bytes::from(keys::leaf_center_key(index, tree_id, partition)))
        .collect();
    let values = txn.batch_get_raw(keys).await?;
    if values.len() != targets.len() {
        return Err(Error::new(ErrorKind::Backend));
    }
    targets
        .into_iter()
        .zip(values)
        .map(|(target, value)| {
            let bytes = value.ok_or_else(Error::corruption)?;
            Ok((target, LeafCenterValue::decode_center(manifest, &bytes)?))
        })
        .collect()
}

/// Stages one raw leaf entry move: writes the entry re-encoded against
/// `center` (its target's `LeafCenter`) to `entry.target`, deletes the source
/// entry unless the caller clears the whole retiring source prefix instead,
/// and repoints its `RecordLocation`.
pub(super) fn stage_raw_leaf_move(
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    entry: &RawLeafDrainEntry<'_>,
    center: &LeafCenter,
    delete_source_entry: bool,
) -> Result<()> {
    let index = manifest.logical_index_id();
    let encoded = reencode_leaf_entry(manifest, &entry.raw_leaf_entry, entry.routing, center)?;
    let id = &entry.record_id;
    mutations.put_bytes(
        keys::leaf_entry_key(index, tree_id, entry.target, id)?,
        encoded,
    )?;
    if delete_source_entry {
        mutations.delete_bytes(keys::leaf_entry_key(index, tree_id, source, id)?)?;
    }
    mutations.put_bytes(
        keys::location_key(index, id)?,
        RecordLocation::new(tree_id, entry.target).encode(),
    )
}

/// Protects the fixed `[left, right]` targets of a `DrainingSplit` `source`
/// whose structure the caller already protected, validating that both are
/// `ReceivingSplit` from `source` at its level.
///
/// A missing or contradicting target, or a source that is not
/// `DrainingSplit`, is Corruption: the pair is fixed at exposure (ADR 0014).
pub async fn lock_split_targets<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    source: PartitionKey,
    source_header: PartitionHeader,
) -> Result<LockedSplitTargets> {
    let PartitionTransition::DrainingSplit { left, right } = source_header.transition() else {
        return Err(Error::corruption());
    };
    let index = txn.require_manifest()?.logical_index_id();
    let mut locked = [(left, source_header), (right, source_header)];
    for (slot, target) in [left, right].into_iter().enumerate() {
        let header = header_for_update(txn, index, tree_id, target, Fence::Structure)
            .await?
            .ok_or_else(Error::corruption)?;
        if header.level() != source_header.level()
            || header.transition() != (PartitionTransition::ReceivingSplit { source })
        {
            return Err(Error::corruption());
        }
        locked[slot] = (target, header);
    }
    Ok(LockedSplitTargets {
        source,
        source_header,
        targets: locked,
    })
}

/// Reads every distinct `target` view from the snapshot without protecting
/// it, validated as a `Ready` merge target at `source_header`'s level.
///
/// A target that left `Ready`, or vanished through its own completed merge,
/// returns `Ok(None)` so the caller can reselect targets; a level mismatch is
/// Corruption. A caller that commits a relocation protects every returned
/// target's structural `Header`.
pub(super) async fn read_ready_targets<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    source_header: PartitionHeader,
    targets: &[PartitionKey],
) -> Result<Option<ReadyMergeTargets>> {
    let mut targets = targets.to_vec();
    targets.sort_unstable();
    targets.dedup();
    let headers = if targets.is_empty() {
        Vec::new()
    } else {
        read_headers(reader, manifest.logical_index_id(), tree_id, &targets).await?
    };
    let mut ready = BTreeMap::new();
    for (target, header) in targets.into_iter().zip(headers) {
        let Some(header) = header else {
            return Ok(None);
        };
        if header.level() != source_header.level() {
            return Err(Error::corruption());
        }
        if header.state() != PartitionState::Ready {
            return Ok(None);
        }
        ready.insert(target, header);
    }
    Ok(Some(ReadyMergeTargets {
        source,
        source_header,
        targets: ready,
    }))
}

/// Stages atomic-merge moves of raw leaf entries from `targets`' source into
/// its `Ready` leaf targets without deleting source entries (the caller clears
/// the retiring source prefix), returning `(followups, confirm_hints)`.
pub(super) async fn stage_merge_leaf_moves<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    tree_id: TreeId,
    targets: &ReadyMergeTargets,
    moves: &[RawLeafDrainEntry<'_>],
) -> Result<(Vec<PartitionKey>, Vec<PartitionKey>)> {
    stage_leaf_moves(
        txn,
        mutations,
        tree_id,
        MoveTargets::Merge(targets),
        moves,
        &[],
        false,
    )
    .await
}

/// Stages verbatim moves of raw leaf entries from `targets`' source into its
/// leaf targets: every target `LeafEntry` and repointed `RecordLocation`
/// (deleting source entries when `delete_source_entries`), plus each touched
/// target's counter add (hint-marked for merge targets). The source counter
/// and every protection are the caller's responsibility.
///
/// Returns `(followups, confirm_hints)` for merge targets: actionable targets
/// for immediate Fixup admission, and non-actionable marked leaf targets for
/// delayed local hint confirmation. Both are empty for split drains.
async fn stage_leaf_moves<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    tree_id: TreeId,
    targets: MoveTargets<'_>,
    moves: &[RawLeafDrainEntry<'_>],
    preloaded_centers: &[(PartitionKey, &LeafCenter)],
    delete_source_entries: bool,
) -> Result<(Vec<PartitionKey>, Vec<PartitionKey>)> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let source = targets.source();
    let mut seen_ids = BTreeSet::new();
    let mut moved: BTreeMap<PartitionKey, u64> = BTreeMap::new();
    for entry in moves {
        if !seen_ids.insert(entry.record_id.as_ref()) {
            return Err(Error::corruption());
        }
        if entry.target == source || targets.header(entry.target).is_none() {
            return Err(Error::corruption());
        }
        *moved.entry(entry.target).or_default() += 1;
    }
    drop(seen_ids);
    // Every moved code is re-encoded against its target's `LeafCenter`.
    let missing: Vec<PartitionKey> = moved
        .keys()
        .copied()
        .filter(|pk| !preloaded_centers.iter().any(|(target, _)| target == pk))
        .collect();
    let fetched_centers = if missing.is_empty() {
        BTreeMap::new()
    } else {
        read_leaf_centers(txn, manifest, tree_id, missing.into_iter()).await?
    };
    for entry in moves {
        let center = preloaded_centers
            .iter()
            .find_map(|&(target, center)| (target == entry.target).then_some(center))
            .or_else(|| fetched_centers.get(&entry.target))
            .ok_or_else(Error::corruption)?;
        stage_raw_leaf_move(
            mutations,
            manifest,
            tree_id,
            source,
            entry,
            center,
            delete_source_entries,
        )?;
    }

    let mut followups = Vec::new();
    let mut confirm_hints = Vec::new();
    for (target, count) in moved {
        let delta = LeafCounterDelta::membership(count, 0, 0);
        if targets.is_merge() {
            stage_marked_leaf_delta(mutations, index, tree_id, target, delta)?;
            let after = targets
                .header(target)
                .ok_or_else(Error::corruption)?
                .with_leaf_delta(delta)?;
            if maintenance_hints::is_actionable(manifest.config(), after) {
                followups.push(target);
            } else {
                confirm_hints.push(target);
            }
        } else {
            stage_leaf_delta(mutations, index, tree_id, target, delta)?;
        }
    }
    Ok((followups, confirm_hints))
}

/// Re-reads one batch of leaf drain Record IDs inside the drain write
/// transaction without reading `VectorRecord`s.
///
/// Returns one slot per input Record ID, in input order (matching
/// [`read_child_drain_candidates`]): `Some(raw_leaf_entry)` for present
/// entries validated zero-alloc against the bound Manifest and verified to
/// still belong to `(tree_id, source)`, or `None` for entries concurrently
/// removed by a committed foreground mutation.
///
/// Entries are read from the snapshot without protection; only each present
/// record's `RecordLocation`, its single conflict anchor, is protected. Every
/// transaction that rewrites or deletes a Leaf Entry also writes its
/// `RecordLocation`, so a present entry stays exactly as read until the batch
/// commits, and a `DrainingSplit` source never gains entries, so an absent one
/// needs no protection.
pub async fn read_raw_leaf_drain_candidates<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    source: PartitionKey,
    ids: &[Bytes],
) -> Result<Vec<Option<Bytes>>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let entry_keys: Vec<Bytes> = ids
        .iter()
        .map(|id| keys::leaf_entry_key(index, tree_id, source, id).map(Bytes::from))
        .collect::<Result<_>>()?;
    let mut raw_entries = txn.batch_get_raw(entry_keys).await?.into_iter();
    let mut slots: Vec<Option<Bytes>> = vec![None; ids.len()];
    let mut present_positions: Vec<usize> = Vec::new();
    for (position, slot) in slots.iter_mut().enumerate() {
        let Some(entry_value) = raw_entries.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        if let Some(raw_leaf_entry) = entry_value {
            LeafEntry::validate(manifest, &raw_leaf_entry)?;
            *slot = Some(raw_leaf_entry);
            present_positions.push(position);
        }
    }
    if present_positions.is_empty() {
        return Ok(slots);
    }

    let location_keys: Vec<Bytes> = present_positions
        .iter()
        .map(|&position| keys::location_key(index, &ids[position]).map(Bytes::from))
        .collect::<Result<_>>()?;
    let mut raw_locations = txn
        .batch_get_raw_for_update(location_keys)
        .await?
        .into_iter();
    for _ in present_positions {
        let Some(location_bytes) = raw_locations.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let location =
            RecordLocation::decode(manifest, &location_bytes.ok_or_else(Error::corruption)?)?;
        if location.tree_id() != tree_id || location.leaf() != source {
            return Err(Error::corruption());
        }
    }
    Ok(slots)
}

/// Atomically relocates pre-validated raw `LeafEntry` bytes from the locked
/// level-1 `DrainingSplit` source of `targets` into its locked split targets.
///
/// Reads zero `VectorRecord`s and zero target `LeafEntry` absence checks; the
/// caller already protected every moved entry's `RecordLocation`. Counts move
/// through commutative counter adds (the source loses `moved`, each target
/// gains its share without hint marks), so concurrent foreground writes to the
/// same leaves never conflict with the batch. Returns the number of entries
/// moved.
#[cfg(any(test, feature = "test-support"))]
pub async fn relocate_raw_leaf_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    targets: &LockedSplitTargets,
    moves: &[RawLeafDrainEntry<'_>],
) -> Result<usize> {
    relocate_raw_leaf_entries_with_centers(txn, tree_id, targets, moves, &[]).await
}

/// Atomically relocates pre-validated raw `LeafEntry` bytes from the locked
/// level-1 `DrainingSplit` source of `targets` into its locked split targets,
/// reusing caller-loaded target `LeafCenter`s to avoid redundant KV reads
/// across retries.
pub(crate) async fn relocate_raw_leaf_entries_with_centers<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    targets: &LockedSplitTargets,
    moves: &[RawLeafDrainEntry<'_>],
    target_centers: &[(PartitionKey, &LeafCenter)],
) -> Result<usize> {
    if moves.is_empty() {
        return Ok(0);
    }
    if targets.source_header.level() != 1 {
        return Err(Error::corruption());
    }
    let index = txn.require_manifest()?.logical_index_id();

    let moved = moves.len();
    let moved_count = u64::try_from(moved).map_err(|_| Error::corruption())?;
    let mut mutations = txn.mutations();
    stage_leaf_delta(
        &mut mutations,
        index,
        tree_id,
        targets.source,
        LeafCounterDelta::membership(0, moved_count, 0),
    )?;
    let _ = stage_leaf_moves(
        txn,
        &mut mutations,
        tree_id,
        MoveTargets::Split(targets),
        moves,
        target_centers,
        true,
    )
    .await?;
    txn.apply_final(mutations).await?;
    Ok(moved)
}

/// Re-reads one batch of internal drain candidates inside the drain write
/// transaction.
///
/// Returns one slot per input child Partition Key, in input order; a `None`
/// slot means the source Child Entry is gone — the committed trace of a
/// concurrent move — and never an error. A key/value identity mismatch is
/// Corruption.
pub async fn read_child_drain_candidates<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    source: PartitionKey,
    children: &[PartitionKey],
) -> Result<Vec<Option<ChildEntry>>> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let keys: Vec<Bytes> = children
        .iter()
        .map(|child| Bytes::from(keys::child_entry_key(index, tree_id, source, *child)))
        .collect();
    let values = txn.batch_get_raw_for_update(keys).await?;
    let mut slots = Vec::with_capacity(children.len());
    for value in values {
        slots.push(
            value
                .map(|bytes| ChildEntry::decode(manifest, &bytes))
                .transpose()?,
        );
    }
    Ok(slots)
}

/// Stages atomic-merge Child Entry moves from `targets`' internal source into
/// its `Ready` target partitions without deleting source entries (the caller
/// clears the retiring source prefix), returning actionable target follow-ups.
pub(super) fn stage_merge_child_moves(
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    targets: &ReadyMergeTargets,
    moves: &[(PartitionKey, ChildEntry, PartitionKey)],
) -> Result<Vec<PartitionKey>> {
    let (_, _, followups) = stage_child_moves(
        mutations,
        manifest,
        tree_id,
        MoveTargets::Merge(targets),
        moves,
        false,
    )?;
    Ok(followups)
}

/// Stages Child Entry moves from `targets`' internal source into its target
/// partitions, updating each target's `Header`, `ChildDelta`, `child_digest`,
/// and (for merge targets) `MaintenanceHint`. When `delete_source_entries` is
/// `true` (split drain), also deletes each moved entry from `source` and
/// returns `(source_removed_sorted, source_digest_removed)` for the caller to
/// update `source`'s `Header`; atomic merge passes `false` because it clears
/// `source`'s whole partition prefix.
fn stage_child_moves(
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    targets: MoveTargets<'_>,
    moves: &[(PartitionKey, ChildEntry, PartitionKey)],
    delete_source_entries: bool,
) -> Result<(Vec<PartitionKey>, MultisetDigest, Vec<PartitionKey>)> {
    let source = targets.source();
    let source_header = targets.source_header();
    if source_header.level() <= 1 {
        return Err(Error::corruption());
    }
    let index = manifest.logical_index_id();
    let dim = manifest.config().dimension();
    let expected_format = CentroidFormat::for_child_level(dim, source_header.level());

    let mut seen_children = BTreeSet::new();
    for (child, entry, target) in moves {
        let child = *child;
        let target = *target;
        if source == target
            || targets.header(target).is_none()
            || !seen_children.insert(child)
            || entry.model().dimension() != dim
            || entry.model().format() != expected_format
        {
            return Err(Error::corruption());
        }
    }
    drop(seen_children);

    let mut source_removed = if delete_source_entries {
        Vec::with_capacity(moves.len())
    } else {
        Vec::new()
    };
    let mut source_digest_removed = MultisetDigest::ZERO;
    let mut target_deltas: BTreeMap<PartitionKey, (Vec<PartitionKey>, MultisetDigest)> =
        BTreeMap::new();
    for (child, entry, target) in moves {
        let child = *child;
        let target = *target;
        let entry_digest = child_entry_digest(child, entry.model());
        if delete_source_entries {
            source_removed.push(child);
            source_digest_removed += entry_digest;
        }
        let (added, digest_added) = target_deltas.entry(target).or_default();
        added.push(child);
        *digest_added += entry_digest;
        mutations.put_bytes(
            keys::child_entry_key(index, tree_id, target, child),
            entry.encode(manifest)?,
        )?;
        if delete_source_entries {
            mutations.delete_bytes(keys::child_entry_key(index, tree_id, source, child))?;
        }
    }

    let mut followups = Vec::new();
    for (target, (mut added, digest_added)) in target_deltas {
        let initial = targets.header(target).ok_or_else(Error::corruption)?;
        added.sort_unstable();
        let added_u32 = u32::try_from(added.len()).map_err(|_| Error::corruption())?;
        let updated = initial.apply_internal_membership_commit(
            added_u32,
            0,
            digest_added,
            MultisetDigest::ZERO,
        )?;
        let target_delta = ChildDelta::new(added, Vec::new()).map_err(|_| Error::corruption())?;
        stage_child_delta(
            mutations,
            index,
            tree_id,
            target,
            updated.cache_epoch(),
            target_delta,
        )?;
        stage_header(mutations, index, tree_id, target, updated)?;
        if targets.is_merge() {
            let config = manifest.config();
            maintenance_hints::stage_transition(
                mutations, config, index, tree_id, target, initial, updated,
            )?;
            if maintenance_hints::is_actionable(config, updated) {
                followups.push(target);
            }
        }
    }
    source_removed.sort_unstable();
    Ok((source_removed, source_digest_removed, followups))
}

/// Atomically moves one batch of verified `(child, entry, target)` Child
/// Entries from the locked internal `DrainingSplit` source (`level > 1`) of
/// `targets` into its locked split targets.
///
/// Performs zero additional reads: `targets` carries every protected
/// `Header`. Updates exact counts, `ChildDelta`s, and `child_digest`s
/// atomically and returns the number of entries moved.
pub async fn relocate_child_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    targets: &LockedSplitTargets,
    moves: Vec<(PartitionKey, ChildEntry, PartitionKey)>,
) -> Result<usize> {
    if moves.is_empty() {
        return Ok(0);
    }
    let LockedSplitTargets {
        source,
        source_header,
        ..
    } = *targets;
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let moved = moves.len();
    let moved_u32 = u32::try_from(moved).map_err(|_| Error::corruption())?;
    let mut mutations = txn.mutations();
    let (source_removed, source_digest_removed, _) = stage_child_moves(
        &mut mutations,
        manifest,
        tree_id,
        MoveTargets::Split(targets),
        &moves,
        true,
    )?;

    let source_header = source_header.apply_internal_membership_commit(
        0,
        moved_u32,
        MultisetDigest::ZERO,
        source_digest_removed,
    )?;
    let source_delta =
        ChildDelta::new(Vec::new(), source_removed).map_err(|_| Error::corruption())?;
    stage_child_delta(
        &mut mutations,
        index,
        tree_id,
        source,
        source_header.cache_epoch(),
        source_delta,
    )?;
    stage_header(&mut mutations, index, tree_id, source, source_header)?;
    txn.apply_final(mutations).await?;
    Ok(moved)
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use crate::api::{DataType, ErrorKind, FieldSchema, IndexConfig, Metric, TreeId, Value};
    use crate::search::rabitq::{LeafCenter, ValidatedRaBitQ};
    use crate::storage::WriteLogicalTxn;
    use crate::storage::backend::{AdmissionBudget, HardLimits};
    use crate::storage::keys;
    use crate::storage::test_support::{RecordingWriteTxn, id, pk};
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, LeafCenterValue, LeafCounter, LeafEntry, PartitionHeader,
        PartitionTransition, RecordLocation,
    };

    use super::{
        LockedSplitTargets, RawLeafDrainEntry, read_raw_leaf_drain_candidates,
        relocate_raw_leaf_entries,
    };

    #[tokio::test]
    async fn raw_leaf_relocation_reencodes_entries_with_commutative_counts() {
        let tree_id = TreeId::INITIAL;
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let bud = AdmissionBudget {
            max_mutations: 128,
            max_mutation_bytes: 65_536,
            mutation_key_overhead_bytes: 0,
        };

        for with_fields in [false, true] {
            let mut cfg = IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_leaf_partition_entries(1, 2)
                .unwrap();
            if with_fields {
                cfg = cfg
                    .with_fields(vec![FieldSchema::new("score", DataType::I64).unwrap()])
                    .unwrap();
            }
            let manifest = IndexManifest::new(IndexLifecycle::Active, id(7), cfg, [3; 32]).unwrap();

            let make_raw_leaf = |field_val: i64| -> Bytes {
                let fields = if with_fields {
                    vec![Value::I64(field_val)]
                } else {
                    Vec::new()
                };
                let code = ValidatedRaBitQ::encode_origin(&[1.0_f32, 0.5_f32])
                    .unwrap()
                    .into_bytes();
                let entry = LeafEntry::new(fields, code);
                Bytes::from(entry.encode(&manifest).unwrap())
            };

            let counter_key =
                |partition| Bytes::from(keys::leaf_counter_key(id(7), tree_id, partition));
            let counter = |txn: &RecordingWriteTxn, partition| {
                LeafCounter::decode(txn.value(&counter_key(partition)).unwrap()).unwrap()
            };
            let put_counter = |raw: &mut RecordingWriteTxn, partition, count, epoch| {
                raw.insert(
                    counter_key(partition),
                    Bytes::from(LeafCounter::new(count, epoch).encode()),
                );
            };

            // ---- Split raw relocation ----
            let mut raw = RecordingWriteTxn::default();
            let r1 = Bytes::from_static(b"r1");
            let r2 = Bytes::from_static(b"r2");
            let gone = Bytes::from_static(b"gone");
            let raw_e1 = make_raw_leaf(10);
            let raw_e2 = make_raw_leaf(40);

            let split_source_header = PartitionHeader::new(
                1,
                2,
                1,
                None,
                PartitionTransition::DrainingSplit {
                    left: pk(2),
                    right: pk(3),
                },
            )
            .unwrap();
            let target_header = PartitionHeader::new(
                1,
                0,
                0,
                Some(pk(1)),
                PartitionTransition::ReceivingSplit { source: pk(1) },
            )
            .unwrap();
            put_counter(&mut raw, pk(1), 2, 1);
            for target in [pk(2), pk(3)] {
                put_counter(&mut raw, target, 0, 0);
            }
            for (rid, raw_bytes) in [(&r1, &raw_e1), (&r2, &raw_e2)] {
                raw.insert(
                    Bytes::from(keys::leaf_entry_key(id(7), tree_id, pk(1), rid).unwrap()),
                    raw_bytes.clone(),
                );
                raw.insert(
                    Bytes::from(keys::location_key(id(7), rid).unwrap()),
                    Bytes::from(RecordLocation::new(tree_id, pk(1)).encode()),
                );
            }
            // Split targets carry their own LeafCenters for re-encoding.
            for target in [pk(2), pk(3)] {
                raw.insert(
                    Bytes::from(keys::leaf_center_key(id(7), tree_id, target)),
                    Bytes::from(
                        LeafCenterValue::new(LeafCenter::quantize(&[0.5, 0.5]).unwrap())
                            .encode(&manifest)
                            .unwrap(),
                    ),
                );
            }
            let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, bud);
            let ids = [r1.clone(), gone.clone(), r2.clone()];
            let targets = [pk(2), pk(2), pk(3)];
            let slots = read_raw_leaf_drain_candidates(&mut txn, tree_id, pk(1), &ids)
                .await
                .expect("read raw candidates");
            assert_eq!(slots.len(), 3);
            assert_eq!(slots[0].as_ref(), Some(&raw_e1));
            assert!(slots[1].is_none());
            assert_eq!(slots[2].as_ref(), Some(&raw_e2));
            let candidates: Vec<RawLeafDrainEntry> = ids
                .iter()
                .zip(targets)
                .zip(slots)
                .filter_map(|((record_id, target), maybe_raw)| {
                    maybe_raw.map(|raw_leaf_entry| RawLeafDrainEntry {
                        record_id: record_id.clone(),
                        raw_leaf_entry,
                        target,
                        routing: &[1.0_f32, 0.5],
                    })
                })
                .collect();

            let targets = LockedSplitTargets {
                source: pk(1),
                source_header: split_source_header,
                targets: [(pk(2), target_header), (pk(3), target_header)],
            };
            let moved = relocate_raw_leaf_entries(&mut txn, tree_id, &targets, &candidates)
                .await
                .expect("split raw relocate");
            assert_eq!(moved, 2);

            let after = txn.into_raw();
            // Beyond the candidates' entries and locations, relocation reads
            // only the targets' immutable `LeafCenter`s to re-encode (callers
            // warm them in production), never a Header or Leaf Counter.
            assert!(after.plain_reads.ends_with(&[
                Bytes::from(keys::leaf_center_key(id(7), tree_id, pk(2))),
                Bytes::from(keys::leaf_center_key(id(7), tree_id, pk(3))),
            ]));
            for partition in [pk(1), pk(2), pk(3)] {
                assert!(!after.plain_reads.contains(&Bytes::from(keys::header_key(
                    id(7),
                    tree_id,
                    partition
                ))));
                assert!(!after.plain_reads.contains(&counter_key(partition)));
            }
            for (rid, target) in [(&r1, pk(2)), (&r2, pk(3))] {
                // Only the moved record's location is fenced; its source entry
                // and the counts never are.
                assert!(
                    after
                        .protected
                        .contains(&Bytes::from(keys::location_key(id(7), rid).unwrap()))
                );
                assert!(!after.protected.contains(&Bytes::from(
                    keys::leaf_entry_key(id(7), tree_id, pk(1), rid).unwrap()
                )));
                assert!(!after.protected.contains(&Bytes::from(keys::header_key(
                    id(7),
                    tree_id,
                    target
                ))));
                assert!(!after.protected.contains(&counter_key(target)));
                assert!(
                    !after.contains(&(keys::leaf_entry_key(id(7), tree_id, pk(1), rid).unwrap()))
                );
                assert_eq!(counter(&after, target), LeafCounter::new(1, 1));
            }
            let code_len = crate::search::rabitq::encoded_len(2).unwrap();
            let moved = after
                .value(&(keys::leaf_entry_key(id(7), tree_id, pk(2), &r1).unwrap()))
                .unwrap();
            assert_eq!(
                moved[..moved.len() - code_len],
                raw_e1[..raw_e1.len() - code_len]
            );
            assert!(!after.protected.contains(&counter_key(pk(1))));
            assert_eq!(counter(&after, pk(1)), LeafCounter::new(0, 3));
            assert_eq!(
                &moved[moved.len() - code_len..],
                ValidatedRaBitQ::encode(&[1.0, 0.5], &LeafCenter::quantize(&[0.5, 0.5]).unwrap())
                    .unwrap()
                    .as_bytes()
                    .as_ref()
            );
            let moved = after
                .value(&(keys::leaf_entry_key(id(7), tree_id, pk(3), &r2).unwrap()))
                .unwrap();
            assert_eq!(
                moved[..moved.len() - code_len],
                raw_e2[..raw_e2.len() - code_len]
            );

            // Corrupt raw LeafEntry fails closed during candidate validation.
            let mut bad_raw = RecordingWriteTxn::default();
            bad_raw.insert(
                Bytes::from(keys::leaf_entry_key(id(7), tree_id, pk(1), &r1).unwrap()),
                Bytes::from_static(b"corrupt"),
            );
            let mut bad_txn = WriteLogicalTxn::for_index(bad_raw, &manifest, limits, bud);
            assert_eq!(
                read_raw_leaf_drain_candidates(&mut bad_txn, tree_id, pk(1), &[r1])
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );

            // Duplicate `record_id`s in `stage_merge_leaf_moves` fail closed
            // with `Corruption` so `LeafCounter` cannot double-count a coalesced write.
            let mut merge_raw = RecordingWriteTxn::default();
            merge_raw.insert(
                Bytes::from(keys::leaf_center_key(id(7), tree_id, pk(2))),
                Bytes::from(
                    LeafCenterValue::quantize(&[0.5, 0.5])
                        .unwrap()
                        .encode(&manifest)
                        .unwrap(),
                ),
            );
            let mut merge_txn = WriteLogicalTxn::for_index(merge_raw, &manifest, limits, bud);
            let mut mutations = merge_txn.mutations();
            let mut ready_targets = std::collections::BTreeMap::new();
            ready_targets.insert(
                pk(2),
                PartitionHeader::new(1, 1, 1, Some(pk(10)), PartitionTransition::Ready).unwrap(),
            );
            let merge_targets = super::ReadyMergeTargets {
                source: pk(1),
                source_header: PartitionHeader::new(
                    1,
                    2,
                    1,
                    Some(pk(10)),
                    PartitionTransition::Ready,
                )
                .unwrap(),
                targets: ready_targets,
            };
            let dup = Bytes::from_static(b"dup");
            let dup_moves = [
                RawLeafDrainEntry {
                    record_id: dup.clone(),
                    raw_leaf_entry: raw_e1.clone(),
                    target: pk(2),
                    routing: &[1.0, 0.5],
                },
                RawLeafDrainEntry {
                    record_id: dup,
                    raw_leaf_entry: raw_e1,
                    target: pk(2),
                    routing: &[1.0, 0.5],
                },
            ];
            assert_eq!(
                super::stage_merge_leaf_moves(
                    &mut merge_txn,
                    &mut mutations,
                    tree_id,
                    &merge_targets,
                    &dup_moves,
                )
                .await
                .unwrap_err()
                .kind(),
                ErrorKind::Corruption
            );
        }
    }
}
