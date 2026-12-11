//! Atomic Leaf Entry and Child Entry moves over already-locked headers.
//! Membership, Record Locations, counts, epochs, and Synopses move together
//! without re-reading or re-decoding partition headers inside relocation.
//! Leaf counts and epochs move through commutative `LeafCounter` adds, so a
//! drain batch never conflicts with concurrent foreground writes to the same
//! leaves; it fences only their structure and the exact entries it moves.

use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::search::rabitq::{self, LeafCenter, ValidatedRaBitQ};
use crate::storage::backend::WriteTxn;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafCounterDelta, PartitionHeader, PartitionState,
    PartitionTransition, PersistentValue, RecordLocation, ValueCodec, child_entry_digest_u128,
    expect_child_entry, expect_leaf_center, expect_synopsis,
};
use crate::storage::{LogicalReader, MutationBuilder, WriteLogicalTxn};

use super::{
    Fence, corrupt, header_for_update, read_headers, stage_child_delta, stage_header,
    stage_leaf_delta, stage_marked_leaf_delta,
};

/// The structure-protected source and validated targets of one drain batch,
/// passed to relocation so it re-reads and re-validates no `Header`.
///
/// Constructed only by [`lock_split_targets`] and [`lock_ready_targets`],
/// which protect every target's structural `Header` and validate it against
/// the locked source, or by `read_ready_targets` for an atomic merge that
/// protects the same `Header`s once admitted; relocation trusts the pairing.
#[derive(Clone, Debug)]
pub struct LockedTargets {
    source: PartitionKey,
    source_header: PartitionHeader,
    role: TargetRole,
    targets: BTreeMap<PartitionKey, PartitionHeader>,
}

impl LockedTargets {
    /// Returns one locked target's snapshot view.
    #[must_use]
    pub fn header(&self, target: PartitionKey) -> Option<PartitionHeader> {
        self.targets.get(&target).copied()
    }

    /// The structural `Header` keys that fence relocation into these targets.
    pub(super) fn header_keys<'a>(
        &'a self,
        index: LogicalIndexId,
        tree_key: &'a TreeKey,
    ) -> impl Iterator<Item = LogicalKey> + 'a {
        self.targets
            .keys()
            .map(move |&partition| LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition,
            })
    }
}

/// The protocol one drain batch's targets belong to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TargetRole {
    /// The fixed `ReceivingSplit` pair of a `DrainingSplit` source (ADR 0014).
    /// Their counts change without hint marks, because promotion fences the
    /// source count every batch changes, and they never need follow-up.
    Split,
    /// `Ready` merge targets (ADR 0008). They also accept concurrent
    /// foreground writes, so count changes mark their hints and a target left
    /// actionable is reported for follow-up.
    Merge,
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
        .get(LogicalKey::Record {
            index: manifest.logical_index_id(),
            id: id.clone(),
        })
        .await?;
    let Some(PersistentValue::VectorRecord(record)) = value else {
        return Err(corrupt());
    };
    manifest.vector_kernel()?.preprocess(record.vector())
}

/// Builds the Leaf Entry a foreground write would store for `vector` in
/// `leaf`, encoded against that leaf's `LeafCenter`, for fixtures that stage
/// membership by hand.
#[cfg(any(test, feature = "test-support"))]
pub async fn leaf_entry_for<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    leaf: PartitionKey,
    fields: Vec<crate::api::Value>,
    vector: &[f32],
) -> Result<crate::storage::values::LeafEntry> {
    let manifest = txn.require_manifest()?;
    let center = read_leaf_centers(
        txn,
        manifest.logical_index_id(),
        tree_key,
        std::iter::once(leaf),
    )
    .await?
    .remove(&leaf)
    .ok_or_else(corrupt)?;
    let routing = manifest.vector_kernel()?.preprocess(vector)?;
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
    let code = ValidatedRaBitQ::encode(routing, center).map_err(|_| corrupt())?;
    let prefix = raw_leaf_entry
        .len()
        .checked_sub(rabitq::encoded_len(manifest.config().dimension())?)
        .ok_or_else(corrupt)?;
    let mut encoded = Vec::with_capacity(raw_leaf_entry.len());
    encoded.extend_from_slice(&raw_leaf_entry[..prefix]);
    encoded.extend_from_slice(code.as_bytes());
    Ok(Bytes::from(encoded))
}

/// Reads the decoded `LeafCenter` of every `target`, served from the
/// transaction cache when the caller warmed them.
async fn read_leaf_centers<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    targets: impl Iterator<Item = PartitionKey>,
) -> Result<BTreeMap<PartitionKey, LeafCenter>> {
    let targets: Vec<PartitionKey> = targets.collect();
    let keys = targets
        .iter()
        .map(|&partition| LogicalKey::LeafCenter {
            index,
            tree_key: tree_key.clone(),
            partition,
        })
        .collect();
    let values = txn.batch_get(keys).await?;
    if values.len() != targets.len() {
        return Err(Error::new(ErrorKind::Backend));
    }
    targets
        .into_iter()
        .zip(values)
        .map(|(target, value)| {
            Ok((
                target,
                expect_leaf_center(value)?
                    .ok_or_else(corrupt)?
                    .into_center(),
            ))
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
    tree_key: &TreeKey,
    source: PartitionKey,
    entry: &RawLeafDrainEntry<'_>,
    center: &LeafCenter,
    delete_source_entry: bool,
) -> Result<()> {
    let index = manifest.logical_index_id();
    let encoded = reencode_leaf_entry(manifest, &entry.raw_leaf_entry, entry.routing, center)?;
    let id = &entry.record_id;
    mutations.put_raw_validated(
        LogicalKey::LeafEntry {
            index,
            tree_key: tree_key.clone(),
            partition: entry.target,
            id: id.clone(),
        },
        encoded,
    )?;
    if delete_source_entry {
        mutations.delete(LogicalKey::LeafEntry {
            index,
            tree_key: tree_key.clone(),
            partition: source,
            id: id.clone(),
        })?;
    }
    mutations.put(
        LogicalKey::Location {
            index,
            id: id.clone(),
        },
        PersistentValue::RecordLocation(RecordLocation::new(tree_key.clone(), entry.target)),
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
    tree_key: &TreeKey,
    source: PartitionKey,
    source_header: PartitionHeader,
) -> Result<LockedTargets> {
    let PartitionTransition::DrainingSplit { left, right } = source_header.transition() else {
        return Err(corrupt());
    };
    let index = txn.require_manifest()?.logical_index_id();
    let mut targets = BTreeMap::new();
    for target in [left, right] {
        let header = header_for_update(txn, index, tree_key, target, Fence::Structure)
            .await?
            .ok_or_else(corrupt)?;
        if header.level() != source_header.level()
            || header.transition() != (PartitionTransition::ReceivingSplit { source })
        {
            return Err(corrupt());
        }
        targets.insert(target, header);
    }
    Ok(LockedTargets {
        source,
        source_header,
        role: TargetRole::Split,
        targets,
    })
}

/// Reads every distinct `target` view from the snapshot without protecting
/// it, validated as a `Ready` merge target at `source_header`'s level.
///
/// A target that left `Ready`, or vanished through its own completed merge,
/// returns `Ok(None)` so the caller can reselect targets or fall back; a
/// level mismatch is Corruption. A caller that commits a relocation protects
/// every returned target's structural `Header` (see [`lock_ready_targets`]).
pub(super) async fn read_ready_targets<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_header: PartitionHeader,
    targets: &[PartitionKey],
) -> Result<Option<LockedTargets>> {
    let mut targets = targets.to_vec();
    targets.sort_unstable();
    targets.dedup();
    let headers = if targets.is_empty() {
        Vec::new()
    } else {
        read_headers(reader, manifest.logical_index_id(), tree_key, &targets).await?
    };
    let mut ready = BTreeMap::new();
    for (target, header) in targets.into_iter().zip(headers) {
        let Some(header) = header else {
            return Ok(None);
        };
        if header.level() != source_header.level() {
            return Err(corrupt());
        }
        if header.state() != PartitionState::Ready {
            return Ok(None);
        }
        ready.insert(target, header);
    }
    Ok(Some(LockedTargets {
        source,
        source_header,
        role: TargetRole::Merge,
        targets: ready,
    }))
}

/// Reads the `Ready` merge targets of the `Merging` `source` like
/// `read_ready_targets`, then protects each returned target's structural
/// `Header` so a concurrent target transition aborts the relocation.
/// Internal targets carry their complete authority in that `Header`, which
/// internal relocation rewrites. A source that is not `Merging` is
/// Corruption.
pub async fn lock_ready_targets<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_header: PartitionHeader,
    targets: &[PartitionKey],
) -> Result<Option<LockedTargets>> {
    if source_header.transition() != PartitionTransition::Merging {
        return Err(corrupt());
    }
    let manifest = txn.require_manifest()?;
    let Some(ready) =
        read_ready_targets(txn, manifest, tree_key, source, source_header, targets).await?
    else {
        return Ok(None);
    };
    let keys: Vec<LogicalKey> = ready
        .header_keys(manifest.logical_index_id(), tree_key)
        .collect();
    txn.protect(&keys)?;
    Ok(Some(ready))
}

/// Stages verbatim moves of raw leaf entries from `targets`' source into its
/// leaf targets: every target `LeafEntry` and repointed `RecordLocation`
/// (deleting source entries when `delete_source_entries`), plus each touched
/// target's counter add (hint-marked for merge targets) and widened
/// `Synopsis`. The source counter and every protection are the caller's
/// responsibility.
///
/// Returns the touched merge targets whose post-move view is actionable and
/// the expanded `Synopsis` keys the caller must protect before applying.
pub(super) async fn stage_leaf_moves<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    tree_key: &TreeKey,
    targets: &LockedTargets,
    moves: &[RawLeafDrainEntry<'_>],
    delete_source_entries: bool,
) -> Result<(Vec<PartitionKey>, Vec<LogicalKey>)> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let source = targets.source;
    let mut moved: BTreeMap<PartitionKey, u64> = BTreeMap::new();
    for entry in moves {
        if entry.target == source || !targets.targets.contains_key(&entry.target) {
            return Err(corrupt());
        }
        *moved.entry(entry.target).or_default() += 1;
    }
    let mut synopses = read_target_synopses(txn, manifest, tree_key, moved.keys().copied()).await?;
    // Every moved code is re-encoded against its target's `LeafCenter`.
    let centers = read_leaf_centers(txn, index, tree_key, moved.keys().copied()).await?;
    let codec = ValueCodec::for_index(manifest);
    let mut fields_buf = Vec::new();
    for entry in moves {
        if let Some((synopsis, changed)) = synopses.get_mut(&entry.target) {
            codec.decode_leaf_fields_into(&entry.raw_leaf_entry, &mut fields_buf)?;
            *changed |= synopsis.expand_validated(manifest, &fields_buf);
        }
        let center = centers.get(&entry.target).ok_or_else(corrupt)?;
        stage_raw_leaf_move(
            mutations,
            manifest,
            tree_key,
            source,
            entry,
            center,
            delete_source_entries,
        )?;
    }

    let mut followups = Vec::new();
    for (target, count) in moved {
        let delta = LeafCounterDelta::membership(count, 0, 0);
        match targets.role {
            TargetRole::Split => stage_leaf_delta(mutations, index, tree_key, target, delta)?,
            TargetRole::Merge => {
                stage_marked_leaf_delta(mutations, index, tree_key, target, delta)?;
                let after = targets
                    .header(target)
                    .ok_or_else(corrupt)?
                    .with_leaf_delta(delta)?;
                if maintenance_hints::is_actionable(manifest.config(), target, after) {
                    followups.push(target);
                }
            }
        }
    }
    let expanded = stage_changed_synopses(mutations, index, tree_key, synopses)?;
    Ok((followups, expanded))
}

/// Reads the snapshot Synopsis of every touched leaf target (empty when the
/// schema tracks no synopsis fields), unprotected until a move expands it.
async fn read_target_synopses<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &crate::storage::values::IndexManifest,
    tree_key: &TreeKey,
    targets: impl Iterator<Item = PartitionKey>,
) -> Result<BTreeMap<PartitionKey, (crate::storage::values::PartitionSynopsis, bool)>> {
    let mut synopses = BTreeMap::new();
    if !manifest.has_synopsis() {
        return Ok(synopses);
    }
    let index = manifest.logical_index_id();
    let targets: Vec<PartitionKey> = targets.collect();
    let keys: Vec<LogicalKey> = targets
        .iter()
        .map(|&partition| LogicalKey::Synopsis {
            index,
            tree_key: tree_key.clone(),
            partition,
        })
        .collect();
    let values = txn.batch_get(keys).await?;
    if values.len() != targets.len() {
        return Err(Error::new(ErrorKind::Backend));
    }
    for (target, value) in targets.into_iter().zip(values) {
        synopses.insert(
            target,
            (expect_synopsis(value)?.ok_or_else(corrupt)?, false),
        );
    }
    Ok(synopses)
}

/// Stages every expanded target Synopsis, returning the expanded keys the
/// caller must protect. Synopses only grow outside topology transitions, so
/// an unexpanded one needs no fence; an expanded one is protected so a
/// concurrent expansion cannot be lost.
fn stage_changed_synopses(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    synopses: BTreeMap<PartitionKey, (crate::storage::values::PartitionSynopsis, bool)>,
) -> Result<Vec<LogicalKey>> {
    let mut expanded = Vec::new();
    for (target, (synopsis, changed)) in synopses {
        if changed {
            let key = LogicalKey::Synopsis {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            };
            mutations.put(key.clone(), PersistentValue::PartitionSynopsis(synopsis))?;
            expanded.push(key);
        }
    }
    Ok(expanded)
}

/// Re-reads one batch of leaf drain Record IDs inside the drain write
/// transaction without reading `VectorRecord`s.
///
/// Returns one slot per input Record ID, in input order (matching
/// [`read_child_drain_candidates`]): `Some(raw_leaf_entry)` for present
/// entries validated zero-alloc against the bound Manifest and verified to
/// still belong to `(tree_key, source)`, or `None` for entries concurrently
/// removed by a committed foreground mutation.
pub async fn read_raw_leaf_drain_candidates<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    ids: &[Bytes],
) -> Result<Vec<Option<Bytes>>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let entry_keys: Vec<LogicalKey> = ids
        .iter()
        .map(|id| LogicalKey::LeafEntry {
            index,
            tree_key: tree_key.clone(),
            partition: source,
            id: id.clone(),
        })
        .collect();
    let mut raw_entries = txn.batch_get_raw_for_update(entry_keys).await?.into_iter();
    let mut slots: Vec<Option<Bytes>> = vec![None; ids.len()];
    let mut present_positions: Vec<usize> = Vec::new();
    for (position, slot) in slots.iter_mut().enumerate() {
        let Some(entry_value) = raw_entries.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        if let Some(raw_leaf_entry) = entry_value {
            codec.validate_leaf_entry(&raw_leaf_entry)?;
            *slot = Some(raw_leaf_entry);
            present_positions.push(position);
        }
    }
    if present_positions.is_empty() {
        return Ok(slots);
    }

    let location_keys: Vec<LogicalKey> = present_positions
        .iter()
        .map(|&position| LogicalKey::Location {
            index,
            id: ids[position].clone(),
        })
        .collect();
    let mut raw_locations = txn
        .batch_get_raw_for_update(location_keys)
        .await?
        .into_iter();
    for _ in present_positions {
        let Some(location_bytes) = raw_locations.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let location = codec.decode_record_location(location_bytes.ok_or_else(corrupt)?)?;
        if location.tree_key() != tree_key || location.leaf() != source {
            return Err(corrupt());
        }
    }
    Ok(slots)
}

/// Atomically relocates pre-validated raw `LeafEntry` bytes from the locked
/// level-1 source of `targets` (`DrainingSplit` or `Merging`) into its locked
/// targets.
///
/// Reads zero `VectorRecord`s and zero target `LeafEntry` absence checks; the
/// caller already protected every moved entry's source `LeafEntry` and
/// `RecordLocation`. Counts move through commutative counter adds (the source
/// loses `moved`, each target gains its share), so concurrent foreground
/// writes to the same leaves never conflict with the batch. Only touched
/// target synopses are read when `manifest.has_synopsis()`. Returns
/// `(moved, followups)` where `followups` names any `Ready` merge target whose
/// post-move view is actionable.
pub async fn relocate_raw_leaf_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    targets: &LockedTargets,
    moves: &[RawLeafDrainEntry<'_>],
) -> Result<(usize, Vec<PartitionKey>)> {
    if moves.is_empty() {
        return Ok((0, Vec::new()));
    }
    if targets.source_header.level() != 1 {
        return Err(corrupt());
    }
    let index = txn.require_manifest()?.logical_index_id();

    let mut seen_ids = BTreeSet::new();
    for entry in moves {
        if !seen_ids.insert(entry.record_id.as_ref()) {
            return Err(corrupt());
        }
    }
    drop(seen_ids);

    let moved = moves.len();
    let moved_count = u64::try_from(moved).map_err(|_| corrupt())?;
    let mut mutations = txn.mutations();
    stage_leaf_delta(
        &mut mutations,
        index,
        tree_key,
        targets.source,
        LeafCounterDelta::membership(0, moved_count, 0),
    )?;
    let (followups, expanded) =
        stage_leaf_moves(txn, &mut mutations, tree_key, targets, moves, true).await?;
    txn.protect(&expanded)?;
    txn.apply_final(mutations).await?;
    Ok((moved, followups))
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
    tree_key: &TreeKey,
    source: PartitionKey,
    children: &[PartitionKey],
) -> Result<Vec<Option<ChildEntry>>> {
    let index = txn.require_manifest()?.logical_index_id();
    let keys: Vec<LogicalKey> = children
        .iter()
        .map(|child| LogicalKey::ChildEntry {
            index,
            tree_key: tree_key.clone(),
            partition: source,
            child: *child,
        })
        .collect();
    let values = txn.batch_get_for_update(keys).await?;
    let mut slots = Vec::with_capacity(children.len());
    for value in values {
        slots.push(expect_child_entry(value)?);
    }
    Ok(slots)
}

/// Atomically moves one batch of verified `(child, entry, target)` Child
/// Entries from the locked internal source (`level > 1`) of `targets` into
/// its locked targets.
///
/// Performs zero additional reads: `targets` carries every protected
/// `Header`. Updates exact counts, `ChildDelta`s, and `child_digest`s
/// atomically, returning `(moved, followups)` where `followups` names any
/// `Ready` merge target whose post-move Header is actionable.
pub async fn relocate_child_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    targets: &LockedTargets,
    moves: Vec<(PartitionKey, ChildEntry, PartitionKey)>,
) -> Result<(usize, Vec<PartitionKey>)> {
    if moves.is_empty() {
        return Ok((0, Vec::new()));
    }
    let LockedTargets {
        source,
        source_header,
        role,
        ..
    } = *targets;
    if source_header.level() <= 1 {
        return Err(corrupt());
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();

    let mut seen_children = BTreeSet::new();
    for &(child, _, target) in &moves {
        if source == target
            || !targets.targets.contains_key(&target)
            || !seen_children.insert(child)
        {
            return Err(corrupt());
        }
    }
    drop(seen_children);

    let moved = moves.len();
    let moved_u32 = u32::try_from(moved).map_err(|_| corrupt())?;
    let mut mutations = txn.mutations();
    let mut source_removed = Vec::with_capacity(moved);
    let mut source_digest_removed = 0_u128;
    let mut target_deltas: BTreeMap<PartitionKey, (Vec<PartitionKey>, u128)> = BTreeMap::new();
    for (child, entry, target) in moves {
        let entry_digest = child_entry_digest_u128(child, entry.model());
        source_removed.push(child);
        source_digest_removed = source_digest_removed.wrapping_add(entry_digest);
        let (added, digest_added) = target_deltas.entry(target).or_default();
        added.push(child);
        *digest_added = digest_added.wrapping_add(entry_digest);
        mutations.put(
            LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: target,
                child,
            },
            PersistentValue::ChildEntry(entry),
        )?;
        mutations.delete(LogicalKey::ChildEntry {
            index,
            tree_key: tree_key.clone(),
            partition: source,
            child,
        })?;
    }

    source_removed.sort_unstable();
    let source_header =
        source_header.apply_internal_membership_commit(0, moved_u32, 0, source_digest_removed)?;
    stage_child_delta(
        &mut mutations,
        index,
        tree_key,
        source,
        source_header.cache_epoch(),
        Vec::new(),
        source_removed,
    )?;
    stage_header(&mut mutations, index, tree_key, source, source_header)?;
    let mut followups = Vec::new();
    for (target, (mut added, digest_added)) in target_deltas {
        let initial = targets.header(target).ok_or_else(corrupt)?;
        added.sort_unstable();
        let added_u32 = u32::try_from(added.len()).map_err(|_| corrupt())?;
        let updated = initial.apply_internal_membership_commit(added_u32, 0, digest_added, 0)?;
        stage_child_delta(
            &mut mutations,
            index,
            tree_key,
            target,
            updated.cache_epoch(),
            added,
            Vec::new(),
        )?;
        stage_header(&mut mutations, index, tree_key, target, updated)?;
        // A `Ready` merge target keeps its persistent hint exact across the
        // actionable boundary and is offered when left actionable.
        if role == TargetRole::Merge {
            let config = manifest.config();
            maintenance_hints::stage_transition(
                &mut mutations,
                config,
                index,
                tree_key,
                target,
                initial,
                updated,
            )?;
            if maintenance_hints::is_actionable(config, target, updated) {
                followups.push(target);
            }
        }
    }
    txn.apply_final(mutations).await?;
    Ok((moved, followups))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use bytes::Bytes;

    use crate::api::{DataType, ErrorKind, FieldSchema, IndexConfig, Metric, Value};
    use crate::search::rabitq::{LeafCenter, ValidatedRaBitQ};
    use crate::storage::WriteLogicalTxn;
    use crate::storage::backend::{AdmissionBudget, HardLimits};
    use crate::storage::keys::{self, LogicalKey, TreeKey};
    use crate::storage::test_support::{RecordingWriteTxn, id, pk};
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, LeafCenterValue, LeafCounter, LeafEntry, PartitionHeader,
        PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation, ValueCodec,
    };

    use super::{
        LockedTargets, RawLeafDrainEntry, TargetRole, read_raw_leaf_drain_candidates,
        relocate_raw_leaf_entries,
    };

    #[tokio::test]
    async fn raw_leaf_relocation_reencodes_entries_with_commutative_counts() {
        let tk = TreeKey::encode(&[], &[]).expect("empty Tree Key");
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let bud = AdmissionBudget {
            max_mutations: 128,
            max_mutation_bytes: 65_536,
            mutation_key_overhead_bytes: 0,
        };

        for with_synopsis in [false, true] {
            let mut cfg = IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_leaf_partition_entries(1, 2)
                .unwrap();
            if with_synopsis {
                cfg = cfg
                    .with_fields(vec![FieldSchema::new("score", DataType::I64).unwrap()])
                    .unwrap();
            }
            let manifest = IndexManifest::new(IndexLifecycle::Active, id(7), cfg, [3; 32]).unwrap();
            let codec = ValueCodec::for_index(&manifest);

            let make_raw_leaf = |field_val: i64| -> Bytes {
                let fields = if with_synopsis {
                    vec![Value::I64(field_val)]
                } else {
                    Vec::new()
                };
                let code = ValidatedRaBitQ::encode_origin(&[1.0_f32, 0.5_f32])
                    .unwrap()
                    .into_bytes();
                let entry = LeafEntry::new(fields, code);
                Bytes::from(codec.encode(&PersistentValue::LeafEntry(entry)).unwrap())
            };
            let put_kv =
                |raw: &mut RecordingWriteTxn, key: &LogicalKey, value: &PersistentValue| {
                    raw.insert(
                        Bytes::from(keys::encode_key(key).unwrap()),
                        Bytes::from(codec.encode_for_key(key, value).unwrap()),
                    );
                };

            let counter_key =
                |partition| Bytes::from(keys::leaf_counter_key(id(7), &tk, partition));
            let counter = |txn: &RecordingWriteTxn, partition| {
                LeafCounter::decode_raw(txn.value(&counter_key(partition)).unwrap()).unwrap()
            };
            let put_counter = |raw: &mut RecordingWriteTxn, partition, count, epoch| {
                put_kv(
                    raw,
                    &LogicalKey::LeafCounter {
                        index: id(7),
                        tree_key: tk.clone(),
                        partition,
                    },
                    &PersistentValue::LeafCounter(LeafCounter::new(count, epoch)),
                );
            };
            let put_empty_synopsis = |raw: &mut RecordingWriteTxn, partition| {
                put_kv(
                    raw,
                    &LogicalKey::Synopsis {
                        index: id(7),
                        tree_key: tk.clone(),
                        partition,
                    },
                    &PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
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
                if with_synopsis {
                    put_empty_synopsis(&mut raw, target);
                }
            }
            for (rid, raw_bytes) in [(&r1, &raw_e1), (&r2, &raw_e2)] {
                raw.insert(
                    Bytes::from(keys::leaf_entry_key(id(7), &tk, pk(1), rid).unwrap()),
                    raw_bytes.clone(),
                );
                put_kv(
                    &mut raw,
                    &LogicalKey::Location {
                        index: id(7),
                        id: rid.clone(),
                    },
                    &PersistentValue::RecordLocation(RecordLocation::new(tk.clone(), pk(1))),
                );
            }
            // Split targets carry their own LeafCenters for re-encoding.
            for target in [pk(2), pk(3)] {
                put_kv(
                    &mut raw,
                    &LogicalKey::LeafCenter {
                        index: id(7),
                        tree_key: tk.clone(),
                        partition: target,
                    },
                    &PersistentValue::LeafCenter(LeafCenterValue::new(
                        LeafCenter::quantize(&[0.5, 0.5]).unwrap(),
                    )),
                );
            }
            let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, bud);
            let ids = [r1.clone(), gone.clone(), r2.clone()];
            let targets = [pk(2), pk(2), pk(3)];
            let slots = read_raw_leaf_drain_candidates(&mut txn, &tk, pk(1), &ids)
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

            let targets = LockedTargets {
                source: pk(1),
                source_header: split_source_header,
                role: TargetRole::Split,
                targets: BTreeMap::from([(pk(2), target_header), (pk(3), target_header)]),
            };
            let (moved, followups) =
                relocate_raw_leaf_entries(&mut txn, &tk, &targets, &candidates)
                    .await
                    .expect("split raw relocate");
            assert_eq!(moved, 2);
            assert!(followups.is_empty());

            let after = txn.into_raw();
            // Beyond the candidates' entries and locations, relocation reads
            // only the targets' immutable `LeafCenter`s to re-encode (callers
            // warm them in production), never a Header or Leaf Counter.
            assert!(after.plain_reads.ends_with(&[
                Bytes::from(keys::leaf_center_key(id(7), &tk, pk(2))),
                Bytes::from(keys::leaf_center_key(id(7), &tk, pk(3))),
            ]));
            for partition in [pk(1), pk(2), pk(3)] {
                assert!(!after.plain_reads.contains(&Bytes::from(keys::header_key(
                    id(7),
                    &tk,
                    partition
                ))));
                assert!(!after.plain_reads.contains(&counter_key(partition)));
            }
            for (rid, target) in [(&r1, pk(2)), (&r2, pk(3))] {
                // The moved entry and location are fenced; counts never are.
                assert!(after.protected.contains(&Bytes::from(
                    keys::leaf_entry_key(id(7), &tk, pk(1), rid).unwrap()
                )));
                assert!(!after.protected.contains(&Bytes::from(keys::header_key(
                    id(7),
                    &tk,
                    target
                ))));
                assert!(!after.protected.contains(&counter_key(target)));
                assert!(!after.contains(&(keys::leaf_entry_key(id(7), &tk, pk(1), rid).unwrap())));
                assert_eq!(counter(&after, target), LeafCounter::new(1, 1));
            }
            let moved = after
                .value(&(keys::leaf_entry_key(id(7), &tk, pk(2), &r1).unwrap()))
                .unwrap();
            assert_eq!(moved[..moved.len() - 28], raw_e1[..raw_e1.len() - 28]);
            assert!(!after.protected.contains(&counter_key(pk(1))));
            assert_eq!(counter(&after, pk(1)), LeafCounter::new(0, 3));
            assert_eq!(
                &moved[moved.len() - 28..],
                ValidatedRaBitQ::encode(&[1.0, 0.5], &LeafCenter::quantize(&[0.5, 0.5]).unwrap())
                    .unwrap()
                    .as_bytes()
                    .as_ref()
            );
            let moved = after
                .value(&(keys::leaf_entry_key(id(7), &tk, pk(3), &r2).unwrap()))
                .unwrap();
            assert_eq!(moved[..moved.len() - 28], raw_e2[..raw_e2.len() - 28]);
            if with_synopsis {
                let synopsis_key = Bytes::from(keys::synopsis_key(id(7), &tk, pk(2)));
                // An expanded Synopsis is fenced so a concurrent expansion
                // cannot be lost.
                assert!(after.protected.contains(&synopsis_key));
                let syn = codec
                    .decode(
                        &LogicalKey::Synopsis {
                            index: id(7),
                            tree_key: tk.clone(),
                            partition: pk(2),
                        },
                        after.value(&synopsis_key).unwrap(),
                    )
                    .unwrap();
                let PersistentValue::PartitionSynopsis(syn) = syn else {
                    panic!("expected synopsis");
                };
                assert_eq!(syn.fields()[0].minimum(), Some(Value::I64(10)));
                assert_eq!(syn.fields()[0].maximum(), Some(Value::I64(10)));
            }

            // ---- Merge raw relocation (with actionable followup + hint) ----
            let mut merge_raw = RecordingWriteTxn::default();
            let merge_source_header =
                PartitionHeader::new(1, 1, 1, Some(pk(1)), PartitionTransition::Merging).unwrap();
            let merge_target_header =
                PartitionHeader::new(1, 2, 1, Some(pk(1)), PartitionTransition::Ready).unwrap();
            put_counter(&mut merge_raw, pk(4), 1, 1);
            put_counter(&mut merge_raw, pk(5), 2, 1);
            if with_synopsis {
                put_empty_synopsis(&mut merge_raw, pk(5));
            }
            merge_raw.insert(
                Bytes::from(keys::leaf_entry_key(id(7), &tk, pk(4), &r1).unwrap()),
                raw_e1.clone(),
            );
            put_kv(
                &mut merge_raw,
                &LogicalKey::Location {
                    index: id(7),
                    id: r1.clone(),
                },
                &PersistentValue::RecordLocation(RecordLocation::new(tk.clone(), pk(4))),
            );

            put_kv(
                &mut merge_raw,
                &LogicalKey::LeafCenter {
                    index: id(7),
                    tree_key: tk.clone(),
                    partition: pk(5),
                },
                &PersistentValue::LeafCenter(LeafCenterValue::new(
                    LeafCenter::quantize(&[0.5, 0.5]).unwrap(),
                )),
            );
            let mut merge_txn = WriteLogicalTxn::for_index(merge_raw, &manifest, limits, bud);
            let moves = vec![RawLeafDrainEntry {
                record_id: r1.clone(),
                raw_leaf_entry: raw_e1.clone(),
                target: pk(5),
                routing: &[1.0_f32, 0.5],
            }];
            let targets = LockedTargets {
                source: pk(4),
                source_header: merge_source_header,
                role: TargetRole::Merge,
                targets: BTreeMap::from([(pk(5), merge_target_header)]),
            };
            let (moved, followups) =
                relocate_raw_leaf_entries(&mut merge_txn, &tk, &targets, &moves)
                    .await
                    .expect("merge raw relocate");
            assert_eq!(moved, 1);
            assert_eq!(followups, vec![pk(5)]);

            let after_merge = merge_txn.into_raw();
            // Merges likewise read only the targets' immutable `LeafCenter`s
            // beyond the candidates.
            assert!(
                after_merge
                    .plain_reads
                    .ends_with(&[Bytes::from(keys::leaf_center_key(id(7), &tk, pk(5)))])
            );
            assert!(!after_merge.protected.contains(&Bytes::from(
                keys::leaf_entry_key(id(7), &tk, pk(5), &r1).unwrap()
            )));
            assert!(
                !after_merge
                    .protected
                    .contains(&Bytes::from(keys::header_key(id(7), &tk, pk(5))))
            );
            assert_eq!(counter(&after_merge, pk(4)), LeafCounter::new(0, 2));
            assert_eq!(counter(&after_merge, pk(5)), LeafCounter::new(3, 2));
            let merged = after_merge
                .value(&(keys::leaf_entry_key(id(7), &tk, pk(5), &r1).unwrap()))
                .unwrap();
            let expected =
                ValidatedRaBitQ::encode(&[1.0, 0.5], &LeafCenter::quantize(&[0.5, 0.5]).unwrap())
                    .unwrap();
            assert_eq!(&merged[merged.len() - 28..], expected.as_bytes().as_ref());
            assert_eq!(merged[..merged.len() - 28], raw_e1[..raw_e1.len() - 28]);
            assert!(after_merge.contains(&(keys::maintenance_hint_key(id(7), &tk, pk(5)))));

            // Corrupt raw LeafEntry fails closed during candidate validation.
            let mut bad_raw = RecordingWriteTxn::default();
            bad_raw.insert(
                Bytes::from(keys::leaf_entry_key(id(7), &tk, pk(1), &r1).unwrap()),
                Bytes::from_static(b"corrupt"),
            );
            let mut bad_txn = WriteLogicalTxn::for_index(bad_raw, &manifest, limits, bud);
            assert_eq!(
                read_raw_leaf_drain_candidates(&mut bad_txn, &tk, pk(1), &[r1])
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        }
    }
}
