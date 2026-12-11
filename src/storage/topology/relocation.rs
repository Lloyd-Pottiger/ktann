//! Atomic Leaf Entry and Child Entry moves over already-locked headers.
//! Membership, Record Locations, counts, epochs, and Synopses move together
//! without re-reading or re-decoding partition headers inside relocation.
//! Leaf counts and epochs move through commutative `LeafCounter` adds, so a
//! drain batch never conflicts with concurrent foreground writes to the same
//! leaves; it fences only their structure and the exact entries it moves.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, IndexConfig, LogicalIndexId, PartitionKey, Result};
use crate::search::rabitq::{self, LeafCenter, ValidatedRaBitQ};
use crate::storage::backend::WriteTxn;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafCounter, LeafCounterDelta, PartitionHeader, PartitionState,
    PartitionTransition, PersistentValue, RecordLocation, ValueCodec, child_entry_digest_u128,
    expect_child_entry, expect_leaf_center, expect_synopsis,
};
use crate::storage::{LogicalReader, MutationBuilder, WriteLogicalTxn};

use super::{
    corrupt, read_headers, stage_child_delta, stage_header, stage_leaf_delta,
    stage_marked_leaf_delta,
};

/// Already update-protected and validated leaf target metadata passed by the
/// drain driver so relocation avoids re-reading and re-decoding target headers.
#[derive(Clone, Debug)]
pub enum LockedLeafTargets {
    /// Fixed `[left, right]` `ReceivingSplit` targets with their
    /// structure-locked views (ADR 0014).
    Split([(PartitionKey, PartitionHeader); 2]),
    /// Revalidated `Ready` merge targets with their structure-locked views
    /// (ADR 0008).
    Merge(BTreeMap<PartitionKey, PartitionHeader>),
}

/// Already update-protected and validated internal target metadata passed by
/// the drain driver so relocation needs zero additional header reads.
#[derive(Clone, Debug)]
pub enum LockedChildTargets {
    /// Fixed `[left, right]` `ReceivingSplit` targets with their locked
    /// internal `Header`s.
    Split([(PartitionKey, PartitionHeader); 2]),
    /// Revalidated `Ready` merge targets with their locked internal `Header`s.
    Merge(BTreeMap<PartitionKey, PartitionHeader>),
}

/// One verified raw leaf drain entry ready for relocation without reading
/// `VectorRecord`s.
#[derive(Clone, PartialEq)]
pub struct RawLeafDrainEntry {
    /// The Record ID moved from `source` to `target`.
    pub record_id: Bytes,
    /// Validated canonical `LeafEntry` wire bytes.
    pub raw_leaf_entry: Bytes,
    /// The destination Leaf Partition chosen during snapshot routing.
    pub target: PartitionKey,
    /// The record's preprocessed routing vector from the planning snapshot,
    /// used to re-encode its code against the target's `LeafCenter`. A
    /// draining source only loses entries, so a still-present entry's
    /// snapshot vector is current.
    pub routing: Arc<[f32]>,
}

impl std::fmt::Debug for RawLeafDrainEntry {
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
) -> Result<Arc<[f32]>> {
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
    Ok(Arc::from(
        manifest.vector_kernel()?.preprocess(record.vector())?,
    ))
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
pub(super) fn reencode_leaf_entry(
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

/// Stages one raw leaf entry move: writes `encoded` (the entry re-encoded for
/// its target) to `target`, repoints `RecordLocation`, and deletes the
/// source entry unless the caller clears the whole retiring source prefix
/// instead.
pub(super) fn stage_raw_leaf_move(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    source: PartitionKey,
    entry: &RawLeafDrainEntry,
    encoded: Bytes,
    delete_source_entry: bool,
) -> Result<()> {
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

/// Stages one `Ready` internal merge target's updated `Header`, updates its
/// persistent `MaintenanceHint` across the actionable boundary, and appends
/// `target` to `followups` when its post-move Header is actionable.
#[expect(
    clippy::too_many_arguments,
    reason = "internal merge target commit helper taking identity, header pair, and followup sink"
)]
fn stage_merge_target_header(
    mutations: &mut MutationBuilder<'_>,
    config: &IndexConfig,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    target: PartitionKey,
    initial: PartitionHeader,
    updated: PartitionHeader,
    followups: &mut Vec<PartitionKey>,
) -> Result<()> {
    stage_header(mutations, index, tree_key, target, updated)?;
    maintenance_hints::stage_transition(
        mutations, config, index, tree_key, target, initial, updated,
    )?;
    if maintenance_hints::is_actionable(config, target, updated) {
        followups.push(target);
    }
    Ok(())
}

/// Reads every distinct `target` view at `level` from the snapshot without
/// protecting it, returning the views for relocation.
///
/// A target that left `Ready`, or vanished through its own completed merge,
/// returns `Ok(None)` so the caller can reselect targets or fall back; a
/// level mismatch is Corruption. A caller that commits a relocation protects
/// every returned target's structural `Header` (see [`lock_ready_targets`]).
pub(super) async fn read_ready_targets<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    level: u32,
    targets: &[PartitionKey],
) -> Result<Option<BTreeMap<PartitionKey, PartitionHeader>>> {
    let mut targets = targets.to_vec();
    targets.sort_unstable();
    targets.dedup();
    if targets.is_empty() {
        return Ok(Some(BTreeMap::new()));
    }
    let headers = read_headers(reader, manifest.logical_index_id(), tree_key, &targets).await?;
    let mut ready = BTreeMap::new();
    for (target, header) in targets.into_iter().zip(headers) {
        let Some(header) = header else {
            return Ok(None);
        };
        if header.level() != level {
            return Err(corrupt());
        }
        if header.state() != PartitionState::Ready {
            return Ok(None);
        }
        ready.insert(target, header);
    }
    Ok(Some(ready))
}

/// The structural `Header` keys that fence relocation into `targets`.
pub(super) fn target_header_keys<'a>(
    index: LogicalIndexId,
    tree_key: &'a TreeKey,
    targets: impl IntoIterator<Item = &'a PartitionKey> + 'a,
) -> impl Iterator<Item = LogicalKey> + 'a {
    targets
        .into_iter()
        .map(move |&partition| LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition,
        })
}

/// Reads targets like `read_ready_targets`, then protects each returned
/// target's structural `Header` so a concurrent target transition aborts the
/// relocation. Internal targets carry their complete authority in that
/// `Header`, which internal relocation rewrites.
pub async fn lock_ready_targets<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    level: u32,
    targets: &[PartitionKey],
) -> Result<Option<BTreeMap<PartitionKey, PartitionHeader>>> {
    let manifest = txn.require_manifest()?;
    let Some(ready) = read_ready_targets(txn, manifest, tree_key, level, targets).await? else {
        return Ok(None);
    };
    let keys: Vec<LogicalKey> =
        target_header_keys(manifest.logical_index_id(), tree_key, ready.keys()).collect();
    txn.protect(&keys)?;
    Ok(Some(ready))
}

/// Stages verbatim moves of raw leaf entries from `source` into
/// [`read_ready_targets`] `Ready` merge targets: every target `LeafEntry` and
/// repointed `RecordLocation` (deleting source entries when
/// `delete_source_entries`), plus each touched target's counter add,
/// `MaintenanceHint`, and widened `Synopsis`. The source counter and every
/// protection are the caller's responsibility.
///
/// Returns the touched targets whose post-move view is actionable and the
/// expanded `Synopsis` keys the caller must protect before applying.
pub(super) async fn stage_merge_leaf_moves<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    tree_key: &TreeKey,
    source: PartitionKey,
    locked_targets: &BTreeMap<PartitionKey, PartitionHeader>,
    moves: &[RawLeafDrainEntry],
    delete_source_entries: bool,
) -> Result<(Vec<PartitionKey>, Vec<LogicalKey>)> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let mut moved: BTreeMap<PartitionKey, u64> = BTreeMap::new();
    for entry in moves {
        if entry.target == source || !locked_targets.contains_key(&entry.target) {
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
        let encoded = reencode_leaf_entry(manifest, &entry.raw_leaf_entry, &entry.routing, center)?;
        stage_raw_leaf_move(
            mutations,
            index,
            tree_key,
            source,
            entry,
            encoded,
            delete_source_entries,
        )?;
    }

    let mut followups = Vec::new();
    for (target, count) in moved {
        let delta = LeafCounterDelta::membership(count, 0, 0);
        // A `Ready` merge target also accepts concurrent foreground writes.
        stage_marked_leaf_delta(mutations, index, tree_key, target, delta)?;
        let before = *locked_targets.get(&target).ok_or_else(corrupt)?;
        let after = after_leaf_delta(before, delta)?;
        if maintenance_hints::is_actionable(manifest.config(), target, after) {
            followups.push(target);
        }
    }
    let expanded = stage_changed_synopses(mutations, index, tree_key, synopses)?;
    Ok((followups, expanded))
}

/// Returns a leaf `view` after applying `delta`, as observed from its snapshot.
fn after_leaf_delta(view: PartitionHeader, delta: LeafCounterDelta) -> Result<PartitionHeader> {
    let counter =
        LeafCounter::new(u64::from(view.entry_count()), view.cache_epoch()).apply(delta)?;
    view.leaf_header()?.with_counter(counter)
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

/// Atomically relocates pre-validated raw `LeafEntry` bytes from a
/// structure-locked level-1 source (`DrainingSplit` or `Merging`) into its
/// structure-locked targets.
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
    source: PartitionKey,
    source_header: PartitionHeader,
    targets: LockedLeafTargets,
    moves: Vec<RawLeafDrainEntry>,
) -> Result<(usize, Vec<PartitionKey>)> {
    if moves.is_empty() {
        return Ok((0, Vec::new()));
    }
    if source_header.level() != 1 {
        return Err(corrupt());
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();

    let mut seen_ids = BTreeSet::new();
    for entry in &moves {
        if source == entry.target || !seen_ids.insert(entry.record_id.as_ref()) {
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
        source,
        LeafCounterDelta::membership(0, moved_count, 0),
    )?;
    let followups = match targets {
        LockedLeafTargets::Split([(left, left_header), (right, right_header)]) => {
            let PartitionTransition::DrainingSplit { left: l, right: r } =
                source_header.transition()
            else {
                return Err(corrupt());
            };
            let receiving = PartitionTransition::ReceivingSplit { source };
            if left != l
                || right != r
                || left_header.level() != 1
                || right_header.level() != 1
                || left_header.transition() != receiving
                || right_header.transition() != receiving
            {
                return Err(corrupt());
            }
            let mut counts = [0_u64; 2];
            for entry in &moves {
                if entry.target == left {
                    counts[0] += 1;
                } else if entry.target == right {
                    counts[1] += 1;
                } else {
                    return Err(corrupt());
                }
            }
            let touched = [left, right]
                .into_iter()
                .zip(counts)
                .filter(|&(_, count)| count > 0);
            let mut synopses =
                read_target_synopses(txn, manifest, tree_key, touched.clone().map(|(t, _)| t))
                    .await?;
            // Every moved code is re-encoded against its target's `LeafCenter`.
            let centers =
                read_leaf_centers(txn, index, tree_key, touched.clone().map(|(t, _)| t)).await?;
            let codec = ValueCodec::for_index(manifest);
            let mut fields_buf = Vec::new();
            for entry in &moves {
                if let Some((synopsis, changed)) = synopses.get_mut(&entry.target) {
                    codec.decode_leaf_fields_into(&entry.raw_leaf_entry, &mut fields_buf)?;
                    *changed |= synopsis.expand_validated(manifest, &fields_buf);
                }
                let center = centers.get(&entry.target).ok_or_else(corrupt)?;
                let encoded =
                    reencode_leaf_entry(manifest, &entry.raw_leaf_entry, &entry.routing, center)?;
                stage_raw_leaf_move(
                    &mut mutations,
                    index,
                    tree_key,
                    source,
                    entry,
                    encoded,
                    true,
                )?;
            }
            for (target, count) in touched {
                stage_leaf_delta(
                    &mut mutations,
                    index,
                    tree_key,
                    target,
                    LeafCounterDelta::membership(count, 0, 0),
                )?;
            }
            let expanded = stage_changed_synopses(&mut mutations, index, tree_key, synopses)?;
            txn.protect(&expanded)?;
            Vec::new()
        }
        LockedLeafTargets::Merge(locked_targets) => {
            if !matches!(source_header.transition(), PartitionTransition::Merging) {
                return Err(corrupt());
            }
            let (followups, expanded) = stage_merge_leaf_moves(
                txn,
                &mut mutations,
                tree_key,
                source,
                &locked_targets,
                &moves,
                true,
            )
            .await?;
            txn.protect(&expanded)?;
            followups
        }
    };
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
/// Entries from a locked internal source (`level > 1`) into its locked targets.
///
/// Performs zero additional reads: the caller already update-protected
/// `source_header` and `targets`. Updates exact counts, `ChildDelta`s, and
/// `child_digest`s atomically, returning `(moved, followups)` where `followups`
/// names any `Ready` merge target whose post-move Header is actionable.
pub async fn relocate_child_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_header: PartitionHeader,
    targets: LockedChildTargets,
    moves: Vec<(PartitionKey, ChildEntry, PartitionKey)>,
) -> Result<(usize, Vec<PartitionKey>)> {
    if moves.is_empty() {
        return Ok((0, Vec::new()));
    }
    let level = source_header.level();
    if level <= 1 {
        return Err(corrupt());
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();

    let mut seen_children = BTreeSet::new();
    for &(child, _, target) in &moves {
        if source == target || !seen_children.insert(child) {
            return Err(corrupt());
        }
    }
    drop(seen_children);

    let (is_merge, target_headers): (bool, BTreeMap<PartitionKey, PartitionHeader>) = match targets
    {
        LockedChildTargets::Split([(left, left_header), (right, right_header)]) => {
            let PartitionTransition::DrainingSplit { left: l, right: r } =
                source_header.transition()
            else {
                return Err(corrupt());
            };
            if left != l || right != r {
                return Err(corrupt());
            }
            for header in [left_header, right_header] {
                if header.level() != level
                    || !matches!(
                        header.transition(),
                        PartitionTransition::ReceivingSplit { source: s } if s == source
                    )
                {
                    return Err(corrupt());
                }
            }
            let mut map = BTreeMap::new();
            for &(_, _, target) in &moves {
                if target == left {
                    map.insert(left, left_header);
                } else if target == right {
                    map.insert(right, right_header);
                } else {
                    return Err(corrupt());
                }
            }
            (false, map)
        }
        LockedChildTargets::Merge(locked_targets) => {
            if !matches!(source_header.transition(), PartitionTransition::Merging) {
                return Err(corrupt());
            }
            let mut map = BTreeMap::new();
            for &(_, _, target) in &moves {
                if let Entry::Vacant(slot) = map.entry(target) {
                    let &header = locked_targets.get(&target).ok_or_else(corrupt)?;
                    if header.level() != level || header.state() != PartitionState::Ready {
                        return Err(corrupt());
                    }
                    slot.insert(header);
                }
            }
            (true, map)
        }
    };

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
    for (target, initial) in target_headers {
        let (mut added, digest_added) = target_deltas.remove(&target).ok_or_else(corrupt)?;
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
        if is_merge {
            stage_merge_target_header(
                &mut mutations,
                manifest.config(),
                index,
                tree_key,
                target,
                initial,
                updated,
                &mut followups,
            )?;
        } else {
            stage_header(&mut mutations, index, tree_key, target, updated)?;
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
    use crate::storage::test_support::{id, pk};
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, LeafCenterValue, LeafCounter, LeafEntry, PartitionHeader,
        PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation, ValueCodec,
    };

    use super::{
        LockedLeafTargets, RawLeafDrainEntry, read_raw_leaf_drain_candidates,
        relocate_raw_leaf_entries,
    };

    #[derive(Default)]
    struct RawRelocTxn {
        data: BTreeMap<Bytes, Bytes>,
        protected: Vec<Bytes>,
        plain_reads: Vec<Bytes>,
    }

    impl crate::storage::backend::ReadOps for RawRelocTxn {
        async fn get(&mut self, key: Bytes) -> crate::api::Result<Option<Bytes>> {
            self.plain_reads.push(key.clone());
            Ok(self.data.get(&key).cloned())
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> crate::api::Result<Vec<Option<Bytes>>> {
            self.plain_reads.extend(keys.iter().cloned());
            Ok(keys.iter().map(|k| self.data.get(k).cloned()).collect())
        }

        async fn scan(
            &mut self,
            _: &crate::storage::keys::KeyRange,
            _: crate::storage::backend::ScanLimits,
        ) -> crate::api::Result<crate::storage::backend::ScanPage> {
            unreachable!()
        }

        async fn batch_scan(
            &mut self,
            _: &[crate::storage::keys::KeyRange],
            _: crate::storage::backend::ScanLimits,
        ) -> crate::api::Result<Vec<crate::storage::backend::ScanPage>> {
            unreachable!()
        }
    }

    impl crate::storage::backend::WriteTxn for RawRelocTxn {
        fn protect(&mut self, keys: &[Bytes]) -> crate::api::Result<()> {
            self.protected.extend(keys.iter().cloned());
            Ok(())
        }

        async fn put(&mut self, key: Bytes, value: Bytes) -> crate::api::Result<()> {
            self.data.insert(key, value);
            Ok(())
        }

        async fn delete(&mut self, key: Bytes) -> crate::api::Result<()> {
            self.data.remove(&key);
            Ok(())
        }

        async fn batch_mutate(
            &mut self,
            mutations: Vec<crate::storage::backend::Mutation>,
        ) -> crate::api::Result<()> {
            for m in mutations {
                match m {
                    crate::storage::backend::Mutation::Put { key, value } => {
                        self.data.insert(key, value);
                    }
                    crate::storage::backend::Mutation::Delete { key } => {
                        self.data.remove(&key);
                    }
                    crate::storage::backend::Mutation::Add { key, operand } => {
                        let sum = crate::storage::backend::add_le(
                            self.data.get(&key).map(Bytes::as_ref),
                            &operand,
                        );
                        self.data.insert(key, sum);
                    }
                }
            }
            Ok(())
        }

        async fn clear_range(
            &mut self,
            _: &crate::storage::keys::KeyRange,
        ) -> crate::api::Result<()> {
            unreachable!()
        }

        async fn commit_with(
            self,
            start: crate::storage::backend::CommitStart,
        ) -> crate::api::Result<()> {
            start.begin()
        }

        async fn rollback(self) {}
    }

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
            let put_kv = |raw: &mut RawRelocTxn, key: &LogicalKey, value: &PersistentValue| {
                raw.data.insert(
                    Bytes::from(keys::encode_key(key).unwrap()),
                    Bytes::from(codec.encode_for_key(key, value).unwrap()),
                );
            };

            let counter_key =
                |partition| Bytes::from(keys::leaf_counter_key(id(7), &tk, partition));
            let counter = |data: &BTreeMap<Bytes, Bytes>, partition| {
                LeafCounter::decode_raw(data.get(&counter_key(partition)).unwrap().clone()).unwrap()
            };
            let put_counter = |raw: &mut RawRelocTxn, partition, count, epoch| {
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
            let put_empty_synopsis = |raw: &mut RawRelocTxn, partition| {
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
            let mut raw = RawRelocTxn::default();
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
                raw.data.insert(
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
                        routing: std::sync::Arc::from([1.0_f32, 0.5]),
                    })
                })
                .collect();

            let (moved, followups) = relocate_raw_leaf_entries(
                &mut txn,
                &tk,
                pk(1),
                split_source_header,
                LockedLeafTargets::Split([(pk(2), target_header), (pk(3), target_header)]),
                candidates,
            )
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
                assert!(!after.data.contains_key(&Bytes::from(
                    keys::leaf_entry_key(id(7), &tk, pk(1), rid).unwrap()
                )));
                assert_eq!(counter(&after.data, target), LeafCounter::new(1, 1));
            }
            let moved = after
                .data
                .get(&Bytes::from(
                    keys::leaf_entry_key(id(7), &tk, pk(2), &r1).unwrap(),
                ))
                .unwrap();
            assert_eq!(moved[..moved.len() - 28], raw_e1[..raw_e1.len() - 28]);
            assert!(!after.protected.contains(&counter_key(pk(1))));
            assert_eq!(counter(&after.data, pk(1)), LeafCounter::new(0, 3));
            assert_eq!(
                &moved[moved.len() - 28..],
                ValidatedRaBitQ::encode(&[1.0, 0.5], &LeafCenter::quantize(&[0.5, 0.5]).unwrap())
                    .unwrap()
                    .as_bytes()
                    .as_ref()
            );
            let moved = after
                .data
                .get(&Bytes::from(
                    keys::leaf_entry_key(id(7), &tk, pk(3), &r2).unwrap(),
                ))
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
                        after.data.get(&synopsis_key).unwrap().clone(),
                    )
                    .unwrap();
                let PersistentValue::PartitionSynopsis(syn) = syn else {
                    panic!("expected synopsis");
                };
                assert_eq!(syn.fields()[0].minimum(), Some(Value::I64(10)));
                assert_eq!(syn.fields()[0].maximum(), Some(Value::I64(10)));
            }

            // ---- Merge raw relocation (with actionable followup + hint) ----
            let mut merge_raw = RawRelocTxn::default();
            let merge_source_header =
                PartitionHeader::new(1, 1, 1, Some(pk(1)), PartitionTransition::Merging).unwrap();
            let merge_target_header =
                PartitionHeader::new(1, 2, 1, Some(pk(1)), PartitionTransition::Ready).unwrap();
            put_counter(&mut merge_raw, pk(4), 1, 1);
            put_counter(&mut merge_raw, pk(5), 2, 1);
            if with_synopsis {
                put_empty_synopsis(&mut merge_raw, pk(5));
            }
            merge_raw.data.insert(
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
                routing: std::sync::Arc::from([1.0_f32, 0.5]),
            }];
            let (moved, followups) = relocate_raw_leaf_entries(
                &mut merge_txn,
                &tk,
                pk(4),
                merge_source_header,
                LockedLeafTargets::Merge(BTreeMap::from([(pk(5), merge_target_header)])),
                moves,
            )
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
            assert_eq!(counter(&after_merge.data, pk(4)), LeafCounter::new(0, 2));
            assert_eq!(counter(&after_merge.data, pk(5)), LeafCounter::new(3, 2));
            let merged = after_merge
                .data
                .get(&Bytes::from(
                    keys::leaf_entry_key(id(7), &tk, pk(5), &r1).unwrap(),
                ))
                .unwrap();
            let expected =
                ValidatedRaBitQ::encode(&[1.0, 0.5], &LeafCenter::quantize(&[0.5, 0.5]).unwrap())
                    .unwrap();
            assert_eq!(&merged[merged.len() - 28..], expected.as_bytes().as_ref());
            assert_eq!(merged[..merged.len() - 28], raw_e1[..raw_e1.len() - 28]);
            assert!(
                after_merge
                    .data
                    .contains_key(&Bytes::from(keys::maintenance_hint_key(id(7), &tk, pk(5))))
            );

            // Corrupt raw LeafEntry fails closed during candidate validation.
            let mut bad_raw = RawRelocTxn::default();
            bad_raw.data.insert(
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
