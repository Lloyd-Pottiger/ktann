//! Atomic Leaf Entry and Child Entry moves with bounded transaction admission.
//! Membership, Record Locations, counts, epochs, and Synopses move together.

use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::storage::backend::{AdmissionBudget, WriteTxn};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::membership::{added_entry, removed_entry};
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionState, PartitionTransition, PersistentValue,
    RecordLocation, ValueCodec, expect_child_entry, expect_drain_header, expect_header,
    expect_state, expect_synopsis, leaf_relocation_value_sizes,
};
use crate::storage::{MutationBuilder, WriteLogicalTxn};

use super::corrupt;

/// The structural movement protocol one entry-relocation batch runs under.
///
/// Both state machines move entries with the same atomic insert/delete,
/// exact-count, cache-epoch, and Record Location rules; they differ only in
/// the source and target states a move is legal between.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Movement {
    /// A `DrainingSplit` source draining into its two persisted
    /// `ReceivingSplit` targets (ADR 0014).
    Split,
    /// A `Merging` source draining into per-batch reselected `Ready` targets
    /// (ADR 0008).
    Merge,
}

impl Movement {
    /// The only source state a move under this protocol is legal from.
    fn source_state(self) -> PartitionState {
        match self {
            Self::Split => PartitionState::DrainingSplit,
            Self::Merge => PartitionState::Merging,
        }
    }

    /// The only target state a move under this protocol is legal into.
    fn target_state(self) -> PartitionState {
        match self {
            Self::Split => PartitionState::ReceivingSplit,
            Self::Merge => PartitionState::Ready,
        }
    }
}

/// Returns the largest safe single-source leaf relocation batch for one Backend budget.
///
/// The bound charges exact codec sizes for the current Manifest and Tree Key,
/// the Backend adapter's per-key physical overhead, and the worst target
/// distribution for the movement protocol. A split may touch both persisted
/// targets; a merge may route every entry to a different Ready target.
pub(crate) fn leaf_relocation_batch_limit(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    movement: Movement,
    budget: AdmissionBudget,
) -> Result<usize> {
    let charge = LeafRelocationCharge::new(manifest, tree_key, budget.mutation_key_overhead_bytes)?;
    let mut high = budget.max_mutations.saturating_sub(1) / 3;
    if high == 0 || !charge.fits(1, movement, budget) {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }

    // The charge is monotonic in entry count, including the split's second
    // target at entry two, so binary search finds the exact joint count/byte
    // bound without iterating once per admissible entry.
    let mut low = 1_usize;
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if charge.fits(middle, movement, budget) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    Ok(low)
}

/// Worst-case physical mutation-byte charges for one leaf relocation.
struct LeafRelocationCharge {
    source_header: usize,
    entry: usize,
    split_target: usize,
    ready_target: usize,
    split_target_mutations: usize,
    merge_target_mutations: usize,
}

impl LeafRelocationCharge {
    /// Precomputes conservative relocation costs, including adapter overhead for every physical mutation.
    fn new(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        mutation_key_overhead_bytes: usize,
    ) -> Result<Self> {
        let values = leaf_relocation_value_sizes(manifest, tree_key)?;
        let leaf_key = keys::maximum_leaf_entry_key_len(tree_key);
        let metadata_key = keys::partition_metadata_key_len(tree_key);
        let hint_key = keys::maintenance_hint_key_len(tree_key);
        let location_key = keys::maximum_location_key_len();
        let mutation = |key: usize, value: usize| {
            key.checked_add(value)
                .and_then(|bytes| bytes.checked_add(mutation_key_overhead_bytes))
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
        };
        let source_header = mutation(metadata_key, values.partition_header)?;
        let location = mutation(location_key, values.record_location)?;
        let entry = mutation(leaf_key, values.leaf_entry)?
            .checked_add(mutation(leaf_key, 0)?)
            .and_then(|bytes| bytes.checked_add(location))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let (synopsis, split_target_mutations) = if manifest.has_synopsis() {
            (mutation(metadata_key, values.partition_synopsis)?, 2)
        } else {
            (0, 1)
        };
        let split_target = mutation(metadata_key, values.drain_header)?
            .checked_add(synopsis)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        // A merge target is Ready and may cross an actionable threshold,
        // adding one zero-value MaintenanceHint put or delete.
        let ready_hint = mutation(hint_key, 0)?;
        let ready_target = mutation(metadata_key, values.partition_header)?
            .checked_add(synopsis)
            .and_then(|bytes| bytes.checked_add(ready_hint))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        Ok(Self {
            source_header,
            entry,
            split_target,
            ready_target,
            split_target_mutations,
            merge_target_mutations: split_target_mutations + 1,
        })
    }

    fn size(&self, entries: usize, movement: Movement) -> Option<(usize, usize)> {
        let (targets, target_bytes, target_mutations) = match movement {
            Movement::Split => (
                entries.min(2),
                self.split_target,
                self.split_target_mutations,
            ),
            Movement::Merge => (entries, self.ready_target, self.merge_target_mutations),
        };
        let mutations = entries
            .checked_mul(3)
            .and_then(|count| targets.checked_mul(target_mutations)?.checked_add(count))
            .and_then(|count| count.checked_add(1))?;
        let bytes = entries
            .checked_mul(self.entry)
            .and_then(|bytes| targets.checked_mul(target_bytes)?.checked_add(bytes))
            .and_then(|bytes| bytes.checked_add(self.source_header))?;
        Some((mutations, bytes))
    }

    fn fits(&self, entries: usize, movement: Movement, budget: AdmissionBudget) -> bool {
        matches!(
            self.size(entries, movement),
            Some((mutations, bytes))
                if mutations <= budget.max_mutations && bytes <= budget.max_mutation_bytes
        )
    }
}

/// Stages one verbatim raw leaf entry move without re-encoding the `LeafEntry`
/// payload: writes `raw_leaf_entry` directly to `target`, deletes the source
/// entry, and repoints `RecordLocation`.
fn stage_raw_leaf_move(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    source: PartitionKey,
    entry: RawLeafDrainEntry,
) -> Result<()> {
    let id = entry.record_id;
    let target = entry.target;
    mutations.put_raw_validated(
        LogicalKey::LeafEntry {
            index,
            tree_key: tree_key.clone(),
            partition: target,
            id: id.clone(),
        },
        entry.raw_leaf_entry,
    )?;
    mutations.delete(LogicalKey::LeafEntry {
        index,
        tree_key: tree_key.clone(),
        partition: source,
        id: id.clone(),
    })?;
    mutations.put(
        LogicalKey::Location { index, id },
        PersistentValue::RecordLocation(RecordLocation::new(tree_key.clone(), target)),
    )
}

/// One verified raw leaf drain entry ready for verbatim relocation without
/// reading `VectorRecord`s or decoding/re-encoding `LeafEntry` RaBitQ payloads.
#[derive(Clone, Eq, PartialEq)]
pub struct RawLeafDrainEntry {
    /// The Record ID moved from `source` to `target`.
    pub record_id: Bytes,
    /// Validated canonical `LeafEntry` wire bytes copied verbatim to `target`.
    pub raw_leaf_entry: Bytes,
    /// The destination Leaf Partition chosen during snapshot routing.
    pub target: PartitionKey,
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

/// Re-reads one batch of planned `(record_id, target)` leaf drain entries
/// inside the drain write transaction without reading `VectorRecord`s.
///
/// Update-protects each source `LeafEntry` (raw) and, for present entries, its
/// `RecordLocation`. Entries removed concurrently by a committed foreground
/// mutation are skipped cleanly; present raw entries are validated zero-alloc
/// against the bound Manifest and verified to still belong to `(tree_key,
/// source)`.
pub async fn read_raw_leaf_drain_candidates<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    planned: &[(Bytes, PartitionKey)],
) -> Result<Vec<RawLeafDrainEntry>> {
    if planned.is_empty() {
        return Ok(Vec::new());
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let entry_keys: Vec<LogicalKey> = planned
        .iter()
        .map(|(id, _)| LogicalKey::LeafEntry {
            index,
            tree_key: tree_key.clone(),
            partition: source,
            id: id.clone(),
        })
        .collect();
    let mut raw_entries = txn.batch_get_raw_for_update(entry_keys).await?.into_iter();
    let mut present: Vec<(Bytes, Bytes, PartitionKey)> = Vec::new();
    for (id, target) in planned {
        let Some(entry_value) = raw_entries.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        if let Some(raw_leaf_entry) = entry_value {
            codec.validate_leaf_entry(id, &raw_leaf_entry)?;
            present.push((id.clone(), raw_leaf_entry, *target));
        }
    }
    if present.is_empty() {
        return Ok(Vec::new());
    }

    let location_keys: Vec<LogicalKey> = present
        .iter()
        .map(|(id, _, _)| LogicalKey::Location {
            index,
            id: id.clone(),
        })
        .collect();
    let mut raw_locations = txn
        .batch_get_raw_for_update(location_keys)
        .await?
        .into_iter();
    let mut verified = Vec::with_capacity(present.len());
    for (record_id, raw_leaf_entry, target) in present {
        let Some(location_bytes) = raw_locations.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let location = codec.decode_record_location(location_bytes.ok_or_else(corrupt)?)?;
        if location.tree_key() != tree_key || location.leaf() != source {
            return Err(corrupt());
        }
        verified.push(RawLeafDrainEntry {
            record_id,
            raw_leaf_entry,
            target,
        });
    }
    Ok(verified)
}

/// Atomically relocates pre-validated raw `LeafEntry` bytes from `source` to
/// their chosen targets, reading zero `VectorRecord`s and performing zero
/// target-entry absence checks.
///
/// Copies each `raw_leaf_entry` verbatim via `put_raw_validated` and decodes
/// non-Tree-Key fields via [`ValueCodec::decode_leaf_fields_into`] only when
/// `manifest.has_synopsis()`. Returns `(moved, followups)` where `followups`
/// names any `Ready` merge target whose post-move Header is actionable.
pub async fn relocate_raw_leaf_entries_with_followups<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    moves: Vec<RawLeafDrainEntry>,
    movement: Movement,
) -> Result<(usize, Vec<PartitionKey>)> {
    if moves.is_empty() {
        return Ok((0, Vec::new()));
    }
    if movement == Movement::Split {
        let moved = relocate_split_raw_leaf_entries(txn, tree_key, source, moves).await?;
        return Ok((moved, Vec::new()));
    }

    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let mut seen_ids = BTreeSet::new();
    let mut targets = BTreeSet::new();
    for entry in &moves {
        if source == entry.target || !seen_ids.insert(entry.record_id.as_ref()) {
            return Err(corrupt());
        }
        targets.insert(entry.target);
    }
    drop(seen_ids);

    let has_synopsis = manifest.has_synopsis();
    let mut read_keys =
        Vec::with_capacity(1 + targets.len() + if has_synopsis { targets.len() } else { 0 });
    read_keys.push(LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition: source,
    });
    for &target in &targets {
        read_keys.push(LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: target,
        });
    }
    if has_synopsis {
        for &target in &targets {
            read_keys.push(LogicalKey::Synopsis {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            });
        }
    }

    let mut values = txn.batch_get_for_update(read_keys).await?.into_iter();
    let Some(source_value) = values.next() else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let mut source_header = expect_header(source_value)?.ok_or_else(corrupt)?;
    if source_header.level() != 1 || source_header.state() != PartitionState::Merging {
        return Err(corrupt());
    }

    let mut target_headers = BTreeMap::new();
    let mut initial_target_headers = BTreeMap::new();
    for &target in &targets {
        let Some(value) = values.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let header = expect_header(value)?.ok_or_else(corrupt)?;
        if header.level() != 1 || header.state() != PartitionState::Ready {
            return Err(corrupt());
        }
        initial_target_headers.insert(target, header);
        target_headers.insert(target, header);
    }
    let mut synopses = BTreeMap::new();
    if has_synopsis {
        for &target in &targets {
            let Some(value) = values.next() else {
                return Err(Error::new(ErrorKind::Backend));
            };
            synopses.insert(
                target,
                (expect_synopsis(value)?.ok_or_else(corrupt)?, false),
            );
        }
    }

    let codec = ValueCodec::for_index(manifest);
    let mut fields_buf = Vec::new();
    let moved = moves.len();
    let mut mutations = txn.mutations();
    for entry in moves {
        source_header = removed_entry(source_header)?;
        let target_header = target_headers
            .get_mut(&entry.target)
            .expect("target collected from moves");
        *target_header = added_entry(*target_header)?;
        if has_synopsis {
            codec.decode_leaf_fields_into(&entry.raw_leaf_entry, &mut fields_buf)?;
            let (synopsis, changed) = synopses
                .get_mut(&entry.target)
                .expect("target collected from moves");
            *changed |= synopsis.expand_validated(manifest, &fields_buf);
        }
        stage_raw_leaf_move(&mut mutations, index, tree_key, source, entry)?;
    }

    mutations.put(
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: source,
        },
        PersistentValue::PartitionHeader(source_header),
    )?;
    let mut followups = Vec::new();
    for (target, header) in target_headers {
        mutations.put(
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            },
            PersistentValue::PartitionHeader(header),
        )?;
        let initial = initial_target_headers[&target];
        maintenance_hints::stage_transition(
            &mut mutations,
            manifest.config(),
            index,
            tree_key,
            target,
            initial,
            header,
        )?;
        if maintenance_hints::is_actionable(manifest.config(), target, header) {
            followups.push(target);
        }
    }
    for (target, (synopsis, changed)) in synopses {
        if changed {
            mutations.put(
                LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                },
                PersistentValue::PartitionSynopsis(synopsis),
            )?;
        }
    }
    txn.apply_final(mutations).await?;
    Ok((moved, followups))
}

/// Atomically moves pre-validated raw `LeafEntry` bytes from one
/// `DrainingSplit` leaf into its `ReceivingSplit` targets using only their
/// `DrainHeader` (and `DrainSynopsis` when synopsis-tracked) sidecar keys.
///
/// Reads zero `VectorRecord`s, zero target `Header`/`Synopsis` keys, and zero
/// target `LeafEntry` absence checks, and copies `raw_leaf_entry` verbatim via
/// `put_raw_validated`.
pub async fn relocate_split_raw_leaf_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    moves: Vec<RawLeafDrainEntry>,
) -> Result<usize> {
    if moves.is_empty() {
        return Ok(0);
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let mut seen_ids = BTreeSet::new();
    let mut targets = BTreeSet::new();
    for entry in &moves {
        if source == entry.target || !seen_ids.insert(entry.record_id.as_ref()) {
            return Err(corrupt());
        }
        targets.insert(entry.target);
    }
    drop(seen_ids);

    let has_synopsis = manifest.has_synopsis();
    let per_target_reads = if has_synopsis { 3 } else { 2 };
    let mut read_keys = Vec::with_capacity(1 + targets.len() * per_target_reads);
    read_keys.push(LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition: source,
    });
    for &target in &targets {
        read_keys.push(LogicalKey::State {
            index,
            tree_key: tree_key.clone(),
            partition: target,
        });
        read_keys.push(LogicalKey::DrainHeader {
            index,
            tree_key: tree_key.clone(),
            partition: target,
        });
        if has_synopsis {
            read_keys.push(LogicalKey::DrainSynopsis {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            });
        }
    }

    let mut values = txn.batch_get_for_update(read_keys).await?.into_iter();
    let Some(source_value) = values.next() else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let mut source_header = expect_header(source_value)?.ok_or_else(corrupt)?;
    if source_header.level() != 1 || source_header.state() != PartitionState::DrainingSplit {
        return Err(corrupt());
    }

    let mut drain_headers = BTreeMap::new();
    let mut drain_synopses = BTreeMap::new();
    for &target in &targets {
        let (Some(state_value), Some(drain_header_value)) = (values.next(), values.next()) else {
            return Err(Error::new(ErrorKind::Backend));
        };
        match expect_state(state_value)?.ok_or_else(corrupt)? {
            PartitionTransition::ReceivingSplit { source: s, .. } if s == source => {}
            _ => return Err(corrupt()),
        }
        let drain_header = expect_drain_header(drain_header_value)?.ok_or_else(corrupt)?;
        drain_headers.insert(target, drain_header);
        if has_synopsis {
            let Some(drain_synopsis_value) = values.next() else {
                return Err(Error::new(ErrorKind::Backend));
            };
            let drain_synopsis = expect_synopsis(drain_synopsis_value)?.ok_or_else(corrupt)?;
            drain_synopses.insert(target, (drain_synopsis, false));
        }
    }

    let codec = ValueCodec::for_index(manifest);
    let mut fields_buf = Vec::new();
    let moved = moves.len();
    let mut mutations = txn.mutations();
    for entry in moves {
        source_header = removed_entry(source_header)?;
        let drain_header = drain_headers
            .get_mut(&entry.target)
            .expect("target collected from moves");
        *drain_header = drain_header.added_entry()?;
        if has_synopsis {
            codec.decode_leaf_fields_into(&entry.raw_leaf_entry, &mut fields_buf)?;
            let (drain_synopsis, changed) = drain_synopses
                .get_mut(&entry.target)
                .expect("target collected from moves");
            *changed |= drain_synopsis.expand_validated(manifest, &fields_buf);
        }
        stage_raw_leaf_move(&mut mutations, index, tree_key, source, entry)?;
    }

    mutations.put(
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: source,
        },
        PersistentValue::PartitionHeader(source_header),
    )?;
    for (target, drain_header) in drain_headers {
        mutations.put(
            LogicalKey::DrainHeader {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            },
            PersistentValue::DrainHeader(drain_header),
        )?;
    }
    for (target, (drain_synopsis, changed)) in drain_synopses {
        if changed {
            mutations.put(
                LogicalKey::DrainSynopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                },
                PersistentValue::PartitionSynopsis(drain_synopsis),
            )?;
        }
    }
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
    for (child, value) in children.iter().zip(values) {
        match expect_child_entry(value)? {
            Some(entry) if entry.child() == *child => slots.push(Some(entry)),
            Some(_) => return Err(corrupt()),
            None => slots.push(None),
        }
    }
    Ok(slots)
}

/// Atomically moves one batch of verified Child Entries from the draining
/// source to their chosen targets.
///
/// Internal movement applies the same exact source-delete/target-insert rule
/// as leaf movement and updates both exact Header counts and cache epochs —
/// read and written once per partition per batch — but touches neither Record
/// Location, Vector Record, nor Synopsis (ADR 0014): exact Child Entry
/// ownership is the coordination point between adjacent-level maintenance.
/// The source and every target must be in the states `movement` names, and
/// every target must sit at the source's level: exact Child Entry ownership
/// holds only while movement runs inside one structural protocol. Returns the
/// number of moved entries.
pub async fn relocate_child_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    moves: Vec<(ChildEntry, PartitionKey)>,
    movement: Movement,
) -> Result<usize> {
    relocate_child_entries_with_followups(txn, tree_key, source, moves, movement)
        .await
        .map(|(moved, _)| moved)
}

/// Internal [`relocate_child_entries`] returning any `Ready` merge targets
/// whose post-move Header is actionable for follow-up maintenance admission.
pub(crate) async fn relocate_child_entries_with_followups<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    moves: Vec<(ChildEntry, PartitionKey)>,
    movement: Movement,
) -> Result<(usize, Vec<PartitionKey>)> {
    if moves.is_empty() {
        return Ok((0, Vec::new()));
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();

    let mut seen_children = BTreeSet::new();
    for (entry, target) in &moves {
        if source == *target || !seen_children.insert(entry.child()) {
            return Err(corrupt());
        }
    }
    let mut targets: Vec<PartitionKey> = moves.iter().map(|(_, target)| *target).collect();
    targets.sort_unstable();
    targets.dedup();
    let mut read_keys = Vec::with_capacity(targets.len() + 1);
    for target in &targets {
        read_keys.push(LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: *target,
        });
    }
    read_keys.push(LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition: source,
    });
    let mut values = txn.batch_get_for_update(read_keys).await?.into_iter();
    let mut target_headers = BTreeMap::new();
    for &target in &targets {
        let Some(value) = values.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let header = expect_header(value)?.ok_or_else(corrupt)?;
        if header.state() != movement.target_state() {
            return Err(corrupt());
        }
        target_headers.insert(target, header);
    }
    let initial_target_headers = if movement == Movement::Merge {
        target_headers.clone()
    } else {
        BTreeMap::new()
    };
    let Some(source_value) = values.next() else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let source_header = expect_header(source_value)?.ok_or_else(corrupt)?;
    // Movement is legal only inside the named protocol: the source must be
    // draining into exactly these targets.
    if source_header.state() != movement.source_state() {
        return Err(corrupt());
    }
    for target_header in target_headers.values() {
        if target_header.level() != source_header.level() {
            return Err(corrupt());
        }
    }

    // Graph-aware drains rewrite the source and one destination together.
    // Their combined serialization bound depends on the small merge source and
    // the hard transient destination ceiling, not on a statistical graph size.
    if manifest.config().local_graph().is_some() {
        let ceiling = manifest.config().max_internal_partition_entries() + 2;
        let source_limit = match movement {
            Movement::Merge => manifest.config().min_internal_partition_entries() - 1,
            Movement::Split => ceiling,
        };
        if target_headers.len() != 1 || source_header.entry_count() > source_limit {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let Some(&target_header) = target_headers.values().next() else {
            return Err(Error::new(ErrorKind::LimitExceeded));
        };
        let target_count = target_header.entry_count();
        if u64::from(target_count) + moves.len() as u64 > u64::from(ceiling)
            || (movement == Movement::Split
                && u64::from(source_header.entry_count()) + u64::from(target_count)
                    > u64::from(ceiling))
        {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
    }
    let moved = moves.len();
    let mut mutations = txn.mutations();
    let mut source_header = source_header;
    for (entry, target) in moves {
        let child = entry.child();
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
        source_header = removed_entry(source_header)?;
        let target_header = target_headers.get_mut(&target).ok_or_else(corrupt)?;
        *target_header = added_entry(*target_header)?;
    }

    mutations.put(
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: source,
        },
        PersistentValue::PartitionHeader(source_header),
    )?;
    let mut followups = Vec::new();
    for (target, header) in target_headers {
        mutations.put(
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            },
            PersistentValue::PartitionHeader(header),
        )?;
        if let Some(&initial) = initial_target_headers.get(&target) {
            maintenance_hints::stage_transition(
                &mut mutations,
                manifest.config(),
                index,
                tree_key,
                target,
                initial,
                header,
            )?;
            if maintenance_hints::is_actionable(manifest.config(), target, header) {
                followups.push(target);
            }
        }
    }
    txn.apply(mutations).await?;
    Ok((moved, followups))
}

#[cfg(test)]
mod tests {
    use crate::api::{DataType, FieldSchema, IndexConfig, LogicalIndexId, Metric, SynopsisConfig};
    use crate::storage::backend::AdmissionBudget;
    use crate::storage::keys::TreeKey;
    use crate::storage::values::{IndexLifecycle, IndexManifest};

    use super::{LeafRelocationCharge, Movement, leaf_relocation_batch_limit};

    fn manifest() -> IndexManifest {
        let config = IndexConfig::new(128, Metric::L2)
            .expect("valid dimension")
            .with_fields(vec![
                FieldSchema::new("first", DataType::I64).expect("field"),
                FieldSchema::new("second", DataType::String)
                    .expect("field")
                    .with_synopsis(SynopsisConfig::MinMaxBloom {
                        expected_distinct: std::num::NonZeroU32::new(128).expect("nonzero"),
                        false_positive_rate: 0.01,
                    })
                    .expect("bloom"),
            ])
            .expect("valid fields");
        IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).expect("nonzero"),
            config,
            [0; 32],
        )
        .expect("valid manifest")
    }

    fn tree_key() -> TreeKey {
        TreeKey::encode(&[], &[]).expect("empty Tree Key")
    }

    fn budget(mutations: usize, bytes: usize, overhead: usize) -> AdmissionBudget {
        AdmissionBudget {
            max_mutations: mutations,
            max_mutation_bytes: bytes,
            mutation_key_overhead_bytes: overhead,
        }
    }

    #[test]
    fn leaf_relocation_requires_room_for_one_complete_move() {
        let manifest = manifest();
        let tree_key = tree_key();
        let overhead = 17;
        for movement in [Movement::Split, Movement::Merge] {
            let charge = LeafRelocationCharge::new(&manifest, &tree_key, overhead).expect("charge");
            let (mutations, bytes) = charge.size(1, movement).expect("one move fits usize");
            assert_eq!(
                leaf_relocation_batch_limit(
                    &manifest,
                    &tree_key,
                    movement,
                    budget(mutations, bytes, overhead),
                )
                .expect("one move is admissible"),
                1
            );
            assert!(
                leaf_relocation_batch_limit(
                    &manifest,
                    &tree_key,
                    movement,
                    budget(mutations - 1, bytes, overhead),
                )
                .is_err()
            );
            assert!(
                leaf_relocation_batch_limit(
                    &manifest,
                    &tree_key,
                    movement,
                    budget(mutations, bytes - 1, overhead),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn leaf_relocation_uses_exact_count_and_byte_boundaries() {
        let manifest = manifest();
        let tree_key = tree_key();
        let overhead = 23;
        let entries = 37;
        for movement in [Movement::Split, Movement::Merge] {
            let charge = LeafRelocationCharge::new(&manifest, &tree_key, overhead).expect("charge");
            let (mutations, bytes) = charge
                .size(entries, movement)
                .expect("test batch fits usize");
            assert_eq!(
                leaf_relocation_batch_limit(
                    &manifest,
                    &tree_key,
                    movement,
                    budget(mutations, usize::MAX, overhead),
                )
                .expect("exact count budget"),
                entries
            );
            assert_eq!(
                leaf_relocation_batch_limit(
                    &manifest,
                    &tree_key,
                    movement,
                    budget(usize::MAX, bytes, overhead),
                )
                .expect("exact byte budget"),
                entries
            );
            assert_eq!(
                leaf_relocation_batch_limit(
                    &manifest,
                    &tree_key,
                    movement,
                    budget(mutations - 1, usize::MAX, overhead),
                )
                .expect("one fewer mutation"),
                entries - 1
            );
            assert_eq!(
                leaf_relocation_batch_limit(
                    &manifest,
                    &tree_key,
                    movement,
                    budget(usize::MAX, bytes - 1, overhead),
                )
                .expect("one fewer byte"),
                entries - 1
            );
        }
    }

    #[test]
    fn leaf_relocation_selects_the_largest_jointly_admissible_batch() {
        let manifest = manifest();
        let tree_key = tree_key();
        let budget = budget(10_000, 1 << 20, 263);
        for movement in [Movement::Split, Movement::Merge] {
            let limit = leaf_relocation_batch_limit(&manifest, &tree_key, movement, budget)
                .expect("production-sized budget admits a move");
            let charge =
                LeafRelocationCharge::new(&manifest, &tree_key, budget.mutation_key_overhead_bytes)
                    .expect("charge");
            assert!(charge.fits(limit, movement, budget));
            assert!(!charge.fits(limit + 1, movement, budget));
        }
    }

    #[derive(Default)]
    struct RawRelocTxn {
        data: std::collections::BTreeMap<bytes::Bytes, bytes::Bytes>,
        protected: Vec<bytes::Bytes>,
        plain_reads: Vec<bytes::Bytes>,
    }

    impl crate::storage::backend::ReadOps for RawRelocTxn {
        async fn get(&mut self, key: bytes::Bytes) -> crate::api::Result<Option<bytes::Bytes>> {
            self.plain_reads.push(key.clone());
            Ok(self.data.get(&key).cloned())
        }

        async fn batch_get(
            &mut self,
            keys: Vec<bytes::Bytes>,
        ) -> crate::api::Result<Vec<Option<bytes::Bytes>>> {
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
        async fn get_for_update(
            &mut self,
            key: bytes::Bytes,
        ) -> crate::api::Result<Option<bytes::Bytes>> {
            self.protected.push(key.clone());
            Ok(self.data.get(&key).cloned())
        }

        async fn batch_get_for_update(
            &mut self,
            keys: Vec<bytes::Bytes>,
        ) -> crate::api::Result<Vec<Option<bytes::Bytes>>> {
            self.protected.extend(keys.iter().cloned());
            Ok(keys.iter().map(|k| self.data.get(k).cloned()).collect())
        }

        async fn put(&mut self, key: bytes::Bytes, value: bytes::Bytes) -> crate::api::Result<()> {
            self.data.insert(key, value);
            Ok(())
        }

        async fn insert(
            &mut self,
            _: bytes::Bytes,
            _: bytes::Bytes,
        ) -> crate::api::Result<crate::storage::backend::InsertOutcome> {
            unreachable!()
        }

        async fn delete(&mut self, key: bytes::Bytes) -> crate::api::Result<()> {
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
    async fn raw_leaf_relocation_moves_split_and_merge_entries_verbatim_without_record_reads() {
        use bytes::Bytes;

        use crate::api::{ErrorKind, Value};
        use crate::search::rabitq::ValidatedRaBitQ;
        use crate::storage::WriteLogicalTxn;
        use crate::storage::backend::HardLimits;
        use crate::storage::keys::{self, LogicalKey};
        use crate::storage::test_support::{id, pk};
        use crate::storage::values::{
            DrainHeader, LeafEntry, PartitionHeader, PartitionState, PartitionSynopsis,
            PartitionTransition, PersistentValue, RecordLocation, ValueCodec,
        };

        use super::{
            RawLeafDrainEntry, read_raw_leaf_drain_candidates,
            relocate_raw_leaf_entries_with_followups, relocate_split_raw_leaf_entries,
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
            let tk = tree_key();
            let limits = HardLimits {
                max_key_bytes: 1_024,
                max_value_bytes: 4_096,
            };
            let bud = budget(128, 65_536, 0);

            let make_raw_leaf = |rid: &'static [u8], field_val: i64| -> Bytes {
                let fields = if with_synopsis {
                    vec![Value::I64(field_val)]
                } else {
                    Vec::new()
                };
                let code = ValidatedRaBitQ::quantize(&[1.0_f32, 0.5_f32])
                    .unwrap()
                    .into_bytes();
                let entry = LeafEntry::new(Bytes::from_static(rid), fields, code);
                Bytes::from(codec.encode(&PersistentValue::LeafEntry(entry)).unwrap())
            };
            let put_kv = |raw: &mut RawRelocTxn, key: &LogicalKey, value: &PersistentValue| {
                raw.data.insert(
                    Bytes::from(keys::encode_key(key).unwrap()),
                    Bytes::from(codec.encode_for_key(key, value).unwrap()),
                );
            };

            // ---- Split raw relocation ----
            let mut raw = RawRelocTxn::default();
            let r1 = Bytes::from_static(b"r1");
            let r2 = Bytes::from_static(b"r2");
            let gone = Bytes::from_static(b"gone");
            let raw_e1 = make_raw_leaf(b"r1", 10);
            let raw_e2 = make_raw_leaf(b"r2", 40);

            put_kv(
                &mut raw,
                &LogicalKey::Header {
                    index: id(7),
                    tree_key: tk.clone(),
                    partition: pk(1),
                },
                &PersistentValue::PartitionHeader(
                    PartitionHeader::new(1, 2, 1, PartitionState::DrainingSplit).unwrap(),
                ),
            );
            for target in [pk(2), pk(3)] {
                put_kv(
                    &mut raw,
                    &LogicalKey::State {
                        index: id(7),
                        tree_key: tk.clone(),
                        partition: target,
                    },
                    &PersistentValue::PartitionState(PartitionTransition::ReceivingSplit {
                        source: pk(1),
                        started_at_unix_millis: 100,
                    }),
                );
                put_kv(
                    &mut raw,
                    &LogicalKey::DrainHeader {
                        index: id(7),
                        tree_key: tk.clone(),
                        partition: target,
                    },
                    &PersistentValue::DrainHeader(DrainHeader::empty()),
                );
                if with_synopsis {
                    put_kv(
                        &mut raw,
                        &LogicalKey::DrainSynopsis {
                            index: id(7),
                            tree_key: tk.clone(),
                            partition: target,
                        },
                        &PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
                    );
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
            // Deliberately seed NO `VectorRecord` rows so any VectorRecord read
            // or absence failure is immediately caught.
            let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, bud);
            let planned = vec![
                (r1.clone(), pk(2)),
                (gone.clone(), pk(2)),
                (r2.clone(), pk(3)),
            ];
            let candidates = read_raw_leaf_drain_candidates(&mut txn, &tk, pk(1), &planned)
                .await
                .expect("read raw candidates");
            assert_eq!(candidates.len(), 2);
            assert_eq!(candidates[0].raw_leaf_entry, raw_e1);
            assert_eq!(candidates[1].raw_leaf_entry, raw_e2);

            let moved = relocate_split_raw_leaf_entries(&mut txn, &tk, pk(1), candidates)
                .await
                .expect("split raw relocate");
            assert_eq!(moved, 2);

            let after = txn.into_raw();
            // Zero VectorRecord reads, zero target LeafEntry absence checks,
            // zero target primary Header reads.
            assert!(after.plain_reads.is_empty());
            for (rid, target) in [(&r1, pk(2)), (&r2, pk(3))] {
                let rec_k = Bytes::from(keys::record_key(id(7), rid).unwrap());
                let target_leaf_k =
                    Bytes::from(keys::leaf_entry_key(id(7), &tk, target, rid).unwrap());
                let target_hdr_k = Bytes::from(keys::header_key(id(7), &tk, target));
                assert!(!after.protected.contains(&rec_k));
                assert!(!after.protected.contains(&target_leaf_k));
                assert!(!after.protected.contains(&target_hdr_k));
                assert!(!after.data.contains_key(&Bytes::from(
                    keys::leaf_entry_key(id(7), &tk, pk(1), rid).unwrap()
                )));
            }
            assert_eq!(
                after.data.get(&Bytes::from(
                    keys::leaf_entry_key(id(7), &tk, pk(2), &r1).unwrap()
                )),
                Some(&raw_e1)
            );
            assert_eq!(
                after.data.get(&Bytes::from(
                    keys::leaf_entry_key(id(7), &tk, pk(3), &r2).unwrap()
                )),
                Some(&raw_e2)
            );
            if with_synopsis {
                let syn = codec
                    .decode(
                        &LogicalKey::DrainSynopsis {
                            index: id(7),
                            tree_key: tk.clone(),
                            partition: pk(2),
                        },
                        after
                            .data
                            .get(&Bytes::from(keys::drain_synopsis_key(id(7), &tk, pk(2))))
                            .unwrap()
                            .clone(),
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
            put_kv(
                &mut merge_raw,
                &LogicalKey::Header {
                    index: id(7),
                    tree_key: tk.clone(),
                    partition: pk(4),
                },
                &PersistentValue::PartitionHeader(
                    PartitionHeader::new(1, 1, 1, PartitionState::Merging).unwrap(),
                ),
            );
            // Target pk(5) is Ready at max (2); receiving 1 entry crosses > max (3)
            // and must stage a MaintenanceHint + return pk(5) in followups.
            put_kv(
                &mut merge_raw,
                &LogicalKey::Header {
                    index: id(7),
                    tree_key: tk.clone(),
                    partition: pk(5),
                },
                &PersistentValue::PartitionHeader(
                    PartitionHeader::new(1, 2, 1, PartitionState::Ready).unwrap(),
                ),
            );
            if with_synopsis {
                put_kv(
                    &mut merge_raw,
                    &LogicalKey::Synopsis {
                        index: id(7),
                        tree_key: tk.clone(),
                        partition: pk(5),
                    },
                    &PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
                );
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

            let mut merge_txn = WriteLogicalTxn::for_index(merge_raw, &manifest, limits, bud);
            let moves = vec![RawLeafDrainEntry {
                record_id: r1.clone(),
                raw_leaf_entry: raw_e1.clone(),
                target: pk(5),
            }];
            let (moved, followups) = relocate_raw_leaf_entries_with_followups(
                &mut merge_txn,
                &tk,
                pk(4),
                moves,
                Movement::Merge,
            )
            .await
            .expect("merge raw relocate");
            assert_eq!(moved, 1);
            assert_eq!(followups, vec![pk(5)]);

            let after_merge = merge_txn.into_raw();
            assert!(after_merge.plain_reads.is_empty());
            assert!(!after_merge.protected.contains(&Bytes::from(
                keys::leaf_entry_key(id(7), &tk, pk(5), &r1).unwrap()
            )));
            assert_eq!(
                after_merge.data.get(&Bytes::from(
                    keys::leaf_entry_key(id(7), &tk, pk(5), &r1).unwrap()
                )),
                Some(&raw_e1)
            );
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
                read_raw_leaf_drain_candidates(&mut bad_txn, &tk, pk(1), &[(r1, pk(2))])
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        }
    }
}
