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
    ChildEntry, IndexManifest, LeafEntry, PartitionState, PartitionTransition, PersistentValue,
    RecordLocation, VectorRecord, expect_child_entry, expect_drain_header, expect_header,
    expect_leaf_entry, expect_location, expect_record, expect_state, expect_synopsis,
    leaf_relocation_value_sizes,
};
use crate::storage::{MutationBuilder, WriteLogicalTxn};

use super::corrupt;

/// One verified leaf drain candidate: the source Leaf Entry and its current
/// Vector Record, read from the caller's transaction with the entry and its
/// Record Location update-protected.
///
/// The Vector Record is read without update protection on purpose: a
/// concurrent same-leaf replacement rewrites the entry in the same commit, so
/// the entry conflict covers the pair, and the consistent snapshot keeps the
/// decoded record in agreement with the entry.
pub struct LeafDrainEntry {
    source: PartitionKey,
    entry: LeafEntry,
    record: VectorRecord,
}

impl LeafDrainEntry {
    /// Returns the source Leaf Entry, copied verbatim to the target on a move.
    #[must_use]
    pub const fn entry(&self) -> &LeafEntry {
        &self.entry
    }

    /// Returns the current Vector Record used for the routing decision.
    #[must_use]
    pub const fn record(&self) -> &VectorRecord {
        &self.record
    }
}

impl std::fmt::Debug for LeafDrainEntry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("LeafDrainEntry([REDACTED])")
    }
}

/// Re-reads one batch of leaf drain candidates inside the drain write
/// transaction.
///
/// Returns one slot per input (source, Record ID) candidate, in input order. A `None` slot means
/// the source entry is gone — exactly the committed trace of a concurrent
/// foreground mutation, and never an error. A remaining entry whose Record
/// Location or Vector Record is absent or inconsistent is Corruption. The
/// reads are three batches (entries and Locations update-protected, Records
/// plain), not per-entry round trips.
pub async fn read_leaf_drain_candidates<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    candidates: &[(PartitionKey, Bytes)],
) -> Result<Vec<Option<LeafDrainEntry>>> {
    let index = txn.require_manifest()?.logical_index_id();
    let entry_keys: Vec<LogicalKey> = candidates
        .iter()
        .map(|(source, id)| LogicalKey::LeafEntry {
            index,
            tree_key: tree_key.clone(),
            partition: *source,
            id: id.clone(),
        })
        .collect();
    let mut entries = txn.batch_get_for_update(entry_keys).await?.into_iter();

    // Validate present entries, then batch their Locations and Records.
    let mut present: Vec<(usize, LeafEntry)> = Vec::new();
    let mut slots: Vec<Option<LeafDrainEntry>> = Vec::with_capacity(candidates.len());
    for (position, (_, id)) in candidates.iter().enumerate() {
        let Some(entry_value) = entries.next() else {
            // The typed batch read returns exactly one value per input key.
            return Err(Error::new(ErrorKind::Backend));
        };
        match expect_leaf_entry(entry_value)? {
            Some(entry) if entry.record_id() == id => {
                present.push((position, entry));
                slots.push(None);
            }
            Some(_) => return Err(corrupt()),
            None => slots.push(None),
        }
    }

    let location_keys: Vec<LogicalKey> = present
        .iter()
        .map(|(_, entry)| LogicalKey::Location {
            index,
            id: entry.record_id().clone(),
        })
        .collect();
    let record_keys: Vec<LogicalKey> = present
        .iter()
        .map(|(_, entry)| LogicalKey::Record {
            index,
            id: entry.record_id().clone(),
        })
        .collect();
    let mut locations = txn.batch_get_for_update(location_keys).await?.into_iter();
    let mut records = txn.batch_get(record_keys).await?.into_iter();

    for (position, entry) in present {
        let (Some(location_value), Some(record_value)) = (locations.next(), records.next()) else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let location = expect_location(location_value)?.ok_or_else(corrupt)?;
        if location.tree_key() != tree_key || location.leaf() != candidates[position].0 {
            return Err(corrupt());
        }
        let record = expect_record(record_value)?.ok_or_else(corrupt)?;
        if record.record_id() != entry.record_id() {
            return Err(corrupt());
        }
        slots[position] = Some(LeafDrainEntry {
            source: candidates[position].0,
            entry,
            record,
        });
    }
    Ok(slots)
}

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

/// Verifies that the next `count` batch-read slots are all absent.
fn expect_remaining_absent(
    values: &mut impl Iterator<Item = Option<PersistentValue>>,
    count: usize,
) -> Result<()> {
    for _ in 0..count {
        let Some(value) = values.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        if value.is_some() {
            return Err(corrupt());
        }
    }
    Ok(())
}

/// Stages one leaf entry move: insert on target, delete from source, and
/// repoint its authoritative Record Location.
fn stage_leaf_move(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    drain: LeafDrainEntry,
    target: PartitionKey,
) -> Result<()> {
    let id = drain.entry.record_id().clone();
    mutations.put(
        LogicalKey::LeafEntry {
            index,
            tree_key: tree_key.clone(),
            partition: target,
            id: id.clone(),
        },
        PersistentValue::LeafEntry(drain.entry),
    )?;
    mutations.delete(LogicalKey::LeafEntry {
        index,
        tree_key: tree_key.clone(),
        partition: drain.source,
        id: id.clone(),
    })?;
    mutations.put(
        LogicalKey::Location { index, id },
        PersistentValue::RecordLocation(RecordLocation::new(tree_key.clone(), target)),
    )
}

/// Atomically moves one batch of verified leaf entries to their chosen targets.
///
/// Each record appears at most once in a batch; candidates are read before moves.
///
/// Each move copies the Leaf Entry — including its absolute RaBitQ payload —
/// unchanged to the target, verifies target-entry absence, deletes the source
/// entry, and repoints the Record Location. All absence checks share one
/// update-protected batch read and all writes land in one batched
/// [`MutationBuilder`](crate::storage::MutationBuilder) apply.
///
/// Under [`Movement::Split`], targets are level-1 `ReceivingSplit` leaves and
/// moves update their `DrainHeader` and `DrainSynopsis` sidecar keys while
/// validating target state via `State` alone — avoiding conflicts with
/// concurrent foreground writes on the primary `Header` and `Synopsis`. Under
/// [`Movement::Merge`], targets are `Ready` leaves and moves update their
/// primary `Header` and `Synopsis` directly. Returns the number of moved entries.
pub async fn relocate_leaf_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    moves: Vec<(LeafDrainEntry, PartitionKey)>,
    movement: Movement,
) -> Result<usize> {
    relocate_leaf_entries_with_followups(txn, tree_key, moves, movement)
        .await
        .map(|(moved, _)| moved)
}

/// Internal [`relocate_leaf_entries`] returning any `Ready` merge targets whose
/// post-move Header is actionable for follow-up maintenance admission.
pub(crate) async fn relocate_leaf_entries_with_followups<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    moves: Vec<(LeafDrainEntry, PartitionKey)>,
    movement: Movement,
) -> Result<(usize, Vec<PartitionKey>)> {
    if moves.is_empty() {
        return Ok((0, Vec::new()));
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();

    let mut seen_ids = BTreeSet::new();
    for (drain, target) in &moves {
        if drain.source == *target || !seen_ids.insert(drain.entry.record_id()) {
            return Err(corrupt());
        }
    }
    drop(seen_ids);
    let sources: BTreeSet<_> = moves.iter().map(|(drain, _)| drain.source).collect();
    let targets: BTreeSet<_> = moves.iter().map(|(_, target)| *target).collect();

    if movement == Movement::Split {
        let moved =
            relocate_split_leaf_entries(txn, manifest, tree_key, &sources, &targets, moves).await?;
        return Ok((moved, Vec::new()));
    }

    let has_synopsis = manifest.has_synopsis();
    // Read each source and target Header, target Synopsis (when non-Tree-Key
    // fields exist), and target Leaf Entry absence check in one batched
    // update-protected read, then apply all changes in one batch.
    let partitions: Vec<_> = sources.union(&targets).copied().collect();
    let mut read_keys = Vec::with_capacity(
        partitions.len() + if has_synopsis { targets.len() } else { 0 } + moves.len(),
    );
    for &partition in &partitions {
        read_keys.push(LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition,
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
    for (drain, target) in &moves {
        read_keys.push(LogicalKey::LeafEntry {
            index,
            tree_key: tree_key.clone(),
            partition: *target,
            id: drain.entry.record_id().clone(),
        });
    }
    let mut values = txn.batch_get_for_update(read_keys).await?.into_iter();
    let mut headers = BTreeMap::new();
    let mut initial_target_headers = BTreeMap::new();
    for partition in partitions {
        let Some(value) = values.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let header = expect_header(value)?.ok_or_else(corrupt)?;
        if header.level() != 1
            || (sources.contains(&partition) && header.state() != movement.source_state())
            || (targets.contains(&partition) && header.state() != movement.target_state())
        {
            return Err(corrupt());
        }
        if targets.contains(&partition) {
            initial_target_headers.insert(partition, header);
        }
        headers.insert(partition, header);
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
    expect_remaining_absent(&mut values, moves.len())?;

    let moved = moves.len();
    let mut mutations = txn.mutations();
    for (drain, target) in moves {
        let source_header = headers
            .get_mut(&drain.source)
            .expect("source collected from moves");
        *source_header = removed_entry(*source_header)?;
        let target_header = headers
            .get_mut(&target)
            .expect("target collected from moves");
        *target_header = added_entry(*target_header)?;
        if has_synopsis {
            let (synopsis, changed) = synopses
                .get_mut(&target)
                .expect("target collected from moves");
            *changed |= synopsis.expand_validated(manifest, drain.entry.fields());
        }
        stage_leaf_move(&mut mutations, index, tree_key, drain, target)?;
    }
    let mut followups = Vec::new();
    for (partition, header) in headers {
        mutations.put(
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition,
            },
            PersistentValue::PartitionHeader(header),
        )?;
        if let Some(&initial) = initial_target_headers.get(&partition) {
            maintenance_hints::stage_transition(
                &mut mutations,
                manifest.config(),
                index,
                tree_key,
                partition,
                initial,
                header,
            )?;
            if maintenance_hints::is_actionable(manifest.config(), partition, header) {
                followups.push(partition);
            }
        }
    }
    for (partition, (synopsis, changed)) in synopses {
        if changed {
            mutations.put(
                LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition,
                },
                PersistentValue::PartitionSynopsis(synopsis),
            )?;
        }
    }
    txn.apply(mutations).await?;
    Ok((moved, followups))
}

/// Moves verified leaf entries from `DrainingSplit` sources into `ReceivingSplit`
/// targets using the target Drain Header (and Drain Synopsis when non-Tree-Key
/// fields exist) sidecar keys.
///
/// Target `Header` and `Synopsis` are deliberately neither read nor written so
/// split draining does not conflict with concurrent foreground writes.
async fn relocate_split_leaf_entries<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    sources: &BTreeSet<PartitionKey>,
    targets: &BTreeSet<PartitionKey>,
    moves: Vec<(LeafDrainEntry, PartitionKey)>,
) -> Result<usize> {
    if !sources.is_disjoint(targets) {
        return Err(corrupt());
    }
    let index = manifest.logical_index_id();
    let has_synopsis = manifest.has_synopsis();
    let per_target_reads = if has_synopsis { 3 } else { 2 };
    let mut read_keys =
        Vec::with_capacity(sources.len() + targets.len() * per_target_reads + moves.len());
    for &source in sources {
        read_keys.push(LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: source,
        });
    }
    for &target in targets {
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
    for (drain, target) in &moves {
        read_keys.push(LogicalKey::LeafEntry {
            index,
            tree_key: tree_key.clone(),
            partition: *target,
            id: drain.entry.record_id().clone(),
        });
    }

    let mut values = txn.batch_get_for_update(read_keys).await?.into_iter();
    let mut source_headers = BTreeMap::new();
    for &source in sources {
        let Some(value) = values.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let header = expect_header(value)?.ok_or_else(corrupt)?;
        if header.level() != 1 || header.state() != PartitionState::DrainingSplit {
            return Err(corrupt());
        }
        source_headers.insert(source, header);
    }

    let mut target_sources = BTreeMap::new();
    let mut drain_headers = BTreeMap::new();
    let mut drain_synopses = BTreeMap::new();
    for &target in targets {
        let (Some(state_value), Some(drain_header_value)) = (values.next(), values.next()) else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let PartitionTransition::ReceivingSplit { source, .. } =
            expect_state(state_value)?.ok_or_else(corrupt)?
        else {
            return Err(corrupt());
        };
        let drain_header = expect_drain_header(drain_header_value)?.ok_or_else(corrupt)?;
        target_sources.insert(target, source);
        drain_headers.insert(target, drain_header);
        if has_synopsis {
            let Some(drain_synopsis_value) = values.next() else {
                return Err(Error::new(ErrorKind::Backend));
            };
            let drain_synopsis = expect_synopsis(drain_synopsis_value)?.ok_or_else(corrupt)?;
            drain_synopses.insert(target, (drain_synopsis, false));
        }
    }

    expect_remaining_absent(&mut values, moves.len())?;

    let moved = moves.len();
    let mut mutations = txn.mutations();
    for (drain, target) in moves {
        if target_sources.get(&target) != Some(&drain.source) {
            return Err(corrupt());
        }
        let source_header = source_headers
            .get_mut(&drain.source)
            .expect("source collected from moves");
        *source_header = removed_entry(*source_header)?;
        let drain_header = drain_headers
            .get_mut(&target)
            .expect("target collected from moves");
        *drain_header = drain_header.added_entry()?;
        if has_synopsis {
            let (drain_synopsis, changed) = drain_synopses
                .get_mut(&target)
                .expect("target collected from moves");
            *changed |= drain_synopsis.expand_validated(manifest, drain.entry.fields());
        }
        stage_leaf_move(&mut mutations, index, tree_key, drain, target)?;
    }

    for (source, header) in source_headers {
        mutations.put(
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: source,
            },
            PersistentValue::PartitionHeader(header),
        )?;
    }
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
    txn.apply(mutations).await?;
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
    let mut read_keys = Vec::with_capacity(targets.len() + 1 + moves.len());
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
    for (entry, target) in &moves {
        read_keys.push(LogicalKey::ChildEntry {
            index,
            tree_key: tree_key.clone(),
            partition: *target,
            child: entry.child(),
        });
    }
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
    expect_remaining_absent(&mut values, moves.len())?;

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
}
