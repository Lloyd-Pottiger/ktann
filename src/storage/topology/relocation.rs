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
    ChildEntry, DrainHeader, IndexManifest, PartitionHeader, PartitionState, PartitionTransition,
    PersistentValue, RecordLocation, ValueCodec, child_entry_digest_u128, expect_child_entry,
    expect_drain_header, expect_header, expect_synopsis, leaf_relocation_value_sizes,
};
use crate::storage::{
    MAX_TXN_AFFECTED_BYTES, MutationBuilder, WriteLogicalTxn, clear_range_affected_bytes,
    mutation_affected_bytes, read_conflict_affected_bytes,
};

use super::{corrupt, stage_child_delta};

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

/// Exact encoded byte length of a `TreeManifest` value (`1 tag + 8 u64`).
const TREE_MANIFEST_ENCODED_LEN: usize = 1 + 8;

/// Maximum encoded byte length of an atomic leaf split's single `ChildDelta`
/// (`1 tag + 4 added_len + 16 added_keys + 4 removed_len + 8 removed_key`).
const ATOMIC_SPLIT_CHILD_DELTA_ENCODED_LEN: usize = 1 + 4 + 16 + 4 + 8;

/// Running transaction-size and affected-data accumulator for conservative
/// atomic leaf split admission planning.
struct AtomicBudgetAccount {
    overhead: usize,
    mutations: usize,
    physical_bytes: usize,
    affected_bytes: usize,
}

impl AtomicBudgetAccount {
    const fn new(overhead: usize) -> Self {
        Self {
            overhead,
            mutations: 0,
            physical_bytes: 0,
            affected_bytes: 0,
        }
    }

    fn charge_read(&mut self, key_len: usize) -> Option<()> {
        let affected = read_conflict_affected_bytes(key_len, self.overhead).ok()?;
        self.affected_bytes = self.affected_bytes.checked_add(affected)?;
        Some(())
    }

    fn charge_mutation(&mut self, key_len: usize, value_len: usize) -> Option<()> {
        let physical = key_len.checked_add(self.overhead)?.checked_add(value_len)?;
        let affected = mutation_affected_bytes(key_len, value_len, self.overhead).ok()?;
        self.mutations = self.mutations.checked_add(1)?;
        self.physical_bytes = self.physical_bytes.checked_add(physical)?;
        self.affected_bytes = self.affected_bytes.checked_add(affected)?;
        Some(())
    }

    fn charge_clear_range(&mut self, start_len: usize, end_len: usize) -> Option<()> {
        let physical = start_len
            .checked_add(end_len)?
            .checked_add(self.overhead.checked_mul(2)?)?;
        let affected = clear_range_affected_bytes(start_len, end_len, self.overhead).ok()?;
        self.mutations = self.mutations.checked_add(1)?;
        self.physical_bytes = self.physical_bytes.checked_add(physical)?;
        self.affected_bytes = self.affected_bytes.checked_add(affected)?;
        Some(())
    }

    const fn fits(&self, budget: AdmissionBudget) -> bool {
        self.mutations <= budget.max_mutations
            && self.physical_bytes <= budget.max_mutation_bytes
            && self.affected_bytes <= MAX_TXN_AFFECTED_BYTES
    }
}

/// Conservatively estimates whether a 1-transaction atomic leaf split of
/// `entries` (`(record_id, raw_leaf_entry)` pairs) fits `budget` across
/// mutation count, physical mutation bytes, and affected-data bytes, including
/// parent/root updates, optional `TreeManifest` key reservation, and either
/// transactional range clear or point-delete source retirement.
///
/// Returns `false` whenever any bound is exceeded or overflows so callers fall
/// back seamlessly to the multi-step `expose_split` protocol.
pub(crate) fn atomic_leaf_split_fits_budget(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    entries: &[(Bytes, Bytes)],
    reserved_from_pool: bool,
    source_removal: super::SourceRemoval,
    budget: AdmissionBudget,
) -> bool {
    atomic_leaf_split_estimate(
        manifest,
        tree_key,
        source,
        entries,
        reserved_from_pool,
        source_removal,
        budget.mutation_key_overhead_bytes,
    )
    .is_some_and(|account| account.fits(budget))
}

fn atomic_leaf_split_estimate(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    entries: &[(Bytes, Bytes)],
    reserved_from_pool: bool,
    source_removal: super::SourceRemoval,
    overhead: usize,
) -> Option<AtomicBudgetAccount> {
    let values = leaf_relocation_value_sizes(manifest, tree_key).ok()?;
    let is_root = source == super::root_partition();
    let uses_clear_range = !is_root && source_removal == super::SourceRemoval::TransactionalClear;
    let has_synopsis = manifest.has_synopsis();
    let meta_key = keys::partition_metadata_key_len(tree_key);
    let child_key = keys::child_entry_key_len(tree_key);
    let hint_key = keys::maintenance_hint_key_len(tree_key);

    let mut account = AtomicBudgetAccount::new(overhead);

    // Protected read-conflict keys: Manifest, Header(source), and (for non-root)
    // parent Header + incoming ChildEntry.
    account.charge_read(keys::MANIFEST_KEY_LEN)?;
    account.charge_read(meta_key)?;
    if !is_root {
        account.charge_read(meta_key)?;
        account.charge_read(child_key)?;
    }
    if !reserved_from_pool {
        let tk_key = keys::tree_manifest_key_len(tree_key);
        account.charge_read(tk_key)?;
        account.charge_mutation(tk_key, TREE_MANIFEST_ENCODED_LEN)?;
    }

    // Per-entry target LeafEntry put, repointed RecordLocation put, and
    // source LeafEntry point delete when not using a non-root range clear.
    for (id, raw_leaf_entry) in entries {
        let leaf_key = meta_key.checked_add(id.len())?;
        let loc_key = keys::location_key_len(id);
        account.charge_mutation(leaf_key, raw_leaf_entry.len())?;
        account.charge_mutation(loc_key, values.record_location)?;
        if !uses_clear_range {
            account.charge_mutation(leaf_key, 0)?;
        }
    }

    // Two new Ready targets: Header, optional Synopsis, and possible MaintenanceHint.
    for _ in 0..2 {
        account.charge_mutation(meta_key, values.partition_header)?;
        if has_synopsis {
            account.charge_mutation(meta_key, values.partition_synopsis)?;
        }
        account.charge_mutation(hint_key, 0)?;
        account.charge_mutation(child_key, values.child_entry)?;
    }

    // Parent / promoted root Header, ChildDelta put + rolling-window delete,
    // and source MaintenanceHint delete/transition.
    account.charge_mutation(meta_key, values.internal_header)?;
    account.charge_mutation(child_key, ATOMIC_SPLIT_CHILD_DELTA_ENCODED_LEN)?;
    account.charge_mutation(child_key, 0)?;
    account.charge_mutation(hint_key, 0)?;

    if !is_root {
        // Parent ChildEntry(P, L) delete and possible parent MaintenanceHint transition.
        account.charge_mutation(child_key, 0)?;
        account.charge_mutation(hint_key, 0)?;
        if uses_clear_range {
            let prefix_len = meta_key.checked_sub(1)?;
            account.charge_clear_range(prefix_len, prefix_len)?;
        } else {
            account.charge_mutation(meta_key, 0)?;
            if has_synopsis {
                account.charge_mutation(meta_key, 0)?;
            }
        }
    } else if has_synopsis {
        account.charge_mutation(meta_key, 0)?;
    }

    Some(account)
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

/// Target metadata representation updated during raw leaf relocation: primary
/// `Header`/`Synopsis` for `Ready` merge targets vs `DrainHeader`/`DrainSynopsis`
/// sidecars for `ReceivingSplit` split targets (ADR 0014).
enum LeafTargetMeta {
    MergePrimary {
        initial: PartitionHeader,
        current: PartitionHeader,
    },
    SplitSidecar(DrainHeader),
}

impl LeafTargetMeta {
    fn add_entry(&mut self) -> Result<()> {
        match self {
            Self::MergePrimary { current, .. } => {
                *current = added_entry(*current)?;
                Ok(())
            }
            Self::SplitSidecar(drain) => {
                *drain = drain.added_entry()?;
                Ok(())
            }
        }
    }
}

/// Atomically relocates pre-validated raw `LeafEntry` bytes from a `Merging`
/// leaf source to `Ready` targets, reading zero `VectorRecord`s and performing
/// zero target-entry absence checks.
///
/// Copies each `raw_leaf_entry` verbatim via `put_raw_validated` and decodes
/// non-Tree-Key fields via `ValueCodec::decode_leaf_fields_into` only when
/// `manifest.has_synopsis()`. Returns `(moved, followups)` where `followups`
/// names any `Ready` merge target whose post-move Header is actionable.
pub async fn relocate_raw_leaf_entries_with_followups<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    moves: Vec<RawLeafDrainEntry>,
) -> Result<(usize, Vec<PartitionKey>)> {
    relocate_raw_leaf_entries_inner(txn, tree_key, source, moves, Movement::Merge).await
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
    relocate_raw_leaf_entries_inner(txn, tree_key, source, moves, Movement::Split)
        .await
        .map(|(moved, _)| moved)
}

async fn relocate_raw_leaf_entries_inner<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    moves: Vec<RawLeafDrainEntry>,
    movement: Movement,
) -> Result<(usize, Vec<PartitionKey>)> {
    if moves.is_empty() {
        return Ok((0, Vec::new()));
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

    let is_split = movement == Movement::Split;
    let has_synopsis = manifest.has_synopsis();
    // FDB conflict isolation: split leaf drain reads ONLY `DrainHeader(target)`
    // (validating `drain_header.source() == source`) and optional `DrainSynopsis`,
    // NEVER `Header(target)`!
    let per_target_reads = 1 + usize::from(has_synopsis);
    let mut read_keys = Vec::with_capacity(1 + targets.len() * per_target_reads);
    read_keys.push(LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition: source,
    });
    for &target in &targets {
        if is_split {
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
        } else {
            read_keys.push(LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            });
            if has_synopsis {
                read_keys.push(LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
            }
        }
    }

    let mut values = txn.batch_get_for_update(read_keys).await?.into_iter();
    let Some(source_value) = values.next() else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let mut source_header = expect_header(source_value)?.ok_or_else(corrupt)?;
    if source_header.level() != 1 || source_header.state() != movement.source_state() {
        return Err(corrupt());
    }
    if is_split {
        let PartitionTransition::DrainingSplit { left, right } = source_header.transition() else {
            return Err(corrupt());
        };
        if targets.iter().any(|&t| t != left && t != right) {
            return Err(corrupt());
        }
    }

    let mut target_meta = BTreeMap::new();
    let mut synopses = BTreeMap::new();
    for &target in &targets {
        let meta = if is_split {
            let Some(drain_header_value) = values.next() else {
                return Err(Error::new(ErrorKind::Backend));
            };
            let drain_header = expect_drain_header(drain_header_value)?.ok_or_else(corrupt)?;
            if drain_header.source() != source {
                return Err(corrupt());
            }
            LeafTargetMeta::SplitSidecar(drain_header)
        } else {
            let Some(value) = values.next() else {
                return Err(Error::new(ErrorKind::Backend));
            };
            let header = expect_header(value)?.ok_or_else(corrupt)?;
            if header.level() != 1 || header.state() != PartitionState::Ready {
                return Err(corrupt());
            }
            LeafTargetMeta::MergePrimary {
                initial: header,
                current: header,
            }
        };
        target_meta.insert(target, meta);
        if has_synopsis {
            let Some(synopsis_value) = values.next() else {
                return Err(Error::new(ErrorKind::Backend));
            };
            synopses.insert(
                target,
                (expect_synopsis(synopsis_value)?.ok_or_else(corrupt)?, false),
            );
        }
    }

    let codec = ValueCodec::for_index(manifest);
    let mut fields_buf = Vec::new();
    let moved = moves.len();
    let mut mutations = txn.mutations();
    for entry in moves {
        source_header = removed_entry(source_header)?;
        target_meta
            .get_mut(&entry.target)
            .ok_or_else(corrupt)?
            .add_entry()?;
        if has_synopsis {
            codec.decode_leaf_fields_into(&entry.raw_leaf_entry, &mut fields_buf)?;
            let (synopsis, changed) = synopses.get_mut(&entry.target).ok_or_else(corrupt)?;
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
    for (target, meta) in target_meta {
        match meta {
            LeafTargetMeta::MergePrimary { initial, current } => {
                mutations.put(
                    LogicalKey::Header {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    },
                    PersistentValue::PartitionHeader(current),
                )?;
                maintenance_hints::stage_transition(
                    &mut mutations,
                    manifest.config(),
                    index,
                    tree_key,
                    target,
                    initial,
                    current,
                )?;
                if maintenance_hints::is_actionable(manifest.config(), target, current) {
                    followups.push(target);
                }
            }
            LeafTargetMeta::SplitSidecar(drain_header) => {
                mutations.put(
                    LogicalKey::DrainHeader {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    },
                    PersistentValue::DrainHeader(drain_header),
                )?;
            }
        }
    }
    for (target, (synopsis, changed)) in synopses {
        if changed {
            let key = if is_split {
                LogicalKey::DrainSynopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                }
            } else {
                LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                }
            };
            mutations.put(key, PersistentValue::PartitionSynopsis(synopsis))?;
        }
    }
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

/// Atomically moves one batch of verified `(child, entry, target)` Child Entries
/// from the draining source to their chosen targets.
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
    moves: Vec<(PartitionKey, ChildEntry, PartitionKey)>,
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
    moves: Vec<(PartitionKey, ChildEntry, PartitionKey)>,
    movement: Movement,
) -> Result<(usize, Vec<PartitionKey>)> {
    if moves.is_empty() {
        return Ok((0, Vec::new()));
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();

    let mut seen_children = BTreeSet::new();
    for &(child, _, target) in &moves {
        if source == target || !seen_children.insert(child) {
            return Err(corrupt());
        }
    }
    let mut targets: Vec<PartitionKey> = moves.iter().map(|&(_, _, target)| target).collect();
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
        if movement == Movement::Split
            && !matches!(
                header.transition(),
                PartitionTransition::ReceivingSplit { source: s } if s == source
            )
        {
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
    // draining into exactly these targets at an internal level (`level > 1`).
    if source_header.level() <= 1 || source_header.state() != movement.source_state() {
        return Err(corrupt());
    }
    if movement == Movement::Split {
        let PartitionTransition::DrainingSplit { left, right } = source_header.transition() else {
            return Err(corrupt());
        };
        if targets.iter().any(|&t| t != left && t != right) {
            return Err(corrupt());
        }
    }
    for target_header in target_headers.values() {
        if target_header.level() != source_header.level() {
            return Err(corrupt());
        }
    }

    let moved = moves.len();
    let moved_u32 = u32::try_from(moved).map_err(|_| corrupt())?;
    let mut mutations = txn.mutations();
    let mut source_removed = Vec::with_capacity(moved);
    let mut source_digest_removed = 0_u128;
    let mut target_deltas: BTreeMap<PartitionKey, (Vec<PartitionKey>, u128)> = BTreeMap::new();
    for (child, entry, target) in moves {
        let entry_digest =
            child_entry_digest_u128(child, entry.centroid(), entry.model().dispersion());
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
        let (mut added, digest_added) = target_deltas.remove(&target).ok_or_else(corrupt)?;
        added.sort_unstable();
        let added_u32 = u32::try_from(added.len()).map_err(|_| corrupt())?;
        let updated = header.apply_internal_membership_commit(added_u32, 0, digest_added, 0)?;
        stage_child_delta(
            &mut mutations,
            index,
            tree_key,
            target,
            updated.cache_epoch(),
            added,
            Vec::new(),
        )?;
        mutations.put(
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            },
            PersistentValue::PartitionHeader(updated),
        )?;
        if let Some(&initial) = initial_target_headers.get(&target) {
            maintenance_hints::stage_transition(
                &mut mutations,
                manifest.config(),
                index,
                tree_key,
                target,
                initial,
                updated,
            )?;
            if maintenance_hints::is_actionable(manifest.config(), target, updated) {
                followups.push(target);
            }
        }
    }
    txn.apply_final(mutations).await?;
    Ok((moved, followups))
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use crate::api::{DataType, FieldSchema, IndexConfig, LogicalIndexId, Metric, SynopsisConfig};
    use crate::storage::backend::AdmissionBudget;
    use crate::storage::keys::TreeKey;
    use crate::storage::test_support::{empty_tree_key, id, pk};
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
            DrainHeader, LeafEntry, PartitionHeader, PartitionSynopsis, PartitionTransition,
            PersistentValue, RecordLocation, ValueCodec,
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

            let make_raw_leaf = |field_val: i64| -> Bytes {
                let fields = if with_synopsis {
                    vec![Value::I64(field_val)]
                } else {
                    Vec::new()
                };
                let code = ValidatedRaBitQ::quantize(&[1.0_f32, 0.5_f32])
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

            // ---- Split raw relocation ----
            let mut raw = RawRelocTxn::default();
            let r1 = Bytes::from_static(b"r1");
            let r2 = Bytes::from_static(b"r2");
            let gone = Bytes::from_static(b"gone");
            let raw_e1 = make_raw_leaf(10);
            let raw_e2 = make_raw_leaf(40);

            put_kv(
                &mut raw,
                &LogicalKey::Header {
                    index: id(7),
                    tree_key: tk.clone(),
                    partition: pk(1),
                },
                &PersistentValue::PartitionHeader(
                    PartitionHeader::new(
                        1,
                        2,
                        1,
                        None,
                        PartitionTransition::DrainingSplit {
                            left: pk(2),
                            right: pk(3),
                        },
                    )
                    .unwrap(),
                ),
            );
            for target in [pk(2), pk(3)] {
                put_kv(
                    &mut raw,
                    &LogicalKey::DrainHeader {
                        index: id(7),
                        tree_key: tk.clone(),
                        partition: target,
                    },
                    &PersistentValue::DrainHeader(DrainHeader::empty(pk(1))),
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
                    })
                })
                .collect();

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
                    PartitionHeader::new(1, 1, 1, Some(pk(1)), PartitionTransition::Merging)
                        .unwrap(),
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
                    PartitionHeader::new(1, 2, 1, Some(pk(1)), PartitionTransition::Ready).unwrap(),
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
            let (moved, followups) =
                relocate_raw_leaf_entries_with_followups(&mut merge_txn, &tk, pk(4), moves)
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
                read_raw_leaf_drain_candidates(&mut bad_txn, &tk, pk(1), &[r1])
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        }
    }

    #[test]
    fn atomic_leaf_split_budget_estimate_respects_count_bytes_overhead_and_removal_mode() {
        let config = IndexConfig::new(4, Metric::L2)
            .expect("config")
            .with_fields(vec![FieldSchema::new("x", DataType::I64).expect("field")])
            .expect("fields")
            .with_leaf_partition_entries(2, 4)
            .expect("leaf entries");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [3; 32]).unwrap();
        let tk = empty_tree_key();
        let entries: Vec<(Bytes, Bytes)> = (0_u32..5)
            .map(|i| (Bytes::from(format!("rec-{i}")), Bytes::from(vec![0_u8; 64])))
            .collect();

        // Exact estimate on non-root TransactionalClear vs PointDeletes:
        // PointDeletes adds `entries.len()` source LeafEntry deletes plus Header/Synopsis
        // deletes instead of one range clear, so it requires strictly more mutations.
        let clear_est = super::atomic_leaf_split_estimate(
            &manifest,
            &tk,
            pk(2),
            &entries,
            true,
            crate::storage::topology::SourceRemoval::TransactionalClear,
            16,
        )
        .expect("clear estimate");
        let point_est = super::atomic_leaf_split_estimate(
            &manifest,
            &tk,
            pk(2),
            &entries,
            true,
            crate::storage::topology::SourceRemoval::PointDeletes,
            16,
        )
        .expect("point estimate");
        assert!(point_est.mutations > clear_est.mutations);
        assert!(point_est.physical_bytes > clear_est.physical_bytes);

        // Exact boundary fit passes, and shaving 1 mutation or 1 byte rejects.
        let exact_budget = AdmissionBudget {
            max_mutations: clear_est.mutations,
            max_mutation_bytes: clear_est.physical_bytes,
            mutation_key_overhead_bytes: 16,
        };
        assert!(super::atomic_leaf_split_fits_budget(
            &manifest,
            &tk,
            pk(2),
            &entries,
            true,
            crate::storage::topology::SourceRemoval::TransactionalClear,
            exact_budget,
        ));
        assert!(!super::atomic_leaf_split_fits_budget(
            &manifest,
            &tk,
            pk(2),
            &entries,
            true,
            crate::storage::topology::SourceRemoval::TransactionalClear,
            AdmissionBudget {
                max_mutations: clear_est.mutations - 1,
                ..exact_budget
            },
        ));
        assert!(!super::atomic_leaf_split_fits_budget(
            &manifest,
            &tk,
            pk(2),
            &entries,
            true,
            crate::storage::topology::SourceRemoval::TransactionalClear,
            AdmissionBudget {
                max_mutation_bytes: clear_est.physical_bytes - 1,
                ..exact_budget
            },
        ));

        // Inline TreeManifest reservation charges +1 mutation over pooled reservation.
        assert!(!super::atomic_leaf_split_fits_budget(
            &manifest,
            &tk,
            pk(2),
            &entries,
            false,
            crate::storage::topology::SourceRemoval::TransactionalClear,
            exact_budget,
        ));

        // Root never uses clear_range, so both removal modes yield identical estimates.
        let root_clear = super::atomic_leaf_split_estimate(
            &manifest,
            &tk,
            pk(1),
            &entries,
            true,
            crate::storage::topology::SourceRemoval::TransactionalClear,
            0,
        )
        .expect("root clear");
        let root_point = super::atomic_leaf_split_estimate(
            &manifest,
            &tk,
            pk(1),
            &entries,
            true,
            crate::storage::topology::SourceRemoval::PointDeletes,
            0,
        )
        .expect("root point");
        assert_eq!(root_clear.mutations, root_point.mutations);
        assert_eq!(root_clear.physical_bytes, root_point.physical_bytes);
        assert_eq!(root_clear.affected_bytes, root_point.affected_bytes);
    }
}
