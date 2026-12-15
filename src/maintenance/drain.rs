//! Shared two-phase bounded drain engine for the split and merge state machines.
//!
//! Draining stores no durable cursor: a short read snapshot scans the source's
//! current smallest entries across bounded pages, cutting each batch dynamically
//! against actual scanned key/value byte lengths, distinct target count,
//! `AdmissionBudget`, and [`MAX_TXN_AFFECTED_BYTES`]. Routing vectors are loaded
//! in that read snapshot so write transactions relocate `LeafEntry` rows
//! (preserving field bytes and re-encoding each sign code against its target
//! `LeafCenter`) without reading `VectorRecord`s or running FWHT.
//!
//! Both state machines share key warming ([`warm_drain_keys`]), remaining-count
//! accounting ([`checked_remaining`]), and `remaining == 0` completion chaining
//! ([`finish_drain_step`]).

use crate::search::rabitq::CodeRef;
use std::collections::BTreeSet;
use std::future::Future;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId};
use crate::search::numeric::decode_canonical_le_f32s_into;
use crate::storage::backend::{AdmissionBudget, ReadOps, ScanLimits, WriteTxn};
use crate::storage::keys::{self, LogicalKey};
use crate::storage::values::{
    CHILD_DELTA_CHILD_ENCODED_LEN, EMPTY_CHILD_DELTA_ENCODED_LEN, IndexManifest,
    LEAF_COUNTER_ENCODED_LEN, MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN, PartitionHeader,
    RECORD_LOCATION_ENCODED_LEN, ValueCodec,
};
use crate::storage::{
    LogicalRange, MAX_TXN_AFFECTED_BYTES, ReadLogicalTxn, WriteLogicalTxn, mutation_affected_bytes,
    topology,
};

use super::fixup::{StepOutcome, StepResult, StepStatus};
use crate::observe::labels::FixupKind;
use crate::observe::metrics;

/// Target physical mutation byte ceiling for one internal drain batch (`4 MiB`),
/// further capped by `AdmissionBudget::max_mutation_bytes` and
/// [`MAX_TXN_AFFECTED_BYTES`]. At 1536d (~6.2 KiB/child), 4 MiB moves ~620–670
/// children per transaction.
const INTERNAL_DRAIN_TARGET_BYTES: usize = 4 * 1024 * 1024;

/// Upper bound on Child Entries moved in one internal drain transaction so
/// low-dimensional indexes keep per-transaction conflict windows bounded.
const MAX_INTERNAL_DRAIN_ITEMS: usize = 1_024;

/// Maximum encoded bytes requested per backend scan page while assembling one
/// drain batch.
const DRAIN_SCAN_PAGE_BYTES: usize = 1_048_576;

/// Which structural drain protocol is assembling a batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DrainMode {
    /// Fixed 2-target `DrainingSplit -> ReceivingSplit` drain.
    Split,
    /// Dynamic multi-target `Merging -> Ready` drain.
    Merge,
}

/// Accumulated transaction charge: physical mutation count, physical mutation
/// bytes (including adapter per-key overhead), and conservative affected-data
/// bytes (protected reads + point writes).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct TxnCharge {
    mutations: usize,
    phys_bytes: usize,
    affected_bytes: usize,
}

impl TxnCharge {
    fn checked_add(self, rhs: Self) -> Option<Self> {
        Some(Self {
            mutations: self.mutations.checked_add(rhs.mutations)?,
            phys_bytes: self.phys_bytes.checked_add(rhs.phys_bytes)?,
            affected_bytes: self.affected_bytes.checked_add(rhs.affected_bytes)?,
        })
    }

    fn checked_mul(self, factor: usize) -> Option<Self> {
        Some(Self {
            mutations: self.mutations.checked_mul(factor)?,
            phys_bytes: self.phys_bytes.checked_mul(factor)?,
            affected_bytes: self.affected_bytes.checked_mul(factor)?,
        })
    }

    const fn fits(self, max_mutations: usize, max_phys_bytes: usize) -> bool {
        self.mutations <= max_mutations
            && self.phys_bytes <= max_phys_bytes
            && self.affected_bytes <= MAX_TXN_AFFECTED_BYTES
    }
}

fn read_only_charge(key_len: usize, overhead: usize) -> Option<TxnCharge> {
    let affected_bytes = key_len
        .checked_add(overhead)?
        .checked_mul(2)?
        .checked_add(64)?;
    Some(TxnCharge {
        mutations: 0,
        phys_bytes: 0,
        affected_bytes,
    })
}

fn point_write_charge(key_len: usize, value_len: usize, overhead: usize) -> Option<TxnCharge> {
    let phys_bytes = key_len.checked_add(value_len)?.checked_add(overhead)?;
    let affected_bytes = mutation_affected_bytes(key_len, value_len, overhead).ok()?;
    Some(TxnCharge {
        mutations: 1,
        phys_bytes,
        affected_bytes,
    })
}

/// Exact per-transaction cost model for one drain batch, parameterized by
/// partition level, drain mode, and Backend `AdmissionBudget`.
#[derive(Clone, Copy, Debug)]
pub(super) struct DrainCostModel {
    base: TxnCharge,
    per_target: TxnCharge,
    overhead: usize,
    max_mutations: usize,
    max_phys_bytes: usize,
}

impl DrainCostModel {
    pub(super) fn new(is_leaf: bool, mode: DrainMode, budget: AdmissionBudget) -> Result<Self> {
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let overhead = budget.mutation_key_overhead_bytes;
        let meta_k = keys::PARTITION_METADATA_KEY_LEN;
        let counter_k = keys::LEAF_COUNTER_KEY_LEN;
        let hint_k = keys::MAINTENANCE_HINT_KEY_LEN;
        let child_k = keys::PARTITION_CHILD_KEY_LEN;
        let is_split = mode == DrainMode::Split;

        let manifest_read = read_only_charge(keys::MANIFEST_KEY_LEN, overhead).ok_or_else(limit)?;
        let source_header_read = read_only_charge(meta_k, overhead).ok_or_else(limit)?;

        // Leaf counts move through counter adds; internal Header writes are
        // charged at the level's maximum encoded length.
        let (base, per_target, max_phys_bytes) = if is_leaf {
            // Source: Header + counter reads and one counter add.
            let view_read = read_only_charge(meta_k, overhead)
                .and_then(|c| c.checked_add(read_only_charge(counter_k, overhead)?))
                .ok_or_else(limit)?;
            let counter_add = point_write_charge(counter_k, LEAF_COUNTER_ENCODED_LEN, overhead)
                .ok_or_else(limit)?;
            let mut base = manifest_read
                .checked_add(view_read)
                .and_then(|c| c.checked_add(counter_add))
                .ok_or_else(limit)?;

            let per_target = if is_split {
                // Split reads both targets' views upfront even if a 1-entry
                // batch only writes one target.
                base = view_read
                    .checked_mul(2)
                    .and_then(|c| base.checked_add(c))
                    .ok_or_else(limit)?;
                counter_add
            } else {
                // Each distinct Ready merge target reads its view and writes a
                // counter add with its MaintenanceHint mark.
                view_read
                    .checked_add(counter_add)
                    .and_then(|c| c.checked_add(point_write_charge(hint_k, 0, overhead)?))
                    .ok_or_else(limit)?
            };
            (base, per_target, budget.max_mutation_bytes)
        } else {
            let header_len = MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN;
            // Each touched internal partition writes one ChildDelta and may
            // delete one expired rolling-window ChildDelta.
            let child_delta_fixed =
                point_write_charge(child_k, EMPTY_CHILD_DELTA_ENCODED_LEN, overhead)
                    .and_then(|c| c.checked_add(point_write_charge(child_k, 0, overhead)?))
                    .ok_or_else(limit)?;
            let mut base = manifest_read
                .checked_add(source_header_read)
                .and_then(|c| c.checked_add(point_write_charge(meta_k, header_len, overhead)?))
                .and_then(|c| c.checked_add(child_delta_fixed))
                .ok_or_else(limit)?;

            let per_target = if is_split {
                let warm_both = read_only_charge(meta_k, overhead)
                    .and_then(|c| c.checked_mul(2))
                    .ok_or_else(limit)?;
                base = base.checked_add(warm_both).ok_or_else(limit)?;
                point_write_charge(meta_k, header_len, overhead)
                    .and_then(|c| c.checked_add(child_delta_fixed))
                    .ok_or_else(limit)?
            } else {
                read_only_charge(meta_k, overhead)
                    .and_then(|c| c.checked_add(point_write_charge(meta_k, header_len, overhead)?))
                    .and_then(|c| c.checked_add(child_delta_fixed))
                    .and_then(|c| c.checked_add(point_write_charge(hint_k, 0, overhead)?))
                    .ok_or_else(limit)?
            };
            (
                base,
                per_target,
                budget.max_mutation_bytes.min(INTERNAL_DRAIN_TARGET_BYTES),
            )
        };

        Ok(Self {
            base,
            per_target,
            overhead,
            max_mutations: budget.max_mutations,
            max_phys_bytes,
        })
    }

    fn leaf_entry_charge(
        &self,
        raw_key_len: usize,
        raw_val_len: usize,
        id: &[u8],
    ) -> Result<TxnCharge> {
        let loc_k = keys::location_key_len(id);
        // The source `LeafEntry` is read plain (unprotected, so uncharged); only
        // its `RecordLocation` read is protected.
        let charge = read_only_charge(loc_k, self.overhead)
            .and_then(|c| {
                c.checked_add(point_write_charge(raw_key_len, raw_val_len, self.overhead)?)
            })
            .and_then(|c| c.checked_add(point_write_charge(raw_key_len, 0, self.overhead)?))
            .and_then(|c| {
                c.checked_add(point_write_charge(
                    loc_k,
                    RECORD_LOCATION_ENCODED_LEN,
                    self.overhead,
                )?)
            });
        charge.ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    fn child_entry_charge(&self, raw_key_len: usize, raw_val_len: usize) -> Result<TxnCharge> {
        // Each moved child is listed in both the source and target ChildDelta.
        let delta_growth = TxnCharge {
            mutations: 0,
            phys_bytes: 2 * CHILD_DELTA_CHILD_ENCODED_LEN,
            affected_bytes: 2 * CHILD_DELTA_CHILD_ENCODED_LEN,
        };
        let charge = read_only_charge(raw_key_len, self.overhead)
            .and_then(|c| {
                c.checked_add(point_write_charge(raw_key_len, raw_val_len, self.overhead)?)
            })
            .and_then(|c| c.checked_add(point_write_charge(raw_key_len, 0, self.overhead)?))
            .and_then(|c| c.checked_add(delta_growth));
        charge.ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    fn fits_entries(&self, entries_charge: TxnCharge, distinct_targets: usize) -> bool {
        let Some(targets_charge) = self.per_target.checked_mul(distinct_targets) else {
            return false;
        };
        let Some(total) = self
            .base
            .checked_add(entries_charge)
            .and_then(|c| c.checked_add(targets_charge))
        else {
            return false;
        };
        total.fits(self.max_mutations, self.max_phys_bytes)
    }

    /// Cuts the longest prefix `k >= 1` of `targets` whose cumulative actual
    /// entry charges plus exact distinct-target overhead fit this model, or
    /// returns [`ErrorKind::LimitExceeded`] if even the first entry does not fit.
    pub(super) fn cut_merge_prefix(
        &self,
        entry_charges: &[TxnCharge],
        targets: &[PartitionKey],
    ) -> Result<usize> {
        debug_assert_eq!(entry_charges.len(), targets.len());
        let mut distinct = BTreeSet::new();
        let mut running = TxnCharge::default();
        let mut cut = 0_usize;
        for (&charge, &target) in entry_charges.iter().zip(targets) {
            let Some(next) = running.checked_add(charge) else {
                break;
            };
            let inserted = distinct.insert(target);
            if !self.fits_entries(next, distinct.len()) {
                if inserted {
                    distinct.remove(&target);
                }
                break;
            }
            running = next;
            cut += 1;
        }
        if cut == 0 {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(cut)
    }
}

/// One drain batch fixed by the read snapshot: leaf Record IDs (extracted from
/// raw keys without decoding `LeafEntry` payloads) or internal child Partition
/// Keys with tightly packed row-major dequantized centroids
/// (`children.len() * dim`).
pub(super) enum DrainBatch {
    Leaf(Vec<Bytes>),
    Child {
        children: Vec<PartitionKey>,
        flat_centroids: Vec<f32>,
    },
}

/// A dynamically cut drain batch paired with its cost model and per-entry
/// charges (used by merge to cut against actual distinct selected targets).
pub(super) struct ScannedBatch {
    pub(super) kind: DrainBatch,
    pub(super) cost: DrainCostModel,
    pub(super) entry_charges: Vec<TxnCharge>,
}

/// Validates and extracts one leaf Record ID from a raw scanned `LeafEntry`
/// key/value pair under `prefix` without decoding or allocating the entry.
pub(super) fn parse_raw_leaf_id(
    prefix: &[u8],
    raw_key: Bytes,
    raw_value: &[u8],
    codec: ValueCodec<'_>,
) -> Result<Bytes> {
    let id = extract_raw_leaf_id(prefix, raw_key)?;
    codec.validate_leaf_entry(raw_value)?;
    Ok(id)
}

/// Extracts one leaf Record ID from a raw scanned `LeafEntry` key under `prefix`
/// without decoding its value yet.
fn extract_raw_leaf_id(prefix: &[u8], raw_key: Bytes) -> Result<Bytes> {
    if !raw_key.starts_with(prefix) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let id = raw_key.slice(prefix.len()..);
    if id.is_empty() || id.len() > keys::MAX_RECORD_ID_BYTES {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok(id)
}

/// Validates and extracts one child Partition Key and appends its dequantized
/// centroid components into `flat_centroids` from a raw scanned `ChildEntry`
/// pair.
fn parse_raw_child_entry(
    prefix: &[u8],
    raw_key: &[u8],
    raw_value: &[u8],
    codec: ValueCodec<'_>,
    flat_centroids: &mut Vec<f32>,
) -> Result<PartitionKey> {
    let suffix = raw_key
        .strip_prefix(prefix)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let bytes: [u8; 8] = suffix
        .try_into()
        .map_err(|_| Error::new(ErrorKind::Corruption))?;
    let child = PartitionKey::new(u64::from_be_bytes(bytes))
        .map_err(|_| Error::new(ErrorKind::Corruption))?;
    let mut codes = Vec::new();
    let (scale, code_norm_squared, _) = codec.decode_child_entry_into(raw_value, &mut codes)?;
    CodeRef {
        scale,
        code_norm_squared,
        codes: &codes,
    }
    .dequantize_into(flat_centroids);
    Ok(child)
}

/// Loads raw `VectorRecord`s for `ids` in one read snapshot, decoding and
/// FWHT-preprocessing each vector through reusable scratch buffers and
/// invoking `on_vector(slot, routing_slice)` in input order.
pub(super) async fn for_each_leaf_routing_vector<'a, T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    ids: impl ExactSizeIterator<Item = &'a Bytes> + Clone,
    mut on_vector: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    if ids.len() == 0 {
        return Ok(());
    }
    let dim = manifest.config().dimension();
    let mut raw_scratch = vec![0.0_f32; dim];
    let mut routing_scratch = vec![0.0_f32; dim];
    let codec = ValueCodec::for_index(manifest);
    let kernel = manifest.vector_kernel()?;
    let raw_records = txn.batch_get_raw_records(ids).await?;
    for (slot, maybe_raw) in raw_records.into_iter().enumerate() {
        let raw = maybe_raw.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        codec.decode_vector_record_with(&raw, |raw_vec| {
            decode_canonical_le_f32s_into(raw_vec, &mut raw_scratch)?;
            kernel
                .preprocess_into(&raw_scratch, &mut routing_scratch)
                .map_err(|_| Error::new(ErrorKind::Corruption))
        })?;
        on_vector(slot, &routing_scratch)?;
    }
    Ok(())
}

/// Loads raw `VectorRecord`s for `ids` in one read snapshot and writes
/// FWHT-preprocessed routing vectors into one contiguous `Vec<f32>`
/// (`ids.len() * dim`, row-major).
pub(super) async fn load_leaf_routing_vectors<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    ids: &[Bytes],
) -> Result<Vec<f32>> {
    let dim = manifest.config().dimension();
    let total = ids
        .len()
        .checked_mul(dim)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    let mut flat = vec![0.0_f32; total];
    for_each_leaf_routing_vector(txn, manifest, ids.iter(), |slot, routing| {
        flat[slot * dim..(slot + 1) * dim].copy_from_slice(routing);
        Ok(())
    })
    .await?;
    Ok(flat)
}

/// Fixes one dynamically byte-budgeted drain batch from the read snapshot: the
/// source's current smallest entries that fit `budget` and
/// [`MAX_TXN_AFFECTED_BYTES`], or `None` when the exact count is already zero.
///
/// For `DrainMode::Split`, the batch is cut against `entries.min(2)` targets.
/// For `DrainMode::Merge`, the scan cuts an optimistic prefix assuming
/// `distinct_targets = 1`; callers subsequently invoke
/// [`DrainCostModel::cut_merge_prefix`] against the actual routed targets.
/// Failing to fit even one entry returns [`ErrorKind::LimitExceeded`]; an exact
/// positive count whose entry range is empty returns [`ErrorKind::Corruption`].
pub(super) async fn next_drain_batch<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    header: PartitionHeader,
    mode: DrainMode,
    budget: AdmissionBudget,
) -> Result<Option<ScannedBatch>> {
    if header.entry_count() == 0 {
        return Ok(None);
    }
    let is_leaf = header.level() == 1;
    let cost = DrainCostModel::new(is_leaf, mode, budget)?;
    let (range, max_items) = if is_leaf {
        // Capping at `2 * max_leaf_partition_entries` drains a newly-split leaf
        // in one batch while keeping conflict blast radius bounded.
        let limit = (manifest.config().max_leaf_partition_entries() as usize)
            .saturating_mul(2)
            .min(header.entry_count() as usize);
        (
            LogicalRange::leaf_entries(manifest, tree_id, source)?,
            limit,
        )
    } else {
        let limit = MAX_INTERNAL_DRAIN_ITEMS.min(header.entry_count() as usize);
        (
            LogicalRange::child_entries(manifest, tree_id, source)?,
            limit,
        )
    };
    let prefix = range.prefix();
    let codec = ValueCodec::for_index(manifest);
    let mut cursor = None;
    let mut running = TxnCharge::default();
    let mut entry_charges = Vec::new();
    let mut leaf_ids = Vec::new();
    let mut children = Vec::new();
    let mut flat_centroids = Vec::new();

    'scan: loop {
        let collected = entry_charges.len();
        if collected >= max_items {
            break;
        }
        let limits = ScanLimits {
            item_limit: max_items - collected,
            byte_limit: DRAIN_SCAN_PAGE_BYTES,
        };
        let (items, next_cursor) = txn
            .scan_raw_validated(&range, cursor.as_ref(), limits)
            .await?;
        if items.is_empty() {
            if entry_charges.is_empty() {
                // Exact Header count disagrees with scanned entry set in one snapshot.
                return Err(Error::new(ErrorKind::Corruption));
            }
            break;
        }
        for (raw_key, raw_value) in items {
            let raw_key_len = raw_key.len();
            let raw_val_len = raw_value.len();
            if is_leaf {
                let id = extract_raw_leaf_id(prefix, raw_key)?;
                let charge = cost.leaf_entry_charge(raw_key_len, raw_val_len, &id)?;
                let next_count = entry_charges.len() + 1;
                let min_targets = match mode {
                    DrainMode::Split => next_count.min(2),
                    DrainMode::Merge => 1,
                };
                let fits = running
                    .checked_add(charge)
                    .is_some_and(|next| cost.fits_entries(next, min_targets));
                if !fits {
                    if entry_charges.is_empty() {
                        return Err(Error::new(ErrorKind::LimitExceeded));
                    }
                    break 'scan;
                }
                codec.validate_leaf_entry(&raw_value)?;
                running = running
                    .checked_add(charge)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                entry_charges.push(charge);
                leaf_ids.push(id);
            } else {
                let charge = cost.child_entry_charge(raw_key_len, raw_val_len)?;
                let next_count = entry_charges.len() + 1;
                let min_targets = match mode {
                    DrainMode::Split => next_count.min(2),
                    DrainMode::Merge => 1,
                };
                let fits = running
                    .checked_add(charge)
                    .is_some_and(|next| cost.fits_entries(next, min_targets));
                if !fits {
                    if entry_charges.is_empty() {
                        return Err(Error::new(ErrorKind::LimitExceeded));
                    }
                    break 'scan;
                }
                let child = parse_raw_child_entry(
                    prefix,
                    &raw_key,
                    &raw_value,
                    codec,
                    &mut flat_centroids,
                )?;
                running = running
                    .checked_add(charge)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                entry_charges.push(charge);
                children.push(child);
            }
        }
        if next_cursor.is_none() {
            break;
        }
        cursor = next_cursor;
    }

    let kind = if is_leaf {
        DrainBatch::Leaf(leaf_ids)
    } else {
        DrainBatch::Child {
            children,
            flat_centroids,
        }
    };
    Ok(Some(ScannedBatch {
        kind,
        cost,
        entry_charges,
    }))
}

/// Target partitions whose views are warmed before one drain write attempt.
pub(super) struct WarmTargets<'a>(pub(super) &'a [PartitionKey]);

/// Source candidate keys warmed before one drain write attempt.
pub(super) enum WarmCandidates<'a> {
    Leaf(&'a [Bytes]),
    Child(&'a [PartitionKey]),
}

/// Warms source and target views, target `LeafCenter`s, and all candidate
/// entries/locations in one coalesced snapshot read, so revalidation,
/// candidate checks, and relocation execute from the transaction-local cache
/// and protect only the keys their outcome depends on.
pub(super) async fn warm_drain_keys<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    WarmTargets(targets): WarmTargets<'_>,
    candidates: WarmCandidates<'_>,
) -> Result<()> {
    let index = manifest.logical_index_id();
    let is_leaf = matches!(candidates, WarmCandidates::Leaf(_));
    let candidate_count = match candidates {
        WarmCandidates::Leaf(ids) => ids.len() * 2,
        WarmCandidates::Child(children) => children.len(),
    };
    let mut warm_keys =
        Vec::with_capacity(2 + targets.len() * (2 + usize::from(is_leaf)) + candidate_count);
    warm_keys.extend(topology::header_keys(index, tree_id, source));
    for &target in targets {
        warm_keys.extend(topology::header_keys(index, tree_id, target));
        if is_leaf {
            // Moved entries are re-encoded against the target's center.
            warm_keys.push(LogicalKey::LeafCenter {
                index,
                tree_id,
                partition: target,
            });
        }
    }
    match candidates {
        WarmCandidates::Leaf(ids) => {
            for id in ids {
                warm_keys.push(LogicalKey::LeafEntry {
                    index,
                    tree_id,
                    partition: source,
                    id: id.clone(),
                });
                warm_keys.push(LogicalKey::Location {
                    index,
                    id: id.clone(),
                });
            }
        }
        WarmCandidates::Child(children) => {
            for &child in children {
                warm_keys.push(LogicalKey::ChildEntry {
                    index,
                    tree_id,
                    partition: source,
                    child,
                });
            }
        }
    }
    txn.batch_get_raw_plain(warm_keys).await.map(drop)
}

/// Computes the exact remaining source entry count after moving `moved` entries.
pub(super) fn checked_remaining(source_count: u32, moved: usize) -> Result<u32> {
    source_count
        .checked_sub(u32::try_from(moved).map_err(|_| Error::new(ErrorKind::Corruption))?)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))
}

/// Unified drain phase outcome consumed by [`finish_drain_step`].
pub(super) enum DrainOutcome {
    /// A drain batch committed `moved > 0` entries, or the source was already
    /// at exact count zero (`moved == 0`).
    Drained {
        moved: usize,
        remaining: u32,
        followups: Vec<PartitionKey>,
    },
    /// The source left its draining state concurrently (e.g., finalized by a peer).
    SourceAdvanced,
    /// The source is not in the expected draining state.
    NotDraining,
    /// Merge-only: no legal same-level `Ready` target exists.
    NoReadyTarget,
}

/// Unified finalization outcome consumed by [`finish_drain_step`].
pub(super) enum FinalizeStep {
    /// Finalization completed (by this transaction or a peer); carries the
    /// completed step's status and extra followups.
    Completed(StepOutcome),
    /// Source count is unexpectedly non-zero; continue draining.
    NotDrained,
}

/// Records one committed drain batch (`moved > 0`) at its commit point, so the
/// metric survives a failure of any chained finalization.
pub(super) fn observe_committed_batch(kind: FixupKind, outcome: &DrainOutcome) {
    if let DrainOutcome::Drained { moved, .. } = *outcome
        && moved > 0
    {
        metrics::fixup_drain_step(kind, moved);
    }
}

/// Shared `DrainOutcome -> remaining == 0 -> finalize -> StepOutcome` chaining
/// used by both the split and merge state machines. A source that advanced
/// concurrently reports `on_source_advanced`'s completed outcome.
///
/// When finalization fails after this step's drain batch committed (`moved >
/// 0`), the step still reports `Drained` with the batch's followups, so the
/// caller sees the commit; the next step re-reads the source at count zero
/// and retries finalization, reporting a persistent failure itself.
pub(super) async fn finish_drain_step<F, Fut>(
    drain: DrainOutcome,
    on_source_advanced: impl FnOnce() -> StepOutcome,
    finalize: F,
) -> StepResult
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<FinalizeStep>>,
{
    match drain {
        DrainOutcome::Drained {
            moved,
            remaining: 0,
            mut followups,
        } => {
            let drained = StepStatus::Drained {
                moved,
                remaining: 0,
            };
            match finalize().await {
                Ok(FinalizeStep::Completed(completed)) => {
                    followups.extend(completed.followups);
                    Ok(StepOutcome {
                        status: completed.status,
                        followups,
                    })
                }
                Ok(FinalizeStep::NotDrained) => Ok(StepOutcome {
                    status: drained,
                    followups,
                }),
                Err(_) if moved > 0 => Ok(StepOutcome {
                    status: drained,
                    followups,
                }),
                Err(error) => Err(error),
            }
        }
        DrainOutcome::Drained {
            moved,
            remaining,
            followups,
        } => Ok(StepOutcome {
            status: StepStatus::Drained { moved, remaining },
            followups,
        }),
        DrainOutcome::SourceAdvanced => Ok(on_source_advanced()),
        DrainOutcome::NotDraining => Ok(StepOutcome::status(StepStatus::Idle)),
        DrainOutcome::NoReadyTarget => Ok(StepOutcome::status(StepStatus::Stalled)),
    }
}

#[cfg(test)]
mod tests {
    use crate::api::{ErrorKind, PartitionKey};
    use crate::storage::backend::AdmissionBudget;

    use super::{DrainCostModel, DrainMode, INTERNAL_DRAIN_TARGET_BYTES, MAX_INTERNAL_DRAIN_ITEMS};

    fn pk(n: u64) -> PartitionKey {
        PartitionKey::new(n).expect("nonzero")
    }

    /// A finalization failure after a committed drain batch still reports the
    /// batch (`Drained` with its followups); without a committed batch it fails.
    #[tokio::test]
    async fn failed_finalize_after_a_committed_batch_reports_the_batch() {
        use super::{DrainOutcome, FinalizeStep, StepOutcome, StepStatus, finish_drain_step};
        let fail = || async {
            Err::<FinalizeStep, _>(crate::api::Error::new(ErrorKind::ContentionExhausted))
        };
        let drained = |moved| DrainOutcome::Drained {
            moved,
            remaining: 0,
            followups: vec![pk(7)],
        };
        let advanced = || StepOutcome::status(StepStatus::Idle);
        let step = finish_drain_step(drained(3), advanced, fail).await.unwrap();
        assert_eq!(
            step.status,
            StepStatus::Drained {
                moved: 3,
                remaining: 0
            }
        );
        assert_eq!(step.followups, vec![pk(7)]);
        let error = finish_drain_step(drained(0), advanced, fail)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ContentionExhausted);
    }

    fn fdb_budget() -> AdmissionBudget {
        AdmissionBudget {
            max_mutations: 10_000,
            max_mutation_bytes: 9_000_000,
            mutation_key_overhead_bytes: 263,
        }
    }

    #[test]
    fn leaf_merge_charges_actual_bytes_and_distinct_targets_within_budget() {
        let budget = AdmissionBudget {
            max_mutations: 10_000,
            max_mutation_bytes: 1 << 20, // 1 MiB tight budget
            mutation_key_overhead_bytes: 263,
        };
        let cost = DrainCostModel::new(true, DrainMode::Merge, budget).unwrap();

        // 128 actual entries (~200B LeafEntry, 16B id) routed across 2 distinct targets.
        let entry_charge = cost
            .leaf_entry_charge(40, 200, b"record-000000001")
            .unwrap();
        let charges = vec![entry_charge; 128];
        let targets: Vec<PartitionKey> = (0..128)
            .map(|i| if i % 2 == 0 { pk(2) } else { pk(3) })
            .collect();
        let cut = cost.cut_merge_prefix(&charges, &targets).unwrap();
        assert_eq!(
            cut, 128,
            "128 actual-byte entries across 2 targets must fit in one 1 MiB batch"
        );

        // Under a tight mutation budget, dispersed targets still shrink cleanly.
        let tight_mutations = AdmissionBudget {
            max_mutations: 100,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 263,
        };
        let tight_cost = DrainCostModel::new(true, DrainMode::Merge, tight_mutations).unwrap();
        let all_distinct: Vec<PartitionKey> = (2..130).map(pk).collect();
        let cut_distinct = tight_cost
            .cut_merge_prefix(&charges, &all_distinct)
            .unwrap();
        assert!((1..128).contains(&cut_distinct));
    }

    #[test]
    fn budget_below_one_entry_returns_limit_exceeded() {
        let tiny = AdmissionBudget {
            max_mutations: 3, // below 1 source + 2 target + 3 entry = 6
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        };
        let cost = DrainCostModel::new(true, DrainMode::Merge, tiny).unwrap();
        let charge = cost.leaf_entry_charge(30, 32, b"r1").unwrap();
        assert_eq!(
            cost.cut_merge_prefix(&[charge], &[pk(2)])
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
    }

    #[test]
    fn internal_drain_at_1536d_packs_512_to_1024_children_within_4mib_target() {
        let cost = DrainCostModel::new(false, DrainMode::Split, fdb_budget()).expect("cost model");
        // ChildEntry value length = 1 + (8 + 1536) + 8 = 1553 bytes; key len = 35 bytes.
        let child_charge = cost.child_entry_charge(35, 1 + (8 + 1536) + 8).unwrap();
        let mut running = super::TxnCharge::default();
        let mut count = 0_usize;
        while count < MAX_INTERNAL_DRAIN_ITEMS {
            let next = running.checked_add(child_charge).unwrap();
            if !cost.fits_entries(next, (count + 1).min(2)) {
                break;
            }
            running = next;
            count += 1;
        }
        assert!(
            (512..=1024).contains(&count),
            "expected 512..=1024 children at 1536d within 4 MiB target, got {count}"
        );
        assert!(running.phys_bytes <= INTERNAL_DRAIN_TARGET_BYTES);
    }
}
