//! Shared two-phase bounded drain engine for the split and merge state machines.
//!
//! Draining stores no durable cursor: a short read snapshot scans the source's
//! current smallest entries across bounded pages, cutting each batch dynamically
//! against actual scanned key/value byte lengths, distinct target count,
//! `AdmissionBudget`, and [`MAX_TXN_AFFECTED_BYTES`]. Routing vectors are loaded
//! in that read snapshot so write transactions copy raw `LeafEntry` bytes
//! verbatim without reading `VectorRecord`s or running FWHT.
//!
//! Both state machines share key warming ([`warm_drain_keys`]), remaining-count
//! accounting ([`checked_remaining`]), and `remaining == 0` completion chaining
//! ([`finish_drain_step`]).

use std::collections::BTreeSet;
use std::future::Future;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::observe::labels::FixupKind;
use crate::search::numeric::decode_canonical_le_f32s_into;
use crate::storage::backend::{AdmissionBudget, ReadOps, ScanLimits, WriteTxn};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::values::{
    DRAIN_HEADER_ENCODED_LEN, IndexManifest, MAX_LEAF_PARTITION_HEADER_ENCODED_LEN,
    PartitionHeader, ValueCodec, record_location_encoded_len,
};
use crate::storage::{
    LogicalRange, MAX_TXN_AFFECTED_BYTES, ReadLogicalTxn, WriteLogicalTxn, mutation_affected_bytes,
};

use super::fixup::{StepError, StepOutcome, StepResult, StepStatus};

/// Target physical mutation byte ceiling for one internal drain batch (`4 MiB`),
/// further capped by `AdmissionBudget::max_mutation_bytes` and
/// [`MAX_TXN_AFFECTED_BYTES`]. At 1536d (~6.2 KiB/child), 4 MiB moves ~620–670
/// children per transaction (4–5x fewer transactions and `ChildDelta` bumps than
/// a fixed 128-child batch).
const INTERNAL_DRAIN_TARGET_BYTES: usize = 4 * 1024 * 1024;

/// Upper bound on Child Entries moved in one internal drain transaction so
/// low-dimensional indexes keep per-transaction conflict windows bounded.
const MAX_INTERNAL_DRAIN_ITEMS: usize = 1_024;

/// Maximum encoded bytes requested per backend scan page while assembling one
/// drain batch.
const DRAIN_SCAN_PAGE_BYTES: usize = 1_048_576;

/// Encoded byte length of a `Manifest(index)` logical key (`1 scope + 8 index + 1 kind`).
const MANIFEST_KEY_LEN: usize = 10;

/// Exact encoded length of a `Ready` or `Merging` leaf `PartitionHeader`
/// (`1 tag + 4 level + 4 count + 8 epoch + 8 parent_hint + 1 state`).
const LEAF_SIMPLE_HEADER_ENCODED_LEN: usize = 26;

/// Trailing internal `PartitionHeader` fields (`8 child_edits + 8 graph_epoch
/// + 8 graph_edits + 16 child_digest`).
const INTERNAL_HEADER_EXTRA_LEN: usize = 40;

const INTERNAL_SIMPLE_HEADER_ENCODED_LEN: usize =
    LEAF_SIMPLE_HEADER_ENCODED_LEN + INTERNAL_HEADER_EXTRA_LEN;
const INTERNAL_RECEIVING_SPLIT_HEADER_ENCODED_LEN: usize =
    LEAF_SIMPLE_HEADER_ENCODED_LEN + 8 + INTERNAL_HEADER_EXTRA_LEN;
const INTERNAL_DRAINING_SPLIT_HEADER_ENCODED_LEN: usize =
    MAX_LEAF_PARTITION_HEADER_ENCODED_LEN + INTERNAL_HEADER_EXTRA_LEN;

/// Fixed `ChildDelta` framing (`1 tag + 4 added_len + 4 removed_len`); each
/// moved child appends 8 bytes to the source delta and 8 bytes to its target delta.
const CHILD_DELTA_BASE_ENCODED_LEN: usize = 9;
const CHILD_DELTA_PER_ENTRY_BYTES: usize = 16;

/// Encoded `PartitionKey` width appended to partition-metadata keys for
/// `ChildEntry` and `ChildDelta` keys.
const PARTITION_KEY_BYTES: usize = 8;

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

/// Exact encoded byte length of `LogicalKey::Location { index, id }` without
/// allocating the key bytes (`1 scope + 8 index + 1 kind + escaped_id + 1 subkind`).
fn location_key_len(id: &[u8]) -> usize {
    let zeros = id.iter().filter(|&&b| b == 0x00).count();
    13 + id.len() + zeros
}

/// Exact per-transaction cost model for one drain batch, parameterized by
/// schema, Tree Key, partition level, drain mode, and Backend `AdmissionBudget`.
#[derive(Clone, Copy, Debug)]
pub(super) struct DrainCostModel {
    base: TxnCharge,
    per_target: TxnCharge,
    location_val_len: usize,
    overhead: usize,
    max_mutations: usize,
    max_phys_bytes: usize,
}

impl DrainCostModel {
    pub(super) fn new(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        is_leaf: bool,
        mode: DrainMode,
        budget: AdmissionBudget,
    ) -> Result<Self> {
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let overhead = budget.mutation_key_overhead_bytes;
        let meta_k = keys::partition_metadata_key_len(tree_key);
        let hint_k = keys::maintenance_hint_key_len(tree_key);
        let child_k = meta_k.checked_add(PARTITION_KEY_BYTES).ok_or_else(limit)?;
        let is_split = mode == DrainMode::Split;
        let has_synopsis = manifest.has_synopsis();

        let manifest_read = read_only_charge(MANIFEST_KEY_LEN, overhead).ok_or_else(limit)?;
        let source_header_read = read_only_charge(meta_k, overhead).ok_or_else(limit)?;

        let (base, per_target, max_phys_bytes) = if is_leaf {
            let source_header_len = if is_split {
                MAX_LEAF_PARTITION_HEADER_ENCODED_LEN
            } else {
                LEAF_SIMPLE_HEADER_ENCODED_LEN
            };
            let mut base = manifest_read
                .checked_add(source_header_read)
                .and_then(|c| {
                    c.checked_add(point_write_charge(meta_k, source_header_len, overhead)?)
                })
                .ok_or_else(limit)?;

            let synopsis_write = if has_synopsis {
                point_write_charge(meta_k, manifest.maximum_synopsis_encoded_len(), overhead)
                    .ok_or_else(limit)?
            } else {
                TxnCharge::default()
            };
            let synopsis_read = if has_synopsis {
                read_only_charge(meta_k, overhead).ok_or_else(limit)?
            } else {
                TxnCharge::default()
            };

            let per_target = if is_split {
                // Split warms both target DrainHeaders (+ DrainSynopses) upfront
                // even if a 1-entry batch only writes one target.
                let warm_both = read_only_charge(meta_k, overhead)
                    .and_then(|c| c.checked_add(synopsis_read))
                    .and_then(|c| c.checked_mul(2))
                    .ok_or_else(limit)?;
                base = base.checked_add(warm_both).ok_or_else(limit)?;
                point_write_charge(meta_k, DRAIN_HEADER_ENCODED_LEN, overhead)
                    .and_then(|c| c.checked_add(synopsis_write))
                    .ok_or_else(limit)?
            } else {
                // Each distinct Ready merge target reads + writes Header,
                // optional Synopsis, and up to one MaintenanceHint transition.
                read_only_charge(meta_k, overhead)
                    .and_then(|c| c.checked_add(synopsis_read))
                    .and_then(|c| {
                        c.checked_add(point_write_charge(
                            meta_k,
                            LEAF_SIMPLE_HEADER_ENCODED_LEN,
                            overhead,
                        )?)
                    })
                    .and_then(|c| c.checked_add(synopsis_write))
                    .and_then(|c| c.checked_add(point_write_charge(hint_k, 0, overhead)?))
                    .ok_or_else(limit)?
            };
            (base, per_target, budget.max_mutation_bytes)
        } else {
            let source_header_len = if is_split {
                INTERNAL_DRAINING_SPLIT_HEADER_ENCODED_LEN
            } else {
                INTERNAL_SIMPLE_HEADER_ENCODED_LEN
            };
            let target_header_len = if is_split {
                INTERNAL_RECEIVING_SPLIT_HEADER_ENCODED_LEN
            } else {
                INTERNAL_SIMPLE_HEADER_ENCODED_LEN
            };
            // Each touched internal partition writes one ChildDelta and may
            // delete one expired rolling-window ChildDelta.
            let child_delta_fixed =
                point_write_charge(child_k, CHILD_DELTA_BASE_ENCODED_LEN, overhead)
                    .and_then(|c| c.checked_add(point_write_charge(child_k, 0, overhead)?))
                    .ok_or_else(limit)?;
            let mut base = manifest_read
                .checked_add(source_header_read)
                .and_then(|c| {
                    c.checked_add(point_write_charge(meta_k, source_header_len, overhead)?)
                })
                .and_then(|c| c.checked_add(child_delta_fixed))
                .ok_or_else(limit)?;

            let per_target = if is_split {
                let warm_both = read_only_charge(meta_k, overhead)
                    .and_then(|c| c.checked_mul(2))
                    .ok_or_else(limit)?;
                base = base.checked_add(warm_both).ok_or_else(limit)?;
                point_write_charge(meta_k, target_header_len, overhead)
                    .and_then(|c| c.checked_add(child_delta_fixed))
                    .ok_or_else(limit)?
            } else {
                read_only_charge(meta_k, overhead)
                    .and_then(|c| {
                        c.checked_add(point_write_charge(meta_k, target_header_len, overhead)?)
                    })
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
            location_val_len: record_location_encoded_len(tree_key),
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
        let loc_k = location_key_len(id);
        let charge = read_only_charge(raw_key_len, self.overhead)
            .and_then(|c| c.checked_add(read_only_charge(loc_k, self.overhead)?))
            .and_then(|c| {
                c.checked_add(point_write_charge(raw_key_len, raw_val_len, self.overhead)?)
            })
            .and_then(|c| c.checked_add(point_write_charge(raw_key_len, 0, self.overhead)?))
            .and_then(|c| {
                c.checked_add(point_write_charge(
                    loc_k,
                    self.location_val_len,
                    self.overhead,
                )?)
            });
        charge.ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    fn child_entry_charge(&self, raw_key_len: usize, raw_val_len: usize) -> Result<TxnCharge> {
        let delta_growth = TxnCharge {
            mutations: 0,
            phys_bytes: CHILD_DELTA_PER_ENTRY_BYTES,
            affected_bytes: CHILD_DELTA_PER_ENTRY_BYTES,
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
/// Keys with tightly packed row-major centroids (`children.len() * dim`).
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

/// Validates and extracts one child Partition Key and appends its centroid
/// components into `flat_centroids` from a raw scanned `ChildEntry` pair.
pub(super) fn parse_raw_child_entry(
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
    let _ = codec.decode_child_entry_into(raw_value, flat_centroids)?;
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
    tree_key: &TreeKey,
    source: PartitionKey,
    header: PartitionHeader,
    mode: DrainMode,
    budget: AdmissionBudget,
) -> Result<Option<ScannedBatch>> {
    if header.entry_count() == 0 {
        return Ok(None);
    }
    let is_leaf = header.level() == 1;
    let cost = DrainCostModel::new(manifest, tree_key, is_leaf, mode, budget)?;
    let (range, max_items) = if is_leaf {
        // Capping at `2 * max_leaf_partition_entries` drains a newly-split leaf
        // (e.g. max + 1 = 129 entries) in one batch while keeping conflict blast
        // radius bounded.
        let limit = (manifest.config().max_leaf_partition_entries() as usize)
            .saturating_mul(2)
            .min(header.entry_count() as usize);
        (
            LogicalRange::leaf_entries(manifest, tree_key, source)?,
            limit,
        )
    } else {
        let limit = MAX_INTERNAL_DRAIN_ITEMS.min(header.entry_count() as usize);
        (
            LogicalRange::child_entries(manifest, tree_key, source)?,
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

/// Target metadata keys warmed before one drain write attempt.
pub(super) enum WarmTargets<'a> {
    /// Fixed `[left, right]` split leaf targets (`DrainHeader` + optional
    /// `DrainSynopsis` only, avoiding conflicts with foreground target writes).
    SplitLeaf([PartitionKey; 2]),
    /// Primary `Header` (+ optional `Synopsis` when warming leaf candidates)
    /// for internal split targets or merge targets.
    Primary(&'a [PartitionKey]),
}

/// Source candidate keys warmed before one drain write attempt.
pub(super) enum WarmCandidates<'a> {
    Leaf(&'a [Bytes]),
    Child(&'a [PartitionKey]),
}

/// Warms source authority, target metadata, and all candidate entries/locations
/// in one coalesced `warm_for_update` backend call so revalidation, candidate
/// checks, and relocation execute from the transaction-local cache.
pub(super) async fn warm_drain_keys<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    targets: WarmTargets<'_>,
    candidates: WarmCandidates<'_>,
) -> Result<()> {
    let index = manifest.logical_index_id();
    let has_synopsis = manifest.has_synopsis();
    let is_leaf = matches!(candidates, WarmCandidates::Leaf(_));
    let target_count = match targets {
        WarmTargets::SplitLeaf(_) => 2 * (1 + usize::from(has_synopsis)),
        WarmTargets::Primary(keys) => keys.len() * (1 + usize::from(is_leaf && has_synopsis)),
    };
    let candidate_count = match candidates {
        WarmCandidates::Leaf(ids) => ids.len() * 2,
        WarmCandidates::Child(children) => children.len(),
    };
    let mut warm_keys = Vec::with_capacity(1 + target_count + candidate_count);
    warm_keys.push(LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition: source,
    });
    match targets {
        WarmTargets::SplitLeaf(pair) => {
            for target in pair {
                warm_keys.push(LogicalKey::DrainHeader {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
                if has_synopsis {
                    warm_keys.push(LogicalKey::DrainSynopsis {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    });
                }
            }
        }
        WarmTargets::Primary(keys) => {
            for &target in keys {
                warm_keys.push(LogicalKey::Header {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
                if is_leaf && has_synopsis {
                    warm_keys.push(LogicalKey::Synopsis {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    });
                }
            }
        }
    }
    match candidates {
        WarmCandidates::Leaf(ids) => {
            for id in ids {
                warm_keys.push(LogicalKey::LeafEntry {
                    index,
                    tree_key: tree_key.clone(),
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
                    tree_key: tree_key.clone(),
                    partition: source,
                    child,
                });
            }
        }
    }
    txn.warm_for_update(warm_keys).await
}

/// Computes the exact remaining source entry count after moving `moved` entries.
pub(super) fn checked_remaining(source_count: u32, moved: usize) -> Result<u32> {
    source_count
        .checked_sub(u32::try_from(moved).map_err(|_| Error::new(ErrorKind::Corruption))?)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))
}

/// Unified drain phase outcome consumed by [`finish_drain_step`].
pub(super) enum DrainOutcome {
    /// A drain write transaction committed (`committed_txn == true`) or the
    /// source was already at exact count zero (`committed_txn == false`).
    Drained {
        moved: usize,
        remaining: u32,
        committed_txn: bool,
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
    /// Finalization completed (by this transaction or a peer); carries extra followups.
    Completed(Vec<PartitionKey>),
    /// Source count is unexpectedly non-zero; continue draining.
    NotDrained,
}

/// Shared `DrainOutcome -> remaining == 0 -> finalize -> StepOutcome` chaining
/// used by both the split and merge state machines.
pub(super) async fn finish_drain_step<F, Fut>(
    kind: FixupKind,
    drain: DrainOutcome,
    on_source_advanced: impl FnOnce() -> Vec<PartitionKey>,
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
            committed_txn,
            mut followups,
        } => match finalize().await {
            Ok(FinalizeStep::Completed(extra)) => {
                followups.extend(extra);
                Ok(StepOutcome {
                    kind,
                    status: StepStatus::TopologyCompleted {
                        drained_entries: committed_txn.then_some(moved),
                    },
                    followups,
                })
            }
            Ok(FinalizeStep::NotDrained) => Ok(StepOutcome {
                kind,
                status: StepStatus::Drained { moved },
                followups,
            }),
            Err(error) => Err(StepError {
                error,
                committed_drain: committed_txn.then_some((moved, followups)),
            }),
        },
        DrainOutcome::Drained {
            moved, followups, ..
        } => Ok(StepOutcome {
            kind,
            status: StepStatus::Drained { moved },
            followups,
        }),
        DrainOutcome::SourceAdvanced => Ok(StepOutcome {
            kind,
            status: StepStatus::TopologyCompleted {
                drained_entries: None,
            },
            followups: on_source_advanced(),
        }),
        DrainOutcome::NotDraining => Ok(StepOutcome {
            kind,
            status: StepStatus::Idle {
                wait_for_completion: false,
            },
            followups: Vec::new(),
        }),
        DrainOutcome::NoReadyTarget => Ok(StepOutcome {
            kind,
            status: StepStatus::Stalled,
            followups: Vec::new(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use crate::api::{
        DataType, ErrorKind, FieldSchema, IndexConfig, LogicalIndexId, Metric, PartitionKey,
        SynopsisConfig,
    };
    use crate::storage::backend::AdmissionBudget;
    use crate::storage::keys::TreeKey;
    use crate::storage::values::{IndexLifecycle, IndexManifest};

    use super::{DrainCostModel, DrainMode, INTERNAL_DRAIN_TARGET_BYTES, MAX_INTERNAL_DRAIN_ITEMS};

    fn pk(n: u64) -> PartitionKey {
        PartitionKey::new(n).expect("nonzero")
    }

    fn fdb_budget() -> AdmissionBudget {
        AdmissionBudget {
            max_mutations: 10_000,
            max_mutation_bytes: 9_000_000,
            mutation_key_overhead_bytes: 263,
        }
    }

    #[test]
    fn bloom_string_merge_charges_actual_bytes_and_distinct_targets_without_collapse() {
        // 4 Bloom+String fields (~45 KiB maximum synopsis) with short actual
        // record IDs and string field payloads.
        let bloom = SynopsisConfig::MinMaxBloom {
            expected_distinct: NonZeroU32::new(512).expect("nonzero"),
            false_positive_rate: 0.01,
        };
        let fields = (0..4)
            .map(|i| {
                FieldSchema::new(format!("tag_{i}"), DataType::String)
                    .unwrap()
                    .with_synopsis(bloom.clone())
                    .unwrap()
            })
            .collect();
        let config = IndexConfig::new(128, Metric::L2)
            .unwrap()
            .with_fields(fields)
            .unwrap();
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            config,
            [0; 32],
        )
        .unwrap();
        let tk = TreeKey::encode(&[], &[]).unwrap();
        let budget = AdmissionBudget {
            max_mutations: 10_000,
            max_mutation_bytes: 1 << 20, // 1 MiB tight budget
            mutation_key_overhead_bytes: 263,
        };
        let cost = DrainCostModel::new(&manifest, &tk, true, DrainMode::Merge, budget).unwrap();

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
            "128 actual-byte entries across 2 Bloom+String targets must fit in one 1 MiB batch"
        );

        // When every entry hits a distinct target, the cut shrinks gracefully to
        // respect the actual distinct-target synopsis budget instead of failing.
        let all_distinct: Vec<PartitionKey> = (2..130).map(pk).collect();
        let cut_distinct = cost.cut_merge_prefix(&charges, &all_distinct).unwrap();
        assert!((1..128).contains(&cut_distinct));
    }

    #[test]
    fn budget_below_one_entry_returns_limit_exceeded() {
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            IndexConfig::new(16, Metric::L2).unwrap(),
            [0; 32],
        )
        .unwrap();
        let tk = TreeKey::encode(&[], &[]).unwrap();
        let tiny = AdmissionBudget {
            max_mutations: 3, // below 1 source + 2 target + 3 entry = 6
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        };
        let cost = DrainCostModel::new(&manifest, &tk, true, DrainMode::Merge, tiny).unwrap();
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
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            IndexConfig::new(1536, Metric::L2).unwrap(),
            [0; 32],
        )
        .unwrap();
        let tk = TreeKey::encode(&[], &[]).unwrap();
        let cost = DrainCostModel::new(&manifest, &tk, false, DrainMode::Split, fdb_budget())
            .expect("cost model");
        // ChildEntry value length = 1 + 1536 * 4 + 8 = 6153 bytes; key len = 34 bytes.
        let child_charge = cost.child_entry_charge(34, 1 + 1536 * 4 + 8).unwrap();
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

    #[tokio::test]
    async fn finish_drain_step_preserves_committed_drain_on_chained_finalize_error() {
        let err = super::finish_drain_step(
            super::FixupKind::Merge,
            super::DrainOutcome::Drained {
                moved: 5,
                remaining: 0,
                committed_txn: true,
                followups: vec![pk(9)],
            },
            Vec::new,
            || async { Err(super::Error::new(ErrorKind::Cancelled)) },
        )
        .await
        .expect_err("chained finalize error");
        assert_eq!(err.error.kind(), ErrorKind::Cancelled);
        assert_eq!(err.committed_drain, Some((5, vec![pk(9)])));

        // When no drain transaction committed (source was already at count 0),
        // a chained finalize failure carries no committed drain batch.
        let err_uncommitted = super::finish_drain_step(
            super::FixupKind::Split,
            super::DrainOutcome::Drained {
                moved: 0,
                remaining: 0,
                committed_txn: false,
                followups: Vec::new(),
            },
            Vec::new,
            || async { Err(super::Error::new(ErrorKind::ContentionExhausted)) },
        )
        .await
        .expect_err("chained finalize error");
        assert_eq!(err_uncommitted.error.kind(), ErrorKind::ContentionExhausted);
        assert_eq!(err_uncommitted.committed_drain, None);
    }
}
