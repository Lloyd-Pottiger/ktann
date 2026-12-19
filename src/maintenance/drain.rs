//! Two-phase bounded drain engine for the expose-then-drain split state machine.
//!
//! Draining stores no durable cursor: a short read snapshot scans the source's
//! current smallest entries across bounded pages, cutting each batch dynamically
//! against actual scanned key/value byte lengths, `AdmissionBudget`, and
//! [`MAX_TXN_AFFECTED_BYTES`]. Routing vectors are loaded in that read snapshot
//! so write transactions relocate `LeafEntry` rows (preserving field bytes and
//! re-encoding each sign code against its target `LeafCenter`) without reading
//! `VectorRecord`s or running FWHT.
//!
//! Also provides shared key warming ([`warm_drain_keys`]) and batch routing
//! vector loading ([`for_each_leaf_routing_vector`]).

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId};
use crate::search::numeric::decode_canonical_le_f32s_into;
use crate::search::rabitq::{CentroidFormat, CodeData, CodeRef};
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

/// Accumulated transaction charge: physical mutation count, physical mutation
/// bytes (including adapter per-key overhead), and conservative affected-data
/// bytes (protected reads + point writes).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct TxnCharge {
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

/// Exact per-transaction cost model for one split drain batch, parameterized
/// by partition level and Backend `AdmissionBudget`.
#[derive(Clone, Copy, Debug)]
struct DrainCostModel {
    base: TxnCharge,
    per_target: TxnCharge,
    overhead: usize,
    max_mutations: usize,
    max_phys_bytes: usize,
}

impl DrainCostModel {
    fn new(is_leaf: bool, budget: AdmissionBudget) -> Result<Self> {
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let overhead = budget.mutation_key_overhead_bytes;
        let meta_k = keys::PARTITION_METADATA_KEY_LEN;
        let counter_k = keys::LEAF_COUNTER_KEY_LEN;
        let child_k = keys::PARTITION_CHILD_KEY_LEN;

        let manifest_read = read_only_charge(keys::MANIFEST_KEY_LEN, overhead).ok_or_else(limit)?;
        let source_header_read = read_only_charge(meta_k, overhead).ok_or_else(limit)?;

        // Leaf counts move through counter adds; internal Header writes are
        // charged at the level's maximum encoded length.
        let (base, per_target, max_phys_bytes) = if is_leaf {
            // Source: Header + counter reads and one counter add; split reads
            // both targets' views upfront even if a 1-entry batch only writes
            // one target.
            let view_read = read_only_charge(meta_k, overhead)
                .and_then(|c| c.checked_add(read_only_charge(counter_k, overhead)?))
                .ok_or_else(limit)?;
            let counter_add = point_write_charge(counter_k, LEAF_COUNTER_ENCODED_LEN, overhead)
                .ok_or_else(limit)?;
            let base = manifest_read
                .checked_add(view_read)
                .and_then(|c| c.checked_add(counter_add))
                .and_then(|c| c.checked_add(view_read.checked_mul(2)?))
                .ok_or_else(limit)?;
            (base, counter_add, budget.max_mutation_bytes)
        } else {
            let header_len = MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN;
            // Each touched internal partition writes one ChildDelta and may
            // delete one expired rolling-window ChildDelta.
            let child_delta_fixed =
                point_write_charge(child_k, EMPTY_CHILD_DELTA_ENCODED_LEN, overhead)
                    .and_then(|c| c.checked_add(point_write_charge(child_k, 0, overhead)?))
                    .ok_or_else(limit)?;
            let warm_both = read_only_charge(meta_k, overhead)
                .and_then(|c| c.checked_mul(2))
                .ok_or_else(limit)?;
            let base = manifest_read
                .checked_add(source_header_read)
                .and_then(|c| c.checked_add(point_write_charge(meta_k, header_len, overhead)?))
                .and_then(|c| c.checked_add(child_delta_fixed))
                .and_then(|c| c.checked_add(warm_both))
                .ok_or_else(limit)?;
            let per_target = point_write_charge(meta_k, header_len, overhead)
                .and_then(|c| c.checked_add(child_delta_fixed))
                .ok_or_else(limit)?;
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
}

/// One split drain batch fixed by the read snapshot: leaf Record IDs
/// (extracted from raw keys without decoding `LeafEntry` payloads) or internal
/// child Partition Keys with their tightly packed raw centroid codes.
pub(super) enum DrainBatch {
    Leaf(Vec<Bytes>),
    Child(DrainChildBatch),
}

/// Tightly packed raw child centroid codes for one internal drain batch,
/// scored directly via `CentroidQuery::reload_code` without dequantizing to
/// `f32` or requantizing.
pub(super) struct DrainChildBatch {
    children: Vec<PartitionKey>,
    scales: Vec<f32>,
    code_norms_squared: Vec<u32>,
    dimension: usize,
    codes: DrainChildCodes,
}

enum DrainChildCodes {
    I8(Vec<i8>),
    U4(Vec<u8>),
}

impl DrainChildBatch {
    fn new(dimension: usize, format: CentroidFormat) -> Self {
        let codes = match format {
            CentroidFormat::I8 => DrainChildCodes::I8(Vec::new()),
            CentroidFormat::U4 => DrainChildCodes::U4(Vec::new()),
        };
        Self {
            children: Vec::new(),
            scales: Vec::new(),
            code_norms_squared: Vec::new(),
            dimension,
            codes,
        }
    }

    pub(super) fn children(&self) -> &[PartitionKey] {
        &self.children
    }

    pub(super) fn into_children(self) -> Vec<PartitionKey> {
        self.children
    }

    pub(super) fn code_ref(&self, index: usize) -> CodeRef<'_> {
        let data = match &self.codes {
            DrainChildCodes::I8(codes) => {
                let start = index * self.dimension;
                CodeData::I8(&codes[start..start + self.dimension])
            }
            DrainChildCodes::U4(bytes) => {
                let stride = CentroidFormat::U4.code_bytes(self.dimension);
                let start = index * stride;
                CodeData::U4(&bytes[start..start + stride])
            }
        };
        CodeRef {
            scale: self.scales[index],
            code_norm_squared: self.code_norms_squared[index],
            dimension: self.dimension,
            data,
        }
    }

    /// Validates and appends one raw scanned `ChildEntry` under `prefix`.
    fn push_raw(
        &mut self,
        prefix: &[u8],
        raw_key: &[u8],
        raw_value: &[u8],
        codec: ValueCodec<'_>,
    ) -> Result<()> {
        let child = keys::parse_raw_child_key(prefix, raw_key)?;
        let (scale, code_norm_squared, _) = match &mut self.codes {
            DrainChildCodes::I8(codes) => codec.decode_child_entry_i8_into(raw_value, codes)?,
            DrainChildCodes::U4(bytes) => codec.decode_child_entry_u4_into(raw_value, bytes)?,
        };
        self.children.push(child);
        self.scales.push(scale);
        self.code_norms_squared.push(code_norm_squared);
        Ok(())
    }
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

/// Fixes one dynamically byte-budgeted split drain batch from the read
/// snapshot: the source's current smallest entries that fit `budget` and
/// [`MAX_TXN_AFFECTED_BYTES`] against `entries.min(2)` targets, or `None` when
/// the exact count is already zero.
///
/// Failing to fit even one entry returns [`ErrorKind::LimitExceeded`]; an exact
/// positive count whose entry range is empty returns [`ErrorKind::Corruption`].
pub(super) async fn next_drain_batch<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    header: PartitionHeader,
    budget: AdmissionBudget,
) -> Result<Option<DrainBatch>> {
    if header.entry_count() == 0 {
        return Ok(None);
    }
    let is_leaf = header.level() == 1;
    let cost = DrainCostModel::new(is_leaf, budget)?;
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
    let dim = manifest.config().dimension();
    let mut cursor = None;
    let mut running = TxnCharge::default();
    let mut collected = 0_usize;
    let mut leaf_ids = Vec::new();
    let mut child_batch = DrainChildBatch::new(
        dim,
        if is_leaf {
            CentroidFormat::I8
        } else {
            CentroidFormat::for_child_level(dim, header.level())
        },
    );

    'scan: loop {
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
            if collected == 0 {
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
                let next_count = collected + 1;
                let fits = running
                    .checked_add(charge)
                    .is_some_and(|next| cost.fits_entries(next, next_count.min(2)));
                if !fits {
                    if collected == 0 {
                        return Err(Error::new(ErrorKind::LimitExceeded));
                    }
                    break 'scan;
                }
                codec.validate_leaf_entry(&raw_value)?;
                running = running
                    .checked_add(charge)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                collected += 1;
                leaf_ids.push(id);
            } else {
                let charge = cost.child_entry_charge(raw_key_len, raw_val_len)?;
                let next_count = collected + 1;
                let fits = running
                    .checked_add(charge)
                    .is_some_and(|next| cost.fits_entries(next, next_count.min(2)));
                if !fits {
                    if collected == 0 {
                        return Err(Error::new(ErrorKind::LimitExceeded));
                    }
                    break 'scan;
                }
                child_batch.push_raw(prefix, &raw_key, &raw_value, codec)?;
                running = running
                    .checked_add(charge)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                collected += 1;
            }
        }
        if next_cursor.is_none() {
            break;
        }
        cursor = next_cursor;
    }

    let batch = if is_leaf {
        DrainBatch::Leaf(leaf_ids)
    } else {
        DrainBatch::Child(child_batch)
    };
    Ok(Some(batch))
}

/// Source candidate keys warmed before one drain write attempt.
pub(super) enum WarmCandidates<'a> {
    Leaf(&'a [Bytes]),
    Child(&'a [PartitionKey]),
}

/// Warms source and `[left, right]` target views and all candidate
/// entries/locations in one coalesced snapshot read, so revalidation,
/// candidate checks, and relocation execute from the transaction-local cache
/// and protect only the keys their outcome depends on.
///
/// Target `LeafCenter`s are immutable once exposed and passed directly from
/// the read snapshot (`relocate_raw_leaf_entries_with_centers`), so write
/// attempts do not warm or refetch `LeafCenter` keys.
pub(super) async fn warm_drain_keys<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    targets: [PartitionKey; 2],
    candidates: WarmCandidates<'_>,
) -> Result<()> {
    let index = manifest.logical_index_id();
    let warm_keys = match candidates {
        WarmCandidates::Leaf(ids) => {
            let mut keys = Vec::with_capacity(2 + targets.len() * 2 + ids.len() * 2);
            keys.extend(topology::header_keys(index, tree_id, source));
            for target in targets {
                keys.extend(topology::header_keys(index, tree_id, target));
            }
            for id in ids {
                keys.push(LogicalKey::LeafEntry {
                    index,
                    tree_id,
                    partition: source,
                    id: id.clone(),
                });
                keys.push(LogicalKey::Location {
                    index,
                    id: id.clone(),
                });
            }
            keys
        }
        WarmCandidates::Child(children) => {
            let mut keys = Vec::with_capacity(1 + targets.len() + children.len());
            keys.push(LogicalKey::Header {
                index,
                tree_id,
                partition: source,
            });
            for target in targets {
                keys.push(LogicalKey::Header {
                    index,
                    tree_id,
                    partition: target,
                });
            }
            for &child in children {
                keys.push(LogicalKey::ChildEntry {
                    index,
                    tree_id,
                    partition: source,
                    child,
                });
            }
            keys
        }
    };
    txn.batch_get_raw_plain(warm_keys).await.map(drop)
}

#[cfg(test)]
mod tests {
    use crate::storage::backend::AdmissionBudget;

    use super::{DrainCostModel, INTERNAL_DRAIN_TARGET_BYTES, MAX_INTERNAL_DRAIN_ITEMS};

    fn fdb_budget() -> AdmissionBudget {
        AdmissionBudget {
            max_mutations: 10_000,
            max_mutation_bytes: 9_000_000,
            mutation_key_overhead_bytes: 263,
        }
    }

    #[test]
    fn budget_below_one_entry_does_not_fit() {
        let tiny = AdmissionBudget {
            max_mutations: 4, // below 1 source + 1 target + 3 entry = 5
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        };
        let cost = DrainCostModel::new(true, tiny).unwrap();
        let charge = cost.leaf_entry_charge(30, 32, b"r1").unwrap();
        assert!(!cost.fits_entries(charge, 1));
    }

    #[test]
    fn internal_drain_at_1536d_packs_512_to_1024_children_within_4mib_target() {
        let cost = DrainCostModel::new(false, fdb_budget()).expect("cost model");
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
