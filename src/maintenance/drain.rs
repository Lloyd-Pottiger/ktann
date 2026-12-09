//! The two-phase bounded drain batch machinery shared by the split and merge
//! state machines.
//!
//! Draining stores no durable cursor: a short read snapshot fixes the
//! source's current smallest entries — as many Leaf Entries as the current
//! schema, Backend budget, and configured split threshold safely admit, or at
//! most [`DRAIN_BATCH_INTERNAL`] Child Entries by source level — and loads
//! routing vectors in that read snapshot so the following write transaction
//! revalidates and copies raw `LeafEntry` bytes verbatim without reading
//! `VectorRecord`s or running FWHT inside the write transaction. Successful
//! movement deletes that prefix, so every batch starts at the current smallest
//! entry, and entries a competing worker already moved are simply absent from
//! the next snapshot.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::numeric::decode_canonical_le_f32s_into;
use crate::storage::backend::{AdmissionBudget, ReadOps, ScanLimits};
use crate::storage::keys::{self, TreeKey};
use crate::storage::topology::{self, Movement};
use crate::storage::values::{IndexManifest, PartitionHeader, ValueCodec};
use crate::storage::{LogicalRange, ReadLogicalTxn};

/// The number of Child Entries one drain batch moves.
///
/// An internal move writes only the entry and both Headers, so 128 moves stay
/// far below every adapter admission budget.
pub const DRAIN_BATCH_INTERNAL: usize = 128;

/// Maximum encoded bytes in one drain candidate scan page.
const DRAIN_SCAN_BYTES: usize = 1_048_576;

/// Applies the threshold and source-size bounds to a budget-safe leaf batch.
///
/// Capping at `2 * max_leaf_partition_entries` allows an ordinary newly-split
/// leaf (e.g. `max + 1` = 129 entries, or one that absorbed extra writes before
/// atomic exposure) to drain in a single transaction instead of stranding a
/// 1-entry tail batch, while keeping conflict blast radius bounded and
/// respecting the Backend admission budget as the hard upper bound.
fn leaf_drain_batch_limit(
    max_leaf_partition_entries: u32,
    source_entries: u32,
    budget_limit: usize,
) -> usize {
    (max_leaf_partition_entries as usize)
        .saturating_mul(2)
        .min(budget_limit)
        .min(source_entries as usize)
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

/// Validates and extracts one leaf Record ID from a raw scanned `LeafEntry`
/// key/value pair under `prefix` without decoding or allocating the entry.
pub(super) fn parse_raw_leaf_id(
    prefix: &[u8],
    raw_key: Bytes,
    raw_value: &[u8],
    codec: ValueCodec<'_>,
) -> Result<Bytes> {
    if !raw_key.starts_with(prefix) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let id = raw_key.slice(prefix.len()..);
    if id.is_empty() || id.len() > keys::MAX_RECORD_ID_BYTES {
        return Err(Error::new(ErrorKind::Corruption));
    }
    codec.validate_leaf_entry(raw_value)?;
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

/// Fixes one drain batch from the read snapshot: the source's current
/// smallest entries, or `None` when the exact count is already zero.
///
/// The caller supplies the validated single-key Header. An exact
/// count that disagrees with the scanned entry set is Corruption. Leaf batches
/// extract Record IDs directly from raw scanned keys without decoding
/// `LeafEntry` payloads.
pub(super) async fn next_drain_batch<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    header: PartitionHeader,
    movement: Movement,
    budget: AdmissionBudget,
) -> Result<Option<DrainBatch>> {
    if header.entry_count() == 0 {
        return Ok(None);
    }
    let leaf = header.level() == 1;
    let (range, item_limit) = if leaf {
        let budget_limit =
            topology::leaf_relocation_batch_limit(manifest, tree_key, movement, budget)?;
        let limit = leaf_drain_batch_limit(
            manifest.config().max_leaf_partition_entries(),
            header.entry_count(),
            budget_limit,
        );
        (
            LogicalRange::leaf_entries(manifest, tree_key, source)?,
            limit,
        )
    } else {
        (
            LogicalRange::child_entries(manifest, tree_key, source)?,
            DRAIN_BATCH_INTERNAL,
        )
    };
    let limits = ScanLimits {
        item_limit,
        byte_limit: DRAIN_SCAN_BYTES,
    };
    let prefix = range.prefix();
    let (items, _) = txn.scan_raw_validated(&range, None, limits).await?;
    if items.is_empty() {
        // The exact count and the entry set disagree within one snapshot.
        return Err(Error::new(ErrorKind::Corruption));
    }
    let batch = if leaf {
        let codec = ValueCodec::for_index(manifest);
        let mut ids = Vec::with_capacity(items.len());
        for (raw_key, raw_value) in items {
            ids.push(parse_raw_leaf_id(prefix, raw_key, &raw_value, codec)?);
        }
        DrainBatch::Leaf(ids)
    } else {
        let dim = manifest.config().dimension();
        let codec = ValueCodec::for_index(manifest);
        let mut children = Vec::with_capacity(items.len());
        let mut flat_centroids = Vec::with_capacity(
            items
                .len()
                .checked_mul(dim)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?,
        );
        for (raw_key, raw_value) in items {
            children.push(parse_raw_child_entry(
                prefix,
                &raw_key,
                &raw_value,
                codec,
                &mut flat_centroids,
            )?);
        }
        DrainBatch::Child {
            children,
            flat_centroids,
        }
    };
    Ok(Some(batch))
}

#[cfg(test)]
mod tests {
    use super::leaf_drain_batch_limit;

    #[test]
    fn leaf_drain_batch_limit_drains_newly_split_leaf_in_one_batch() {
        // A 129-entry leaf (max 128 + 1) drains in one batch instead of 128 + 1.
        assert_eq!(leaf_drain_batch_limit(128, 129, 400), 129);
        assert_eq!(leaf_drain_batch_limit(128, 256, 400), 256);
        assert_eq!(leaf_drain_batch_limit(128, 300, 400), 256);
        // Backend budget remains the hard upper bound.
        assert_eq!(leaf_drain_batch_limit(128, 200, 100), 100);
    }
}
