//! Writer Grants, opaque Unit Receipts, and the publication-time receipt verifier.
//!
//! A Unit Receipt records what one Build Unit wrote under one epoch. Receipts carry no MAC:
//! any caller able to forge one can already write the backend. [`verify_receipts`] checks the
//! complete receipt set of an epoch — binding, completeness, disjoint Record-ID intervals and
//! Partition Key spans, one Tree Manifest root per tree covered by its emitted spans, exact
//! counts, and the 128-bit membership and tree-closure conservation digests — before publication.

use std::fmt;
use std::num::NonZeroU64;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId};
use crate::storage::keys::{MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES};

use super::artifact::{KIND_GRANT, KIND_RECEIPT, decode_frame, finish_frame, frame_writer};
use super::sharded::ScratchCursor;
use crate::storage::digest::MultisetDigest;

/// Fence for one claimed epoch and phase, shipped by a driver to the workers that run its
/// units.
///
/// `binding` is the Build Plan digest for Wave 0 `IngestBucket` units or the Shard Map digest
/// for every later unit (valid once the map is bound).
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct WriterGrant {
    pub(crate) epoch: u64,
    pub(crate) binding: [u8; 32],
}

impl WriterGrant {
    /// The claimed epoch.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Digest of the Build Plan (Wave 0) or Shard Map (later waves) the grant is bound to.
    #[must_use]
    pub const fn binding(&self) -> [u8; 32] {
        self.binding
    }

    /// Canonical encoding.
    #[must_use]
    pub fn to_bytes(&self) -> Bytes {
        let mut w = frame_writer(KIND_GRANT);
        w.u64(self.epoch);
        w.raw(&self.binding);
        finish_frame(w)
    }

    /// Decodes [`Self::to_bytes`].
    ///
    /// # Errors
    /// `UnsupportedFormat` or `Corruption` for malformed bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (kind, body) = decode_frame(bytes)?;
        if kind != KIND_GRANT {
            return Err(corrupt());
        }
        let mut r = ScratchCursor::new(body);
        let grant = Self {
            epoch: r.u64()?,
            binding: r.array()?,
        };
        r.finish()?;
        if grant.epoch == 0 {
            return Err(corrupt());
        }
        Ok(grant)
    }
}

impl fmt::Debug for WriterGrant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WriterGrant")
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

/// A closed Partition Key span `[first, last]` written for one tree (`TreeId`).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct PartitionSpan {
    /// Immutable index-local Tree ID.
    pub(crate) tree_id: TreeId,
    /// First Partition Key written.
    pub(crate) first: PartitionKey,
    /// Last Partition Key written.
    pub(crate) last: PartitionKey,
}

/// Opaque canonical record of what one Build Unit wrote under one epoch.
///
/// Every attempt of one unit under one epoch produces a byte-identical receipt.
/// External drivers ship receipts between workers and [`BulkBuildJob::publish`](crate::api::BulkBuildJob::publish)
/// via [`Self::to_bytes`] and [`Self::from_bytes`].
#[derive(Clone, Eq, PartialEq)]
pub struct UnitReceipt {
    /// Claimed epoch the unit wrote under.
    pub(crate) epoch: u64,
    /// Digest of the grant's binding: the Build Plan (`IngestBucket`) or Shard Map.
    pub(crate) binding: [u8; 32],
    /// Unit ID within the Shard Map.
    pub(crate) unit: u32,
    /// Closed `[first, last]` interval of Record IDs written (`IngestBucket` only).
    pub(crate) record_ids: Option<(Bytes, Bytes)>,
    /// Vector Records written.
    pub(crate) records: u64,
    /// Leaf Entries written.
    pub(crate) leaf_entries: u64,
    /// Serving KVs written.
    pub(crate) kvs: u64,
    /// Partition Key spans written, sorted by `(tree_id, first)`; `ROOT` is `[1, 1]`.
    pub(crate) partitions: Vec<PartitionSpan>,
    /// `(Tree Key, TreeId, root)` of every Tree Manifest written, sorted by Tree Key.
    pub(crate) tree_manifests: Vec<(Bytes, TreeId, PartitionKey)>,
    /// Sum of `VectorRecord` membership `(tree key, id, fields)` and `RecordLocation`
    /// `(tree id, leaf key, id)` digests.
    pub(crate) record_digest: MultisetDigest,
    /// Sum of both digests of every `LeafEntry`.
    pub(crate) entry_digest: MultisetDigest,
    /// Sum of non-root partition centroid digests `(tree id, key, centroid)`.
    pub(crate) partition_digest: MultisetDigest,
    /// Sum of Child Entry digests `(tree id, child key, child centroid)`.
    pub(crate) child_digest: MultisetDigest,
}

impl fmt::Debug for UnitReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnitReceipt")
            .field("epoch", &self.epoch)
            .field("unit", &self.unit)
            .field("records", &self.records)
            .field("leaf_entries", &self.leaf_entries)
            .field("kvs", &self.kvs)
            .field("partitions", &self.partitions.len())
            .field("tree_manifests", &self.tree_manifests.len())
            .finish_non_exhaustive()
    }
}

impl UnitReceipt {
    /// Claimed epoch the unit wrote under.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Digest of the Build Plan (`IngestBucket`) or Shard Map (later units) bound by the grant.
    #[must_use]
    pub const fn binding(&self) -> [u8; 32] {
        self.binding
    }

    /// Unit ID within the Shard Map.
    #[must_use]
    pub const fn unit(&self) -> u32 {
        self.unit
    }

    /// Vector Records written by this unit.
    #[must_use]
    pub const fn records(&self) -> u64 {
        self.records
    }

    /// Leaf Entries written by this unit.
    #[must_use]
    pub const fn leaf_entries(&self) -> u64 {
        self.leaf_entries
    }

    /// Serving KVs written by this unit.
    #[must_use]
    pub const fn kvs(&self) -> u64 {
        self.kvs
    }

    /// Canonical encoding.
    ///
    /// # Errors
    /// `LimitExceeded` when a list exceeds `u32::MAX` entries.
    pub fn to_bytes(&self) -> Result<Bytes> {
        let mut w = frame_writer(KIND_RECEIPT);
        w.u64(self.epoch);
        w.raw(&self.binding);
        w.u32(self.unit);
        match &self.record_ids {
            None => w.u8(0),
            Some((first, last)) => {
                w.u8(1);
                w.sized(first)?;
                w.sized(last)?;
            }
        }
        w.u64(self.records);
        w.u64(self.leaf_entries);
        w.u64(self.kvs);
        w.len_u32(self.partitions.len())?;
        for span in &self.partitions {
            w.u64(span.tree_id.get());
            w.u64(span.first.get());
            w.u64(span.last.get());
        }
        w.len_u32(self.tree_manifests.len())?;
        for (tree_key, tree_id, root) in &self.tree_manifests {
            w.sized(tree_key)?;
            w.u64(tree_id.get());
            w.u64(root.get());
        }
        for digest in [
            self.record_digest,
            self.entry_digest,
            self.partition_digest,
            self.child_digest,
        ] {
            w.raw(&digest.raw().to_be_bytes());
        }
        Ok(finish_frame(w))
    }

    /// Decodes [`Self::to_bytes`], rejecting unsorted or duplicate list entries.
    ///
    /// # Errors
    /// `UnsupportedFormat` or `Corruption` for malformed or noncanonical bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (kind, body) = decode_frame(bytes)?;
        if kind != KIND_RECEIPT {
            return Err(corrupt());
        }
        let mut r = ScratchCursor::new(body);
        let epoch = r.u64()?;
        let binding = r.array()?;
        let unit = r.u32()?;
        let record_ids = match r.u8()? {
            0 => None,
            1 => Some((
                Bytes::copy_from_slice(r.sized(MAX_RECORD_ID_BYTES)?),
                Bytes::copy_from_slice(r.sized(MAX_RECORD_ID_BYTES)?),
            )),
            _ => return Err(corrupt()),
        };
        let (records, leaf_entries, kvs) = (r.u64()?, r.u64()?, r.u64()?);
        let n = r.count(24)?;
        let mut partitions = Vec::with_capacity(n);
        for _ in 0..n {
            partitions.push(PartitionSpan {
                tree_id: tid(r.u64()?)?,
                first: pk(r.u64()?)?,
                last: pk(r.u64()?)?,
            });
        }
        let n = r.count(20)?;
        let mut tree_manifests = Vec::with_capacity(n);
        for _ in 0..n {
            tree_manifests.push((
                Bytes::copy_from_slice(r.sized(MAX_TREE_KEY_BYTES)?),
                tid(r.u64()?)?,
                pk(r.u64()?)?,
            ));
        }
        let mut digests = [MultisetDigest::ZERO; 4];
        for digest in &mut digests {
            *digest = MultisetDigest::from_raw(u128::from_be_bytes(r.array()?));
        }
        r.finish()?;
        if !partitions.is_sorted_by(|a, b| a < b) || !tree_manifests.is_sorted_by(|a, b| a.0 < b.0)
        {
            return Err(corrupt());
        }
        let [record_digest, entry_digest, partition_digest, child_digest] = digests;
        Ok(Self {
            epoch,
            binding,
            unit,
            record_ids,
            records,
            leaf_entries,
            kvs,
            partitions,
            tree_manifests,
            record_digest,
            entry_digest,
            partition_digest,
            child_digest,
        })
    }
}

/// Inventory of a verified receipt set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ReceiptTotals {
    pub records: u64,
    pub trees: u64,
    pub partitions: u64,
    pub entries: u64,
    /// Greatest `TreeId` or `PartitionKey` emitted across the build (at least `1`).
    pub max_key_id: NonZeroU64,
}

impl Default for ReceiptTotals {
    fn default() -> Self {
        Self {
            records: 0,
            trees: 0,
            partitions: 0,
            entries: 0,
            max_key_id: NonZeroU64::MIN,
        }
    }
}

/// The claimed epoch a receipt set must match, read from `BuildState`.
#[derive(Clone, Copy)]
pub(crate) struct ReceiptBinding {
    pub epoch: u64,
    /// Build Plan digest bound by Wave 0 (`IngestBucket`) receipts.
    pub plan: [u8; 32],
    /// Shard Map digest bound by every later receipt.
    pub shard_map: [u8; 32],
    pub units: u32,
    /// Input record count.
    pub items: u64,
    /// Whether the target index declares no Tree Key fields (requires `TreeId::INITIAL`).
    pub zero_tree_key: bool,
}

/// Verifies one epoch's complete receipt set (the publication equations).
///
/// Binding and completeness failures (another epoch or Shard Map, a missing unit, or two
/// different receipts for one unit) are `InvalidArgument`; overlapping intervals or spans,
/// missing or duplicate roots and Tree Manifests, uncovered Tree Manifest roots, count
/// mismatches, and digest inequalities are `Corruption`.
pub(crate) fn verify_receipts(
    binding: ReceiptBinding,
    mut receipts: Vec<UnitReceipt>,
) -> Result<ReceiptTotals> {
    if receipts.iter().any(|r| {
        r.epoch != binding.epoch || (r.binding != binding.plan && r.binding != binding.shard_map)
    }) {
        return Err(Error::invalid_argument());
    }
    receipts.sort_by_key(|r| r.unit);
    let mut unique: Vec<UnitReceipt> = Vec::with_capacity(receipts.len());
    for receipt in receipts {
        match unique.last() {
            Some(prev) if prev.unit == receipt.unit => {
                if *prev != receipt {
                    return Err(Error::invalid_argument());
                }
            }
            _ => unique.push(receipt),
        }
    }
    // Plan-bound `IngestBucket` units precede every Shard-Map-bound unit.
    if unique.len() != binding.units as usize
        || unique.iter().enumerate().any(|(i, r)| r.unit as usize != i)
        || !unique.is_sorted_by_key(|r| r.binding != binding.plan)
    {
        return Err(Error::invalid_argument());
    }

    // Records: disjoint closed Record-ID intervals and exact counts.
    let mut intervals = Vec::new();
    let (mut records, mut leaf_entries, mut entries) = (0_u64, 0_u64, 0_u64);
    for r in &unique {
        records = records.checked_add(r.records).ok_or_else(corrupt)?;
        leaf_entries = leaf_entries
            .checked_add(r.leaf_entries)
            .ok_or_else(corrupt)?;
        entries = entries.checked_add(r.kvs).ok_or_else(corrupt)?;
        match &r.record_ids {
            Some((first, last)) if first <= last && r.records > 0 => intervals.push((first, last)),
            None if r.records == 0 => {}
            _ => return Err(corrupt()),
        }
    }
    intervals.sort_unstable();
    if intervals.windows(2).any(|w| w[0].1 >= w[1].0)
        || records != binding.items
        || leaf_entries != binding.items
    {
        return Err(corrupt());
    }

    // Partitions: unique Tree Keys and unique Tree IDs, and per Tree ID disjoint spans
    // covering that tree's `TreeManifest` root.
    let mut spans: Vec<PartitionSpan> = unique
        .iter()
        .flat_map(|r| r.partitions.iter().copied())
        .collect();
    let mut manifests: Vec<&(Bytes, TreeId, PartitionKey)> =
        unique.iter().flat_map(|r| &r.tree_manifests).collect();
    spans.sort_unstable();
    manifests.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    if spans.iter().any(|s| s.first > s.last) || manifests.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(corrupt());
    }
    if binding.zero_tree_key
        && manifests
            .iter()
            .any(|(tk, tree_id, _)| !tk.is_empty() || *tree_id != TreeId::INITIAL)
    {
        return Err(corrupt());
    }
    manifests.sort_unstable_by_key(|(_, id, _)| *id);
    if manifests.windows(2).any(|w| w[0].1 == w[1].1) {
        return Err(corrupt());
    }
    let mut partitions = 0_u64;
    let mut max_key_id = 1_u64;
    let mut manifest_iter = manifests.iter().map(|(_, id, root)| (*id, *root));
    let mut i = 0;
    while i < spans.len() {
        let tree_id = spans[i].tree_id;
        let end = i + spans[i..].partition_point(|s| s.tree_id == tree_id);
        let tree = &spans[i..end];
        let Some((manifest_id, root)) = manifest_iter.next() else {
            return Err(corrupt());
        };
        if manifest_id != tree_id
            || tree.windows(2).any(|w| w[0].last >= w[1].first)
            || !tree.iter().any(|s| s.first <= root && root <= s.last)
        {
            return Err(corrupt());
        }
        max_key_id = max_key_id.max(tree_id.get());
        for s in tree {
            max_key_id = max_key_id.max(s.last.get());
            partitions = partitions
                .checked_add(s.last.get() - s.first.get() + 1)
                .ok_or_else(corrupt)?;
        }
        i = end;
    }
    if manifest_iter.next().is_some() {
        return Err(corrupt());
    }

    // Conservation: exact leaf membership and tree closure.
    let sum = |f: fn(&UnitReceipt) -> MultisetDigest| unique.iter().map(f).sum::<MultisetDigest>();
    if sum(|r| r.record_digest) != sum(|r| r.entry_digest)
        || sum(|r| r.partition_digest) != sum(|r| r.child_digest)
    {
        return Err(corrupt());
    }
    Ok(ReceiptTotals {
        records,
        trees: manifests.len() as u64,
        partitions,
        entries,
        max_key_id: NonZeroU64::new(max_key_id).ok_or_else(corrupt)?,
    })
}

fn pk(raw: u64) -> Result<PartitionKey> {
    PartitionKey::new(raw).map_err(|_| corrupt())
}

fn tid(raw: u64) -> Result<TreeId> {
    TreeId::new(raw).map_err(|_| corrupt())
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bulk::digest::membership_digest;

    fn digest(seed: u8) -> MultisetDigest {
        membership_digest(b"", &[seed], &[seed])
    }

    fn receipt(unit: u32) -> UnitReceipt {
        UnitReceipt {
            epoch: 3,
            binding: if unit < 2 { [6; 32] } else { [7; 32] },
            unit,
            record_ids: None,
            records: 0,
            leaf_entries: 0,
            kvs: 1,
            partitions: Vec::new(),
            tree_manifests: Vec::new(),
            record_digest: MultisetDigest::ZERO,
            entry_digest: MultisetDigest::ZERO,
            partition_digest: MultisetDigest::ZERO,
            child_digest: MultisetDigest::ZERO,
        }
    }

    fn span(tree_id: u64, first: u64, last: u64) -> PartitionSpan {
        PartitionSpan {
            tree_id: TreeId::new(tree_id).unwrap(),
            first: PartitionKey::new(first).unwrap(),
            last: PartitionKey::new(last).unwrap(),
        }
    }

    /// Two plan-bound `IngestBucket` units, one tree unit (`ROOT` + manifest), and one
    /// leaves unit.
    fn valid() -> (ReceiptBinding, Vec<UnitReceipt>) {
        let mut rec_a = receipt(0);
        rec_a.record_ids = Some((Bytes::from_static(b"a"), Bytes::from_static(b"c")));
        rec_a.records = 2;
        rec_a.record_digest = digest(1);
        let mut rec_b = receipt(1);
        rec_b.record_ids = Some((Bytes::from_static(b"d"), Bytes::from_static(b"d")));
        rec_b.records = 1;
        rec_b.record_digest = digest(2);
        let mut tree = receipt(2);
        tree.partitions = vec![span(2, 1, 1)];
        tree.tree_manifests = vec![(
            Bytes::from_static(b"t"),
            TreeId::new(2).unwrap(),
            PartitionKey::INITIAL_ROOT,
        )];
        tree.child_digest = digest(5);
        let mut leaves = receipt(3);
        leaves.partitions = vec![span(2, 2, 3)];
        leaves.leaf_entries = 3;
        let mut entry = digest(1);
        entry += digest(2);
        leaves.entry_digest = entry;
        leaves.partition_digest = digest(5);
        let binding = ReceiptBinding {
            epoch: 3,
            plan: [6; 32],
            shard_map: [7; 32],
            units: 4,
            items: 3,
            zero_tree_key: false,
        };
        (binding, vec![leaves, rec_b, tree, rec_a])
    }

    fn kind_after(mutate: impl FnOnce(&mut Vec<UnitReceipt>)) -> Option<ErrorKind> {
        let (binding, mut receipts) = valid();
        mutate(&mut receipts);
        verify_receipts(binding, receipts).err().map(|e| e.kind())
    }

    fn find(receipts: &mut [UnitReceipt], unit: u32) -> &mut UnitReceipt {
        receipts.iter_mut().find(|r| r.unit == unit).unwrap()
    }

    #[test]
    fn valid_set_verifies_and_tolerates_identical_duplicates() {
        let (binding, mut receipts) = valid();
        receipts.push(receipts[0].clone());
        let totals = verify_receipts(binding, receipts).unwrap();
        assert_eq!(
            totals,
            ReceiptTotals {
                records: 3,
                trees: 1,
                partitions: 3,
                entries: 4,
                max_key_id: NonZeroU64::new(3).unwrap(),
            }
        );
    }

    #[test]
    fn binding_and_completeness_failures_are_invalid_argument() {
        let invalid = Some(ErrorKind::InvalidArgument);
        assert_eq!(kind_after(|r| find(r, 1).epoch = 2), invalid);
        assert_eq!(kind_after(|r| find(r, 1).binding = [8; 32]), invalid);
        // A Shard-Map-bound unit may not precede a plan-bound one.
        assert_eq!(kind_after(|r| find(r, 0).binding = [7; 32]), invalid);
        assert_eq!(kind_after(|r| r.retain(|x| x.unit != 2)), invalid);
        assert_eq!(
            kind_after(|r| {
                let mut dup = find(r, 1).clone();
                dup.kvs += 1;
                r.push(dup);
            }),
            invalid
        );
        assert_eq!(kind_after(|r| r.push(receipt(4))), invalid);
    }

    #[test]
    fn adversarial_receipts_fail_closed() {
        let corruption = Some(ErrorKind::Corruption);
        // A Record ID written by two units, even with matching digests and counts.
        assert_eq!(
            kind_after(|r| {
                find(r, 1).record_ids = Some((Bytes::from_static(b"c"), Bytes::from_static(b"d")));
            }),
            corruption
        );
        // Overlapping Partition Key spans.
        assert_eq!(
            kind_after(|r| find(r, 3).partitions = vec![span(2, 1, 3)]),
            corruption
        );
        // Missing ROOT.
        assert_eq!(kind_after(|r| find(r, 2).partitions.clear()), corruption);
        // Duplicate ROOT.
        assert_eq!(
            kind_after(|r| find(r, 3).partitions = vec![span(2, 1, 1), span(2, 2, 3)]),
            corruption
        );
        // Tree Manifest root not covered by any emitted span.
        assert_eq!(
            kind_after(|r| find(r, 2).tree_manifests[0].2 = PartitionKey::new(99).unwrap()),
            corruption
        );
        // Duplicate Tree Key or duplicate Tree ID across distinct Tree Keys.
        assert_eq!(
            kind_after(|r| {
                let manifests = find(r, 2).tree_manifests.clone();
                find(r, 3).tree_manifests = manifests;
            }),
            corruption
        );
        assert_eq!(
            kind_after(|r| {
                find(r, 3).tree_manifests = vec![(
                    Bytes::from_static(b"u"),
                    TreeId::new(2).unwrap(),
                    PartitionKey::INITIAL_ROOT,
                )];
            }),
            corruption
        );
        assert_eq!(
            kind_after(|r| find(r, 2).tree_manifests.clear()),
            corruption
        );
        // Zero-Tree-Key index rejects non-INITIAL TreeId.
        let (mut z_binding, z_receipts) = valid();
        z_binding.zero_tree_key = true;
        assert_eq!(
            verify_receipts(z_binding, z_receipts).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        // Count and digest mismatches.
        assert_eq!(kind_after(|r| find(r, 3).leaf_entries = 2), corruption);
        assert_eq!(
            kind_after(|r| find(r, 0).record_digest = digest(9)),
            corruption
        );
        assert_eq!(
            kind_after(|r| find(r, 3).partition_digest = MultisetDigest::ZERO),
            corruption
        );
    }

    #[test]
    fn receipts_and_grants_round_trip_canonically() {
        let (_, receipts) = valid();
        for receipt in receipts {
            let bytes = receipt.to_bytes().unwrap();
            assert_eq!(UnitReceipt::from_bytes(&bytes).unwrap(), receipt);
        }
        let mut unsorted = receipt(0);
        unsorted.partitions = vec![span(2, 2, 2), span(2, 1, 1)];
        assert_eq!(
            UnitReceipt::from_bytes(&unsorted.to_bytes().unwrap())
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let grant = WriterGrant {
            epoch: 2,
            binding: [6; 32],
        };
        assert_eq!(WriterGrant::from_bytes(&grant.to_bytes()).unwrap(), grant);
        let zero_epoch = WriterGrant {
            epoch: 0,
            binding: [6; 32],
        };
        assert_eq!(
            WriterGrant::from_bytes(&zero_epoch.to_bytes())
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
