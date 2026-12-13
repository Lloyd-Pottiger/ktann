//! Writer Grants, opaque Unit Receipts, and the publication-time receipt verifier.
//!
//! A Unit Receipt records what one Build Unit wrote under one epoch. Receipts carry no MAC:
//! any caller able to forge one can already write the backend. [`verify_receipts`] checks the
//! complete receipt set of an epoch — binding, completeness, disjoint Record-ID intervals and
//! Partition Key spans, one `ROOT` per tree under its Tree Manifest high-water mark, exact
//! counts, and the 128-bit membership and tree-closure conservation digests — before publication.

use std::fmt;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::storage::keys::{MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES};

use super::artifact::{KIND_GRANT, KIND_RECEIPT, decode_frame, finish_frame, frame_writer};
use super::digest::ConservationDigest;
use super::sharded::ScratchCursor;

/// Fence for one claimed epoch, shipped by a driver to the workers that run its units.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct WriterGrant {
    pub(crate) epoch: u64,
    pub(crate) unit_plan: [u8; 32],
}

impl WriterGrant {
    /// The claimed epoch.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Digest of the Unit Plan the epoch is bound to.
    #[must_use]
    pub const fn unit_plan(&self) -> [u8; 32] {
        self.unit_plan
    }

    /// Canonical encoding.
    #[must_use]
    pub fn to_bytes(&self) -> Bytes {
        let mut w = frame_writer(KIND_GRANT);
        w.u64(self.epoch);
        w.raw(&self.unit_plan);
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
            unit_plan: r.array()?,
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

/// A closed Partition Key span `[first, last]` written for one Tree Key.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct PartitionSpan {
    /// Encoded Tree Key.
    pub(crate) tree_key: Bytes,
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
    /// Digest of the Unit Plan bound to the epoch.
    pub(crate) unit_plan: [u8; 32],
    /// Unit ID within the Unit Plan.
    pub(crate) unit: u32,
    /// Closed `[first, last]` interval of Record IDs written (Records units only).
    pub(crate) record_ids: Option<(Bytes, Bytes)>,
    /// Vector Records written.
    pub(crate) records: u64,
    /// Leaf Entries written.
    pub(crate) leaf_entries: u64,
    /// Serving KVs written.
    pub(crate) kvs: u64,
    /// Partition Key spans written, sorted by `(tree_key, first)`; `ROOT` is `[1, 1]`.
    pub(crate) partitions: Vec<PartitionSpan>,
    /// `(Tree Key, root)` of every Tree Manifest written, sorted by Tree Key.
    pub(crate) tree_manifests: Vec<(Bytes, PartitionKey)>,
    /// Sum of `RecordLocation` membership digests `(tree key, leaf key, id, fields)`.
    pub(crate) location_digest: ConservationDigest,
    /// Sum of `LeafEntry` membership digests `(tree key, leaf key, id, fields)`.
    pub(crate) entry_digest: ConservationDigest,
    /// Sum of non-root partition centroid digests `(tree key, key, centroid)`.
    pub(crate) partition_digest: ConservationDigest,
    /// Sum of Child Entry digests `(tree key, child key, child centroid)`.
    pub(crate) child_digest: ConservationDigest,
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

    /// Digest of the Unit Plan bound to the epoch.
    #[must_use]
    pub const fn unit_plan(&self) -> [u8; 32] {
        self.unit_plan
    }

    /// Unit ID within the Unit Plan.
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
        w.raw(&self.unit_plan);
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
            w.sized(&span.tree_key)?;
            w.u64(span.first.get());
            w.u64(span.last.get());
        }
        w.len_u32(self.tree_manifests.len())?;
        for (tree_key, high_water) in &self.tree_manifests {
            w.sized(tree_key)?;
            w.u64(high_water.get());
        }
        for digest in [
            self.location_digest,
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
        let unit_plan = r.array()?;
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
        let n = r.count(20)?;
        let mut partitions = Vec::with_capacity(n);
        for _ in 0..n {
            partitions.push(PartitionSpan {
                tree_key: Bytes::copy_from_slice(r.sized(MAX_TREE_KEY_BYTES)?),
                first: pk(r.u64()?)?,
                last: pk(r.u64()?)?,
            });
        }
        let n = r.count(12)?;
        let mut tree_manifests = Vec::with_capacity(n);
        for _ in 0..n {
            tree_manifests.push((
                Bytes::copy_from_slice(r.sized(MAX_TREE_KEY_BYTES)?),
                pk(r.u64()?)?,
            ));
        }
        let mut digests = [ConservationDigest::ZERO; 4];
        for digest in &mut digests {
            *digest = ConservationDigest::from_raw(u128::from_be_bytes(r.array()?));
        }
        r.finish()?;
        if !partitions.is_sorted_by(|a, b| a < b) || !tree_manifests.is_sorted_by(|a, b| a.0 < b.0)
        {
            return Err(corrupt());
        }
        let [
            location_digest,
            entry_digest,
            partition_digest,
            child_digest,
        ] = digests;
        Ok(Self {
            epoch,
            unit_plan,
            unit,
            record_ids,
            records,
            leaf_entries,
            kvs,
            partitions,
            tree_manifests,
            location_digest,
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
    /// Greatest Partition Key emitted across all trees (at least `INITIAL_ROOT`).
    pub max_partition_key: PartitionKey,
}

impl Default for ReceiptTotals {
    fn default() -> Self {
        Self {
            records: 0,
            trees: 0,
            partitions: 0,
            entries: 0,
            max_partition_key: PartitionKey::INITIAL_ROOT,
        }
    }
}

/// The claimed epoch a receipt set must match, read from `BuildState`.
#[derive(Clone, Copy)]
pub(crate) struct ReceiptBinding {
    pub epoch: u64,
    pub unit_plan: [u8; 32],
    pub units: u32,
    /// Input record count.
    pub items: u64,
}

/// Verifies one epoch's complete receipt set (the publication equations).
///
/// Binding and completeness failures (another epoch or Unit Plan, a missing unit, or two
/// different receipts for one unit) are `InvalidArgument`; overlapping intervals or spans,
/// missing or duplicate roots and Tree Manifests, stale high-water marks, count mismatches,
/// and digest inequalities are `Corruption`.
pub(crate) fn verify_receipts(
    binding: ReceiptBinding,
    mut receipts: Vec<UnitReceipt>,
) -> Result<ReceiptTotals> {
    if receipts
        .iter()
        .any(|r| r.epoch != binding.epoch || r.unit_plan != binding.unit_plan)
    {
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
    if unique.len() != binding.units as usize
        || unique.iter().enumerate().any(|(i, r)| r.unit as usize != i)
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

    // Partitions: per Tree Key, disjoint spans containing `ROOT` under one high-water mark.
    let mut spans: Vec<&PartitionSpan> = unique.iter().flat_map(|r| &r.partitions).collect();
    let mut manifests: Vec<&(Bytes, PartitionKey)> =
        unique.iter().flat_map(|r| &r.tree_manifests).collect();
    spans.sort_unstable();
    manifests.sort_unstable();
    if spans.iter().any(|s| s.first > s.last) || manifests.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(corrupt());
    }
    let mut partitions = 0_u64;
    let mut max_partition_key = PartitionKey::INITIAL_ROOT;
    let mut manifest_iter = manifests.iter().peekable();
    let mut i = 0;
    while i < spans.len() {
        let tree_key = &spans[i].tree_key;
        let end = i + spans[i..].partition_point(|s| s.tree_key == *tree_key);
        let tree = &spans[i..end];
        let Some((manifest_key, root)) = manifest_iter.next() else {
            return Err(corrupt());
        };
        if manifest_key != tree_key
            || tree.windows(2).any(|w| w[0].last >= w[1].first)
            || !tree.iter().any(|s| s.first <= *root && *root <= s.last)
        {
            return Err(corrupt());
        }
        for s in tree {
            if s.last > max_partition_key {
                max_partition_key = s.last;
            }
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
    let sum = |f: fn(&UnitReceipt) -> ConservationDigest| {
        unique.iter().fold(ConservationDigest::ZERO, |mut acc, r| {
            acc.add_assign(f(r));
            acc
        })
    };
    if sum(|r| r.location_digest) != sum(|r| r.entry_digest)
        || sum(|r| r.partition_digest) != sum(|r| r.child_digest)
    {
        return Err(corrupt());
    }
    Ok(ReceiptTotals {
        records,
        trees: manifests.len() as u64,
        partitions,
        entries,
        max_partition_key,
    })
}

fn pk(raw: u64) -> Result<PartitionKey> {
    PartitionKey::new(raw).map_err(|_| corrupt())
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(seed: u8) -> ConservationDigest {
        ConservationDigest::from_membership(&[seed], PartitionKey::INITIAL_ROOT, &[seed], &[seed])
    }

    fn receipt(unit: u32) -> UnitReceipt {
        UnitReceipt {
            epoch: 3,
            unit_plan: [7; 32],
            unit,
            record_ids: None,
            records: 0,
            leaf_entries: 0,
            kvs: 1,
            partitions: Vec::new(),
            tree_manifests: Vec::new(),
            location_digest: ConservationDigest::ZERO,
            entry_digest: ConservationDigest::ZERO,
            partition_digest: ConservationDigest::ZERO,
            child_digest: ConservationDigest::ZERO,
        }
    }

    fn span(tk: &'static [u8], first: u64, last: u64) -> PartitionSpan {
        PartitionSpan {
            tree_key: Bytes::from_static(tk),
            first: PartitionKey::new(first).unwrap(),
            last: PartitionKey::new(last).unwrap(),
        }
    }

    /// Two Records units, one tree unit (`ROOT` + manifest), and one Leaves unit.
    fn valid() -> (ReceiptBinding, Vec<UnitReceipt>) {
        let mut rec_a = receipt(0);
        rec_a.record_ids = Some((Bytes::from_static(b"a"), Bytes::from_static(b"c")));
        rec_a.records = 2;
        rec_a.location_digest = digest(1);
        let mut rec_b = receipt(1);
        rec_b.record_ids = Some((Bytes::from_static(b"d"), Bytes::from_static(b"d")));
        rec_b.records = 1;
        rec_b.location_digest = digest(2);
        let mut tree = receipt(2);
        tree.partitions = vec![span(b"t", 1, 1)];
        tree.tree_manifests = vec![(Bytes::from_static(b"t"), PartitionKey::INITIAL_ROOT)];
        tree.child_digest = digest(5);
        let mut leaves = receipt(3);
        leaves.partitions = vec![span(b"t", 2, 3)];
        leaves.leaf_entries = 3;
        let mut entry = digest(1);
        entry.add_assign(digest(2));
        leaves.entry_digest = entry;
        leaves.partition_digest = digest(5);
        let binding = ReceiptBinding {
            epoch: 3,
            unit_plan: [7; 32],
            units: 4,
            items: 3,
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
                max_partition_key: PartitionKey::new(3).unwrap(),
            }
        );
    }

    #[test]
    fn binding_and_completeness_failures_are_invalid_argument() {
        let invalid = Some(ErrorKind::InvalidArgument);
        assert_eq!(kind_after(|r| find(r, 1).epoch = 2), invalid);
        assert_eq!(kind_after(|r| find(r, 1).unit_plan = [8; 32]), invalid);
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
            kind_after(|r| find(r, 3).partitions = vec![span(b"t", 1, 3)]),
            corruption
        );
        // Missing ROOT.
        assert_eq!(kind_after(|r| find(r, 2).partitions.clear()), corruption);
        // Duplicate ROOT.
        assert_eq!(
            kind_after(|r| find(r, 3).partitions = vec![span(b"t", 1, 1), span(b"t", 2, 3)]),
            corruption
        );
        // Tree Manifest root not covered by any emitted span.
        assert_eq!(
            kind_after(|r| find(r, 2).tree_manifests[0].1 = PartitionKey::new(99).unwrap()),
            corruption
        );
        // Duplicate or missing Tree Manifest.
        assert_eq!(
            kind_after(|r| {
                let manifests = find(r, 2).tree_manifests.clone();
                find(r, 3).tree_manifests = manifests;
            }),
            corruption
        );
        assert_eq!(
            kind_after(|r| find(r, 2).tree_manifests.clear()),
            corruption
        );
        // Count and digest mismatches.
        assert_eq!(kind_after(|r| find(r, 3).leaf_entries = 2), corruption);
        assert_eq!(
            kind_after(|r| find(r, 0).location_digest = digest(9)),
            corruption
        );
        assert_eq!(
            kind_after(|r| find(r, 3).partition_digest = ConservationDigest::ZERO),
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
        unsorted.partitions = vec![span(b"t", 2, 2), span(b"t", 1, 1)];
        assert_eq!(
            UnitReceipt::from_bytes(&unsorted.to_bytes().unwrap())
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let grant = WriterGrant {
            epoch: 2,
            unit_plan: [6; 32],
        };
        assert_eq!(WriterGrant::from_bytes(&grant.to_bytes()).unwrap(), grant);
        let zero_epoch = WriterGrant {
            epoch: 0,
            unit_plan: [6; 32],
        };
        assert_eq!(
            WriterGrant::from_bytes(&zero_epoch.to_bytes())
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
