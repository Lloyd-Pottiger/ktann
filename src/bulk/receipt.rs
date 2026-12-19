//! Writer Grants, opaque fixed-size Unit Receipts, and the publication-time receipt verifier.
//!
//! A Unit Receipt is a fixed-size canonical record of what one Build Unit attempt wrote
//! under one Shard Map generation (`map_epoch`). Receipts carry no MAC: any caller able to
//! forge one can already write the backend; the checks catch driver and builder errors.
//! [`verify_receipts`] checks the complete receipt set of a `map_epoch` — binding,
//! completeness (selecting the highest attempt per unit while rejecting conflicting
//! receipts at the same `(unit, attempt)`), per-role non-zero sanity, exact counts,
//! zero-Tree-Key cardinality, heavy-tree pairing counts, `KeyAllocator` headroom, and
//! 128-bit membership and edge conservation deltas — in one O(units) pass before
//! publication, returning the expected per-unit `UnitAttempt` vector verified inside the
//! activation transaction.

use std::fmt;
use std::num::NonZeroU64;

use bytes::Bytes;

use crate::api::{Error, Result};
use crate::storage::bulk_emit::{PartitionEmitSummary, RecordEmitSummary};
use crate::storage::digest::MultisetDigest;
use crate::storage::values::UnitAttempt;
use crate::storage::values::wire::Decoder;

use super::artifact::{KIND_GRANT, KIND_RECEIPT, decode_frame_kind, finish_frame, frame_writer};

/// Fence for one claimed epoch, shipped by a driver to the workers that run its units.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct WriterGrant {
    pub(crate) epoch: u64,
    pub(crate) map_epoch: u64,
    pub(crate) shard_map: [u8; 32],
}

impl WriterGrant {
    /// The claimed writer-fencing epoch.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The Shard Map generation (`1 <= map_epoch <= epoch`), preserved across same-map
    /// re-claims and bumped whenever a claim switches Shard Maps.
    #[must_use]
    pub const fn map_epoch(&self) -> u64 {
        self.map_epoch
    }

    /// Digest of the Shard Map the epoch is bound to.
    #[must_use]
    pub const fn shard_map(&self) -> [u8; 32] {
        self.shard_map
    }

    /// Canonical encoding.
    #[must_use]
    pub fn to_bytes(&self) -> Bytes {
        let mut w = frame_writer(KIND_GRANT);
        w.u64(self.epoch);
        w.u64(self.map_epoch);
        w.bytes(&self.shard_map);
        finish_frame(w)
    }

    /// Decodes [`Self::to_bytes`].
    ///
    /// # Errors
    /// `UnsupportedFormat` or `Corruption` for malformed bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let body = decode_frame_kind(bytes, KIND_GRANT)?;
        let mut r = Decoder::unbounded(body);
        let grant = Self {
            epoch: r.u64()?,
            map_epoch: r.u64()?,
            shard_map: r.array()?,
        };
        r.finish()?;
        if grant.epoch == 0
            || grant.map_epoch == 0
            || grant.map_epoch > grant.epoch
            || grant.shard_map == [0; 32]
        {
            return Err(Error::corruption());
        }
        Ok(grant)
    }
}

impl fmt::Debug for WriterGrant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WriterGrant")
            .field("epoch", &self.epoch)
            .field("map_epoch", &self.map_epoch)
            .finish_non_exhaustive()
    }
}

/// One-byte role tag identifying which Build Unit kind produced a [`UnitReceipt`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UnitRole {
    /// Wave 1 `EmitRecords`: `VectorRecord` + `RecordLocation` + optional `OpaquePayload`.
    Records = 0,
    /// Wave 0 `MultiShardHeavy` `EmitShard`: non-root leaf/level-2 slice of one heavy tree.
    HeavySlice = 1,
    /// Wave 1 `EmitTreeTop`: directory + `INITIAL_ROOT` + optional non-root upper partitions.
    TreeTop = 2,
    /// Wave 0 `HeavySingleShard` or `Light` `EmitShard`: self-contained complete trees.
    CompleteTrees = 3,
}

impl UnitRole {
    fn from_u8(byte: u8) -> Result<Self> {
        match byte {
            0 => Ok(Self::Records),
            1 => Ok(Self::HeavySlice),
            2 => Ok(Self::TreeTop),
            3 => Ok(Self::CompleteTrees),
            _ => Err(Error::corruption()),
        }
    }
}

/// Unsealed flat emission accounting of one Build Unit before `ChunkCommitPipeline`
/// drains and syncs its commits to mint a [`UnitReceipt`].
///
/// Unit-local root-binding (`TreeManifest <-> root Header`) runs inside
/// [`TreeBatchEmitter::finish`](crate::storage::bulk_emit::TreeBatchEmitter::finish) before
/// flushing final tails, so receipts carry only cross-unit conservation deltas.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct UnitTally {
    pub role: UnitRole,
    pub records: u64,
    pub leaf_entries: u64,
    pub trees: u64,
    pub partitions: u64,
    pub kvs: u64,
    pub max_key_id: NonZeroU64,
    pub membership_delta: MultisetDigest,
    pub edge_delta: MultisetDigest,
}

impl UnitTally {
    /// Builds a validated `Records` tally from an `EmitRecords` emitter summary.
    pub(crate) fn from_records(summary: RecordEmitSummary) -> Result<Self> {
        let tally = Self {
            role: UnitRole::Records,
            records: summary.records,
            leaf_entries: 0,
            trees: 0,
            partitions: 0,
            kvs: summary.kvs,
            max_key_id: NonZeroU64::MIN,
            membership_delta: summary.location_digest,
            edge_delta: MultisetDigest::ZERO,
        };
        tally.validate()?;
        Ok(tally)
    }

    /// Builds a validated partition/tree tally (`HeavySlice`, `TreeTop`, or `CompleteTrees`)
    /// from a `TreeBatchEmitter` summary.
    pub(crate) fn from_partitions(role: UnitRole, summary: PartitionEmitSummary) -> Result<Self> {
        if role == UnitRole::Records {
            return Err(Error::corruption());
        }
        let tally = Self {
            role,
            records: 0,
            leaf_entries: summary.leaf_entries,
            trees: summary.trees,
            partitions: summary.partitions,
            kvs: summary.kvs,
            max_key_id: NonZeroU64::new(summary.max_key_id).ok_or_else(Error::corruption)?,
            membership_delta: MultisetDigest::ZERO - summary.entry_digest,
            edge_delta: summary.partition_digest - summary.child_digest,
        };
        tally.validate()?;
        Ok(tally)
    }

    /// Seals the committed tally of `(unit, attempt)` into a canonical fixed-size [`UnitReceipt`].
    #[must_use]
    pub(crate) const fn into_receipt(
        self,
        grant: WriterGrant,
        unit: u32,
        attempt: UnitAttempt,
    ) -> UnitReceipt {
        UnitReceipt {
            map_epoch: grant.map_epoch,
            shard_map: grant.shard_map,
            unit,
            attempt,
            role: self.role,
            records: self.records,
            leaf_entries: self.leaf_entries,
            trees: self.trees,
            partitions: self.partitions,
            kvs: self.kvs,
            max_key_id: self.max_key_id,
            membership_delta: self.membership_delta,
            edge_delta: self.edge_delta,
        }
    }

    fn validate(self) -> Result<()> {
        validate_role_fields(
            self.role,
            self.records,
            self.leaf_entries,
            self.trees,
            self.partitions,
            self.kvs,
            self.max_key_id,
            self.membership_delta,
            self.edge_delta,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "validates all fixed per-role fields shared by UnitTally and UnitReceipt"
)]
fn validate_role_fields(
    role: UnitRole,
    records: u64,
    leaf_entries: u64,
    trees: u64,
    partitions: u64,
    kvs: u64,
    max_key_id: NonZeroU64,
    membership_delta: MultisetDigest,
    edge_delta: MultisetDigest,
) -> Result<()> {
    if kvs == 0 || max_key_id.get() == u64::MAX {
        return Err(Error::corruption());
    }
    let valid = match role {
        UnitRole::Records => {
            records > 0
                && leaf_entries == 0
                && trees == 0
                && partitions == 0
                && max_key_id == NonZeroU64::MIN
                && edge_delta == MultisetDigest::ZERO
        }
        UnitRole::HeavySlice => {
            records == 0
                && leaf_entries > 0
                && trees == 0
                && partitions > 0
                && max_key_id.get() >= 2
        }
        UnitRole::TreeTop => {
            records == 0
                && leaf_entries == 0
                && trees == 1
                && partitions > 0
                && membership_delta == MultisetDigest::ZERO
        }
        UnitRole::CompleteTrees => {
            records == 0
                && trees > 0
                && leaf_entries >= trees
                && partitions >= trees
                && edge_delta == MultisetDigest::ZERO
        }
    };
    if !valid {
        return Err(Error::corruption());
    }
    Ok(())
}

/// Opaque canonical fixed-size record of what one Build Unit attempt wrote under one
/// Shard Map generation (`map_epoch`).
///
/// Receipts bind to `map_epoch` rather than the writer-fencing claim `epoch`, so
/// completed units remain publishable across same-map re-claims, while `attempt` binds
/// the receipt to the exact per-unit `UnitAttempt` counter verified at publication.
/// External drivers ship receipts between workers and
/// [`BulkBuildJob::publish`](crate::api::BulkBuildJob::publish) via [`Self::to_bytes`] and
/// [`Self::from_bytes`].
#[derive(Clone, Eq, PartialEq)]
pub struct UnitReceipt {
    /// Shard Map generation the unit wrote under (`>= 1`).
    pub(crate) map_epoch: u64,
    /// Digest of the Shard Map bound to `map_epoch`.
    pub(crate) shard_map: [u8; 32],
    /// Unit ID within the Shard Map.
    pub(crate) unit: u32,
    /// Per-unit monotonic attempt number (`>= 1`) verified against `UnitAttempt(unit)`.
    pub(crate) attempt: UnitAttempt,
    /// Build Unit role tag for per-role sanity checks.
    pub(crate) role: UnitRole,
    /// Vector Records written by this unit.
    pub(crate) records: u64,
    /// Leaf Entries written by this unit.
    pub(crate) leaf_entries: u64,
    /// Tree directory entries (`TreeManifest`/`TreeReverse`) written by this unit.
    pub(crate) trees: u64,
    /// Partitions written by this unit.
    pub(crate) partitions: u64,
    /// Serving KVs written by this unit.
    pub(crate) kvs: u64,
    /// Greatest `TreeId` or `PartitionKey` emitted by this unit (`1` for `Records`).
    pub(crate) max_key_id: NonZeroU64,
    /// Signed 128-bit leaf-membership conservation delta (`+location` or `-entry`).
    pub(crate) membership_delta: MultisetDigest,
    /// Signed 128-bit parent-child edge conservation delta (`partition - child`).
    pub(crate) edge_delta: MultisetDigest,
}

impl fmt::Debug for UnitReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnitReceipt")
            .field("map_epoch", &self.map_epoch)
            .field("unit", &self.unit)
            .field("attempt", &self.attempt)
            .field("role", &self.role)
            .field("records", &self.records)
            .field("leaf_entries", &self.leaf_entries)
            .field("trees", &self.trees)
            .field("partitions", &self.partitions)
            .field("kvs", &self.kvs)
            .finish_non_exhaustive()
    }
}

impl UnitReceipt {
    /// Shard Map generation the unit wrote under.
    #[must_use]
    pub const fn map_epoch(&self) -> u64 {
        self.map_epoch
    }

    /// Digest of the Shard Map bound to `map_epoch`.
    #[must_use]
    pub const fn shard_map(&self) -> [u8; 32] {
        self.shard_map
    }

    /// Unit ID within the Shard Map.
    #[must_use]
    pub const fn unit(&self) -> u32 {
        self.unit
    }

    /// Per-unit monotonic attempt number (`>= 1`) that wrote this receipt's KVs.
    #[must_use]
    pub const fn attempt(&self) -> u64 {
        self.attempt.get()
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

    fn validate(&self) -> Result<()> {
        if self.map_epoch == 0 || self.shard_map == [0; 32] {
            return Err(Error::corruption());
        }
        validate_role_fields(
            self.role,
            self.records,
            self.leaf_entries,
            self.trees,
            self.partitions,
            self.kvs,
            self.max_key_id,
            self.membership_delta,
            self.edge_delta,
        )
    }

    /// Canonical fixed-size encoding.
    ///
    /// # Errors
    /// Currently infallible; returns `Result` for symmetry with other framed codecs.
    pub fn to_bytes(&self) -> Result<Bytes> {
        let mut w = frame_writer(KIND_RECEIPT);
        w.u64(self.map_epoch);
        w.bytes(&self.shard_map);
        w.u32(self.unit);
        w.u64(self.attempt.get());
        w.u8(self.role as u8);
        w.u64(self.records);
        w.u64(self.leaf_entries);
        w.u64(self.trees);
        w.u64(self.partitions);
        w.u64(self.kvs);
        w.u64(self.max_key_id.get());
        w.bytes(&self.membership_delta.to_be_bytes());
        w.bytes(&self.edge_delta.to_be_bytes());
        Ok(finish_frame(w))
    }

    /// Decodes [`Self::to_bytes`], rejecting malformed bytes or self-inconsistent fields.
    ///
    /// # Errors
    /// `UnsupportedFormat` or `Corruption` for malformed or noncanonical bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let body = decode_frame_kind(bytes, KIND_RECEIPT)?;
        let mut r = Decoder::unbounded(body);
        let receipt = Self {
            map_epoch: r.u64()?,
            shard_map: r.array()?,
            unit: r.u32()?,
            attempt: UnitAttempt::new(r.u64()?).map_err(|_| Error::corruption())?,
            role: UnitRole::from_u8(r.u8()?)?,
            records: r.u64()?,
            leaf_entries: r.u64()?,
            trees: r.u64()?,
            partitions: r.u64()?,
            kvs: r.u64()?,
            max_key_id: NonZeroU64::new(r.u64()?).ok_or_else(Error::corruption)?,
            membership_delta: MultisetDigest::from_be_bytes(r.array()?),
            edge_delta: MultisetDigest::from_be_bytes(r.array()?),
        };
        r.finish()?;
        receipt.validate()?;
        Ok(receipt)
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

/// The active Shard Map generation and schema shape a receipt set must match, read from
/// `BuildState` and `IndexManifest`.
#[derive(Clone, Copy)]
pub(crate) struct ReceiptBinding {
    pub map_epoch: u64,
    pub shard_map: [u8; 32],
    pub units: u32,
    /// Input record count.
    pub items: u64,
    /// Whether the index has zero Tree Key fields.
    pub zero_tree_key: bool,
}

/// Verifies one Shard Map generation's complete receipt set (the publication equations)
/// in O(units) memory, returning the verified totals and the expected `UnitAttempt`
/// counter per unit `0..binding.units`.
///
/// Binding and completeness failures (another `map_epoch` or Shard Map, a missing unit,
/// or two different receipts for one `(unit, attempt)`) are `InvalidArgument`; corrupted
/// `ReceiptBinding` preconditions, per-role invariant violations, count mismatches,
/// unpaired heavy-tree counts, allocator headroom exhaustion, and non-zero conservation
/// deltas are `Corruption`.
pub(crate) fn verify_receipts(
    binding: ReceiptBinding,
    receipts: Vec<UnitReceipt>,
) -> Result<(ReceiptTotals, Vec<UnitAttempt>)> {
    if binding.map_epoch == 0
        || binding.shard_map == [0; 32]
        || (binding.items == 0 && binding.units != 0)
        || (binding.items > 0 && binding.units < 2)
    {
        return Err(Error::corruption());
    }
    let unique = dedup_and_check_binding(binding, receipts)?;

    let (mut records, mut leaf_entries, mut trees, mut partitions, mut entries) =
        (0_u64, 0_u64, 0_u64, 0_u64, 0_u64);
    let mut max_key_id = NonZeroU64::MIN;
    let (mut membership_delta, mut edge_delta) = (MultisetDigest::ZERO, MultisetDigest::ZERO);
    let (mut heavy_slices, mut tree_tops) = (0_u64, 0_u64);

    for r in &unique {
        r.validate()?;
        records = records
            .checked_add(r.records)
            .ok_or_else(Error::corruption)?;
        leaf_entries = leaf_entries
            .checked_add(r.leaf_entries)
            .ok_or_else(Error::corruption)?;
        trees = trees.checked_add(r.trees).ok_or_else(Error::corruption)?;
        partitions = partitions
            .checked_add(r.partitions)
            .ok_or_else(Error::corruption)?;
        entries = entries.checked_add(r.kvs).ok_or_else(Error::corruption)?;
        max_key_id = max_key_id.max(r.max_key_id);
        membership_delta += r.membership_delta;
        edge_delta += r.edge_delta;
        match r.role {
            UnitRole::HeavySlice => heavy_slices += 1,
            UnitRole::TreeTop => tree_tops += 1,
            UnitRole::Records | UnitRole::CompleteTrees => {}
        }
    }

    if records != binding.items
        || leaf_entries != binding.items
        || membership_delta != MultisetDigest::ZERO
        || edge_delta != MultisetDigest::ZERO
        || (binding.items > 0 && (trees == 0 || trees > binding.items))
        || (binding.zero_tree_key && trees != u64::from(binding.items > 0))
        || (heavy_slices > 0 && tree_tops == 0)
        || heavy_slices < tree_tops.saturating_mul(2)
    {
        return Err(Error::corruption());
    }

    let expected_attempts = unique.iter().map(|r| r.attempt).collect();
    Ok((
        ReceiptTotals {
            records,
            trees,
            partitions,
            entries,
            max_key_id,
        },
        expected_attempts,
    ))
}

/// Checks `map_epoch`/Shard Map binding, selects the highest `attempt` per unit (rejecting
/// two different receipts claiming the same `(unit, attempt)`), and requires dense unit
/// IDs `0..binding.units`.
fn dedup_and_check_binding(
    binding: ReceiptBinding,
    mut receipts: Vec<UnitReceipt>,
) -> Result<Vec<UnitReceipt>> {
    if receipts
        .iter()
        .any(|r| r.map_epoch != binding.map_epoch || r.shard_map != binding.shard_map)
    {
        return Err(Error::invalid_argument());
    }
    receipts.sort_unstable_by_key(|r| (r.unit, r.attempt));
    let mut write = 0_usize;
    for read in 0..receipts.len() {
        if write > 0 && receipts[write - 1].unit == receipts[read].unit {
            if receipts[write - 1].attempt == receipts[read].attempt {
                if receipts[write - 1] != receipts[read] {
                    return Err(Error::invalid_argument());
                }
            } else {
                // Sorted ascending by `attempt`, so `read` strictly supersedes `write - 1`.
                receipts.swap(write - 1, read);
            }
            continue;
        }
        if write != read {
            receipts.swap(write, read);
        }
        write += 1;
    }
    receipts.truncate(write);
    if receipts.len() != binding.units as usize
        || receipts
            .iter()
            .enumerate()
            .any(|(i, r)| r.unit as usize != i)
    {
        return Err(Error::invalid_argument());
    }
    Ok(receipts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::ErrorKind;
    use crate::storage::digest::Domain;

    fn d(seed: u8) -> MultisetDigest {
        MultisetDigest::element(Domain::BulkMembership, |e| {
            e.bytes(&[seed]);
        })
    }

    fn nz(v: u64) -> NonZeroU64 {
        NonZeroU64::new(v).unwrap()
    }

    fn grant() -> WriterGrant {
        WriterGrant {
            epoch: 5,
            map_epoch: 3,
            shard_map: [7; 32],
        }
    }

    fn wrap(unit: u32, tally: UnitTally) -> UnitReceipt {
        tally.into_receipt(grant(), unit, UnitAttempt::FIRST)
    }

    fn rec(unit: u32, records: u64, loc: MultisetDigest) -> UnitReceipt {
        wrap(
            unit,
            UnitTally {
                role: UnitRole::Records,
                records,
                leaf_entries: 0,
                trees: 0,
                partitions: 0,
                kvs: records * 2,
                max_key_id: NonZeroU64::MIN,
                membership_delta: loc,
                edge_delta: MultisetDigest::ZERO,
            },
        )
    }

    fn slice(
        unit: u32,
        partitions: u64,
        max_key_id: u64,
        entries: u64,
        entry_digest: MultisetDigest,
        edge_delta: MultisetDigest,
    ) -> UnitReceipt {
        wrap(
            unit,
            UnitTally {
                role: UnitRole::HeavySlice,
                records: 0,
                leaf_entries: entries,
                trees: 0,
                partitions,
                kvs: entries + 3,
                max_key_id: nz(max_key_id),
                membership_delta: MultisetDigest::ZERO - entry_digest,
                edge_delta,
            },
        )
    }

    fn top(unit: u32, partitions: u64, max_key_id: u64, edge_delta: MultisetDigest) -> UnitReceipt {
        wrap(
            unit,
            UnitTally {
                role: UnitRole::TreeTop,
                records: 0,
                leaf_entries: 0,
                trees: 1,
                partitions,
                kvs: 5,
                max_key_id: nz(max_key_id),
                membership_delta: MultisetDigest::ZERO,
                edge_delta,
            },
        )
    }

    fn complete(
        unit: u32,
        trees: u64,
        partitions: u64,
        max_key_id: u64,
        entries: u64,
        entry_digest: MultisetDigest,
    ) -> UnitReceipt {
        wrap(
            unit,
            UnitTally {
                role: UnitRole::CompleteTrees,
                records: 0,
                leaf_entries: entries,
                trees,
                partitions,
                kvs: entries + partitions * 4,
                max_key_id: nz(max_key_id),
                membership_delta: MultisetDigest::ZERO - entry_digest,
                edge_delta: MultisetDigest::ZERO,
            },
        )
    }

    fn valid() -> (ReceiptBinding, Vec<UnitReceipt>) {
        let receipts = vec![
            rec(0, 2, d(1) + d(2)),
            rec(1, 2, d(3)),
            top(2, 1, 1, MultisetDigest::ZERO - (d(5) + d(6))),
            slice(3, 1, 2, 1, d(1), d(5)),
            slice(4, 2, 101, 1, d(2), d(6)),
            complete(5, 2, 2, 1001, 2, d(3)),
        ];
        let binding = ReceiptBinding {
            map_epoch: 3,
            shard_map: [7; 32],
            units: 6,
            items: 4,
            zero_tree_key: false,
        };
        (binding, receipts)
    }

    fn find(receipts: &mut [UnitReceipt], unit: u32) -> &mut UnitReceipt {
        receipts.iter_mut().find(|r| r.unit == unit).unwrap()
    }

    fn err_after(mutate: impl FnOnce(&mut Vec<UnitReceipt>)) -> ErrorKind {
        let (binding, mut receipts) = valid();
        mutate(&mut receipts);
        verify_receipts(binding, receipts).unwrap_err().kind()
    }

    #[test]
    fn valid_set_verifies_and_selects_highest_attempt_per_unit() {
        let (binding, mut receipts) = valid();
        receipts.push(receipts[0].clone());
        let mut newer = receipts[1].clone();
        newer.attempt = UnitAttempt::new(4).unwrap();
        receipts.push(newer);
        receipts.reverse();
        let (totals, attempts) = verify_receipts(binding, receipts).unwrap();
        assert_eq!(
            totals,
            ReceiptTotals {
                records: 4,
                trees: 3,
                partitions: 6,
                entries: 4 + 4 + 5 + 4 + 4 + 10,
                max_key_id: nz(1001),
            }
        );
        assert_eq!(
            attempts
                .into_iter()
                .map(UnitAttempt::get)
                .collect::<Vec<_>>(),
            vec![1, 4, 1, 1, 1, 1]
        );

        let (empty, empty_attempts) = verify_receipts(
            ReceiptBinding {
                map_epoch: 1,
                shard_map: [7; 32],
                units: 0,
                items: 0,
                zero_tree_key: true,
            },
            Vec::new(),
        )
        .unwrap();
        assert_eq!(empty, ReceiptTotals::default());
        assert!(empty_attempts.is_empty());
    }

    #[test]
    fn binding_and_completeness_failures_are_invalid_argument() {
        assert_eq!(
            err_after(|r| r[0].map_epoch += 1),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            err_after(|r| r[0].shard_map[0] ^= 1),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            err_after(|r| {
                r.pop();
            }),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            err_after(|r| {
                let mut dup = r[0].clone();
                dup.kvs += 1;
                r.push(dup);
            }),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            err_after(|r| {
                let mut extra = r[0].clone();
                extra.unit = 6;
                r.push(extra);
            }),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn cross_unit_invariant_violations_fail_closed() {
        for bad in [
            ReceiptBinding {
                map_epoch: 0,
                shard_map: [7; 32],
                units: 0,
                items: 0,
                zero_tree_key: true,
            },
            ReceiptBinding {
                map_epoch: 1,
                shard_map: [0; 32],
                units: 0,
                items: 0,
                zero_tree_key: true,
            },
            ReceiptBinding {
                map_epoch: 1,
                shard_map: [7; 32],
                units: 2,
                items: 0,
                zero_tree_key: true,
            },
            ReceiptBinding {
                map_epoch: 1,
                shard_map: [7; 32],
                units: 1,
                items: 1,
                zero_tree_key: true,
            },
        ] {
            assert_eq!(
                verify_receipts(bad, Vec::new()).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }

        // 1-slice TreeTop, phantom 0-slice TreeTop, and orphan HeavySlice fail closed.
        let one_slice = vec![
            rec(0, 1, d(1)),
            top(1, 1, 1, MultisetDigest::ZERO - d(5)),
            slice(2, 1, 2, 1, d(1), d(5)),
        ];
        assert_eq!(
            verify_receipts(
                ReceiptBinding {
                    map_epoch: 3,
                    shard_map: [7; 32],
                    units: 3,
                    items: 1,
                    zero_tree_key: false,
                },
                one_slice,
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
        let (mut phantom_b, mut phantom) = valid();
        phantom_b.units = 7;
        phantom.push(top(6, 1, 2, MultisetDigest::ZERO));
        assert_eq!(
            verify_receipts(phantom_b, phantom).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        let orphan_b = ReceiptBinding {
            map_epoch: 3,
            shard_map: [7; 32],
            units: 2,
            items: 1,
            zero_tree_key: false,
        };
        assert_eq!(
            verify_receipts(
                orphan_b,
                vec![
                    rec(0, 1, d(1)),
                    slice(1, 1, 2, 1, d(1), MultisetDigest::ZERO)
                ],
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );

        // Zero-Tree-Key cardinality requires exact `trees == (items > 0)`.
        let z_b = ReceiptBinding {
            map_epoch: 3,
            shard_map: [7; 32],
            units: 2,
            items: 2,
            zero_tree_key: true,
        };
        verify_receipts(z_b, vec![rec(0, 2, d(1)), complete(1, 1, 3, 4, 2, d(1))]).unwrap();
        assert_eq!(
            verify_receipts(z_b, vec![rec(0, 2, d(1)), complete(1, 2, 2, 2, 2, d(1))])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Count mismatch, membership-delta mismatch, edge-delta mismatch, and `u64::MAX` ceiling.
        assert_eq!(
            err_after(|r| find(r, 3).leaf_entries = 2),
            ErrorKind::Corruption
        );
        assert_eq!(
            err_after(|r| find(r, 0).membership_delta = d(9)),
            ErrorKind::Corruption
        );
        assert_eq!(
            err_after(|r| find(r, 2).edge_delta += d(9)),
            ErrorKind::Corruption
        );
        assert_eq!(
            err_after(|r| find(r, 4).max_key_id = nz(u64::MAX)),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn receipts_and_grants_round_trip_canonically() {
        let (_, receipts) = valid();
        let expected_len = receipts[0].to_bytes().unwrap().len();
        for receipt in &receipts {
            let bytes = receipt.to_bytes().unwrap();
            assert_eq!(
                bytes.len(),
                expected_len,
                "receipt encoding must be fixed-size"
            );
            assert_eq!(UnitReceipt::from_bytes(&bytes).unwrap(), *receipt);
        }

        // Zero attempt cannot be represented by `UnitAttempt`; verify wire rejection directly.
        let mut zero_attempt_wire = frame_writer(KIND_RECEIPT);
        zero_attempt_wire.u64(1);
        zero_attempt_wire.bytes(&[7; 32]);
        zero_attempt_wire.u32(0);
        zero_attempt_wire.u64(0);
        zero_attempt_wire.u8(UnitRole::Records as u8);
        zero_attempt_wire.u64(1);
        zero_attempt_wire.u64(0);
        zero_attempt_wire.u64(0);
        zero_attempt_wire.u64(0);
        zero_attempt_wire.u64(2);
        zero_attempt_wire.u64(1);
        zero_attempt_wire.bytes(&d(1).to_be_bytes());
        zero_attempt_wire.bytes(&MultisetDigest::ZERO.to_be_bytes());
        assert_eq!(
            UnitReceipt::from_bytes(&finish_frame(zero_attempt_wire))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Self-inconsistent role/field combinations fail closed on decode.
        let mut zero_map_epoch = receipts[0].clone();
        zero_map_epoch.map_epoch = 0;
        let mut zero_map = receipts[0].clone();
        zero_map.shard_map = [0; 32];
        let mut zero_kvs = receipts[0].clone();
        zero_kvs.kvs = 0;
        let mut max_id = receipts[4].clone();
        max_id.max_key_id = nz(u64::MAX);
        let mut rec_zero_rows = receipts[0].clone();
        rec_zero_rows.records = 0;
        let mut rec_with_edge = receipts[0].clone();
        rec_with_edge.edge_delta = d(1);
        let mut slice_root_pk = receipts[3].clone();
        slice_root_pk.max_key_id = NonZeroU64::MIN;
        let mut slice_zero_entries = receipts[3].clone();
        slice_zero_entries.leaf_entries = 0;
        let mut top_two_trees = receipts[2].clone();
        top_two_trees.trees = 2;
        let mut top_with_membership = receipts[2].clone();
        top_with_membership.membership_delta = d(1);
        let mut complete_few_parts = receipts[5].clone();
        complete_few_parts.partitions = 1;
        let mut complete_with_edge = receipts[5].clone();
        complete_with_edge.edge_delta = d(1);

        for bad in [
            zero_map_epoch,
            zero_map,
            zero_kvs,
            max_id,
            rec_zero_rows,
            rec_with_edge,
            slice_root_pk,
            slice_zero_entries,
            top_two_trees,
            top_with_membership,
            complete_few_parts,
            complete_with_edge,
        ] {
            let bytes = bad.to_bytes().unwrap();
            assert_eq!(
                UnitReceipt::from_bytes(&bytes).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }

        // Wire framing errors: wrong kind, trailing bytes, unknown role tag, grant bounds.
        let g = grant();
        assert_eq!(WriterGrant::from_bytes(&g.to_bytes()).unwrap(), g);
        assert_eq!(
            UnitReceipt::from_bytes(&g.to_bytes()).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            WriterGrant::from_bytes(&receipts[0].to_bytes().unwrap())
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        for (epoch, map_epoch, shard_map) in [
            (0_u64, 0_u64, [7; 32]),
            (1, 0, [7; 32]),
            (2, 3, [7; 32]),
            (1, 1, [0; 32]),
        ] {
            let mut w = frame_writer(KIND_GRANT);
            w.u64(epoch);
            w.u64(map_epoch);
            w.bytes(&shard_map);
            assert_eq!(
                WriterGrant::from_bytes(&finish_frame(w))
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        }
        let mut w = frame_writer(KIND_RECEIPT);
        w.u64(3);
        w.bytes(&[7; 32]);
        w.u32(0);
        w.u64(1);
        w.u8(99);
        assert_eq!(
            UnitReceipt::from_bytes(&finish_frame(w))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let mut trailing = receipts[0].to_bytes().unwrap().to_vec();
        trailing.push(0);
        assert_eq!(
            UnitReceipt::from_bytes(&trailing).unwrap_err().kind(),
            ErrorKind::Corruption
        );
    }
}
