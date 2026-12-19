//! Writer Grants, opaque Unit Receipts, and the publication-time receipt verifier.
//!
//! A Unit Receipt is an O(1)-size canonical record of what one Build Unit attempt wrote
//! under one Shard Map generation (`map_epoch`). Receipts carry no MAC: any caller able to
//! forge one can already write the backend; the checks catch driver and builder errors.
//! Each receipt carries a role-tagged [`UnitTally`] (`Records`, `HeavySlice`, `TreeTop`,
//! or `CompleteTrees`) so cross-role fields are unrepresentable by construction.
//! [`verify_receipts`] checks the complete receipt set of a `map_epoch` — binding,
//! completeness (selecting the highest attempt per unit while rejecting conflicting
//! receipts at the same `(unit, attempt)`), disjoint Record-ID intervals, `TreeId` spans,
//! heavy `PartitionKey` spans, and schema-validated Tree Key bounds,
//! `TreeTop <-> HeavySlice` pairing, exact counts, and 128-bit membership and
//! per-heavy-tree closure digests — in O(units) memory before publication, returning the
//! expected per-unit `UnitAttempt` vector verified inside the activation transaction.

use std::fmt;
use std::num::NonZeroU64;

use bytes::Bytes;

use crate::api::{DataType, Error, MAX_FIELDS, PartitionKey, Result, TreeId};
use crate::storage::bulk_emit::{PartitionEmitSummary, RecordEmitSummary};
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES, TreeKey};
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

/// O(1) Tree Key bounds of the `TreeManifest`s written by one complete-tree Build Unit.
///
/// Heavy-tree units (`TreeTop` and `CompleteTrees(Heavy)`) emit one exact heavy Tree Key,
/// which may legitimately fall strictly inside a light shard's closed `[first, last]` span
/// (`LightRange`). Light ranges must be pairwise disjoint, heavy keys must be pairwise
/// distinct, and no heavy key may equal a light range's endpoints; interior heavy-key
/// exclusion is enforced by `EmitShard` against `ShardMap`.
#[derive(Clone, Eq, PartialEq)]
pub(crate) enum TreeKeyBounds {
    /// Single heavy Tree Key emitted by a `HeavySingleShard` unit.
    Heavy(Bytes),
    /// Closed `[first, last]` span of light Tree Keys emitted by a `Light` shard.
    LightRange { first: Bytes, last: Bytes },
}

impl fmt::Debug for TreeKeyBounds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Heavy(_) => f.write_str("Heavy([REDACTED])"),
            Self::LightRange { .. } => f.write_str("LightRange([REDACTED])"),
        }
    }
}

/// Unsealed role-tagged O(1)-size emission accounting of one Build Unit before
/// `ChunkCommitPipeline` drains and syncs its commits to mint a [`UnitReceipt`].
///
/// Unit-local root-binding (`TreeManifest <-> root Header`) runs inside
/// [`TreeBatchEmitter::finish`](crate::storage::bulk_emit::TreeBatchEmitter::finish) before
/// flushing final tails, so receipts carry only cross-unit conservation digests.
#[derive(Clone, Eq, PartialEq)]
pub(crate) enum UnitTally {
    /// Wave 1 `EmitRecords`: `VectorRecord` + `RecordLocation` + optional `OpaquePayload`.
    Records {
        first_id: Bytes,
        last_id: Bytes,
        records: u64,
        kvs: u64,
        location_digest: MultisetDigest,
    },
    /// Wave 0 `MultiShardHeavy` `EmitShard`: contiguous `[min_partition_key, max_partition_key]`
    /// leaf/level-2 slice (`min >= 2`) for one heavy `tree_id`.
    HeavySlice {
        tree_id: TreeId,
        min_partition_key: PartitionKey,
        max_partition_key: PartitionKey,
        leaf_entries: u64,
        kvs: u64,
        entry_digest: MultisetDigest,
        partition_digest: MultisetDigest,
        child_digest: MultisetDigest,
    },
    /// Wave 1 `EmitTreeTop`: directory + `INITIAL_ROOT` (`1`) + optional contiguous non-root
    /// upper partitions `[min, max]` (`min >= 2`) for one multi-shard heavy `tree_id`.
    TreeTop {
        tree_key: Bytes,
        tree_id: TreeId,
        upper_partitions: Option<(PartitionKey, PartitionKey)>,
        kvs: u64,
        partition_digest: MultisetDigest,
        child_digest: MultisetDigest,
    },
    /// Wave 0 `HeavySingleShard` or `Light` `EmitShard`: one or more self-contained trees
    /// owning contiguous `TreeId`s `[min_tree_id, max_tree_id]`.
    CompleteTrees {
        tree_keys: TreeKeyBounds,
        min_tree_id: TreeId,
        max_tree_id: TreeId,
        partitions: u64,
        max_partition_key: PartitionKey,
        leaf_entries: u64,
        kvs: u64,
        entry_digest: MultisetDigest,
    },
}

/// Copies a boundary key out of any larger backing `ShardMap` or caller `Bytes` buffer so
/// long-lived O(1) receipts never pin multi-megabyte artifacts in memory.
fn detach_bytes(bytes: &[u8]) -> Bytes {
    Bytes::copy_from_slice(bytes)
}

/// Returns the inclusive count `max - min + 1` of `[min, max]`, failing closed if `min > max`
/// or on `u64` overflow.
fn inclusive_span_len(min: u64, max: u64) -> Result<u64> {
    max.checked_sub(min)
        .and_then(|d| d.checked_add(1))
        .ok_or_else(Error::corruption)
}

/// Checks that closed `[first, last]` bounds match a non-zero distinct-key count (`first == last`
/// iff `count == 1`, `first < last` iff `count > 1`).
fn valid_closed_span(first: &[u8], last: &[u8], count: u64) -> bool {
    (count == 1 && first == last) || (count > 1 && first < last)
}

/// Extracts the non-empty `(min_tid, max_tid, min_pk, max_pk)` bounds from an emitter summary.
fn partition_bounds(
    summary: &PartitionEmitSummary,
) -> Result<(TreeId, TreeId, PartitionKey, PartitionKey)> {
    match (
        summary.min_tree_id,
        summary.max_tree_id,
        summary.min_partition_key,
        summary.max_partition_key,
    ) {
        (Some(min_tid), Some(max_tid), Some(min_pk), Some(max_pk)) => {
            Ok((min_tid, max_tid, min_pk, max_pk))
        }
        _ => Err(Error::corruption()),
    }
}

/// Extracts the single Tree Key emitted by a one-tree unit (`TreeTop` or `HeavySingleShard`).
fn single_tree_key(summary: &PartitionEmitSummary) -> Result<Bytes> {
    match (&summary.first_tree_key, &summary.last_tree_key) {
        (Some(first), Some(last)) if summary.trees == 1 && first == last => Ok(detach_bytes(first)),
        _ => Err(Error::corruption()),
    }
}

impl UnitTally {
    /// Builds a validated `Records` tally from an `EmitRecords` emitter summary.
    pub(crate) fn from_records(summary: RecordEmitSummary) -> Result<Self> {
        let tally = Self::Records {
            first_id: detach_bytes(&summary.first_id),
            last_id: detach_bytes(&summary.last_id),
            records: summary.records,
            kvs: summary.kvs,
            location_digest: summary.location_digest,
        };
        tally.validate()?;
        Ok(tally)
    }

    /// Builds a validated `HeavySlice` tally from a `MultiShardHeavy` emitter summary.
    pub(crate) fn from_heavy_slice(summary: PartitionEmitSummary) -> Result<Self> {
        let (min_tid, max_tid, min_pk, max_pk) = partition_bounds(&summary)?;
        if summary.trees != 0
            || min_tid != max_tid
            || summary.first_tree_key.is_some()
            || summary.last_tree_key.is_some()
            || summary.min_non_root_partition_key != Some(min_pk)
            || inclusive_span_len(min_pk.get(), max_pk.get())? != summary.partitions
        {
            return Err(Error::corruption());
        }
        let tally = Self::HeavySlice {
            tree_id: min_tid,
            min_partition_key: min_pk,
            max_partition_key: max_pk,
            leaf_entries: summary.leaf_entries,
            kvs: summary.kvs,
            entry_digest: summary.entry_digest,
            partition_digest: summary.partition_digest,
            child_digest: summary.child_digest,
        };
        tally.validate()?;
        Ok(tally)
    }

    /// Builds a validated `TreeTop` tally from an `EmitTreeTop` emitter summary.
    pub(crate) fn from_tree_top(summary: PartitionEmitSummary) -> Result<Self> {
        let (min_tid, max_tid, min_pk, max_pk) = partition_bounds(&summary)?;
        let tree_key = single_tree_key(&summary)?;
        if summary.leaf_entries != 0
            || summary.entry_digest != MultisetDigest::ZERO
            || min_tid != max_tid
            || min_pk != PartitionKey::INITIAL_ROOT
        {
            return Err(Error::corruption());
        }
        let upper_partitions = if summary.partitions == 1 {
            if max_pk != PartitionKey::INITIAL_ROOT || summary.min_non_root_partition_key.is_some()
            {
                return Err(Error::corruption());
            }
            None
        } else {
            let lo = summary
                .min_non_root_partition_key
                .ok_or_else(Error::corruption)?;
            let expected = inclusive_span_len(lo.get(), max_pk.get())?
                .checked_add(1)
                .ok_or_else(Error::corruption)?;
            if expected != summary.partitions {
                return Err(Error::corruption());
            }
            Some((lo, max_pk))
        };
        let tally = Self::TreeTop {
            tree_key,
            tree_id: min_tid,
            upper_partitions,
            kvs: summary.kvs,
            partition_digest: summary.partition_digest,
            child_digest: summary.child_digest,
        };
        tally.validate()?;
        Ok(tally)
    }

    /// Builds a validated `CompleteTrees(Heavy)` tally from a `HeavySingleShard` emitter summary.
    pub(crate) fn from_heavy_single_shard(summary: PartitionEmitSummary) -> Result<Self> {
        let tree_key = single_tree_key(&summary)?;
        Self::from_complete_trees(summary, TreeKeyBounds::Heavy(tree_key))
    }

    /// Builds a validated `CompleteTrees(LightRange)` tally from a `Light` shard emitter summary.
    pub(crate) fn from_light_shard(summary: PartitionEmitSummary) -> Result<Self> {
        let (Some(first), Some(last)) = (
            summary.first_tree_key.as_ref(),
            summary.last_tree_key.as_ref(),
        ) else {
            return Err(Error::corruption());
        };
        let bounds = TreeKeyBounds::LightRange {
            first: detach_bytes(first),
            last: detach_bytes(last),
        };
        Self::from_complete_trees(summary, bounds)
    }

    fn from_complete_trees(
        summary: PartitionEmitSummary,
        tree_keys: TreeKeyBounds,
    ) -> Result<Self> {
        let (min_tid, max_tid, min_pk, max_pk) = partition_bounds(&summary)?;
        if summary.partition_digest != summary.child_digest
            || min_pk != PartitionKey::INITIAL_ROOT
            || inclusive_span_len(min_tid.get(), max_tid.get())? != summary.trees
        {
            return Err(Error::corruption());
        }
        let tally = Self::CompleteTrees {
            tree_keys,
            min_tree_id: min_tid,
            max_tree_id: max_tid,
            partitions: summary.partitions,
            max_partition_key: max_pk,
            leaf_entries: summary.leaf_entries,
            kvs: summary.kvs,
            entry_digest: summary.entry_digest,
        };
        tally.validate()?;
        Ok(tally)
    }

    /// Seals the committed tally of `(unit, attempt)` into a canonical O(1)-size [`UnitReceipt`].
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
            tally: self,
        }
    }

    const fn records(&self) -> u64 {
        match self {
            Self::Records { records, .. } => *records,
            _ => 0,
        }
    }

    const fn leaf_entries(&self) -> u64 {
        match self {
            Self::HeavySlice { leaf_entries, .. } | Self::CompleteTrees { leaf_entries, .. } => {
                *leaf_entries
            }
            Self::Records { .. } | Self::TreeTop { .. } => 0,
        }
    }

    const fn trees(&self) -> u64 {
        match self {
            Self::Records { .. } | Self::HeavySlice { .. } => 0,
            Self::TreeTop { .. } => 1,
            Self::CompleteTrees {
                min_tree_id,
                max_tree_id,
                ..
            } => max_tree_id
                .get()
                .saturating_sub(min_tree_id.get())
                .saturating_add(1),
        }
    }

    const fn partitions(&self) -> u64 {
        match self {
            Self::Records { .. } => 0,
            Self::HeavySlice {
                min_partition_key,
                max_partition_key,
                ..
            } => max_partition_key
                .get()
                .saturating_sub(min_partition_key.get())
                .saturating_add(1),
            Self::TreeTop {
                upper_partitions, ..
            } => match upper_partitions {
                None => 1,
                Some((lo, hi)) => hi.get().saturating_sub(lo.get()).saturating_add(2),
            },
            Self::CompleteTrees { partitions, .. } => *partitions,
        }
    }

    const fn kvs(&self) -> u64 {
        match self {
            Self::Records { kvs, .. }
            | Self::HeavySlice { kvs, .. }
            | Self::TreeTop { kvs, .. }
            | Self::CompleteTrees { kvs, .. } => *kvs,
        }
    }

    /// Validates per-role structural invariants (key bounds, non-root `PartitionKey` ranges,
    /// contiguous `TreeId` spans, and non-zero counts).
    fn validate(&self) -> Result<()> {
        match self {
            Self::Records {
                first_id,
                last_id,
                records,
                ..
            } => {
                if first_id.is_empty()
                    || first_id.len() > MAX_RECORD_ID_BYTES
                    || last_id.len() > MAX_RECORD_ID_BYTES
                    || !valid_closed_span(first_id, last_id, *records)
                {
                    return Err(Error::corruption());
                }
            }
            Self::HeavySlice {
                min_partition_key,
                max_partition_key,
                leaf_entries,
                ..
            } => {
                if min_partition_key.get() < 2
                    || inclusive_span_len(min_partition_key.get(), max_partition_key.get()).is_err()
                    || *leaf_entries == 0
                {
                    return Err(Error::corruption());
                }
            }
            Self::TreeTop {
                tree_key,
                upper_partitions,
                partition_digest,
                ..
            } => {
                if tree_key.len() > MAX_TREE_KEY_BYTES
                    || (upper_partitions.is_none() && *partition_digest != MultisetDigest::ZERO)
                {
                    return Err(Error::corruption());
                }
                if let Some((lo, hi)) = *upper_partitions
                    && (lo.get() < 2
                        || inclusive_span_len(lo.get(), hi.get())?
                            .checked_add(1)
                            .is_none())
                {
                    return Err(Error::corruption());
                }
            }
            Self::CompleteTrees {
                tree_keys,
                min_tree_id,
                max_tree_id,
                partitions,
                max_partition_key,
                leaf_entries,
                ..
            } => {
                let trees = inclusive_span_len(min_tree_id.get(), max_tree_id.get())?;
                let max_valid_pk = partitions
                    .checked_sub(trees)
                    .and_then(|d| d.checked_add(1))
                    .ok_or_else(Error::corruption)?;
                let max_pk = max_partition_key.get();
                if *leaf_entries < trees
                    || max_pk < partitions.div_ceil(trees)
                    || max_pk > max_valid_pk
                {
                    return Err(Error::corruption());
                }
                match tree_keys {
                    TreeKeyBounds::Heavy(tk) if trees == 1 && tk.len() <= MAX_TREE_KEY_BYTES => {}
                    TreeKeyBounds::LightRange { first, last }
                        if first.len() <= MAX_TREE_KEY_BYTES
                            && last.len() <= MAX_TREE_KEY_BYTES
                            && valid_closed_span(first, last, trees) => {}
                    _ => return Err(Error::corruption()),
                }
            }
        }
        Ok(())
    }
}

/// Opaque canonical O(1)-size record of what one Build Unit attempt wrote under one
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
    /// Role-tagged O(1)-size counts, bounds, identifier spans, and cross-unit digests.
    pub(crate) tally: UnitTally,
}

impl fmt::Debug for UnitReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnitReceipt")
            .field("map_epoch", &self.map_epoch)
            .field("unit", &self.unit)
            .field("attempt", &self.attempt)
            .field("records", &self.tally.records())
            .field("leaf_entries", &self.tally.leaf_entries())
            .field("trees", &self.tally.trees())
            .field("partitions", &self.tally.partitions())
            .field("kvs", &self.tally.kvs())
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
        self.tally.records()
    }

    /// Leaf Entries written by this unit.
    #[must_use]
    pub const fn leaf_entries(&self) -> u64 {
        self.tally.leaf_entries()
    }

    /// Serving KVs written by this unit.
    #[must_use]
    pub const fn kvs(&self) -> u64 {
        self.tally.kvs()
    }

    /// Canonical encoding.
    ///
    /// # Errors
    /// `LimitExceeded` when a boundary key exceeds `u32::MAX` bytes.
    pub fn to_bytes(&self) -> Result<Bytes> {
        let mut w = frame_writer(KIND_RECEIPT);
        w.u64(self.map_epoch);
        w.bytes(&self.shard_map);
        w.u32(self.unit);
        w.u64(self.attempt.get());
        match &self.tally {
            UnitTally::Records {
                first_id,
                last_id,
                records,
                kvs,
                location_digest,
            } => {
                w.u8(0);
                w.sized_u32_bytes(first_id)?;
                w.sized_u32_bytes(last_id)?;
                w.u64(*records);
                w.u64(*kvs);
                w.bytes(&location_digest.to_be_bytes());
            }
            UnitTally::HeavySlice {
                tree_id,
                min_partition_key,
                max_partition_key,
                leaf_entries,
                kvs,
                entry_digest,
                partition_digest,
                child_digest,
            } => {
                w.u8(1);
                w.u64(tree_id.get());
                w.u64(min_partition_key.get());
                w.u64(max_partition_key.get());
                w.u64(*leaf_entries);
                w.u64(*kvs);
                w.bytes(&entry_digest.to_be_bytes());
                w.bytes(&partition_digest.to_be_bytes());
                w.bytes(&child_digest.to_be_bytes());
            }
            UnitTally::TreeTop {
                tree_key,
                tree_id,
                upper_partitions,
                kvs,
                partition_digest,
                child_digest,
            } => {
                w.u8(2);
                w.sized_u32_bytes(tree_key)?;
                w.u64(tree_id.get());
                match upper_partitions {
                    None => w.bool(false),
                    Some((lo, hi)) => {
                        w.bool(true);
                        w.u64(lo.get());
                        w.u64(hi.get());
                    }
                }
                w.u64(*kvs);
                w.bytes(&partition_digest.to_be_bytes());
                w.bytes(&child_digest.to_be_bytes());
            }
            UnitTally::CompleteTrees {
                tree_keys,
                min_tree_id,
                max_tree_id,
                partitions,
                max_partition_key,
                leaf_entries,
                kvs,
                entry_digest,
            } => {
                w.u8(3);
                match tree_keys {
                    TreeKeyBounds::Heavy(tk) => {
                        w.u8(0);
                        w.sized_u32_bytes(tk)?;
                    }
                    TreeKeyBounds::LightRange { first, last } => {
                        w.u8(1);
                        w.sized_u32_bytes(first)?;
                        w.sized_u32_bytes(last)?;
                    }
                }
                w.u64(min_tree_id.get());
                w.u64(max_tree_id.get());
                w.u64(*partitions);
                w.u64(max_partition_key.get());
                w.u64(*leaf_entries);
                w.u64(*kvs);
                w.bytes(&entry_digest.to_be_bytes());
            }
        }
        Ok(finish_frame(w))
    }

    /// Decodes [`Self::to_bytes`], rejecting malformed bytes or self-inconsistent fields.
    ///
    /// # Errors
    /// `UnsupportedFormat` or `Corruption` for malformed or noncanonical bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let body = decode_frame_kind(bytes, KIND_RECEIPT)?;
        let mut r = Decoder::unbounded(body);
        let map_epoch = r.u64()?;
        let shard_map = r.array()?;
        let unit = r.u32()?;
        let attempt = UnitAttempt::new(r.u64()?).map_err(|_| Error::corruption())?;
        let tally = match r.u8()? {
            0 => UnitTally::Records {
                first_id: r.copy_sized_bytes(1, MAX_RECORD_ID_BYTES)?,
                last_id: r.copy_sized_bytes(1, MAX_RECORD_ID_BYTES)?,
                records: r.u64()?,
                kvs: r.u64()?,
                location_digest: MultisetDigest::from_be_bytes(r.array()?),
            },
            1 => UnitTally::HeavySlice {
                tree_id: r.tree_id()?,
                min_partition_key: r.partition_key()?,
                max_partition_key: r.partition_key()?,
                leaf_entries: r.u64()?,
                kvs: r.u64()?,
                entry_digest: MultisetDigest::from_be_bytes(r.array()?),
                partition_digest: MultisetDigest::from_be_bytes(r.array()?),
                child_digest: MultisetDigest::from_be_bytes(r.array()?),
            },
            2 => UnitTally::TreeTop {
                tree_key: r.copy_sized_bytes(0, MAX_TREE_KEY_BYTES)?,
                tree_id: r.tree_id()?,
                upper_partitions: if r.bool()? {
                    Some((r.partition_key()?, r.partition_key()?))
                } else {
                    None
                },
                kvs: r.u64()?,
                partition_digest: MultisetDigest::from_be_bytes(r.array()?),
                child_digest: MultisetDigest::from_be_bytes(r.array()?),
            },
            3 => {
                let tree_keys = match r.u8()? {
                    0 => TreeKeyBounds::Heavy(r.copy_sized_bytes(0, MAX_TREE_KEY_BYTES)?),
                    1 => TreeKeyBounds::LightRange {
                        first: r.copy_sized_bytes(0, MAX_TREE_KEY_BYTES)?,
                        last: r.copy_sized_bytes(0, MAX_TREE_KEY_BYTES)?,
                    },
                    _ => return Err(Error::corruption()),
                };
                UnitTally::CompleteTrees {
                    tree_keys,
                    min_tree_id: r.tree_id()?,
                    max_tree_id: r.tree_id()?,
                    partitions: r.u64()?,
                    max_partition_key: r.partition_key()?,
                    leaf_entries: r.u64()?,
                    kvs: r.u64()?,
                    entry_digest: MultisetDigest::from_be_bytes(r.array()?),
                }
            }
            _ => return Err(Error::corruption()),
        };
        r.finish()?;
        if map_epoch == 0 || shard_map == [0; 32] {
            return Err(Error::corruption());
        }
        tally.validate()?;
        Ok(Self {
            map_epoch,
            shard_map,
            unit,
            attempt,
            tally,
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

/// The active Shard Map generation and Tree Key schema a receipt set must match, read
/// from `BuildState` and `IndexManifest`.
#[derive(Clone, Copy)]
pub(crate) struct ReceiptBinding {
    pub map_epoch: u64,
    pub shard_map: [u8; 32],
    pub units: u32,
    /// Input record count.
    pub items: u64,
    /// Ordered Tree Key field types (`count == 0` for a zero-Tree-Key index).
    pub tree_key_types: ([DataType; MAX_FIELDS], usize),
}

impl ReceiptBinding {
    const fn is_zero_tree_key(&self) -> bool {
        self.tree_key_types.1 == 0
    }

    fn key_types(&self) -> &[DataType] {
        &self.tree_key_types.0[..self.tree_key_types.1]
    }
}

type HeavyTopEntry = (
    TreeId,
    Option<(PartitionKey, PartitionKey)>,
    MultisetDigest,
    MultisetDigest,
);
type HeavySliceEntry = (
    TreeId,
    PartitionKey,
    PartitionKey,
    MultisetDigest,
    MultisetDigest,
);

/// Verifies one Shard Map generation's complete receipt set (the publication equations)
/// in O(units) memory, returning the verified totals and the expected `UnitAttempt`
/// counter per unit `0..binding.units`.
///
/// Binding and completeness failures (another `map_epoch` or Shard Map, a missing unit,
/// or two different receipts for one `(unit, attempt)`) are `InvalidArgument`; corrupted
/// `ReceiptBinding` preconditions, zero `attempt`, overlapping Record-ID intervals,
/// `TreeId` spans, heavy `PartitionKey` spans, or Tree Key bounds, malformed Tree Key
/// bytes, unpaired heavy slices/tops, count mismatches, and digest inequalities are
/// `Corruption`.
pub(crate) fn verify_receipts(
    binding: ReceiptBinding,
    receipts: Vec<UnitReceipt>,
) -> Result<(ReceiptTotals, Vec<UnitAttempt>)> {
    if binding.map_epoch == 0
        || binding.shard_map == [0; 32]
        || binding.tree_key_types.1 > MAX_FIELDS
        || (binding.items == 0 && binding.units != 0)
        || (binding.items > 0 && binding.units < 2)
    {
        return Err(Error::corruption());
    }
    let unique = dedup_and_check_binding(binding, receipts)?;

    let mut intervals: Vec<(&Bytes, &Bytes)> = Vec::new();
    let mut heavy_keys: Vec<&Bytes> = Vec::new();
    let mut light_ranges: Vec<(&Bytes, &Bytes)> = Vec::new();
    let mut tree_id_ranges: Vec<(TreeId, TreeId)> = Vec::new();
    let mut heavy_tops: Vec<HeavyTopEntry> = Vec::new();
    let mut heavy_slices: Vec<HeavySliceEntry> = Vec::new();

    let (mut records, mut leaf_entries, mut trees, mut partitions, mut entries) =
        (0_u64, 0_u64, 0_u64, 0_u64, 0_u64);
    let (mut max_tree_id, mut max_partition_key) = (0_u64, 0_u64);
    let (mut location_digest, mut entry_digest) = (MultisetDigest::ZERO, MultisetDigest::ZERO);

    for r in &unique {
        r.tally.validate()?;
        records = records
            .checked_add(r.tally.records())
            .ok_or_else(Error::corruption)?;
        leaf_entries = leaf_entries
            .checked_add(r.tally.leaf_entries())
            .ok_or_else(Error::corruption)?;
        trees = trees
            .checked_add(r.tally.trees())
            .ok_or_else(Error::corruption)?;
        partitions = partitions
            .checked_add(r.tally.partitions())
            .ok_or_else(Error::corruption)?;
        entries = entries
            .checked_add(r.tally.kvs())
            .ok_or_else(Error::corruption)?;

        match &r.tally {
            UnitTally::Records {
                first_id,
                last_id,
                location_digest: loc,
                ..
            } => {
                location_digest += *loc;
                intervals.push((first_id, last_id));
            }
            UnitTally::HeavySlice {
                tree_id,
                min_partition_key,
                max_partition_key: max_pk,
                entry_digest: ed,
                partition_digest: pd,
                child_digest: cd,
                ..
            } => {
                max_tree_id = max_tree_id.max(tree_id.get());
                max_partition_key = max_partition_key.max(max_pk.get());
                entry_digest += *ed;
                heavy_slices.push((*tree_id, *min_partition_key, *max_pk, *pd, *cd));
            }
            UnitTally::TreeTop {
                tree_key,
                tree_id,
                upper_partitions,
                partition_digest: pd,
                child_digest: cd,
                ..
            } => {
                let max_pk = upper_partitions.map_or(PartitionKey::INITIAL_ROOT, |(_, hi)| hi);
                max_tree_id = max_tree_id.max(tree_id.get());
                max_partition_key = max_partition_key.max(max_pk.get());
                heavy_keys.push(tree_key);
                tree_id_ranges.push((*tree_id, *tree_id));
                heavy_tops.push((*tree_id, *upper_partitions, *pd, *cd));
            }
            UnitTally::CompleteTrees {
                tree_keys,
                min_tree_id,
                max_tree_id: max_tid,
                max_partition_key: max_pk,
                entry_digest: ed,
                ..
            } => {
                max_tree_id = max_tree_id.max(max_tid.get());
                max_partition_key = max_partition_key.max(max_pk.get());
                entry_digest += *ed;
                tree_id_ranges.push((*min_tree_id, *max_tid));
                match tree_keys {
                    TreeKeyBounds::Heavy(tk) => heavy_keys.push(tk),
                    TreeKeyBounds::LightRange { first, last } => light_ranges.push((first, last)),
                }
            }
        }
    }

    // Records & exact leaf membership conservation.
    intervals.sort_unstable();
    if intervals.windows(2).any(|w| w[0].1 >= w[1].0)
        || records != binding.items
        || leaf_entries != binding.items
        || location_digest != entry_digest
        || (binding.items > 0 && (trees == 0 || trees > binding.items))
    {
        return Err(Error::corruption());
    }

    // Cross-unit `TreeId` span disjointness across all tree-owning units.
    tree_id_ranges.sort_unstable();
    if tree_id_ranges.windows(2).any(|w| w[0].1 >= w[1].0) {
        return Err(Error::corruption());
    }

    // Heavy multi-shard pairing, `PartitionKey` span disjointness, and per-tree edge closure.
    verify_heavy_trees(&mut heavy_tops, &mut heavy_slices)?;

    // Cross-unit Tree Key disjointness and canonical schema validation.
    verify_tree_key_bounds(
        binding,
        &mut heavy_keys,
        &mut light_ranges,
        trees,
        max_tree_id,
    )?;

    let max_key_id = max_tree_id.max(max_partition_key).max(1);
    if max_key_id == u64::MAX {
        return Err(Error::corruption());
    }
    let expected_attempts = unique.iter().map(|r| r.attempt).collect();
    Ok((
        ReceiptTotals {
            records,
            trees,
            partitions,
            entries,
            max_key_id: NonZeroU64::new(max_key_id).ok_or_else(Error::corruption)?,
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

/// Verifies every `TreeTop` pairs with `>= 2` disjoint-`PartitionKey` `HeavySlice` units under
/// the same `TreeId` (also disjoint from any `upper_partitions`), no orphan `HeavySlice`
/// exists, and every multi-shard heavy tree satisfies per-tree edge closure
/// (`partition_digest == child_digest`).
fn verify_heavy_trees(tops: &mut [HeavyTopEntry], slices: &mut [HeavySliceEntry]) -> Result<()> {
    tops.sort_unstable_by_key(|t| t.0);
    slices.sort_unstable_by_key(|s| (s.0, s.1, s.2));
    let mut si = 0_usize;
    for &(tree_id, upper, top_pd, top_cd) in tops.iter() {
        let start = si;
        let mut prev_max_pk: Option<PartitionKey> = None;
        let mut part_d = top_pd;
        let mut child_d = top_cd;
        while si < slices.len() && slices[si].0 == tree_id {
            let (_, min_pk, max_pk, pd, cd) = slices[si];
            if prev_max_pk.is_some_and(|prev| prev >= min_pk)
                || upper.is_some_and(|(u_lo, u_hi)| !(max_pk < u_lo || min_pk > u_hi))
            {
                return Err(Error::corruption());
            }
            prev_max_pk = Some(max_pk);
            part_d += pd;
            child_d += cd;
            si += 1;
        }
        if si - start < 2 || part_d != child_d {
            return Err(Error::corruption());
        }
    }
    if si != slices.len() {
        return Err(Error::corruption());
    }
    Ok(())
}

/// Checks cross-unit Tree Key disjointness (distinct heavy keys, disjoint light ranges, no
/// heavy key colliding with a light endpoint), zero-Tree-Key cardinality, and canonical
/// `TreeKey` encoding against the index's Tree Key schema.
fn verify_tree_key_bounds(
    binding: ReceiptBinding,
    heavy_keys: &mut [&Bytes],
    light_ranges: &mut [(&Bytes, &Bytes)],
    trees: u64,
    max_tree_id: u64,
) -> Result<()> {
    heavy_keys.sort_unstable();
    light_ranges.sort_unstable();
    if heavy_keys.windows(2).any(|w| w[0] == w[1])
        || light_ranges.windows(2).any(|w| w[0].1 >= w[1].0)
        || light_ranges.iter().any(|&(first, last)| {
            heavy_keys.binary_search(&first).is_ok() || heavy_keys.binary_search(&last).is_ok()
        })
    {
        return Err(Error::corruption());
    }
    if binding.is_zero_tree_key() && (trees != u64::from(binding.items > 0) || max_tree_id > 1) {
        return Err(Error::corruption());
    }
    let key_types = binding.key_types();
    let all_bounds = heavy_keys
        .iter()
        .copied()
        .chain(light_ranges.iter().flat_map(|&(first, last)| [first, last]));
    for tk in all_bounds {
        TreeKey::validate_encoded(key_types, tk).map_err(|_| Error::corruption())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{ErrorKind, Value};
    use crate::storage::digest::Domain;

    fn d(seed: u8) -> MultisetDigest {
        MultisetDigest::element(Domain::BulkMembership, |e| {
            e.bytes(&[seed]);
        })
    }

    fn tid(v: u64) -> TreeId {
        TreeId::new(v).unwrap()
    }

    fn pk(v: u64) -> PartitionKey {
        PartitionKey::new(v).unwrap()
    }

    fn string_key_types() -> ([DataType; MAX_FIELDS], usize) {
        let mut types = [DataType::Bool; MAX_FIELDS];
        types[0] = DataType::String;
        (types, 1)
    }

    fn zero_key_types() -> ([DataType; MAX_FIELDS], usize) {
        ([DataType::Bool; MAX_FIELDS], 0)
    }

    fn enc_tk(s: &str) -> Bytes {
        TreeKey::encode(&[DataType::String], &[Value::string(s).unwrap()])
            .unwrap()
            .to_bytes()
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

    fn rec(
        unit: u32,
        first: &'static [u8],
        last: &'static [u8],
        records: u64,
        loc: MultisetDigest,
    ) -> UnitReceipt {
        wrap(
            unit,
            UnitTally::Records {
                first_id: Bytes::from_static(first),
                last_id: Bytes::from_static(last),
                records,
                kvs: records * 2,
                location_digest: loc,
            },
        )
    }

    fn slice(
        unit: u32,
        tree_id: u64,
        pks: (u64, u64),
        entries: u64,
        ed: MultisetDigest,
        pd: MultisetDigest,
        cd: MultisetDigest,
    ) -> UnitReceipt {
        wrap(
            unit,
            UnitTally::HeavySlice {
                tree_id: tid(tree_id),
                min_partition_key: pk(pks.0),
                max_partition_key: pk(pks.1),
                leaf_entries: entries,
                kvs: entries + 3,
                entry_digest: ed,
                partition_digest: pd,
                child_digest: cd,
            },
        )
    }

    fn top(
        unit: u32,
        tree_key: Bytes,
        tree_id: u64,
        upper: Option<(u64, u64)>,
        pd: MultisetDigest,
        cd: MultisetDigest,
    ) -> UnitReceipt {
        wrap(
            unit,
            UnitTally::TreeTop {
                tree_key,
                tree_id: tid(tree_id),
                upper_partitions: upper.map(|(lo, hi)| (pk(lo), pk(hi))),
                kvs: 5,
                partition_digest: pd,
                child_digest: cd,
            },
        )
    }

    fn complete(
        unit: u32,
        tree_keys: TreeKeyBounds,
        tids: (u64, u64),
        partitions: u64,
        max_pk: u64,
        entries: u64,
        ed: MultisetDigest,
    ) -> UnitReceipt {
        wrap(
            unit,
            UnitTally::CompleteTrees {
                tree_keys,
                min_tree_id: tid(tids.0),
                max_tree_id: tid(tids.1),
                partitions,
                max_partition_key: pk(max_pk),
                leaf_entries: entries,
                kvs: entries + partitions * 4,
                entry_digest: ed,
            },
        )
    }

    /// Two Records units, one multi-shard heavy `TreeTop` (`tree_id = 1`, key `"m"`), two
    /// disjoint `HeavySlice` shards, and one `CompleteTrees(LightRange)` whose `[a, z]`
    /// legitimately encloses heavy key `"m"`.
    fn valid() -> (ReceiptBinding, Vec<UnitReceipt>) {
        let receipts = vec![
            rec(0, b"a", b"c", 2, d(1) + d(2)),
            rec(1, b"d", b"e", 2, d(3)),
            top(2, enc_tk("m"), 1, None, MultisetDigest::ZERO, d(5) + d(6)),
            slice(3, 1, (2, 2), 1, d(1), d(5), MultisetDigest::ZERO),
            slice(4, 1, (100, 101), 1, d(2), d(6) + d(7), d(7)),
            complete(
                5,
                TreeKeyBounds::LightRange {
                    first: enc_tk("a"),
                    last: enc_tk("z"),
                },
                (1000, 1001),
                2,
                1,
                2,
                d(3),
            ),
        ];
        let binding = ReceiptBinding {
            map_epoch: 3,
            shard_map: [7; 32],
            units: 6,
            items: 4,
            tree_key_types: string_key_types(),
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
                max_key_id: NonZeroU64::new(1001).unwrap(),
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
                tree_key_types: zero_key_types(),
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
                if let UnitTally::Records { kvs, .. } = &mut dup.tally {
                    *kvs += 1;
                }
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
        // Invalid `ReceiptBinding` preconditions fail upfront as `Corruption`.
        for bad in [
            ReceiptBinding {
                map_epoch: 0,
                shard_map: [7; 32],
                units: 0,
                items: 0,
                tree_key_types: zero_key_types(),
            },
            ReceiptBinding {
                map_epoch: 1,
                shard_map: [0; 32],
                units: 0,
                items: 0,
                tree_key_types: zero_key_types(),
            },
            ReceiptBinding {
                map_epoch: 1,
                shard_map: [7; 32],
                units: 2,
                items: 0,
                tree_key_types: zero_key_types(),
            },
            ReceiptBinding {
                map_epoch: 1,
                shard_map: [7; 32],
                units: 1,
                items: 1,
                tree_key_types: zero_key_types(),
            },
        ] {
            assert_eq!(
                verify_receipts(bad, Vec::new()).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }

        // Overlapping Record-ID interval.
        assert_eq!(
            err_after(|r| {
                let UnitTally::Records { first_id, .. } = &mut find(r, 1).tally else {
                    unreachable!()
                };
                *first_id = Bytes::from_static(b"c");
            }),
            ErrorKind::Corruption
        );

        // Cross-unit TreeId collision.
        assert_eq!(
            err_after(|r| {
                *find(r, 5) = complete(5, TreeKeyBounds::Heavy(enc_tk("q")), (1, 1), 1, 1, 2, d(3));
            }),
            ErrorKind::Corruption
        );

        // Overlapping HeavySlice PartitionKeys.
        assert_eq!(
            err_after(|r| {
                let UnitTally::HeavySlice {
                    min_partition_key,
                    max_partition_key,
                    ..
                } = &mut find(r, 4).tally
                else {
                    unreachable!()
                };
                *min_partition_key = pk(2);
                *max_partition_key = pk(3);
            }),
            ErrorKind::Corruption
        );

        // HeavySlice colliding with TreeTop `upper_partitions`.
        assert_eq!(
            err_after(|r| {
                let UnitTally::TreeTop {
                    upper_partitions, ..
                } = &mut find(r, 2).tally
                else {
                    unreachable!()
                };
                *upper_partitions = Some((pk(101), pk(105)));
            }),
            ErrorKind::Corruption
        );

        // 1-slice TreeTop, phantom 0-slice TreeTop, and orphan HeavySlice.
        let one_slice = vec![
            rec(0, b"a", b"a", 1, d(1)),
            top(1, enc_tk("m"), 1, None, MultisetDigest::ZERO, d(5)),
            slice(2, 1, (2, 2), 1, d(1), d(5), MultisetDigest::ZERO),
        ];
        assert_eq!(
            verify_receipts(
                ReceiptBinding {
                    map_epoch: 3,
                    shard_map: [7; 32],
                    units: 3,
                    items: 1,
                    tree_key_types: string_key_types(),
                },
                one_slice,
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
        let (mut phantom_b, mut phantom) = valid();
        phantom_b.units = 7;
        phantom.push(top(
            6,
            enc_tk("orphan"),
            2,
            None,
            MultisetDigest::ZERO,
            MultisetDigest::ZERO,
        ));
        assert_eq!(
            verify_receipts(phantom_b, phantom).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        let (mut orphan_b, mut orphan) = valid();
        orphan_b.units = 7;
        orphan_b.items = 5;
        *find(&mut orphan, 1) = rec(1, b"d", b"f", 3, d(3) + d(8));
        orphan.push(slice(
            6,
            99,
            (2, 2),
            1,
            d(8),
            MultisetDigest::ZERO,
            MultisetDigest::ZERO,
        ));
        assert_eq!(
            verify_receipts(orphan_b, orphan).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // Opposing edge-digest errors across two heavy trees cannot cancel out.
        let two_b = ReceiptBinding {
            map_epoch: 3,
            shard_map: [7; 32],
            units: 7,
            items: 4,
            tree_key_types: string_key_types(),
        };
        let mut two = vec![
            rec(0, b"a", b"d", 4, d(1) + d(2) + d(3) + d(4)),
            top(
                1,
                enc_tk("h1"),
                1,
                None,
                MultisetDigest::ZERO,
                d(10) + d(11),
            ),
            slice(2, 1, (2, 2), 1, d(1), d(10), MultisetDigest::ZERO),
            slice(3, 1, (10, 10), 1, d(2), d(11), MultisetDigest::ZERO),
            top(
                4,
                enc_tk("h2"),
                2,
                None,
                MultisetDigest::ZERO,
                d(20) + d(21),
            ),
            slice(5, 2, (2, 2), 1, d(3), d(20), MultisetDigest::ZERO),
            slice(6, 2, (10, 10), 1, d(4), d(21), MultisetDigest::ZERO),
        ];
        verify_receipts(two_b, two.clone()).unwrap();
        let UnitTally::TreeTop { child_digest, .. } = &mut find(&mut two, 1).tally else {
            unreachable!()
        };
        *child_digest += d(99);
        let UnitTally::TreeTop { child_digest, .. } = &mut find(&mut two, 4).tally else {
            unreachable!()
        };
        *child_digest -= d(99);
        assert_eq!(
            verify_receipts(two_b, two).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // Duplicate heavy key, heavy key colliding with light endpoint, overlapping light ranges.
        assert_eq!(
            err_after(|r| {
                *find(r, 5) = complete(5, TreeKeyBounds::Heavy(enc_tk("m")), (2, 2), 1, 1, 2, d(3));
            }),
            ErrorKind::Corruption
        );
        for endpoint in [enc_tk("a"), enc_tk("z")] {
            assert_eq!(
                err_after(|r| {
                    let UnitTally::TreeTop { tree_key, .. } = &mut find(r, 2).tally else {
                        unreachable!()
                    };
                    *tree_key = endpoint;
                }),
                ErrorKind::Corruption
            );
        }
        let light2_b = ReceiptBinding {
            map_epoch: 3,
            shard_map: [7; 32],
            units: 3,
            items: 4,
            tree_key_types: string_key_types(),
        };
        let mut light2 = vec![
            rec(0, b"a", b"d", 4, d(1) + d(2)),
            complete(
                1,
                TreeKeyBounds::LightRange {
                    first: enc_tk("a"),
                    last: enc_tk("z"),
                },
                (1000, 1001),
                2,
                1,
                2,
                d(1),
            ),
            complete(
                2,
                TreeKeyBounds::LightRange {
                    first: enc_tk("za"),
                    last: enc_tk("zz"),
                },
                (2000, 2001),
                2,
                1,
                2,
                d(2),
            ),
        ];
        verify_receipts(light2_b, light2.clone()).unwrap();
        let UnitTally::CompleteTrees { tree_keys, .. } = &mut find(&mut light2, 2).tally else {
            unreachable!()
        };
        *tree_keys = TreeKeyBounds::LightRange {
            first: enc_tk("y"),
            last: enc_tk("zz"),
        };
        assert_eq!(
            verify_receipts(light2_b, light2).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // Malformed / empty TreeKey schema rejection and zero-Tree-Key cardinality.
        for bad_tk in [Bytes::from_static(b"not-terminated"), Bytes::new()] {
            assert_eq!(
                err_after(|r| {
                    let UnitTally::TreeTop { tree_key, .. } = &mut find(r, 2).tally else {
                        unreachable!()
                    };
                    *tree_key = bad_tk;
                }),
                ErrorKind::Corruption
            );
        }
        let z_b = ReceiptBinding {
            map_epoch: 3,
            shard_map: [7; 32],
            units: 2,
            items: 1,
            tree_key_types: zero_key_types(),
        };
        let z_rec = rec(0, b"a", b"a", 1, d(1));
        let z_ok = complete(
            1,
            TreeKeyBounds::LightRange {
                first: Bytes::new(),
                last: Bytes::new(),
            },
            (1, 1),
            1,
            1,
            1,
            d(1),
        );
        verify_receipts(z_b, vec![z_rec.clone(), z_ok]).unwrap();
        let z_bad_tid = complete(
            1,
            TreeKeyBounds::LightRange {
                first: Bytes::new(),
                last: Bytes::new(),
            },
            (2, 2),
            1,
            1,
            1,
            d(1),
        );
        assert_eq!(
            verify_receipts(z_b, vec![z_rec.clone(), z_bad_tid])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let z_nonempty = complete(1, TreeKeyBounds::Heavy(enc_tk("x")), (1, 1), 1, 1, 1, d(1));
        assert_eq!(
            verify_receipts(z_b, vec![z_rec, z_nonempty])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Count mismatch, membership-digest mismatch, and `u64::MAX` allocator ceiling.
        assert_eq!(
            err_after(|r| {
                let UnitTally::HeavySlice { leaf_entries, .. } = &mut find(r, 3).tally else {
                    unreachable!()
                };
                *leaf_entries = 2;
            }),
            ErrorKind::Corruption
        );
        assert_eq!(
            err_after(|r| {
                let UnitTally::Records {
                    location_digest, ..
                } = &mut find(r, 0).tally
                else {
                    unreachable!()
                };
                *location_digest = d(9);
            }),
            ErrorKind::Corruption
        );
        assert_eq!(
            err_after(|r| {
                let UnitTally::HeavySlice {
                    min_partition_key,
                    max_partition_key,
                    ..
                } = &mut find(r, 4).tally
                else {
                    unreachable!()
                };
                *min_partition_key = pk(u64::MAX - 1);
                *max_partition_key = pk(u64::MAX);
            }),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn receipts_and_grants_round_trip_canonically() {
        let (_, mut receipts) = valid();
        receipts.push(top(6, enc_tk("deep"), 2, Some((1_000, 1_005)), d(8), d(8)));
        receipts.push(complete(
            7,
            TreeKeyBounds::Heavy(enc_tk("solo")),
            (3, 3),
            3,
            3,
            4,
            d(9),
        ));
        for receipt in &receipts {
            let bytes = receipt.to_bytes().unwrap();
            assert_eq!(UnitReceipt::from_bytes(&bytes).unwrap(), *receipt);
        }

        // `Debug` redacts raw Record IDs and Tree Keys.
        let rec_secret = rec(0, b"secret-id", b"secret-id", 1, d(1));
        let bounds_secret = TreeKeyBounds::Heavy(Bytes::from_static(b"secret-tk"));
        let dbg = format!("{rec_secret:?} {bounds_secret:?}");
        assert!(!dbg.contains("secret-id") && !dbg.contains("secret-tk"));

        // Self-inconsistent receipts fail closed on decode.
        // Zero attempt cannot be represented by `UnitAttempt`, so verify wire rejection directly.
        let mut zero_attempt_wire = frame_writer(KIND_RECEIPT);
        zero_attempt_wire.u64(1);
        zero_attempt_wire.bytes(&[7; 32]);
        zero_attempt_wire.u32(0);
        zero_attempt_wire.u64(0);
        zero_attempt_wire.u8(0);
        zero_attempt_wire.sized_u32_bytes(b"a").unwrap();
        zero_attempt_wire.sized_u32_bytes(b"a").unwrap();
        zero_attempt_wire.u64(1);
        zero_attempt_wire.u64(2);
        zero_attempt_wire.bytes(&d(1).to_be_bytes());
        assert_eq!(
            UnitReceipt::from_bytes(&finish_frame(zero_attempt_wire))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        let mut zero_map_epoch = receipts[0].clone();
        zero_map_epoch.map_epoch = 0;
        let mut zero_map = receipts[0].clone();
        zero_map.shard_map = [0; 32];
        let bad_cases = [
            zero_map_epoch,
            zero_map,
            rec(0, b"z", b"a", 2, d(1)),
            rec(0, b"a", b"a", 2, d(1)),
            slice(3, 1, (1, 2), 1, d(1), d(2), MultisetDigest::ZERO),
            slice(3, 1, (5, 4), 1, d(1), d(2), MultisetDigest::ZERO),
            slice(3, 1, (2, 2), 0, d(1), d(2), MultisetDigest::ZERO),
            top(2, enc_tk("m"), 1, None, d(1), d(1)),
            top(2, enc_tk("m"), 1, Some((1, 2)), d(1), d(1)),
            top(2, enc_tk("m"), 1, Some((5, 4)), d(1), d(1)),
            complete(5, TreeKeyBounds::Heavy(enc_tk("m")), (1, 1), 3, 1, 3, d(1)),
            complete(5, TreeKeyBounds::Heavy(enc_tk("m")), (1, 1), 3, 4, 3, d(1)),
            complete(5, TreeKeyBounds::Heavy(enc_tk("m")), (1, 2), 2, 1, 2, d(1)),
            complete(
                5,
                TreeKeyBounds::LightRange {
                    first: enc_tk("z"),
                    last: enc_tk("a"),
                },
                (10, 11),
                2,
                1,
                2,
                d(1),
            ),
            complete(
                5,
                TreeKeyBounds::LightRange {
                    first: enc_tk("a"),
                    last: enc_tk("b"),
                },
                (10, 11),
                1,
                1,
                2,
                d(1),
            ),
        ];
        for bad in &bad_cases {
            let bytes = bad.to_bytes().unwrap();
            assert_eq!(
                UnitReceipt::from_bytes(&bytes).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }

        // Wire framing errors: wrong kind, trailing bytes, unknown role/bounds tags, grant.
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
