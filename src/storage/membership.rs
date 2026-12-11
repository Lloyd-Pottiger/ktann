//! Atomic Foreground Mutations of exact record membership (ADR 0001).
//!
//! Each mutation updates the Vector Record, Record Location, Opaque Payload,
//! Leaf Entry, leaf `LeafCounter`, and Synopsis in one transaction. Routing and
//! retries belong to maintenance; these operations use the supplied expected
//! and target locations.
//!
//! Record-group writes are queued in a [`MutationBuilder`]. Leaf counter and
//! Synopsis changes accumulate per leaf so a batch reads and writes each leaf's
//! metadata once. Callers must validate that each Record ID appears at most
//! once in the batch.
//!
//! Every counter add also marks the leaf's Maintenance Hint, so a leaf that
//! concurrent writers jointly make actionable is never left unhinted.
//!
//! Conflicts are established only where the outcome depends on the value read:
//! Record, Location, and Leaf Entry existence, a target leaf's structural
//! `Header` (so a concurrent topology transition aborts the write), and a
//! Synopsis this batch expands. Leaf counts and cache epochs change through
//! commutative adds, so concurrent membership changes to one leaf never
//! conflict with each other. Invariant mismatches fail with
//! [`ErrorKind::Corruption`]; callers must roll back on any error.

use std::collections::{BTreeMap, btree_map::Entry};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, Value};
use crate::storage::backend::WriteTxn;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::topology;
use crate::storage::values::{
    IndexManifest, LeafCounter, LeafCounterDelta, PartitionHeader, PartitionState,
    PartitionSynopsis, PersistentValue, RecordLocation, ValueCodec, expect_location,
    expect_synopsis,
};
use crate::storage::{MutationBuilder, WriteLogicalTxn};

/// Pre-encoded canonical bytes for one validated foreground record write,
/// reusable across retry attempts without cloning vectors, payloads, or leaf
/// entries or re-encoding them.
pub struct PreparedWrite<'a> {
    pub id: &'a Bytes,
    pub encoded_record: &'a Bytes,
    pub encoded_payload: Option<&'a Bytes>,
    pub encoded_entry: &'a Bytes,
    pub synopsis_fields: &'a [Value],
}

/// Per-leaf counter and Synopsis write state for one mutation batch.
///
/// The first access to one leaf reads its snapshot view (structure plus
/// counter) once; later items accumulate one [`LeafCounterDelta`] and one
/// Synopsis expansion per leaf, which [`flush_actionable`](Self::flush_actionable)
/// queues as one commutative counter add and at most one Synopsis put. A
/// target leaf's structural `Header` is protected on first access; a source
/// leaf's is not, because its exact Record Location and Leaf Entry are
/// protected instead.
#[derive(Default)]
pub struct LeafAccumulator {
    leaves: BTreeMap<(TreeKey, PartitionKey), LeafUpdate>,
    synopses: BTreeMap<(TreeKey, PartitionKey), SynopsisExpansion>,
}

/// One leaf's snapshot view and the batch's accumulated counter change.
struct LeafUpdate {
    snapshot: PartitionHeader,
    delta: LeafCounterDelta,
}

impl LeafUpdate {
    /// The leaf view after this batch, as observed from the snapshot; a
    /// count driven negative is [`ErrorKind::Corruption`].
    fn current(&self) -> Result<PartitionHeader> {
        let counter = LeafCounter::new(
            u64::from(self.snapshot.entry_count()),
            self.snapshot.cache_epoch(),
        )
        .apply(self.delta)?;
        self.snapshot.leaf_header()?.with_counter(counter)
    }
}

/// One leaf's accumulated Synopsis state: the current expansion and whether
/// it differs from the stored Synopsis.
struct SynopsisExpansion {
    synopsis: PartitionSynopsis,
    changed: bool,
}

impl LeafAccumulator {
    /// Creates an empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns one leaf's accumulated state, reading its snapshot view on
    /// first access and protecting its structural `Header` when
    /// `fence_structure`. A missing leaf or a non-leaf partition is
    /// [`ErrorKind::Corruption`].
    async fn leaf<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        index: LogicalIndexId,
        location: &RecordLocation,
        fence_structure: bool,
    ) -> Result<&mut LeafUpdate> {
        let key = (location.tree_key().clone(), location.leaf());
        if !self.leaves.contains_key(&key) {
            let snapshot =
                topology::read_header_opt(txn, index, location.tree_key(), location.leaf())
                    .await?
                    .ok_or_else(corrupt)?;
            if snapshot.level() != 1 {
                return Err(corrupt());
            }
            self.leaves.insert(
                key.clone(),
                LeafUpdate {
                    snapshot,
                    delta: LeafCounterDelta::default(),
                },
            );
        }
        if fence_structure {
            txn.protect(&[header_key(index, location)])?;
        }
        self.leaves.get_mut(&key).ok_or_else(corrupt)
    }

    /// Records one entry added to a write-accepting target leaf.
    async fn add_entry<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        index: LogicalIndexId,
        target: &RecordLocation,
    ) -> Result<()> {
        let update = self.leaf(txn, index, target, true).await?;
        expect_write_target(update.snapshot)?;
        update.delta.merge(LeafCounterDelta::membership(1, 0, 0))
    }

    /// Records one entry replaced in place in a write-accepting target leaf.
    async fn touch_entry<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        index: LogicalIndexId,
        target: &RecordLocation,
    ) -> Result<()> {
        let update = self.leaf(txn, index, target, true).await?;
        expect_write_target(update.snapshot)?;
        update.delta.merge(LeafCounterDelta::membership(0, 0, 1))
    }

    /// Records one entry removed from `source` on delete or cross-leaf
    /// move-out. The source follows the exact stored Record Location, so any
    /// state is legal; the removal must leave the snapshot count
    /// non-negative.
    async fn remove_entry<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        index: LogicalIndexId,
        source: &RecordLocation,
    ) -> Result<()> {
        let update = self.leaf(txn, index, source, false).await?;
        update.delta.merge(LeafCounterDelta::membership(0, 1, 0))?;
        update.current().map(drop)
    }

    /// Expands one leaf's Synopsis with one exact Leaf projection.
    ///
    /// The stored Synopsis was fully validated at decode, so a projection
    /// mismatch here is caller input; a missing Synopsis is corruption. The
    /// Synopsis is read at the snapshot and protected only once this batch
    /// changes it: synopses only grow outside topology transitions, so a
    /// projection the snapshot already covers stays covered.
    async fn expand_synopsis<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        manifest: &IndexManifest,
        target: &RecordLocation,
        projection: &[Value],
    ) -> Result<()> {
        if !manifest.has_synopsis() {
            return Ok(());
        }
        let index = manifest.logical_index_id();
        let key = (target.tree_key().clone(), target.leaf());
        let expansion = match self.synopses.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let stored = expect_synopsis(txn.get(synopsis_key(index, target)).await?)?
                    .ok_or_else(corrupt)?;
                entry.insert(SynopsisExpansion {
                    synopsis: stored,
                    changed: false,
                })
            }
        };
        if expansion.synopsis.expand_validated(manifest, projection) && !expansion.changed {
            expansion.changed = true;
            txn.protect(&[synopsis_key(index, target)])?;
        }
        Ok(())
    }

    /// Queues every accumulated counter add (marking its leaf's Maintenance
    /// Hint when it changes the count) and each changed Synopsis, returning the
    /// `(TreeKey, PartitionKey)` pairs to offer to demand-driven maintenance.
    ///
    /// Offers are a best-effort fast path judged from the snapshot view plus
    /// this batch's own delta; the hint covers changes no writer observed. A
    /// leaf is offered when it crossed the actionable boundary
    /// (`false -> true`) or when an already-oversized `Ready` leaf grows
    /// across a multiple of its configured split threshold
    /// (`entry_count > max && entry_count / max > initial.entry_count / max`).
    pub fn flush_actionable<T>(
        self,
        txn: &WriteLogicalTxn<'_, T>,
        deferred: &mut MutationBuilder<'_>,
    ) -> Result<Vec<(TreeKey, PartitionKey)>> {
        let manifest = txn.require_manifest()?;
        let index = manifest.logical_index_id();
        let config = manifest.config();
        let mut actionable = Vec::new();
        for ((tree_key, partition), update) in self.leaves {
            if update.delta.is_empty() {
                continue;
            }
            topology::stage_marked_leaf_delta(deferred, index, &tree_key, partition, update.delta)?;
            let before = update.snapshot;
            let after = update.current()?;
            if after.state() != PartitionState::Ready
                || !maintenance_hints::is_actionable(config, partition, after)
            {
                continue;
            }
            let max = config.max_partition_entries(after.level());
            let crossed = !maintenance_hints::is_actionable(config, partition, before);
            let periodic_nudge = after.entry_count() > max
                && max > 0
                && after.entry_count() / max > before.entry_count() / max;
            if crossed || periodic_nudge {
                actionable.push((tree_key, partition));
            }
        }
        for ((tree_key, partition), expansion) in self.synopses {
            if expansion.changed {
                deferred.put(
                    LogicalKey::Synopsis {
                        index,
                        tree_key,
                        partition,
                    },
                    PersistentValue::PartitionSynopsis(expansion.synopsis),
                )?;
            }
        }
        Ok(actionable)
    }
}

/// The two sinks one membership operation writes into: the caller's deferred
/// record-group builder and the per-leaf Header/Synopsis accumulator. They
/// travel together because every membership write joins the batch's single
/// backend write call — the record groups queued directly, the accumulated
/// leaf writes at the accumulator's flush.
pub struct WriteSinks<'a, 'manifest> {
    /// The shared builder record-group writes queue into.
    pub deferred: &'a mut MutationBuilder<'manifest>,
    /// The per-leaf Header and Synopsis write state.
    pub leaves: &'a mut LeafAccumulator,
}

/// Inserts one pre-encoded record into `target`, queueing raw validated wire
/// bytes without cloning or re-encoding vectors, payloads, or leaf entries.
///
/// The update-protected Record existence check runs first, so an existing
/// Record ID fails with [`ErrorKind::RecordAlreadyExists`] before any other
/// write and corrupt existing bytes fail closed with [`ErrorKind::Corruption`].
/// Orphan Location, Payload, or Leaf Entry keys are audited offline by
/// `Index::verify` rather than read on hot inserts (ADR 0019). The target leaf
/// Header must exist at level 1 in a write-accepting state (`Ready` or
/// `ReceivingSplit`) and the target Synopsis must exist when synopsis-tracked
/// fields are declared; a missing or non-write-accepting Header and a missing
/// Synopsis are [`ErrorKind::Corruption`]. The Header's exact count and cache
/// epoch increase by one, and the Synopsis expands with the entry's exact
/// projection.
pub async fn insert_prepared_record<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    writes: &mut WriteSinks<'_, '_>,
    prepared: PreparedWrite<'_>,
    target: &RecordLocation,
) -> Result<()> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let id = prepared.id;

    // The update-protected existence check aborts the commit when a concurrent
    // transaction creates the same Record ID, keeping insert-if-absent exact
    // while validating any existing bytes fail-closed without allocating.
    if txn
        .exists_validated_for_update(record_key(index, id))
        .await?
    {
        return Err(Error::new(ErrorKind::RecordAlreadyExists));
    }
    writes
        .deferred
        .put_raw_validated(record_key(index, id), prepared.encoded_record.clone())?;
    writes.deferred.put(
        location_key(index, id),
        PersistentValue::RecordLocation(target.clone()),
    )?;
    if let Some(encoded_payload) = prepared.encoded_payload {
        writes
            .deferred
            .put_raw_validated(payload_key(index, id), encoded_payload.clone())?;
    }
    writes.leaves.add_entry(txn, index, target).await?;
    writes
        .leaves
        .expand_synopsis(txn, manifest, target, prepared.synopsis_fields)
        .await?;
    writes
        .deferred
        .put_raw_validated(entry_key(index, target, id), prepared.encoded_entry.clone())?;
    Ok(())
}

/// Replaces one existing pre-encoded record inside a foreground batch.
///
/// The caller must have update-protected and validated this Record/Location
/// pair in the same transaction, with its location equal to `expected`. No
/// intervening write may change that pair.
pub async fn replace_prepared_record<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    writes: &mut WriteSinks<'_, '_>,
    prepared: PreparedWrite<'_>,
    expected: &RecordLocation,
    target: &RecordLocation,
) -> Result<()> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let id = prepared.id;

    writes
        .deferred
        .put_raw_validated(record_key(index, id), prepared.encoded_record.clone())?;
    if target != expected {
        writes.deferred.put(
            location_key(index, id),
            PersistentValue::RecordLocation(target.clone()),
        )?;
    }
    let payload_key = payload_key(index, id);
    match prepared.encoded_payload {
        Some(encoded_payload) => writes
            .deferred
            .put_raw_validated(payload_key, encoded_payload.clone())?,
        None => writes.deferred.delete(payload_key)?,
    }

    let target_entry_key = entry_key(index, target, id);
    if expected == target {
        // The replaced entry must exist; the update-protected zero-alloc check
        // also establishes the conflict on it.
        if !txn
            .exists_validated_for_update(target_entry_key.clone())
            .await?
        {
            return Err(Error::new(ErrorKind::Corruption));
        }
        writes
            .deferred
            .put_raw_validated(target_entry_key, prepared.encoded_entry.clone())?;
    } else {
        let source_entry_key = entry_key(index, expected, id);
        if !txn
            .exists_validated_for_update(source_entry_key.clone())
            .await?
        {
            return Err(Error::new(ErrorKind::Corruption));
        }
        writes.deferred.delete(source_entry_key)?;
        writes
            .deferred
            .put_raw_validated(target_entry_key, prepared.encoded_entry.clone())?;

        // The source follows the exact stored location, so any state is legal
        // for it; only the target must be a write-accepting leaf.
        writes.leaves.remove_entry(txn, index, expected).await?;
    }

    if expected == target {
        writes.leaves.touch_entry(txn, index, target).await?;
    } else {
        writes.leaves.add_entry(txn, index, target).await?;
    }
    writes
        .leaves
        .expand_synopsis(txn, manifest, target, prepared.synopsis_fields)
        .await?;
    Ok(())
}

/// Deletes one record inside a foreground mutation batch, returning its
/// deleted [`RecordLocation`] or `None` when the record did not exist.
///
/// When `prefetched_location` is `Some(location)`, the caller must have
/// already update-protected and validated both `Record(id)` and `Location(id)`
/// in this transaction so the full `VectorRecord` payload is not decoded twice.
pub async fn delete_record_in_batch<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    writes: &mut WriteSinks<'_, '_>,
    id: &Bytes,
    prefetched_location: Option<RecordLocation>,
) -> Result<Option<RecordLocation>> {
    let index = txn.require_manifest()?.logical_index_id();

    let record_key = record_key(index, id);
    let location_key = location_key(index, id);
    let location = match prefetched_location {
        Some(location) => location,
        None => {
            if !txn.exists_validated_for_update(record_key.clone()).await? {
                return Ok(None);
            }
            expect_location(txn.get_for_update(location_key.clone()).await?)?
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?
        }
    };
    let entry_key = entry_key(index, &location, id);
    if !txn.exists_validated_for_update(entry_key.clone()).await? {
        return Err(Error::new(ErrorKind::Corruption));
    }

    writes.deferred.delete(record_key)?;
    writes.deferred.delete(location_key)?;
    writes.deferred.delete(entry_key)?;
    writes.deferred.delete(payload_key(index, id))?;
    writes.leaves.remove_entry(txn, index, &location).await?;
    Ok(Some(location))
}

/// Validates one raw Record/Location pair without allocating `VectorRecord`,
/// failing closed on malformed bytes or a half-present pair.
pub(crate) fn classify_raw_location_pair(
    codec: ValueCodec<'_>,
    raw_record: Option<Bytes>,
    raw_location: Option<Bytes>,
) -> Result<Option<RecordLocation>> {
    match (raw_record, raw_location) {
        (None, None) => Ok(None),
        (Some(record_bytes), Some(location_bytes)) => {
            codec.validate_vector_record(&record_bytes)?;
            let location = codec.decode_record_location(location_bytes)?;
            Ok(Some(location))
        }
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// The chunk bound for batched membership warming reads. One chunk matches
/// the production adapters' internal point-read batch, so a logical batch
/// never re-chunks below the adapter, and stays well under every backend's
/// batch limit regardless of the caller's batch size.
pub(crate) const MEMBERSHIP_READ_CHUNK: usize = 1_024;

/// Warms the read cache for `keys` in bounded snapshot batches without
/// protecting them; the checked validation and apply path protects exactly
/// the keys its outcome depends on, served from the cache. Advisory only: any
/// error leaves remaining keys unwarmed so that path reproduces the error with
/// exact input-position attribution.
pub(crate) async fn warm_keys<T: WriteTxn>(txn: &mut WriteLogicalTxn<'_, T>, keys: &[LogicalKey]) {
    for chunk in keys.chunks(MEMBERSHIP_READ_CHUNK) {
        if txn.batch_get_raw_plain(chunk.to_vec()).await.is_err() {
            return;
        }
    }
}

/// Validates that a decoded Header names a write-accepting leaf.
fn expect_write_target(header: PartitionHeader) -> Result<PartitionHeader> {
    if header.level() == 1 && header.state().accepts_writes() {
        Ok(header)
    } else {
        Err(Error::new(ErrorKind::Corruption))
    }
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

fn record_key(index: LogicalIndexId, id: &Bytes) -> LogicalKey {
    LogicalKey::Record {
        index,
        id: id.clone(),
    }
}

fn location_key(index: LogicalIndexId, id: &Bytes) -> LogicalKey {
    LogicalKey::Location {
        index,
        id: id.clone(),
    }
}

fn payload_key(index: LogicalIndexId, id: &Bytes) -> LogicalKey {
    LogicalKey::Payload {
        index,
        id: id.clone(),
    }
}

fn header_key(index: LogicalIndexId, location: &RecordLocation) -> LogicalKey {
    LogicalKey::Header {
        index,
        tree_key: location.tree_key().clone(),
        partition: location.leaf(),
    }
}

fn synopsis_key(index: LogicalIndexId, location: &RecordLocation) -> LogicalKey {
    LogicalKey::Synopsis {
        index,
        tree_key: location.tree_key().clone(),
        partition: location.leaf(),
    }
}

fn entry_key(index: LogicalIndexId, location: &RecordLocation, id: &Bytes) -> LogicalKey {
    LogicalKey::LeafEntry {
        index,
        tree_key: location.tree_key().clone(),
        partition: location.leaf(),
        id: id.clone(),
    }
}

#[cfg(test)]
mod tests {
    use crate::api::{IndexConfig, Metric};
    use crate::storage::backend::{AdmissionBudget, HardLimits};
    use crate::storage::test_support::{FailingTxn, empty_tree_key, id, pk};
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, LeafCounterDelta, PartitionHeader, PartitionTransition,
    };

    use super::{LeafAccumulator, LeafUpdate, WriteLogicalTxn};

    #[test]
    fn flush_actionable_returns_boundary_crossings_and_periodic_oversize_nudges() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(2, 4)
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [1; 32]).unwrap();
        let txn = WriteLogicalTxn::for_index(
            FailingTxn,
            &manifest,
            HardLimits {
                max_key_bytes: 1_024,
                max_value_bytes: 4_096,
            },
            AdmissionBudget {
                max_mutations: 64,
                max_mutation_bytes: 16_384,
                mutation_key_overhead_bytes: 0,
            },
        );
        let tk = empty_tree_key();
        let mut leaves = LeafAccumulator::new();
        // (partition, parent hint, transition, snapshot count, added, removed, touched)
        let cases = [
            // Root staying healthy (3 -> 4): not actionable.
            (pk(1), None, PartitionTransition::Ready, 3, 1, 0, 0),
            // Leaf crossing max (4 -> 5): crossed false -> true => actionable.
            (pk(2), Some(pk(1)), PartitionTransition::Ready, 4, 1, 0, 0),
            // Already-oversized leaf (5 -> 6, 6 % 4 != 0): not re-offered.
            (pk(3), Some(pk(1)), PartitionTransition::Ready, 5, 1, 0, 0),
            // Already-oversized leaf hitting 2 * max (7 -> 8): periodic nudge.
            (pk(4), Some(pk(1)), PartitionTransition::Ready, 7, 1, 0, 0),
            // Non-root leaf crossing below min (2 -> 1): crossed false -> true => actionable.
            (pk(5), Some(pk(1)), PartitionTransition::Ready, 2, 0, 1, 0),
            // ReceivingSplit target (4 -> 8): not Ready => not actionable.
            (
                pk(7),
                Some(pk(1)),
                PartitionTransition::ReceivingSplit { source: pk(6) },
                4,
                4,
                0,
                0,
            ),
            // Multi-item batch jumping across 2 * max (6 -> 9): periodic nudge.
            (pk(8), Some(pk(1)), PartitionTransition::Ready, 6, 3, 0, 0),
            // Delete batch shrinking an oversized leaf onto 2 * max (9 -> 8): not nudged.
            (pk(9), Some(pk(1)), PartitionTransition::Ready, 9, 0, 1, 0),
            // Same-leaf upsert at 2 * max (8 -> 8): not nudged.
            (pk(10), Some(pk(1)), PartitionTransition::Ready, 8, 0, 0, 1),
        ];
        for (partition, parent_hint, transition, before, added, removed, touched) in cases {
            leaves.leaves.insert(
                (tk.clone(), partition),
                LeafUpdate {
                    snapshot: PartitionHeader::new(1, before, 1, parent_hint, transition).unwrap(),
                    delta: LeafCounterDelta::membership(added, removed, touched),
                },
            );
        }

        let mut deferred = txn.mutations();
        let actionable = leaves.flush_actionable(&txn, &mut deferred).unwrap();
        assert_eq!(
            actionable,
            vec![
                (tk.clone(), pk(2)),
                (tk.clone(), pk(4)),
                (tk.clone(), pk(5)),
                (tk, pk(8)),
            ]
        );
    }
}
