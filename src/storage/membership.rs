//! Atomic Foreground Mutations of exact record membership (ADR 0001).
//!
//! Each mutation updates the Vector Record, Record Location, Opaque Payload,
//! Leaf Entry, and leaf `LeafCounter` in one transaction. Routing and retries
//! belong to maintenance; these operations use the supplied target locations.
//!
//! Record-group writes are queued in a [`MutationBuilder`]. Leaf counter
//! changes accumulate per leaf so a batch reads and writes each leaf's
//! metadata once. Callers must validate that each Record ID appears at most
//! once in the batch.
//!
//! Every counter add also marks the leaf's Maintenance Hint, so a leaf that
//! concurrent writers jointly make actionable is never left unhinted.
//!
//! The Record Location is each record's sole conflict anchor (ADR 0032). Every
//! operation reads `Location(id)` update-protected and writes or deletes it,
//! and every maintenance transaction that moves a record protects and rewrites
//! it, so any two transactions that change one record conflict on that key.
//! The protected location therefore names the record's current Leaf Entry:
//! the Vector Record, Opaque Payload, and source Leaf Entry are overwritten or
//! deleted without being read, and a source leaf's `Header` and `LeafCounter`
//! are not read either. The only other protected key is a target leaf's
//! structural `Header`, so a concurrent topology transition aborts the write.
//! Leaf counts and cache epochs change through commutative adds, so concurrent
//! membership changes to one leaf never conflict with each other. Malformed
//! bytes and invariant mismatches the operation reads fail with
//! [`ErrorKind::Corruption`]; cross-projection mismatches it does not read are
//! audited offline by `Index::verify` (ADR 0019). Callers must roll back on
//! any error.

use std::collections::BTreeMap;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::storage::backend::WriteTxn;
use crate::storage::keys;
use crate::storage::maintenance_hints;
use crate::storage::topology;
use crate::storage::values::{
    IndexManifest, LeafCounterDelta, PartitionHeader, PartitionState, RecordLocation,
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
}

/// Partitions whose `LeafCounter` changed in one foreground mutation batch.
#[derive(Debug, Default, Eq, PartialEq)]
pub struct FlushedLeaves {
    /// Target leaves that crossed an actionable boundary or periodic oversize
    /// multiple, ready for immediate Fixup admission.
    pub actionable: Vec<(TreeId, PartitionKey)>,
    /// Marked leaves whose `MaintenanceHint` was staged without crossing an
    /// observed actionable boundary (healthy targets and unread delete/move-out
    /// sources), queued for delayed local hint confirmation.
    pub marked: Vec<(TreeId, PartitionKey)>,
}

/// Per-leaf counter write state for one mutation batch.
///
/// Items accumulate one [`LeafCounterDelta`] per leaf, which
/// [`flush_actionable`](Self::flush_actionable) queues as one commutative
/// counter add. A target leaf's snapshot view (structure plus counter) is read
/// once on first access and its structural `Header` protected; a source leaf
/// is never read, because the protected Record Location already proves the
/// removed entry is there.
#[derive(Default)]
pub struct LeafAccumulator {
    leaves: BTreeMap<(TreeId, PartitionKey), LeafUpdate>,
}

/// One leaf's snapshot view, read only when it is a write target, and the
/// batch's accumulated counter change.
#[derive(Default)]
struct LeafUpdate {
    snapshot: Option<PartitionHeader>,
    delta: LeafCounterDelta,
}

impl LeafAccumulator {
    /// Creates an empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the initial snapshot header of a leaf newly staged in the same
    /// [`MutationBuilder`] (e.g. lazy tree creation) so `target()` does not
    /// re-read the uncommitted header before `apply_final`.
    pub(crate) fn note_created_leaf(
        &mut self,
        tree_id: TreeId,
        leaf: PartitionKey,
        header: PartitionHeader,
    ) {
        self.leaves.entry((tree_id, leaf)).or_default().snapshot = Some(header);
    }

    /// Returns whether this accumulator already holds a snapshot header for
    /// `(tree_id, leaf)`.
    pub(crate) fn has_snapshot(&self, tree_id: TreeId, leaf: PartitionKey) -> bool {
        self.leaves
            .get(&(tree_id, leaf))
            .is_some_and(|update| update.snapshot.is_some())
    }

    /// Returns one write target's accumulated state, reading its snapshot view
    /// on first target access and protecting its structural `Header`. A
    /// missing, non-leaf, or non-write-accepting target is
    /// [`ErrorKind::Corruption`].
    ///
    /// This is the sole write-route check: every transition that stops a leaf
    /// accepting writes or retires it rewrites or clears this `Header`, so the
    /// protected `Header` keeps the routed target legal through commit,
    /// including a `ReceivingSplit` target's inline source reference.
    async fn target<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        index: LogicalIndexId,
        target: RecordLocation,
    ) -> Result<&mut LeafUpdate> {
        let update = self
            .leaves
            .entry((target.tree_id(), target.leaf()))
            .or_default();
        if update.snapshot.is_none() {
            let snapshot = topology::read_header_opt(txn, index, target.tree_id(), target.leaf())
                .await?
                .ok_or_else(Error::corruption)?;
            if snapshot.level() != 1 || !snapshot.state().accepts_writes() {
                return Err(Error::corruption());
            }
            txn.protect(vec![
                keys::header_key(index, target.tree_id(), target.leaf()).into(),
            ])?;
            update.snapshot = Some(snapshot);
        }
        Ok(update)
    }

    /// Records one entry added to a write-accepting target leaf.
    async fn add_entry<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        index: LogicalIndexId,
        target: RecordLocation,
    ) -> Result<()> {
        let update = self.target(txn, index, target).await?;
        update.delta.merge(LeafCounterDelta::membership(1, 0, 0))
    }

    /// Records one entry replaced in place in a write-accepting target leaf.
    async fn touch_entry<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        index: LogicalIndexId,
        target: RecordLocation,
    ) -> Result<()> {
        let update = self.target(txn, index, target).await?;
        update.delta.merge(LeafCounterDelta::membership(0, 0, 1))
    }

    /// Records one entry removed from `source` on delete or cross-leaf
    /// move-out. The source follows the protected Record Location, so any
    /// state is legal and nothing is read.
    fn remove_entry(&mut self, source: RecordLocation) -> Result<()> {
        self.leaves
            .entry((source.tree_id(), source.leaf()))
            .or_default()
            .delta
            .merge(LeafCounterDelta::membership(0, 1, 0))
    }

    /// Queues every accumulated counter add (marking its leaf's Maintenance
    /// Hint when it changes the count), returning both immediately actionable
    /// target leaves and marked leaves awaiting delayed local confirmation.
    ///
    /// Offers are a best-effort fast path judged from a target's snapshot view
    /// plus this batch's own delta; the hint covers changes no writer observed,
    /// including every source-only leaf, which this batch did not read. A
    /// leaf is offered when it crossed the actionable boundary
    /// (`false -> true`) or when an already-oversized `Ready` leaf grows
    /// across a multiple of its configured split threshold
    /// (`entry_count > max && entry_count / max > initial.entry_count / max`).
    /// Leaves whose count changed without triggering an immediate offer are
    /// returned in [`FlushedLeaves::marked`] so this Runtime confirms only the
    /// leaves it touched instead of scanning the full hint ring. A target count
    /// driven negative is [`ErrorKind::Corruption`].
    pub fn flush_actionable<T>(
        self,
        txn: &WriteLogicalTxn<'_, T>,
        deferred: &mut MutationBuilder<'_>,
    ) -> Result<FlushedLeaves> {
        let manifest = txn.require_manifest()?;
        let index = manifest.logical_index_id();
        let config = manifest.config();
        let mut flushed = FlushedLeaves::default();
        for ((tree_id, partition), update) in self.leaves {
            if update.delta.is_empty() {
                continue;
            }
            topology::stage_marked_leaf_delta(deferred, index, tree_id, partition, update.delta)?;
            let offer = if let Some(before) = update.snapshot {
                let after = before.with_leaf_delta(update.delta)?;
                let max = config.max_partition_entries(after.level());
                let periodic_nudge = after.state() == PartitionState::Ready
                    && after.entry_count() > max
                    && max > 0
                    && after.entry_count() / max > before.entry_count() / max;
                periodic_nudge || maintenance_hints::crossed_actionable(config, before, after)
            } else {
                false
            };
            if offer {
                flushed.actionable.push((tree_id, partition));
            } else if update.delta.changes_count() {
                flushed.marked.push((tree_id, partition));
            }
        }
        Ok(flushed)
    }
}

/// The two sinks one membership operation writes into: the caller's deferred
/// record-group builder and the per-leaf `LeafCounter` accumulator. They
/// travel together because every membership write joins the batch's single
/// backend write call — the record groups queued directly, the accumulated
/// leaf writes at the accumulator's flush.
pub struct WriteSinks<'a, 'manifest> {
    /// The shared builder record-group writes queue into.
    pub deferred: &'a mut MutationBuilder<'manifest>,
    /// The per-leaf `LeafCounter` write state.
    pub leaves: &'a mut LeafAccumulator,
}

/// Reads the update-protected Record Location of `id` (served from the
/// transaction cache when prefetched): the record's existence and its current
/// leaf. Malformed bytes are [`ErrorKind::Corruption`].
async fn location_for_update<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    id: &Bytes,
) -> Result<Option<RecordLocation>> {
    let key = keys::location_key(manifest.logical_index_id(), id)?;
    txn.get_raw_for_update(key)
        .await?
        .map(|bytes| RecordLocation::decode(manifest, &bytes))
        .transpose()
}

/// Inserts one pre-encoded record into `target`, queueing raw validated wire
/// bytes without cloning or re-encoding vectors, payloads, or leaf entries.
///
/// The update-protected Record Location check runs first, so an existing
/// Record ID fails with [`ErrorKind::RecordAlreadyExists`] before any other
/// write. The target leaf Header must exist at level 1 in a write-accepting
/// state (`Ready` or `ReceivingSplit`); a missing or non-write-accepting
/// Header is [`ErrorKind::Corruption`]. The leaf's `LeafCounter` count and
/// cache epoch increase by one through a commutative add.
pub async fn insert_prepared_record<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    writes: &mut WriteSinks<'_, '_>,
    prepared: PreparedWrite<'_>,
    target: RecordLocation,
) -> Result<()> {
    let manifest = txn.require_manifest()?;
    if location_for_update(txn, manifest, prepared.id)
        .await?
        .is_some()
    {
        return Err(Error::new(ErrorKind::RecordAlreadyExists));
    }
    stage_record_write(
        txn,
        writes,
        manifest.logical_index_id(),
        prepared,
        None,
        target,
    )
    .await
}

/// Inserts or replaces one pre-encoded record, returning whether a record was
/// replaced.
///
/// An absent Record ID inserts exactly like [`insert_prepared_record`]. An
/// existing one is overwritten blind at its update-protected Record Location:
/// the Vector Record, Opaque Payload (deleted when `None`), Record Location,
/// and Leaf Entry are rewritten, and a move to another leaf or tree deletes
/// the source Leaf Entry and moves one count from the source `LeafCounter` to
/// the target's.
pub async fn upsert_prepared_record<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    writes: &mut WriteSinks<'_, '_>,
    prepared: PreparedWrite<'_>,
    target: RecordLocation,
) -> Result<bool> {
    let manifest = txn.require_manifest()?;
    let source = location_for_update(txn, manifest, prepared.id).await?;
    stage_record_write(
        txn,
        writes,
        manifest.logical_index_id(),
        prepared,
        source,
        target,
    )
    .await?;
    Ok(source.is_some())
}

/// Stages one record write into `target`, replacing the existing record at
/// `source` when present. The caller protected the Record Location that
/// `source` was read from.
async fn stage_record_write<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    writes: &mut WriteSinks<'_, '_>,
    index: LogicalIndexId,
    prepared: PreparedWrite<'_>,
    source: Option<RecordLocation>,
    target: RecordLocation,
) -> Result<()> {
    let id = prepared.id;
    writes.deferred.put_bytes(
        keys::record_key(index, id)?,
        prepared.encoded_record.clone(),
    )?;
    // Written even when unchanged: the Record Location is the record's
    // conflict anchor (see the module docs).
    writes
        .deferred
        .put_bytes(keys::location_key(index, id)?, target.encode())?;
    let payload_key = keys::payload_key(index, id)?;
    match (prepared.encoded_payload, source) {
        (Some(encoded_payload), _) => writes
            .deferred
            .put_bytes(payload_key, encoded_payload.clone())?,
        (None, Some(_)) => writes.deferred.delete_bytes(payload_key)?,
        (None, None) => {}
    }
    match source {
        Some(source) if source == target => writes.leaves.touch_entry(txn, index, target).await?,
        Some(source) => {
            writes.deferred.delete_bytes(keys::leaf_entry_key(
                index,
                source.tree_id(),
                source.leaf(),
                id,
            )?)?;
            writes.leaves.remove_entry(source)?;
            writes.leaves.add_entry(txn, index, target).await?;
        }
        None => writes.leaves.add_entry(txn, index, target).await?,
    }
    writes.deferred.put_bytes(
        keys::leaf_entry_key(index, target.tree_id(), target.leaf(), id)?,
        prepared.encoded_entry.clone(),
    )
}

/// Deletes one record inside a foreground mutation batch, returning its
/// deleted [`RecordLocation`] or `None` when the record did not exist.
///
/// Reads only the update-protected Record Location; the Vector Record,
/// Opaque Payload, and Leaf Entry it names are deleted blind and one count is
/// removed from that leaf's `LeafCounter`.
pub async fn delete_record<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    writes: &mut WriteSinks<'_, '_>,
    id: &Bytes,
) -> Result<Option<RecordLocation>> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let Some(location) = location_for_update(txn, manifest, id).await? else {
        return Ok(None);
    };
    writes.deferred.delete_bytes(keys::record_key(index, id)?)?;
    writes
        .deferred
        .delete_bytes(keys::location_key(index, id)?)?;
    writes.deferred.delete_bytes(keys::leaf_entry_key(
        index,
        location.tree_id(),
        location.leaf(),
        id,
    )?)?;
    writes
        .deferred
        .delete_bytes(keys::payload_key(index, id)?)?;
    writes.leaves.remove_entry(location)?;
    Ok(Some(location))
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
pub(crate) async fn warm_keys<T: WriteTxn>(txn: &mut WriteLogicalTxn<'_, T>, keys: &[Bytes]) {
    for chunk in keys.chunks(MEMBERSHIP_READ_CHUNK) {
        if txn.batch_get_raw(chunk.to_vec()).await.is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::api::{IndexConfig, Metric, TreeId};
    use crate::storage::backend::{AdmissionBudget, HardLimits};
    use crate::storage::test_support::{FailingTxn, id, pk};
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
            FailingTxn::<crate::storage::backend::NoBulkRun>::new(),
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
        let tid = TreeId::INITIAL;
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
                (tid, partition),
                LeafUpdate {
                    snapshot: Some(
                        PartitionHeader::new(1, before, 1, parent_hint, transition).unwrap(),
                    ),
                    delta: LeafCounterDelta::membership(added, removed, touched),
                },
            );
        }
        // A source-only leaf (delete or move-out) is never read, so it is
        // never offered; its hint mark covers it.
        leaves.leaves.insert(
            (tid, pk(11)),
            LeafUpdate {
                snapshot: None,
                delta: LeafCounterDelta::membership(0, 1, 0),
            },
        );

        let mut deferred = txn.mutations();
        let flushed = leaves.flush_actionable(&txn, &mut deferred).unwrap();
        assert_eq!(
            flushed.actionable,
            vec![(tid, pk(2)), (tid, pk(4)), (tid, pk(5)), (tid, pk(8))]
        );
        // Healthy targets, non-nudged oversized/ReceivingSplit/shrink targets,
        // and unread delete sources with non-zero count deltas queue for local
        // confirmation; same-leaf in-place upsert (pk(10)) writes no hint and
        // queues nothing.
        assert_eq!(
            flushed.marked,
            vec![
                (tid, pk(1)),
                (tid, pk(3)),
                (tid, pk(7)),
                (tid, pk(9)),
                (tid, pk(11)),
            ]
        );
    }
}
