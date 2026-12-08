//! Atomic Foreground Mutations of exact record membership (ADR 0001).
//!
//! Each mutation updates the Vector Record, Record Location, Opaque Payload,
//! Leaf Entry, exact Header count, cache epoch, and Synopsis in one transaction.
//! Routing and retries belong to maintenance; these operations use the supplied
//! expected and target locations.
//!
//! Record-group writes are queued in a [`MutationBuilder`]. Header and Synopsis
//! changes accumulate per leaf so a batch reads and writes each authority once.
//! Callers must validate that each Record ID appears at most once in the batch.
//!
//! Authoritative reads are update-protected. Invariant mismatches fail with
//! [`ErrorKind::Corruption`]; callers must roll back on any error.

use std::collections::{BTreeMap, btree_map::Entry};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, Value};
use crate::storage::backend::WriteTxn;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::values::{
    DrainHeader, IndexManifest, LeafEntry, OpaquePayload, PartitionHeader, PartitionState,
    PartitionSynopsis, PersistentValue, RecordLocation, ValueCodec, VectorRecord,
    expect_drain_header, expect_header, expect_location, expect_synopsis,
};
use crate::storage::{MutationBuilder, WriteLogicalTxn};

/// The outcome of an idempotent delete.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DeleteOutcome {
    /// The record existed and its whole membership group was deleted; carries
    /// the exact location it was deleted from, so the caller may offer the
    /// shrunken leaf to demand-driven maintenance.
    Deleted {
        /// The deleted record's authoritative Record Location.
        location: RecordLocation,
    },
    /// No Vector Record with the Record ID exists; nothing was touched.
    NotFound,
}

/// Pre-encoded canonical bytes for one validated foreground record write,
/// reusable across retry attempts without cloning vectors, payloads, or leaf
/// entries or re-encoding them.
pub(crate) struct PreparedWrite<'a> {
    pub(crate) id: &'a Bytes,
    pub(crate) encoded_record: &'a Bytes,
    pub(crate) encoded_payload: Option<&'a Bytes>,
    pub(crate) encoded_entry: &'a Bytes,
    pub(crate) synopsis_fields: &'a [Value],
}

/// Per-leaf Header and Synopsis write state for one mutation batch.
///
/// The membership operations adjust exact Header counts and expand Synopses
/// against this accumulator instead of writing each adjustment straight to
/// the transaction: a leaf touched by N items is read once, adjusted once per
/// item in input order with the same checked arithmetic, and written back
/// once at [`flush_actionable`](Self::flush_actionable), so a batch's Header
/// and Synopsis writes collapse from two puts per item to one per touched
/// leaf. The first access
/// to one leaf reads its Header or Synopsis update-protected through the
/// transaction, establishing the same commit-time conflict the unbatched
/// sequence establishes; later items observe their batch-mates' adjustments
/// through the accumulator rather than through read-your-writes. The
/// committed values and every per-item error are identical to the unbatched
/// sequence.
#[derive(Default)]
pub(crate) struct LeafAccumulator {
    headers: BTreeMap<(TreeKey, PartitionKey), HeaderUpdate>,
    drain_headers: BTreeMap<(TreeKey, PartitionKey), DrainHeader>,
    synopses: BTreeMap<(TreeKey, PartitionKey), SynopsisExpansion>,
}

/// One leaf's accumulated Header state and whether it changed in this batch.
struct HeaderUpdate {
    initial: PartitionHeader,
    header: PartitionHeader,
    dirty: bool,
}

/// One leaf's accumulated Synopsis state: the current expansion and whether
/// it differs from the stored Synopsis.
struct SynopsisExpansion {
    synopsis: PartitionSynopsis,
    changed: bool,
}

impl LeafAccumulator {
    /// Creates an empty accumulator.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Returns one leaf's current Header: the accumulated adjustments when
    /// the batch already touched the leaf, otherwise its stored Header read
    /// update-protected. A missing Header is [`ErrorKind::Corruption`].
    async fn header<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        index: LogicalIndexId,
        location: &RecordLocation,
    ) -> Result<PartitionHeader> {
        let key = (location.tree_key().clone(), location.leaf());
        if let Some(entry) = self.headers.get(&key) {
            return Ok(entry.header);
        }
        let header = expect_header(txn.get_for_update(header_key(index, location)).await?)?
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        self.headers.insert(
            key,
            HeaderUpdate {
                initial: header,
                header,
                dirty: false,
            },
        );
        Ok(header)
    }

    /// Stores one item's adjusted Header as the leaf's current state.
    fn adjust_header(&mut self, location: &RecordLocation, header: PartitionHeader) {
        let key = (location.tree_key().clone(), location.leaf());
        match self.headers.entry(key) {
            Entry::Occupied(mut entry) => {
                let update = entry.get_mut();
                update.header = header;
                update.dirty = true;
            }
            Entry::Vacant(entry) => {
                entry.insert(HeaderUpdate {
                    initial: header,
                    header,
                    dirty: true,
                });
            }
        }
    }

    /// Decrements one leaf's exact entry count on delete or cross-leaf move-out.
    ///
    /// Ordinarily decrements the primary Header (including on `ReceivingSplit`
    /// leaves while `Header.entry_count > 0`, avoiding contention with split
    /// draining). Only when a `ReceivingSplit` leaf's primary count is already
    /// zero does it read and decrement the `DrainHeader` sidecar instead.
    async fn remove_entry<T: WriteTxn>(
        &mut self,
        txn: &mut WriteLogicalTxn<'_, T>,
        index: LogicalIndexId,
        location: &RecordLocation,
    ) -> Result<PartitionHeader> {
        let header = self.header(txn, index, location).await?;
        if header.level() != 1 {
            return Err(Error::new(ErrorKind::Corruption));
        }
        if header.entry_count() > 0 {
            let adjusted = removed_entry(header)?;
            self.adjust_header(location, adjusted);
            return Ok(adjusted);
        }
        if !header.has_drain_sidecar() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let key = (location.tree_key().clone(), location.leaf());
        let drain_header = match self.drain_headers.get(&key) {
            Some(drain_header) => *drain_header,
            None => expect_drain_header(
                txn.get_for_update(drain_header_key(index, location))
                    .await?,
            )?
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?,
        };
        self.drain_headers
            .insert(key, drain_header.removed_entry()?);
        Ok(header)
    }

    /// Expands one leaf's Synopsis with one exact Leaf projection.
    ///
    /// The stored Synopsis was fully validated at decode, so a projection
    /// mismatch here is caller input; a missing Synopsis is corruption. The
    /// update-protected read on the first access already establishes the
    /// commit-time conflict, so an unchanged expansion is never written.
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
        let key = (target.tree_key().clone(), target.leaf());
        let expansion = match self.synopses.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let stored = expect_synopsis(
                    txn.get_for_update(synopsis_key(manifest.logical_index_id(), target))
                        .await?,
                )?
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                entry.insert(SynopsisExpansion {
                    synopsis: stored,
                    changed: false,
                })
            }
        };
        expansion.changed |= expansion.synopsis.expand_validated(manifest, projection);
        Ok(())
    }

    /// Queues every accumulated Header and each changed Synopsis into the
    /// caller's builder and returns the `(TreeKey, PartitionKey)` pairs that
    /// should be offered to demand-driven maintenance.
    ///
    /// A touched leaf is returned when it crossed the actionable boundary
    /// (`false -> true`) or when an already-oversized `Ready` leaf grows
    /// across a multiple of its configured split threshold
    /// (`entry_count > max && entry_count / max > initial.entry_count / max`).
    pub(crate) fn flush_actionable<T>(
        self,
        txn: &WriteLogicalTxn<'_, T>,
        deferred: &mut MutationBuilder<'_>,
    ) -> Result<Vec<(TreeKey, PartitionKey)>> {
        let manifest = txn.require_manifest()?;
        let index = manifest.logical_index_id();
        let config = manifest.config();
        let mut actionable = Vec::new();
        for ((tree_key, partition), update) in self.headers {
            if update.dirty {
                deferred.put(
                    LogicalKey::Header {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                    },
                    PersistentValue::PartitionHeader(update.header),
                )?;
                let crossed = maintenance_hints::stage_transition(
                    deferred,
                    config,
                    index,
                    &tree_key,
                    partition,
                    update.initial,
                    update.header,
                )?;
                let max = config.max_partition_entries(update.header.level());
                let periodic_nudge = update.header.state() == PartitionState::Ready
                    && update.header.entry_count() > max
                    && max > 0
                    && update.header.entry_count() / max > update.initial.entry_count() / max;
                if crossed || periodic_nudge {
                    actionable.push((tree_key, partition));
                }
            }
        }
        for ((tree_key, partition), drain_header) in self.drain_headers {
            deferred.put(
                LogicalKey::DrainHeader {
                    index,
                    tree_key,
                    partition,
                },
                PersistentValue::DrainHeader(drain_header),
            )?;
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
pub(crate) struct WriteSinks<'a, 'manifest> {
    /// The shared builder record-group writes queue into.
    pub(crate) deferred: &'a mut MutationBuilder<'manifest>,
    /// The per-leaf Header and Synopsis write state.
    pub(crate) leaves: &'a mut LeafAccumulator,
}

/// Inserts one new Vector Record's complete membership at `target`.
///
/// The update-protected Record existence check runs first, so an existing
/// Record ID fails with [`ErrorKind::RecordAlreadyExists`] before any other
/// write and corrupt existing bytes fail closed with [`ErrorKind::Corruption`].
/// Orphan Location, Payload, or Leaf Entry keys are audited offline by
/// `Index::verify` rather than read on hot inserts (ADR 0019). The target leaf
/// Header must exist at level 1 in a write-accepting state (`Ready`,
/// `Splitting`, or `ReceivingSplit`) and the target Synopsis must exist when
/// synopsis-tracked fields are declared; a missing or non-write-accepting
/// Header and a missing Synopsis are [`ErrorKind::Corruption`]. The Header's
/// exact count and cache epoch increase by one, and the Synopsis expands with
/// the entry's exact projection.
///
/// `record` and `entry` must carry the same Record ID. On any error the
/// caller must not commit the transaction.
pub async fn insert_record<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    deferred: &mut MutationBuilder<'_>,
    record: &VectorRecord,
    payload: Option<&OpaquePayload>,
    target: &RecordLocation,
    entry: &LeafEntry,
) -> Result<()> {
    let manifest = validated_input(txn, record, entry)?;
    let index = manifest.logical_index_id();
    let id = record.record_id();
    if txn
        .exists_validated_for_update(record_key(index, id))
        .await?
    {
        return Err(Error::new(ErrorKind::RecordAlreadyExists));
    }
    let codec = ValueCodec::for_index(manifest);
    let encoded_record = Bytes::from(codec.encode(&PersistentValue::VectorRecord(record.clone()))?);
    let encoded_payload = payload
        .map(|p| {
            codec
                .encode(&PersistentValue::OpaquePayload(p.clone()))
                .map(Bytes::from)
        })
        .transpose()?;
    let encoded_entry = Bytes::from(codec.encode(&PersistentValue::LeafEntry(entry.clone()))?);
    let mut leaves = LeafAccumulator::new();
    insert_prepared_record(
        txn,
        &mut WriteSinks {
            deferred: &mut *deferred,
            leaves: &mut leaves,
        },
        PreparedWrite {
            id,
            encoded_record: &encoded_record,
            encoded_payload: encoded_payload.as_ref(),
            encoded_entry: &encoded_entry,
            synopsis_fields: entry.fields(),
        },
        target,
    )
    .await?;
    leaves.flush_actionable(txn, deferred).map(|_| ())
}

/// Inserts one pre-encoded record into `target`, queueing raw validated wire
/// bytes without cloning or re-encoding vectors, payloads, or leaf entries.
pub(crate) async fn insert_prepared_record<T: WriteTxn>(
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
    let header = writes.leaves.header(txn, index, target).await?;
    let adjusted = added_entry(expect_write_target(header)?)?;
    writes.leaves.adjust_header(target, adjusted);
    writes
        .leaves
        .expand_synopsis(txn, manifest, target, prepared.synopsis_fields)
        .await?;
    writes
        .deferred
        .put_raw_validated(entry_key(index, target, id), prepared.encoded_entry.clone())?;
    Ok(())
}

/// Replaces one existing Vector Record's complete membership, last-write-wins.
///
/// The caller routes insert versus replace from a same-snapshot read and
/// carries the record's exact current location in `expected`; the stored
/// Record must exist with the same Record ID and the stored Record Location
/// must equal `expected`, or the mutation fails closed with
/// [`ErrorKind::Corruption`]. The new Record body replaces the old one, the
/// Location moves to `target` when it differs, and the Opaque Payload follows
/// upsert semantics: `Some` replaces the old payload while `None` deletes it.
///
/// A same-leaf replacement (`expected == target`) requires the stored Leaf
/// Entry to exist, rewrites it, and bumps the leaf cache epoch with its exact
/// count unchanged. A cross-leaf replacement — including a cross-tree move,
/// since keys embed the Tree Key — deletes the source Leaf Entry (which must
/// exist), inserts the target Leaf Entry, decrements the source Header
/// count (which must be positive), and increments the target Header count;
/// only the cache epochs move by one on both sides. A source accepts the
/// move-out in any state because it follows the exact stored location; a
/// target must satisfy the same leaf validation as an insert. Synopses only
/// ever expand: the target Synopsis expands with the entry's exact projection
/// and the source Synopsis is left untouched.
///
/// `record` and `entry` must carry the same Record ID. Record-group writes are
/// queued into `deferred`; Header and Synopsis adjustments accumulate and join
/// the queued writes. On any error the caller must not commit the
/// transaction.
pub async fn replace_record<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    deferred: &mut MutationBuilder<'_>,
    record: &VectorRecord,
    payload: Option<&OpaquePayload>,
    expected: &RecordLocation,
    target: &RecordLocation,
    entry: &LeafEntry,
) -> Result<()> {
    let manifest = validated_input(txn, record, entry)?;
    let index = manifest.logical_index_id();
    let id = record.record_id();
    if !txn
        .exists_validated_for_update(record_key(index, id))
        .await?
    {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let location = expect_location(txn.get_for_update(location_key(index, id)).await?)?
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    if &location != expected {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let codec = ValueCodec::for_index(manifest);
    let encoded_record = Bytes::from(codec.encode(&PersistentValue::VectorRecord(record.clone()))?);
    let encoded_payload = payload
        .map(|p| {
            codec
                .encode(&PersistentValue::OpaquePayload(p.clone()))
                .map(Bytes::from)
        })
        .transpose()?;
    let encoded_entry = Bytes::from(codec.encode(&PersistentValue::LeafEntry(entry.clone()))?);

    let mut leaves = LeafAccumulator::new();
    replace_prepared_record(
        txn,
        &mut WriteSinks {
            deferred: &mut *deferred,
            leaves: &mut leaves,
        },
        PreparedWrite {
            id,
            encoded_record: &encoded_record,
            encoded_payload: encoded_payload.as_ref(),
            encoded_entry: &encoded_entry,
            synopsis_fields: entry.fields(),
        },
        expected,
        target,
    )
    .await?;
    leaves.flush_actionable(txn, deferred).map(|_| ())
}

/// Replaces one existing pre-encoded record inside a foreground batch.
///
/// The caller must have update-protected and validated this Record/Location
/// pair in the same transaction, with its location equal to `expected`. No
/// intervening write may change that pair.
pub(crate) async fn replace_prepared_record<T: WriteTxn>(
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
        let _ = writes.leaves.remove_entry(txn, index, expected).await?;
    }

    let target_header = expect_write_target(writes.leaves.header(txn, index, target).await?)?;
    let adjusted = if expected == target {
        touched_entry(target_header)?
    } else {
        added_entry(target_header)?
    };
    writes.leaves.adjust_header(target, adjusted);
    writes
        .leaves
        .expand_synopsis(txn, manifest, target, prepared.synopsis_fields)
        .await?;
    Ok(())
}

/// Deletes one Vector Record's complete membership, idempotently.
///
/// Delete never routes: the exact tree and leaf come from the stored Record
/// Location. An absent Vector Record returns [`DeleteOutcome::NotFound`] and
/// touches nothing else; otherwise the Location and the Leaf Entry at the
/// stored location must exist or the mutation fails closed with
/// [`ErrorKind::Corruption`]. The Record, Location, Leaf Entry, and any
/// Opaque Payload deletes are queued into `deferred`, the leaf Header count
/// decrements (and must be positive) with its cache epoch bumped, and the
/// Synopsis stays untouched because synopses never shrink. On any error the
/// caller must not commit the transaction.
pub async fn delete_record<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    deferred: &mut MutationBuilder<'_>,
    id: &Bytes,
) -> Result<DeleteOutcome> {
    let mut leaves = LeafAccumulator::new();
    let outcome = delete_record_inner(
        txn,
        &mut WriteSinks {
            deferred: &mut *deferred,
            leaves: &mut leaves,
        },
        id,
        None,
    )
    .await?;
    leaves.flush_actionable(txn, deferred)?;
    Ok(outcome)
}

/// Deletes one record inside a foreground mutation batch, returning whether
/// the record existed. A prefetched Location must come from an
/// update-protected read in this transaction.
pub(crate) async fn delete_record_in_batch<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    writes: &mut WriteSinks<'_, '_>,
    id: &Bytes,
    prefetched_location: Option<RecordLocation>,
) -> Result<bool> {
    Ok(matches!(
        delete_record_inner(txn, writes, id, prefetched_location).await?,
        DeleteOutcome::Deleted { .. }
    ))
}

async fn delete_record_inner<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    writes: &mut WriteSinks<'_, '_>,
    id: &Bytes,
    prefetched_location: Option<RecordLocation>,
) -> Result<DeleteOutcome> {
    let index = txn.require_manifest()?.logical_index_id();

    let record_key = record_key(index, id);
    if !txn.exists_validated_for_update(record_key.clone()).await? {
        return Ok(DeleteOutcome::NotFound);
    }
    let location_key = location_key(index, id);
    let location = match prefetched_location {
        Some(location) => location,
        None => expect_location(txn.get_for_update(location_key.clone()).await?)?
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?,
    };
    let entry_key = entry_key(index, &location, id);
    if !txn.exists_validated_for_update(entry_key.clone()).await? {
        return Err(Error::new(ErrorKind::Corruption));
    }

    writes.deferred.delete(record_key)?;
    writes.deferred.delete(location_key)?;
    writes.deferred.delete(entry_key)?;
    writes.deferred.delete(payload_key(index, id))?;
    let _ = writes.leaves.remove_entry(txn, index, &location).await?;
    Ok(DeleteOutcome::Deleted { location })
}

/// Reads the authoritative Record Locations of one batch of Record IDs with
/// update protection, in input order.
///
/// One batched backend read establishes every conflict the upsert routing
/// decision and the replacement's exact expected location depend on. A fully
/// absent Record ID returns `None` at its position; a half-present
/// Record/Location pair is [`ErrorKind::Corruption`] at that position.
pub async fn read_locations_for_update<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    ids: &[Bytes],
) -> Result<Vec<Option<RecordLocation>>> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let mut keys = Vec::with_capacity(ids.len().saturating_mul(2));
    for id in ids {
        keys.push(record_key(index, id));
        keys.push(location_key(index, id));
    }
    // Fetch and conflict-protect all `2N` raw values in one pass without
    // double-encoding keys, then validate each `VectorRecord` zero-alloc and
    // decode its `RecordLocation` with input-position attribution.
    let mut raw_values = txn.batch_get_raw_for_update(keys).await?.into_iter();
    let mut locations = Vec::with_capacity(ids.len());
    for (position, id) in ids.iter().enumerate() {
        let Some(raw_record) = raw_values.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let Some(raw_location) = raw_values.next() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let location = classify_raw_location_pair(codec, id, raw_record, raw_location)
            .map_err(|error| error.at_position(position))?;
        locations.push(location);
    }
    Ok(locations)
}

/// Validates one raw Record/Location pair without allocating `VectorRecord`,
/// failing closed on malformed bytes or a half-present pair.
pub(crate) fn classify_raw_location_pair(
    codec: ValueCodec<'_>,
    id: &Bytes,
    raw_record: Option<Bytes>,
    raw_location: Option<Bytes>,
) -> Result<Option<RecordLocation>> {
    match (raw_record, raw_location) {
        (None, None) => Ok(None),
        (Some(record_bytes), Some(location_bytes)) => {
            codec.validate_vector_record(id, &record_bytes)?;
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

/// Warms `keys` in bounded update-protected batches. Advisory only: any error
/// leaves remaining keys unwarmed so the caller's checked validation and apply
/// path reproduces the error with exact input-position attribution.
pub(crate) async fn warm_keys_for_update<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    keys: &[LogicalKey],
) {
    for chunk in keys.chunks(MEMBERSHIP_READ_CHUNK) {
        if txn.warm_for_update(chunk.to_vec()).await.is_err() {
            return;
        }
    }
}

/// Validates caller identity agreement and returns the bound Manifest.
fn validated_input<'manifest, T>(
    txn: &WriteLogicalTxn<'manifest, T>,
    record: &VectorRecord,
    entry: &LeafEntry,
) -> Result<&'manifest IndexManifest> {
    if record.record_id() != entry.record_id() {
        return Err(Error::invalid_argument());
    }
    txn.require_manifest()
}

/// Validates that a decoded Header names a write-accepting leaf.
fn expect_write_target(header: PartitionHeader) -> Result<PartitionHeader> {
    if header.level() == 1 && header.state().accepts_writes() {
        Ok(header)
    } else {
        Err(Error::new(ErrorKind::Corruption))
    }
}

/// Returns `header` with its exact count increased by one and epoch bumped.
pub(crate) fn added_entry(header: PartitionHeader) -> Result<PartitionHeader> {
    adjust_header(
        header,
        header
            .entry_count()
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?,
    )
}

/// Returns `header` with its exact count decreased by one and epoch bumped.
///
/// A zero count on decrement is an impossible count and fails closed.
pub(crate) fn removed_entry(header: PartitionHeader) -> Result<PartitionHeader> {
    adjust_header(
        header,
        header
            .entry_count()
            .checked_sub(1)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?,
    )
}

/// Returns `header` with its count unchanged and epoch bumped.
pub(crate) fn touched_entry(header: PartitionHeader) -> Result<PartitionHeader> {
    adjust_header(header, header.entry_count())
}

/// Rebuilds `header` with `entry_count` and the next cache epoch.
///
/// The input Header was structurally valid at decode, so a construction or
/// epoch-overflow failure here is impossible arithmetic and fails closed.
fn adjust_header(header: PartitionHeader, entry_count: u32) -> Result<PartitionHeader> {
    let cache_epoch = header
        .cache_epoch()
        .checked_add(1)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    PartitionHeader::new(header.level(), entry_count, cache_epoch, header.state())
        .map_err(|_| Error::new(ErrorKind::Corruption))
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

fn drain_header_key(index: LogicalIndexId, location: &RecordLocation) -> LogicalKey {
    LogicalKey::DrainHeader {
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
    use crate::storage::values::{IndexLifecycle, IndexManifest, PartitionHeader, PartitionState};

    use super::{HeaderUpdate, LeafAccumulator, WriteLogicalTxn};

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
        let cases = [
            // Root staying healthy (3 -> 4): not actionable.
            (pk(1), PartitionState::Ready, 3, 4),
            // Leaf crossing max (4 -> 5): crossed false -> true => actionable.
            (pk(2), PartitionState::Ready, 4, 5),
            // Already-oversized leaf (5 -> 6, 6 % 4 != 0): not re-offered.
            (pk(3), PartitionState::Ready, 5, 6),
            // Already-oversized leaf hitting 2 * max (7 -> 8): periodic nudge.
            (pk(4), PartitionState::Ready, 7, 8),
            // Non-root leaf crossing below min (2 -> 1): crossed false -> true => actionable.
            (pk(5), PartitionState::Ready, 2, 1),
            // Already-Splitting leaf growing to 2 * max (7 -> 8): not Ready => not re-offered.
            (pk(6), PartitionState::Splitting, 7, 8),
            // ReceivingSplit target (4 -> 8): not Ready => not actionable.
            (pk(7), PartitionState::ReceivingSplit, 4, 8),
            // Multi-item batch jumping across 2 * max (6 -> 9): periodic nudge.
            (pk(8), PartitionState::Ready, 6, 9),
            // Delete batch shrinking an oversized leaf onto 2 * max (9 -> 8): not nudged.
            (pk(9), PartitionState::Ready, 9, 8),
            // Same-leaf upsert at 2 * max (8 -> 8): not nudged.
            (pk(10), PartitionState::Ready, 8, 8),
        ];
        for (partition, state, before, after) in cases {
            leaves.headers.insert(
                (tk.clone(), partition),
                HeaderUpdate {
                    initial: PartitionHeader::new(1, before, 1, state).unwrap(),
                    header: PartitionHeader::new(1, after, 2, state).unwrap(),
                    dirty: true,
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
