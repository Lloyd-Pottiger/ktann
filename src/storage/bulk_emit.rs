//! Canonical serving KV encoders for Bulk Build emission.
//!
//! Owns every raw serving [`LogicalKey`] composition, serving value codec,
//! `LeafCounter` family ordering, `PartitionHeader::child_digest` computation,
//! and Bulk Build [`MultisetDigest`] calculation so `src/bulk/` never
//! imports raw logical keys or serving header/counter/digest layouts.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Record, Result, TreeId, Value};
use crate::bulk::digest::{edge_digest, location_digest, membership_digest};
use crate::search::rabitq::ValidatedRaBitQ;
use crate::storage::backend::HardLimits;
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafCenterValue, LeafCounter, LeafEntry, LeafHeader,
    PartitionCentroid, PartitionHeader, PartitionTransition, PersistentValue, RecordLocation,
    StoredHeader, TreeManifest, TreeReverse, ValueCodec, child_entries_digest, source,
};

/// Ordered serving KV output buffer with hard-limit-checked push helpers.
#[derive(Default)]
struct KvAccumulator {
    kvs: Vec<(Bytes, Bytes)>,
}

impl KvAccumulator {
    fn push(&mut self, kv: (Bytes, Bytes)) {
        self.kvs.push(kv);
    }

    fn push_raw_checked(&mut self, limits: HardLimits, key: Vec<u8>, val: Bytes) -> Result<()> {
        if key.len() > limits.max_key_bytes || val.len() > limits.max_value_bytes {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        self.push((Bytes::from(key), val));
        Ok(())
    }

    fn push_encoded(
        &mut self,
        codec: ValueCodec<'_>,
        limits: HardLimits,
        key: LogicalKey,
        value: PersistentValue,
    ) -> Result<()> {
        self.push(encode_kv(codec, limits, key, value)?);
        Ok(())
    }
}

fn encode_kv(
    codec: ValueCodec<'_>,
    limits: HardLimits,
    key: LogicalKey,
    value: PersistentValue,
) -> Result<(Bytes, Bytes)> {
    let k = keys::encode_key(&key)?;
    let v = codec.encode_for_key(&key, &value)?;
    if k.len() > limits.max_key_bytes || v.len() > limits.max_value_bytes {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    Ok((Bytes::from(k), Bytes::from(v)))
}

/// Validates that one validated source record's `Record`, optional `OpaquePayload`,
/// `TreeManifest`, and `TreeReverse` serving KVs fit `hard_limits`, failing fast
/// during Scatter before any Wave 0 partition emission.
pub(crate) fn validate_record_limits(
    manifest: &IndexManifest,
    hard_limits: HardLimits,
    record: &Record,
    tree_key: &TreeKey,
) -> Result<()> {
    let index_id = manifest.logical_index_id();
    let id = record.id();
    let check_limit = |val_len: usize, key_fn: fn(_, &Bytes) -> Result<Vec<u8>>| -> Result<()> {
        let worst_key_len = 16 + id.len() * 2;
        if val_len > hard_limits.max_value_bytes
            || (worst_key_len > hard_limits.max_key_bytes
                && key_fn(index_id, id)?.len() > hard_limits.max_key_bytes)
        {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(())
    };
    let rec_val_len = source::encoded_vector_record_len(manifest.config(), record)?;
    check_limit(rec_val_len, keys::record_key)?;
    if let Some(payload) = record.payload() {
        check_limit(payload.len().saturating_add(5), keys::payload_key)?;
    }
    if keys::tree_manifest_key_len(tree_key) > hard_limits.max_key_bytes
        || TreeManifest::ENCODED_LEN > hard_limits.max_value_bytes
        || keys::TREE_REVERSE_KEY_LEN > hard_limits.max_key_bytes
        || TreeReverse::encoded_len(tree_key) > hard_limits.max_value_bytes
    {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    Ok(())
}

/// Encodes one Tree Manifest pointing to the tree's Tree ID and initial root `PartitionKey`.
pub(crate) fn encode_tree_manifest(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    tree_id: TreeId,
    hard_limits: HardLimits,
    root: PartitionKey,
) -> Result<(Bytes, Bytes)> {
    encode_kv(
        ValueCodec::for_index(manifest),
        hard_limits,
        LogicalKey::TreeManifest {
            index: manifest.logical_index_id(),
            tree_key: tree_key.clone(),
        },
        PersistentValue::TreeManifest(TreeManifest::new(tree_id, root)),
    )
}

/// Encodes one reverse-directory row mapping `tree_id` back to its canonical `tree_key`.
pub(crate) fn encode_tree_reverse(
    manifest: &IndexManifest,
    tree_id: TreeId,
    tree_key: &TreeKey,
    hard_limits: HardLimits,
) -> Result<(Bytes, Bytes)> {
    encode_kv(
        ValueCodec::for_index(manifest),
        hard_limits,
        LogicalKey::TreeReverse {
            index: manifest.logical_index_id(),
            tree_id,
        },
        PersistentValue::TreeReverse(TreeReverse::new(tree_key.clone())),
    )
}

/// Pre-split serving record data for one Record-ID-sorted entry in [`encode_record_group`].
pub(crate) struct RecordGroupEntry {
    pub id: Bytes,
    pub tree_key: TreeKey,
    pub fields_bytes: Bytes,
    pub record_bytes: Bytes,
    pub payload_bytes: Option<Bytes>,
}

/// Encodes one strictly ascending Record-ID batch into sorted `Record` and optional
/// `OpaquePayload` KVs together with its `VectorRecord` membership digest.
pub(crate) fn encode_record_group(
    manifest: &IndexManifest,
    hard_limits: HardLimits,
    entries: Vec<RecordGroupEntry>,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<(Vec<(Bytes, Bytes)>, MultisetDigest)> {
    let index_id = manifest.logical_index_id();
    let mut record_digest = MultisetDigest::ZERO;
    let mut acc = KvAccumulator {
        kvs: Vec::with_capacity(entries.len() * 2),
    };
    let mut prev_id: Option<Bytes> = None;

    for (rank, entry) in entries.into_iter().enumerate() {
        if rank.is_multiple_of(512) {
            check()?;
        }
        if prev_id.as_ref().is_some_and(|prev| prev >= &entry.id) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        prev_id = Some(entry.id.clone());

        record_digest +=
            membership_digest(entry.tree_key.as_bytes(), &entry.id, &entry.fields_bytes);
        acc.push_raw_checked(
            hard_limits,
            keys::record_key(index_id, &entry.id)?,
            entry.record_bytes,
        )?;
        if let Some(pay_bytes) = entry.payload_bytes {
            acc.push_raw_checked(
                hard_limits,
                keys::payload_key(index_id, &entry.id)?,
                pay_bytes,
            )?;
        }
    }
    debug_assert!(acc.kvs.windows(2).all(|w| w[0].0 < w[1].0));
    Ok((acc.kvs, record_digest))
}

/// Encodes strictly ascending `(Record ID, Tree ID, leaf Partition Key)` triples into sorted
/// `RecordLocation` KVs together with their location digest.
pub(crate) fn encode_record_locations(
    manifest: &IndexManifest,
    hard_limits: HardLimits,
    locations: &[(Bytes, TreeId, PartitionKey)],
) -> Result<(Vec<(Bytes, Bytes)>, MultisetDigest)> {
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let mut digest = MultisetDigest::ZERO;
    let mut acc = KvAccumulator {
        kvs: Vec::with_capacity(locations.len()),
    };
    for (id, tree_id, leaf) in locations {
        digest += location_digest(*tree_id, *leaf, id);
        acc.push_encoded(
            codec,
            hard_limits,
            LogicalKey::Location {
                index: index_id,
                id: id.clone(),
            },
            PersistentValue::RecordLocation(RecordLocation::new(*tree_id, *leaf)),
        )?;
    }
    if !acc.kvs.windows(2).all(|w| w[0].0 < w[1].0) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok((acc.kvs, digest))
}

/// Encoded leaf partitions for one shard together with exact counts and conservation digests.
pub(crate) struct EncodedLeafBatch {
    pub records: u64,
    pub kvs: Vec<(Bytes, Bytes)>,
    pub membership_digest: MultisetDigest,
    pub edge_def_digest: MultisetDigest,
}

/// Streaming encoder for one Coarse Shard's Leaf Partitions in ascending `(tree_id, pk)` order.
///
/// Separates `LeafCounter` family keys so they lead the emitted sorted batch ahead of all
/// partition body keys (`Header < LeafCenter < LeafEntry`).
pub(crate) struct LeafBatchEmitter<'a> {
    manifest: &'a IndexManifest,
    codec: ValueCodec<'a>,
    hard_limits: HardLimits,
    has_leaf_fields: bool,
    records: u64,
    counters: KvAccumulator,
    bodies: KvAccumulator,
    membership_digest: MultisetDigest,
    edge_def_digest: MultisetDigest,
}

impl<'a> LeafBatchEmitter<'a> {
    /// Creates an empty emitter bound to `manifest` and `hard_limits`.
    pub(crate) fn new(manifest: &'a IndexManifest, hard_limits: HardLimits) -> Self {
        Self {
            manifest,
            codec: ValueCodec::for_index(manifest),
            hard_limits,
            has_leaf_fields: !manifest.leaf_field_schemas().is_empty(),
            records: 0,
            counters: KvAccumulator::default(),
            bodies: KvAccumulator::default(),
            membership_digest: MultisetDigest::ZERO,
            edge_def_digest: MultisetDigest::ZERO,
        }
    }

    /// Encodes one Leaf Partition (`Header`, `LeafCounter`, `LeafCenter`, and `LeafEntry` KVs)
    /// of the tree `tree_key` / `tree_id`.
    ///
    /// Leaves must be pushed in strict ascending `(tree_id, partition)` order, and `entries`
    /// must yield `(id, rotated_vector, raw_leaf_fields)` in strictly ascending Record-ID
    /// order (`IngestBucket` already rejected duplicates).
    #[expect(
        clippy::too_many_arguments,
        reason = "one leaf binds its tree identity, key, parent, root flag, center, and entries"
    )]
    pub(crate) fn push_leaf<'r>(
        &mut self,
        tree_key: &TreeKey,
        tree_id: TreeId,
        partition: PartitionKey,
        parent_hint: Option<PartitionKey>,
        is_single_leaf_root: bool,
        centroid: &PartitionCentroid,
        entries: impl ExactSizeIterator<Item = (&'r Bytes, &'r [f32], &'r Bytes)>,
    ) -> Result<()> {
        let index_id = self.manifest.logical_index_id();
        let count =
            u32::try_from(entries.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        self.records += u64::from(count);

        let center = centroid.code();
        let mut leaf_entry_kvs = Vec::with_capacity(entries.len());
        let mut previous_id: Option<&Bytes> = None;
        for (id, vector, raw_fields) in entries {
            if previous_id.is_some_and(|previous| previous >= id) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            previous_id = Some(id);
            let leaf_fields = if self.has_leaf_fields {
                source::decode_leaf_row_fields(self.manifest, raw_fields.clone())?
            } else if raw_fields.is_empty() {
                Box::<[Value]>::default()
            } else {
                return Err(Error::new(ErrorKind::Corruption));
            };
            let rabitq = ValidatedRaBitQ::encode(vector, center)?;
            let rabitq_len = rabitq.as_bytes().len();
            let kv = encode_kv(
                self.codec,
                self.hard_limits,
                LogicalKey::LeafEntry {
                    index: index_id,
                    tree_id,
                    partition,
                    id: id.clone(),
                },
                PersistentValue::LeafEntry(LeafEntry::new_validated(leaf_fields, rabitq)),
            )?;
            let fields_bytes = LeafEntry::encoded_fields_slice(&kv.1, rabitq_len)?;
            // Each Leaf Entry balances its record (`IngestBucket`) and its Record Location
            // (`EmitLocations`).
            self.membership_digest += membership_digest(tree_key.as_bytes(), id, fields_bytes)
                + location_digest(tree_id, partition, id);
            leaf_entry_kvs.push(kv);
        }

        self.bodies.push_encoded(
            self.codec,
            self.hard_limits,
            LogicalKey::Header {
                index: index_id,
                tree_id,
                partition,
            },
            PersistentValue::PartitionHeader(StoredHeader::Leaf(LeafHeader::new(
                parent_hint,
                PartitionTransition::Ready,
            )?)),
        )?;
        self.counters.push_encoded(
            self.codec,
            self.hard_limits,
            LogicalKey::LeafCounter {
                index: index_id,
                tree_id,
                partition,
            },
            PersistentValue::LeafCounter(LeafCounter::new(u64::from(count), 1)),
        )?;
        self.bodies.push_encoded(
            self.codec,
            self.hard_limits,
            LogicalKey::LeafCenter {
                index: index_id,
                tree_id,
                partition,
            },
            PersistentValue::LeafCenter(LeafCenterValue::new(center.clone())),
        )?;

        if !is_single_leaf_root {
            self.edge_def_digest +=
                edge_digest(tree_id, partition, center.code_ref(), centroid.dispersion());
        }

        for kv in leaf_entry_kvs {
            self.bodies.push(kv);
        }
        Ok(())
    }

    /// Finishes the batch with sorted `LeafCounter` keys leading all partition body keys.
    pub(crate) fn finish(mut self) -> EncodedLeafBatch {
        let mut kvs = self.counters.kvs;
        kvs.append(&mut self.bodies.kvs);
        debug_assert!(kvs.windows(2).all(|w| w[0].0 < w[1].0));
        EncodedLeafBatch {
            records: self.records,
            kvs,
            membership_digest: self.membership_digest,
            edge_def_digest: self.edge_def_digest,
        }
    }
}

/// Encoded KVs and conservation digests for one internal partition.
pub(crate) struct EncodedInternalPartition {
    pub kvs: Vec<(Bytes, Bytes)>,
    pub edge_def_digest: MultisetDigest,
    pub edge_ref_digest: MultisetDigest,
}

/// Encodes one internal partition (`Header` and `ChildEntry` KVs) in strict
/// ascending key order.
#[expect(
    clippy::too_many_arguments,
    reason = "internal partition emission takes manifest, partition identity, routing centroid, children, and limits"
)]
pub(crate) fn encode_internal_partition(
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    level: u32,
    parent_hint: Option<PartitionKey>,
    centroid: &PartitionCentroid,
    children: Vec<(PartitionKey, PartitionCentroid)>,
    hard_limits: HardLimits,
) -> Result<EncodedInternalPartition> {
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let count = u32::try_from(children.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    let child_digest =
        child_entries_digest(children.iter().map(|(child_pk, model)| (*child_pk, model)))
            .to_be_bytes();
    let header = PartitionHeader::new_internal(
        level,
        count,
        1,
        parent_hint,
        PartitionTransition::Ready,
        child_digest,
    )?;

    let mut acc = KvAccumulator::default();
    acc.push_encoded(
        codec,
        hard_limits,
        LogicalKey::Header {
            index: index_id,
            tree_id,
            partition,
        },
        PersistentValue::PartitionHeader(StoredHeader::Internal(header)),
    )?;

    let edge_def_digest = if partition != PartitionKey::INITIAL_ROOT {
        edge_digest(
            tree_id,
            partition,
            centroid.code().code_ref(),
            centroid.dispersion(),
        )
    } else {
        MultisetDigest::ZERO
    };

    let mut edge_ref_digest = MultisetDigest::ZERO;
    for (child_pk, child_centroid) in children {
        edge_ref_digest += edge_digest(
            tree_id,
            child_pk,
            child_centroid.code().code_ref(),
            child_centroid.dispersion(),
        );
        acc.push_encoded(
            codec,
            hard_limits,
            LogicalKey::ChildEntry {
                index: index_id,
                tree_id,
                partition,
                child: child_pk,
            },
            PersistentValue::ChildEntry(ChildEntry::from_centroid(child_centroid)),
        )?;
    }

    debug_assert!(acc.kvs.windows(2).all(|w| w[0].0 < w[1].0));
    Ok(EncodedInternalPartition {
        kvs: acc.kvs,
        edge_def_digest,
        edge_ref_digest,
    })
}
