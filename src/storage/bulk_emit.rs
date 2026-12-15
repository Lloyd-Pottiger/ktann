//! Canonical serving KV encoders for Bulk Build emission.
//!
//! Owns every raw serving [`LogicalKey`] composition, serving value codec,
//! `LeafCounter` family ordering, `PartitionHeader::child_digest` computation,
//! and Bulk Build [`MultisetDigest`] calculation so `src/bulk/` never
//! imports raw logical keys or serving header/counter/digest layouts.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Record, Result, TreeId, Value};
use crate::search::rabitq::{CodeRef, ValidatedRaBitQ};
use crate::storage::backend::HardLimits;
use crate::storage::digest::{Domain, MultisetDigest};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafCenterValue, LeafCounter, LeafEntry, LeafHeader,
    OPAQUE_PAYLOAD_HEADER_LEN, PartitionCentroid, PartitionHeader, PartitionTransition,
    PersistentValue, RecordLocation, StoredHeader, TreeManifest, TreeReverse, ValueCodec,
    child_entries_digest, source,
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

/// Hashes one Bulk Build `(Tree ID, Leaf Partition Key, Record ID, canonical fields)`
/// membership binding. `RecordLocation` and `LeafEntry` sums of these elements prove exact
/// leaf membership across disjoint Build Units. Each record's Tree Key, vector, leaf fields,
/// and payload are bound separately to the routed row its Leaf Entry was coded from, whose
/// leaf belongs to that Tree Key's tree, by the per-location record fingerprint that
/// `EmitRecords` checks.
fn membership_digest(
    tree_id: TreeId,
    partition: PartitionKey,
    id: &[u8],
    fields_bytes: &[u8],
) -> MultisetDigest {
    MultisetDigest::element(Domain::BulkMembership, |e| {
        e.u64(tree_id.get())
            .u64(partition.get())
            .bytes(id)
            .bytes(fields_bytes);
    })
}

/// Hashes one Bulk Build `(Tree ID, child Partition Key, centroid code, dispersion)`
/// parent-child binding. Partition-definition and Child Entry sums of these elements prove
/// tree closure across disjoint Build Units.
fn edge_digest(
    tree_id: TreeId,
    child: PartitionKey,
    code: CodeRef<'_>,
    dispersion: f64,
) -> MultisetDigest {
    MultisetDigest::element(Domain::BulkEdge, |e| {
        e.u64(tree_id.get()).u64(child.get());
        code.for_each_wire_chunk(|chunk| {
            e.fixed(chunk);
        });
        e.f64(dispersion);
    })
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
        check_limit(
            payload.len().saturating_add(OPAQUE_PAYLOAD_HEADER_LEN),
            keys::payload_key,
        )?;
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
    pub tree_id: TreeId,
    pub leaf: PartitionKey,
    pub fields_bytes: Bytes,
    pub record_bytes: Bytes,
    pub payload_bytes: Option<Bytes>,
}

/// Encodes one strictly ascending Record-ID batch into sorted `Record`, `Location`, and
/// optional `OpaquePayload` KVs together with its `RecordLocation` membership digest.
pub(crate) fn encode_record_group(
    manifest: &IndexManifest,
    hard_limits: HardLimits,
    entries: Vec<RecordGroupEntry>,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<(Vec<(Bytes, Bytes)>, MultisetDigest)> {
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let mut location_digest = MultisetDigest::ZERO;
    let mut acc = KvAccumulator {
        kvs: Vec::with_capacity(entries.len() * 3),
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

        location_digest +=
            membership_digest(entry.tree_id, entry.leaf, &entry.id, &entry.fields_bytes);
        acc.push_raw_checked(
            hard_limits,
            keys::record_key(index_id, &entry.id)?,
            entry.record_bytes,
        )?;
        acc.push_encoded(
            codec,
            hard_limits,
            LogicalKey::Location {
                index: index_id,
                id: entry.id.clone(),
            },
            PersistentValue::RecordLocation(RecordLocation::new(entry.tree_id, entry.leaf)),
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
    Ok((acc.kvs, location_digest))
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

    /// Encodes one Leaf Partition (`Header`, `LeafCounter`, `LeafCenter`, and `LeafEntry` KVs).
    ///
    /// Leaves must be pushed in strict ascending `(tree_id, partition)` order, and `entries`
    /// must yield `(id, rotated_vector, raw_leaf_fields)` in ascending Record-ID order; a
    /// repeated Record ID fails with `RecordAlreadyExists`.
    pub(crate) fn push_leaf<'r>(
        &mut self,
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
            // Staged input may repeat a Record ID; a repeat inside one leaf is
            // rejected here, and repeats across leaves by the Records units.
            match previous_id.map(|previous| previous.cmp(id)) {
                Some(std::cmp::Ordering::Equal) => {
                    return Err(Error::new(ErrorKind::RecordAlreadyExists));
                }
                Some(std::cmp::Ordering::Greater) => return Err(Error::new(ErrorKind::Corruption)),
                _ => previous_id = Some(id),
            }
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
            self.membership_digest += membership_digest(tree_id, partition, id, fields_bytes);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::rabitq::CentroidCode;

    /// Pins the element hashes of the Bulk Build conservation domains.
    #[test]
    fn bulk_digest_golden_values() {
        let code = CentroidCode::quantize(&[1.0, 2.0]).unwrap();
        let (t, pk) = (TreeId::new(3).unwrap(), PartitionKey::new(4).unwrap());
        let got = [
            membership_digest(t, pk, b"id", b"f").to_be_bytes(),
            edge_digest(t, pk, code.code_ref(), 0.25).to_be_bytes(),
        ];
        assert_eq!(
            got,
            [
                [
                    0xc6, 0x7a, 0x29, 0x75, 0xf0, 0xfc, 0x34, 0x46, 0x66, 0x1e, 0x25, 0xb5, 0xbb,
                    0x29, 0xee, 0x3d
                ],
                [
                    0xb1, 0xc8, 0x26, 0xf0, 0x0b, 0x2a, 0xe2, 0x07, 0x89, 0xba, 0x82, 0x85, 0xf0,
                    0xa8, 0xbe, 0xa7
                ]
            ]
        );
    }

    #[test]
    fn digests_are_commutative_domain_separated_and_sensitive_to_edits() {
        let sum = |items: &[MultisetDigest]| items.iter().copied().sum::<MultisetDigest>();
        let (t1, t2) = (TreeId::new(1).unwrap(), TreeId::new(2).unwrap());
        let (pk1, pk2) = (PartitionKey::new(1).unwrap(), PartitionKey::new(2).unwrap());
        let m1 = membership_digest(t1, pk1, b"id1", b"fields-a");
        let m2 = membership_digest(t1, pk2, b"id2", b"fields-b");
        assert_eq!(sum(&[m1, m2]), sum(&[m2, m1]));
        assert_ne!(m1, membership_digest(t2, pk1, b"id1", b"fields-a"));
        assert_ne!(m1, membership_digest(t1, pk2, b"id1", b"fields-a"));
        assert_ne!(m1, membership_digest(t1, pk1, b"id2", b"fields-a"));
        assert_ne!(m1, membership_digest(t1, pk1, b"id1", b"fields-x"));

        let c1 = CentroidCode::quantize(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let c2 = CentroidCode::quantize(&[1.0, 2.0, 3.0, 5.0]).unwrap();
        let e1 = edge_digest(t1, pk1, c1.code_ref(), 0.25);
        assert_ne!(e1, edge_digest(t2, pk1, c1.code_ref(), 0.25));
        assert_ne!(e1, edge_digest(t1, pk1, c2.code_ref(), 0.25));
        assert_ne!(e1, edge_digest(t1, pk1, c1.code_ref(), 0.5));
        assert_eq!(
            edge_digest(t1, pk1, c1.code_ref(), 0.0),
            edge_digest(t1, pk1, c1.code_ref(), -0.0)
        );
        assert_ne!(
            membership_digest(t1, pk1, b"", b""),
            edge_digest(t1, pk1, c1.code_ref(), 0.0)
        );
    }
}
