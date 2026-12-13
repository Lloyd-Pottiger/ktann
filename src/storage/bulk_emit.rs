//! Canonical serving KV encoders for Bulk Build emission.
//!
//! Owns every raw serving [`LogicalKey`] composition, serving value codec,
//! `LeafCounter` family ordering, `PartitionHeader::child_digest` computation,
//! and Bulk Build [`ConservationDigest`] calculation so `src/bulk/` never
//! imports raw logical keys or serving header/counter/digest layouts.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LocalGraphConfig, PartitionKey, Record, Result, Value};
use crate::bulk::digest::ConservationDigest;
use crate::search::cache::InternalBody;
use crate::search::local_hnsw::persistence::GraphRecords;
use crate::search::rabitq::ValidatedRaBitQ;
use crate::storage::backend::HardLimits;
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafCenterValue, LeafCounter, LeafEntry, LeafHeader,
    PartitionCentroid, PartitionHeader, PartitionTransition, PersistentValue, RecordLocation,
    StoredHeader, TreeManifest, ValueCodec, child_entries_digest_u128,
    eligible_for_persisted_graph, source,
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

/// Validates that one validated source record's `Record` and optional `OpaquePayload`
/// serving KVs fit `hard_limits`, failing fast during Scatter before emission.
pub(crate) fn validate_record_limits(
    manifest: &IndexManifest,
    hard_limits: HardLimits,
    record: &Record,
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
    Ok(())
}

/// Encodes one Tree Manifest pointing to the tree's initial root `PartitionKey`.
pub(crate) fn encode_tree_manifest(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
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
        PersistentValue::TreeManifest(TreeManifest::new(root)),
    )
}

/// Pre-split serving record data for one Record-ID-sorted entry in [`encode_record_group`].
pub(crate) struct RecordGroupEntry {
    pub id: Bytes,
    pub tree_key: TreeKey,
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
) -> Result<(Vec<(Bytes, Bytes)>, ConservationDigest)> {
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let mut location_digest = ConservationDigest::ZERO;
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

        location_digest.add_assign(ConservationDigest::from_membership(
            entry.tree_key.as_bytes(),
            entry.leaf,
            &entry.id,
            &entry.fields_bytes,
        ));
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
            PersistentValue::RecordLocation(RecordLocation::new(entry.tree_key, entry.leaf)),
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
    pub membership_digest: ConservationDigest,
    pub edge_def_digest: ConservationDigest,
}

/// Streaming encoder for one Coarse Shard's Leaf Partitions in ascending `(tree_key, pk)` order.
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
    membership_digest: ConservationDigest,
    edge_def_digest: ConservationDigest,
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
            membership_digest: ConservationDigest::ZERO,
            edge_def_digest: ConservationDigest::ZERO,
        }
    }

    /// Encodes one Leaf Partition (`Header`, `LeafCounter`, `LeafCenter`, and `LeafEntry` KVs).
    ///
    /// Leaves must be pushed in strict ascending `(tree_key, partition)` order, and `entries`
    /// must yield `(id, rotated_vector, raw_leaf_fields)` in strict ascending Record-ID order.
    pub(crate) fn push_leaf<'r>(
        &mut self,
        tree_key: &TreeKey,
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
        for (id, vector, raw_fields) in entries {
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
                    tree_key: tree_key.clone(),
                    partition,
                    id: id.clone(),
                },
                PersistentValue::LeafEntry(LeafEntry::new_validated(leaf_fields, rabitq)),
            )?;
            let fields_bytes = LeafEntry::encoded_fields_slice(&kv.1, rabitq_len)?;
            self.membership_digest
                .add_assign(ConservationDigest::from_membership(
                    tree_key.as_bytes(),
                    partition,
                    id,
                    fields_bytes,
                ));
            leaf_entry_kvs.push(kv);
        }

        self.bodies.push_encoded(
            self.codec,
            self.hard_limits,
            LogicalKey::Header {
                index: index_id,
                tree_key: tree_key.clone(),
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
                tree_key: tree_key.clone(),
                partition,
            },
            PersistentValue::LeafCounter(LeafCounter::new(u64::from(count), 1)),
        )?;
        self.bodies.push_encoded(
            self.codec,
            self.hard_limits,
            LogicalKey::LeafCenter {
                index: index_id,
                tree_key: tree_key.clone(),
                partition,
            },
            PersistentValue::LeafCenter(LeafCenterValue::new(center.clone())),
        )?;

        if !is_single_leaf_root {
            self.edge_def_digest
                .add_assign(ConservationDigest::from_edge(
                    tree_key.as_bytes(),
                    partition,
                    center.code_ref(),
                    centroid.dispersion(),
                ));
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
    pub edge_def_digest: ConservationDigest,
    pub edge_ref_digest: ConservationDigest,
}

/// Encodes one internal partition (`Header`, `ChildEntry`s, and optional local HNSW
/// `GraphDescriptor`/`GraphChunk` KVs) in strict ascending key order.
#[expect(
    clippy::too_many_arguments,
    reason = "internal partition emission takes manifest, partition identity, routing centroid, children, limits, cancellation check, and graph builder"
)]
pub(crate) fn encode_internal_partition(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    level: u32,
    parent_hint: Option<PartitionKey>,
    centroid: &PartitionCentroid,
    children: Vec<(PartitionKey, PartitionCentroid)>,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
    build_graph: impl FnOnce(LocalGraphConfig, PartitionHeader, &InternalBody) -> Result<GraphRecords>,
) -> Result<EncodedInternalPartition> {
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let count = u32::try_from(children.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    let graph = manifest
        .config()
        .local_graph()
        .filter(|_| eligible_for_persisted_graph(level, count));
    let body = graph
        .map(|_| InternalBody::try_from_centroids(&children, manifest.config().dimension(), check))
        .transpose()?;
    let child_digest = match &body {
        Some(body) => body.child_digest(),
        None => {
            child_entries_digest_u128(children.iter().map(|(child_pk, model)| (*child_pk, model)))
                .to_be_bytes()
        }
    };
    let (graph_epoch, graph_edits) = if graph.is_some() {
        (1_u64, u64::from(count))
    } else {
        (0_u64, 0_u64)
    };
    let header = PartitionHeader::new_internal(
        level,
        count,
        1,
        parent_hint,
        PartitionTransition::Ready,
        u64::from(count),
        graph_epoch,
        graph_edits,
        child_digest,
    )?;

    let mut acc = KvAccumulator::default();
    acc.push_encoded(
        codec,
        hard_limits,
        LogicalKey::Header {
            index: index_id,
            tree_key: tree_key.clone(),
            partition,
        },
        PersistentValue::PartitionHeader(StoredHeader::Internal(header)),
    )?;

    let edge_def_digest = if partition != PartitionKey::INITIAL_ROOT {
        ConservationDigest::from_edge(
            tree_key.as_bytes(),
            partition,
            centroid.code().code_ref(),
            centroid.dispersion(),
        )
    } else {
        ConservationDigest::ZERO
    };

    let mut edge_ref_digest = ConservationDigest::ZERO;
    for (child_pk, child_centroid) in children {
        edge_ref_digest.add_assign(ConservationDigest::from_edge(
            tree_key.as_bytes(),
            child_pk,
            child_centroid.code().code_ref(),
            child_centroid.dispersion(),
        ));
        acc.push_encoded(
            codec,
            hard_limits,
            LogicalKey::ChildEntry {
                index: index_id,
                tree_key: tree_key.clone(),
                partition,
                child: child_pk,
            },
            PersistentValue::ChildEntry(ChildEntry::from_centroid(child_centroid)),
        )?;
    }

    if let (Some(local_graph), Some(body)) = (graph, body) {
        let records = build_graph(local_graph, header, &body)?;
        acc.push_encoded(
            codec,
            hard_limits,
            LogicalKey::GraphDescriptor {
                index: index_id,
                tree_key: tree_key.clone(),
                partition,
            },
            PersistentValue::GraphDescriptor(records.descriptor.clone()),
        )?;
        for (chunk, value) in records.chunks() {
            check()?;
            acc.push_encoded(
                codec,
                hard_limits,
                LogicalKey::GraphChunk {
                    index: index_id,
                    tree_key: tree_key.clone(),
                    partition,
                    chunk,
                },
                PersistentValue::GraphChunk(value),
            )?;
        }
    }

    debug_assert!(acc.kvs.windows(2).all(|w| w[0].0 < w[1].0));
    Ok(EncodedInternalPartition {
        kvs: acc.kvs,
        edge_def_digest,
        edge_ref_digest,
    })
}
