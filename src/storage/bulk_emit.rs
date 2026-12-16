//! Canonical serving KV encoders and budget-sized streaming chunk buffers for Bulk Build.
//!
//! Owns every raw serving [`LogicalKey`] composition, serving value codec,
//! `LeafCounter` family ordering, `PartitionHeader::child_digest` computation,
//! transaction-budget KV chunking, and Bulk Build [`MultisetDigest`] calculation so
//! `src/bulk/` never imports raw logical keys or serving header/counter/digest layouts.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Record, Result, TreeId};
use crate::search::rabitq::{CentroidFormat, CodeRef, LeafCenter, ValidatedRaBitQ};
use crate::storage::backend::{AdmissionBudget, HardLimits};
use crate::storage::digest::{Domain, MultisetDigest};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::logical_keys::{
    KIND_LEAF_COUNTER, KIND_PARTITION, KIND_TREE_MANIFEST, KIND_TREE_REVERSE, index_key_family,
};
use crate::storage::operations::{MAX_TXN_AFFECTED_BYTES, mutation_affected_bytes};
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafCenterValue, LeafCounter, LeafHeader, OPAQUE_PAYLOAD_HEADER_LEN,
    PartitionCentroid, PartitionHeader, PartitionTransition, PersistentValue, RecordLocation,
    StoredHeader, TreeManifest, TreeReverse, ValueCodec, child_entries_digest, source,
};

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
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

fn push_raw_checked(
    kvs: &mut Vec<(Bytes, Bytes)>,
    limits: HardLimits,
    key: Vec<u8>,
    val: Bytes,
) -> Result<()> {
    if key.len() > limits.max_key_bytes || val.len() > limits.max_value_bytes {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    kvs.push((Bytes::from(key), val));
    Ok(())
}

/// Baseline affected-data byte allowance reserved for a fenced Bulk Build transaction's
/// conflict-protected `(Manifest, BuildState)` reads and metadata overhead.
const fn base_txn_affected_bytes(budget: AdmissionBudget) -> usize {
    5_usize
        .saturating_mul(32_usize.saturating_add(budget.mutation_key_overhead_bytes))
        .saturating_mul(3)
        .saturating_add(512)
}

/// Transaction-sized strictly-sorted KV stream shared by Bulk Build unit emission and
/// sorted-batch streaming.
///
/// Flushes *before* appending any KV that would exceed `budget` (`max_mutations`,
/// `max_mutation_bytes`, `mutation_key_overhead_bytes`) or [`MAX_TXN_AFFECTED_BYTES`], so
/// every flushed chunk is tightly packed and ready to commit without re-splitting. Fails
/// closed with `Corruption` on out-of-order keys (including across flush boundaries) or
/// wrong logical key family, and with `LimitExceeded` when a single KV exceeds transaction
/// limits.
#[must_use]
pub(crate) struct ChunkBuffer {
    budget: AdmissionBudget,
    family_tag: Option<u8>,
    base_affected: usize,
    kvs: Vec<(Bytes, Bytes)>,
    bytes: usize,
    affected: usize,
    /// Last key emitted in the previous flush; compared in O(1) when `kvs` is empty.
    prev_flushed_key: Option<Bytes>,
}

impl ChunkBuffer {
    fn new(budget: AdmissionBudget, family_tag: Option<u8>) -> Result<Self> {
        if budget.max_mutations == 0 || budget.max_mutation_bytes == 0 {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let base_affected = base_txn_affected_bytes(budget);
        Ok(Self {
            budget,
            family_tag,
            base_affected,
            kvs: Vec::new(),
            bytes: 0,
            affected: base_affected,
            prev_flushed_key: None,
        })
    }

    fn for_family(budget: AdmissionBudget, family_tag: u8) -> Result<Self> {
        Self::new(budget, Some(family_tag))
    }

    /// Creates a chunk buffer accepting any strictly ascending serving keys (for example
    /// `EmitTreeTop`'s `TreeManifest < TreeReverse < Partition` stream).
    pub(crate) fn unbounded_family(budget: AdmissionBudget) -> Result<Self> {
        Self::new(budget, None)
    }

    fn validate_and_measure(&self, key: &[u8], val: &[u8]) -> Result<(usize, usize)> {
        if let Some(expected_tag) = self.family_tag
            && index_key_family(key) != Some(expected_tag)
        {
            return Err(corrupt());
        }
        let prev = self
            .kvs
            .last()
            .map(|(k, _)| k.as_ref())
            .or(self.prev_flushed_key.as_deref());
        if prev.is_some_and(|p| p >= key) {
            return Err(corrupt());
        }
        let item_bytes = key
            .len()
            .checked_add(val.len())
            .and_then(|n| n.checked_add(self.budget.mutation_key_overhead_bytes))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let item_affected = mutation_affected_bytes(
            key.len(),
            val.len(),
            self.budget.mutation_key_overhead_bytes,
        )?;
        if item_bytes > self.budget.max_mutation_bytes
            || self
                .base_affected
                .checked_add(item_affected)
                .is_none_or(|tot| tot > MAX_TXN_AFFECTED_BYTES)
        {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok((item_bytes, item_affected))
    }

    fn would_overflow(&self, item_bytes: usize, item_affected: usize) -> bool {
        !self.kvs.is_empty()
            && (self.kvs.len() >= self.budget.max_mutations
                || self
                    .bytes
                    .checked_add(item_bytes)
                    .is_none_or(|n| n > self.budget.max_mutation_bytes)
                || self
                    .affected
                    .checked_add(item_affected)
                    .is_none_or(|n| n > MAX_TXN_AFFECTED_BYTES))
    }

    fn flush_current(
        &mut self,
        flush: &mut impl FnMut(Vec<(Bytes, Bytes)>) -> Result<()>,
    ) -> Result<()> {
        if self.kvs.is_empty() {
            return Ok(());
        }
        let last_key = self.kvs.last().map(|(k, _)| k.clone());
        let chunk = std::mem::take(&mut self.kvs);
        self.bytes = 0;
        self.affected = self.base_affected;
        self.prev_flushed_key = last_key;
        flush(chunk)
    }

    /// Validates `(key, val)`, flushes the current chunk first if appending would overflow
    /// the transaction budget, and appends `(key, val)`.
    pub(crate) fn push(
        &mut self,
        key: Bytes,
        val: Bytes,
        flush: &mut impl FnMut(Vec<(Bytes, Bytes)>) -> Result<()>,
    ) -> Result<()> {
        let (item_bytes, item_affected) = self.validate_and_measure(&key, &val)?;
        if self.would_overflow(item_bytes, item_affected) {
            let next_cap = self.kvs.len();
            self.flush_current(flush)?;
            self.kvs.reserve_exact(next_cap);
        }
        self.bytes += item_bytes;
        self.affected += item_affected;
        self.kvs.push((key, val));
        Ok(())
    }

    /// Flushes any buffered tail chunk.
    pub(crate) fn finish(
        mut self,
        flush: &mut impl FnMut(Vec<(Bytes, Bytes)>) -> Result<()>,
    ) -> Result<()> {
        self.flush_current(flush)
    }
}

/// Streams one strictly ascending KV sequence in tightly packed transaction-budget chunks,
/// forwarding `kvs` zero-copy when the whole batch fits one transaction.
pub(crate) fn stream_sorted_kvs(
    kvs: Vec<(Bytes, Bytes)>,
    budget: AdmissionBudget,
    flush: &mut impl FnMut(Vec<(Bytes, Bytes)>) -> Result<()>,
) -> Result<()> {
    if kvs.is_empty() {
        return Ok(());
    }
    if budget.max_mutations == 0 || budget.max_mutation_bytes == 0 {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    let base_affected = base_txn_affected_bytes(budget);
    let mut fits_one = kvs.len() <= budget.max_mutations;
    if fits_one {
        let mut bytes = 0_usize;
        let mut affected = base_affected;
        let mut prev: Option<&[u8]> = None;
        for (k, v) in &kvs {
            if prev.is_some_and(|p| p >= k.as_ref()) {
                return Err(corrupt());
            }
            prev = Some(k.as_ref());
            let item_bytes = k
                .len()
                .checked_add(v.len())
                .and_then(|n| n.checked_add(budget.mutation_key_overhead_bytes))
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            let item_affected =
                mutation_affected_bytes(k.len(), v.len(), budget.mutation_key_overhead_bytes)?;
            if item_bytes > budget.max_mutation_bytes
                || base_affected
                    .checked_add(item_affected)
                    .is_none_or(|tot| tot > MAX_TXN_AFFECTED_BYTES)
            {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            match (
                bytes.checked_add(item_bytes),
                affected.checked_add(item_affected),
            ) {
                (Some(b), Some(a))
                    if b <= budget.max_mutation_bytes && a <= MAX_TXN_AFFECTED_BYTES =>
                {
                    bytes = b;
                    affected = a;
                }
                _ => {
                    fits_one = false;
                    break;
                }
            }
        }
    }
    if fits_one {
        return flush(kvs);
    }
    let mut buf = ChunkBuffer::unbounded_family(budget)?;
    for (k, v) in kvs {
        buf.push(k, v, flush)?;
    }
    buf.finish(flush)
}

/// Flushes remaining partial tails from disjoint ascending key families
/// (`LeafCounter 0x02 < TreeManifest 0x03 < TreeReverse 0x04 < Partition 0x05`) by greedily
/// coalescing whole tails only when combining them fits one transaction budget (actually
/// saving a commit), otherwise emitting each tail zero-copy without widening key-family
/// ranges.
fn flush_tails_coalesced(
    tails: impl IntoIterator<Item = ChunkBuffer>,
    flush: &mut impl FnMut(Vec<(Bytes, Bytes)>) -> Result<()>,
) -> Result<()> {
    let mut acc: Option<ChunkBuffer> = None;
    for tail in tails {
        if tail.kvs.is_empty() {
            continue;
        }
        match acc.as_mut() {
            None => acc = Some(tail),
            Some(cur) => {
                let last = cur.kvs.last().expect("non-empty").0.as_ref();
                let first = tail.kvs[0].0.as_ref();
                if last >= first {
                    return Err(corrupt());
                }
                let extra_affected = tail.affected.saturating_sub(tail.base_affected);
                let fits = cur.kvs.len().saturating_add(tail.kvs.len()) <= cur.budget.max_mutations
                    && cur
                        .bytes
                        .checked_add(tail.bytes)
                        .is_some_and(|b| b <= cur.budget.max_mutation_bytes)
                    && cur
                        .affected
                        .checked_add(extra_affected)
                        .is_some_and(|a| a <= MAX_TXN_AFFECTED_BYTES);
                if fits {
                    cur.bytes += tail.bytes;
                    cur.affected += extra_affected;
                    cur.kvs.extend(tail.kvs);
                } else {
                    let prev = acc.replace(tail).expect("occupied");
                    flush(prev.kvs)?;
                }
            }
        }
    }
    if let Some(last) = acc {
        flush(last.kvs)?;
    }
    Ok(())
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
    let mut kvs = Vec::with_capacity(entries.len() * 3);
    let mut prev_id: Option<Bytes> = None;

    for (rank, entry) in entries.into_iter().enumerate() {
        if rank.is_multiple_of(512) {
            check()?;
        }
        if prev_id.as_ref().is_some_and(|prev| prev >= &entry.id) {
            return Err(corrupt());
        }
        prev_id = Some(entry.id.clone());

        location_digest +=
            membership_digest(entry.tree_id, entry.leaf, &entry.id, &entry.fields_bytes);
        push_raw_checked(
            &mut kvs,
            hard_limits,
            keys::record_key(index_id, &entry.id)?,
            entry.record_bytes,
        )?;
        kvs.push(encode_kv(
            codec,
            hard_limits,
            LogicalKey::Location {
                index: index_id,
                id: entry.id.clone(),
            },
            PersistentValue::RecordLocation(RecordLocation::new(entry.tree_id, entry.leaf)),
        )?);
        if let Some(pay_bytes) = entry.payload_bytes {
            push_raw_checked(
                &mut kvs,
                hard_limits,
                keys::payload_key(index_id, &entry.id)?,
                pay_bytes,
            )?;
        }
    }
    debug_assert!(kvs.windows(2).all(|w| w[0].0 < w[1].0));
    Ok((kvs, location_digest))
}

/// Hierarchy placement for one Leaf Partition streamed by [`LeafBatchEmitter`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LeafAssignment {
    pub tree_id: TreeId,
    pub partition_key: PartitionKey,
    pub parent_hint: Option<PartitionKey>,
    pub is_single_leaf_root: bool,
}

/// Counts and conservation digests accumulated by a streaming [`LeafBatchEmitter`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct LeafBatchSummary {
    pub records: u64,
    pub membership_digest: MultisetDigest,
    pub edge_def_digest: MultisetDigest,
}

/// Streaming encoder for one Coarse Shard's partitions and optional tree directory rows.
///
/// Streams partition body KVs (`0x05`: `Header < LeafCenter < LeafEntry`, plus optional
/// interleaved internal partitions in strictly ascending order), `LeafCounter` (`0x02`),
/// and optional `TreeManifest` (`0x03`) / `TreeReverse` (`0x04`) KVs through separate
/// transaction-budget [`ChunkBuffer`]s, so every flushed batch is tightly packed to
/// `AdmissionBudget` without re-splitting. At completion, remaining partial tails coalesce
/// greedily in ascending family order (`0x02 < 0x03 < 0x04 < 0x05`) only when combining
/// them saves a commit.
#[must_use]
pub(crate) struct LeafBatchEmitter<'a> {
    manifest: &'a IndexManifest,
    codec: ValueCodec<'a>,
    hard_limits: HardLimits,
    records: u64,
    counters: ChunkBuffer,
    manifests: ChunkBuffer,
    reverses: ChunkBuffer,
    bodies: ChunkBuffer,
    membership_digest: MultisetDigest,
    edge_def_digest: MultisetDigest,
}

impl<'a> LeafBatchEmitter<'a> {
    /// Creates an empty streaming emitter sized to `budget` and checked against `hard_limits`.
    pub(crate) fn new(
        manifest: &'a IndexManifest,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
    ) -> Result<Self> {
        Ok(Self {
            manifest,
            codec: ValueCodec::for_index(manifest),
            hard_limits,
            records: 0,
            counters: ChunkBuffer::for_family(budget, KIND_LEAF_COUNTER)?,
            manifests: ChunkBuffer::for_family(budget, KIND_TREE_MANIFEST)?,
            reverses: ChunkBuffer::for_family(budget, KIND_TREE_REVERSE)?,
            bodies: ChunkBuffer::for_family(budget, KIND_PARTITION)?,
            membership_digest: MultisetDigest::ZERO,
            edge_def_digest: MultisetDigest::ZERO,
        })
    }

    /// Streams one `SelfContained` tree's pre-encoded `TreeManifest` (`0x03`) and
    /// `TreeReverse` (`0x04`) KVs in ascending `tree_key` / `tree_id` order.
    pub(crate) fn push_tree_directory(
        &mut self,
        manifest_kv: (Bytes, Bytes),
        reverse_kv: (Bytes, Bytes),
        flush: &mut impl FnMut(Vec<(Bytes, Bytes)>) -> Result<()>,
    ) -> Result<()> {
        self.manifests.push(manifest_kv.0, manifest_kv.1, flush)?;
        self.reverses.push(reverse_kv.0, reverse_kv.1, flush)
    }

    /// Streams one Leaf Partition (`Header`, `LeafCenter`, `LeafEntry`s, and `LeafCounter`),
    /// flushing full single-family transaction chunks to `flush` before the buffer would
    /// overflow `budget`.
    ///
    /// Leaves must be pushed in strict ascending `(tree_id, partition_key)` order, and
    /// `entries` must yield `(id, rotated_vector, row_fields)` in ascending Record-ID order,
    /// where `row_fields` are validated [`source::encode_leaf_row_fields`] bytes copied into
    /// each `LeafEntry` undecoded; a repeated Record ID fails with `RecordAlreadyExists`.
    pub(crate) fn push_leaf<'r>(
        &mut self,
        target: LeafAssignment,
        center: &LeafCenter,
        routing_centroid: &PartitionCentroid,
        entries: impl IntoIterator<Item = (&'r Bytes, &'r [f32], &'r Bytes)>,
        check: &(dyn Fn() -> Result<()> + Sync),
        flush: &mut impl FnMut(Vec<(Bytes, Bytes)>) -> Result<()>,
    ) -> Result<()> {
        let index_id = self.manifest.logical_index_id();
        let dim = self.manifest.config().dimension();
        if center.dimension() != dim
            || routing_centroid.dimension() != dim
            || routing_centroid.format() != CentroidFormat::for_child_level(dim, 2)
        {
            return Err(Error::invalid_argument());
        }

        let (header_k, header_v) = encode_kv(
            self.codec,
            self.hard_limits,
            LogicalKey::Header {
                index: index_id,
                tree_id: target.tree_id,
                partition: target.partition_key,
            },
            PersistentValue::PartitionHeader(StoredHeader::Leaf(LeafHeader::new(
                target.parent_hint,
                PartitionTransition::Ready,
            )?)),
        )?;
        let (center_k, center_v) = encode_kv(
            self.codec,
            self.hard_limits,
            LogicalKey::LeafCenter {
                index: index_id,
                tree_id: target.tree_id,
                partition: target.partition_key,
            },
            PersistentValue::LeafCenter(LeafCenterValue::new(center.clone())),
        )?;
        self.bodies.push(header_k, header_v, flush)?;
        self.bodies.push(center_k, center_v, flush)?;

        let mut count = 0_u32;
        let mut previous_id: Option<&Bytes> = None;
        for (id, vector, row_fields) in entries {
            if count.is_multiple_of(256) {
                check()?;
            }
            // Staged input may repeat a Record ID; a repeat inside one leaf is
            // rejected here, and repeats across leaves by the Records units.
            match previous_id.map(|previous| previous.cmp(id)) {
                Some(std::cmp::Ordering::Equal) => {
                    return Err(Error::new(ErrorKind::RecordAlreadyExists));
                }
                Some(std::cmp::Ordering::Greater) => return Err(corrupt()),
                _ => previous_id = Some(id),
            }
            count = count
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            let rabitq = ValidatedRaBitQ::encode(vector, center)?;
            let key = keys::leaf_entry_key(index_id, target.tree_id, target.partition_key, id)?;
            let val = source::leaf_entry_value(row_fields, rabitq.as_bytes())?;
            if key.len() > self.hard_limits.max_key_bytes
                || val.len() > self.hard_limits.max_value_bytes
            {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            self.bodies.push(Bytes::from(key), val, flush)?;
            let fields_bytes = row_fields.get(1..).unwrap_or_default();
            self.membership_digest +=
                membership_digest(target.tree_id, target.partition_key, id, fields_bytes);
        }

        let (counter_k, counter_v) = encode_kv(
            self.codec,
            self.hard_limits,
            LogicalKey::LeafCounter {
                index: index_id,
                tree_id: target.tree_id,
                partition: target.partition_key,
            },
            PersistentValue::LeafCounter(LeafCounter::new(u64::from(count), 1)),
        )?;
        self.counters.push(counter_k, counter_v, flush)?;

        self.records = self
            .records
            .checked_add(u64::from(count))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        if !target.is_single_leaf_root {
            self.edge_def_digest += edge_digest(
                target.tree_id,
                target.partition_key,
                routing_centroid.code().code_ref(),
                routing_centroid.dispersion(),
            );
        }
        Ok(())
    }

    /// Streams pre-encoded partition body KVs (`0x05`) belonging to the same ascending
    /// `(tree_id, partition)` sequence (such as internal partitions interleaved around a
    /// tree's leaves) through the body chunk buffer.
    pub(crate) fn push_body_kvs(
        &mut self,
        kvs: Vec<(Bytes, Bytes)>,
        flush: &mut impl FnMut(Vec<(Bytes, Bytes)>) -> Result<()>,
    ) -> Result<()> {
        for (k, v) in kvs {
            self.bodies.push(k, v, flush)?;
        }
        Ok(())
    }

    /// Flushes remaining `LeafCounter` (`0x02`), `TreeManifest` (`0x03`), `TreeReverse`
    /// (`0x04`), and partition body (`0x05`) tails in strict ascending family order,
    /// coalescing whole tails only when combining them saves a commit.
    pub(crate) fn finish(
        self,
        flush: &mut impl FnMut(Vec<(Bytes, Bytes)>) -> Result<()>,
    ) -> Result<LeafBatchSummary> {
        let summary = LeafBatchSummary {
            records: self.records,
            membership_digest: self.membership_digest,
            edge_def_digest: self.edge_def_digest,
        };
        flush_tails_coalesced(
            [self.counters, self.manifests, self.reverses, self.bodies],
            flush,
        )?;
        Ok(summary)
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
    let dim = manifest.config().dimension();
    let expected_self_format = CentroidFormat::for_child_level(dim, level.saturating_add(1));
    let expected_child_format = CentroidFormat::for_child_level(dim, level);
    if centroid.dimension() != dim
        || centroid.format() != expected_self_format
        || children
            .iter()
            .any(|(_, c)| c.dimension() != dim || c.format() != expected_child_format)
    {
        return Err(Error::invalid_argument());
    }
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

    let mut kvs = Vec::with_capacity(children.len().saturating_add(1));
    kvs.push(encode_kv(
        codec,
        hard_limits,
        LogicalKey::Header {
            index: index_id,
            tree_id,
            partition,
        },
        PersistentValue::PartitionHeader(StoredHeader::Internal(header)),
    )?);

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
        kvs.push(encode_kv(
            codec,
            hard_limits,
            LogicalKey::ChildEntry {
                index: index_id,
                tree_id,
                partition,
                child: child_pk,
            },
            PersistentValue::ChildEntry(ChildEntry::from_centroid(child_centroid)),
        )?);
    }

    debug_assert!(kvs.windows(2).all(|w| w[0].0 < w[1].0));
    Ok(EncodedInternalPartition {
        kvs,
        edge_def_digest,
        edge_ref_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, FieldId, FieldSchema, IndexConfig, Metric};
    use crate::search::rabitq::CentroidCode;
    use crate::storage::test_support::test_manifest;

    fn test_hard_limits() -> HardLimits {
        HardLimits {
            max_key_bytes: 10_000,
            max_value_bytes: 100_000,
        }
    }

    fn test_budget(max_mutations: usize, max_mutation_bytes: usize) -> AdmissionBudget {
        AdmissionBudget {
            max_mutations,
            max_mutation_bytes,
            mutation_key_overhead_bytes: 16,
        }
    }

    /// Pins the element hashes of the Bulk Build conservation domains.
    #[test]
    fn bulk_digest_golden_values() {
        let code = CentroidCode::quantize_i8(&[1.0, 2.0]).unwrap();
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

        let c1 = CentroidCode::quantize_i8(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let c2 = CentroidCode::quantize_i8(&[1.0, 2.0, 3.0, 5.0]).unwrap();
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

    /// Streaming leaf emission packs chunks tightly to `AdmissionBudget` without mid-stream
    /// family mixing, enforces strict ascending order across flush boundaries, preserves exact
    /// counts and conservation digests, and keeps non-coalescable tails pure per family.
    #[test]
    fn leaf_batch_emitter_streams_budget_packed_runs_and_preserves_digests() {
        let manifest = test_manifest(7, IndexConfig::new(4, Metric::L2).unwrap(), [1; 32]);
        let limits = test_hard_limits();
        // Tight budget forces multiple mid-stream body flushes AND a mid-stream counter flush.
        let budget = test_budget(25, 16 * 1024);
        let tree_id = TreeId::new(1).unwrap();
        let center = LeafCenter::quantize(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        let centroid = PartitionCentroid::with_dispersion(&[1.0, 0.0, 0.0, 0.0], 0.25).unwrap();
        let vec = [1.0_f32, 0.25, -0.5, 0.75];
        let empty_fields = Bytes::new();
        let check = || Ok(());

        let mut emitter = LeafBatchEmitter::new(&manifest, limits, budget).unwrap();
        let mut mid_stream_chunks: Vec<Vec<(Bytes, Bytes)>> = Vec::new();
        let mut flush_mid = |chunk: Vec<(Bytes, Bytes)>| {
            assert!(!chunk.is_empty());
            assert!(chunk.len() <= budget.max_mutations);
            assert!(chunk.windows(2).all(|w| w[0].0 < w[1].0));
            let tag = index_key_family(&chunk[0].0).unwrap();
            assert!(
                chunk.iter().all(|(k, _)| index_key_family(k) == Some(tag)),
                "mid-stream chunk mixed key families"
            );
            mid_stream_chunks.push(chunk);
            Ok(())
        };

        let root_enc = encode_internal_partition(
            &manifest,
            tree_id,
            PartitionKey::INITIAL_ROOT,
            2,
            None,
            &centroid,
            vec![(PartitionKey::new(2).unwrap(), centroid.clone())],
            limits,
        )
        .unwrap();
        let root_kvs = root_enc.kvs.len() as u64;
        emitter.push_body_kvs(root_enc.kvs, &mut flush_mid).unwrap();

        // 30 leaves x (4 rows + 2 headers = 6 body KVs) + 2 root KVs = 182 body KVs
        // -> 7 full 25-KV body chunks + 7-KV body tail; 30 counters -> 1 full 25-KV counter chunk
        // + 5-KV counter tail. Tails (5 + 7 = 12 <= 25) coalesce into 1 tail chunk.
        let rows_per_leaf = 4_usize;
        let leaf_count = 30_u64;
        let mut expected_membership = MultisetDigest::ZERO;
        let mut expected_edge = MultisetDigest::ZERO;
        for leaf_idx in 0..leaf_count {
            let pk = PartitionKey::new(2 + leaf_idx).unwrap();
            let ids: Vec<Bytes> = (0..rows_per_leaf)
                .map(|r| Bytes::from(format!("l{leaf_idx:04}-r{r:04}")))
                .collect();
            for id in &ids {
                expected_membership += membership_digest(tree_id, pk, id, b"");
            }
            expected_edge += edge_digest(
                tree_id,
                pk,
                centroid.code().code_ref(),
                centroid.dispersion(),
            );
            emitter
                .push_leaf(
                    LeafAssignment {
                        tree_id,
                        partition_key: pk,
                        parent_hint: Some(PartitionKey::INITIAL_ROOT),
                        is_single_leaf_root: false,
                    },
                    &center,
                    &centroid,
                    ids.iter().map(|id| (id, vec.as_slice(), &empty_fields)),
                    &check,
                    &mut flush_mid,
                )
                .unwrap();
        }

        let body_mid: Vec<_> = mid_stream_chunks
            .iter()
            .filter(|c| index_key_family(&c[0].0) == Some(KIND_PARTITION))
            .collect();
        let counter_mid: Vec<_> = mid_stream_chunks
            .iter()
            .filter(|c| index_key_family(&c[0].0) == Some(KIND_LEAF_COUNTER))
            .collect();
        assert_eq!(body_mid.len(), 7);
        assert_eq!(counter_mid.len(), 1);
        assert_eq!(counter_mid[0].len(), budget.max_mutations);
        assert!(
            body_mid
                .windows(2)
                .all(|w| w[0].last().unwrap().0 < w[1][0].0)
        );
        // After the first overflow flush, subsequent full body chunks are sized with exact
        // capacity so queued chunks carry zero wasted Vec slack.
        assert_eq!(body_mid[1].capacity(), budget.max_mutations);

        let mut tail_chunks: Vec<Vec<(Bytes, Bytes)>> = Vec::new();
        let summary = emitter
            .finish(&mut |chunk| {
                assert!(!chunk.is_empty());
                assert!(chunk.len() <= budget.max_mutations);
                assert!(chunk.windows(2).all(|w| w[0].0 < w[1].0));
                tail_chunks.push(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(tail_chunks.len(), 1);
        assert_eq!(tail_chunks[0].len(), 12);

        let total_kvs: u64 = mid_stream_chunks
            .iter()
            .chain(&tail_chunks)
            .map(|c| c.len() as u64)
            .sum();
        assert_eq!(summary.records, leaf_count * rows_per_leaf as u64);
        assert_eq!(summary.membership_digest, expected_membership);
        assert_eq!(summary.edge_def_digest, expected_edge);
        assert_eq!(
            total_kvs,
            root_kvs + leaf_count * (rows_per_leaf as u64 + 3)
        );

        // When tails exceed one chunk (`16 counters + 18 bodies = 34 > 25`), greedy coalescing
        // keeps both tails separate and single-family rather than mixing for 0 saved commits.
        let mut unmerged_emitter = LeafBatchEmitter::new(&manifest, limits, budget).unwrap();
        for leaf_idx in 0..16_u64 {
            let pk = PartitionKey::new(2 + leaf_idx).unwrap();
            let ids: Vec<Bytes> = (0..4_usize)
                .map(|r| Bytes::from(format!("u{leaf_idx:04}-r{r:04}")))
                .collect();
            unmerged_emitter
                .push_leaf(
                    LeafAssignment {
                        tree_id,
                        partition_key: pk,
                        parent_hint: Some(PartitionKey::INITIAL_ROOT),
                        is_single_leaf_root: false,
                    },
                    &center,
                    &centroid,
                    ids.iter().map(|id| (id, vec.as_slice(), &empty_fields)),
                    &check,
                    &mut |_| Ok(()),
                )
                .unwrap();
        }
        let mut unmerged_tails: Vec<Vec<(Bytes, Bytes)>> = Vec::new();
        unmerged_emitter
            .finish(&mut |chunk| {
                unmerged_tails.push(chunk);
                Ok(())
            })
            .unwrap();
        // 16 * 6 = 96 body KVs -> 3 full 25-KV chunks + 21-KV body tail; 16 counters + 21 bodies > 25.
        assert_eq!(unmerged_tails.len(), 2);
        assert_eq!(unmerged_tails[0].len(), 16);
        assert_eq!(unmerged_tails[1].len(), 21);
        assert!(
            unmerged_tails[0]
                .iter()
                .all(|(k, _)| index_key_family(k) == Some(KIND_LEAF_COUNTER))
        );
        assert!(
            unmerged_tails[1]
                .iter()
                .all(|(k, _)| index_key_family(k) == Some(KIND_PARTITION))
        );
    }

    /// Small `SelfContained` shards coalesce `LeafCounter`, `TreeManifest`, `TreeReverse`,
    /// and partition body tails into a single sorted chunk on `finish`, and single-leaf roots
    /// emit zero `edge_def_digest`.
    #[test]
    fn small_self_contained_shard_coalesces_all_four_families_into_one_chunk() {
        let multi_tree_config = IndexConfig::new(4, Metric::L2)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
            .unwrap()
            .with_tree_key_fields(vec![FieldId(0)])
            .unwrap();
        let manifest = test_manifest(8, multi_tree_config, [2; 32]);
        let limits = test_hard_limits();
        let budget = test_budget(5_000, 4 * 1024 * 1024);
        let center = LeafCenter::quantize(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        let centroid = PartitionCentroid::new(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        let vec = [1.0_f32, 0.25, -0.5, 0.75];
        let empty_fields = Bytes::new();
        let check = || Ok(());

        let mut emitter = LeafBatchEmitter::new(&manifest, limits, budget).unwrap();
        let mut chunks: Vec<Vec<(Bytes, Bytes)>> = Vec::new();
        let one_id = Bytes::from_static(b"only");
        let mut expected_membership = MultisetDigest::ZERO;
        for i in 0..8_u64 {
            let tid = TreeId::new(100 + i).unwrap();
            let tk = TreeKey::encode(
                &[DataType::String],
                &[crate::api::Value::string(format!("t{i:02}")).unwrap()],
            )
            .unwrap();
            let manifest_kv =
                encode_tree_manifest(&manifest, &tk, tid, limits, PartitionKey::INITIAL_ROOT)
                    .unwrap();
            let reverse_kv = encode_tree_reverse(&manifest, tid, &tk, limits).unwrap();
            let mut push_chunk = |chunk| {
                chunks.push(chunk);
                Ok(())
            };
            emitter
                .push_tree_directory(manifest_kv, reverse_kv, &mut push_chunk)
                .unwrap();
            expected_membership += membership_digest(tid, PartitionKey::INITIAL_ROOT, &one_id, b"");
            emitter
                .push_leaf(
                    LeafAssignment {
                        tree_id: tid,
                        partition_key: PartitionKey::INITIAL_ROOT,
                        parent_hint: None,
                        is_single_leaf_root: true,
                    },
                    &center,
                    &centroid,
                    std::iter::once((&one_id, vec.as_slice(), &empty_fields)),
                    &check,
                    &mut push_chunk,
                )
                .unwrap();
        }
        assert!(chunks.is_empty());
        let summary = emitter
            .finish(&mut |chunk| {
                chunks.push(chunk);
                Ok(())
            })
            .unwrap();

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 8 * 6);
        assert!(chunks[0].windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(summary.records, 8);
        assert_eq!(summary.membership_digest, expected_membership);
        assert_eq!(summary.edge_def_digest, MultisetDigest::ZERO);
    }

    /// `ChunkBuffer`, `stream_sorted_kvs`, and `LeafBatchEmitter` enforce byte limits,
    /// `MAX_TXN_AFFECTED_BYTES`, `HardLimits`, strict key ordering (including after flush
    /// errors), single-family membership, and intra-leaf duplicate rejection.
    #[test]
    fn chunk_buffer_and_leaf_emitter_fail_closed_on_bounds_order_family_and_duplicates() {
        let manifest = test_manifest(9, IndexConfig::new(4, Metric::L2).unwrap(), [3; 32]);
        let limits = test_hard_limits();
        let idx = manifest.logical_index_id();
        let tid = TreeId::INITIAL;

        // Zero budget fails closed with `LimitExceeded`.
        assert_eq!(
            ChunkBuffer::unbounded_family(test_budget(0, 1024))
                .err()
                .unwrap()
                .kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            ChunkBuffer::unbounded_family(test_budget(10, 0))
                .err()
                .unwrap()
                .kind(),
            ErrorKind::LimitExceeded
        );

        // Byte-bound flush: each counter KV is 42B + 16B overhead = 58B; 90B cap forces
        // 1 KV per chunk while enforcing strict key order and single-family membership.
        let mut buf = ChunkBuffer::for_family(test_budget(100, 90), KIND_LEAF_COUNTER).unwrap();
        let mut flushed = Vec::new();
        let k1 = Bytes::from(
            keys::encode_key(&LogicalKey::LeafCounter {
                index: idx,
                tree_id: tid,
                partition: PartitionKey::new(2).unwrap(),
            })
            .unwrap(),
        );
        let k2 = Bytes::from(
            keys::encode_key(&LogicalKey::LeafCounter {
                index: idx,
                tree_id: tid,
                partition: PartitionKey::new(3).unwrap(),
            })
            .unwrap(),
        );
        let v = Bytes::from_static(&[0_u8; 16]);
        buf.push(k1.clone(), v.clone(), &mut |c| {
            flushed.push(c);
            Ok(())
        })
        .unwrap();
        buf.push(k2.clone(), v.clone(), &mut |c| {
            flushed.push(c);
            Ok(())
        })
        .unwrap();
        assert_eq!(flushed.len(), 1);
        assert_eq!(
            buf.push(k1.clone(), v.clone(), &mut |_| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            buf.push(k2, v.clone(), &mut |_| Ok(())).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        let wrong_family = Bytes::from(
            keys::encode_key(&LogicalKey::Header {
                index: idx,
                tree_id: tid,
                partition: PartitionKey::new(4).unwrap(),
            })
            .unwrap(),
        );
        assert_eq!(
            buf.push(wrong_family, v.clone(), &mut |_| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        // Single KV larger than `max_mutation_bytes` fails closed with `LimitExceeded`.
        let k_big = Bytes::from(
            keys::encode_key(&LogicalKey::LeafCounter {
                index: idx,
                tree_id: tid,
                partition: PartitionKey::new(5).unwrap(),
            })
            .unwrap(),
        );
        assert_eq!(
            buf.push(k_big, Bytes::from(vec![0_u8; 80]), &mut |_| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
        buf.finish(&mut |c| {
            flushed.push(c);
            Ok(())
        })
        .unwrap();
        assert_eq!(flushed.len(), 2);

        // `MAX_TXN_AFFECTED_BYTES` flushes even when `max_mutations` and `max_mutation_bytes`
        // are both generous, and rejects a single KV exceeding `MAX_TXN_AFFECTED_BYTES`.
        let big_budget = test_budget(10_000, 32 * 1024 * 1024);
        let mut aff_buf = ChunkBuffer::unbounded_family(big_budget).unwrap();
        let half_val = Bytes::from(vec![0_u8; MAX_TXN_AFFECTED_BYTES / 2]);
        let mut aff_chunks = 0_usize;
        aff_buf
            .push(Bytes::from_static(b"a"), half_val.clone(), &mut |_| {
                aff_chunks += 1;
                Ok(())
            })
            .unwrap();
        aff_buf
            .push(Bytes::from_static(b"b"), half_val, &mut |_| {
                aff_chunks += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(aff_chunks, 1);
        assert_eq!(
            aff_buf
                .push(
                    Bytes::from_static(b"c"),
                    Bytes::from(vec![0_u8; MAX_TXN_AFFECTED_BYTES]),
                    &mut |_| Ok(())
                )
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
        aff_buf
            .finish(&mut |_| {
                aff_chunks += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(aff_chunks, 2);

        // `stream_sorted_kvs` forwards single-chunk batches directly and splits multi-chunk ones.
        let mut streamed = Vec::new();
        stream_sorted_kvs(
            vec![
                (Bytes::from_static(b"a"), Bytes::from_static(b"1")),
                (Bytes::from_static(b"b"), Bytes::from_static(b"2")),
            ],
            test_budget(10, 1024),
            &mut |c| {
                streamed.push(c);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(streamed.len(), 1);
        assert_eq!(streamed[0].len(), 2);

        // Even if a flush fails leaving `buf` empty, `prev_flushed_key` still rejects stale keys.
        let mut empty_after_err =
            ChunkBuffer::for_family(test_budget(1, 1024), KIND_LEAF_COUNTER).unwrap();
        let k3 = Bytes::from(
            keys::encode_key(&LogicalKey::LeafCounter {
                index: idx,
                tree_id: tid,
                partition: PartitionKey::new(6).unwrap(),
            })
            .unwrap(),
        );
        empty_after_err
            .push(k1.clone(), v.clone(), &mut |_| Ok(()))
            .unwrap();
        assert_eq!(
            empty_after_err
                .push(k3, v.clone(), &mut |_| Err(Error::new(ErrorKind::Other)))
                .unwrap_err()
                .kind(),
            ErrorKind::Other
        );
        assert_eq!(
            empty_after_err
                .push(k1, v, &mut |_| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        empty_after_err.finish(&mut |_| Ok(())).unwrap();

        // `HardLimits` violation on `LeafEntry` and duplicate Record ID inside one leaf fail closed.
        let center = LeafCenter::quantize(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        let centroid = PartitionCentroid::new(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        let vec = [1.0_f32, 0.25, -0.5, 0.75];
        let empty_fields = Bytes::new();
        let tight_limits = HardLimits {
            max_key_bytes: 32,
            max_value_bytes: 100_000,
        };
        let mut tight_emitter =
            LeafBatchEmitter::new(&manifest, tight_limits, test_budget(100, 1024 * 1024)).unwrap();
        let long_id = Bytes::from(vec![b'x'; 64]);
        let limit_err = tight_emitter
            .push_leaf(
                LeafAssignment {
                    tree_id: tid,
                    partition_key: PartitionKey::INITIAL_ROOT,
                    parent_hint: None,
                    is_single_leaf_root: true,
                },
                &center,
                &centroid,
                std::iter::once((&long_id, vec.as_slice(), &empty_fields)),
                &|| Ok(()),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert_eq!(limit_err.kind(), ErrorKind::LimitExceeded);

        let mut dup_emitter =
            LeafBatchEmitter::new(&manifest, limits, test_budget(100, 1024 * 1024)).unwrap();
        let dup_ids = [Bytes::from_static(b"dup"), Bytes::from_static(b"dup")];
        let dup_err = dup_emitter
            .push_leaf(
                LeafAssignment {
                    tree_id: tid,
                    partition_key: PartitionKey::INITIAL_ROOT,
                    parent_hint: None,
                    is_single_leaf_root: true,
                },
                &center,
                &centroid,
                dup_ids.iter().map(|id| (id, vec.as_slice(), &empty_fields)),
                &|| Ok(()),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert_eq!(dup_err.kind(), ErrorKind::RecordAlreadyExists);
    }
}
