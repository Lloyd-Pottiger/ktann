//! Canonical serving KV encoders and budget-sized streaming chunk buffers for Bulk Build.
//!
//! Owns every raw serving [`LogicalKey`] composition, serving value codec,
//! `LeafCounter` family ordering, `PartitionHeader::child_digest` computation,
//! transaction-budget KV chunking, and Bulk Build [`MultisetDigest`] calculation so
//! `src/bulk/` never imports raw logical keys or serving header/counter/digest layouts.

use bytes::{BufMut, Bytes, BytesMut};

use crate::api::{Error, ErrorKind, PartitionKey, Record, Result, TreeId};
use crate::search::rabitq::{CentroidFormat, CodeRef, LeafCenter, ValidatedRaBitQ};
use crate::storage::backend::{AdmissionBudget, Backend, BulkRunWriter, HardLimits};
use crate::storage::digest::{Domain, MultisetDigest};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::logical_keys::{
    KIND_LEAF_COUNTER, KIND_PARTITION, KIND_RECORD_GROUP, KIND_TREE_MANIFEST, KIND_TREE_REVERSE,
    RECORD_LOCATION, RECORD_PAYLOAD, index_key_family,
};
use crate::storage::operations::{MAX_TXN_AFFECTED_BYTES, mutation_affected_bytes};
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafCenterValue, LeafCounter, LeafHeader, OPAQUE_PAYLOAD_HEADER_LEN,
    PartitionCentroid, PartitionHeader, PartitionTransition, PersistentValue,
    RECORD_LOCATION_ENCODED_LEN, StoredHeader, TAG_RECORD_LOCATION, TreeManifest, TreeReverse,
    ValueCodec, child_entries_digest, source,
};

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

/// Baseline affected-data byte allowance reserved for a fenced Bulk Build transaction's
/// conflict-protected `(Manifest, BuildState, UnitAttempt)` reads and metadata overhead.
const fn base_txn_affected_bytes(budget: AdmissionBudget) -> usize {
    5_usize
        .saturating_mul(32_usize.saturating_add(budget.mutation_key_overhead_bytes))
        .saturating_mul(3)
        .saturating_add(512)
}

/// One flushed output of a streaming Bulk Build emitter: either a bounded
/// transaction chunk (`WriteTxn::put_sorted_run`) or a backend-staged
/// [`crate::storage::backend::BulkRun`] (`WriteTxn::ingest_bulk_run`).
pub(crate) enum EmittedBatch<R> {
    Chunk(Vec<(Bytes, Bytes)>),
    BulkRun(R),
}

enum BufferStorage<'b, B: Backend> {
    /// Initial single-chunk inline buffer (`<= effective_budget`).
    Inline {
        kvs: Vec<(Bytes, Bytes)>,
        bytes: usize,
        affected: usize,
        /// When `Some`, the first chunk overflow attempts to promote this
        /// family stream into a backend-staged [`BulkRunWriter`].
        bulk_backend: Option<&'b B>,
    },
    /// Streaming directly into a backend-staged bulk-run writer (e.g. SST).
    Bulk(B::BulkRunWriter<'b>),
}

fn push_bulk_kv<R>(
    writer: &mut impl BulkRunWriter<Run = R>,
    prev_flushed_key: &mut Option<Bytes>,
    key: Bytes,
    val: Bytes,
    flush: &mut impl FnMut(EmittedBatch<R>) -> Result<()>,
) -> Result<()> {
    let rolled = writer.push(&key, &val)?;
    *prev_flushed_key = Some(key);
    if let Some(run) = rolled {
        flush(EmittedBatch::BulkRun(run))?;
    }
    Ok(())
}

/// Transaction-sized strictly-sorted single-family KV stream shared by Bulk Build
/// partition/directory ([`TreeBatchEmitter`]) and record-group ([`RecordBatchEmitter`]) emission.
///
/// Buffers up to one transaction chunk inline (`budget` / [`MAX_TXN_AFFECTED_BYTES`]).
/// When `bulk_backend` is supplied and supports out-of-band bulk ingestion, the
/// first overflow promotes this family directly into a [`BulkRunWriter`] so
/// large families stream into SST files while small families (`<= 1` chunk)
/// stay inline and coalesce cleanly. Fails closed with `Corruption` on
/// out-of-order keys (including across flush/roll boundaries) or wrong logical
/// key family, and with `LimitExceeded` when a single KV exceeds transaction
/// limits.
#[must_use]
struct ChunkBuffer<'b, B: Backend> {
    budget: AdmissionBudget,
    family_tag: u8,
    base_affected: usize,
    storage: BufferStorage<'b, B>,
    pushed: u64,
    /// Last key emitted in the previous flush or bulk push; compared in O(1).
    prev_flushed_key: Option<Bytes>,
}

impl<'b, B: Backend> ChunkBuffer<'b, B> {
    fn for_family(
        budget: AdmissionBudget,
        family_tag: u8,
        bulk_backend: Option<&'b B>,
    ) -> Result<Self> {
        if budget.max_mutations == 0 || budget.max_mutation_bytes == 0 {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let base_affected = base_txn_affected_bytes(budget);
        Ok(Self {
            budget,
            family_tag,
            base_affected,
            storage: BufferStorage::Inline {
                kvs: Vec::new(),
                bytes: 0,
                affected: base_affected,
                bulk_backend,
            },
            pushed: 0,
            prev_flushed_key: None,
        })
    }

    fn validate_and_measure(&self, key: &[u8], val: &[u8]) -> Result<(usize, usize)> {
        if index_key_family(key) != Some(self.family_tag) {
            return Err(Error::corruption());
        }
        let prev = match &self.storage {
            BufferStorage::Inline { kvs, .. } => kvs
                .last()
                .map(|(k, _)| k.as_ref())
                .or(self.prev_flushed_key.as_deref()),
            BufferStorage::Bulk(_) => self.prev_flushed_key.as_deref(),
        };
        if prev.is_some_and(|p| p >= key) {
            return Err(Error::corruption());
        }
        if matches!(self.storage, BufferStorage::Bulk(_)) {
            // Once promoted to a `BulkRunWriter`, transaction chunk sizing and
            // affected-data accounting no longer apply; `HardLimits` are
            // enforced directly by the emitter and writer.
            return Ok((0, 0));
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

    /// Appends pre-validated `(key, val)` whose sizes were computed by
    /// [`Self::validate_and_measure`], flushing or promoting to a [`BulkRunWriter`]
    /// if the inline chunk would overflow.
    fn push_measured(
        &mut self,
        key: Bytes,
        val: Bytes,
        item_bytes: usize,
        item_affected: usize,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<()> {
        if let BufferStorage::Inline {
            kvs,
            bytes,
            affected,
            bulk_backend,
        } = &mut self.storage
        {
            let overflow = !kvs.is_empty()
                && (kvs.len() >= self.budget.max_mutations
                    || bytes
                        .checked_add(item_bytes)
                        .is_none_or(|n| n > self.budget.max_mutation_bytes)
                    || affected
                        .checked_add(item_affected)
                        .is_none_or(|n| n > MAX_TXN_AFFECTED_BYTES));
            if overflow {
                let promoted = match *bulk_backend {
                    Some(backend) => match backend.begin_bulk_run()? {
                        Some(writer) => Some(writer),
                        None => {
                            *bulk_backend = None;
                            None
                        }
                    },
                    None => None,
                };
                if let Some(mut writer) = promoted {
                    let prior = std::mem::take(kvs);
                    let mut prev_key = self.prev_flushed_key.take();
                    let drain = prior.into_iter().try_for_each(|(k, v)| {
                        push_bulk_kv(&mut writer, &mut prev_key, k, v, flush)
                    });
                    self.prev_flushed_key = prev_key;
                    self.storage = BufferStorage::Bulk(writer);
                    drain?;
                } else {
                    let next_cap = kvs.len();
                    let last_key = kvs.last().map(|(k, _)| k.clone());
                    let chunk = std::mem::take(kvs);
                    *bytes = 0;
                    *affected = self.base_affected;
                    self.prev_flushed_key = last_key;
                    flush(EmittedBatch::Chunk(chunk))?;
                    kvs.reserve_exact(next_cap);
                }
            }
        }
        match &mut self.storage {
            BufferStorage::Inline {
                kvs,
                bytes,
                affected,
                ..
            } => {
                *bytes += item_bytes;
                *affected += item_affected;
                self.pushed = self.pushed.checked_add(1).ok_or_else(Error::corruption)?;
                kvs.push((key, val));
                Ok(())
            }
            BufferStorage::Bulk(writer) => {
                push_bulk_kv(writer, &mut self.prev_flushed_key, key, val, flush)?;
                self.pushed = self.pushed.checked_add(1).ok_or_else(Error::corruption)?;
                Ok(())
            }
        }
    }

    /// Validates `(key, val)`, flushes or promotes if appending would overflow
    /// the transaction budget, and appends `(key, val)`.
    fn push(
        &mut self,
        key: Bytes,
        val: Bytes,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<()> {
        let (item_bytes, item_affected) = self.validate_and_measure(&key, &val)?;
        self.push_measured(key, val, item_bytes, item_affected, flush)
    }

    /// Flushes any buffered tail chunk or finalizes any active bulk-run writer.
    fn finish(self, flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>) -> Result<()> {
        match self.storage {
            BufferStorage::Inline { kvs, .. } => {
                if !kvs.is_empty() {
                    flush(EmittedBatch::Chunk(kvs))?;
                }
            }
            BufferStorage::Bulk(writer) => {
                if let Some(run) = writer.finish()? {
                    flush(EmittedBatch::BulkRun(run))?;
                }
            }
        }
        Ok(())
    }
}

/// Flushes remaining partial tails from disjoint ascending key families
/// (`LeafCounter < TreeManifest < TreeReverse < Partition`).
///
/// Inline tails coalesce greedily only when combining them fits one transaction
/// budget (saving a commit); families promoted to [`BulkRunWriter`] finalize
/// into [`EmittedBatch::BulkRun`]s directly.
fn flush_tails_coalesced<'b, B: Backend>(
    tails: impl IntoIterator<Item = ChunkBuffer<'b, B>>,
    flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
) -> Result<()> {
    struct InlineTail {
        budget: AdmissionBudget,
        base_affected: usize,
        kvs: Vec<(Bytes, Bytes)>,
        bytes: usize,
        affected: usize,
    }

    let mut acc: Option<InlineTail> = None;
    for tail in tails {
        match tail.storage {
            BufferStorage::Bulk(writer) => {
                if let Some(run) = writer.finish()? {
                    flush(EmittedBatch::BulkRun(run))?;
                }
            }
            BufferStorage::Inline {
                kvs,
                bytes,
                affected,
                ..
            } => {
                if kvs.is_empty() {
                    continue;
                }
                let next = InlineTail {
                    budget: tail.budget,
                    base_affected: tail.base_affected,
                    kvs,
                    bytes,
                    affected,
                };
                match acc.as_mut() {
                    None => acc = Some(next),
                    Some(cur) => {
                        let last = cur.kvs.last().expect("non-empty").0.as_ref();
                        let first = next.kvs[0].0.as_ref();
                        if last >= first {
                            return Err(Error::corruption());
                        }
                        let extra_affected = next.affected.saturating_sub(next.base_affected);
                        let fits = cur.kvs.len().saturating_add(next.kvs.len())
                            <= cur.budget.max_mutations
                            && cur
                                .bytes
                                .checked_add(next.bytes)
                                .is_some_and(|b| b <= cur.budget.max_mutation_bytes)
                            && cur
                                .affected
                                .checked_add(extra_affected)
                                .is_some_and(|a| a <= MAX_TXN_AFFECTED_BYTES);
                        if fits {
                            cur.bytes += next.bytes;
                            cur.affected += extra_affected;
                            cur.kvs.extend(next.kvs);
                        } else {
                            let prev = acc.replace(next).expect("occupied");
                            flush(EmittedBatch::Chunk(prev.kvs))?;
                        }
                    }
                }
            }
        }
    }
    if let Some(last) = acc {
        flush(EmittedBatch::Chunk(last.kvs))?;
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

/// Hashes one Bulk Build `(Tree ID, root Partition Key)` root binding. `TreeManifest` adds
/// this term and the emitted root `Header` subtracts it so `root_digest == ZERO` at
/// [`TreeBatchEmitter::finish`] proves every `TreeManifest` names an emitted root
/// `Header` and vice versa.
fn root_binding_digest(tree_id: TreeId, root: PartitionKey) -> MultisetDigest {
    MultisetDigest::element(Domain::BulkRoot, |e| {
        e.u64(tree_id.get()).u64(root.get());
    })
}

/// Validates that one validated source record's `Record`, optional `OpaquePayload`,
/// `TreeManifest`, and `TreeReverse` serving KVs fit `hard_limits`, failing fast
/// during Scatter before any Wave 0 partition emission. Returns the record's estimated
/// raw byte footprint (`id.len() + VectorRecord + optional OpaquePayload`), matching
/// [`source::estimated_record_bytes`].
pub(crate) fn validate_record_limits(
    manifest: &IndexManifest,
    hard_limits: HardLimits,
    record: &Record,
    tree_key: &TreeKey,
) -> Result<usize> {
    let id = record.id();
    let rec_val_len = source::encoded_vector_record_len(manifest.config(), record)?;
    let payload_val_len = record.payload().map_or(0, |payload| {
        payload.len().saturating_add(OPAQUE_PAYLOAD_HEADER_LEN)
    });
    // `Record`, `Location`, and `OpaquePayload` keys share one exact encoded length.
    if keys::location_key_len(id) > hard_limits.max_key_bytes
        || rec_val_len > hard_limits.max_value_bytes
        || RECORD_LOCATION_ENCODED_LEN > hard_limits.max_value_bytes
        || payload_val_len > hard_limits.max_value_bytes
        || keys::tree_manifest_key_len(tree_key) > hard_limits.max_key_bytes
        || TreeManifest::ENCODED_LEN > hard_limits.max_value_bytes
        || keys::TREE_REVERSE_KEY_LEN > hard_limits.max_key_bytes
        || TreeReverse::encoded_len(tree_key) > hard_limits.max_value_bytes
    {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    Ok(id
        .len()
        .saturating_add(rec_val_len)
        .saturating_add(payload_val_len))
}

/// Counts, identifier bounds, and conservation digests accumulated by [`TreeBatchEmitter`]
/// and pre-encoded internal partition batches.
///
/// Unit-local `root_digest` (`TreeManifest <-> root Header`) stays private and is verified
/// inside [`TreeBatchEmitter::finish`] before flushing final tails.
#[derive(Clone, Default, Eq, PartialEq)]
pub(crate) struct PartitionEmitSummary {
    pub leaf_entries: u64,
    pub trees: u64,
    pub partitions: u64,
    pub kvs: u64,
    pub min_tree_id: Option<TreeId>,
    pub max_tree_id: Option<TreeId>,
    pub min_partition_key: Option<PartitionKey>,
    pub min_non_root_partition_key: Option<PartitionKey>,
    pub max_partition_key: Option<PartitionKey>,
    pub first_tree_key: Option<Bytes>,
    pub last_tree_key: Option<Bytes>,
    pub entry_digest: MultisetDigest,
    pub partition_digest: MultisetDigest,
    pub child_digest: MultisetDigest,
    root_digest: MultisetDigest,
}

impl PartitionEmitSummary {
    fn record_partition(
        &mut self,
        tree_id: TreeId,
        partition_key: PartitionKey,
        non_root_centroid: Option<&PartitionCentroid>,
    ) -> Result<()> {
        self.partitions = self
            .partitions
            .checked_add(1)
            .ok_or_else(Error::corruption)?;
        update_min(&mut self.min_tree_id, tree_id);
        update_max(&mut self.max_tree_id, tree_id);
        update_min(&mut self.min_partition_key, partition_key);
        update_max(&mut self.max_partition_key, partition_key);
        match non_root_centroid {
            None => {
                self.root_digest -= root_binding_digest(tree_id, partition_key);
            }
            Some(centroid) => {
                update_min(&mut self.min_non_root_partition_key, partition_key);
                self.partition_digest += edge_digest(
                    tree_id,
                    partition_key,
                    centroid.code().code_ref(),
                    centroid.dispersion(),
                );
            }
        }
        Ok(())
    }

    /// Folds an internal partition batch's counts, bounds, and digests into `self`.
    pub(crate) fn merge_partitions(&mut self, other: &Self) -> Result<()> {
        self.partitions = self
            .partitions
            .checked_add(other.partitions)
            .ok_or_else(Error::corruption)?;
        merge_min(&mut self.min_tree_id, other.min_tree_id);
        merge_max(&mut self.max_tree_id, other.max_tree_id);
        merge_min(&mut self.min_partition_key, other.min_partition_key);
        merge_min(
            &mut self.min_non_root_partition_key,
            other.min_non_root_partition_key,
        );
        merge_max(&mut self.max_partition_key, other.max_partition_key);
        self.partition_digest += other.partition_digest;
        self.child_digest += other.child_digest;
        self.root_digest += other.root_digest;
        Ok(())
    }
}

impl std::fmt::Debug for PartitionEmitSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PartitionEmitSummary")
            .field("leaf_entries", &self.leaf_entries)
            .field("trees", &self.trees)
            .field("partitions", &self.partitions)
            .field("kvs", &self.kvs)
            .field("min_tree_id", &self.min_tree_id)
            .field("max_tree_id", &self.max_tree_id)
            .field("min_partition_key", &self.min_partition_key)
            .field(
                "min_non_root_partition_key",
                &self.min_non_root_partition_key,
            )
            .field("max_partition_key", &self.max_partition_key)
            .field(
                "tree_keys",
                &self.first_tree_key.as_ref().map(|_| "[REDACTED]"),
            )
            .finish_non_exhaustive()
    }
}

fn update_min<T: Copy + Ord>(slot: &mut Option<T>, val: T) {
    *slot = Some(slot.map_or(val, |cur| cur.min(val)));
}

fn update_max<T: Copy + Ord>(slot: &mut Option<T>, val: T) {
    *slot = Some(slot.map_or(val, |cur| cur.max(val)));
}

fn merge_min<T: Copy + Ord>(slot: &mut Option<T>, other: Option<T>) {
    if let Some(val) = other {
        update_min(slot, val);
    }
}

fn merge_max<T: Copy + Ord>(slot: &mut Option<T>, other: Option<T>) {
    if let Some(val) = other {
        update_max(slot, val);
    }
}

/// Pre-encoded internal partition KVs paired with their [`PartitionEmitSummary`].
#[derive(Default)]
pub(crate) struct EncodedPartitionBatch {
    pub kvs: Vec<(Bytes, Bytes)>,
    pub summary: PartitionEmitSummary,
}

/// Counts, closed Record-ID span, and membership digest accumulated by [`RecordBatchEmitter`].
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct RecordEmitSummary {
    pub first_id: Bytes,
    pub last_id: Bytes,
    pub records: u64,
    pub kvs: u64,
    pub location_digest: MultisetDigest,
}

impl std::fmt::Debug for RecordEmitSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecordEmitSummary")
            .field("records", &self.records)
            .field("kvs", &self.kvs)
            .finish_non_exhaustive()
    }
}

/// Streaming encoder for one Wave 1 `EmitRecords` unit (`Record`, `Location`, and optional
/// `OpaquePayload` KVs in strictly ascending Record-ID order).
///
/// Streams directly through one transaction-budget [`ChunkBuffer`] so working memory stays
/// bounded by one transaction chunk (`<= min(max_mutation_bytes, MAX_TXN_AFFECTED_BYTES)`)
/// and partial tails carry smoothly across records without tiny leftover commits.
#[must_use]
pub(crate) struct RecordBatchEmitter<'a, 'b, B: Backend> {
    manifest: &'a IndexManifest,
    hard_limits: HardLimits,
    chunk: ChunkBuffer<'b, B>,
    first_id: Option<Bytes>,
    last_id: Option<Bytes>,
    records: u64,
    location_digest: MultisetDigest,
}

impl<'a, 'b, B: Backend> RecordBatchEmitter<'a, 'b, B> {
    /// Creates an empty streaming record emitter sized to `budget` and checked against `hard_limits`.
    pub(crate) fn new(
        manifest: &'a IndexManifest,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
        bulk_backend: Option<&'b B>,
    ) -> Result<Self> {
        Ok(Self {
            manifest,
            hard_limits,
            chunk: ChunkBuffer::for_family(budget, KIND_RECORD_GROUP, bulk_backend)?,
            first_id: None,
            last_id: None,
            records: 0,
            location_digest: MultisetDigest::ZERO,
        })
    }

    /// Validates Record-ID order and `HardLimits`, encodes `Record`, `Location`, and optional
    /// `OpaquePayload` KVs, updates the membership digest, and streams them through `chunk`.
    pub(crate) fn push_record(
        &mut self,
        id: Bytes,
        tree_id: TreeId,
        leaf: PartitionKey,
        parts: source::ServingParts,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<()> {
        if self.last_id.as_ref().is_some_and(|prev| prev >= &id) {
            return Err(Error::corruption());
        }
        let index_id = self.manifest.logical_index_id();
        // Escape `Record ID` once via `record_key`, then share the prefix for
        // `Location` and optional `OpaquePayload` in one slab.
        let rec_key_vec = keys::record_key(index_id, &id)?;
        let key_len = rec_key_vec.len();
        if key_len > self.hard_limits.max_key_bytes
            || parts.record.len() > self.hard_limits.max_value_bytes
            || RECORD_LOCATION_ENCODED_LEN > self.hard_limits.max_value_bytes
            || parts
                .payload
                .as_ref()
                .is_some_and(|pay| pay.len() > self.hard_limits.max_value_bytes)
        {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let prefix_len = key_len - 1;
        let has_payload = parts.payload.is_some();
        let mut slab = BytesMut::with_capacity(
            key_len * (1 + usize::from(has_payload)) + RECORD_LOCATION_ENCODED_LEN,
        );
        slab.extend_from_slice(&rec_key_vec[..prefix_len]);
        slab.put_u8(RECORD_LOCATION);
        let loc_key = slab.split().freeze();
        let pay_key = if has_payload {
            slab.extend_from_slice(&rec_key_vec[..prefix_len]);
            slab.put_u8(RECORD_PAYLOAD);
            Some(slab.split().freeze())
        } else {
            None
        };
        slab.put_u8(TAG_RECORD_LOCATION);
        slab.extend_from_slice(&tree_id.get().to_be_bytes());
        slab.extend_from_slice(&leaf.get().to_be_bytes());
        let loc_val = slab.freeze();
        let rec_key = Bytes::from(rec_key_vec);

        debug_assert_eq!(
            loc_key.as_ref(),
            keys::location_key(index_id, &id)?.as_slice()
        );
        debug_assert_eq!(
            pay_key.as_deref(),
            has_payload
                .then(|| keys::payload_key(index_id, &id))
                .transpose()?
                .as_deref()
        );
        debug_assert_eq!(
            loc_val.as_ref(),
            ValueCodec::for_index(self.manifest)
                .encode(&PersistentValue::RecordLocation(
                    crate::storage::values::RecordLocation::new(tree_id, leaf),
                ))?
                .as_slice()
        );

        self.location_digest += membership_digest(tree_id, leaf, &id, &parts.leaf_fields);
        self.records = self.records.checked_add(1).ok_or_else(Error::corruption)?;
        if self.first_id.is_none() {
            self.first_id = Some(id.clone());
        }
        self.last_id = Some(id);
        self.chunk.push(rec_key, parts.record, flush)?;
        self.chunk.push(loc_key, loc_val, flush)?;
        if let (Some(pay_key), Some(pay_val)) = (pay_key, parts.payload) {
            self.chunk.push(pay_key, pay_val, flush)?;
        }
        Ok(())
    }

    /// Flushes the final tail chunk and returns the accumulated [`RecordEmitSummary`].
    pub(crate) fn finish(
        self,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<RecordEmitSummary> {
        let (Some(first_id), Some(last_id)) = (self.first_id, self.last_id) else {
            return Err(Error::corruption());
        };
        let kvs = self.chunk.pushed;
        self.chunk.finish(flush)?;
        Ok(RecordEmitSummary {
            first_id,
            last_id,
            records: self.records,
            kvs,
            location_digest: self.location_digest,
        })
    }
}

/// Hierarchy placement for one Leaf Partition streamed by [`TreeBatchEmitter`].
///
/// `parent == None` identifies a single-leaf tree root; `Some((hint, routing_centroid))`
/// identifies a non-root leaf whose parent `ChildEntry` carries `routing_centroid`.
#[derive(Clone, Copy)]
pub(crate) struct LeafTarget<'a> {
    pub tree_id: TreeId,
    pub partition_key: PartitionKey,
    pub parent: Option<(PartitionKey, &'a PartitionCentroid)>,
}

/// Streaming encoder for one Build Unit's partitions and optional tree-directory rows
/// (`EmitShard` and `EmitTreeTop`).
///
/// Streams partition body KVs (`Header < LeafCenter < LeafEntry`, plus optional
/// internal partitions in strictly ascending order), `LeafCounter`, and optional
/// `TreeManifest` / `TreeReverse` KVs through separate transaction-budget
/// [`ChunkBuffer`]s, so every flushed batch is tightly packed to `AdmissionBudget` without
/// re-splitting. At completion, remaining partial tails coalesce greedily in ascending
/// family order (`LeafCounter < TreeManifest < TreeReverse < Partition`) only when
/// combining them saves a commit.
#[must_use]
pub(crate) struct TreeBatchEmitter<'a, 'b, B: Backend> {
    manifest: &'a IndexManifest,
    codec: ValueCodec<'a>,
    hard_limits: HardLimits,
    summary: PartitionEmitSummary,
    counters: ChunkBuffer<'b, B>,
    manifests: ChunkBuffer<'b, B>,
    reverses: ChunkBuffer<'b, B>,
    bodies: ChunkBuffer<'b, B>,
}

impl<'a, 'b, B: Backend> TreeBatchEmitter<'a, 'b, B> {
    /// Creates an empty streaming emitter sized to `budget` and checked against `hard_limits`.
    pub(crate) fn new(
        manifest: &'a IndexManifest,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
        bulk_backend: Option<&'b B>,
    ) -> Result<Self> {
        Ok(Self {
            manifest,
            codec: ValueCodec::for_index(manifest),
            hard_limits,
            summary: PartitionEmitSummary::default(),
            counters: ChunkBuffer::for_family(budget, KIND_LEAF_COUNTER, bulk_backend)?,
            manifests: ChunkBuffer::for_family(budget, KIND_TREE_MANIFEST, bulk_backend)?,
            reverses: ChunkBuffer::for_family(budget, KIND_TREE_REVERSE, bulk_backend)?,
            bodies: ChunkBuffer::for_family(budget, KIND_PARTITION, bulk_backend)?,
        })
    }

    /// Streams one tree's `TreeManifest` and `TreeReverse` KVs in ascending
    /// `tree_key` / `tree_id` order, validating both buffers before pushing either and folding
    /// `root_binding_digest` plus O(1) emitted Tree Key bounds into the summary.
    pub(crate) fn push_tree_directory(
        &mut self,
        tree_key: &TreeKey,
        tree_id: TreeId,
        root: PartitionKey,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<()> {
        let index = self.manifest.logical_index_id();
        let (mk, mv) = encode_kv(
            self.codec,
            self.hard_limits,
            LogicalKey::TreeManifest {
                index,
                tree_key: tree_key.clone(),
            },
            PersistentValue::TreeManifest(TreeManifest::new(tree_id, root)),
        )?;
        let (rk, rv) = encode_kv(
            self.codec,
            self.hard_limits,
            LogicalKey::TreeReverse { index, tree_id },
            PersistentValue::TreeReverse(TreeReverse::new(tree_key.clone())),
        )?;
        let (m_bytes, m_aff) = self.manifests.validate_and_measure(&mk, &mv)?;
        let (r_bytes, r_aff) = self.reverses.validate_and_measure(&rk, &rv)?;
        self.manifests
            .push_measured(mk, mv, m_bytes, m_aff, flush)?;
        self.reverses.push_measured(rk, rv, r_bytes, r_aff, flush)?;
        self.summary.trees = self
            .summary
            .trees
            .checked_add(1)
            .ok_or_else(Error::corruption)?;
        update_min(&mut self.summary.min_tree_id, tree_id);
        update_max(&mut self.summary.max_tree_id, tree_id);
        let tk_bytes = tree_key.to_bytes();
        if self.summary.first_tree_key.is_none() {
            self.summary.first_tree_key = Some(tk_bytes.clone());
        }
        self.summary.last_tree_key = Some(tk_bytes);
        self.summary.root_digest += root_binding_digest(tree_id, root);
        Ok(())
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
        target: LeafTarget<'_>,
        center: &LeafCenter,
        entries: impl IntoIterator<Item = (&'r Bytes, &'r [f32], &'r Bytes)>,
        check: &(dyn Fn() -> Result<()> + Sync),
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<()> {
        let index_id = self.manifest.logical_index_id();
        let dim = self.manifest.config().dimension();
        if center.dimension() != dim {
            return Err(Error::invalid_argument());
        }
        if let Some((_, routing)) = target.parent
            && (routing.dimension() != dim
                || routing.format() != CentroidFormat::for_child_level(dim, 2))
        {
            return Err(Error::invalid_argument());
        }
        let parent_hint = target.parent.map(|(hint, _)| hint);
        let mut entries = entries.into_iter().peekable();
        if entries.peek().is_none() {
            return Err(Error::corruption());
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
                parent_hint,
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
                Some(std::cmp::Ordering::Greater) => return Err(Error::corruption()),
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
            self.summary.entry_digest +=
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

        self.summary.leaf_entries = self
            .summary
            .leaf_entries
            .checked_add(u64::from(count))
            .ok_or_else(Error::corruption)?;
        self.summary.record_partition(
            target.tree_id,
            target.partition_key,
            target.parent.map(|(_, routing)| routing),
        )
    }

    /// Streams one pre-encoded batch of internal partitions through the body chunk
    /// buffer and folds its summary only after every KV is pushed.
    pub(crate) fn push_internal_batch(
        &mut self,
        batch: EncodedPartitionBatch,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<()> {
        for (k, v) in batch.kvs {
            self.bodies.push(k, v, flush)?;
        }
        self.summary.merge_partitions(&batch.summary)
    }

    /// Verifies unit-local root-binding (`TreeManifest <-> root Header`) before flushing
    /// remaining `LeafCounter`, `TreeManifest`, `TreeReverse`, and partition body tails in
    /// strict ascending family order, coalescing whole tails only when combining them saves
    /// a commit.
    pub(crate) fn finish(
        mut self,
        flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
    ) -> Result<PartitionEmitSummary> {
        if self.summary.root_digest != MultisetDigest::ZERO {
            return Err(Error::corruption());
        }
        let mut total_kvs = 0_u64;
        for buf in [
            &self.counters,
            &self.manifests,
            &self.reverses,
            &self.bodies,
        ] {
            total_kvs = total_kvs
                .checked_add(buf.pushed)
                .ok_or_else(Error::corruption)?;
        }
        self.summary.kvs = total_kvs;
        flush_tails_coalesced(
            [self.counters, self.manifests, self.reverses, self.bodies],
            flush,
        )?;
        Ok(self.summary)
    }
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
) -> Result<EncodedPartitionBatch> {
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

    let mut summary = PartitionEmitSummary::default();
    summary.record_partition(tree_id, partition, parent_hint.map(|_| centroid))?;

    for (child_pk, child_centroid) in children {
        summary.child_digest += edge_digest(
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
    Ok(EncodedPartitionBatch { kvs, summary })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, FieldId, FieldSchema, IndexConfig, Metric};
    use crate::search::rabitq::CentroidCode;
    use crate::storage::backend::NoBulkRun;
    use crate::storage::test_support::{FailingBackend, test_manifest};

    fn unwrap_chunk(batch: EmittedBatch<NoBulkRun>) -> Vec<(Bytes, Bytes)> {
        match batch {
            EmittedBatch::Chunk(kvs) => kvs,
            EmittedBatch::BulkRun(no) => match no {},
        }
    }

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
            root_binding_digest(t, pk).to_be_bytes(),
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
                ],
                [
                    0xbd, 0xfa, 0x97, 0x3c, 0x89, 0x4f, 0xbd, 0x91, 0xde, 0x47, 0x67, 0x71, 0xf1,
                    0xb1, 0x67, 0x0a
                ],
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

        let r1 = root_binding_digest(t1, pk1);
        assert_ne!(r1, root_binding_digest(t2, pk1));
        assert_ne!(r1, root_binding_digest(t1, pk2));
    }

    /// Streaming leaf emission packs chunks tightly to `AdmissionBudget` without mid-stream
    /// family mixing, enforces strict ascending order across flush boundaries, preserves exact
    /// counts and conservation digests, and keeps non-coalescable tails pure per family.
    #[test]
    fn tree_batch_emitter_streams_budget_packed_runs_and_preserves_digests() {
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

        let mut emitter =
            TreeBatchEmitter::new(&manifest, limits, budget, None::<&FailingBackend>).unwrap();
        let mut mid_stream_chunks: Vec<Vec<(Bytes, Bytes)>> = Vec::new();
        let mut flush_mid = |batch: EmittedBatch<NoBulkRun>| {
            let chunk = unwrap_chunk(batch);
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

        let empty_tk = TreeKey::encode(&[], &[]).unwrap();
        emitter
            .push_tree_directory(
                &empty_tk,
                tree_id,
                PartitionKey::INITIAL_ROOT,
                &mut flush_mid,
            )
            .unwrap();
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
        emitter
            .push_internal_batch(root_enc, &mut flush_mid)
            .unwrap();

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
                    LeafTarget {
                        tree_id,
                        partition_key: pk,
                        parent: Some((PartitionKey::INITIAL_ROOT, &centroid)),
                    },
                    &center,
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

        let mut tail_chunks: Vec<Vec<(Bytes, Bytes)>> = Vec::new();
        let summary = emitter
            .finish(&mut |batch| {
                let chunk = unwrap_chunk(batch);
                assert!(!chunk.is_empty());
                assert!(chunk.len() <= budget.max_mutations);
                assert!(chunk.windows(2).all(|w| w[0].0 < w[1].0));
                tail_chunks.push(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(tail_chunks.len(), 1);
        assert_eq!(tail_chunks[0].len(), 14);

        let total_kvs: u64 = mid_stream_chunks
            .iter()
            .chain(&tail_chunks)
            .map(|c| c.len() as u64)
            .sum();
        assert_eq!(summary.leaf_entries, leaf_count * rows_per_leaf as u64);
        assert_eq!(summary.trees, 1);
        assert_eq!(summary.partitions, 1 + leaf_count);
        assert_eq!(summary.kvs, total_kvs);
        assert_eq!(summary.min_tree_id, Some(TreeId::INITIAL));
        assert_eq!(summary.max_tree_id, Some(TreeId::INITIAL));
        assert_eq!(summary.min_partition_key, Some(PartitionKey::INITIAL_ROOT));
        assert_eq!(
            summary.min_non_root_partition_key,
            Some(PartitionKey::new(2).unwrap())
        );
        assert_eq!(
            summary.max_partition_key,
            Some(PartitionKey::new(1 + leaf_count).unwrap())
        );
        assert_eq!(summary.entry_digest, expected_membership);
        assert_eq!(summary.partition_digest, expected_edge);
        assert_eq!(
            total_kvs,
            2 + root_kvs + leaf_count * (rows_per_leaf as u64 + 3)
        );

        // When tails exceed one chunk (`16 counters + 18 bodies = 34 > 25`), greedy coalescing
        // keeps both tails separate and single-family rather than mixing for 0 saved commits.
        let mut unmerged_emitter =
            TreeBatchEmitter::new(&manifest, limits, budget, None::<&FailingBackend>).unwrap();
        for leaf_idx in 0..16_u64 {
            let pk = PartitionKey::new(2 + leaf_idx).unwrap();
            let ids: Vec<Bytes> = (0..4_usize)
                .map(|r| Bytes::from(format!("u{leaf_idx:04}-r{r:04}")))
                .collect();
            unmerged_emitter
                .push_leaf(
                    LeafTarget {
                        tree_id,
                        partition_key: pk,
                        parent: Some((PartitionKey::INITIAL_ROOT, &centroid)),
                    },
                    &center,
                    ids.iter().map(|id| (id, vec.as_slice(), &empty_fields)),
                    &check,
                    &mut |_| Ok(()),
                )
                .unwrap();
        }
        let mut unmerged_tails: Vec<Vec<(Bytes, Bytes)>> = Vec::new();
        unmerged_emitter
            .finish(&mut |batch| {
                unmerged_tails.push(unwrap_chunk(batch));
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

    /// Small self-contained shards coalesce `LeafCounter`, `TreeManifest`, `TreeReverse`,
    /// and partition body tails into a single sorted chunk on `finish`, single-leaf
    /// roots balance `root_digest` to zero with zero `partition_digest`, and unbalanced root
    /// bindings fail closed before flushing tails.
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
        let vec = [1.0_f32, 0.25, -0.5, 0.75];
        let empty_fields = Bytes::new();
        let check = || Ok(());

        let mut emitter =
            TreeBatchEmitter::new(&manifest, limits, budget, None::<&FailingBackend>).unwrap();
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
            let mut push_chunk = |batch| {
                chunks.push(unwrap_chunk(batch));
                Ok(())
            };
            emitter
                .push_tree_directory(&tk, tid, PartitionKey::INITIAL_ROOT, &mut push_chunk)
                .unwrap();
            expected_membership += membership_digest(tid, PartitionKey::INITIAL_ROOT, &one_id, b"");
            emitter
                .push_leaf(
                    LeafTarget {
                        tree_id: tid,
                        partition_key: PartitionKey::INITIAL_ROOT,
                        parent: None,
                    },
                    &center,
                    std::iter::once((&one_id, vec.as_slice(), &empty_fields)),
                    &check,
                    &mut push_chunk,
                )
                .unwrap();
        }
        assert!(chunks.is_empty());
        let summary = emitter
            .finish(&mut |batch| {
                chunks.push(unwrap_chunk(batch));
                Ok(())
            })
            .unwrap();

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 8 * 6);
        assert!(chunks[0].windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(summary.leaf_entries, 8);
        assert_eq!(summary.trees, 8);
        assert_eq!(summary.partitions, 8);
        assert_eq!(summary.kvs, 8 * 6);
        assert_eq!(summary.min_tree_id, Some(TreeId::new(100).unwrap()));
        assert_eq!(summary.max_tree_id, Some(TreeId::new(107).unwrap()));
        assert_eq!(summary.min_partition_key, Some(PartitionKey::INITIAL_ROOT));
        assert_eq!(summary.min_non_root_partition_key, None);
        assert_eq!(summary.max_partition_key, Some(PartitionKey::INITIAL_ROOT));
        assert_eq!(
            summary.first_tree_key.as_deref(),
            Some(
                TreeKey::encode(
                    &[DataType::String],
                    &[crate::api::Value::string("t00").unwrap()],
                )
                .unwrap()
                .as_bytes()
            )
        );
        assert_eq!(
            summary.last_tree_key.as_deref(),
            Some(
                TreeKey::encode(
                    &[DataType::String],
                    &[crate::api::Value::string("t07").unwrap()],
                )
                .unwrap()
                .as_bytes()
            )
        );
        assert_eq!(summary.entry_digest, expected_membership);
        assert_eq!(summary.partition_digest, MultisetDigest::ZERO);
        assert_eq!(summary.partition_digest, summary.child_digest);
        assert_eq!(summary.root_digest, MultisetDigest::ZERO);

        // Missing root, duplicate root, and mismatched `TreeManifest.root` fail before flushing.
        let tid = TreeId::new(200).unwrap();
        let tk = TreeKey::encode(
            &[DataType::String],
            &[crate::api::Value::string("orphan").unwrap()],
        )
        .unwrap();
        for (manifest_root, leaf_roots) in [
            (PartitionKey::INITIAL_ROOT, &[][..]),
            (
                PartitionKey::INITIAL_ROOT,
                &[PartitionKey::INITIAL_ROOT, PartitionKey::new(2).unwrap()][..],
            ),
            (
                PartitionKey::new(99).unwrap(),
                &[PartitionKey::INITIAL_ROOT][..],
            ),
        ] {
            let mut bad =
                TreeBatchEmitter::new(&manifest, limits, budget, None::<&FailingBackend>).unwrap();
            bad.push_tree_directory(&tk, tid, manifest_root, &mut |_| Ok(()))
                .unwrap();
            for &pk in leaf_roots {
                bad.push_leaf(
                    LeafTarget {
                        tree_id: tid,
                        partition_key: pk,
                        parent: None,
                    },
                    &center,
                    std::iter::once((&one_id, vec.as_slice(), &empty_fields)),
                    &check,
                    &mut |_| Ok(()),
                )
                .unwrap();
            }
            let mut flushed = false;
            assert_eq!(
                bad.finish(&mut |_| {
                    flushed = true;
                    Ok(())
                })
                .unwrap_err()
                .kind(),
                ErrorKind::Corruption
            );
            assert!(!flushed);
        }
    }

    /// `ChunkBuffer`, `RecordBatchEmitter`, and `TreeBatchEmitter` enforce byte limits,
    /// `MAX_TXN_AFFECTED_BYTES`, `HardLimits`, strict key ordering (including after flush
    /// errors), single-family membership, and intra-leaf duplicate rejection.
    #[test]
    fn chunk_buffer_and_tree_emitter_fail_closed_on_bounds_order_family_and_duplicates() {
        let manifest = test_manifest(9, IndexConfig::new(4, Metric::L2).unwrap(), [3; 32]);
        let limits = test_hard_limits();
        let idx = manifest.logical_index_id();
        let tid = TreeId::INITIAL;

        // Zero budget fails closed with `LimitExceeded`.
        assert_eq!(
            ChunkBuffer::for_family(
                test_budget(0, 1024),
                KIND_RECORD_GROUP,
                None::<&FailingBackend>
            )
            .err()
            .unwrap()
            .kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            ChunkBuffer::for_family(
                test_budget(10, 0),
                KIND_RECORD_GROUP,
                None::<&FailingBackend>
            )
            .err()
            .unwrap()
            .kind(),
            ErrorKind::LimitExceeded
        );

        // Byte-bound flush: each counter KV is 42B + 16B overhead = 58B; 90B cap forces
        // 1 KV per chunk while enforcing strict key order and single-family membership.
        let mut buf = ChunkBuffer::for_family(
            test_budget(100, 90),
            KIND_LEAF_COUNTER,
            None::<&FailingBackend>,
        )
        .unwrap();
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
        let mut aff_buf =
            ChunkBuffer::for_family(big_budget, KIND_RECORD_GROUP, None::<&FailingBackend>)
                .unwrap();
        let half_val = Bytes::from(vec![0_u8; MAX_TXN_AFFECTED_BYTES / 2]);
        let mut aff_chunks = 0_usize;
        let rec_k =
            |s: &'static [u8]| Bytes::from(keys::record_key(idx, &Bytes::from_static(s)).unwrap());
        aff_buf
            .push(rec_k(b"a"), half_val.clone(), &mut |_| {
                aff_chunks += 1;
                Ok(())
            })
            .unwrap();
        aff_buf
            .push(rec_k(b"b"), half_val, &mut |_| {
                aff_chunks += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(aff_chunks, 1);
        assert_eq!(
            aff_buf
                .push(
                    rec_k(b"c"),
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

        // `RecordBatchEmitter` packs records across transaction chunks tightly without tiny
        // sub-batch tails and rejects non-ascending Record IDs.
        let mut rec_chunks = Vec::new();
        let mut rec_emitter = RecordBatchEmitter::new(
            &manifest,
            limits,
            test_budget(4, 16 * 1024),
            None::<&FailingBackend>,
        )
        .unwrap();
        let mut exp_loc = MultisetDigest::ZERO;
        let parts = || source::ServingParts {
            leaf_fields: Bytes::new(),
            record: Bytes::from_static(b"rec"),
            payload: None,
        };
        for i in 0..3_u8 {
            let id = Bytes::from(vec![b'a' + i]);
            exp_loc += membership_digest(tid, PartitionKey::INITIAL_ROOT, &id, b"");
            rec_emitter
                .push_record(id, tid, PartitionKey::INITIAL_ROOT, parts(), &mut |c| {
                    rec_chunks.push(unwrap_chunk(c));
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(
            rec_emitter
                .push_record(
                    Bytes::from_static(b"b"),
                    tid,
                    PartitionKey::INITIAL_ROOT,
                    parts(),
                    &mut |_| Ok(()),
                )
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let rec_summary = rec_emitter
            .finish(&mut |c| {
                rec_chunks.push(unwrap_chunk(c));
                Ok(())
            })
            .unwrap();
        assert_eq!(
            (
                rec_summary.first_id.as_ref(),
                rec_summary.last_id.as_ref(),
                rec_summary.records,
                rec_summary.kvs,
                rec_summary.location_digest,
            ),
            (&b"a"[..], &b"c"[..], 3, 6, exp_loc)
        );
        assert_eq!(rec_chunks.len(), 2);
        assert_eq!(rec_chunks[0].len(), 4);
        assert_eq!(rec_chunks[1].len(), 2);

        // Even if a flush fails leaving `buf` empty, `prev_flushed_key` still rejects stale keys.
        let mut empty_after_err = ChunkBuffer::for_family(
            test_budget(1, 1024),
            KIND_LEAF_COUNTER,
            None::<&FailingBackend>,
        )
        .unwrap();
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
        let vec = [1.0_f32, 0.25, -0.5, 0.75];
        let empty_fields = Bytes::new();
        let tight_limits = HardLimits {
            max_key_bytes: 32,
            max_value_bytes: 100_000,
        };
        let mut tight_emitter = TreeBatchEmitter::new(
            &manifest,
            tight_limits,
            test_budget(100, 1024 * 1024),
            None::<&FailingBackend>,
        )
        .unwrap();
        let long_id = Bytes::from(vec![b'x'; 64]);
        let limit_err = tight_emitter
            .push_leaf(
                LeafTarget {
                    tree_id: tid,
                    partition_key: PartitionKey::INITIAL_ROOT,
                    parent: None,
                },
                &center,
                std::iter::once((&long_id, vec.as_slice(), &empty_fields)),
                &|| Ok(()),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert_eq!(limit_err.kind(), ErrorKind::LimitExceeded);

        let mut dup_emitter = TreeBatchEmitter::new(
            &manifest,
            limits,
            test_budget(100, 1024 * 1024),
            None::<&FailingBackend>,
        )
        .unwrap();
        let dup_ids = [Bytes::from_static(b"dup"), Bytes::from_static(b"dup")];
        let dup_err = dup_emitter
            .push_leaf(
                LeafTarget {
                    tree_id: tid,
                    partition_key: PartitionKey::INITIAL_ROOT,
                    parent: None,
                },
                &center,
                dup_ids.iter().map(|id| (id, vec.as_slice(), &empty_fields)),
                &|| Ok(()),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert_eq!(dup_err.kind(), ErrorKind::RecordAlreadyExists);

        let mut empty_leaf = TreeBatchEmitter::new(
            &manifest,
            limits,
            test_budget(1, 1024 * 1024),
            None::<&FailingBackend>,
        )
        .unwrap();
        let mut flushed_empty = false;
        let empty_err = empty_leaf
            .push_leaf(
                LeafTarget {
                    tree_id: tid,
                    partition_key: PartitionKey::INITIAL_ROOT,
                    parent: None,
                },
                &center,
                std::iter::empty(),
                &|| Ok(()),
                &mut |_| {
                    flushed_empty = true;
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(empty_err.kind(), ErrorKind::Corruption);
        assert!(!flushed_empty);
    }

    /// When a backend supplies a [`BulkRunWriter`], families that fit one chunk
    /// stay inline and coalesce cleanly while any family overflowing one chunk
    /// promotes to the bulk writer, rolls on target size, and enforces strict
    /// ordering across promotion and roll boundaries.
    #[test]
    fn tree_batch_emitter_promotes_overflowing_families_to_bulk_runs_and_keeps_small_tails_inline()
    {
        use crate::storage::backend::{BulkRun, BulkRunWriter, ReadOps, ReadTxn, WriteTxn};

        struct StubRun {
            kvs: Vec<(Bytes, Bytes)>,
        }

        impl BulkRun for StubRun {
            fn len(&self) -> usize {
                self.kvs.len()
            }

            fn logical_bytes(&self) -> usize {
                self.kvs.iter().map(|(k, v)| k.len() + v.len()).sum()
            }

            fn key_bounds(&self) -> Option<(&[u8], &[u8])> {
                Some((&self.kvs.first()?.0, &self.kvs.last()?.0))
            }
        }

        struct StubWriter {
            roll_at: usize,
            kvs: Vec<(Bytes, Bytes)>,
        }

        impl BulkRunWriter for StubWriter {
            type Run = StubRun;

            fn push(&mut self, key: &[u8], value: &[u8]) -> Result<Option<StubRun>> {
                self.kvs
                    .push((Bytes::copy_from_slice(key), Bytes::copy_from_slice(value)));
                if self.kvs.len() >= self.roll_at {
                    return Ok(Some(StubRun {
                        kvs: std::mem::take(&mut self.kvs),
                    }));
                }
                Ok(None)
            }

            fn finish(self) -> Result<Option<StubRun>> {
                if self.kvs.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(StubRun { kvs: self.kvs }))
                }
            }
        }

        struct StubTxn;

        impl ReadOps for StubTxn {
            async fn get(&mut self, _key: Bytes) -> Result<Option<Bytes>> {
                Ok(None)
            }

            async fn batch_get(&mut self, _keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
                Ok(Vec::new())
            }

            async fn scan(
                &mut self,
                _range: &crate::storage::keys::KeyRange,
                limits: crate::storage::backend::ScanLimits,
            ) -> Result<crate::storage::backend::ScanPage> {
                Ok(crate::storage::backend::ScanPageBuilder::new(limits)?.terminal())
            }

            async fn batch_scan(
                &mut self,
                _ranges: &[crate::storage::keys::KeyRange],
                _limits: crate::storage::backend::ScanLimits,
            ) -> Result<Vec<crate::storage::backend::ScanPage>> {
                Ok(Vec::new())
            }
        }

        impl ReadTxn for StubTxn {}

        impl WriteTxn for StubTxn {
            type BulkRun = StubRun;

            fn protect(&mut self, _keys: &[Bytes]) -> Result<()> {
                Ok(())
            }

            fn protect_range(&mut self, _range: &crate::storage::keys::KeyRange) -> Result<()> {
                Ok(())
            }

            async fn batch_mutate(
                &mut self,
                _mutations: Vec<crate::storage::backend::Mutation>,
            ) -> Result<()> {
                Ok(())
            }

            async fn ingest_bulk_run(&mut self, _run: &StubRun) -> Result<()> {
                Ok(())
            }

            async fn clear_range(&mut self, _range: &crate::storage::keys::KeyRange) -> Result<()> {
                Ok(())
            }

            async fn commit_with(self, start: crate::storage::backend::CommitStart) -> Result<()> {
                start.begin()
            }

            async fn rollback(self) {}
        }

        struct BulkCapableBackend {
            roll_at: usize,
        }

        impl Backend for BulkCapableBackend {
            type ReadTxn<'backend> = StubTxn;
            type WriteTxn<'backend> = StubTxn;
            type BulkRun = StubRun;
            type BulkRunWriter<'backend> = StubWriter;

            fn hard_limits(&self) -> HardLimits {
                test_hard_limits()
            }

            fn admission_budget(&self) -> AdmissionBudget {
                test_budget(10_000, 9_000_000)
            }

            async fn sync_commits(&self) -> Result<()> {
                Ok(())
            }

            fn begin_bulk_run(&self) -> Result<Option<StubWriter>> {
                Ok(Some(StubWriter {
                    roll_at: self.roll_at,
                    kvs: Vec::new(),
                }))
            }

            async fn begin_read(&self) -> Result<StubTxn> {
                Ok(StubTxn)
            }

            async fn begin_write(&self) -> Result<StubTxn> {
                Ok(StubTxn)
            }
        }

        let manifest = test_manifest(11, IndexConfig::new(4, Metric::L2).unwrap(), [4; 32]);
        let limits = test_hard_limits();
        // `max_mutations = 10`: 3 leaves x 6 body KVs = 18 -> bodies promote to
        // BulkRunWriter (rolling at 12 -> 12 + 6), while 3 LeafCounters + 1
        // TreeManifest + 1 TreeReverse stay inline and coalesce into 1 chunk.
        let budget = test_budget(10, 64 * 1024);
        let backend = BulkCapableBackend { roll_at: 12 };
        let tree_id = TreeId::INITIAL;
        let center = LeafCenter::quantize(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        let centroid = PartitionCentroid::with_dispersion(&[1.0, 0.0, 0.0, 0.0], 0.25).unwrap();
        let vec = [1.0_f32, 0.25, -0.5, 0.75];
        let empty_fields = Bytes::new();
        let empty_tk = TreeKey::encode(&[], &[]).unwrap();

        let mut emitter = TreeBatchEmitter::new(&manifest, limits, budget, Some(&backend)).unwrap();
        let mut inline_chunks: Vec<Vec<(Bytes, Bytes)>> = Vec::new();
        let mut bulk_runs: Vec<StubRun> = Vec::new();
        let mut sink = |batch: EmittedBatch<StubRun>| {
            match batch {
                EmittedBatch::Chunk(kvs) => inline_chunks.push(kvs),
                EmittedBatch::BulkRun(run) => bulk_runs.push(run),
            }
            Ok(())
        };

        emitter
            .push_tree_directory(&empty_tk, tree_id, PartitionKey::INITIAL_ROOT, &mut sink)
            .unwrap();
        let root_enc = encode_internal_partition(
            &manifest,
            tree_id,
            PartitionKey::INITIAL_ROOT,
            2,
            None,
            &centroid,
            vec![
                (PartitionKey::new(2).unwrap(), centroid.clone()),
                (PartitionKey::new(3).unwrap(), centroid.clone()),
                (PartitionKey::new(4).unwrap(), centroid.clone()),
            ],
            limits,
        )
        .unwrap();
        emitter.push_internal_batch(root_enc, &mut sink).unwrap();
        for leaf_idx in 0..3_u64 {
            let pk = PartitionKey::new(2 + leaf_idx).unwrap();
            let ids: Vec<Bytes> = (0..4_usize)
                .map(|r| Bytes::from(format!("b{leaf_idx:02}-r{r:02}")))
                .collect();
            emitter
                .push_leaf(
                    LeafTarget {
                        tree_id,
                        partition_key: pk,
                        parent: Some((PartitionKey::INITIAL_ROOT, &centroid)),
                    },
                    &center,
                    ids.iter().map(|id| (id, vec.as_slice(), &empty_fields)),
                    &|| Ok(()),
                    &mut sink,
                )
                .unwrap();
        }
        let summary = emitter.finish(&mut sink).unwrap();

        // 3 counters + 1 manifest + 1 reverse = 5 inline KVs coalesced into 1 chunk.
        assert_eq!(inline_chunks.len(), 1);
        assert_eq!(inline_chunks[0].len(), 5);
        assert!(inline_chunks[0].windows(2).all(|w| w[0].0 < w[1].0));
        // 4 root body KVs + 18 leaf body KVs = 22 body KVs -> rolled at 12 + 10.
        assert_eq!(bulk_runs.len(), 2);
        assert_eq!(bulk_runs[0].len(), 12);
        assert_eq!(bulk_runs[1].len(), 10);
        assert!(bulk_runs[0].kvs.last().unwrap().0 < bulk_runs[1].kvs[0].0);
        assert_eq!(summary.kvs, 27);

        // Even when a bulk-run flush fails (on promotion or steady-state roll),
        // `ChunkBuffer` preserves `prev_flushed_key` and rejects duplicate/out-of-order keys.
        let roll_at_2 = BulkCapableBackend { roll_at: 2 };
        let mut buf = ChunkBuffer::for_family(
            AdmissionBudget {
                max_mutations: 2,
                max_mutation_bytes: 1024,
                mutation_key_overhead_bytes: 0,
            },
            0x01,
            Some(&roll_at_2),
        )
        .unwrap();
        let rec_key = |name: &'static [u8]| {
            Bytes::from(
                keys::record_key(manifest.logical_index_id(), &Bytes::from_static(name)).unwrap(),
            )
        };
        let mut ok_sink = |_: EmittedBatch<StubRun>| Ok(());
        buf.push(rec_key(b"k1"), Bytes::from_static(b"v"), &mut ok_sink)
            .unwrap();
        buf.push(rec_key(b"k2"), Bytes::from_static(b"v"), &mut ok_sink)
            .unwrap();
        let mut fail_sink = |_: EmittedBatch<StubRun>| Err(Error::new(ErrorKind::RetryableAbort));
        // Overflow promotes `k1`, `k2` -> rolls run of 2 -> `fail_sink` returns RetryableAbort.
        assert_eq!(
            buf.push(rec_key(b"k3"), Bytes::from_static(b"v"), &mut fail_sink)
                .unwrap_err()
                .kind(),
            ErrorKind::RetryableAbort
        );
        // `k2` was already accepted into the promoted writer before `fail_sink` ran.
        assert_eq!(
            buf.push(rec_key(b"k2"), Bytes::from_static(b"v"), &mut ok_sink)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        // Steady-state bulk roll failure also advances `prev_flushed_key`.
        buf.push(rec_key(b"k3"), Bytes::from_static(b"v"), &mut ok_sink)
            .unwrap();
        assert_eq!(
            buf.push(rec_key(b"k4"), Bytes::from_static(b"v"), &mut fail_sink)
                .unwrap_err()
                .kind(),
            ErrorKind::RetryableAbort
        );
        assert_eq!(
            buf.push(rec_key(b"k4"), Bytes::from_static(b"v"), &mut ok_sink)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
