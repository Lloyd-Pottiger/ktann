//! Bounded read-only verification of a Logical Index, one tree, one partition,
//! or one distributed keyspace shard.
//!
//! [`verify`], [`verify_tree`], [`verify_partition`], and [`verify_shard`]
//! implement the verification contracts of ADR 0019 and
//! `docs/design/runtime-operations.md` §6:
//!
//! - [`verify`] streams the full index-owned keyspace in strictly `O(1)`
//!   record-ledger and topology-ledger memory: adjacent `RecordGroup` entries
//!   validate exact `Record`+`Location` pairing and orphan `Payload` absence
//!   immediately, while commutative 128-bit wrapping [`MultisetDigest`] sums
//!   plus exact counts prove 1-to-1 `(Record, Location, LeafEntry)` membership,
//!   non-Tree-Key field projection equality, `VectorRecord -> TreeKey <->
//!   RecordLocation.tree_id` agreement, `TreeManifest` (`0x03`) <->
//!   `TreeReverse` (`0x04`) bijection, root conservation, unique incoming
//!   level-decreasing child edges (spanning reachability), and
//!   `DrainingSplit`/`ReceivingSplit` pairing without buffering per-record,
//!   per-tree, or per-partition maps. Exact per-partition counts, `ChildEntry`
//!   digests, `ChildDelta` windows, and `KeyAllocator` high-water marks are
//!   audited in the same ordered pass. Under [`VerifyMode::SingleSnapshot`],
//!   one backend read transaction pins the whole audit; under
//!   [`VerifyMode::Quiescent`], [`SnapshotReader`] proactively renews the read
//!   snapshot at scan-page boundaries (re-validating the Active `IndexManifest`
//!   each time) so large audits complete on short-snapshot backends such as
//!   FoundationDB when writes are paused.
//! - [`verify_tree`] resolves a single Tree Key's `TreeManifest` to its
//!   `TreeId` and audits its `TreeReverse`, `LeafCounter`s, partition bodies,
//!   topology, and counts in `O(1)` RAM without scanning unrelated trees or
//!   the `RecordGroup` family.
//! - [`verify_partition`] resolves the Tree Key's `TreeManifest` and
//!   `TreeReverse`, audits one partition in a single short read snapshot, and,
//!   for a Leaf Partition, performs a batched read of every entry's
//!   `VectorRecord` and `RecordLocation` to verify bidirectional location
//!   agreement, exact Tree Key and non-Tree-Key field projections, and 100%
//!   bit-exact RaBitQ code bytes against the leaf's `LeafCenter`.
//! - [`verify_shard`], [`plan_verify_shards`], and [`merge_verify_shards`]
//!   decompose the same `O(1)`-RAM conservation audit across disjoint
//!   `Metadata`, `Records`, and `Partitions` ranges for parallel multi-worker
//!   verification at 1B–10B scale.
//!
//! Reaching the issue, object, or memory limit stops the audit and returns the
//! collected issues with `complete: false`; finalization never runs on a
//! truncated pass, so a partial walk cannot invent findings. Verification never
//! writes, repairs, spills, or samples.

use std::time::{Duration, Instant};

use bytes::Bytes;

use crate::api::{
    DataType, Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId, VerifyIssue,
    VerifyIssueKind, VerifyMode, VerifyObjectCounts, VerifyOptions, VerifyReport, VerifyTopology,
};
use crate::observe::metrics;
use crate::search::rabitq::{self, LeafCenter, ValidatedRaBitQ};
use crate::storage::backend::{Backend, ReadOps, ScanItem, ScanLimits, ScanPage};
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{self, KeyRange, LogicalKey, TreeKey, tree_key_hash};
use crate::storage::maintenance_hints;
use crate::storage::values::wire::{Decoder, Encoder};
use crate::storage::values::{
    ChildEntryScratch, IndexManifest, LeafEntry, PartitionState, PartitionTransition,
    PersistentValue, StoredHeader, TreeManifest, ValueCodec, source,
};

use super::compute::controlled_compute;
use super::reads::open_validated_read;
use super::{OperationContext, check_control};

mod limits;
pub(crate) mod records;
pub(crate) mod shard;
pub(crate) mod topology;

pub(crate) use shard::{plan_verify_shards, verify_shard};

use limits::Limits;
use records::RecordLedger;
use topology::{LeafEntryItem, PartitionFacts, TopologyLedger};

/// The page bound of one verification scan step; paging loops until the
/// target range is exhausted or a limit stops the audit.
const VERIFY_SCAN: ScanLimits = ScanLimits {
    item_limit: 256,
    byte_limit: 1 << 20,
};

/// Wall-clock duration after which [`VerifyMode::Quiescent`] proactively renews
/// its read snapshot before the next scan page (staying well inside
/// FoundationDB's ~5-second MVCC read window).
const QUIESCENT_RENEWAL_INTERVAL: Duration = Duration::from_secs(2);

/// Page count after which [`VerifyMode::Quiescent`] proactively renews its read
/// snapshot before the next scan page (~16 MiB at [`VERIFY_SCAN`]'s byte cap).
const QUIESCENT_RENEWAL_PAGES: usize = 16;

/// Maximum leaf entries checked per batched `Record`+`Location` lookup in
/// [`verify_partition`]. Covers typical default-sized leaves in one RTT while
/// keeping over-full leaves bounded in memory.
const PARTITION_RECORD_BATCH: usize = 512;

/// One side of a commutative multiset conservation equation: an exact item
/// count paired with its wrapping 128-bit [`MultisetDigest`] sum.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DigestCount {
    pub(crate) count: u64,
    pub(crate) sum: MultisetDigest,
}

impl DigestCount {
    pub(crate) fn add(&mut self, digest: MultisetDigest) {
        self.count = self.count.saturating_add(1);
        self.sum += digest;
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.count = self.count.saturating_add(other.count);
        self.sum += other.sum;
    }

    pub(crate) fn encode(self, w: &mut Encoder) {
        w.u64(self.count);
        w.bytes(&self.sum.to_be_bytes());
    }

    pub(crate) fn decode(r: &mut Decoder<&[u8]>) -> Result<Self> {
        Ok(Self {
            count: r.u64()?,
            sum: MultisetDigest::from_be_bytes(r.array()?),
        })
    }
}

/// Two opposing [`DigestCount`] accumulators expected to balance across a
/// complete audit.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ConservationPair {
    pub(crate) lhs: DigestCount,
    pub(crate) rhs: DigestCount,
}

impl ConservationPair {
    pub(crate) fn merge(&mut self, other: &Self) {
        self.lhs.merge(other.lhs);
        self.rhs.merge(other.rhs);
    }

    pub(crate) fn matches(&self) -> bool {
        self.lhs == self.rhs
    }

    pub(crate) fn encode(&self, w: &mut Encoder) {
        self.lhs.encode(w);
        self.rhs.encode(w);
    }

    pub(crate) fn decode(r: &mut Decoder<&[u8]>) -> Result<Self> {
        Ok(Self {
            lhs: DigestCount::decode(r)?,
            rhs: DigestCount::decode(r)?,
        })
    }
}

/// Runs the bounded read-only audit of one Logical Index.
pub(crate) async fn verify<B: Backend>(
    context: &OperationContext<B>,
    manifest: &IndexManifest,
    options: VerifyOptions,
) -> Result<VerifyReport> {
    context.checkpoint()?;
    let mut reader = SnapshotReader::open(context.backend_ref(), manifest, options.mode()).await?;

    let mut cx = Context::new(manifest, &options);
    check_index_id_allocator(&mut cx, &mut reader).await?;
    scan_index(&mut cx, context, &mut reader).await?;
    Ok(cx.finish())
}

/// Runs the bounded read-only audit of a single tree without scanning
/// unrelated Tree Keys or the `RecordGroup` family.
pub(crate) async fn verify_tree<B: Backend>(
    context: &OperationContext<B>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    options: VerifyOptions,
) -> Result<VerifyReport> {
    context.checkpoint()?;
    let mut reader = SnapshotReader::open(context.backend_ref(), manifest, options.mode()).await?;

    let mut cx = Context::new(manifest, &options);
    let (key_high_water, tree_manifest) =
        read_tree_metadata(&mut cx, reader.raw_mut()?, tree_key).await?;
    if !cx.truncated()
        && let Some((tree_id, tree_manifest)) = audit_target(manifest, tree_manifest)
    {
        scan_tree(
            &mut cx,
            context,
            &mut reader,
            tree_key,
            tree_id,
            key_high_water,
            tree_manifest,
        )
        .await?;
    }
    Ok(cx.finish())
}

/// Runs a bounded single-snapshot audit of one partition, including batched
/// `VectorRecord` + `RecordLocation` and 100% bit-exact RaBitQ verification
/// for Leaf Partitions.
pub(crate) async fn verify_partition<B: Backend>(
    context: &OperationContext<B>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    options: VerifyOptions,
) -> Result<VerifyReport> {
    context.checkpoint()?;
    let mut reader =
        SnapshotReader::open(context.backend_ref(), manifest, VerifyMode::SingleSnapshot).await?;

    let mut cx = Context::new(manifest, &options);
    let (high_water, tree_manifest) =
        read_tree_metadata(&mut cx, reader.raw_mut()?, tree_key).await?;
    if !cx.truncated() {
        let mut max_observed_id =
            tree_manifest.map_or(0, |tm| tm.tree_id().get().max(tm.root().get()));
        if let Some((tree_id, tree_manifest)) = audit_target(manifest, tree_manifest) {
            let manifest_root = tree_manifest.map(TreeManifest::root);
            let counter_bytes = read_partition_reverse_and_counter(
                &mut cx,
                reader.raw_mut()?,
                tree_key,
                tree_id,
                partition,
                manifest_root.is_some(),
            )
            .await?;
            if !cx.truncated() {
                audit_partition(
                    &mut cx,
                    context,
                    &mut reader,
                    tree_key,
                    tree_id,
                    manifest_root,
                    partition,
                    &mut max_observed_id,
                    counter_bytes,
                )
                .await?;
            }
        }
        if !cx.truncated() && high_water.is_some_and(|hw| max_observed_id > hw) {
            cx.issue(VerifyIssueKind::CountMismatch, Some(tree_key), None, None);
        }
    }
    Ok(cx.finish())
}

/// Snapshot reader supporting both strict single-snapshot audits and proactive
/// page-boundary renewals under [`VerifyMode::Quiescent`].
struct SnapshotReader<'b, 'm, B: Backend> {
    backend: &'b B,
    manifest: &'m IndexManifest,
    mode: VerifyMode,
    /// The open snapshot; `None` only after a failed renewal dropped it (the
    /// audit then ends with that error). The old snapshot is dropped before the
    /// new one opens so a renewal never holds two backend transactions.
    raw: Option<B::ReadTxn<'b>>,
    opened_at: Instant,
    pages_since_renewal: usize,
}

impl<'b, 'm, B: Backend> SnapshotReader<'b, 'm, B> {
    async fn open(backend: &'b B, manifest: &'m IndexManifest, mode: VerifyMode) -> Result<Self> {
        let txn = open_validated_read(backend, manifest).await?;
        Ok(Self {
            backend,
            manifest,
            mode,
            raw: Some(txn.into_raw()),
            opened_at: Instant::now(),
            pages_since_renewal: 0,
        })
    }

    fn raw_mut(&mut self) -> Result<&mut B::ReadTxn<'b>> {
        self.raw
            .as_mut()
            .ok_or_else(|| Error::new(ErrorKind::Backend))
    }

    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.raw_mut()?.get(key).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        if self.mode == VerifyMode::Quiescent
            && (self.pages_since_renewal >= QUIESCENT_RENEWAL_PAGES
                || self.opened_at.elapsed() >= QUIESCENT_RENEWAL_INTERVAL)
        {
            self.renew().await?;
        }
        let page = self.raw_mut()?.scan(range, limits).await?;
        self.pages_since_renewal = self.pages_since_renewal.saturating_add(1);
        Ok(page)
    }

    /// Drops the current snapshot, opens a fresh validated read transaction
    /// (confirming the Active Manifest still matches the opened handle), and
    /// resets the renewal counters.
    async fn renew(&mut self) -> Result<()> {
        let _ = self.raw.take();
        let txn = open_validated_read(self.backend, self.manifest).await?;
        self.raw = Some(txn.into_raw());
        self.opened_at = Instant::now();
        self.pages_since_renewal = 0;
        Ok(())
    }
}

/// The shared per-audit state: resource limits, the issue sink, and the
/// decoded-object counters every ledger reports through.
struct Context<'m> {
    /// The opened handle's validated Manifest.
    manifest: &'m IndexManifest,
    /// The canonical value decoder bound to the Manifest.
    codec: ValueCodec<'m>,
    /// The ordered Tree Key field types required by key decoding.
    tree_key_types: Box<[DataType]>,
    /// Reusable scratch buffers for zero-per-entry-allocation `ChildEntry`
    /// streaming validation.
    child_entry_scratch: ChildEntryScratch,
    limits: Limits,
    issues: Vec<VerifyIssue>,
    counts: VerifyObjectCounts,
    topology: VerifyTopology,
    truncated: bool,
}

impl<'m> Context<'m> {
    fn new(manifest: &'m IndexManifest, options: &VerifyOptions) -> Self {
        let (types, type_count) = manifest.tree_key_types();
        Self {
            manifest,
            codec: ValueCodec::for_index(manifest),
            tree_key_types: types[..type_count].into(),
            child_entry_scratch: ChildEntryScratch::default(),
            limits: Limits::new(options),
            issues: Vec::new(),
            counts: VerifyObjectCounts::default(),
            topology: VerifyTopology::default(),
            truncated: false,
        }
    }

    fn index(&self) -> LogicalIndexId {
        self.manifest.logical_index_id()
    }

    fn tree_key_types(&self) -> &[DataType] {
        &self.tree_key_types
    }

    /// Whether a reached limit has already stopped the audit.
    pub(super) fn truncated(&self) -> bool {
        self.truncated
    }

    /// Charges one visited key–value pair, including a malformed one: the
    /// object limit bounds total work while the report counts only decoded
    /// objects.
    fn charge_object(&mut self) {
        if self.truncated || !self.limits.charge_object() {
            self.truncated = true;
        }
    }

    /// Reserves resident buffer bytes, stopping the audit at the memory
    /// limit. Estimates follow the Partition Cache idiom: fixed struct sizes
    /// plus exact byte lengths where the type exposes them.
    pub(super) fn charge_memory(&mut self, bytes: u64) {
        if self.truncated || !self.limits.charge_memory(bytes) {
            self.truncated = true;
        }
    }

    /// Releases previously reserved resident buffer bytes.
    pub(super) fn release_memory(&mut self, bytes: u64) {
        self.limits.release_memory(bytes);
    }

    /// Appends one redacted issue, stopping the audit at the issue limit.
    pub(super) fn issue(
        &mut self,
        kind: VerifyIssueKind,
        tree_key: Option<&TreeKey>,
        partition: Option<PartitionKey>,
        record_id: Option<Bytes>,
    ) {
        self.issue_with_hash(
            kind,
            tree_key.map(tree_key_hash).unwrap_or([0; 32]),
            partition,
            record_id,
        );
    }

    /// Appends one redacted issue using a precomputed `tree_key_hash`, stopping
    /// the audit at the issue limit.
    pub(super) fn issue_with_hash(
        &mut self,
        kind: VerifyIssueKind,
        tree_key_hash: [u8; 32],
        partition: Option<PartitionKey>,
        record_id: Option<Bytes>,
    ) {
        if self.truncated {
            return;
        }
        let bytes =
            size_of::<VerifyIssue>() as u64 + record_id.as_ref().map_or(0, |id| id.len() as u64);
        if !self.limits.charge_memory(bytes) || !self.limits.take_issue_slot() {
            self.truncated = true;
            return;
        }
        self.issues.push(VerifyIssue {
            kind,
            logical_index_id: self.index(),
            tree_key_hash,
            partition_key: partition,
            record_id,
        });
    }

    /// Counts one streaming-validated `VectorRecord`.
    pub(super) fn count_vector_record(&mut self) {
        self.counts.total = self.counts.total.saturating_add(1);
        self.counts.vector_records = self.counts.vector_records.saturating_add(1);
    }

    /// Counts one streaming-validated `OpaquePayload`.
    fn count_opaque_payload(&mut self) {
        self.counts.total = self.counts.total.saturating_add(1);
    }

    /// Counts one streaming-validated `LeafEntry` or `ChildEntry`.
    fn count_entry(&mut self) {
        self.counts.total = self.counts.total.saturating_add(1);
        self.counts.entries = self.counts.entries.saturating_add(1);
    }

    /// Counts one successfully decoded object by category.
    fn count(&mut self, value: &PersistentValue) {
        self.counts.total = self.counts.total.saturating_add(1);
        match value {
            PersistentValue::VectorRecord(_) => {
                self.counts.vector_records = self.counts.vector_records.saturating_add(1);
            }
            PersistentValue::RecordLocation(_) => {
                self.counts.record_locations = self.counts.record_locations.saturating_add(1);
            }
            PersistentValue::TreeManifest(_) => {
                self.topology.trees = self.topology.trees.saturating_add(1);
            }
            PersistentValue::PartitionHeader(header) => {
                self.topology.partitions = self.topology.partitions.saturating_add(1);
                self.topology.max_level = Some(
                    self.topology
                        .max_level
                        .map_or(header.level(), |level| level.max(header.level())),
                );
                let count = self
                    .topology
                    .partitions_by_level
                    .entry(header.level())
                    .or_default();
                *count = count.saturating_add(1);
                // A leaf's count arrives with its Leaf Counter.
                if let StoredHeader::Internal(header) = header {
                    self.note_entries(header.level(), header.entry_count());
                }
                let states = &mut self.topology.partition_states;
                let count = match header.state() {
                    PartitionState::Ready => &mut states.ready,
                    PartitionState::ReceivingSplit => &mut states.receiving_split,
                    PartitionState::DrainingSplit => &mut states.draining_split,
                };
                *count = count.saturating_add(1);
            }
            PersistentValue::LeafCounter(counter) => {
                self.note_entries(1, u32::try_from(counter.entry_count()).unwrap_or(u32::MAX));
            }
            PersistentValue::LeafEntry(_) | PersistentValue::ChildEntry(_) => {
                self.counts.entries = self.counts.entries.saturating_add(1);
            }
            _ => {}
        }
    }

    /// Adds one partition's entry count into the per-level topology totals.
    fn note_entries(&mut self, level: u32, entries: u32) {
        let total = self.topology.entries_by_level.entry(level).or_default();
        *total = total.saturating_add(u64::from(entries));
        let maximum = self.topology.max_entries_by_level.entry(level).or_default();
        *maximum = (*maximum).max(entries);
    }

    /// Counts a Header whose durable state can advance Structure Maintenance.
    pub(super) fn note_actionable_partition(
        &mut self,
        header: crate::storage::values::PartitionHeader,
    ) {
        if maintenance_hints::is_actionable(self.manifest.config(), header) {
            self.topology.actionable_partitions =
                self.topology.actionable_partitions.saturating_add(1);
        }
    }

    /// Consumes this context and returns its raw report parts without emitting
    /// global verification metrics (used by [`verify_shard`]).
    fn into_parts(self) -> (bool, Vec<VerifyIssue>, VerifyObjectCounts, VerifyTopology) {
        (!self.truncated, self.issues, self.counts, self.topology)
    }

    /// Builds the final report and records its verification metrics; every
    /// audit that returns a report calls this exactly once.
    fn finish(self) -> VerifyReport {
        let (complete, issues, objects, topology) = self.into_parts();
        let report = VerifyReport {
            complete,
            issues,
            objects,
            topology,
        };
        metrics::verify_report(&report);
        report
    }
}

/// Decodes one point-read value at `key`, charging the object limit and
/// counting the decoded object.
///
/// Returns `None` when the key is absent or the object limit has stopped the
/// audit, and `Some(Err(()))` when the bytes are malformed or decode to a
/// value family other than the one `extract` accepts.
fn decode_point<V>(
    cx: &mut Context<'_>,
    key: &LogicalKey,
    bytes: Option<&Bytes>,
    extract: impl FnOnce(PersistentValue) -> Option<V>,
) -> Option<std::result::Result<V, ()>> {
    let bytes = bytes?;
    cx.charge_object();
    if cx.truncated() {
        return None;
    }
    let Ok(value) = cx.codec.decode(key, bytes.clone()) else {
        return Some(Err(()));
    };
    cx.count(&value);
    Some(extract(value).ok_or(()))
}

/// Decodes and counts the index-scoped `KeyAllocator`, reporting missing or
/// malformed bytes through `cx`.
fn decode_key_allocator(cx: &mut Context<'_>, bytes: Option<Bytes>) -> Option<u64> {
    match bytes {
        Some(bytes) => {
            let decoded =
                ValueCodec::bootstrap().decode(&LogicalKey::KeyAllocator(cx.index()), bytes);
            match decoded {
                Ok(PersistentValue::KeyAllocator(allocator)) => {
                    cx.count(&PersistentValue::KeyAllocator(allocator));
                    Some(allocator.high_water())
                }
                Ok(_) | Err(_) => {
                    cx.issue(VerifyIssueKind::InvalidEncoding, None, None, None);
                    None
                }
            }
        }
        None => {
            cx.issue(VerifyIssueKind::Reachability, None, None, None);
            None
        }
    }
}

/// Decodes an optional `TreeManifest` value for `tree_key`, charging and
/// counting it when present.
fn decode_tree_manifest_option(
    cx: &mut Context<'_>,
    tree_key: &TreeKey,
    tm_bytes: Option<Bytes>,
) -> Option<TreeManifest> {
    let key = LogicalKey::TreeManifest {
        index: cx.index(),
        tree_key: tree_key.clone(),
    };
    let decoded = decode_point(cx, &key, tm_bytes.as_ref(), |value| match value {
        PersistentValue::TreeManifest(manifest) => Some(manifest),
        _ => None,
    });
    match decoded? {
        Ok(manifest) => Some(manifest),
        Err(()) => {
            cx.issue(VerifyIssueKind::InvalidEncoding, Some(tree_key), None, None);
            None
        }
    }
}

/// Checks the namespace `IndexIdAllocator` high-water mark against this Logical
/// Index ID. The index-scoped `KeyAllocator` (`0x07`) is audited once when
/// visited during the keyspace scan.
async fn check_index_id_allocator<B: Backend>(
    cx: &mut Context<'_>,
    reader: &mut SnapshotReader<'_, '_, B>,
) -> Result<()> {
    cx.charge_object();
    if cx.truncated() {
        return Ok(());
    }
    let ns_bytes = reader
        .get(Bytes::from(keys::index_id_allocator_key()))
        .await?;
    match ns_bytes {
        Some(bytes) => {
            let decoded = ValueCodec::bootstrap().decode(&LogicalKey::IndexIdAllocator, bytes);
            match decoded {
                Ok(PersistentValue::IndexIdAllocator(allocator)) => {
                    cx.count(&PersistentValue::IndexIdAllocator(allocator));
                    if cx.index().get() > allocator.high_water() {
                        cx.issue(VerifyIssueKind::CountMismatch, None, None, None);
                    }
                }
                Ok(_) | Err(_) => cx.issue(VerifyIssueKind::InvalidEncoding, None, None, None),
            }
        }
        None => cx.issue(VerifyIssueKind::Reachability, None, None, None),
    }
    Ok(())
}

/// Reads the index-wide `KeyAllocator` and one tree's `TreeManifest` in a
/// single batched snapshot read for [`verify_tree`] and [`verify_partition`].
async fn read_tree_metadata<T: ReadOps>(
    cx: &mut Context<'_>,
    raw: &mut T,
    tree_key: &TreeKey,
) -> Result<(Option<u64>, Option<TreeManifest>)> {
    cx.charge_object();
    if cx.truncated() {
        return Ok((None, None));
    }
    let values = raw
        .batch_get(vec![
            Bytes::from(keys::key_allocator_key(cx.index())),
            Bytes::from(keys::tree_manifest_key(cx.index(), tree_key)),
        ])
        .await?;
    let mut values = values.into_iter();
    let (Some(alloc_bytes), Some(tm_bytes)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let high_water = decode_key_allocator(cx, alloc_bytes);
    let tree_manifest = decode_tree_manifest_option(cx, tree_key, tm_bytes);
    Ok((high_water, tree_manifest))
}

/// Returns the tree a scoped audit covers: the `TreeManifest`'s tree, or the
/// fixed tree of a zero-Tree-Key index whose `TreeManifest` is missing (so the
/// audit reports it); `None` for an absent keyed tree.
fn audit_target(
    manifest: &IndexManifest,
    tree_manifest: Option<TreeManifest>,
) -> Option<(TreeId, Option<TreeManifest>)> {
    match tree_manifest {
        Some(tm) => Some((tm.tree_id(), Some(tm))),
        None if manifest.is_zero_tree_key() => Some((TreeId::INITIAL, None)),
        None => None,
    }
}

/// Reads and validates `TreeReverse(tree_id)` and fetches one partition's
/// `LeafCounter` in one batched snapshot read for [`verify_partition`].
async fn read_partition_reverse_and_counter<T: ReadOps>(
    cx: &mut Context<'_>,
    raw: &mut T,
    tree_key: &TreeKey,
    tree_id: TreeId,
    partition: PartitionKey,
    manifest_present: bool,
) -> Result<Option<Bytes>> {
    let values = raw
        .batch_get(vec![
            Bytes::from(keys::tree_reverse_key(cx.index(), tree_id)),
            Bytes::from(keys::leaf_counter_key(cx.index(), tree_id, partition)),
        ])
        .await?;
    let mut values = values.into_iter();
    let (Some(rev_bytes), Some(counter_bytes)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let key = LogicalKey::TreeReverse {
        index: cx.index(),
        tree_id,
    };
    let reverse = decode_point(cx, &key, rev_bytes.as_ref(), |value| match value {
        PersistentValue::TreeReverse(reverse) => Some(reverse),
        _ => None,
    });
    match reverse {
        Some(Ok(reverse)) => {
            if reverse.tree_key() != tree_key {
                cx.issue(VerifyIssueKind::Membership, Some(tree_key), None, None);
            }
            if !manifest_present {
                cx.issue(VerifyIssueKind::Reachability, Some(tree_key), None, None);
            }
        }
        Some(Err(())) => {
            cx.issue(VerifyIssueKind::InvalidEncoding, Some(tree_key), None, None);
        }
        None => {
            if rev_bytes.is_none() && manifest_present {
                cx.issue(VerifyIssueKind::Reachability, Some(tree_key), None, None);
            }
        }
    }
    Ok(counter_bytes)
}

/// Scans the index-owned key space in one ordered pass, dispatching every
/// decoded object to its ledger, then runs cross-range finalization.
async fn scan_index<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, '_, B>,
) -> Result<()> {
    let mut records = RecordLedger::default();
    let mut topology = TopologyLedger::new();
    let counter_range = keys::leaf_counter_range(cx.index());
    let reverse_range = keys::tree_reverse_range(cx.index());
    // The main walk skips `LeafCounter` (`0x02`) and `TreeReverse` (`0x04`),
    // which streaming cursors merge in ahead of `Partition` (`0x05`).
    let segments = keys::verify_full_segments(cx.index());
    let mut ledgers = Ledgers {
        records: Some(&mut records),
        topology: Some(&mut topology),
    };
    scan_segments(
        cx,
        context,
        reader,
        &mut ledgers,
        Some(&counter_range),
        Some(ReverseCursor::Audit(&reverse_range)),
        &segments,
    )
    .await?;
    // A truncated pass stops where it is: finalizing partial accumulators
    // would report findings the unvisited remainder could contradict.
    if cx.truncated() {
        return Ok(());
    }
    records.finalize_groups(cx);
    topology.finish(cx);
    if !cx.truncated() {
        records.finish(cx);
    }
    Ok(())
}

/// Scans one tree's `TreeReverse` (`0x04`) and `Partition` (`0x05`) keys,
/// merged with its `LeafCounter` (`0x02`) range, validating reverse binding,
/// topology, counts, digests, and deltas.
async fn scan_tree<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, '_, B>,
    tree_key: &TreeKey,
    tree_id: TreeId,
    key_high_water: Option<u64>,
    tree_manifest: Option<TreeManifest>,
) -> Result<()> {
    let mut topology = TopologyLedger::for_tree(key_high_water, tree_key, tree_id, tree_manifest);
    if let Some(tree_manifest) = tree_manifest {
        topology.note_tree_manifest(tree_key, tree_manifest);
    }
    // `TreeReverse(tree_id)` is a fixed-length key that sorts before every
    // partition key, so its one-key range leads the same ordered walk.
    let reverse_key = keys::tree_reverse_key(cx.index(), tree_id);
    let reverse_end = keys::successor(&reverse_key);
    let segments = [
        KeyRange::new(reverse_key, reverse_end),
        keys::tree_partition_range(cx.index(), tree_id),
    ];
    let counter_range = keys::tree_leaf_counter_range(cx.index(), tree_id);
    let mut ledgers = Ledgers {
        records: None,
        topology: Some(&mut topology),
    };
    scan_segments(
        cx,
        context,
        reader,
        &mut ledgers,
        Some(&counter_range),
        None,
        &segments,
    )
    .await?;
    if cx.truncated() {
        return Ok(());
    }
    topology.finish(cx);
    Ok(())
}

/// Mode for merging the `TreeReverse` (`0x04`) auxiliary cursor ahead of
/// `Partition` (`0x05`) bodies.
enum ReverseCursor<'a> {
    /// Audit every `TreeReverse` entry through `Ledgers::process`, charging
    /// object counts and checking directory conservation.
    Audit(&'a KeyRange),
    /// Read-only `TreeId -> TreeKey` hash lookup for `Partitions` shards
    /// without charging object counts or duplicating `Metadata` checks.
    LookupOnly(&'a KeyRange),
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ReverseMode {
    Audit,
    LookupOnly,
}

struct ReverseState {
    cursor: PagedCursor,
    mode: ReverseMode,
}

impl ReverseState {
    fn from_cursor(cursor: ReverseCursor<'_>) -> Self {
        match cursor {
            ReverseCursor::Audit(range) => Self {
                cursor: PagedCursor::new(range),
                mode: ReverseMode::Audit,
            },
            ReverseCursor::LookupOnly(range) => Self {
                cursor: PagedCursor::new(range),
                mode: ReverseMode::LookupOnly,
            },
        }
    }
}

/// Pages through `segments` in key order, optionally merging `LeafCounter`
/// (`0x02`) and `TreeReverse` (`0x04`) cursors ahead of `Partition` (`0x05`)
/// keys, and dispatches each visited object to `ledgers` until the segments
/// are exhausted or a limit stops the audit.
async fn scan_segments<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, '_, B>,
    ledgers: &mut Ledgers<'_>,
    counter_range: Option<&KeyRange>,
    reverse_cursor: Option<ReverseCursor<'_>>,
    segments: &[KeyRange],
) -> Result<()> {
    let mut counters = counter_range.map(PagedCursor::new);
    let mut reverses = reverse_cursor.map(ReverseState::from_cursor);
    for segment in segments {
        let mut scan = RangePageScan::new(segment);
        while let Some((page, page_bytes)) = scan.next_page(cx, context, reader).await? {
            for item in page.items() {
                if keys::key_reaches_partition(item.key()) {
                    advance_counters(
                        cx,
                        context,
                        reader,
                        ledgers,
                        counters.as_mut(),
                        reverses.as_mut(),
                        Some(item.key()),
                    )
                    .await?;
                    advance_reverses(
                        cx,
                        context,
                        reader,
                        ledgers,
                        reverses.as_mut(),
                        Some(item.key()),
                    )
                    .await?;
                }
                cx.charge_object();
                if cx.truncated() {
                    break;
                }
                ledgers.process(cx, item);
            }
            cx.release_memory(page_bytes);
        }
    }
    advance_counters(
        cx,
        context,
        reader,
        ledgers,
        counters.as_mut(),
        reverses.as_mut(),
        None,
    )
    .await?;
    if reverses
        .as_ref()
        .is_some_and(|state| state.mode == ReverseMode::Audit)
    {
        advance_reverses(cx, context, reader, ledgers, reverses.as_mut(), None).await?;
    }
    if let Some(counters) = counters.as_mut() {
        counters.release(cx);
    }
    if let Some(reverses) = reverses.as_mut() {
        reverses.cursor.release(cx);
    }
    Ok(())
}

/// Audits one partition's bodies and (for Leaf Partitions) batched
/// `VectorRecord` + `RecordLocation` + full RaBitQ agreement in one snapshot.
#[expect(
    clippy::too_many_arguments,
    reason = "single-partition audit carries validated tree context, manifest root, and pre-fetched counter"
)]
async fn audit_partition<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, '_, B>,
    tree_key: &TreeKey,
    tree_id: TreeId,
    manifest_root: Option<PartitionKey>,
    partition: PartitionKey,
    max_observed_id: &mut u64,
    counter_bytes: Option<Bytes>,
) -> Result<()> {
    let tk_hash = tree_key_hash(tree_key);
    let mut facts = PartitionFacts::new(partition);
    cx.charge_memory(facts.charged());
    if cx.truncated() {
        return Ok(());
    }
    let mut saw_any_key = counter_bytes.is_some();
    let mut leaf_entries: Vec<(Bytes, Bytes)> = Vec::new();
    let mut leaf_entries_charged = 0_u64;

    let counter_key = LogicalKey::LeafCounter {
        index: cx.index(),
        tree_id,
        partition,
    };
    let counter = decode_point(
        cx,
        &counter_key,
        counter_bytes.as_ref(),
        |value| match value {
            PersistentValue::LeafCounter(counter) => Some(counter),
            _ => None,
        },
    );
    match counter {
        Some(Ok(counter)) => facts.absorb_leaf_counter(counter),
        Some(Err(())) => cx.issue(
            VerifyIssueKind::InvalidEncoding,
            Some(tree_key),
            Some(partition),
            None,
        ),
        None => {}
    }

    let range = keys::partition_range(cx.index(), tree_id, partition);
    let mut scan = RangePageScan::new(&range);
    while let Some((page, page_bytes)) = scan.next_page(cx, context, reader).await? {
        for item in page.items() {
            saw_any_key = true;
            cx.charge_object();
            if cx.truncated() {
                break;
            }
            let key = match keys::decode_key(cx.tree_key_types(), item.key()) {
                Ok(key) => key,
                Err(_) => {
                    cx.issue(
                        VerifyIssueKind::InvalidEncoding,
                        Some(tree_key),
                        Some(partition),
                        None,
                    );
                    continue;
                }
            };
            match &key {
                LogicalKey::LeafEntry { id, .. } => {
                    if cx
                        .codec
                        .validate_leaf_entry_fields(&key, item.value())
                        .is_err()
                    {
                        cx.issue(
                            VerifyIssueKind::InvalidEncoding,
                            Some(tree_key),
                            Some(partition),
                            Some(id.clone()),
                        );
                        continue;
                    }
                    cx.count_entry();
                    facts.absorb_leaf_entry(cx, tk_hash, id);
                    let entry_bytes = size_of::<(Bytes, Bytes)>() as u64
                        + id.len() as u64
                        + item.value().len() as u64;
                    cx.charge_memory(entry_bytes);
                    if cx.truncated() {
                        break;
                    }
                    leaf_entries_charged = leaf_entries_charged.saturating_add(entry_bytes);
                    leaf_entries.push((id.clone(), item.value().clone()));
                    continue;
                }
                LogicalKey::ChildEntry { child, .. } => {
                    let codec = cx.codec;
                    let Ok(format) = codec.validate_child_entry_format(
                        &key,
                        item.value(),
                        &mut cx.child_entry_scratch,
                    ) else {
                        cx.issue(
                            VerifyIssueKind::InvalidEncoding,
                            Some(tree_key),
                            Some(partition),
                            None,
                        );
                        continue;
                    };
                    cx.count_entry();
                    *max_observed_id = (*max_observed_id).max(child.get());
                    let _ = facts.absorb_child_entry(cx, tk_hash, *child, format, item.value());
                    continue;
                }
                _ => {}
            }
            let value = match cx.codec.decode(&key, item.value().clone()) {
                Ok(value) => value,
                Err(_) => {
                    let (_, record_id) = key_context(&key);
                    cx.issue(
                        VerifyIssueKind::InvalidEncoding,
                        Some(tree_key),
                        Some(partition),
                        record_id,
                    );
                    continue;
                }
            };
            cx.count(&value);
            match (&key, value) {
                (LogicalKey::Header { .. }, PersistentValue::PartitionHeader(header)) => {
                    match header.transition() {
                        PartitionTransition::Ready => {}
                        PartitionTransition::DrainingSplit { left, right } => {
                            *max_observed_id = (*max_observed_id).max(left.get()).max(right.get());
                        }
                        PartitionTransition::ReceivingSplit { source } => {
                            *max_observed_id = (*max_observed_id).max(source.get());
                        }
                    }
                    facts.absorb_header(header);
                }
                (LogicalKey::LeafCenter { .. }, PersistentValue::LeafCenter(center)) => {
                    facts.absorb_leaf_center(center.into_center());
                }
                (LogicalKey::ChildDelta { epoch, .. }, PersistentValue::ChildDelta(delta)) => {
                    facts.absorb_child_delta(cx, tk_hash, *epoch, delta.added_format());
                }
                _ => {
                    let (_, record_id) = key_context(&key);
                    cx.issue(
                        VerifyIssueKind::InvalidEncoding,
                        Some(tree_key),
                        Some(partition),
                        record_id,
                    );
                }
            }
        }
        cx.release_memory(page_bytes);
    }

    if cx.truncated() {
        cx.release_memory(facts.charged());
        cx.release_memory(leaf_entries_charged);
        return Ok(());
    }
    if !saw_any_key {
        if manifest_root == Some(partition) {
            cx.issue(
                VerifyIssueKind::Reachability,
                Some(tree_key),
                Some(partition),
                None,
            );
        }
        cx.release_memory(facts.charged());
        cx.release_memory(leaf_entries_charged);
        return Ok(());
    }

    *max_observed_id = (*max_observed_id).max(tree_id.get()).max(partition.get());
    if manifest_root.is_none() {
        cx.issue(
            VerifyIssueKind::Reachability,
            Some(tree_key),
            Some(partition),
            None,
        );
    }
    let (summary, leaf_center) = facts.finish_and_validate(cx, tk_hash);
    if let Some(root) = manifest_root
        && summary
            .is_root()
            .is_some_and(|flag| flag != (partition == root))
    {
        cx.issue(
            VerifyIssueKind::Membership,
            Some(tree_key),
            Some(partition),
            None,
        );
    }
    if !cx.truncated() && !leaf_entries.is_empty() {
        verify_leaf_entries(
            cx,
            context,
            reader.raw_mut()?,
            tree_key,
            tree_id,
            partition,
            leaf_center.as_ref(),
            &leaf_entries,
        )
        .await?;
    }
    cx.release_memory(leaf_entries_charged);
    Ok(())
}

/// Verifies every `LeafEntry` of one leaf partition against its authoritative
/// `VectorRecord` and `RecordLocation` in batched single-snapshot reads,
/// checking bidirectional location agreement, exact Tree Key and non-Tree-Key
/// field projections, and 100% bit-exact RaBitQ code bytes against `center`.
#[expect(
    clippy::too_many_arguments,
    reason = "batched leaf verification carries validated tree and partition context"
)]
async fn verify_leaf_entries<B: Backend, T: ReadOps>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    raw: &mut T,
    tree_key: &TreeKey,
    tree_id: TreeId,
    partition: PartitionKey,
    center: Option<&LeafCenter>,
    entries: &[(Bytes, Bytes)],
) -> Result<()> {
    let kernel = cx
        .manifest
        .vector_kernel_arc()
        .map_err(|_| Error::new(ErrorKind::Corruption))?;
    let code_len = rabitq::encoded_len(cx.manifest.config().dimension())
        .map_err(|_| Error::new(ErrorKind::Corruption))?;
    let index = cx.index();

    for chunk in entries.chunks(PARTITION_RECORD_BATCH) {
        if cx.truncated() {
            break;
        }
        context.checkpoint()?;

        // Interleave Record and Location keys per Record ID so backends like
        // FoundationDB coalesce each adjacent equal-length pair into one read.
        let mut batch_keys = Vec::with_capacity(chunk.len() * 2);
        for (id, _) in chunk {
            batch_keys.push(Bytes::from(
                keys::record_key(index, id).map_err(|_| Error::new(ErrorKind::Corruption))?,
            ));
            batch_keys.push(Bytes::from(
                keys::location_key(index, id).map_err(|_| Error::new(ErrorKind::Corruption))?,
            ));
        }
        let responses = raw.batch_get(batch_keys).await?;
        if responses.len() != chunk.len() * 2 {
            return Err(Error::new(ErrorKind::Backend));
        }
        let response_bytes: u64 = responses
            .iter()
            .flatten()
            .map(|bytes| bytes.len() as u64)
            .sum();
        cx.charge_memory(response_bytes);
        if cx.truncated() {
            cx.release_memory(response_bytes);
            break;
        }

        let mut slot_issues: Vec<Option<VerifyIssueKind>> = vec![None; chunk.len()];
        let mut rabitq_work: Vec<(usize, Box<[f32]>, Bytes)> = Vec::new();

        let (pairs, _) = responses.as_chunks::<2>();
        for (slot, ((id, raw_leaf_entry), pair)) in chunk.iter().zip(pairs).enumerate() {
            if cx.truncated() {
                break;
            }
            let record_key = LogicalKey::Record {
                index,
                id: id.clone(),
            };
            let record = decode_point(cx, &record_key, pair[0].as_ref(), |value| match value {
                PersistentValue::VectorRecord(record) => Some(record),
                _ => None,
            });
            let location_key = LogicalKey::Location {
                index,
                id: id.clone(),
            };
            let location = decode_point(cx, &location_key, pair[1].as_ref(), |value| match value {
                PersistentValue::RecordLocation(location) => Some(location),
                _ => None,
            });
            if cx.truncated() {
                break;
            }
            let (record, location) = match (record, location) {
                (Some(Err(())), _) | (_, Some(Err(()))) => {
                    slot_issues[slot] = Some(VerifyIssueKind::InvalidEncoding);
                    continue;
                }
                (Some(Ok(record)), Some(Ok(location))) => (record, location),
                _ => {
                    slot_issues[slot] = Some(VerifyIssueKind::Membership);
                    continue;
                }
            };
            let (loc_tree_id, loc_leaf) = location.into_parts();
            if loc_tree_id != tree_id || loc_leaf != partition {
                slot_issues[slot] = Some(VerifyIssueKind::Membership);
                continue;
            }

            let fields_match = (|| -> Result<bool> {
                let expected_tk = source::project_tree_key(cx.manifest, record.fields())?;
                if expected_tk != *tree_key {
                    return Ok(false);
                }
                let expected_leaf_fields = cx.manifest.project_leaf_fields(record.fields())?;
                let expected_field_bytes = cx.codec.encode_leaf_fields(&expected_leaf_fields)?;
                let actual_field_bytes = LeafEntry::encoded_fields_slice(raw_leaf_entry, code_len)?;
                Ok(expected_field_bytes.as_slice() == actual_field_bytes)
            })()
            .unwrap_or(false);

            if !fields_match || center.is_none() {
                slot_issues[slot] = Some(VerifyIssueKind::RecordProjectionMismatch);
                continue;
            }

            let (vector, _fields) = record.into_parts();
            let actual_code = raw_leaf_entry.slice(raw_leaf_entry.len() - code_len..);
            rabitq_work.push((slot, vector, actual_code));
        }

        if !cx.truncated()
            && !rabitq_work.is_empty()
            && let Some(center) = center.cloned()
        {
            let kernel = kernel.clone();
            let mismatched_slots = controlled_compute(
                context.options.clone(),
                context.cpu_admission(),
                move |options| {
                    let mut mismatched = Vec::new();
                    for (slot, vector, actual_code) in rabitq_work {
                        check_control(options)?;
                        let matches = kernel
                            .preprocess(&vector)
                            .and_then(|routing| ValidatedRaBitQ::encode(&routing, &center))
                            .is_ok_and(|expected| expected.as_bytes() == &actual_code);
                        if !matches {
                            mismatched.push(slot);
                        }
                    }
                    Ok(mismatched)
                },
            )
            .await?;
            for slot in mismatched_slots {
                slot_issues[slot] = Some(VerifyIssueKind::RecordProjectionMismatch);
            }
        }

        for (slot, issue) in slot_issues.into_iter().enumerate() {
            if cx.truncated() {
                break;
            }
            if let Some(kind) = issue {
                let id = chunk[slot].0.clone();
                // A malformed Record or Location carries no trusted tree context.
                if kind == VerifyIssueKind::InvalidEncoding {
                    cx.issue(kind, None, None, Some(id));
                } else {
                    cx.issue(kind, Some(tree_key), Some(partition), Some(id));
                }
            }
        }
        cx.release_memory(response_bytes);
    }

    Ok(())
}

/// The per-scan join state every validated object is dispatched to; only
/// scans touching `RecordGroup` or `LeafEntry` carry a record ledger, and only
/// scans touching directory or partition keys carry a topology ledger.
struct Ledgers<'a> {
    records: Option<&'a mut RecordLedger>,
    topology: Option<&'a mut TopologyLedger>,
}

impl Ledgers<'_> {
    /// Validates and dispatches one scanned item to the ledgers, using
    /// zero-allocation streaming validators for the four bulk KV families
    /// (`VectorRecord`, `OpaquePayload`, `LeafEntry`, `ChildEntry`).
    fn process(&mut self, cx: &mut Context<'_>, item: &ScanItem) {
        let key = match keys::decode_key(cx.tree_key_types(), item.key()) {
            Ok(key) => key,
            Err(_) => {
                cx.issue(VerifyIssueKind::InvalidEncoding, None, None, None);
                return;
            }
        };

        // Fast zero-allocation streaming validation for bulk data families.
        match &key {
            LogicalKey::Record { id, .. } => {
                if let Some(records) = self.records.as_deref_mut() {
                    if records
                        .validate_and_note_record(cx, &key, id, item.value())
                        .is_err()
                    {
                        self.report_invalid(cx, &key);
                    }
                } else {
                    let mut leaf_scratch = Encoder::raw();
                    let mut tk_scratch = Vec::new();
                    if cx
                        .codec
                        .validate_and_project_vector_record(
                            &key,
                            item.value(),
                            &mut leaf_scratch,
                            &mut tk_scratch,
                        )
                        .is_err()
                    {
                        self.report_invalid(cx, &key);
                        return;
                    }
                    cx.count_vector_record();
                }
                return;
            }
            LogicalKey::Payload { id, .. } => {
                if cx
                    .codec
                    .validate_opaque_payload(&key, item.value())
                    .is_err()
                {
                    self.report_invalid(cx, &key);
                    return;
                }
                cx.count_opaque_payload();
                if let Some(records) = self.records.as_deref_mut() {
                    records.note_payload(cx, id);
                }
                return;
            }
            LogicalKey::LeafEntry {
                tree_id,
                partition,
                id,
                ..
            } => {
                let Ok(fields_bytes) = cx.codec.validate_leaf_entry_fields(&key, item.value())
                else {
                    self.report_invalid(cx, &key);
                    return;
                };
                cx.count_entry();
                if let Some(records) = self.records.as_deref_mut() {
                    records.finalize_groups(cx);
                }
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.absorb_leaf_entry(
                        cx,
                        self.records.as_deref_mut(),
                        LeafEntryItem {
                            tree_id: *tree_id,
                            partition: *partition,
                            id,
                            fields_bytes,
                        },
                    );
                }
                return;
            }
            LogicalKey::ChildEntry {
                tree_id,
                partition,
                child,
                ..
            } => {
                let codec = cx.codec;
                let Ok(format) = codec.validate_child_entry_format(
                    &key,
                    item.value(),
                    &mut cx.child_entry_scratch,
                ) else {
                    self.report_invalid(cx, &key);
                    return;
                };
                cx.count_entry();
                if let Some(records) = self.records.as_deref_mut() {
                    records.finalize_groups(cx);
                }
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.absorb_child_entry(
                        cx,
                        *tree_id,
                        *partition,
                        *child,
                        format,
                        item.value(),
                    );
                }
                return;
            }
            LogicalKey::KeyAllocator(_) => {
                // Mark `0x07` present before decoding so a corrupt KeyAllocator
                // emits one `InvalidEncoding` without a spurious `Reachability`.
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.note_key_allocator_present();
                }
            }
            _ => {}
        }

        let value = match cx.codec.decode(&key, item.value().clone()) {
            Ok(value) => value,
            Err(_) => {
                self.report_invalid(cx, &key);
                return;
            }
        };
        cx.count(&value);
        // Record Groups sort after the Manifest and before Tree Manifests and
        // partition bodies; their group checks finalize when the first
        // tree-scoped kind arrives (idempotent).
        if let Some(records) = self.records.as_deref_mut()
            && matches!(
                key,
                LogicalKey::TreeManifest { .. }
                    | LogicalKey::TreeReverse { .. }
                    | LogicalKey::Header { .. }
                    | LogicalKey::LeafCounter { .. }
                    | LogicalKey::LeafCenter { .. }
                    | LogicalKey::ChildDelta { .. }
            )
        {
            records.finalize_groups(cx);
        }
        match (&key, value) {
            (LogicalKey::Location { id, .. }, PersistentValue::RecordLocation(location)) => {
                if let Some(records) = self.records.as_deref_mut() {
                    records.note_location(cx, id, location);
                }
            }
            (
                LogicalKey::TreeManifest { tree_key, .. },
                PersistentValue::TreeManifest(tree_manifest),
            ) => {
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.note_tree_manifest(tree_key, tree_manifest);
                }
            }
            (LogicalKey::TreeReverse { tree_id, .. }, PersistentValue::TreeReverse(reverse)) => {
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.absorb_tree_reverse(cx, *tree_id, reverse.tree_key());
                }
            }
            (
                LogicalKey::Header {
                    tree_id, partition, ..
                },
                PersistentValue::PartitionHeader(header),
            ) => {
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.absorb_header(cx, *tree_id, *partition, header);
                }
            }
            (
                LogicalKey::LeafCounter {
                    tree_id, partition, ..
                },
                PersistentValue::LeafCounter(counter),
            ) => {
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.absorb_leaf_counter(cx, *tree_id, *partition, counter);
                }
            }
            (
                LogicalKey::LeafCenter {
                    tree_id, partition, ..
                },
                PersistentValue::LeafCenter(center),
            ) => {
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.absorb_leaf_center(cx, *tree_id, *partition, center.into_center());
                }
            }
            (
                LogicalKey::ChildDelta {
                    tree_id,
                    partition,
                    epoch,
                    ..
                },
                PersistentValue::ChildDelta(delta),
            ) => {
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.absorb_child_delta(
                        cx,
                        *tree_id,
                        *partition,
                        *epoch,
                        delta.added_format(),
                    );
                }
            }
            (LogicalKey::KeyAllocator(_), PersistentValue::KeyAllocator(allocator)) => {
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.note_key_allocator(allocator.high_water());
                }
            }
            // Persistent Structure Maintenance hints are advisory scheduling
            // pointers; their key framing (`TreeId` + nonzero `PartitionKey`) and
            // empty canonical value (`b""`) were already validated fail-closed above.
            (LogicalKey::MaintenanceHint { .. }, PersistentValue::MaintenanceHint) => {}
            // The Manifest was validated before the scan; namespace keys cannot
            // sort inside the index-owned range, and a successful typed decode
            // always yields the key's value family. `BuildState` (`0x06`) and
            // `UnitAttempt` (`0x09`) are deleted atomically on activation, so
            // any leftover key is reported below.
            (LogicalKey::Manifest(_), _)
            | (LogicalKey::IndexIdAllocator, _)
            | (LogicalKey::IndexNameDirectory(_), _) => {}
            _ => self.report_invalid(cx, &key),
        }
    }

    /// Reports one undecodable or unexpected object as `InvalidEncoding` with
    /// its safe identifying context.
    fn report_invalid(&self, cx: &mut Context<'_>, key: &LogicalKey) {
        let hash = key
            .tree_key()
            .map(tree_key_hash)
            .or_else(|| {
                key.tree_id()
                    .and_then(|tid| self.topology.as_deref().map(|t| t.tree_key_hash_for(tid)))
            })
            .unwrap_or([0; 32]);
        let (partition, record_id) = key_context(key);
        cx.issue_with_hash(VerifyIssueKind::InvalidEncoding, hash, partition, record_id);
    }
}

/// Drives one half-open range scan page by page with uniform cancellation
/// checkpoints and resident-page memory accounting.
struct RangePageScan {
    next_start: Option<Vec<u8>>,
    end: Vec<u8>,
}

impl RangePageScan {
    fn new(range: &KeyRange) -> Self {
        let next_start = (range.start() < range.end()).then(|| range.start().to_vec());
        Self {
            next_start,
            end: range.end().to_vec(),
        }
    }

    /// Fetches the next page while the range is not exhausted and `cx` is not
    /// truncated, charging its resident byte size to `cx`.
    async fn next_page<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        context: &OperationContext<B>,
        reader: &mut SnapshotReader<'_, '_, B>,
    ) -> Result<Option<(ScanPage, u64)>> {
        if cx.truncated() {
            return Ok(None);
        }
        let Some(start) = self.next_start.take() else {
            return Ok(None);
        };
        context.checkpoint()?;
        let page = reader
            .scan(&KeyRange::new(start, self.end.clone()), VERIFY_SCAN)
            .await?;
        self.next_start = page.next_start().map(|next| next.to_vec());
        let page_bytes = page.items().iter().map(page_item_bytes).sum();
        cx.charge_memory(page_bytes);
        if cx.truncated() {
            return Ok(None);
        }
        Ok(Some((page, page_bytes)))
    }
}

/// A lazily opened paged cursor over one auxiliary key family (`LeafCounter` or
/// `TreeReverse`) merged in key order ahead of `Partition` bodies, borrowing
/// directly from the active [`ScanPage`] without cloning [`ScanItem`]s.
struct PagedCursor {
    scan: RangePageScan,
    page: Option<ScanPage>,
    cursor: usize,
    page_bytes: u64,
}

impl PagedCursor {
    fn new(range: &KeyRange) -> Self {
        Self {
            scan: RangePageScan::new(range),
            page: None,
            cursor: 0,
            page_bytes: 0,
        }
    }

    /// Ensures `self.page` holds at least one unread item, paging lazily from
    /// `reader` while the audit is not truncated.
    async fn refill<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        context: &OperationContext<B>,
        reader: &mut SnapshotReader<'_, '_, B>,
    ) -> Result<bool> {
        while !cx.truncated() {
            if self
                .page
                .as_ref()
                .is_some_and(|page| self.cursor < page.items().len())
            {
                return Ok(true);
            }
            self.release(cx);
            let Some((page, page_bytes)) = self.scan.next_page(cx, context, reader).await? else {
                return Ok(false);
            };
            self.page = Some(page);
            self.cursor = 0;
            self.page_bytes = page_bytes;
        }
        Ok(false)
    }

    /// Borrows the next item whose key satisfies `predicate`, advancing the
    /// cursor in place without allocating or cloning.
    async fn next_if<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        context: &OperationContext<B>,
        reader: &mut SnapshotReader<'_, '_, B>,
        predicate: impl Fn(&Bytes) -> bool,
    ) -> Result<Option<&ScanItem>> {
        if !self.refill(cx, context, reader).await? {
            return Ok(None);
        }
        let Some(item) = self
            .page
            .as_ref()
            .and_then(|page| page.items().get(self.cursor))
        else {
            return Ok(None);
        };
        if predicate(item.key()) {
            self.cursor += 1;
            Ok(Some(item))
        } else {
            Ok(None)
        }
    }

    /// Releases the buffered page's memory charge.
    fn release(&mut self, cx: &mut Context<'_>) {
        cx.release_memory(std::mem::take(&mut self.page_bytes));
        self.page = None;
        self.cursor = 0;
    }
}

/// Drains every `LeafCounter` key sorting at or before `bound` (or all when
/// `bound` is `None`), advancing `reverses` ahead of each counter so orphan
/// counters inherit their tree's redacted `TreeKey` hash.
async fn advance_counters<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, '_, B>,
    ledgers: &mut Ledgers<'_>,
    counters: Option<&mut PagedCursor>,
    mut reverses: Option<&mut ReverseState>,
    bound: Option<&Bytes>,
) -> Result<()> {
    let Some(counters) = counters else {
        return Ok(());
    };
    while let Some(item) = counters
        .next_if(cx, context, reader, |key| {
            bound.is_none_or(|b| keys::leaf_counter_precedes(key, b))
        })
        .await?
    {
        advance_reverses(
            cx,
            context,
            reader,
            ledgers,
            reverses.as_deref_mut(),
            Some(item.key()),
        )
        .await?;
        cx.charge_object();
        if cx.truncated() {
            return Ok(());
        }
        ledgers.process(cx, item);
    }
    Ok(())
}

/// Drains every `TreeReverse` key sorting at or before `bound` (or all when
/// `bound` is `None`).
async fn advance_reverses<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, '_, B>,
    ledgers: &mut Ledgers<'_>,
    reverses: Option<&mut ReverseState>,
    bound: Option<&Bytes>,
) -> Result<()> {
    let Some(reverses) = reverses else {
        return Ok(());
    };
    while let Some(item) = reverses
        .cursor
        .next_if(cx, context, reader, |key| {
            bound.is_none_or(|b| keys::tree_reverse_precedes(key, b))
        })
        .await?
    {
        match reverses.mode {
            ReverseMode::LookupOnly => {
                if let Ok(key @ LogicalKey::TreeReverse { tree_id, .. }) =
                    keys::decode_key(cx.tree_key_types(), item.key())
                    && let Ok(PersistentValue::TreeReverse(reverse)) =
                        cx.codec.decode(&key, item.value().clone())
                    && let Some(topology) = ledgers.topology.as_deref_mut()
                {
                    topology.set_lookup_reverse(tree_id, reverse.tree_key());
                }
            }
            ReverseMode::Audit => {
                cx.charge_object();
                if cx.truncated() {
                    return Ok(());
                }
                ledgers.process(cx, item);
            }
        }
    }
    Ok(())
}

/// Extracts the safe partition and Record ID context of a decoded key.
fn key_context(key: &LogicalKey) -> (Option<PartitionKey>, Option<Bytes>) {
    let partition = match key {
        LogicalKey::Header { partition, .. }
        | LogicalKey::LeafCounter { partition, .. }
        | LogicalKey::LeafCenter { partition, .. }
        | LogicalKey::LeafEntry { partition, .. }
        | LogicalKey::ChildEntry { partition, .. }
        | LogicalKey::ChildDelta { partition, .. }
        | LogicalKey::MaintenanceHint { partition, .. } => Some(*partition),
        _ => None,
    };
    let record_id = match key {
        LogicalKey::Record { id, .. }
        | LogicalKey::Location { id, .. }
        | LogicalKey::Payload { id, .. }
        | LogicalKey::LeafEntry { id, .. } => Some(id.clone()),
        _ => None,
    };
    (partition, record_id)
}

/// Charges one scanned page's actual encoded bytes.
fn page_item_bytes(item: &ScanItem) -> u64 {
    (item.key().len() as u64).saturating_add(item.value().len() as u64)
}
