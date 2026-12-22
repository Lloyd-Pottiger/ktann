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
//!   FoundationDB when writes are paused. [`SnapshotReader`] also owns each
//!   mode's retry rule for transient aborts.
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

use std::future::Future;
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
use crate::storage::keys::{self, KeyRange, TreeKey, VerifyKey, tree_key_hash};
use crate::storage::maintenance_hints;
use crate::storage::values::wire::{Decoder, Encoder};
use crate::storage::values::{
    BuildState, ChildDelta, ChildEntry, ChildEntryScratch, IndexIdAllocator, IndexManifest,
    KeyAllocator, LeafCenterValue, LeafCounter, LeafEntry, OpaquePayload, PartitionState,
    PartitionTransition, RecordLocation, StoredHeader, TreeManifest, TreeReverse, UnitAttempt,
    VectorRecord, source, validate_maintenance_hint,
};

use super::lifecycle::RetryPolicy;
use super::reads::{open_validated_read, retry_read};
use super::{OperationContext, check_control};

pub(crate) mod records;
pub(crate) mod shard;
pub(crate) mod topology;

pub(crate) use shard::{plan_verify_shards, verify_shard};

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
    retry: RetryPolicy,
) -> Result<VerifyReport> {
    retry_read(&context.options, retry, || async {
        let mut reader = SnapshotReader::new(context, manifest, options.mode(), retry);
        let mut cx = Context::new(manifest, &options);
        check_index_id_allocator(&mut cx, &mut reader).await?;
        scan_index(&mut cx, context, &mut reader).await?;
        Ok(cx.finish())
    })
    .await
}

/// Runs the bounded read-only audit of a single tree without scanning
/// unrelated Tree Keys or the `RecordGroup` family.
pub(crate) async fn verify_tree<B: Backend>(
    context: &OperationContext<B>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    options: VerifyOptions,
    retry: RetryPolicy,
) -> Result<VerifyReport> {
    retry_read(&context.options, retry, || async {
        let mut reader = SnapshotReader::new(context, manifest, options.mode(), retry);
        let mut cx = Context::new(manifest, &options);
        let (key_high_water, tree_manifest) =
            read_tree_metadata(&mut cx, &mut reader, tree_key).await?;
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
    })
    .await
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
    retry: RetryPolicy,
) -> Result<VerifyReport> {
    retry_read(&context.options, retry, || async {
        let mut reader = SnapshotReader::new(context, manifest, VerifyMode::SingleSnapshot, retry);
        let mut cx = Context::new(manifest, &options);
        let (high_water, tree_manifest) =
            read_tree_metadata(&mut cx, &mut reader, tree_key).await?;
        if !cx.truncated() {
            let mut max_observed_id =
                tree_manifest.map_or(0, |tm| tm.tree_id().get().max(tm.root().get()));
            if let Some((tree_id, tree_manifest)) = audit_target(manifest, tree_manifest) {
                let manifest_root = tree_manifest.map(TreeManifest::root);
                let counter_bytes = read_partition_reverse_and_counter(
                    &mut cx,
                    &mut reader,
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
    })
    .await
}

/// One validated read snapshot and the age that makes it due for renewal.
struct Snapshot<T> {
    raw: T,
    opened_at: Instant,
    pages: usize,
}

/// The snapshot source of one audit attempt or shard plan: opens validated
/// snapshots on demand and runs every read as a [step](Self::step) whose answer
/// to `RetryableAbort` follows the snapshot contract:
///
/// - [`VerifyMode::SingleSnapshot`] promises one snapshot, so the abort ends the
///   attempt and the audit's own [`retry_read`] restarts it from empty state.
/// - [`VerifyMode::Quiescent`] already spans snapshots, so the step alone
///   repeats on a renewed snapshot and earlier progress stands. The budget
///   therefore bounds consecutive failures without progress, not the aborts a
///   long audit meets in total. An exhausted step is `ContentionExhausted`,
///   which the audit's own [`retry_read`] does not retry again.
///
/// Callers absorb a step's result only after it succeeds, so a repeated step
/// never double-counts, and every returned error ends the attempt.
struct SnapshotReader<'a, B: Backend> {
    context: &'a OperationContext<B>,
    manifest: &'a IndexManifest,
    mode: VerifyMode,
    retry: RetryPolicy,
    snapshot: Option<Snapshot<B::ReadTxn<'a>>>,
}

impl<'a, B: Backend> SnapshotReader<'a, B> {
    fn new(
        context: &'a OperationContext<B>,
        manifest: &'a IndexManifest,
        mode: VerifyMode,
        retry: RetryPolicy,
    ) -> Self {
        Self {
            context,
            manifest,
            mode,
            retry,
            snapshot: None,
        }
    }

    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.step(|mut raw| {
            let key = key.clone();
            async move {
                let value = raw.get(key).await?;
                Ok((raw, value))
            }
        })
        .await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.step(|mut raw| {
            let keys = keys.clone();
            async move {
                let values = raw.batch_get(keys).await?;
                Ok((raw, values))
            }
        })
        .await
    }

    /// Reads one page, first retiring a [`VerifyMode::Quiescent`] snapshot that
    /// is due for renewal.
    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        if self.mode == VerifyMode::Quiescent {
            self.snapshot = self.snapshot.take().filter(|snapshot| {
                snapshot.pages < QUIESCENT_RENEWAL_PAGES
                    && snapshot.opened_at.elapsed() < QUIESCENT_RENEWAL_INTERVAL
            });
        }
        let page = self
            .step(|mut raw| async move {
                let page = raw.scan(range, limits).await?;
                Ok((raw, page))
            })
            .await?;
        if let Some(snapshot) = &mut self.snapshot {
            snapshot.pages = snapshot.pages.saturating_add(1);
        }
        Ok(page)
    }

    /// Runs one read on the open snapshot, or on a fresh one that confirms the
    /// Active Manifest still matches the opened handle.
    ///
    /// `read` owns the transaction and returns it only on success, so a failed
    /// snapshot is dropped before the retry backs off and an audit never holds
    /// two backend transactions.
    async fn step<T, F, Fut>(&mut self, read: F) -> Result<T>
    where
        F: Fn(B::ReadTxn<'a>) -> Fut,
        Fut: Future<Output = Result<(B::ReadTxn<'a>, T)>>,
    {
        let (context, manifest, read) = (self.context, self.manifest, &read);
        let mut open = self.snapshot.take();
        let mut attempt = || {
            let open = open.take();
            async move {
                let mut snapshot = match open {
                    Some(snapshot) => snapshot,
                    None => Snapshot {
                        raw: open_validated_read(context.backend_ref(), manifest)
                            .await?
                            .into_raw(),
                        opened_at: Instant::now(),
                        pages: 0,
                    },
                };
                let (raw, value) = read(snapshot.raw).await?;
                snapshot.raw = raw;
                Ok((snapshot, value))
            }
        };
        let (snapshot, value) = match self.mode {
            VerifyMode::SingleSnapshot => attempt().await?,
            VerifyMode::Quiescent => retry_read(&context.options, self.retry, attempt).await?,
        };
        self.snapshot = Some(snapshot);
        Ok(value)
    }
}

/// The shared per-audit state: resource limits, the issue sink, and the
/// decoded-object counters every ledger reports through.
struct Context<'m> {
    /// The opened handle's validated Manifest.
    manifest: &'m IndexManifest,
    /// The ordered Tree Key field types required by key decoding.
    tree_key_types: Box<[DataType]>,
    /// Reusable scratch buffers for zero-per-entry-allocation `ChildEntry`
    /// streaming validation.
    child_entry_scratch: ChildEntryScratch,
    objects_remaining: u64,
    issues_remaining: usize,
    memory_used: u64,
    memory_limit: u64,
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
            tree_key_types: types[..type_count].into(),
            child_entry_scratch: ChildEntryScratch::default(),
            objects_remaining: options.object_limit(),
            issues_remaining: options.issue_limit(),
            memory_used: 0,
            memory_limit: options.memory_limit_bytes(),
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
        if self.truncated {
            return;
        }
        match self.objects_remaining.checked_sub(1) {
            Some(remaining) => self.objects_remaining = remaining,
            None => self.truncated = true,
        }
    }

    /// Reserves resident buffer bytes, stopping the audit at the memory
    /// limit. Estimates follow the Partition Cache idiom: fixed struct sizes
    /// plus exact byte lengths where the type exposes them.
    pub(super) fn charge_memory(&mut self, bytes: u64) {
        if self.truncated {
            return;
        }
        match self.memory_used.checked_add(bytes) {
            Some(used) if used <= self.memory_limit => self.memory_used = used,
            _ => self.truncated = true,
        }
    }

    /// Releases previously reserved resident buffer bytes.
    pub(super) fn release_memory(&mut self, bytes: u64) {
        self.memory_used = self.memory_used.saturating_sub(bytes);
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
        self.charge_memory(bytes);
        if self.truncated {
            return;
        }
        match self.issues_remaining.checked_sub(1) {
            Some(remaining) => self.issues_remaining = remaining,
            None => {
                self.truncated = true;
                return;
            }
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

    /// Counts one validated `OpaquePayload` or metadata object without a
    /// specialized counter.
    fn count_other(&mut self) {
        self.counts.total = self.counts.total.saturating_add(1);
    }

    /// Counts one decoded `RecordLocation`.
    fn count_record_location(&mut self) {
        self.counts.total = self.counts.total.saturating_add(1);
        self.counts.record_locations = self.counts.record_locations.saturating_add(1);
    }

    /// Counts one decoded `TreeManifest`.
    fn count_tree_manifest(&mut self) {
        self.counts.total = self.counts.total.saturating_add(1);
        self.topology.trees = self.topology.trees.saturating_add(1);
    }

    /// Counts one decoded `StoredHeader` and records its level/state statistics.
    fn count_header(&mut self, header: &StoredHeader) {
        self.counts.total = self.counts.total.saturating_add(1);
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

    /// Counts one decoded `LeafCounter` and records its leaf entry count.
    fn count_leaf_counter(&mut self, counter: LeafCounter) {
        self.counts.total = self.counts.total.saturating_add(1);
        self.note_entries(1, u32::try_from(counter.entry_count()).unwrap_or(u32::MAX));
    }

    /// Counts one streaming-validated `LeafEntry` or `ChildEntry`.
    fn count_entry(&mut self) {
        self.counts.total = self.counts.total.saturating_add(1);
        self.counts.entries = self.counts.entries.saturating_add(1);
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

/// Decodes one point-read value, charging the object limit and counting the
/// decoded object.
///
/// Returns `None` when the key is absent or the object limit has stopped the
/// audit, and `Some(Err(()))` when the bytes are malformed.
fn decode_point<V>(
    cx: &mut Context<'_>,
    bytes: Option<&Bytes>,
    decode: impl FnOnce(&IndexManifest, &[u8]) -> Result<V>,
    count: impl FnOnce(&mut Context<'_>, &V),
) -> Option<std::result::Result<V, ()>> {
    let bytes = bytes?;
    cx.charge_object();
    if cx.truncated() {
        return None;
    }
    let Ok(value) = decode(cx.manifest, bytes) else {
        return Some(Err(()));
    };
    count(cx, &value);
    Some(Ok(value))
}

/// Decodes and counts one allocator (`KeyAllocator` or `IndexIdAllocator`),
/// reporting missing or malformed bytes through `cx`.
fn decode_allocator(
    cx: &mut Context<'_>,
    bytes: Option<Bytes>,
    decode_hw: impl FnOnce(&[u8]) -> Result<u64>,
) -> Option<u64> {
    let Some(bytes) = bytes else {
        cx.issue(VerifyIssueKind::Reachability, None, None, None);
        return None;
    };
    match decode_hw(&bytes) {
        Ok(hw) => {
            cx.count_other();
            Some(hw)
        }
        Err(_) => {
            cx.issue(VerifyIssueKind::InvalidEncoding, None, None, None);
            None
        }
    }
}

/// Decodes and counts the index-scoped `KeyAllocator`, reporting missing or
/// malformed bytes through `cx`.
fn decode_key_allocator(cx: &mut Context<'_>, bytes: Option<Bytes>) -> Option<u64> {
    decode_allocator(cx, bytes, |raw| {
        KeyAllocator::decode(raw).map(KeyAllocator::high_water)
    })
}

/// Decodes an optional `TreeManifest` value for `tree_key`, charging and
/// counting it when present.
fn decode_tree_manifest_option(
    cx: &mut Context<'_>,
    tree_key: &TreeKey,
    tm_bytes: Option<Bytes>,
) -> Option<TreeManifest> {
    let decoded = decode_point(
        cx,
        tm_bytes.as_ref(),
        |manifest, raw| TreeManifest::decode(manifest, raw),
        |cx, _| cx.count_tree_manifest(),
    );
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
    reader: &mut SnapshotReader<'_, B>,
) -> Result<()> {
    cx.charge_object();
    if cx.truncated() {
        return Ok(());
    }
    let ns_bytes = reader
        .get(Bytes::from(keys::index_id_allocator_key()))
        .await?;
    if let Some(hw) = decode_allocator(cx, ns_bytes, |raw| {
        IndexIdAllocator::decode(raw).map(IndexIdAllocator::high_water)
    }) && cx.index().get() > hw
    {
        cx.issue(VerifyIssueKind::CountMismatch, None, None, None);
    }
    Ok(())
}

/// Reads the index-wide `KeyAllocator` and one tree's `TreeManifest` in a
/// single batched snapshot read for [`verify_tree`] and [`verify_partition`].
async fn read_tree_metadata<B: Backend>(
    cx: &mut Context<'_>,
    reader: &mut SnapshotReader<'_, B>,
    tree_key: &TreeKey,
) -> Result<(Option<u64>, Option<TreeManifest>)> {
    cx.charge_object();
    if cx.truncated() {
        return Ok((None, None));
    }
    let values = reader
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
async fn read_partition_reverse_and_counter<B: Backend>(
    cx: &mut Context<'_>,
    reader: &mut SnapshotReader<'_, B>,
    tree_key: &TreeKey,
    tree_id: TreeId,
    partition: PartitionKey,
    manifest_present: bool,
) -> Result<Option<Bytes>> {
    let values = reader
        .batch_get(vec![
            Bytes::from(keys::tree_reverse_key(cx.index(), tree_id)),
            Bytes::from(keys::leaf_counter_key(cx.index(), tree_id, partition)),
        ])
        .await?;
    let mut values = values.into_iter();
    let (Some(rev_bytes), Some(counter_bytes)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let reverse = decode_point(
        cx,
        rev_bytes.as_ref(),
        |manifest, raw| TreeReverse::decode(manifest, raw),
        |cx, _| cx.count_other(),
    );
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
    reader: &mut SnapshotReader<'_, B>,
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
        Some((&reverse_range, true)),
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
    reader: &mut SnapshotReader<'_, B>,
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

/// Auxiliary `TreeReverse` (`0x04`) cursor merged ahead of `Partition` (`0x05`)
/// bodies (`audit == true` charges and audits entries; `false` performs
/// read-only `TreeId -> TreeKey` hash lookup for `Partitions` shards).
struct ReverseState {
    cursor: PagedCursor,
    audit: bool,
}

/// Pages through `segments` in key order, optionally merging `LeafCounter`
/// (`0x02`) and `TreeReverse` (`0x04`) cursors ahead of `Partition` (`0x05`)
/// keys, and dispatches each visited object to `ledgers` until the segments
/// are exhausted or a limit stops the audit.
async fn scan_segments<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, B>,
    ledgers: &mut Ledgers<'_>,
    counter_range: Option<&KeyRange>,
    reverse_range: Option<(&KeyRange, bool)>,
    segments: &[KeyRange],
) -> Result<()> {
    let mut counters = counter_range.map(PagedCursor::new);
    let mut reverses = reverse_range.map(|(range, audit)| ReverseState {
        cursor: PagedCursor::new(range),
        audit,
    });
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
    if reverses.as_ref().is_some_and(|state| state.audit) {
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
    reader: &mut SnapshotReader<'_, B>,
    tree_key: &TreeKey,
    tree_id: TreeId,
    manifest_root: Option<PartitionKey>,
    partition: PartitionKey,
    max_observed_id: &mut u64,
    counter_bytes: Option<Bytes>,
) -> Result<()> {
    let tk_hash = tree_key_hash(tree_key);
    let mut facts = PartitionFacts::new(partition);
    let mut saw_any_key = counter_bytes.is_some();
    let mut leaf_entries: Vec<(Bytes, Bytes)> = Vec::new();
    let mut leaf_entries_charged = 0_u64;

    let counter = decode_point(
        cx,
        counter_bytes.as_ref(),
        |_, raw| LeafCounter::decode(raw),
        |cx, &counter| cx.count_leaf_counter(counter),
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
            let key = match keys::decode_for_verify(cx.tree_key_types(), item.key()) {
                Ok(key) if key_in_scope(cx.manifest, &key) => key,
                _ => {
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
                VerifyKey::LeafEntry { id, .. } => {
                    if LeafEntry::validate_fields(cx.manifest, item.value()).is_err() {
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
                }
                VerifyKey::ChildEntry { child, .. } => {
                    let Ok(format) = ChildEntry::validate_format(
                        cx.manifest,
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
                }
                _ => match decode_and_absorb_partition_value(
                    &mut facts,
                    cx,
                    tk_hash,
                    &key,
                    item.value(),
                    false,
                ) {
                    Ok(Some(PartitionTransition::DrainingSplit { left, right })) => {
                        *max_observed_id = (*max_observed_id).max(left.get()).max(right.get());
                    }
                    Ok(Some(PartitionTransition::ReceivingSplit { source })) => {
                        *max_observed_id = (*max_observed_id).max(source.get());
                    }
                    Ok(_) => {}
                    Err(()) => {
                        let (_, record_id) = key_context(&key);
                        cx.issue(
                            VerifyIssueKind::InvalidEncoding,
                            Some(tree_key),
                            Some(partition),
                            record_id,
                        );
                    }
                },
            }
        }
        cx.release_memory(page_bytes);
    }

    if cx.truncated() {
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
            reader,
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
async fn verify_leaf_entries<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, B>,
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
        let responses = reader.batch_get(batch_keys).await?;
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
        for (slot, ((_id, raw_leaf_entry), pair)) in chunk.iter().zip(pairs).enumerate() {
            if cx.truncated() {
                break;
            }
            let record = decode_point(
                cx,
                pair[0].as_ref(),
                |manifest, raw| VectorRecord::decode(manifest, raw),
                |cx, _| cx.count_vector_record(),
            );
            let location = decode_point(
                cx,
                pair[1].as_ref(),
                |manifest, raw| RecordLocation::decode(manifest, raw),
                |cx, _| cx.count_record_location(),
            );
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
                let expected_field_bytes =
                    LeafEntry::encode_fields(cx.manifest, &expected_leaf_fields)?;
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
            let mismatched_slots = context
                .compute(move |options| {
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
                })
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
        let key = match keys::decode_for_verify(cx.tree_key_types(), item.key()) {
            Ok(key) => key,
            Err(_) => {
                cx.issue(VerifyIssueKind::InvalidEncoding, None, None, None);
                return;
            }
        };
        if !key_in_scope(cx.manifest, &key) {
            self.report_invalid(cx, &key);
            return;
        }

        // Record Groups sort after the Manifest and before Tree Manifests and
        // partition bodies; their group checks finalize when the first
        // tree-scoped kind arrives (idempotent).
        if let Some(records) = self.records.as_deref_mut()
            && matches!(
                key,
                VerifyKey::TreeManifest { .. }
                    | VerifyKey::TreeReverse { .. }
                    | VerifyKey::Header { .. }
                    | VerifyKey::LeafCounter { .. }
                    | VerifyKey::LeafCenter { .. }
                    | VerifyKey::LeafEntry { .. }
                    | VerifyKey::ChildEntry { .. }
                    | VerifyKey::ChildDelta { .. }
            )
        {
            records.finalize_groups(cx);
        }

        match &key {
            VerifyKey::Record { id, .. } => {
                let Some(records) = self.records.as_deref_mut() else {
                    self.report_invalid(cx, &key);
                    return;
                };
                if records
                    .validate_and_note_record(cx, id, item.value())
                    .is_err()
                {
                    self.report_invalid(cx, &key);
                }
            }
            VerifyKey::Location { id, .. } => {
                let Ok(location) = RecordLocation::decode(cx.manifest, item.value()) else {
                    self.report_invalid(cx, &key);
                    return;
                };
                cx.count_record_location();
                if let Some(records) = self.records.as_deref_mut() {
                    records.note_location(cx, id, location);
                }
            }
            VerifyKey::Payload { id, .. } => {
                if OpaquePayload::validate(item.value()).is_err() {
                    self.report_invalid(cx, &key);
                    return;
                }
                cx.count_other();
                if let Some(records) = self.records.as_deref_mut() {
                    records.note_payload(cx, id);
                }
            }
            VerifyKey::TreeManifest { tree_key, .. } => {
                let Ok(tree_manifest) = TreeManifest::decode(cx.manifest, item.value()) else {
                    self.report_invalid(cx, &key);
                    return;
                };
                cx.count_tree_manifest();
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.note_tree_manifest(tree_key, tree_manifest);
                }
            }
            VerifyKey::TreeReverse { tree_id, .. } => {
                let Ok(reverse) = TreeReverse::decode(cx.manifest, item.value()) else {
                    self.report_invalid(cx, &key);
                    return;
                };
                cx.count_other();
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.absorb_tree_reverse(cx, *tree_id, reverse.tree_key());
                }
            }
            VerifyKey::LeafEntry {
                tree_id,
                partition,
                id,
                ..
            } => {
                let Ok(fields_bytes) = LeafEntry::validate_fields(cx.manifest, item.value()) else {
                    self.report_invalid(cx, &key);
                    return;
                };
                cx.count_entry();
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
            }
            VerifyKey::ChildEntry {
                tree_id,
                partition,
                child,
                ..
            } => {
                let Ok(format) = ChildEntry::validate_format(
                    cx.manifest,
                    item.value(),
                    &mut cx.child_entry_scratch,
                ) else {
                    self.report_invalid(cx, &key);
                    return;
                };
                cx.count_entry();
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
            }
            VerifyKey::Header {
                tree_id, partition, ..
            }
            | VerifyKey::LeafCounter {
                tree_id, partition, ..
            }
            | VerifyKey::LeafCenter {
                tree_id, partition, ..
            }
            | VerifyKey::ChildDelta {
                tree_id, partition, ..
            } => {
                if let Some(topology) = self.topology.as_deref_mut() {
                    let mut bad = false;
                    topology.with_partition(cx, *tree_id, *partition, |facts, cx, hash| {
                        bad = decode_and_absorb_partition_value(
                            facts,
                            cx,
                            hash,
                            &key,
                            item.value(),
                            true,
                        )
                        .is_err();
                    });
                    if bad {
                        self.report_invalid(cx, &key);
                    }
                }
            }
            VerifyKey::KeyAllocator(_) => {
                // Mark `0x07` present before decoding so a corrupt KeyAllocator
                // emits one `InvalidEncoding` without a spurious `Reachability`.
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.note_key_allocator_present();
                }
                let Ok(allocator) = KeyAllocator::decode(item.value()) else {
                    self.report_invalid(cx, &key);
                    return;
                };
                cx.count_other();
                if let Some(topology) = self.topology.as_deref_mut() {
                    topology.note_key_allocator(allocator.high_water());
                }
            }
            // Persistent Structure Maintenance hints are advisory scheduling
            // pointers; validate their empty canonical value (`b""`) fail-closed.
            VerifyKey::MaintenanceHint { .. } => {
                if validate_maintenance_hint(item.value()).is_err() {
                    self.report_invalid(cx, &key);
                    return;
                }
                cx.count_other();
            }
            // The Manifest was validated before the scan; verify its framing
            // and index binding in place.
            VerifyKey::Manifest(id) => {
                if IndexManifest::decode_for_id(*id, item.value()).is_err() {
                    self.report_invalid(cx, &key);
                    return;
                }
                cx.count_other();
            }
            // `BuildState` (`0x06`) and `UnitAttempt` (`0x09`) are deleted
            // atomically on activation, so any leftover key is reported as
            // invalid while still counting well-formed decoded objects.
            VerifyKey::BuildState(_) => {
                if BuildState::decode(item.value()).is_ok() {
                    cx.count_other();
                }
                self.report_invalid(cx, &key);
            }
            VerifyKey::UnitAttempt { .. } => {
                if UnitAttempt::decode(item.value()).is_ok() {
                    cx.count_other();
                }
                self.report_invalid(cx, &key);
            }
        }
    }

    /// Reports one undecodable or unexpected object as `InvalidEncoding` with
    /// its safe identifying context.
    fn report_invalid(&self, cx: &mut Context<'_>, key: &VerifyKey) {
        let hash = match key {
            VerifyKey::TreeManifest { tree_key, .. } => tree_key_hash(tree_key),
            _ => key
                .tree_id()
                .and_then(|tid| self.topology.as_deref().map(|t| t.tree_key_hash_for(tid)))
                .unwrap_or([0; 32]),
        };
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
        reader: &mut SnapshotReader<'_, B>,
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
        reader: &mut SnapshotReader<'_, B>,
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
        reader: &mut SnapshotReader<'_, B>,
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
    reader: &mut SnapshotReader<'_, B>,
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
    reader: &mut SnapshotReader<'_, B>,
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
        if reverses.audit {
            cx.charge_object();
            if cx.truncated() {
                return Ok(());
            }
            ledgers.process(cx, item);
        } else if let Ok(tree_id) = keys::parse_tree_reverse_key(cx.index(), item.key())
            && cx.manifest.allows_tree_id(tree_id)
            && let Ok(reverse) = TreeReverse::decode(cx.manifest, item.value())
            && let Some(topology) = ledgers.topology.as_deref_mut()
        {
            topology.set_lookup_reverse(tree_id, reverse.tree_key());
        }
    }
    Ok(())
}

/// Returns `true` when `key` belongs to `manifest`'s Logical Index ID and
/// satisfies its Tree ID schema rules.
fn key_in_scope(manifest: &IndexManifest, key: &VerifyKey) -> bool {
    key.index() == manifest.logical_index_id()
        && key.tree_id().is_none_or(|tid| manifest.allows_tree_id(tid))
}

/// Decodes, counts, and dispatches one partition-scoped value (`Header`,
/// `LeafCenter`, `ChildDelta`, and optionally `LeafCounter`) into `facts`.
fn decode_and_absorb_partition_value(
    facts: &mut PartitionFacts,
    cx: &mut Context<'_>,
    tk_hash: [u8; 32],
    key: &VerifyKey,
    raw_value: &[u8],
    allow_counter: bool,
) -> std::result::Result<Option<PartitionTransition>, ()> {
    match key {
        VerifyKey::Header { partition, .. } => {
            let header =
                StoredHeader::decode_for_partition(*partition, raw_value).map_err(|_| ())?;
            cx.count_header(&header);
            let transition = header.transition();
            facts.absorb_header(header);
            Ok(Some(transition))
        }
        VerifyKey::LeafCounter { .. } if allow_counter => {
            let counter = LeafCounter::decode(raw_value).map_err(|_| ())?;
            cx.count_leaf_counter(counter);
            facts.absorb_leaf_counter(counter);
            Ok(None)
        }
        VerifyKey::LeafCenter { .. } => {
            let center = LeafCenterValue::decode_center(cx.manifest, raw_value).map_err(|_| ())?;
            cx.count_other();
            facts.absorb_leaf_center(center);
            Ok(None)
        }
        VerifyKey::ChildDelta { epoch, .. } => {
            let delta = ChildDelta::decode(cx.manifest, raw_value).map_err(|_| ())?;
            cx.count_other();
            facts.absorb_child_delta(cx, tk_hash, *epoch, delta.added_format());
            Ok(None)
        }
        _ => Err(()),
    }
}

/// Extracts the safe partition and Record ID context of a decoded key.
fn key_context(key: &VerifyKey) -> (Option<PartitionKey>, Option<Bytes>) {
    let partition = match key {
        VerifyKey::Header { partition, .. }
        | VerifyKey::LeafCounter { partition, .. }
        | VerifyKey::LeafCenter { partition, .. }
        | VerifyKey::LeafEntry { partition, .. }
        | VerifyKey::ChildEntry { partition, .. }
        | VerifyKey::ChildDelta { partition, .. }
        | VerifyKey::MaintenanceHint { partition, .. } => Some(*partition),
        _ => None,
    };
    let record_id = match key {
        VerifyKey::Record { id, .. }
        | VerifyKey::Location { id, .. }
        | VerifyKey::Payload { id, .. }
        | VerifyKey::LeafEntry { id, .. } => Some(id.clone()),
        _ => None,
    };
    (partition, record_id)
}

/// Charges one scanned page's actual encoded bytes.
fn page_item_bytes(item: &ScanItem) -> u64 {
    (item.key().len() as u64).saturating_add(item.value().len() as u64)
}
