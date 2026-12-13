//! Bounded read-only verification of a Logical Index, one tree, or one partition.
//!
//! [`verify`], [`verify_tree`], and [`verify_partition`] implement the
//! verification contracts of ADR 0019 and `docs/design/runtime-operations.md` §6:
//!
//! - [`verify`] streams the full index-owned keyspace in `O(1)` record-ledger
//!   memory: adjacent `RecordGroup` (`0x01`) entries validate exact
//!   `Record`+`Location` pairing, orphan `Payload` absence, and canonical
//!   `TreeKey` agreement immediately, while dual commutative 128-bit wrapping
//!   sums (`membership_sum` and `projection_sum`) plus exact counts prove
//!   1-to-1 `(Record, Location, LeafEntry)` membership and non-Tree-Key field
//!   projection equality across `0x01` and `0x04`. Tree topology, exact counts,
//!   `ChildEntry` digests, `ChildDelta` windows, complete local CSR graphs, and
//!   allocator high-water marks are audited in the same ordered pass. Under
//!   [`VerifyMode::SingleSnapshot`], one backend read transaction pins the whole
//!   audit; under [`VerifyMode::Quiescent`], [`SnapshotReader`] proactively
//!   renews the read snapshot at scan-page boundaries (re-validating the Active
//!   `IndexManifest` each time) so large audits complete on short-snapshot
//!   backends such as FoundationDB when writes are paused.
//! - [`verify_tree`] audits a single Tree Key's `TreeManifest`, `LeafCounter`s,
//!   partition bodies, topology, counts, and local CSR graphs without scanning
//!   unrelated trees or the `RecordGroup` family.
//! - [`verify_partition`] audits one partition in a single short read snapshot
//!   and, for a Leaf Partition, performs a batched read of every entry's
//!   `VectorRecord` and `RecordLocation` to verify bidirectional location
//!   agreement, exact field projections, and 100% bit-exact RaBitQ code bytes
//!   against the leaf's `LeafCenter`.
//!
//! Reaching the issue, object, or memory limit stops the audit and returns the
//! collected issues with `complete: false`; finalization never runs on a
//! truncated pass, so a partial walk cannot invent findings. Verification never
//! writes, repairs, spills, or samples.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_128_with_seed;

use crate::api::{
    DataType, Error, ErrorKind, LogicalIndexId, PartitionKey, Result, VerifyIssue, VerifyIssueKind,
    VerifyMode, VerifyObjectCounts, VerifyOptions, VerifyReport, VerifyTopology,
};
use crate::observe::metrics;
use crate::search::rabitq::{self, LeafCenter, ValidatedRaBitQ};
use crate::storage::backend::{Backend, ReadOps, ScanItem, ScanLimits, ScanPage};
use crate::storage::keys::{self, KeyRange, LogicalKey, TreeKey, tree_key_hash};
use crate::storage::maintenance_hints;
use crate::storage::values::{
    IndexManifest, LeafEntry, PartitionState, PersistentValue, StoredHeader, ValueCodec, source,
};

use super::compute::controlled_compute;
use super::reads::open_validated_read;
use super::{OperationContext, check_control};

mod graphs;
mod limits;
mod records;
mod topology;

use limits::Limits;
use records::RecordLedger;
use topology::{LeafEntryItem, PartitionFacts, TopologyLedger};

/// Domain-separates the Leaf Entry projection fingerprint.
const ENTRY_FINGERPRINT_DOMAIN: u64 = 0x4b54_414e_4e01_b1a2;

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
/// [`verify_partition`]. Covers typical `leaf_max = 512` leaves in one RTT
/// while keeping over-full leaves bounded in memory.
const PARTITION_RECORD_BATCH: usize = 512;

/// Runs the bounded read-only audit of one Logical Index.
pub(crate) async fn verify<B: Backend>(
    context: &OperationContext<B>,
    manifest: &IndexManifest,
    options: VerifyOptions,
) -> Result<VerifyReport> {
    context.checkpoint()?;
    let mut reader = SnapshotReader::open(context.backend_ref(), manifest, options.mode()).await?;

    let mut cx = Context::new(manifest, &options);
    let partition_key_high_water = check_allocators(&mut cx, &mut reader).await?;
    scan_index(&mut cx, context, &mut reader, partition_key_high_water).await?;
    let report = cx.finish();
    metrics::verify_report(&report);
    Ok(report)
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
    let (partition_key_high_water, tree_manifest) =
        read_tree_metadata(&mut cx, &mut reader, tree_key).await?;
    if !cx.truncated() {
        scan_tree(
            &mut cx,
            context,
            &mut reader,
            tree_key,
            partition_key_high_water,
            tree_manifest,
        )
        .await?;
    }
    let report = cx.finish();
    metrics::verify_report(&report);
    Ok(report)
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
    let txn = open_validated_read(context.backend_ref(), manifest).await?;
    let mut raw = txn.into_raw();

    let mut cx = Context::new(manifest, &options);
    let (high_water, counter_bytes) =
        read_partition_metadata(&mut cx, &mut raw, tree_key, partition).await?;
    if !cx.truncated() {
        audit_partition(
            &mut cx,
            context,
            &mut raw,
            tree_key,
            partition,
            high_water,
            counter_bytes,
        )
        .await?;
    }
    let report = cx.finish();
    metrics::verify_report(&report);
    Ok(report)
}

/// Snapshot reader supporting both strict single-snapshot audits and proactive
/// page-boundary renewals under [`VerifyMode::Quiescent`].
struct SnapshotReader<'b, 'm, B: Backend> {
    backend: &'b B,
    manifest: &'m IndexManifest,
    mode: VerifyMode,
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

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        let raw = self
            .raw
            .as_mut()
            .ok_or_else(|| Error::new(ErrorKind::Backend))?;
        raw.batch_get(keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        if self.mode == VerifyMode::Quiescent
            && (self.pages_since_renewal >= QUIESCENT_RENEWAL_PAGES
                || self.opened_at.elapsed() >= QUIESCENT_RENEWAL_INTERVAL)
        {
            self.renew().await?;
        }
        let raw = self
            .raw
            .as_mut()
            .ok_or_else(|| Error::new(ErrorKind::Backend))?;
        let page = raw.scan(range, limits).await?;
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
pub(super) struct Context<'m> {
    /// The opened handle's validated Manifest.
    pub(super) manifest: &'m IndexManifest,
    /// The canonical value decoder bound to the Manifest.
    codec: ValueCodec<'m>,
    /// The ordered Tree Key field types required by key decoding.
    tree_key_types: Box<[DataType]>,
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
            tree_key_hash: tree_key.map(tree_key_hash).unwrap_or([0; 32]),
            partition_key: partition.unwrap_or(PartitionKey::INITIAL_ROOT),
            record_id,
        });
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
                self.counts.partitions = self.counts.partitions.saturating_add(1);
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
                    PartitionState::Merging => &mut states.merging,
                };
                *count = count.saturating_add(1);
            }
            PersistentValue::LeafCounter(counter) => {
                self.counts.partitions = self.counts.partitions.saturating_add(1);
                self.note_entries(1, u32::try_from(counter.entry_count()).unwrap_or(u32::MAX));
            }
            PersistentValue::LeafCenter(_) => {
                self.counts.partitions = self.counts.partitions.saturating_add(1);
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

    fn finish(self) -> VerifyReport {
        VerifyReport {
            complete: !self.truncated,
            issues: self.issues,
            objects: self.counts,
            topology: self.topology,
        }
    }
}

/// The canonical Leaf Entry non-Tree-Key field fingerprint compared across the
/// Record–Location–Leaf conservation sums.
pub(super) fn entry_fingerprint(canonical: &[u8]) -> [u8; 16] {
    xxh3_128_with_seed(canonical, ENTRY_FINGERPRINT_DOMAIN).to_le_bytes()
}

/// Decodes the index-scoped `PartitionKeyAllocator`, reporting missing or
/// malformed bytes through `cx`.
fn decode_partition_key_allocator(
    cx: &mut Context<'_>,
    bytes: Option<Bytes>,
    count_object: bool,
) -> Option<PartitionKey> {
    match bytes {
        Some(bytes) => {
            let decoded = ValueCodec::bootstrap()
                .decode(&LogicalKey::PartitionKeyAllocator(cx.index()), bytes);
            match decoded {
                Ok(PersistentValue::PartitionKeyAllocator(allocator)) => {
                    if count_object {
                        cx.count(&PersistentValue::PartitionKeyAllocator(allocator));
                    }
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

/// Checks the namespace `IndexIdAllocator` high-water mark against this Logical
/// Index ID and reads the index-wide `PartitionKeyAllocator` in one batched
/// snapshot read.
async fn check_allocators<B: Backend>(
    cx: &mut Context<'_>,
    reader: &mut SnapshotReader<'_, '_, B>,
) -> Result<Option<PartitionKey>> {
    cx.charge_object();
    if cx.truncated() {
        return Ok(None);
    }
    let values = reader
        .batch_get(vec![
            Bytes::from(keys::index_id_allocator_key()),
            Bytes::from(keys::partition_key_allocator_key(cx.index())),
        ])
        .await?;
    let mut values = values.into_iter();
    let (Some(ns_bytes), Some(pk_bytes)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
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
    // `PartitionKeyAllocator` is counted when visited during the index scan.
    let partition_key_high_water = decode_partition_key_allocator(cx, pk_bytes, false);
    Ok(partition_key_high_water)
}

/// Reads the index-wide `PartitionKeyAllocator` and one tree's `TreeManifest`
/// in a single batched snapshot read for [`verify_tree`].
async fn read_tree_metadata<B: Backend>(
    cx: &mut Context<'_>,
    reader: &mut SnapshotReader<'_, '_, B>,
    tree_key: &TreeKey,
) -> Result<(
    Option<PartitionKey>,
    Option<crate::storage::values::TreeManifest>,
)> {
    cx.charge_object();
    if cx.truncated() {
        return Ok((None, None));
    }
    let values = reader
        .batch_get(vec![
            Bytes::from(keys::partition_key_allocator_key(cx.index())),
            Bytes::from(keys::tree_manifest_key(cx.index(), tree_key)),
        ])
        .await?;
    let mut values = values.into_iter();
    let (Some(pk_bytes), Some(tm_bytes)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let high_water = decode_partition_key_allocator(cx, pk_bytes, true);
    let tree_manifest = match tm_bytes {
        Some(bytes) => {
            cx.charge_object();
            if cx.truncated() {
                return Ok((high_water, None));
            }
            let key = LogicalKey::TreeManifest {
                index: cx.index(),
                tree_key: tree_key.clone(),
            };
            match cx.codec.decode(&key, bytes) {
                Ok(PersistentValue::TreeManifest(manifest)) => {
                    cx.count(&PersistentValue::TreeManifest(manifest));
                    Some(manifest)
                }
                Ok(_) | Err(_) => {
                    cx.issue(VerifyIssueKind::InvalidEncoding, Some(tree_key), None, None);
                    None
                }
            }
        }
        None => None,
    };
    Ok((high_water, tree_manifest))
}

/// Reads the index-wide `PartitionKeyAllocator` and one partition's
/// `LeafCounter` in a single batched snapshot read for [`verify_partition`].
async fn read_partition_metadata<T: ReadOps>(
    cx: &mut Context<'_>,
    raw: &mut T,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<(Option<PartitionKey>, Option<Bytes>)> {
    cx.charge_object();
    if cx.truncated() {
        return Ok((None, None));
    }
    let values = raw
        .batch_get(vec![
            Bytes::from(keys::partition_key_allocator_key(cx.index())),
            Bytes::from(keys::leaf_counter_key(cx.index(), tree_key, partition)),
        ])
        .await?;
    let mut values = values.into_iter();
    let (Some(pk_bytes), Some(counter_bytes)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let high_water = decode_partition_key_allocator(cx, pk_bytes, true);
    Ok((high_water, counter_bytes))
}

/// Scans the index-owned key space in one ordered pass, dispatching every
/// decoded object to its ledger, then runs cross-range finalization.
async fn scan_index<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, '_, B>,
    partition_key_high_water: Option<PartitionKey>,
) -> Result<()> {
    let mut ledgers = Ledgers {
        records: Some(RecordLedger::new(cx.manifest)?),
        topology: TopologyLedger::new(partition_key_high_water),
        graphs: graphs::GraphLedger::default(),
    };
    let index = keys::index_range(cx.index());
    let counter_range = keys::leaf_counter_range(cx.index());
    let mut counters = CounterCursor::new(&counter_range);
    // The main walk skips the counter family, which `counters` merges in.
    let segments = [
        (index.start().to_vec(), counter_range.start().to_vec()),
        (counter_range.end().to_vec(), index.end().to_vec()),
    ];
    for (mut start, end) in segments {
        while !cx.truncated() {
            context.checkpoint()?;
            let page = reader
                .scan(&KeyRange::new(start, end.clone()), VERIFY_SCAN)
                .await?;
            let page_bytes = page.items().iter().map(page_item_bytes).sum();
            cx.charge_memory(page_bytes);
            for item in page.items() {
                counters
                    .merge_before(cx, context, reader, &mut ledgers, Some(item.key()))
                    .await?;
                cx.charge_object();
                if cx.truncated() {
                    break;
                }
                ledgers.process(cx, item, context).await?;
            }
            cx.release_memory(page_bytes);
            match page.next_start() {
                Some(next) => start = next.to_vec(),
                None => break,
            }
        }
    }
    counters
        .merge_before(cx, context, reader, &mut ledgers, None)
        .await?;
    counters.release(cx);
    let Ledgers {
        records,
        mut topology,
        mut graphs,
    } = ledgers;
    // A truncated pass stops where it is: finalizing partial accumulators
    // would report findings the unvisited remainder could contradict.
    if cx.truncated() {
        return Ok(());
    }
    graphs.finish(cx, context).await?;
    if cx.truncated() {
        return Ok(());
    }
    let mut records = records.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    records.finalize_groups(cx);
    topology.finish(cx);
    if !cx.truncated() {
        records.finish(cx);
    }
    Ok(())
}

/// Scans one tree's `Partition` and `LeafCounter` key ranges in merged order,
/// validating topology, counts, digests, deltas, and complete local CSR graphs.
async fn scan_tree<B: Backend>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    reader: &mut SnapshotReader<'_, '_, B>,
    tree_key: &TreeKey,
    partition_key_high_water: Option<PartitionKey>,
    tree_manifest: Option<crate::storage::values::TreeManifest>,
) -> Result<()> {
    let mut ledgers = Ledgers {
        records: None,
        topology: TopologyLedger::new(partition_key_high_water),
        graphs: graphs::GraphLedger::default(),
    };
    if let Some(manifest) = tree_manifest {
        ledgers.topology.note_tree_manifest(cx, tree_key, manifest);
    }
    let counter_range = keys::tree_leaf_counter_range(cx.index(), tree_key);
    let part_range = keys::tree_partition_range(cx.index(), tree_key);
    let mut counters = CounterCursor::new(&counter_range);
    let mut start = part_range.start().to_vec();
    let end = part_range.end().to_vec();
    while !cx.truncated() {
        context.checkpoint()?;
        let page = reader
            .scan(&KeyRange::new(start, end.clone()), VERIFY_SCAN)
            .await?;
        let page_bytes = page.items().iter().map(page_item_bytes).sum();
        cx.charge_memory(page_bytes);
        for item in page.items() {
            counters
                .merge_before(cx, context, reader, &mut ledgers, Some(item.key()))
                .await?;
            cx.charge_object();
            if cx.truncated() {
                break;
            }
            ledgers.process(cx, item, context).await?;
        }
        cx.release_memory(page_bytes);
        match page.next_start() {
            Some(next) => start = next.to_vec(),
            None => break,
        }
    }
    counters
        .merge_before(cx, context, reader, &mut ledgers, None)
        .await?;
    counters.release(cx);
    if cx.truncated() {
        return Ok(());
    }
    ledgers.graphs.finish(cx, context).await?;
    if cx.truncated() {
        return Ok(());
    }
    ledgers.topology.finish(cx);
    Ok(())
}

/// Audits one partition's bodies, local graph, and (for Leaf Partitions)
/// batched `VectorRecord` + `RecordLocation` + full RaBitQ agreement in one
/// snapshot.
async fn audit_partition<B: Backend, T: ReadOps>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    raw: &mut T,
    tree_key: &TreeKey,
    partition: PartitionKey,
    high_water: Option<PartitionKey>,
    counter_bytes: Option<Bytes>,
) -> Result<()> {
    let mut facts = PartitionFacts::new(partition);
    cx.charge_memory(facts.charged());
    if cx.truncated() {
        return Ok(());
    }
    let mut graphs = graphs::GraphLedger::default();
    let mut saw_any_key = false;
    let mut leaf_entries: Vec<(Bytes, Bytes)> = Vec::new();
    let mut leaf_entries_charged = 0_u64;

    if let Some(bytes) = counter_bytes {
        saw_any_key = true;
        cx.charge_object();
        if !cx.truncated() {
            let key = LogicalKey::LeafCounter {
                index: cx.index(),
                tree_key: tree_key.clone(),
                partition,
            };
            match cx.codec.decode(&key, bytes) {
                Ok(PersistentValue::LeafCounter(counter)) => {
                    cx.count(&PersistentValue::LeafCounter(counter));
                    facts.absorb_leaf_counter(counter);
                }
                Ok(_) | Err(_) => {
                    cx.issue(
                        VerifyIssueKind::InvalidEncoding,
                        Some(tree_key),
                        Some(partition),
                        None,
                    );
                }
            }
        }
    }

    let range = keys::partition_range(cx.index(), tree_key, partition);
    let mut start = range.start().to_vec();
    let end = range.end().to_vec();
    while !cx.truncated() {
        context.checkpoint()?;
        let page = raw
            .scan(&KeyRange::new(start, end.clone()), VERIFY_SCAN)
            .await?;
        let page_bytes = page.items().iter().map(page_item_bytes).sum();
        cx.charge_memory(page_bytes);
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
            graphs.observe(cx, &key, &value, context).await?;
            if cx.truncated() {
                break;
            }
            cx.count(&value);
            match (&key, value) {
                (LogicalKey::Header { .. }, PersistentValue::PartitionHeader(header)) => {
                    facts.absorb_header(header);
                }
                (LogicalKey::LeafCenter { .. }, PersistentValue::LeafCenter(center)) => {
                    facts.absorb_leaf_center(center.into_center());
                }
                (LogicalKey::LeafEntry { id, .. }, PersistentValue::LeafEntry(_)) => {
                    facts.absorb_leaf_entry(cx, tree_key, id);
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
                (LogicalKey::ChildEntry { child, .. }, PersistentValue::ChildEntry(_)) => {
                    let _ = facts.absorb_child_entry(cx, tree_key, *child, item.value());
                }
                (LogicalKey::ChildDelta { epoch, .. }, PersistentValue::ChildDelta(_)) => {
                    facts.absorb_child_delta(*epoch);
                }
                (LogicalKey::GraphDescriptor { .. }, PersistentValue::GraphDescriptor(_))
                | (LogicalKey::GraphChunk { .. }, PersistentValue::GraphChunk(_)) => {}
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
        match page.next_start() {
            Some(next) => start = next.to_vec(),
            None => break,
        }
    }

    if cx.truncated() {
        cx.release_memory(facts.charged());
        cx.release_memory(leaf_entries_charged);
        return Ok(());
    }
    if !saw_any_key {
        cx.release_memory(facts.charged());
        graphs.finish(cx, context).await?;
        cx.release_memory(leaf_entries_charged);
        return Ok(());
    }

    if high_water.is_some_and(|hw| partition > hw) {
        cx.issue(
            VerifyIssueKind::CountMismatch,
            Some(tree_key),
            Some(partition),
            None,
        );
    }
    graphs.finish(cx, context).await?;
    let (_summary, leaf_center) = facts.finish_and_validate(cx, tree_key);
    if !cx.truncated() && !leaf_entries.is_empty() {
        verify_leaf_entries(
            cx,
            context,
            raw,
            tree_key,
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
async fn verify_leaf_entries<B: Backend, T: ReadOps>(
    cx: &mut Context<'_>,
    context: &OperationContext<B>,
    raw: &mut T,
    tree_key: &TreeKey,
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
                keys::record_key(cx.index(), id).map_err(|_| Error::new(ErrorKind::Corruption))?,
            ));
            batch_keys.push(Bytes::from(
                keys::location_key(cx.index(), id)
                    .map_err(|_| Error::new(ErrorKind::Corruption))?,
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

        let mut slot_issues: Vec<Option<(VerifyIssueKind, bool)>> = vec![None; chunk.len()];
        let mut rabitq_work: Vec<(usize, Box<[f32]>, Bytes)> = Vec::new();

        let (pairs, _) = responses.as_chunks::<2>();
        for (slot, ((id, raw_leaf_entry), pair)) in chunk.iter().zip(pairs).enumerate() {
            if cx.truncated() {
                break;
            }
            let record_value = match &pair[0] {
                Some(bytes) => {
                    cx.charge_object();
                    if cx.truncated() {
                        break;
                    }
                    let key = LogicalKey::Record {
                        index: cx.index(),
                        id: id.clone(),
                    };
                    match cx.codec.decode(&key, bytes.clone()) {
                        Ok(PersistentValue::VectorRecord(record)) => {
                            cx.count(&PersistentValue::VectorRecord(record.clone()));
                            Some(Ok(record))
                        }
                        Ok(_) | Err(_) => Some(Err(())),
                    }
                }
                None => None,
            };
            let location_value = match &pair[1] {
                Some(bytes) => {
                    cx.charge_object();
                    if cx.truncated() {
                        break;
                    }
                    let key = LogicalKey::Location {
                        index: cx.index(),
                        id: id.clone(),
                    };
                    match cx.codec.decode(&key, bytes.clone()) {
                        Ok(PersistentValue::RecordLocation(location)) => {
                            cx.count(&PersistentValue::RecordLocation(location.clone()));
                            Some(Ok(location))
                        }
                        Ok(_) | Err(_) => Some(Err(())),
                    }
                }
                None => None,
            };

            let record = match record_value {
                Some(Ok(record)) => Some(record),
                Some(Err(())) => {
                    slot_issues[slot] = Some((VerifyIssueKind::InvalidEncoding, false));
                    continue;
                }
                None => None,
            };
            let location = match location_value {
                Some(Ok(location)) => Some(location),
                Some(Err(())) => {
                    slot_issues[slot] = Some((VerifyIssueKind::InvalidEncoding, false));
                    continue;
                }
                None => None,
            };

            let (Some(record), Some(location)) = (record, location) else {
                slot_issues[slot] = Some((VerifyIssueKind::Membership, true));
                continue;
            };
            let (loc_tree_key, loc_leaf) = location.into_parts();
            if loc_tree_key != *tree_key || loc_leaf != partition {
                slot_issues[slot] = Some((VerifyIssueKind::Membership, true));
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
                slot_issues[slot] = Some((VerifyIssueKind::RecordProjectionMismatch, true));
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
                slot_issues[slot] = Some((VerifyIssueKind::RecordProjectionMismatch, true));
            }
        }

        for (slot, issue) in slot_issues.into_iter().enumerate() {
            if cx.truncated() {
                break;
            }
            if let Some((kind, with_partition)) = issue {
                let id = chunk[slot].0.clone();
                if with_partition {
                    cx.issue(kind, Some(tree_key), Some(partition), Some(id));
                } else {
                    cx.issue(kind, None, None, Some(id));
                }
            }
        }
        cx.release_memory(response_bytes);
    }

    Ok(())
}

/// The per-scan join state every decoded object is dispatched to.
struct Ledgers {
    records: Option<RecordLedger>,
    topology: TopologyLedger,
    graphs: graphs::GraphLedger,
}

impl Ledgers {
    async fn process<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        item: &ScanItem,
        context: &OperationContext<B>,
    ) -> Result<()> {
        process_item(
            cx,
            self.records.as_mut(),
            &mut self.topology,
            &mut self.graphs,
            item,
            context,
        )
        .await
    }
}

/// A paged cursor over the `LeafCounter` family that feeds each counter into
/// the main walk just before the first key of its owning partition (or of a
/// later partition, leaving a stray counter to its own empty partition).
struct CounterCursor {
    page: VecDeque<ScanItem>,
    page_bytes: u64,
    next_start: Option<Vec<u8>>,
    end: Vec<u8>,
}

impl CounterCursor {
    fn new(range: &KeyRange) -> Self {
        Self {
            page: VecDeque::new(),
            page_bytes: 0,
            next_start: Some(range.start().to_vec()),
            end: range.end().to_vec(),
        }
    }

    /// Processes every remaining counter that sorts at or before `bound` in the
    /// merged walk ([`keys::leaf_counter_precedes`]), or all when `bound` is
    /// `None`.
    async fn merge_before<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        context: &OperationContext<B>,
        reader: &mut SnapshotReader<'_, '_, B>,
        ledgers: &mut Ledgers,
        bound: Option<&Bytes>,
    ) -> Result<()> {
        while !cx.truncated() {
            if self.page.is_empty() {
                self.release(cx);
                let Some(start) = self.next_start.take() else {
                    return Ok(());
                };
                context.checkpoint()?;
                let page = reader
                    .scan(&KeyRange::new(start, self.end.clone()), VERIFY_SCAN)
                    .await?;
                self.next_start = page.next_start().map(|next| next.to_vec());
                self.page_bytes = page.items().iter().map(page_item_bytes).sum();
                cx.charge_memory(self.page_bytes);
                self.page = page.items().iter().cloned().collect();
                continue;
            }
            let Some(item) = self.page.pop_front_if(|item| {
                bound.is_none_or(|b| keys::leaf_counter_precedes(item.key(), b))
            }) else {
                return Ok(());
            };
            cx.charge_object();
            if cx.truncated() {
                return Ok(());
            }
            ledgers.process(cx, &item, context).await?;
        }
        Ok(())
    }

    /// Releases the buffered page's memory charge.
    fn release(&mut self, cx: &mut Context<'_>) {
        cx.release_memory(std::mem::take(&mut self.page_bytes));
        self.page.clear();
    }
}

/// Decodes and dispatches one scanned item to the ledgers.
async fn process_item<B: Backend>(
    cx: &mut Context<'_>,
    mut records: Option<&mut RecordLedger>,
    topology: &mut TopologyLedger,
    graphs: &mut graphs::GraphLedger,
    item: &ScanItem,
    context: &OperationContext<B>,
) -> Result<()> {
    let key = match keys::decode_key(cx.tree_key_types(), item.key()) {
        Ok(key) => key,
        Err(_) => {
            cx.issue(VerifyIssueKind::InvalidEncoding, None, None, None);
            return Ok(());
        }
    };
    let value = match cx.codec.decode(&key, item.value().clone()) {
        Ok(value) => value,
        Err(_) => {
            let tree_key = key.tree_key();
            let (partition, record_id) = key_context(&key);
            cx.issue(
                VerifyIssueKind::InvalidEncoding,
                tree_key,
                partition,
                record_id,
            );
            return Ok(());
        }
    };
    graphs.observe(cx, &key, &value, context).await?;
    if cx.truncated() {
        return Ok(());
    }
    cx.count(&value);
    // Record Groups sort after the Manifest and before Tree Manifests and
    // partition bodies; their group checks finalize when the first
    // tree-scoped kind arrives (idempotent).
    if let Some(records) = records.as_deref_mut()
        && matches!(
            key,
            LogicalKey::TreeManifest { .. }
                | LogicalKey::Header { .. }
                | LogicalKey::LeafCounter { .. }
                | LogicalKey::LeafCenter { .. }
                | LogicalKey::LeafEntry { .. }
                | LogicalKey::ChildEntry { .. }
                | LogicalKey::ChildDelta { .. }
        )
    {
        records.finalize_groups(cx);
    }
    match (&key, value) {
        (LogicalKey::Record { id, .. }, PersistentValue::VectorRecord(record)) => {
            if let Some(records) = records.as_deref_mut() {
                records.note_record(cx, id, &record);
            }
        }
        (LogicalKey::Location { id, .. }, PersistentValue::RecordLocation(location)) => {
            if let Some(records) = records.as_deref_mut() {
                records.note_location(cx, id, location);
            }
        }
        (LogicalKey::Payload { id, .. }, PersistentValue::OpaquePayload(_)) => {
            if let Some(records) = records.as_deref_mut() {
                records.note_payload(cx, id);
            }
        }
        (
            LogicalKey::TreeManifest { tree_key, .. },
            PersistentValue::TreeManifest(tree_manifest),
        ) => {
            topology.note_tree_manifest(cx, tree_key, tree_manifest);
        }
        (
            LogicalKey::Header {
                tree_key,
                partition,
                ..
            },
            PersistentValue::PartitionHeader(header),
        ) => {
            topology.absorb_header(cx, tree_key, *partition, header);
        }
        (
            LogicalKey::LeafCounter {
                tree_key,
                partition,
                ..
            },
            PersistentValue::LeafCounter(counter),
        ) => {
            topology.absorb_leaf_counter(cx, tree_key, *partition, counter);
        }
        (
            LogicalKey::LeafCenter {
                tree_key,
                partition,
                ..
            },
            PersistentValue::LeafCenter(center),
        ) => {
            topology.absorb_leaf_center(cx, tree_key, *partition, center.into_center());
        }
        (
            LogicalKey::LeafEntry {
                tree_key,
                partition,
                id,
                ..
            },
            PersistentValue::LeafEntry(_),
        ) => {
            topology.absorb_leaf_entry(
                cx,
                records,
                LeafEntryItem {
                    tree_key,
                    partition: *partition,
                    id,
                    raw_value: item.value(),
                },
            );
        }
        (
            LogicalKey::ChildEntry {
                tree_key,
                partition,
                child,
                ..
            },
            PersistentValue::ChildEntry(_),
        ) => {
            topology.absorb_child_entry(cx, tree_key, *partition, *child, item.value());
        }
        (
            LogicalKey::ChildDelta {
                tree_key,
                partition,
                epoch,
                ..
            },
            PersistentValue::ChildDelta(_),
        ) => {
            topology.absorb_child_delta(cx, tree_key, *partition, *epoch);
        }
        // Graph integrity was checked by the graph ledger.
        (LogicalKey::GraphDescriptor { .. }, PersistentValue::GraphDescriptor(_))
        | (LogicalKey::GraphChunk { .. }, PersistentValue::GraphChunk(_)) => {}
        // Persistent Structure Maintenance hints are advisory scheduling
        // pointers; their key framing (`TreeKey` + nonzero `PartitionKey`) and
        // empty canonical value (`b""`) were already validated fail-closed above.
        (LogicalKey::MaintenanceHint { .. }, PersistentValue::MaintenanceHint) => {}
        // The Manifest was validated before the scan; namespace keys cannot
        // sort inside the index-owned range, and a successful typed decode
        // always yields the key's value family. `BuildState` (`0x05`) is
        // deleted atomically on activation, so it is reported below.
        (LogicalKey::Manifest(_), _)
        | (LogicalKey::PartitionKeyAllocator(_), PersistentValue::PartitionKeyAllocator(_))
        | (LogicalKey::IndexIdAllocator, _)
        | (LogicalKey::IndexNameDirectory(_), _) => {}
        _ => {
            let (partition, record_id) = key_context(&key);
            cx.issue(
                VerifyIssueKind::InvalidEncoding,
                key.tree_key(),
                partition,
                record_id,
            );
        }
    }
    Ok(())
}

/// Returns the partition owner shared by issue context and graph-body auditing.
fn partition_key(key: &LogicalKey) -> Option<PartitionKey> {
    match key {
        LogicalKey::Header { partition, .. }
        | LogicalKey::LeafCounter { partition, .. }
        | LogicalKey::LeafCenter { partition, .. }
        | LogicalKey::LeafEntry { partition, .. }
        | LogicalKey::ChildEntry { partition, .. }
        | LogicalKey::GraphDescriptor { partition, .. }
        | LogicalKey::GraphChunk { partition, .. }
        | LogicalKey::ChildDelta { partition, .. } => Some(*partition),
        _ => None,
    }
}

/// Extracts the safe partition and Record ID context of a decoded key.
fn key_context(key: &LogicalKey) -> (Option<PartitionKey>, Option<Bytes>) {
    let partition = match key {
        LogicalKey::MaintenanceHint { partition, .. } => Some(*partition),
        _ => partition_key(key),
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
