//! Test doubles and fixtures shared by core-crate unit tests.

use std::collections::{BTreeMap, VecDeque};
use std::future::ready;
use std::ops::Bound;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use bytes::Bytes;
use tokio::sync::Semaphore;

use crate::api::{
    DataType, Error, ErrorKind, IndexConfig, LogicalIndexId, PartitionKey, Result, TreeId, Value,
};

use super::backend::{
    AdmissionBudget, Backend, CommitStart, HardLimits, Mutation, ReadOps, ReadTxn, ScanLimits,
    ScanPage, ScanPageBuilder, TransactionSize, WriteTxn,
};
use super::keys::{self, KeyRange, TreeKey};
use super::values::{
    ChildEntry, IndexLifecycle, IndexManifest, LeafCenterValue, MAINTENANCE_HINT_VALUE,
    PartitionHeader, PartitionTransition, RecordLocation, TreeManifest, TreeReverse,
    child_entries_digest,
};
use super::{ReadLogicalTxn, WriteLogicalTxn};
use crate::search::rabitq::LeafCenter;

/// Returns a test Logical Index ID.
pub(crate) fn id(value: u64) -> LogicalIndexId {
    LogicalIndexId::new(value).expect("test Logical Index ID is nonzero")
}

/// Returns a test Partition Key.
pub(crate) fn pk(value: u64) -> PartitionKey {
    PartitionKey::new(value).expect("test Partition Key is nonzero")
}

/// Returns a test Tree ID.
pub(crate) fn tid(value: u64) -> TreeId {
    TreeId::new(value).expect("test Tree ID is nonzero")
}

/// Returns the canonical empty Tree Key for zero-Tree-Key indexes.
pub(crate) fn empty_tree_key() -> TreeKey {
    TreeKey::encode(&[], &[]).expect("empty Tree Key is canonical")
}

/// Returns the canonical single-field `i64` Tree Key.
pub(crate) fn i64_tree_key(value: i64) -> TreeKey {
    TreeKey::encode(&[DataType::I64], &[Value::I64(value)]).expect("canonical i64 Tree Key")
}

/// Builds an Active `IndexManifest` with a deterministic rotation seed.
pub(crate) fn test_manifest(index_id: u64, config: IndexConfig, seed: [u8; 32]) -> IndexManifest {
    IndexManifest::new(IndexLifecycle::Active, id(index_id), config, seed).expect("valid manifest")
}

/// Hard limits that no unit-test fixture reaches.
pub(crate) const fn limits() -> HardLimits {
    HardLimits {
        max_key_bytes: 10_000,
        max_value_bytes: 1 << 20,
    }
}

/// An admission budget that no unit-test fixture reaches; tests that depend
/// on one bound override that field with struct-update syntax.
pub(crate) const fn budget() -> AdmissionBudget {
    AdmissionBudget {
        max_mutations: 1_000,
        max_mutation_bytes: 1 << 20,
        mutation_key_overhead_bytes: 0,
    }
}

/// Committed topology rows of one tree, encoded through the real key and
/// value codecs so unit tests state partitions, edges, and records instead of
/// hand-encoding them key by key.
///
/// Rows live in one ordered map: seeding a key again replaces its value, which
/// is how tests rewrite one partition's state between cases.
#[derive(Clone)]
pub(crate) struct TopologyFixture<'m> {
    manifest: &'m IndexManifest,
    tree_id: TreeId,
    rows: BTreeMap<Vec<u8>, Vec<u8>>,
}

impl<'m> TopologyFixture<'m> {
    /// Starts an empty snapshot for `tree_id` of `manifest`'s Logical Index.
    pub(crate) fn new(manifest: &'m IndexManifest, tree_id: TreeId) -> Self {
        Self {
            manifest,
            tree_id,
            rows: BTreeMap::new(),
        }
    }

    fn index(&self) -> LogicalIndexId {
        self.manifest.logical_index_id()
    }

    /// Seeds one raw row, such as a corrupt value or a non-topology key.
    pub(crate) fn insert(
        &mut self,
        key: impl Into<Vec<u8>>,
        value: impl Into<Vec<u8>>,
    ) -> &mut Self {
        self.rows.insert(key.into(), value.into());
        self
    }

    /// Seeds the Index Manifest row.
    pub(crate) fn index_manifest(&mut self) -> &mut Self {
        let value = self.manifest.encode().expect("canonical manifest");
        self.insert(keys::manifest_key(self.index()), value)
    }

    /// Seeds `tree_key`'s `TreeManifest` naming `root` and its `TreeReverse`.
    pub(crate) fn tree(&mut self, tree_key: &TreeKey, root: PartitionKey) -> &mut Self {
        let reverse = TreeReverse::new(tree_key.clone())
            .encode(self.manifest)
            .expect("canonical TreeReverse");
        let (index, tree_id) = (self.index(), self.tree_id);
        self.insert(
            keys::tree_manifest_key(index, tree_key),
            TreeManifest::new(tree_id, root).encode(),
        )
        .insert(keys::tree_reverse_key(index, tree_id), reverse)
    }

    /// Seeds `partition`'s `Header` and, for a leaf, its `LeafCounter`.
    pub(crate) fn header(&mut self, partition: PartitionKey, header: PartitionHeader) -> &mut Self {
        for (key, value) in
            super::topology::header_entries(self.index(), self.tree_id, partition, header)
        {
            self.insert(key, value);
        }
        self
    }

    /// Seeds a `Ready` internal partition and its Child Entries, with the
    /// Header's entry count and child digest matching `children`.
    pub(crate) fn internal(
        &mut self,
        partition: PartitionKey,
        level: u32,
        cache_epoch: u64,
        parent_hint: Option<PartitionKey>,
        children: &[(PartitionKey, ChildEntry)],
    ) -> &mut Self {
        let digest = child_entries_digest(
            children
                .iter()
                .map(|(child, entry)| (*child, entry.model())),
        );
        let header = PartitionHeader::new_internal(
            level,
            u32::try_from(children.len()).expect("test fanout fits u32"),
            cache_epoch,
            parent_hint,
            PartitionTransition::Ready,
            digest.to_be_bytes(),
        )
        .expect("valid internal Header");
        self.header(partition, header);
        for (child, entry) in children {
            self.child(partition, *child, entry);
        }
        self
    }

    /// Seeds `parent`'s Child Entry for `child`.
    pub(crate) fn child(
        &mut self,
        parent: PartitionKey,
        child: PartitionKey,
        entry: &ChildEntry,
    ) -> &mut Self {
        let value = entry.encode(self.manifest).expect("canonical ChildEntry");
        self.insert(
            keys::child_entry_key(self.index(), self.tree_id, parent, child),
            value,
        )
    }

    /// Seeds `leaf`'s immutable `LeafCenter`.
    pub(crate) fn center(&mut self, leaf: PartitionKey, center: &LeafCenter) -> &mut Self {
        let value = LeafCenterValue::new(center.clone())
            .encode(self.manifest)
            .expect("canonical LeafCenter");
        self.insert(
            keys::leaf_center_key(self.index(), self.tree_id, leaf),
            value,
        )
    }

    /// Seeds the origin `LeafCenter` for each of `leaves`.
    pub(crate) fn origin_centers(&mut self, leaves: &[PartitionKey]) -> &mut Self {
        let origin = LeafCenter::origin(self.manifest.config().dimension()).expect("origin center");
        for &leaf in leaves {
            self.center(leaf, &origin);
        }
        self
    }

    /// Seeds `partition`'s Maintenance Hint.
    pub(crate) fn hint(&mut self, partition: PartitionKey) -> &mut Self {
        self.insert(
            keys::maintenance_hint_key(self.index(), self.tree_id, partition),
            MAINTENANCE_HINT_VALUE,
        )
    }

    /// Seeds a raw Leaf Entry of `record_id` in `leaf` and the record's
    /// `RecordLocation` naming that leaf.
    pub(crate) fn record(
        &mut self,
        leaf: PartitionKey,
        record_id: &Bytes,
        raw_leaf_entry: &[u8],
    ) -> &mut Self {
        let (index, tree_id) = (self.index(), self.tree_id);
        self.insert(
            keys::leaf_entry_key(index, tree_id, leaf, record_id).expect("valid record ID"),
            raw_leaf_entry,
        )
        .insert(
            keys::location_key(index, record_id).expect("valid record ID"),
            RecordLocation::new(tree_id, leaf).encode(),
        )
    }

    /// Returns the seeded rows.
    pub(crate) fn rows(&self) -> &BTreeMap<Vec<u8>, Vec<u8>> {
        &self.rows
    }

    /// Opens a snapshot read mock over the seeded rows.
    pub(crate) fn read(&self) -> MockReadTxn {
        MockReadTxn::new(self.rows.clone())
    }

    /// Opens a recording write mock over the seeded rows.
    pub(crate) fn write(&self) -> RecordingWriteTxn {
        RecordingWriteTxn::new(self.read())
    }

    /// Binds a snapshot read over the seeded rows to the fixture's manifest.
    pub(crate) fn read_txn(&self) -> ReadLogicalTxn<'m, MockReadTxn> {
        ReadLogicalTxn::for_index(self.read(), self.manifest)
    }

    /// Binds a recording write over the seeded rows to the fixture's
    /// manifest under [`limits`] and [`budget`].
    pub(crate) fn write_txn(&self) -> WriteLogicalTxn<'m, RecordingWriteTxn> {
        WriteLogicalTxn::for_index(self.write(), self.manifest, limits(), budget())
    }
}

/// Deterministic PRNG shared by core unit tests.
pub(crate) struct TestRng(u32);

impl TestRng {
    /// Creates a generator from an explicit non-zero or arbitrary seed.
    pub(crate) const fn new(seed: u32) -> Self {
        Self(seed)
    }

    /// Advances the 32-bit LCG and returns the next word.
    pub(crate) fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// Returns a deterministic `f32` in `[-limit, limit)`.
    pub(crate) fn next_f32_symmetric(&mut self, limit: f32) -> f32 {
        let unit = (self.next_u32() >> 8) as f32 / 16_777_216.0;
        unit * (2.0 * limit) - limit
    }
}

/// A snapshot read mock over committed key-value bytes.
///
/// Point reads count themselves and read the map; batched gets enforce the
/// configured backend batch ceiling. Scans count themselves and page the map
/// forward under the backend scan contract: non-zero limits, one oversized
/// first item carried alone, and a peek-ahead continuation. Optional tripwires
/// and key recorders cover unit tests that assert call shape or snapshot faults.
pub(crate) struct MockReadTxn {
    pub(crate) data: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The number of point reads performed.
    pub(crate) gets: usize,
    /// The key counts of batched point-read requests.
    pub(crate) batch_sizes: Vec<usize>,
    /// The number of scans performed.
    pub(crate) scans: usize,
    /// Number of ranges submitted in each batched scan.
    pub(crate) batch_scan_sizes: Vec<usize>,
    /// Total key-plus-value bytes returned by each batched scan.
    pub(crate) batch_scan_bytes: Vec<usize>,
    /// `(keys, ranges)` counts of each pipelined `batch_get_and_scan` call.
    pub(crate) batch_get_and_scan_sizes: Vec<(usize, usize)>,
    /// The maximum number of keys one batched get accepts.
    pub(crate) max_batch_size: usize,
    /// Recorded point-read keys when key recording is enabled.
    pub(crate) get_keys: Vec<Vec<u8>>,
    /// Recorded batched-get key lists when key recording is enabled.
    pub(crate) batch_keys: Vec<Vec<Vec<u8>>>,
    /// Recorded scan start keys when key recording is enabled.
    pub(crate) scanned_starts: Vec<Vec<u8>>,
    record_keys: bool,
    scans_fail: bool,
    batch_gets_fail: bool,
    /// Keeps a [`MockBackend`]'s active-transaction count while this
    /// snapshot is live; `None` for standalone mocks.
    lease: Option<TxnLease>,
}

impl MockReadTxn {
    /// Creates a read mock over `items`.
    pub(crate) fn new(items: impl IntoIterator<Item = (Vec<u8>, Vec<u8>)>) -> Self {
        Self {
            data: items.into_iter().collect(),
            gets: 0,
            batch_sizes: Vec::new(),
            scans: 0,
            batch_scan_sizes: Vec::new(),
            batch_scan_bytes: Vec::new(),
            batch_get_and_scan_sizes: Vec::new(),
            max_batch_size: 10_000,
            get_keys: Vec::new(),
            batch_keys: Vec::new(),
            scanned_starts: Vec::new(),
            record_keys: false,
            scans_fail: false,
            batch_gets_fail: false,
            lease: None,
        }
    }

    /// Enables recording of exact keys passed to `get`, `batch_get`, and `scan`.
    pub(crate) fn with_key_recording(mut self) -> Self {
        self.record_keys = true;
        self
    }

    /// Fails every scan: the stage under test must only point-read.
    pub(crate) fn with_failing_scans(mut self) -> Self {
        self.scans_fail = true;
        self
    }

    /// Fails every batched get: the stage under test must not batch reads.
    pub(crate) fn with_failing_batch_gets(mut self) -> Self {
        self.batch_gets_fail = true;
        self
    }

    /// Counts recorded scans whose start key equals `prefix`.
    pub(crate) fn scan_count_with_prefix(&self, prefix: &[u8]) -> usize {
        self.scanned_starts
            .iter()
            .filter(|start| start.as_slice() == prefix)
            .count()
    }
}

impl ReadTxn for MockReadTxn {}

impl ReadOps for MockReadTxn {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.gets += 1;
        if self.record_keys {
            self.get_keys.push(key.to_vec());
        }
        Ok(self.data.get(key.as_ref()).cloned().map(Bytes::from))
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.batch_sizes.push(keys.len());
        if self.record_keys {
            self.batch_keys
                .push(keys.iter().map(|key| key.to_vec()).collect());
        }
        if self.batch_gets_fail {
            return Err(Error::new(ErrorKind::Backend));
        }
        if keys.len() > self.max_batch_size {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(keys
            .iter()
            .map(|key| self.data.get(key.as_ref()).cloned().map(Bytes::from))
            .collect())
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        if self.scans_fail {
            return Err(Error::new(ErrorKind::Backend));
        }
        self.scans += 1;
        if self.record_keys {
            self.scanned_starts.push(range.start().to_vec());
        }
        let mut page = ScanPageBuilder::new(limits)?;
        if range.start() < range.end() {
            for (key, value) in self
                .data
                .range::<[u8], _>((Bound::Included(range.start()), Bound::Excluded(range.end())))
            {
                if !page.try_push(key.as_slice(), value.as_slice())? {
                    return page.continued(keys::MAX_TREE_KEY_BYTES + 64);
                }
            }
        }
        Ok(page.terminal())
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        limits.validate()?;
        self.batch_scan_sizes.push(ranges.len());
        let mut pages = Vec::with_capacity(ranges.len());
        for range in ranges {
            pages.push(self.scan(range, limits).await?);
        }
        self.batch_scan_bytes.push(
            pages
                .iter()
                .flat_map(ScanPage::items)
                .map(|item| item.key().len() + item.value().len())
                .sum(),
        );
        Ok(pages)
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        limits.validate()?;
        self.batch_get_and_scan_sizes
            .push((keys.len(), ranges.len()));
        let values = if keys.is_empty() {
            Vec::new()
        } else {
            self.batch_get(keys).await?
        };
        let pages = if ranges.is_empty() {
            Vec::new()
        } else {
            self.batch_scan(ranges, limits).await?
        };
        Ok((values, pages))
    }
}

/// A write-transaction mock over a [`MockReadTxn`] snapshot that applies its
/// writes to the same map and records protected keys, plain (unprotected)
/// reads, written keys, and cleared ranges for conflict-set and call-shape
/// assertions.
#[derive(Default)]
pub(crate) struct RecordingWriteTxn {
    pub(crate) read: MockReadTxn,
    /// Keys protected explicitly or by a read for update.
    pub(crate) protected: Vec<Bytes>,
    /// Keys read without protection, in read order.
    pub(crate) plain_reads: Vec<Bytes>,
    /// Keys put, deleted, or added to, in write order.
    pub(crate) written: Vec<Bytes>,
    /// Ranges cleared, in clear order.
    pub(crate) cleared: Vec<KeyRange>,
}

impl RecordingWriteTxn {
    /// Creates a recording mock over `read`.
    pub(crate) fn new(read: MockReadTxn) -> Self {
        Self {
            read,
            protected: Vec::new(),
            plain_reads: Vec::new(),
            written: Vec::new(),
            cleared: Vec::new(),
        }
    }

    /// Returns one stored row's value.
    pub(crate) fn value(&self, key: &[u8]) -> Option<Bytes> {
        self.read.data.get(key).cloned().map(Bytes::from)
    }

    /// Returns whether one row is stored.
    pub(crate) fn contains(&self, key: &[u8]) -> bool {
        self.read.data.contains_key(key)
    }
}

impl Default for MockReadTxn {
    fn default() -> Self {
        Self::new([])
    }
}

impl ReadOps for RecordingWriteTxn {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.plain_reads.push(key.clone());
        self.read.get(key).await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.plain_reads.extend(keys.iter().cloned());
        self.read.batch_get(keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.read.scan(range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        self.read.batch_scan(ranges, limits).await
    }
}

impl WriteTxn for RecordingWriteTxn {
    type BulkRun = super::backend::NoBulkRun;

    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        self.protected.extend(keys.iter().cloned());
        Ok(())
    }

    fn protect_range(&mut self, _range: &KeyRange) -> Result<()> {
        Ok(())
    }

    async fn get_for_update(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.protected.push(key.clone());
        self.read.get(key).await
    }

    async fn batch_get_for_update(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.protected.extend(keys.iter().cloned());
        self.read.batch_get(keys).await
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        for mutation in mutations {
            self.written.push(mutation_key(&mutation).clone());
            apply_mutation(&mut self.read.data, mutation);
        }
        Ok(())
    }

    async fn ingest_bulk_run(&mut self, run: &Self::BulkRun) -> Result<()> {
        match *run {}
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        self.cleared.push(range.clone());
        apply_clear(&mut self.read.data, range);
        Ok(())
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        start.begin()
    }

    async fn rollback(self) {}
}

/// Returns the key a mutation writes.
fn mutation_key(mutation: &Mutation) -> &Bytes {
    match mutation {
        Mutation::Put { key, .. } | Mutation::Delete { key } | Mutation::Add { key, .. } => key,
    }
}

/// Applies one mutation to a key-value map with backend `add_le` semantics.
fn apply_mutation(data: &mut BTreeMap<Vec<u8>, Vec<u8>>, mutation: Mutation) {
    match mutation {
        Mutation::Put { key, value } => {
            data.insert(key.to_vec(), value.to_vec());
        }
        Mutation::Delete { key } => {
            data.remove(key.as_ref());
        }
        Mutation::Add { key, operand } => {
            let sum = super::backend::add_le(data.get(key.as_ref()).map(Vec::as_slice), &operand);
            data.insert(key.to_vec(), sum.to_vec());
        }
    }
}

/// Removes every key in the half-open `range` from a key-value map.
fn apply_clear(data: &mut BTreeMap<Vec<u8>, Vec<u8>>, range: &KeyRange) {
    data.retain(|key, _| key.as_slice() < range.start() || key.as_slice() >= range.end());
}

/// Commit fault injected by [`MockBackend::push_commit_fault`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CommitFault {
    /// The commit fails with `RetryableAbort` and applies nothing.
    Abort,
    /// The commit applies its writes, then reports `CommitOutcomeUnknown`.
    UnknownApplied,
}

/// Committed state and queued faults of a [`MockBackend`].
#[derive(Default)]
struct MockState {
    data: BTreeMap<Vec<u8>, Vec<u8>>,
    commit_faults: VecDeque<CommitFault>,
    get_for_update_faults: VecDeque<ErrorKind>,
}

/// State shared by every clone of one [`MockBackend`].
struct MockShared {
    state: Mutex<MockState>,
    /// Transactions begin only after acquiring (and immediately releasing) a
    /// permit, so a test can hold transaction starts while the gate is closed.
    gate: Semaphore,
    /// Commit attempts, including injected failures.
    commits: AtomicUsize,
    /// Read and write transactions begun and not yet dropped.
    active_txns: AtomicUsize,
}

/// Counts one live transaction of a [`MockBackend`] until dropped.
struct TxnLease(Arc<MockShared>);

impl Drop for TxnLease {
    fn drop(&mut self) {
        self.0.active_txns.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Configurable in-memory transactional backend for core-crate unit tests.
///
/// Read transactions are [`MockReadTxn`] snapshots of the committed map. Write
/// transactions read their own writes, charge the admission budget (including
/// the per-key physical overhead) like a real adapter, and replay their staged
/// writes onto the latest committed map at commit. There is no conflict
/// detection: tests that need serializable conflicts use the Memory adapter's
/// integration suites. Faults are queued and consumed in order.
#[derive(Clone)]
pub(crate) struct MockBackend {
    shared: Arc<MockShared>,
    budget: AdmissionBudget,
}

impl MockBackend {
    /// Creates an empty backend with an open gate and a generous budget.
    pub(crate) fn new() -> Self {
        Self {
            shared: Arc::new(MockShared {
                state: Mutex::default(),
                gate: Semaphore::new(Semaphore::MAX_PERMITS / 2),
                commits: AtomicUsize::new(0),
                active_txns: AtomicUsize::new(0),
            }),
            budget: AdmissionBudget {
                max_mutations: 4_096,
                max_mutation_bytes: 4 * 1024 * 1024,
                mutation_key_overhead_bytes: 0,
            },
        }
    }

    /// Replaces the admission budget; clones made earlier keep the old one.
    pub(crate) fn with_budget(mut self, budget: AdmissionBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Seeds committed rows.
    pub(crate) fn with_items<K, V>(self, items: impl IntoIterator<Item = (K, V)>) -> Self
    where
        K: AsRef<[u8]>,
        V: AsRef<[u8]>,
    {
        self.state().data.extend(
            items
                .into_iter()
                .map(|(key, value)| (key.as_ref().to_vec(), value.as_ref().to_vec())),
        );
        self
    }

    /// Closes the gate: transaction starts wait until [`Self::open_gate`].
    pub(crate) fn with_closed_gate(self) -> Self {
        self.shared.gate.forget_permits(Semaphore::MAX_PERMITS);
        self
    }

    /// Opens the gate, releasing every waiting and future transaction start.
    pub(crate) fn open_gate(&self) {
        if self.shared.gate.available_permits() == 0 {
            self.shared.gate.add_permits(Semaphore::MAX_PERMITS / 2);
        }
    }

    /// Queues a fault for the next commit attempt.
    pub(crate) fn push_commit_fault(&self, fault: CommitFault) {
        self.state().commit_faults.push_back(fault);
    }

    /// Queues an error for the next `get_for_update`.
    pub(crate) fn push_get_for_update_fault(&self, kind: ErrorKind) {
        self.state().get_for_update_faults.push_back(kind);
    }

    /// Returns the number of commit attempts, including injected failures.
    pub(crate) fn commits(&self) -> usize {
        self.shared.commits.load(Ordering::SeqCst)
    }

    /// Returns the number of live read and write transactions.
    pub(crate) fn active_txns(&self) -> usize {
        self.shared.active_txns.load(Ordering::SeqCst)
    }

    /// Returns one committed row's value.
    pub(crate) fn value(&self, key: &[u8]) -> Option<Bytes> {
        self.state().data.get(key).cloned().map(Bytes::from)
    }

    fn state(&self) -> MutexGuard<'_, MockState> {
        self.shared.state.lock().expect("mock backend state lock")
    }

    /// Waits for the gate and returns a leased snapshot of committed rows.
    async fn begin_snapshot(&self) -> MockReadTxn {
        drop(self.shared.gate.acquire().await);
        let mut snapshot = MockReadTxn::new(self.state().data.clone());
        self.shared.active_txns.fetch_add(1, Ordering::SeqCst);
        snapshot.lease = Some(TxnLease(Arc::clone(&self.shared)));
        snapshot
    }
}

/// One staged write, replayed in order onto the committed map at commit.
enum StagedWrite {
    Mutation(Mutation),
    Clear(KeyRange),
}

/// Write transaction of a [`MockBackend`].
pub(crate) struct MockWriteTxn {
    backend: MockBackend,
    /// The snapshot with this transaction's writes applied.
    view: MockReadTxn,
    staged: Vec<StagedWrite>,
    size: TransactionSize,
}

impl ReadOps for MockWriteTxn {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.view.get(key).await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.view.batch_get(keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.view.scan(range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        self.view.batch_scan(ranges, limits).await
    }
}

impl WriteTxn for MockWriteTxn {
    type BulkRun = super::backend::NoBulkRun;

    fn protect(&mut self, _keys: &[Bytes]) -> Result<()> {
        Ok(())
    }

    fn protect_range(&mut self, _range: &KeyRange) -> Result<()> {
        Ok(())
    }

    async fn get_for_update(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        if let Some(kind) = self.backend.state().get_for_update_faults.pop_front() {
            return Err(Error::new(kind));
        }
        self.view.get(key).await
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        let overhead = self.backend.budget.mutation_key_overhead_bytes;
        let bytes = mutations
            .iter()
            .map(|mutation| {
                let value = match mutation {
                    Mutation::Put { value, .. } => value.len(),
                    Mutation::Delete { .. } => 0,
                    Mutation::Add { operand, .. } => operand.len(),
                };
                mutation_key(mutation).len() + overhead + value
            })
            .sum();
        self.size = self
            .size
            .with_charge(mutations.len(), bytes, self.backend.budget)?;
        for mutation in mutations {
            apply_mutation(&mut self.view.data, mutation.clone());
            self.staged.push(StagedWrite::Mutation(mutation));
        }
        Ok(())
    }

    async fn ingest_bulk_run(&mut self, run: &Self::BulkRun) -> Result<()> {
        match *run {}
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        let overhead = self.backend.budget.mutation_key_overhead_bytes;
        let bytes = range.start().len() + range.end().len() + 2 * overhead;
        self.size = self.size.with_charge(1, bytes, self.backend.budget)?;
        apply_clear(&mut self.view.data, range);
        self.staged.push(StagedWrite::Clear(range.clone()));
        Ok(())
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        start.begin()?;
        let mut state = self.backend.state();
        let fault = state.commit_faults.pop_front();
        self.backend.shared.commits.fetch_add(1, Ordering::SeqCst);
        if fault == Some(CommitFault::Abort) {
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        for write in self.staged {
            match write {
                StagedWrite::Mutation(mutation) => apply_mutation(&mut state.data, mutation),
                StagedWrite::Clear(range) => apply_clear(&mut state.data, &range),
            }
        }
        match fault {
            Some(CommitFault::UnknownApplied) => Err(Error::new(ErrorKind::CommitOutcomeUnknown)),
            _ => Ok(()),
        }
    }

    async fn rollback(self) {}
}

impl Backend for MockBackend {
    type ReadTxn<'backend> = MockReadTxn;

    type WriteTxn<'backend> = MockWriteTxn;

    type BulkRun = super::backend::NoBulkRun;

    type BulkRunWriter<'backend> = super::backend::NoBulkRun;

    fn hard_limits(&self) -> HardLimits {
        HardLimits {
            max_key_bytes: 16 * 1024,
            max_value_bytes: 1024 * 1024,
        }
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.budget
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        Ok(None)
    }

    async fn begin_read(&self) -> Result<MockReadTxn> {
        Ok(self.begin_snapshot().await)
    }

    async fn begin_write(&self) -> Result<MockWriteTxn> {
        Ok(MockWriteTxn {
            backend: self.clone(),
            view: self.begin_snapshot().await,
            staged: Vec::new(),
            size: TransactionSize::default(),
        })
    }
}

/// A backend whose every transaction operation fails, shared by runtime
/// admission and worker-hygiene unit tests.
pub(crate) struct FailingBackend;

impl Backend for FailingBackend {
    type ReadTxn<'backend> = FailingTxn;

    type WriteTxn<'backend> = FailingTxn;

    type BulkRun = super::backend::NoBulkRun;

    type BulkRunWriter<'backend> = super::backend::NoBulkRun;

    fn hard_limits(&self) -> HardLimits {
        HardLimits {
            max_key_bytes: usize::MAX,
            max_value_bytes: usize::MAX,
        }
    }

    fn admission_budget(&self) -> AdmissionBudget {
        AdmissionBudget {
            max_mutations: usize::MAX,
            max_mutation_bytes: usize::MAX,
            mutation_key_overhead_bytes: 0,
        }
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        Ok(None)
    }

    async fn shutdown(&self) {}

    fn begin_read(&self) -> impl Future<Output = Result<Self::ReadTxn<'_>>> + Send + '_ {
        ready(Ok(FailingTxn::new()))
    }

    fn begin_write(&self) -> impl Future<Output = Result<Self::WriteTxn<'_>>> + Send + '_ {
        ready(Ok(FailingTxn::new()))
    }
}

/// Generic failing transaction for test backends that never run reads/writes.
pub(crate) struct FailingTxn<R = super::backend::NoBulkRun>(std::marker::PhantomData<R>);

impl<R> FailingTxn<R> {
    pub(crate) const fn new() -> Self {
        Self(std::marker::PhantomData)
    }
}

impl<R> ReadOps for FailingTxn<R>
where
    R: Send + Sync,
{
    async fn get(&mut self, _key: Bytes) -> Result<Option<Bytes>> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn batch_get(&mut self, _keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn scan(&mut self, _range: &KeyRange, _limits: ScanLimits) -> Result<ScanPage> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn batch_scan(
        &mut self,
        _ranges: &[KeyRange],
        _limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        Err(Error::new(ErrorKind::Backend))
    }
}

impl<R> ReadTxn for FailingTxn<R> where R: Send + Sync {}

impl<R> WriteTxn for FailingTxn<R>
where
    R: super::backend::BulkRun + 'static,
{
    type BulkRun = R;

    fn protect(&mut self, _keys: &[Bytes]) -> Result<()> {
        Err(Error::new(ErrorKind::Backend))
    }

    fn protect_range(&mut self, _range: &KeyRange) -> Result<()> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn get_for_update(&mut self, _key: Bytes) -> Result<Option<Bytes>> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn batch_get_for_update(&mut self, _keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn batch_mutate(&mut self, _mutations: Vec<Mutation>) -> Result<()> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn ingest_bulk_run(&mut self, _run: &Self::BulkRun) -> Result<()> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn clear_range(&mut self, _range: &KeyRange) -> Result<()> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        start.begin()?;
        Err(Error::new(ErrorKind::Backend))
    }

    async fn rollback(self) {}
}
