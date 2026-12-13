//! Test doubles and fixtures shared by core-crate unit tests.

use std::collections::BTreeMap;
use std::future::ready;
use std::ops::Bound;

use bytes::Bytes;

use crate::api::{
    DataType, Error, ErrorKind, IndexConfig, LogicalIndexId, PartitionKey, Result, Value,
};

use super::backend::{
    AdmissionBudget, Backend, CommitStart, HardLimits, Mutation, ReadOps, ReadTxn, ScanLimits,
    ScanPage, ScanPageBuilder, WriteTxn,
};
use super::keys::{self, KeyRange, TreeKey};
use super::values::{IndexLifecycle, IndexManifest};

/// Returns a test Logical Index ID.
pub(crate) fn id(value: u64) -> LogicalIndexId {
    LogicalIndexId::new(value).expect("test Logical Index ID is nonzero")
}

/// Returns a test Partition Key.
pub(crate) fn pk(value: u64) -> PartitionKey {
    PartitionKey::new(value).expect("test Partition Key is nonzero")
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
    scan_item_cap: Option<usize>,
    fail_at_scan: Option<usize>,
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
            batch_get_and_scan_sizes: Vec::new(),
            max_batch_size: 10_000,
            get_keys: Vec::new(),
            batch_keys: Vec::new(),
            scanned_starts: Vec::new(),
            record_keys: false,
            scans_fail: false,
            batch_gets_fail: false,
            scan_item_cap: None,
            fail_at_scan: None,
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

    /// Caps each scan page's item limit to force multi-page continuations.
    pub(crate) fn with_scan_item_cap(mut self, cap: usize) -> Self {
        self.scan_item_cap = Some(cap);
        self
    }

    /// Returns `RetryableAbort` once `self.scans` reaches `at`.
    pub(crate) fn with_fail_at_scan(mut self, at: Option<usize>) -> Self {
        self.fail_at_scan = at;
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

    async fn scan(&mut self, range: &KeyRange, mut limits: ScanLimits) -> Result<ScanPage> {
        if self.scans_fail {
            return Err(Error::new(ErrorKind::Backend));
        }
        if self.fail_at_scan == Some(self.scans) {
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        if let Some(cap) = self.scan_item_cap {
            limits.item_limit = limits.item_limit.min(cap);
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
        mut limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        limits.validate()?;
        if self.fail_at_scan.is_some_and(|at| self.scans >= at) {
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        if let Some(cap) = self.scan_item_cap {
            limits.item_limit = limits.item_limit.min(cap);
        }
        self.batch_scan_sizes.push(ranges.len());
        let mut pages = Vec::with_capacity(ranges.len());
        for range in ranges {
            pages.push(self.scan(range, limits).await?);
        }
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

    /// Stores one raw row.
    pub(crate) fn insert(&mut self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) {
        self.read
            .data
            .insert(key.as_ref().to_vec(), value.as_ref().to_vec());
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
    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        self.protected.extend(keys.iter().cloned());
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

    async fn put(&mut self, key: Bytes, value: Bytes) -> Result<()> {
        self.batch_mutate(vec![Mutation::Put { key, value }]).await
    }

    async fn delete(&mut self, key: Bytes) -> Result<()> {
        self.batch_mutate(vec![Mutation::Delete { key }]).await
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        for mutation in mutations {
            match mutation {
                Mutation::Put { key, value } => {
                    self.written.push(key.clone());
                    self.insert(key, value);
                }
                Mutation::Delete { key } => {
                    self.read.data.remove(key.as_ref());
                    self.written.push(key);
                }
                Mutation::Add { key, operand } => {
                    let sum = super::backend::add_le(
                        self.read.data.get(key.as_ref()).map(Vec::as_slice),
                        &operand,
                    );
                    self.written.push(key.clone());
                    self.insert(key, sum);
                }
            }
        }
        Ok(())
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        self.cleared.push(range.clone());
        self.read
            .data
            .retain(|key, _| key.as_slice() < range.start() || key.as_slice() >= range.end());
        Ok(())
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        start.begin()
    }

    async fn rollback(self) {}
}

/// A backend whose every transaction operation fails, shared by runtime
/// admission and worker-hygiene unit tests.
pub(crate) struct FailingBackend;

impl Backend for FailingBackend {
    type ReadTxn<'backend> = FailingTxn;

    type WriteTxn<'backend> = FailingTxn;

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

    async fn shutdown(&self) {}

    fn begin_read(&self) -> impl Future<Output = Result<Self::ReadTxn<'_>>> + Send + '_ {
        ready(Ok(FailingTxn))
    }

    fn begin_write(&self) -> impl Future<Output = Result<Self::WriteTxn<'_>>> + Send + '_ {
        ready(Ok(FailingTxn))
    }
}

/// A transaction that rejects every storage operation. Runtime lifecycle and
/// worker tests use it when only admission, cancellation, or retirement matters.
/// Commit still claims the normal commit boundary before returning its error.
pub(crate) struct FailingTxn;

impl ReadOps for FailingTxn {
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

impl ReadTxn for FailingTxn {}

impl WriteTxn for FailingTxn {
    fn protect(&mut self, _keys: &[Bytes]) -> Result<()> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn get_for_update(&mut self, _key: Bytes) -> Result<Option<Bytes>> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn batch_get_for_update(&mut self, _keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn put(&mut self, _key: Bytes, _value: Bytes) -> Result<()> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn delete(&mut self, _key: Bytes) -> Result<()> {
        Err(Error::new(ErrorKind::Backend))
    }

    async fn batch_mutate(&mut self, _mutations: Vec<Mutation>) -> Result<()> {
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
